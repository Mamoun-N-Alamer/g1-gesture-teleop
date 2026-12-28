#!/usr/bin/env python3
"""Import the Fronteddu et al. real-video dataset at 10 FPS.

Source: https://zenodo.org/records/16040322
The complete timing CSV defines class, participant, trial, zero-based inclusive
start/end frame. No assumptions about gesture semantics or robot motion.
ZIP mode streams a single AVI to a temporary directory, never extracts the
22.9 GB archive wholesale. All output is local landmark-only data.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

import numpy as np

from gru10_features import FPS, FRAMES, SCHEMA, observed, validate_clip

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "dataset_experiments" / "gru10"
NATIVE_FPS = 30
NATIVE_FRAMES = 120
STRIDE = NATIVE_FPS // FPS
SAMPLE_FRAMES = np.arange(0, NATIVE_FRAMES, STRIDE)
CACHE_SCHEMA = "fronteddu_10hz_full_avi_v1"
EXPECTED_USERS = set(range(1, 22))
EXPECTED_TRIALS = {(c,u,t) for c in range(1,28) for u in range(1,22) for t in range(1,4)}


@dataclass(frozen=True)
class Trial:
    cls: int
    user: int
    rep: int
    start: int
    end: int


def read_timings(path):
    result = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            cls,user = int(row["class"]),int(row["user"])
            for t in range(1,4):
                key = cls,user,t
                s,e = int(row[f"start_frame_{t}"]),int(row[f"end_frame_{t}"])
                duration = float(row[f"exec_time_{t}"])
                if (key not in EXPECTED_TRIALS or key in result or
                        not 0 <= s < e < NATIVE_FRAMES or
                        not math.isfinite(duration) or
                        abs(duration-(e-s+1)/NATIVE_FPS) > .0005):
                    raise ValueError(f"invalid or duplicate timing row {key}: {s},{e},{duration}")
                result[key] = Trial(cls,user,t,s,e)
    if set(result) != EXPECTED_TRIALS:
        raise ValueError(f"CSV must specify all 1701 trials; found {len(result)}")
    return result


def parse_member(name):
    """Require explicit class, user, trial IDs; never infer trial by sort order."""
    path = PurePosixPath(name.replace("\\","/"))
    cls = [int(m.group(1)) for part in path.parts[:-1]
           if (m := re.fullmatch(r"class[_ -]*([0-9]{1,2})",part,re.I))]
    users = [int(m.group(1)) for part in path.parts[:-1]
             if (m := re.fullmatch(r"user[_ -]*([0-9]{1,2})[_ -]*",part,re.I))]
    rep = re.search(r"(?:^|[_ .-])(?:(?:video|trial|rep|take)[_ -]*)?0?([123])$",path.stem,re.I)
    if len(cls)!=1 or len(users)!=1 or not rep:
        raise ValueError(f"unrecognized AVI path/trial name: {name}")
    return cls[0], users[0], int(rep.group(1))


def audit_members(names):
    """Return timing-key -> member, allowing the documented old User22 alias
    only when every class has exactly the older complete participant set.
    Spreadsheet Class01/02 timing tuples establish User22 == CSV user14.
    """
    physical = {}
    users = {c:set() for c in range(1,28)}
    for name in names:
        key = parse_member(name)
        c,u,t = key
        if c not in users or key in physical:
            raise ValueError(f"duplicate or unexpected archive AVI: {name}")
        users[c].add(u)
        physical[key] = name
    old = (EXPECTED_USERS-{14})|{22}
    if all(v==EXPECTED_USERS for v in users.values()):
        alias = False
    elif all(v==old for v in users.values()):
        alias = True
    else:
        summary = {c:sorted(v) for c,v in users.items() if v!=EXPECTED_USERS}
        raise ValueError(f"participant IDs differ from complete published sets: {summary}")
    matched = {(c,14 if alias and u==22 else u,t):name for (c,u,t),name in physical.items()}
    if set(matched)!=EXPECTED_TRIALS:
        missing=sorted(EXPECTED_TRIALS-set(matched))
        raise ValueError(f"archive must have 1701 explicit AVI trials; found {len(matched)}; missing {missing[:10]}")
    return matched,alias


def motion_window(trial):
    """Choose one 20-frame window around the annotated gesture ending.
    For a short gesture, retain the full sampled movement and real context.
    For a >2s gesture, keep the trailing contiguous 2 seconds (no retiming).
    Reject when fewer than three native 10 Hz frames contain annotation.
    """
    active = np.flatnonzero((SAMPLE_FRAMES>=trial.start)&(SAMPLE_FRAMES<=trial.end))
    if len(active)<3:
        return None
    start = max(0,min(len(SAMPLE_FRAMES)-FRAMES,int(active[-1])-FRAMES+1))
    indexes = np.arange(start,start+FRAMES)
    if len(active)<=FRAMES and not set(active)<=set(indexes):
        # Should not happen with trailing selection, unless source contract changes.
        raise ValueError("short gesture not fully covered")
    return indexes


def neutral_windows(trial):
    """At most one later chosen; every proposed window is outside annotated
    gesture with a 6-source-frame (200 ms) guard interval."""
    return [np.arange(s,s+FRAMES) for s in range(len(SAMPLE_FRAMES)-FRAMES+1)
            if SAMPLE_FRAMES[s+FRAMES-1] <= trial.start-6
            or SAMPLE_FRAMES[s] >= trial.end+6]


def quality(points, indexes, trial, positive):
    raw=validate_clip(points[indexes])
    visible=observed(raw).any(axis=1)
    if not positive:
        return int(visible.sum()) >= 10
    native=SAMPLE_FRAMES[indexes]
    active=(native>=trial.start)&(native<=trial.end)
    return (int(visible.sum())>=8 and int(active.sum())>=3
            and int((active&visible).sum())>=max(3,math.ceil(.75*active.sum())))


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    # An interrupted run must not leave a partial .npz recognized as data.
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".tmp",delete=False) as f:
        temp=Path(f.name)
        try:
            np.savez_compressed(f,**arrays)
            f.flush()
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def open_video(archive,root,name):
    if archive is not None:
        with tempfile.TemporaryDirectory(prefix="g1-zenodo-") as temp:
            dest=Path(temp)/"trial.avi"
            with archive.open(name) as src,dest.open("wb") as out:
                shutil.copyfileobj(src,out,1024*1024)
            yield dest
    else:
        yield root / name


def extract_points(path,max_width):
    # Lazy imports so metadata audit also works without MediaPipe installed.
    import cv2
    from mediapipe.tasks.python import vision
    from gru10 import detect
    from hagrid33 import detector
    cap=cv2.VideoCapture(str(path))
    try:
        rate=cap.get(cv2.CAP_PROP_FPS)
        frames=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or abs(rate-NATIVE_FPS)>.1 or int(round(frames))!=NATIVE_FRAMES:
            raise ValueError(f"expected 120 frames @30 FPS; got {frames} @ {rate}")
        points=[]
        with detector(vision.RunningMode.VIDEO) as d:
            for i in range(NATIVE_FRAMES):
                if i%STRIDE:
                    if not cap.grab(): raise ValueError(f"cannot decode native frame {i}")
                    continue
                ok,frame=cap.read()
                if not ok: raise ValueError(f"cannot decode native frame {i}")
                h,w=frame.shape[:2]
                if max_width and w>max_width:
                    frame=cv2.resize(frame,(max_width,round(h*max_width/w)),interpolation=cv2.INTER_AREA)
                p,_=detect(d,frame,round(i*1000/NATIVE_FPS))
                points.append(p)
        pts=np.stack(points)
        if pts.shape!=(len(SAMPLE_FRAMES),2,21,3) or np.isinf(pts).any():
            raise ValueError("invalid 10 Hz landmarks")
        return pts
    finally:
        cap.release()


def review_video(archive,root,name,trial):
    """Show an original classified AVI and its timing annotation. No robot or
    model actions; the temporary file disappears on exit."""
    import cv2
    with open_video(archive,root,name) as path:
        cap=cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"cannot open review video {name}")
            rate=cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(rate) or abs(rate-NATIVE_FPS)>.1:
                raise ValueError(f"unexpected review source FPS: {rate}")
            frame_no=0
            while True:
                ok,frame=cap.read()
                if not ok:
                    break
                h,w=frame.shape[:2]
                if w>960:
                    frame=cv2.resize(frame,(960,round(h*960/w)),interpolation=cv2.INTER_AREA)
                active=trial.start<=frame_no<=trial.end
                text=(f"Class {trial.cls:02} | user {trial.user:02} | trial {trial.rep} | "
                      f"frame {frame_no} | {'ACTIVE' if active else 'context'}")
                cv2.rectangle(frame,(0,0),(frame.shape[1],30),(20,20,20),-1)
                cv2.putText(frame,text,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,
                            (80,230,120) if active else (215,215,215),1,cv2.LINE_AA)
                cv2.imshow("Zenodo original gesture - no robot motion (q quit)",frame)
                if cv2.waitKey(round(1000/rate))&0xff==ord("q"):
                    break
                frame_no+=1
        finally:
            cap.release()
            cv2.destroyAllWindows()


def source_key(archive,root,name,width,task_hash):
    if archive is not None:
        info=archive.getinfo(name)
        signature=f"{info.CRC:08x}:{info.file_size}"
    else:
        info=(root/name).stat()
        signature=f"{info.st_size}:{info.st_mtime_ns}"
    return f"{name}|{signature}|width={width}|task={task_hash}"


def cached_points(cache,archive,root,name,source,width):
    if cache.exists():
        try:
            with np.load(cache,allow_pickle=False) as data:
                if str(data["schema"])==CACHE_SCHEMA and str(data["source_key"])==source:
                    points=data["points"]
                    if points.shape==(40,2,21,3) and not np.isinf(points).any():
                        return points,True
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            pass
    with open_video(archive,root,name) as path:
        points=extract_points(path,width)
    atomic_npz(cache,schema=CACHE_SCHEMA,source_key=source,points=points)
    return points,False


def export_window(output,points,idx,label,trial,name):
    group=f"zenodo_u{trial.user:02}"
    raw=validate_clip(points[idx])
    stem=f"c{trial.cls:02}_u{trial.user:02}_r{trial.rep}"
    dest=output/group/label/(stem+".npz")
    atomic_npz(dest,schema=SCHEMA,fps=FPS,points=raw,label=label,group=group,
               source="annotated_video",dataset="zenodo:16040322",
               native_class=trial.cls,native_trial=trial.rep,
               native_start=trial.start,native_end=trial.end,source_video=name,
               frame_indices=SAMPLE_FRAMES[idx])
    return dest


def process(args,archive,root,matched,timings):
    task_hash=hashlib.sha256((HERE/"hand_landmarker.task").read_bytes()).hexdigest()
    keys=sorted(k for k in matched if not args.classes or k[0] in args.classes)
    if args.limit: keys=keys[:args.limit]
    counts=Counter(); rejects=Counter(); errors=[]
    for i,key in enumerate(keys,1):
        trial=timings[key]; name=matched[key]
        stem=f"c{trial.cls:02}_u{trial.user:02}_r{trial.rep}"
        label=f"zenodo_{trial.cls:02}"
        group=f"zenodo_u{trial.user:02}"
        try:
            src=source_key(archive,root,name,args.max_width,task_hash)
            points,hit=cached_points(args.cache/(stem+".npz"),archive,root,name,src,args.max_width)
            idx=motion_window(trial)
            motion_path=args.output/group/label/(stem+".npz")
            if idx is not None and quality(points,idx,trial,True):
                export_window(args.output,points,idx,label,trial,name)
                counts[label]+=1
            else:
                motion_path.unlink(missing_ok=True)
                rejects[label]+=1
            candidates=[idx for idx in neutral_windows(trial) if quality(points,idx,trial,False)]
            neutral_path=args.output/group/"neutral"/(stem+".npz")
            if candidates:
                # Most tracked frames among genuine out-of-gesture windows.
                chosen=max(candidates,key=lambda w:int(observed(points[w]).any(axis=1).sum()))
                export_window(args.output,points,chosen,"neutral",trial,name)
                counts["neutral"]+=1
            else:
                neutral_path.unlink(missing_ok=True)
                rejects["neutral"]+=1
            print(f"[{i}/{len(keys)}] {stem}: {'cache' if hit else 'decoded'} | "
                  f"motion {counts[label]} | neutral {counts['neutral']}",flush=True)
        except (OSError,ValueError,RuntimeError,zipfile.BadZipFile) as e:
            # Do not permit old windows from the failed clip to remain in the output.
            for l in (label,"neutral"):
                (args.output/group/l/(stem+".npz")).unlink(missing_ok=True)
            errors.append({"trial":stem,"path":name,"error":str(e)})
            print(f"[{i}/{len(keys)}] ERROR {stem}: {e}",flush=True)
    summary={"dataset":"https://zenodo.org/records/16040322","attempted":len(keys),
             "saved":dict(counts),"rejected":dict(rejects),"errors":errors,
             "warning":"Offline annotation windows; reject missing-landmark clips. "
                       "Neutral means outside annotated gesture, not a verified stationary hand."}
    args.output.mkdir(parents=True,exist_ok=True)
    report=args.output/"zenodo_import_report.json"
    report.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    print(f"Report: {report}")
    if errors or not counts:
        raise ValueError("import has failed trials or no usable windows; inspect report before training")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--archive",type=Path,help="original 22.9 GB Zenodo ZIP (recommended)")
    src.add_argument("--root",type=Path,help="already-unzipped directory")
    p.add_argument("--timings",type=Path,required=True)
    p.add_argument("--audit",action="store_true",help="validate filenames and timings without decoding")
    p.add_argument("--review-class",type=int,choices=range(1,28),help="play one native gesture without importing or training")
    p.add_argument("--review-user",type=int,choices=range(1,22),default=1)
    p.add_argument("--review-trial",type=int,choices=range(1,4),default=1)
    p.add_argument("--limit",type=int,help="process at most this many trials (smoke test)")
    p.add_argument("--classes",type=int,nargs="+",choices=range(1,28),help="optional subset of native classes")
    p.add_argument("--cache",type=Path,default=DEFAULT/"zenodo_cache")
    p.add_argument("--output",type=Path,default=DEFAULT/"zenodo_clips")
    p.add_argument("--max-width",type=int,default=960,help="resize large source frames; 0 uses original resolution")
    args=p.parse_args()
    if (args.limit is not None and args.limit<1) or (args.max_width!=0 and args.max_width<320):
        p.error("invalid limit or width")
    if args.cache.resolve()==args.output.resolve() or args.cache.resolve().is_relative_to(args.output.resolve()):
        p.error("cache must be outside training clip directory")
    try:
        timings=read_timings(args.timings)
        native_durations=[(t.end-t.start+1)/NATIVE_FPS for t in timings.values()]
        print(f"CSV: {len(timings)} trials; median motion {np.median(native_durations):.2f}s; "
              f"{sum(v>2 for v in native_durations)} longer than 2s")
        @contextmanager
        def input_source():
            if args.archive:
                with zipfile.ZipFile(args.archive) as archive:
                    yield archive,None,[i.filename for i in archive.infolist()
                           if not i.is_dir() and i.filename.lower().endswith(".avi")
                           and "__MACOSX/" not in i.filename]
            else:
                root=args.root.resolve()
                yield None,root,[f.relative_to(root).as_posix() for f in root.rglob("*")
                                if f.is_file() and f.suffix.lower()==".avi"]
        with input_source() as (archive,root,names):
            matched,alias=audit_members(names)
            print(f"Archive audit PASS: {len(matched)} explicit AVI trials, 27 classes, 21 participants")
            print("Participant assignment:", "archive User22 -> CSV user14" if alias else "archive IDs = CSV IDs")
            print("Examples:",*[matched[k] for k in sorted(matched)[:3]],sep="\n  ")
            if args.review_class is not None:
                if args.audit:
                    raise ValueError("choose audit or review, not both")
                key=(args.review_class,args.review_user,args.review_trial)
                review_video(archive,root,matched[key],timings[key])
            elif not args.audit:
                process(args,archive,root,matched,timings)
    except (OSError,ValueError,KeyError,RuntimeError,zipfile.BadZipFile) as e:
        p.exit(1,f"Zenodo import: {e}\n")


if __name__=="__main__":
    main()
