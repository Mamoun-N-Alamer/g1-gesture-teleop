#!/usr/bin/env python3
"""Read-only 10 FPS GRU experiment: diagnose, capture, annotated-video import, preview."""
import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np
from mediapipe.tasks.python import vision
from hagrid33 import detector, rgb_image, get_hands
from camera_source import add_camera_arguments, open_source
from gru10_features import (CLASSES, ZENODO_CLASSES, FPS, FRAMES, SDK, Timeline, pack_hands,
                            motion_stats, NumpyGRU, observed, save_clip)

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset_experiments/gru10/clips"
MODEL = HERE / "dataset_experiments/gru10/gru10.npz"
PROMPTS = {
    "neutral": "Hold palm still, change poses, or move hands casually.",
    "wave": "Wave one open hand left-right-left, with fingers visible.",
    "clap": "Bring both separated palms together and apart; both visible.",
    "hands_up": "Raise both hands from lower to higher in view.",
    "swipe_up": "Swipe one hand upward in view.",
}


def detect(d, frame, stamp):
    result = d.detect_for_video(rgb_image(frame), stamp)
    return pack_hands(result, frame.shape[0]/frame.shape[1]), get_hands(result)


def import_videos(args):
    """Manifest: video,label,group,start_sec; each row explicitly labels a
    2-second interval. Constant-FPS source required. Group is actual subject.
    """
    manifest = args.manifest.resolve()
    with manifest.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"video","label","group","start_sec"} <= set(rows[0]):
        raise ValueError("manifest columns: video,label,group,start_sec")
    count = 0
    seen = set()
    video_groups = {}
    for i, row in enumerate(rows, 2):
        path = (manifest.parent / row["video"]).resolve()
        start = float(row["start_sec"])
        if not np.isfinite(start) or start < 0:
            raise ValueError(f"row {i}: invalid start time")
        if path in video_groups and video_groups[path] != row["group"]:
            raise ValueError(f"row {i}: same video assigned to multiple groups")
        video_groups[path] = row["group"]
        key = (path, start)
        if key in seen:
            raise ValueError(f"row {i}: duplicate video interval")
        seen.add(key)
        cap = cv2.VideoCapture(str(path))
        try:
            rate = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not np.isfinite(rate) or rate < FPS:
                raise ValueError(f"row {i}: source must open and have >=10 FPS")
            indices = np.rint((start + np.arange(FRAMES)/FPS)*rate).astype(int)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
            now = int(indices[0])
            raw = []
            with detector(vision.RunningMode.VIDEO) as d:
                for idx in indices:
                    while now < idx:
                        if not cap.grab():
                            raise ValueError(f"row {i}: video ends before labeled interval")
                        now += 1
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"row {i}: video ends before labeled interval")
                    now += 1
                    points, _ = detect(d, frame, round((idx-indices[0])*1000/rate))
                    raw.append(points)
            try:
                path_out = save_clip(args.data, np.stack(raw), row["label"], row["group"], "annotated_video")
            except ValueError as e:
                print(f"SKIP row {i}: {e}", flush=True)
                continue
            count += 1
            print(f"{count}/{len(rows)} saved: {path_out}", flush=True)
        finally:
            cap.release()
    print(f"Imported {count}/{len(rows)} real landmark clips. No model trained.")
    if count == 0:
        raise ValueError("no clips imported")


def display(frame, hands, lines):
    out = cv2.flip(frame,1)
    h,w = out.shape[:2]
    for hand in hands:
        for x,y in hand:
            if np.isfinite([x,y]).all():
                cv2.circle(out,(round((1-x)*w),round(y*h)),3,(255,200,50),-1)
    # Add a header rather than covering the hands.
    header = np.full((24*len(lines)+12,w,3),19,np.uint8)
    for i,line in enumerate(lines):
        cv2.putText(header,line,(8,22+24*i),cv2.FONT_HERSHEY_SIMPLEX,
                    .49,(120,240,180) if i==0 else (220,220,220),1,cv2.LINE_AA)
    return np.vstack((header,out))


def preview_mapping(values):
    """Explicitly selected single-hand SDK candidates; never map by default."""
    mapping = {}
    for value in values:
        number, sep, label = value.partition("=")
        if not sep or not number.isdecimal() or label not in ("wave", "swipe_up"):
            raise ValueError("mapping format: CLASS=wave or CLASS=swipe_up")
        native = f"zenodo_{int(number):02}"
        if native not in ZENODO_CLASSES or native in mapping:
            raise ValueError("invalid or duplicate native class mapping")
        mapping[native] = label
    return mapping


def run_camera(args):
    mode = args.mode
    mapping = preview_mapping(args.map_zenodo) if mode == "preview" else {}
    model = NumpyGRU(args.model) if mode == "preview" else None
    static = None
    if mode == "preview" and args.show_static:
        from hagrid33 import load_bundle
        from hagrid33 import MODEL as STATIC_MODEL
        static = load_bundle(STATIC_MODEL)
    source = open_source(args)
    timeline = Timeline()
    record = None
    countdown = None
    last_hand = []
    stamp = -1
    saved = 0
    status = "SPACE to record | q quit" if mode == "capture" else "q quit"
    last_time = None
    fps = 0.
    try:
        with detector(vision.RunningMode.VIDEO) as d:
            while True:
                frame = source.read()
                now = time.monotonic()
                if last_time is not None:
                    dt = now-last_time
                    fps = .9*fps+.1/max(dt,.001)
                last_time = now
                if timeline.due(now):
                    stamp = max(stamp+1, int(now*1000))
                    points,last_hand = detect(d,frame,stamp)
                    timeline.add(now,points)
                    if mode == "capture":
                        if countdown is not None and now >= countdown:
                            record = Timeline()
                            countdown = None
                            print(f"GO: {PROMPTS.get(args.label, 'Perform the previously reviewed native gesture.')}", flush=True)
                        if record is not None:
                            record.add(now,points)
                            clip = record.window()
                            if clip is not None:
                                try:
                                    path = save_clip(args.data,clip,args.label,args.group,args.camera)
                                    saved += 1
                                    status = f"Saved {saved}/{args.count} | SPACE for next"
                                    print(path,flush=True)
                                except ValueError as e:
                                    status = "Rejected: insufficient tracked hands"
                                    print(e,flush=True)
                                record = None
                raw = timeline.window()
                count = len(timeline.frames)
                diag = f"Grid {count}/{FRAMES} | input {fps:.1f} FPS | {len(last_hand)} hands"
                if raw is not None:
                    a,b = motion_stats(raw)
                    movement = f"Tracked L/R {a[0]}/{b[0]} | wrist X/Y {max(a[1],b[1]):.1f}/{max(a[3],b[3]):.1f} palms"
                    tip = f"Finger X/Y travel {max(a[2],b[2]):.1f}/{max(a[4],b[4]):.1f} palm lengths"
                else:
                    movement,tip = "Filling 2-second history",""
                if mode == "capture":
                    if countdown is not None:
                        status = f"Get ready: {max(0,countdown-now):.1f}s"
                    if record is not None:
                        status = f"RECORDING {len(record.frames)}/{FRAMES} - do gesture now"
                    lines = [f"CAPTURE {args.label} | {saved}/{args.count}", status,
                             diag, movement, "SPACE record | q quit"]
                elif mode == "diagnose":
                    lines = ["MOTION DIAGNOSTIC - no classifier",diag,movement,tip,
                             "Move hand side-to-side, then hold still. q quit"]
                else:
                    top = "Waiting for history"
                    action = "NO SDK ACTION"
                    if raw is not None:
                        p = model.predict(raw)
                        ranked = np.argsort(p)[::-1]
                        top = "  ".join(f"{model.classes[i]} {p[i]:.0%}" for i in ranked[:3])
                        label = model.classes[ranked[0]]
                        label = mapping.get(label,label)
                        required = 2 if label in ("clap","hands_up") else 1
                        tracked = np.count_nonzero(observed(raw).sum(axis=1)>=required)
                        if label in SDK and p[ranked[0]] >= args.threshold and tracked >= 14:
                            sdk_id,name = SDK[label]
                            action = f"CANDIDATE only: {name} ({sdk_id})"
                    lines = [action,top,diag,movement,tip]
                    if static is not None:
                        from hagrid33 import predict
                        label,p = predict(static[0], last_hand,static[1])
                        lines.append(f"Independent static: {label} {p:.0%}")
                    lines.append("PREVIEW ONLY - q quit")
                cv2.imshow("G1 GRU10 | NO ROBOT MOTION",display(frame,last_hand,lines))
                key = cv2.waitKey(1)&0xff
                if key == ord("q") or (mode == "capture" and saved >= args.count):
                    break
                if mode == "capture" and key == ord(" ") and record is None and countdown is None:
                    countdown = now+1.0
    finally:
        try:
            source.close()
        finally:
            cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="mode",required=True)
    for name in ("diagnose","capture","preview"):
        q = sp.add_parser(name)
        add_camera_arguments(q, allow_sdk=True)
        if name == "capture":
            q.add_argument("--label",choices=CLASSES,required=True,help="Native Zenodo labels require visual review first")
            q.add_argument("--group",required=True,help="Pseudonymous participant/session ID")
            q.add_argument("--count",type=int,default=20)
            q.add_argument("--data",type=Path,default=DATA)
        elif name == "preview":
            q.add_argument("--model",type=Path,default=MODEL)
            q.add_argument("--threshold",type=float,default=.8)
            q.add_argument("--show-static",action="store_true")
            q.add_argument("--map-zenodo",action="append",default=[],
                           help="Explicit reviewed native ID=wave or ID=swipe_up, preview only")
    q = sp.add_parser("import-video")
    q.add_argument("--manifest",type=Path,required=True)
    q.add_argument("--data",type=Path,default=DATA)
    args = p.parse_args()
    if getattr(args,"count",1)<1 or not 0<=getattr(args,"threshold",.8)<=1:
        p.error("invalid count or threshold")
    try:
        if args.mode == "import-video":
            import_videos(args)
        else:
            run_camera(args)
    except KeyboardInterrupt:
        pass
    except (OSError,ValueError,RuntimeError) as e:
        p.exit(1,f"GRU10: {e}\n")


if __name__ == "__main__":
    main()
