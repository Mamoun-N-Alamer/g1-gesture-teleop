#!/usr/bin/env python3
"""10 FPS learned dynamic gesture candidates; camera-only by default.
Optional simulator output uses a different port and message format, never the SDK motion bridge.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import re
import socket
import time
import uuid
import cv2
import numpy as np
from mediapipe.tasks.python import vision
from camera_source import add_camera_arguments, open_source
from hagrid33 import MODEL as STATIC_MODEL, detector, get_hands, rgb_image, load_bundle, predict, label_text
from dynamic10_features import (MODEL, CLASSES, SDK_IDS, FPS, WINDOW, MIN_REAL,
                                THRESHOLD, Recognizer, TemporalMLP, pack, resample)
from simulate_dynamic10 import SIM_ADDRESS, SIM_KIND

HERE=Path(__file__).resolve().parent
CAPTURES=HERE/"dataset_experiments/dynamic10_captures"

def draw(frame,hands,title,sub,detail):
    img=cv2.flip(frame,1)
    h,w=img.shape[:2]
    for hand in hands:
        for x,y in hand:
            if np.isfinite([x,y]).all():
                cv2.circle(img,(round((1-x)*w), round(y*h)),3,(255,205,60),-1)
    cv2.rectangle(img,(0,0),(w,min(h,93)),(12,12,12),-1)
    for i,(line,color) in enumerate(((title,(90,240,175)),(sub,(224,224,224)),(detail,(224,224,224)))):
        cv2.putText(img,line,(12,25+27*i),cv2.FONT_HERSHEY_SIMPLEX,
                    .65 if i==0 else .47,color,2 if i==0 else 1,cv2.LINE_AA)
    cv2.imshow("G1 dynamic10 - no robot motion",img)

def write_clip(args,times,hands):
    seq=resample(times,hands)
    if seq is None:
        return False,"incomplete/slow tracking; repeat"
    count=seq.shape[1]
    if (args.collect=="high_wave" and count!=1
        or args.collect in ("clap","hands_up") and count!=2):
        return False,"wrong hand count; repeat"
    folder=args.captures/args.split/args.session
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(uuid.uuid4().hex+".npz")).open("xb") as f:
        np.savez_compressed(f,label=args.collect,session=args.session,
                            camera=args.camera,times=np.asarray(times)-times[0],hands=hands)
    return True,"saved landmarks only"

def run(args):
    recording=args.collect is not None
    model=None if recording else TemporalMLP(args.model)
    recog=None if recording else Recognizer(model,args.threshold)
    static=None
    if not recording and args.static_model.is_file():
        static,_=load_bundle(args.static_model)
    source=open_source(args)
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM) if args.sim else None
    samples=deque(maxlen=35)
    next_at=None; stamp=-1; shown=None; shown_until=0.
    capture_at=None; clip_t=[]; clip_h=[]; saved=0; invalid=False
    message="SPACE: record a clip" if recording else "NO ACTION"
    if model: print("Training origin:",model.origin,flush=True)
    try:
        with detector(vision.RunningMode.VIDEO) as d:
            while True:
                frame=source.read()
                now=time.monotonic()
                # Drain faster streams, never delay native SDK snapshot requests.
                if args.camera!="g1-sdk":
                    if next_at is None: next_at=now
                    if now<next_at-.002:
                        if cv2.waitKey(1)&255==ord("q"): break
                        continue
                    next_at+=.1
                    if next_at<now: next_at=now+.1
                samples.append(now)
                rate=(len(samples)-1)/(samples[-1]-samples[0]) if len(samples)>1 else 0.
                stamp=max(stamp+1,int(now*1000))
                raw=get_hands(d.detect_for_video(rgb_image(frame),stamp))
                points=pack(raw)
                hands=list(points) if points is not None else []
                if recording:
                    if capture_at is not None and now>=capture_at:
                        if points is None or (clip_h and points.shape!=clip_h[-1].shape):
                            invalid=True
                        elif not invalid:
                            clip_t.append(now); clip_h.append(points)
                        if now-capture_at>=WINDOW+.25:
                            ok,info=(False,"tracking lost; repeat") if invalid else write_clip(args,clip_t,np.asarray(clip_h))
                            saved+=int(ok)
                            message=info+f" | {saved}/{args.count} | SPACE again"
                            print(message,flush=True)
                            capture_at=None
                            if saved>=args.count: break
                        else:
                            message="RECORDING - perform gesture NOW"
                    elif capture_at is not None:
                        message=f"Get ready: {max(0,capture_at-now):.1f}s"
                    draw(frame,hands,message,f"{args.collect} | {args.split}/{args.session} | {rate:.1f} FPS",
                         "Space starts a take; q quits")
                else:
                    event=recog.update(hands,now)
                    if event:
                        shown=event; shown_until=now+1.2
                        print(f"SDK CANDIDATE {event.action_id}: {event.label} ({event.probability:.1%})",flush=True)
                        if sock is not None:
                            payload={"kind":SIM_KIND,"action_id":event.action_id,
                                     "confidence":event.probability,"timestamp":time.time()}
                            sock.sendto(json.dumps(payload).encode(),SIM_ADDRESS)
                    if now>shown_until: shown=None
                    title="NO SDK ACTION" if shown is None else f"{shown.label.replace('_',' ').upper()} | SDK {shown.action_id}"
                    pose=""
                    if static is not None:
                        label,prob=predict(static,hands,.70)
                        pose=f" | pose: {label_text(label)}" if hands else ""
                    draw(frame,hands,title,f"Dynamic: {recog.status} {recog.score:.0%}{pose}",
                         f"{rate:.1f} FPS | {len(hands)} hands | {'SIM ONLY' if sock else 'PREVIEW ONLY'} | q quits")
                key=cv2.waitKey(1)&255
                if key==ord("q"): break
                if recording and key==ord(" ") and capture_at is None:
                    capture_at=now+1.; clip_t=[]; clip_h=[]; invalid=False
    finally:
        try: source.close()
        finally:
            if sock is not None: sock.close()
            cv2.destroyAllWindows()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--static-model",type=Path,default=STATIC_MODEL)
    p.add_argument("--threshold",type=float,default=THRESHOLD)
    p.add_argument("--list",action="store_true")
    p.add_argument("--sim",action="store_true",help="isolated local MuJoCo simulation only")
    p.add_argument("--collect",choices=CLASSES,help="capture real timestamped landmark clips")
    p.add_argument("--captures",type=Path,default=CAPTURES)
    p.add_argument("--split",choices=("train","val","test"))
    p.add_argument("--session",help="unique participant/session ID, not reused across splits")
    p.add_argument("--count",type=int,default=10)
    add_camera_arguments(p,allow_sdk=True)
    args=p.parse_args()
    if args.list:
        for k,v in SDK_IDS.items(): print(f"{v:2} {k}")
        print("neutral: no command"); return
    if args.collect and (args.sim or not args.split or not args.session
                        or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",args.session) or args.count<1):
        p.error("--collect requires --split, --session, positive --count; no --sim")
    try: run(args)
    except KeyboardInterrupt: pass
    except (OSError,RuntimeError,ValueError) as ex: p.exit(1,f"Dynamic preview error: {ex}\n")

if __name__=="__main__": main()
