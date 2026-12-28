#!/usr/bin/env python3
"""Import a manually labelled 1.8 s local RGB video segment as landmark-only data."""
import argparse
from pathlib import Path
import math
import re
import cv2
import numpy as np
from mediapipe.tasks.python import vision
from dynamic10_features import CLASSES, FPS, WINDOW, pack
from hagrid33 import detector, get_hands, rgb_image
from hagrid_dynamic import CAPTURES, write_clip

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("--collect",choices=CLASSES,required=True)
    p.add_argument("--split",choices=("train","val","test"),required=True)
    p.add_argument("--session",required=True,help="assign one subject/session to only one split")
    p.add_argument("--start",type=float,default=0.,help="start time in seconds; movement must occupy this segment")
    p.add_argument("--captures",type=Path,default=CAPTURES)
    args=p.parse_args()
    if not math.isfinite(args.start) or args.start<0 or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",args.session):
        p.error("invalid start time or session")
    args.camera="video"
    cap=cv2.VideoCapture(str(args.video))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps<8:
            p.error("need a readable video at >=8 FPS; do not duplicate missing frames")
        start=int(round(args.start*fps)); end=start+int((WINDOW+.25)*fps)
        target=start/fps; times=[]; frames=[]
        cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        with detector(vision.RunningMode.VIDEO) as d:
            for i in range(start,end+1):
                ok,frame=cap.read()
                if not ok: break
                t=i/fps
                if t+.5/fps<target: continue
                target+=1/min(fps,FPS)
                pts=pack(get_hands(d.detect_for_video(rgb_image(frame),round(t*1000))))
                if pts is None or (frames and frames[-1].shape!=pts.shape):
                    p.error("hand count/tracking changed in the chosen segment; choose another segment")
                times.append(t); frames.append(pts)
        ok,info=write_clip(args,times,np.asarray(frames))
        if not ok: p.error(info)
        print(info)
    finally: cap.release()

if __name__=="__main__": main()
