#!/usr/bin/env python3
"""HaGRIDv2 + G1 SDK preset candidate preview. NO SDK calls, UDP, or motion."""
import argparse
from pathlib import Path
import time

import cv2
from mediapipe.tasks.python import vision

from camera_source import add_camera_arguments, open_source
from hagrid33 import MODEL, detector, get_hands, rgb_image, load_bundle, predict
from hagrid33_features import valid_points
from sdk_gesture_profile import Preview, SDK_ACTIONS, TRIGGERS


def show(frame, hands, choice):
    out = cv2.flip(frame,1)
    h,w = out.shape[:2]
    for hand in hands:
        for x,y in hand:
            cv2.circle(out,(round((1-x)*w),round(y*h)),3,(255,200,50),-1)
    cv2.rectangle(out,(0,0),(w,min(h,80)),(12,12,12),-1)
    title = "NO SDK ACTION" if choice is None else f"{choice.name.upper()}  |  ID {choice.action_id}"
    color = (195,195,195) if choice is None else (50,230,170)
    cv2.putText(out,title,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.64,color,2,cv2.LINE_AA)
    subtitle = "Unmapped / uncertain / confirming" if choice is None else f"Candidate only | {choice.confidence:.0%}"
    cv2.putText(out,subtitle,(12,50),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    cv2.putText(out,"Preview only - no motion | q quits",(12,70),cv2.FONT_HERSHEY_SIMPLEX,.45,(220,220,220),1,cv2.LINE_AA)
    return out


def run(args):
    model,_ = load_bundle(args.model)
    profile = Preview(args.threshold)
    source = open_source(args)
    stamp = -1
    try:
        with detector(vision.RunningMode.VIDEO) as d:
            while True:
                frame = source.read()
                now = time.monotonic()
                stamp = max(stamp+1,int(now*1000))
                raw_hands = get_hands(d.detect_for_video(rgb_image(frame),stamp))
                hands = [p for hand in raw_hands if (p := valid_points(hand)) is not None]
                # Invalid tracking must not turn a two-hand observation into
                # a one-hand action.
                if len(hands) != len(raw_hands):
                    hands = []
                prediction = predict(model,hands,args.threshold)
                individual = ([prediction] if len(hands)==1 else
                              [predict(model,[hand],args.threshold) for hand in hands])
                choice = profile.update(hands,prediction,individual,now)
                cv2.imshow("G1 SDK action candidates (NO MOTION)",show(frame,hands,choice))
                if cv2.waitKey(1)&0xff==ord("q"):
                    break
    finally:
        try:
            source.close()
        finally:
            cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--threshold",type=float,default=.80)
    p.add_argument("--list",action="store_true",help="print proposed trigger mapping and exit")
    add_camera_arguments(p,allow_sdk=False)
    args = p.parse_args()
    if args.list:
        for aid,name in SDK_ACTIONS.items():
            print(f"{aid:2}  {name:16} <- {TRIGGERS[aid]}")
        return
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as exc:
        p.exit(1,f"Preview error: {exc}\n")


if __name__ == "__main__":
    main()
