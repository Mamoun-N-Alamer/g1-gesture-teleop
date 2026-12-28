#!/usr/bin/env python3
"""HaGRIDv2 33-gesture MLP read-only webcam/image recognizer. No robot/UDP."""
import argparse
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from hagrid33_features import (GESTURES, SCHEMA, FEATURE_COUNT, frame_features,
                               valid_points, decode_probabilities, NumpyMLP)
from camera_source import add_camera_arguments, open_source

HERE = Path(__file__).resolve().parent
MODEL = HERE / "dataset_experiments" / "hagrid33_model" / "static_hagrid33_mlp.npz"
TASK = HERE / "hand_landmarker.task"
DISPLAY = {"hand_heart":"Heart", "hand_heart2":"Heart 2", "three_gun":"Gun shape",
           "little_finger":"Pinkie", "middle_finger":"Middle finger",
           "take_picture":"Take photo", "peace_inverted":"Peace inverted",
           "stop_inverted":"Stop inverted", "two_up_inverted":"Two up inverted",
           "no_gesture":"No gesture / uncertain"}


def label_text(label):
    return DISPLAY.get(label,label.replace("_"," ").title())


def load_bundle(path):
    model=NumpyMLP(path)
    return model,model.threshold


def predict(model, hands, threshold):
    valid = [p for raw in hands if (p := valid_points(raw)) is not None]
    if not valid or len(valid) > 2:
        return "no_gesture", 0.
    x = frame_features(valid)
    return decode_probabilities(model.classes_, model.predict_proba([x])[0], len(valid), threshold)


def detector(mode=vision.RunningMode.IMAGE):
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(TASK)),
        running_mode=mode,num_hands=2))


def get_hands(result):
    return [np.asarray([[p.x,p.y] for p in hand]) for hand in result.hand_landmarks]


def rgb_image(frame):
    return mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))


def draw_frame(frame, hands, label, confidence):
    # Mirror display but keep model input exactly as seen by the detector.
    out=cv2.flip(frame,1)
    h,w=out.shape[:2]
    for hand in hands:
        for x,y in hand:
            cv2.circle(out,(round((1-x)*w),round(y*h)),3,(255,200,50),-1)
    cv2.rectangle(out,(0,0),(w,min(h,66)),(12,12,12),-1)
    cv2.putText(out,f"{label_text(label)}  {confidence:.0%}",(12,30),
                cv2.FONT_HERSHEY_SIMPLEX,.72,(50,230,170),2,cv2.LINE_AA)
    cv2.putText(out,f"{len(hands)} hands | Recognition only - q to quit",(12,55),
                cv2.FONT_HERSHEY_SIMPLEX,.45,(220,220,220),1,cv2.LINE_AA)
    return out


def run(args):
    model, threshold = load_bundle(args.model)
    if args.threshold is not None:
        threshold=args.threshold
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    if args.image:
        frame=cv2.imread(str(args.image))
        if frame is None:
            raise ValueError("could not open image")
        with detector() as d:
            hands=get_hands(d.detect(rgb_image(frame)))
            label,confidence=predict(model,hands,threshold)
        print(f"{label} confidence={confidence:.4f} hands={len(hands)}")
        return
    source=open_source(args)
    stamp=-1
    try:
        with detector(vision.RunningMode.VIDEO) as d:
            while True:
                frame=source.read()
                stamp=max(stamp+1,int(time.monotonic()*1000))
                hands=get_hands(d.detect_for_video(rgb_image(frame),stamp))
                label,confidence=predict(model,hands,threshold)
                cv2.imshow("HaGRIDv2 - 33 gestures (preview only)",draw_frame(frame,hands,label,confidence))
                if cv2.waitKey(1)&0xff==ord("q"):
                    break
    finally:
        try:
            source.close()
        finally:
            cv2.destroyAllWindows()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--image",type=Path,help="classify one image without opening camera")
    p.add_argument("--threshold",type=float,help="override confidence threshold for preview only")
    add_camera_arguments(p,allow_sdk=False)
    args=p.parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as e:
        p.exit(1,f"Recognition error: {e}\n")

if __name__=="__main__":
    main()
