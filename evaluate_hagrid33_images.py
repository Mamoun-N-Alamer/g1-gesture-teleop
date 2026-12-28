#!/usr/bin/env python3
"""Evaluate end-to-end MediaPipe + MLP on images verified against HaGRIDv2 val IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import random
import zipfile

import cv2
import mediapipe as mp
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from hagrid33 import detector, get_hands, rgb_image, load_bundle, predict
from hagrid33_features import GESTURES, PAIR_GESTURES


def evaluate(archive, annotations, model_path, output, per_class=15, seed=42):
    if output.exists():
        raise FileExistsError(output)
    model, threshold = load_bundle(model_path)
    labels, predictions, raw_predictions = [], [], []
    detection_counts=Counter()
    source_counts=Counter()
    with zipfile.ZipFile(archive) as images, zipfile.ZipFile(annotations) as ann, detector() as d:
        all_paths = [PurePosixPath(n) for n in images.namelist() if n.startswith("val/")
                     and n.lower().endswith((".jpg",".jpeg",".png"))]
        for label in GESTURES:
            ids = set(json.loads(ann.read(f"annotations/val/{label}.json")))
            paths = sorted(p for p in all_paths if p.parent.name==label and p.stem in ids)
            random.Random(f"{seed}:{label}").shuffle(paths)
            if not paths:
                raise ValueError(f"no verified validation images for {label}")
            for path in paths[:per_class]:
                frame=cv2.imdecode(np.frombuffer(images.read(str(path)),np.uint8),cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"cannot decode {path.name}")
                hands=get_hands(d.detect(rgb_image(frame)))
                pred,_=predict(model,hands,threshold)
                raw,_=predict(model,hands,0.)
                labels.append(label)
                predictions.append(pred)
                raw_predictions.append(raw)
                source_counts[label]+=1
                if not hands:
                    detection_counts["no_hands"]+=1
                if label in PAIR_GESTURES and len(hands)!=2:
                    detection_counts["pair_not_detected"]+=1
            print(f"{label}: {sum(a==b for a,b in zip(labels,predictions) if a==label)}/{source_counts[label]}",flush=True)
    def report(p):
        r=classification_report(labels,p,labels=GESTURES,output_dict=True,zero_division=0)
        return {"accuracy":float(np.mean(np.asarray(labels)==p)),"macro_f1":r["macro avg"]["f1-score"],
                "per_class":{c:r[c] for c in GESTURES},
                "confusion_matrix":confusion_matrix(labels,p,labels=GESTURES).tolist()}
    data={"source":"testdummyvt/hagRIDv2_512px_10GB/val.zip",
          "official_validation_ids_verified":True,"mediapipe_version":mp.__version__,
          "samples":len(labels),"class_counts":dict(source_counts),"detector_counts":dict(detection_counts),
          "threshold":threshold,"raw":report(raw_predictions),"thresholded":report(predictions),
          "limitations":"Official validation images; not independent webcam or robot-camera validation."}
    with output.open("x") as f:
        json.dump(data,f,indent=2)
    print(f"End-to-end validation: n={len(labels)} accuracy={data['thresholded']['accuracy']:.4f} raw={data['raw']['accuracy']:.4f}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--annotations",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--per-class",type=int,default=15)
    a=p.parse_args()
    evaluate(a.archive,a.annotations,a.model,a.output,a.per_class)

if __name__=="__main__":
    main()
