#!/usr/bin/env python3
"""Train a 33-gesture + no_gesture MLP on original HaGRIDv2 2D annotations."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import random
import zipfile

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from hagrid33_features import (GESTURES, PAIR_GESTURES, FEATURE_COUNT, SCHEMA,
                               DEFAULT_THRESHOLD, valid_points, frame_features,
                               mirror, decode_probabilities)

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")
DATASET = "HaGRIDv2 official annotations_with_landmarks/annotations.zip"
SOURCE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"


def check_frame(row, expected):
    labels, landmarks, boxes = (row.get(k) for k in ("labels", "hand_landmarks", "bboxes"))
    if not all(isinstance(a, list) for a in (labels, landmarks, boxes)):
        return None
    if not len(labels) == len(landmarks) == len(boxes) or len(labels) not in (1, 2):
        return None
    if expected not in labels or any(label not in (expected, "no_gesture") for label in labels):
        return None
    if expected in PAIR_GESTURES and (labels != [expected, expected] or row.get("united_label") != [expected]):
        return None
    hands, detected_labels = [], []
    for label, raw, box in zip(labels, landmarks, boxes):
        p = valid_points(raw)
        try:
            x, y, w, h = map(float, box)
            if not np.isfinite([x, y, w, h]).all() or min(w, h) <= 0:
                p = None
            if p is not None:
                inside = ((p[:, 0] >= x-.2*w) & (p[:, 0] <= x+1.2*w) &
                          (p[:, 1] >= y-.2*h) & (p[:, 1] <= y+1.2*h))
                if inside.mean() < .70:
                    p = None
        except (TypeError, ValueError):
            p = None
        if p is None:
            if label == expected:
                return None
            continue
        hands.append(p)
        detected_labels.append(label)
    if not hands or (expected in PAIR_GESTURES and len(hands) != 2):
        return None
    return hands, detected_labels


def extract(archive_path, output, train_n, val_n, test_n, seed):
    if output.exists():
        raise FileExistsError(output)
    if min(train_n, val_n, test_n) < 2:
        raise ValueError("each split quota must be at least two")
    quotas = dict(zip(SPLITS, (train_n, val_n, test_n)))
    arrays = {s: {"x": [], "y": [], "n": []} for s in SPLITS}
    group_sets = {s: set() for s in SPLITS}
    image_sets = {s: set() for s in SPLITS}
    counts, skipped = {}, Counter()
    with zipfile.ZipFile(archive_path) as archive:
        for split in SPLITS:
            for i, label in enumerate(GESTURES):
                name = f"annotations/{split}/{label}.json"
                docs = json.loads(archive.read(name))
                rng = random.Random(f"{seed}:{split}:{label}")
                keys = list(docs)
                rng.shuffle(keys)
                count = 0
                for key in keys:
                    row = docs[key]
                    uid = row.get("user_id")
                    if not isinstance(uid, str) or not uid:
                        skipped["missing_subject"] += 1
                        continue
                    frm = check_frame(row, label)
                    if frm is None:
                        skipped["missing_or_unmatched_landmarks"] += 1
                        continue
                    hands, labels = frm
                    if key in image_sets[split]:
                        raise ValueError(f"duplicate image in {split}")
                    image_sets[split].add(key)
                    group_sets[split].add(hashlib.sha256(uid.encode()).hexdigest())
                    variants = [hands]
                    if split == "train":
                        variants.append(mirror(hands))
                        # If an incidental neutral hand disappears, the primary
                        # gesture remains; do not augment by dropping required hands.
                        if label not in PAIR_GESTURES and label != "no_gesture" and len(hands) == 2 and labels.count(label) == 1:
                            primary = [p for p, hand_label in zip(hands, labels) if hand_label == label]
                            variants.extend([primary, mirror(primary)])
                    for variant in variants:
                        arrays[split]["x"].append(frame_features(variant))
                        arrays[split]["y"].append(label)
                        arrays[split]["n"].append(len(variant))
                    count += 1
                    if count >= quotas[split]:
                        break
                if count < 2:
                    raise RuntimeError(f"insufficient usable annotations: {split}/{label}: {count}")
                counts[f"{split}/{label}"] = count
                if (i + 1) % 8 == 0 or i + 1 == len(GESTURES):
                    print(f"Extract {split}: {i+1}/{len(GESTURES)} classes", flush=True)
                del docs
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            if group_sets[a] & group_sets[b] or image_sets[a] & image_sets[b]:
                raise ValueError("official split overlap among sampled subjects or images")
    metadata = {"dataset": DATASET, "source": SOURCE, "feature_schema": SCHEMA,
                "seed": seed, "source_frames": counts, "skipped": dict(skipped),
                "unique_subjects": {s: len(g) for s, g in group_sets.items()},
                "subject_and_image_disjoint": True,
                "training_augmentation": "horizontal reflection; drop incidental neutral hand"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, **{f"{s}_{k}": np.asarray(v) for s, d in arrays.items()
                                 for k, v in d.items()}, metadata=json.dumps(metadata))
    print("Original frame counts:", {s: sum(v for k, v in counts.items() if k.startswith(s+"/")) for s in SPLITS}, flush=True)
    return metadata


def evaluate(model, x, y, n):
    p = model.predict_proba(x)
    raw = model.classes_[p.argmax(axis=1)]
    pred = np.asarray([decode_probabilities(model.classes_, prob, int(count))[0]
                       for prob, count in zip(p, n)])
    def metrics(guess):
        r = classification_report(y, guess, labels=GESTURES, output_dict=True, zero_division=0)
        return {"accuracy": float(accuracy_score(y, guess)), "macro_f1": r["macro avg"]["f1-score"],
                "per_class": {k: r[k] for k in GESTURES},
                "confusion_matrix": confusion_matrix(y, guess, labels=GESTURES).tolist()}
    return {"samples": len(y), "raw": metrics(raw), "thresholded": metrics(pred)}


def export_numeric(model, model_path):
    scaler=model.named_steps["standardscaler"]
    nn=model.named_steps["mlpclassifier"]
    arrays={f"w{i}":w for i,w in enumerate(nn.coefs_)}
    arrays.update({f"b{i}":b for i,b in enumerate(nn.intercepts_)})
    with model_path.open("xb") as f:
        np.savez_compressed(f,schema=SCHEMA,classes=model.classes_,threshold=DEFAULT_THRESHOLD,
                            mean=scaler.mean_,scale=scaler.scale_,**arrays)


def train(features_path, output_dir, seed):
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path, report_path = (output_dir / n for n in ("static_hagrid33_mlp.joblib", "evaluation.json"))
    numeric_path=output_dir/"static_hagrid33_mlp.npz"
    if model_path.exists() or report_path.exists() or numeric_path.exists():
        raise FileExistsError("refusing to overwrite model or report")
    with np.load(features_path, allow_pickle=False) as data:
        arrays = {s: tuple(data[f"{s}_{k}"] for k in ("x","y","n")) for s in SPLITS}
        meta = json.loads(str(data["metadata"]))
    if meta.get("feature_schema") != SCHEMA or not meta.get("subject_and_image_disjoint"):
        raise ValueError("unexpected feature dataset schema")
    for x,y,n in arrays.values():
        if x.shape != (len(y), FEATURE_COUNT) or len(n) != len(y) or not np.isfinite(x).all() or set(y) != set(GESTURES):
            raise ValueError("invalid features or incomplete class coverage")
    x,y,_ = arrays["train"]
    counts = Counter(y)
    weights = np.asarray([len(y)/(len(counts)*counts[label]) for label in y])
    model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(192,128,64),
                           activation="relu", solver="adam", alpha=.001, batch_size=256,
                           max_iter=100, random_state=seed, learning_rate_init=.001))
    print(f"Training {len(y):,} vectors across {len(GESTURES)} classes", flush=True)
    model.fit(x,y,mlpclassifier__sample_weight=weights)
    nn=model.named_steps["mlpclassifier"]
    report = {"metadata":meta, "classes":list(GESTURES), "features":FEATURE_COUNT,
              "hidden_layers":[192,128,64], "scikit_learn_version":sklearn.__version__,
              "training_vectors":len(y), "iterations":nn.n_iter_, "loss_curve":nn.loss_curve_,
              "threshold":DEFAULT_THRESHOLD, "limitations":[
                  "Evaluation is on released 2D landmarks, not full end-to-end webcam images.",
                  "No depth, face or shoulder inputs; mute vs one and foreshortened shapes may remain ambiguous.",
                  "Confidence is not calibrated, and a neutral fallback is not a safety guarantee.",
                  "No mapping to robot actions; two-hand poses require two detected hands."],
              "validation":evaluate(model,*arrays["val"]), "test":evaluate(model,*arrays["test"])}
    for s in ("validation","test"):
        r=report[s]
        print(f"{s}: n={r['samples']} raw={r['raw']['accuracy']:.4f} "
              f"thresholded={r['thresholded']['accuracy']:.4f} macroF1={r['thresholded']['macro_f1']:.4f}",flush=True)
    bundle={"schema":SCHEMA,"model":model,"threshold":DEFAULT_THRESHOLD}
    with model_path.open("xb") as f:
        joblib.dump(bundle,f,compress=3)
    export_numeric(model,numeric_path)
    with report_path.open("x") as f:
        json.dump(report,f,indent=2,default=float)
    print("Saved",model_path,flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    ex=sub.add_parser("extract")
    ex.add_argument("--archive",type=Path,required=True)
    ex.add_argument("--output",type=Path,default=HERE/"dataset_experiments"/"hagrid33_features.npz")
    ex.add_argument("--train-per-class",type=int,default=1000)
    ex.add_argument("--val-per-class",type=int,default=200)
    ex.add_argument("--test-per-class",type=int,default=300)
    ex.add_argument("--seed",type=int,default=42)
    tr=sub.add_parser("train")
    tr.add_argument("--features",type=Path,default=HERE/"dataset_experiments"/"hagrid33_features.npz")
    tr.add_argument("--output-dir",type=Path,default=HERE/"dataset_experiments"/"hagrid33_model")
    tr.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.cmd=="extract":
        extract(a.archive,a.output,a.train_per_class,a.val_per_class,a.test_per_class,a.seed)
    else:
        train(a.features,a.output_dir,a.seed)

if __name__=="__main__":
    main()
