#!/usr/bin/env python3
"""Train and evaluate a separate experimental model; no robot or UDP access."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import sklearn
from protocol import MIN_PROBA, SOFT_PROBA
from dataset_import import DEFAULT_OUTPUT, PUBLIC_LABELS, SPLITS

HERE = Path(__file__).resolve().parent
LABELS = ("STOP", "POINT", "LIKE", "SALUTE", "PEACE", "FIST", "OTHER")
DEFAULT_MODEL = HERE / "static_gestures.joblib"
DEFAULT_DIR = HERE / "dataset_experiments" / "expanded_model"


def check_features(x):
    x = np.array(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 63 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected nonempty finite (n,63) feature matrix")
    return x


def load_public(path):
    with np.load(path, allow_pickle=False) as data:
        x = check_features(data["x"])
        y, groups, split, origins = (data[key] for key in ("y", "group", "split", "origin"))
        metadata = json.loads(str(data["metadata"]))
    if any(a.shape != (len(x),) for a in (y, groups, split, origins)):
        raise ValueError("public features and metadata lengths differ")
    if not set(y).issubset(PUBLIC_LABELS) or set(split) != set(SPLITS):
        raise ValueError("unexpected public labels or split")
    if len(set(origins)) != len(origins):
        raise ValueError("duplicate source hand annotations")
    group_sets = {s: set(groups[split == s]) for s in SPLITS}
    if any(group_sets[a] & group_sets[b] for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]):
        raise ValueError("public subject leakage between splits")
    if any(set(y[split == s]) != set(PUBLIC_LABELS) for s in SPLITS):
        raise ValueError("all public classes must occur in every split")
    return x, y, split, group_sets, metadata


def load_local(folder, seed):
    """Hold out complete recordings, NOT individual frames.

    Existing data has no participant IDs, so this is a recording-disjoint
    diagnostic only. Do not advertise it as person-disjoint evaluation.
    """
    rng = random.Random(seed)
    train_x, train_y, test_x, test_y = [], [], [], []
    train_names, test_names = [], []
    for label in LABELS:
        paths = sorted(folder.glob(f"{label}_*.npy"))
        if len(paths) < 2:
            raise ValueError(f"need at least two local recordings of {label}, found {len(paths)}")
        rng.shuffle(paths)
        heldout = max(1, round(len(paths) * .2))
        for i, path in enumerate(paths):
            arr = check_features(np.load(path, allow_pickle=False))
            if i < heldout:
                test_x.append(arr)
                test_y.extend([label] * len(arr))
                test_names.append(path.name)
            else:
                train_x.append(arr)
                train_y.extend([label] * len(arr))
                train_names.append(path.name)
    return (np.concatenate(train_x), np.asarray(train_y), np.concatenate(test_x),
            np.asarray(test_y), train_names, test_names)


def predict_with_rejection(model, x):
    """Same confidence thresholds as gestures.classify; vectorized for evaluation."""
    proba = model.predict_proba(x)
    best = np.argmax(proba, axis=1)
    labels = np.asarray(model.classes_)[best]
    confidence = proba[np.arange(len(x)), best]
    threshold = np.where(np.isin(labels, ("LIKE", "SALUTE", "PEACE")), SOFT_PROBA, MIN_PROBA)
    return labels, np.where(confidence >= threshold, labels, "OTHER")


def score(y, predicted):
    present = [label for label in LABELS if label in set(y)]
    report = classification_report(y, predicted, labels=present,
                                   output_dict=True, zero_division=0)
    errors = {}
    for label in ("STOP", "FIST"):
        negative = y != label
        positive = y == label
        errors[label] = {
            "false_positives": int(np.sum(negative & (predicted == label))),
            "negative_samples": int(np.sum(negative)),
            "false_negative": int(np.sum(positive & (predicted != label))),
            "positive_samples": int(np.sum(positive)),
        }
    return {"accuracy": float(accuracy_score(y, predicted)),
            "macro_f1_present_classes": float(report["macro avg"]["f1-score"]),
            "per_class": {label: report[label] for label in present},
            "confusion_matrix_labels": list(LABELS),
            "confusion_matrix": confusion_matrix(y, predicted, labels=LABELS).tolist(),
            "stop_and_fist_shape_errors": errors}


def evaluate(model, x, y):
    raw, rejected = predict_with_rejection(model, x)
    return {"samples": len(y), "raw": score(y, raw),
            "runtime_thresholds": score(y, rejected)}


def train(public_path, local_dir, output_dir, baseline, seed, trees=200):
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "static_gestures_candidate.joblib"
    report_path = output_dir / "evaluation.json"
    if model_path.exists() or report_path.exists():
        raise FileExistsError("output already exists; choose a new --output-dir")
    if trees < 1:
        raise ValueError("trees must be positive")
    px, py, split, people, metadata = load_public(public_path)
    lx, ly, local_test_x, local_test_y, train_recordings, test_recordings = load_local(local_dir, seed)
    train_mask = split == "train"
    train_x = np.vstack((px[train_mask], lx))
    train_y = np.concatenate((py[train_mask], ly))
    print(f"Training with {len(train_y):,} samples: {dict(Counter(train_y))}", flush=True)
    candidate = RandomForestClassifier(n_estimators=trees, random_state=seed,
                                       class_weight="balanced_subsample", n_jobs=-1)
    candidate.fit(train_x, train_y)
    val = split == "val"
    test = split == "test"
    report = {
        "experiment_only": True,
        "seed": seed, "trees": trees, "class_weight": "balanced_subsample",
        "scikit_learn_version": sklearn.__version__,
        "import_metadata": metadata,
        "training_samples": int(len(train_y)),
        "training_class_counts": dict(Counter(train_y)),
        "public_split_samples": {s: int(np.sum(split == s)) for s in SPLITS},
        "public_split_subjects": {s: len(people[s]) for s in SPLITS},
        "local_train_recordings": train_recordings,
        "local_test_recordings": test_recordings,
        "limitations": [
            "Public evaluation is subject-disjoint within this HaGRID sample.",
            "Local evaluation is recording-disjoint; subject identities are unavailable.",
            "The existing baseline has seen local recordings; compare it only on public holdout.",
            "STOP is the legacy open-palm shape label; no command mapping is changed.",
            "Static image metrics do not validate temporal gesture behavior, actual G1 camera performance, or physical safety.",
            "No automatic promotion or deployment; candidate must stay offline until separately validated.",
        ],
        "candidate_public_val": evaluate(candidate, px[val], py[val]),
        "candidate_public_test": evaluate(candidate, px[test], py[test]),
        "candidate_local_test": evaluate(candidate, local_test_x, local_test_y),
    }
    if baseline is not None:
        # Only load a trusted local joblib file; pickle loading can execute code.
        old = joblib.load(baseline)
        if set(old.classes_) != set(LABELS) or old.n_features_in_ != 63:
            raise ValueError("baseline is not the expected trusted 7-class G1 model")
        report["baseline_public_test"] = evaluate(old, px[test], py[test])
    for name, result in report.items():
        if isinstance(result, dict) and "runtime_thresholds" in result:
            print(f"{name}: accuracy={result['runtime_thresholds']['accuracy']:.3f}, "
                  f"macro F1={result['runtime_thresholds']['macro_f1_present_classes']:.3f}, "
                  f"n={result['samples']}", flush=True)
    # Path is explicitly separate from the filename used by commands.py.
    with model_path.open("xb") as handle:
        joblib.dump(candidate, handle)
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=lambda value: int(value))
        handle.write("\n")
    print(f"Candidate: {model_path}\nReport: {report_path}\nActive model unchanged.", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--local-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=200)
    args = parser.parse_args()
    try:
        train(args.public, args.local_dir, args.output_dir,
              None if args.no_baseline else args.baseline, args.seed, args.trees)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Training error: {exc}\n")


if __name__ == "__main__":
    main()
