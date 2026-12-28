#!/usr/bin/env python3
"""Train a static MLP candidate for offline gesture recognition experiments."""
import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_expanded import (
    HERE, LABELS, DEFAULT_OUTPUT, check_features, load_public, load_local, evaluate,
)

DEFAULT_DIR = HERE / "dataset_experiments" / "mlp_model"
ARCHITECTURE = (128, 64)


def split_local(folder, seed):
    """Preserve the previous test recordings, reserve one training file per class."""
    _, _, test_x, test_y, train_names, test_names = load_local(folder, seed)
    fit_names, calibration_names = [], []
    for label in LABELS:
        names = [name for name in train_names if name.startswith(label + "_")]
        if len(names) < 2:
            raise ValueError(f"{label}: need at least two non-test recordings")
        fit_names.extend(names[1:])
        calibration_names.append(names[0])
    if (set(fit_names) & set(calibration_names) or set(fit_names) & set(test_names)
            or set(calibration_names) & set(test_names)):
        raise ValueError("local recording leakage")

    def read(names):
        arrays = [check_features(np.load(folder / name, allow_pickle=False)) for name in names]
        labels = np.concatenate([np.repeat(name.split("_", 1)[0], len(arr))
                                 for name, arr in zip(names, arrays)])
        return np.vstack(arrays), labels

    return read(fit_names), read(calibration_names), (test_x, test_y), {
        "fit": fit_names, "calibration": calibration_names, "test": test_names,
    }


def create_mlp(seed):
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=ARCHITECTURE, activation="relu",
                      solver="adam", alpha=0.001, max_iter=150, random_state=seed),
    )


def train(public_path, local_dir, output_dir, seed=42):
    # All candidates have the same isolated fit, calibration and test recordings.
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: output_dir / name for name in (
        "static_gestures_mlp.joblib", "static_gestures_mlp_calibrated.joblib", "evaluation.json")}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError("candidate output already exists; choose a new --output-dir")
    px, py, split, people, metadata = load_public(public_path)
    (lx, ly), (cx, cy), (tx, ty), recording_sets = split_local(local_dir, seed)
    fit_mask, cal_mask, test_mask = (split == s for s in ("train", "val", "test"))
    fit_x = np.vstack((px[fit_mask], lx))
    fit_y = np.concatenate((py[fit_mask], ly))
    cal_x = np.vstack((px[cal_mask], cx))
    cal_y = np.concatenate((py[cal_mask], cy))
    print("Fit:", len(fit_y), dict(Counter(fit_y)), "Calibration:", len(cal_y), flush=True)
    mlp = create_mlp(seed)
    mlp.fit(fit_x, fit_y)
    # Sigmoid calibration uses ONLY separately reserved public subjects/local files.
    calibrated = CalibratedClassifierCV(FrozenEstimator(mlp), method="sigmoid")
    calibrated.fit(cal_x, cal_y)
    # Refit RF on exactly the same fit data as the MLP for a fair comparison.
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                random_state=seed, n_jobs=-1)
    rf.fit(fit_x, fit_y)
    results = {}
    for name, model in (("random_forest", rf), ("mlp", mlp), ("mlp_calibrated", calibrated)):
        results[name] = {
            "public_test": evaluate(model, px[test_mask], py[test_mask]),
            "local_test": evaluate(model, tx, ty),
        }
        for source, result in results[name].items():
            r = result["runtime_thresholds"]
            fist = r["stop_and_fist_shape_errors"]["FIST"]
            print(f"{name} {source}: raw={result['raw']['accuracy']:.4f} "
                  f"thresholded={r['accuracy']:.4f} macroF1={r['macro_f1_present_classes']:.4f} "
                  f"FIST FP={fist['false_positives']}/{fist['negative_samples']} "
                  f"FN={fist['false_negative']}/{fist['positive_samples']}", flush=True)
    net = mlp.named_steps["mlpclassifier"]
    report = {
        "experiment_only": True, "seed": seed, "scikit_learn_version": sklearn.__version__,
        "import_metadata": metadata, "input_features": 63, "hidden_layers": list(ARCHITECTURE),
        "training_iterations": int(net.n_iter_), "final_loss": float(net.loss_),
        "loss_curve": [float(value) for value in net.loss_curve_],
        "fit_samples": int(len(fit_y)), "calibration_samples": int(len(cal_y)),
        "fit_class_counts": dict(Counter(fit_y)), "calibration_class_counts": dict(Counter(cal_y)),
        "public_split_samples": {s: int(np.sum(split == s)) for s in ("train", "val", "test")},
        "public_split_subjects": {s: len(people[s]) for s in people},
        "local_recordings": recording_sets,
        "limitations": [
            "Public HaGRID evaluation is subject-disjoint within the available dataset.",
            "Local evaluation is recording-disjoint, not person-disjoint.",
            "Test partitions were used in earlier model comparisons; not a fresh independent confirmation.",
            "Calibration is not a guarantee of confidence reliability under domain shift.",
            "STOP is the legacy open-palm shape label, not a robot command.",
            "Offline metrics cannot certify physical robot safety or temporal behavior.",
            "The production classifier and command logic are unchanged.",
        ],
        "results": results,
    }
    for filename, model in (("static_gestures_mlp.joblib", mlp),
                            ("static_gestures_mlp_calibrated.joblib", calibrated)):
        with paths[filename].open("xb") as handle:
            joblib.dump(model, handle, compress=3)
    with paths["evaluation.json"].open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=lambda value: int(value))
        handle.write("\n")
    print("Offline candidates saved. Active classifier unchanged.", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--local-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        train(args.public, args.local_dir, args.output_dir, args.seed)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Training error: {exc}\n")


if __name__ == "__main__":
    main()
