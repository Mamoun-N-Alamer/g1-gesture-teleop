#!/usr/bin/env python3
"""Import annotated HaGRID 30K images as G1-compatible, offline-only features.

Keeps legacy static labels (STOP means spread palm, NOT a robot action).
Reads directly from the original ZIP; never changes data/ or the active model.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "dataset_experiments" / "hagrid_features.npz"
# 'stop' (fingers together) may overlap our SALUTE pose; deliberately exclude it.
# No automatic mapping for unfamiliar poses, motion, or two-hand combinations.
LABEL_MAP = {
    "palm": "STOP", "one": "POINT", "like": "LIKE", "peace": "PEACE",
    "fist": "FIST", "no_gesture": "OTHER",
}
PUBLIC_LABELS = tuple(sorted(set(LABEL_MAP.values())))
SPLITS = ("train", "val", "test")


def group_id(subject):
    return hashlib.sha256(("hagrid:" + subject).encode()).hexdigest()


def subject_split(group, seed):
    # Independent of gesture, source folder, and iteration order.
    value = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:12], 16)
    fraction = value / (16 ** 12)
    return "train" if fraction < .70 else "val" if fraction < .85 else "test"


def split_limits(n):
    if n < 10:
        raise ValueError("at least 10 samples per class required")
    val = max(1, round(n * .15))
    return {"train": n - 2 * val, "val": val, "test": val}


def valid_box(box):
    """Return a clipped normalized xyxy box, or None for invalid annotations."""
    try:
        x, y, w, h = map(float, box)
    except (TypeError, ValueError):
        return None
    if not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
        return None
    clipped = (max(0., x), max(0., y), min(1., x + w), min(1., y + h))
    if clipped[2] - clipped[0] <= 0 or clipped[3] - clipped[1] <= 0:
        return None
    return clipped


def records(archive, seed):
    """Join source images and annotations by folder AND image ID, then shuffle."""
    images = {}
    annotations = {}
    for name in archive.namelist():
        p = PurePosixPath(name)
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.parent.name.startswith("train_val_"):
            key = (p.parent.name.removeprefix("train_val_"), p.stem)
            if key in images:
                raise ValueError(f"duplicate archive image: {key}")
            images[key] = name
        elif p.parent.name == "ann_train_val" and p.suffix == ".json":
            annotations[p.stem] = name
    if not images or not annotations:
        raise ValueError("expected original HaGRID 30K ZIP with ann_train_val and train_val_* folders")
    rows = []
    counts = Counter()
    for source_class, annotation in sorted(annotations.items()):
        docs = json.loads(archive.read(annotation))
        for image_id, row in docs.items():
            path = images.get((source_class, image_id))
            if path is None:
                continue  # annotation files include images outside the 30K subset
            subject = row.get("user_id")
            boxes, labels = row.get("bboxes"), row.get("labels")
            if not isinstance(subject, str) or not subject.strip():
                counts["missing_subject"] += 1
                continue
            if not isinstance(boxes, list) or not isinstance(labels, list) or len(boxes) != len(labels):
                counts["invalid_annotations"] += 1
                continue
            group = group_id(subject)
            split = subject_split(group, seed)
            for index, (box, raw_label) in enumerate(zip(boxes, labels)):
                label = LABEL_MAP.get(raw_label)
                if label is None:
                    continue
                box = valid_box(box)
                if box is None:
                    counts["invalid_bbox"] += 1
                    continue
                rows.append((path, index, box, label, group, split, raw_label))
    random.Random(seed).shuffle(rows)
    return rows, counts


def mirrored_crop(box, width, height, padding=.35):
    """Pixel crop and mirrored target box in crop-normalized coordinates."""
    x1, y1, x2, y2 = box
    px, py = x1 * width, y1 * height
    qx, qy = x2 * width, y2 * height
    pad = padding * max(qx - px, qy - py)
    x0, y0 = max(0, int(px - pad)), max(0, int(py - pad))
    x3, y3 = min(width, int(np.ceil(qx + pad))), min(height, int(np.ceil(qy + pad)))
    cw, ch = x3 - x0, y3 - y0
    if cw < 8 or ch < 8:
        return None
    target = (1 - (qx - x0) / cw, (py - y0) / ch,
              1 - (px - x0) / cw, (qy - y0) / ch)
    return (x0, y0, x3, y3), target


def matching_hand(landmarks, target):
    """Only accept an unambiguous detected hand inside the annotated hand box."""
    x1, y1, x2, y2 = target
    dx, dy = .12 * (x2 - x1), .12 * (y2 - y1)
    matches = []
    for i, hand in enumerate(landmarks):
        pts = np.array([[p.x, p.y, p.z] for p in hand])
        if pts.shape != (21, 3) or not np.isfinite(pts).all():
            continue
        inside = ((pts[:, 0] >= x1 - dx) & (pts[:, 0] <= x2 + dx)
                  & (pts[:, 1] >= y1 - dy) & (pts[:, 1] <= y2 + dy))
        center = pts[:, :2].mean(axis=0)
        if (inside.mean() >= .75 and x1 <= center[0] <= x2
                and y1 <= center[1] <= y2):
            matches.append(i)
    return matches[0] if len(matches) == 1 else None


class Extractor:
    def __init__(self):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        from gestures import features, TASK, LABELS
        if not set(PUBLIC_LABELS).issubset(LABELS):
            raise RuntimeError("import labels do not match gestures.py")
        self.cv2, self.mp, self.features = cv2, mp, features
        if not TASK.is_file():
            raise FileNotFoundError(TASK)
        self.detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(TASK)),
                running_mode=vision.RunningMode.IMAGE, num_hands=2))

    def close(self):
        self.detector.close()

    def extract(self, image_bytes, box):
        cv2 = self.cv2
        frame = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        h, w = frame.shape[:2]
        crop = mirrored_crop(box, w, h)
        if crop is None:
            return None
        (x0, y0, x3, y3), target = crop
        # Mirroring and raw MediaPipe handedness exactly match gestures.camera_hands.
        rgb = cv2.cvtColor(cv2.flip(frame[y0:y3, x0:x3], 1), cv2.COLOR_BGR2RGB)
        # Upscale small crops while preserving aspect ratio (features uses pixel units).
        h, w = rgb.shape[:2]
        if max(h, w) < 224:
            size = 224 / max(h, w)
            rgb = cv2.resize(rgb, (round(w * size), round(h * size)), interpolation=cv2.INTER_LINEAR)
            h, w = rgb.shape[:2]
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                    data=np.ascontiguousarray(rgb)))
        index = matching_hand(result.hand_landmarks, target)
        if index is None or index >= len(result.handedness):
            return None
        handed = result.handedness[index]
        if not handed or handed[0].category_name not in ("Left", "Right"):
            return None
        vector = self.features(result.hand_landmarks[index], handed[0].category_name, w, h)
        if vector.shape != (63,) or not np.isfinite(vector).all():
            return None
        # Reject degenerate wrist-to-middle-knuckle normalization.
        if not np.isclose(np.linalg.norm(vector.reshape(21, 3)[9]), 1., atol=1e-5):
            return None
        return vector


def import_archive(path, output, per_class=1000, other=1500, seed=42):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}; use a new --output path")
    quotas = {(label, split): n for label in PUBLIC_LABELS
              for split, n in split_limits(other if label == "OTHER" else per_class).items()}
    with zipfile.ZipFile(path) as archive:
        rows, skipped = records(archive, seed)
        print(f"Found {len(rows):,} eligible hand annotations; target {sum(quotas.values()):,}", flush=True)
        counts = Counter()
        xs, ys, groups, splits, origins = [], [], [], [], []
        extractor = Extractor()
        try:
            for path_in_zip, index, box, label, group, split, raw in rows:
                key = (label, split)
                if counts[key] >= quotas[key]:
                    continue
                vector = extractor.extract(archive.read(path_in_zip), box)
                if vector is None:
                    skipped["undetected_or_ambiguous"] += 1
                    continue
                xs.append(vector)
                ys.append(label)
                groups.append(group)
                splits.append(split)
                origins.append(f"{PurePosixPath(path_in_zip).stem}:{index}:{raw}")
                counts[key] += 1
                if len(xs) % 250 == 0:
                    print(f"Accepted {len(xs):,} samples", flush=True)
                if all(counts[k] >= target for k, target in quotas.items()):
                    break
        finally:
            extractor.close()
    for label in PUBLIC_LABELS:
        print(label, {s: counts[label, s] for s in SPLITS}, flush=True)
    print("Skipped:", dict(skipped), flush=True)
    if any(counts[k] == 0 for k in quotas):
        raise RuntimeError("one or more class/split cells are empty; no output written")
    if any(counts[k] < quotas[k] for k in quotas):
        print("WARNING: fewer valid samples than requested in some cells", flush=True)
    metadata = {"dataset": "cj-mills/hagrid-sample-30k-384p",
                "label_map": LABEL_MAP, "seed": seed,
                "quotas": {f"{k[0]}/{k[1]}": v for k, v in quotas.items()},
                "skipped": dict(skipped), "mediapipe_version": extractor.mp.__version__,
                "opencv_version": extractor.cv2.__version__, "feature_pipeline": "gestures.features + mirrored annotated crop"}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create avoids overwriting a previous import.
    with output.open("xb") as handle:
        np.savez_compressed(handle, x=np.asarray(xs, dtype=np.float64), y=np.asarray(ys),
                            group=np.asarray(groups), split=np.asarray(splits),
                            origin=np.asarray(origins), metadata=json.dumps(metadata))
    print(f"Saved {len(xs):,} feature vectors: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--other", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        import_archive(args.archive, args.output, args.per_class, args.other, args.seed)
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Import error: {exc}\n")


if __name__ == "__main__":
    main()
