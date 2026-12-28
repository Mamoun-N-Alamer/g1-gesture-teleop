#!/usr/bin/env python3
"""Webcam hand tracking and the static gesture classifier.

python gestures.py collect FIST     (or STOP, POINT, LIKE, SALUTE, PEACE, OTHER)
python gestures.py train
python gestures.py run              (classifier only, sends nothing)
python gestures.py test             (checks the feature math, no camera)
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import PredefinedSplit, cross_val_predict

HERE = Path(__file__).parent
TASK = HERE / "hand_landmarker.task"
DATA = HERE / "data"
CLASSIFIER = HERE / "static_gestures.joblib"

SHAPES = {
    "STOP": "open palm, fingers spread",
    "POINT": "index finger only",
    "LIKE": "thumbs up",
    "SALUTE": "flat hand, fingers together, thumb tucked",
    "PEACE": "V sign",
    "FIST": "closed fist",
    "OTHER": "relaxed, half-open, random (no closed fist)",
}
LABELS = tuple(SHAPES)
STAGES = (
    "right hand, facing camera",
    "right hand, tilt left and right",
    "left hand, facing camera",
    "left hand, tilt left and right",
    "either hand, closer and farther",
)
PER_STAGE = 30
MIN_DIFF = 0.10       # skip frames nearly identical to the last saved one
STAGE_PAUSE = 2.0     # seconds to change pose; nothing is recorded
from protocol import MIN_PROBA, SOFT_PROBA
from camera_source import add_camera_arguments, open_source
from static_mlp_adapter import MODEL as MLP_MODEL, NumpyMLP, classify_mlp, load_mlp, unmirror_landmarks


def features(hand, side, width, height):
    """21 landmarks -> 63 numbers, independent of position, size and which hand."""
    points = np.array([[p.x * width, p.y * height, p.z * width] for p in hand])
    points -= points[0]                             # wrist at origin
    points /= max(np.linalg.norm(points[9]), 1e-6)  # wrist to middle knuckle = 1
    if side == "Left":
        points[:, 0] *= -1                          # make both hands look alike
    return points.flatten()


def classify(model, sample):
    """Return the existing (label, confidence) contract for either classifier.

    The deployed MLP consumes the original, unmirrored normalized x/y
    landmarks. The old 63-D vector remains available for legacy training.
    """
    if isinstance(model, NumpyMLP):
        xy = sample.get("mlp_xy") if isinstance(sample, dict) else sample
        return classify_mlp(model, xy)
    vector = sample["vector"] if isinstance(sample, dict) else sample
    proba = model.predict_proba([vector])[0]
    best = proba.argmax()
    label, confidence = str(model.classes_[best]), float(proba[best])
    needed = SOFT_PROBA if label in ("LIKE", "SALUTE", "PEACE") else MIN_PROBA
    return (label if confidence >= needed else "OTHER"), confidence


def load_classifier():
    if not MLP_MODEL.exists():
        sys.exit(f"Missing deployed MLP: {MLP_MODEL}. Restore the model from this branch.")
    print("Static classifier: HaGRID33 MLP (existing gesture-training command mapping)", flush=True)
    return load_mlp(MLP_MODEL)


def camera_hands(camera_args=None):
    """Yield (frame, hands) until q is pressed. Draw on frame to show text.

    Each hand has: side ("Left"/"Right" as the user sees it), vector, wrist_x,
    wrist_y, plus pixel-space points for two-hand geometric gestures.
    """
    if not TASK.exists():
        sys.exit(f"Missing model file {TASK.name}. Run scripts/setup.sh.")
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(TASK)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    source = open_source(camera_args)
    stamp = -1
    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                frame = source.read()
                frame = cv2.flip(frame, 1)  # mirrored, selfie-style view
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                stamp = max(stamp + 1, int(time.monotonic() * 1000))
                result = landmarker.detect_for_video(image, stamp)
                height, width = frame.shape[:2]

                def px(p):
                    return (float(p.x * width), float(p.y * height))

                hands = []
                for hand, handedness in zip(result.hand_landmarks, result.handedness):
                    raw = handedness[0].category_name
                    side = "Right" if raw == "Left" else "Left"  # swapped on a mirrored image
                    wrist_px = px(hand[0])
                    mid_mcp_px = px(hand[9])
                    palm_px = float(np.hypot(mid_mcp_px[0] - wrist_px[0],
                                             mid_mcp_px[1] - wrist_px[1]))
                    hands.append({
                        "side": side,
                        "vector": features(hand, raw, width, height),
                        "mlp_xy": unmirror_landmarks(hand),
                        "wrist_x": float(hand[0].x),
                        "wrist_y": float(hand[0].y),
                        "wrist_px": wrist_px,
                        "thumb_px": px(hand[4]),
                        "index_px": px(hand[8]),
                        "mid_mcp_px": mid_mcp_px,
                        "palm_px": palm_px,
                    })
                    color = (255, 0, 0) if side == "Left" else (0, 0, 255)  # BGR: blue=Left, red=Right
                    for p in hand:
                        cv2.circle(frame, (int(p.x * width), int(p.y * height)), 4, color, -1)
                yield frame, hands
                cv2.imshow("gestures (q quits)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        try:
            source.close()
        finally:
            cv2.destroyAllWindows()


def show(frame, text, line=1):
    cv2.putText(frame, text, (10, 30 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def collect(label):
    if label not in LABELS:
        sys.exit(f"Label must be one of {LABELS}")
    total = PER_STAGE * len(STAGES)
    samples, stage, resume = [], 0, time.monotonic() + 3.0
    for frame, hands in camera_hands():
        now = time.monotonic()
        show(frame, f"{label}: {SHAPES[label]}")
        if now < resume:
            show(frame, f"Get ready ({resume - now:.1f}s): {STAGES[stage]}", 2)
            continue
        if hands:
            vector = hands[0]["vector"]
            if not samples or np.linalg.norm(vector - samples[-1]) >= MIN_DIFF:
                samples.append(vector)
                if len(samples) == total:
                    break
                if len(samples) % PER_STAGE == 0:
                    stage, resume = stage + 1, now + STAGE_PAUSE
        show(frame, f"{len(samples)}/{total} {STAGES[stage]} (keep moving a little)", 2)
    if len(samples) < total:
        sys.exit("Stopped early, nothing saved")
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{label}_{time.time_ns()}.npy"
    np.save(path, np.array(samples))
    print("Saved", path)


def train():
    x, y, fold = [], [], []
    for label in LABELS:
        files = sorted(DATA.glob(f"{label}_*.npy"))
        if len(files) < 2:
            sys.exit(f"Need at least 2 recordings of {label}, found {len(files)}")
        for number, file in enumerate(files):
            samples = np.load(file)
            x.extend(samples)
            y += [label] * len(samples)
            fold += [number] * len(samples)
    model = RandomForestClassifier(n_estimators=200, random_state=0)
    # Each recording is scored by a model that never saw it.
    predicted = cross_val_predict(model, x, y, cv=PredefinedSplit(fold))
    print(classification_report(y, predicted, digits=3))
    print("Rows = true, columns = predicted:", LABELS)
    print(confusion_matrix(y, predicted, labels=LABELS))
    joblib.dump(model.fit(x, y), CLASSIFIER)
    print("Saved", CLASSIFIER)


def run(camera_args=None):
    model = load_classifier()
    for frame, hands in camera_hands(camera_args):
        for line, hand in enumerate(hands, 1):
            label, confidence = classify(model, hand)
            show(frame, f"{hand['side']}: {label} {confidence:.2f}", line)


def test():
    points = np.random.default_rng(0).random((21, 3))
    hand = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in points]
    moved = [SimpleNamespace(x=p.x / 2 + 0.1, y=p.y / 2 + 0.2, z=p.z / 2) for p in hand]
    mirrored = [SimpleNamespace(x=1 - p.x, y=p.y, z=p.z) for p in hand]
    expected = features(hand, "Right", 640, 480)
    assert np.allclose(expected, features(moved, "Right", 640, 480))
    assert np.allclose(expected, features(mirrored, "Left", 640, 480))
    print("ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train")
    sub.add_parser("test")
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("label", type=str.upper, choices=LABELS)
    run_parser = sub.add_parser("run", help="Show classifications; no UDP or motion")
    add_camera_arguments(run_parser, allow_sdk=True)
    args = parser.parse_args()
    try:
        if args.command == "collect":
            collect(args.label)
        elif args.command == "run":
            run(args)
        else:
            {"train": train, "test": test}[args.command]()
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        sys.exit(f"Camera/recognition error: {error}")
