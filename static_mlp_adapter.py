"""HaGRID33 MLP recognition adapter for the existing gesture-training interpreter.

Only perception changes. Map the model's winning single-hand class to the
original seven labels; do not introduce new action IDs or motion rules.
"""
from pathlib import Path

import numpy as np

from hagrid33_features import NumpyMLP, decode_probabilities, frame_features, valid_points
from protocol import MIN_PROBA, SOFT_PROBA

MODEL = Path(__file__).resolve().parent / "dataset_experiments/hagrid33_model/static_hagrid33_mlp.npz"

# Preserve the source branch's original gesture meanings (not the experimental
# SDK mapping). HaGRID "stop" is the fingers-together SALUTE shape; "palm" is
# the source branch's spread-palm STOP request.
CLASS_MAP = {
    "palm": "STOP",
    "one": "POINT",
    "point": "POINT",
    "like": "LIKE",
    "stop": "SALUTE",
    "peace": "PEACE",
    "fist": "FIST",
}
SOFT_LABELS = ("LIKE", "SALUTE", "PEACE")


def unmirror_landmarks(hand):
    """Convert the friend's selfie-mirrored detector coordinates to raw x/y."""
    return np.asarray([[1.0-p.x, p.y] for p in hand],dtype=np.float64)


def load_mlp(path=MODEL):
    return NumpyMLP(path)


def classify_mlp(model, points):
    """Existing uppercase label/confidence. Unsupported winners stay OTHER."""
    xy=valid_points(points)
    if xy is None:
        return "OTHER",0.0
    probabilities=model.predict_proba([frame_features([xy])])[0]
    label,confidence=decode_probabilities(model.classes_,probabilities,1,threshold=0.)
    mapped=CLASS_MAP.get(label,"OTHER")
    needed=SOFT_PROBA if mapped in SOFT_LABELS else MIN_PROBA
    return (mapped if confidence>=needed else "OTHER"),confidence
