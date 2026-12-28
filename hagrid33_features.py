"""Shared normalized 2D one/two-hand frame features for HaGRIDv2 recognition."""
import numpy as np

GESTURES = tuple(sorted("""
call dislike fist four like mute grabbing grip ok one palm peace peace_inverted
rock point little_finger stop stop_inverted three three2 two_up two_up_inverted
middle_finger three3 three_gun thumb_index thumb_index2 holy timeout take_picture
xsign hand_heart hand_heart2 no_gesture
""".split()))
PAIR_GESTURES = frozenset(("thumb_index2", "holy", "timeout", "take_picture",
                           "xsign", "hand_heart", "hand_heart2"))
SINGLE_GESTURES = frozenset(GESTURES) - PAIR_GESTURES - {"no_gesture"}
FEATURE_COUNT = 176  # two 46-D hand slots + 84-D joint geometry
SCHEMA = "hagridv2_frame_xy_v1"
DEFAULT_THRESHOLD = .70


def valid_points(raw):
    try:
        pts = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if pts.shape != (21, 2) or not np.isfinite(pts).all():
        return None
    if np.any(pts < -.25) or np.any(pts > 1.25) or palm_scale(pts) < .002:
        return None
    return pts


def palm_scale(pts):
    return float(np.mean(np.linalg.norm(pts[[5, 9, 13, 17]] - pts[0], axis=1)))


def mirror(hands):
    return [h * [-1, 1] + [1, 0] for h in hands]


def frame_features(hands):
    """Screen-left to right, wrist-relative shape + absolute position + joint layout.

    Coordinates are the normalized image x/y from the released annotations or
    live MediaPipe. Never invent depth or missing hand/face landmarks.
    """
    if not 1 <= len(hands) <= 2:
        raise ValueError("one or two valid hands required")
    points = [valid_points(h) for h in hands]
    if any(p is None for p in points):
        raise ValueError("invalid landmark array")
    points.sort(key=lambda p: (p[0, 0], p[0, 1], p[:, 0].mean()))
    slots = []
    scales = []
    for p in points:
        s = palm_scale(p)
        scales.append(s)
        slots.append(np.r_[1., ((p - p[0]) / s).ravel(), p[0], np.log(s)])
    if len(points) == 1:
        slots.append(np.zeros(46))
        pair = np.zeros(84)
    else:
        center = np.mean([p[0] for p in points], axis=0)
        pair = ((np.stack(points) - center) / np.mean(scales)).ravel()
    return np.concatenate((*slots, pair)).astype(np.float32)


def decode_probabilities(classes, probabilities, hand_count, threshold=DEFAULT_THRESHOLD):
    """Reject low confidence and impossible two-hand classes; preview only."""
    p = np.asarray(probabilities)
    if not 0 <= threshold <= 1 or hand_count not in (1, 2):
        raise ValueError("invalid rejection settings")
    if p.shape != (len(classes),) or not np.isfinite(p).all():
        return "no_gesture", 0.
    best = int(np.argmax(p))
    label, score = str(classes[best]), float(p[best])
    if label not in GESTURES or score < threshold or (hand_count == 1 and label in PAIR_GESTURES):
        return "no_gesture", score
    return label, score


class NumpyMLP:
    """Inference-only MLP using portable numeric weights (no pickled objects)."""
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as d:
            if str(d["schema"]) != SCHEMA:
                raise ValueError("unexpected model schema")
            self.classes_=d["classes"]
            self.mean=d["mean"]
            self.scale=d["scale"]
            self.threshold=float(d["threshold"])
            self.weights=[d[f"w{i}"] for i in range(4)]
            self.biases=[d[f"b{i}"] for i in range(4)]
        self.n_features_in_=FEATURE_COUNT
        dims=(FEATURE_COUNT,192,128,64,len(GESTURES))
        if (len(self.classes_)!=len(GESTURES) or set(self.classes_)!=set(GESTURES)
                or self.mean.shape!=(FEATURE_COUNT,) or self.scale.shape!=(FEATURE_COUNT,)
                or np.any(self.scale<=0) or not 0<=self.threshold<=1
                or any(w.shape!=(dims[i],dims[i+1]) or b.shape!=(dims[i+1],)
                       for i,(w,b) in enumerate(zip(self.weights,self.biases)))
                or not all(np.isfinite(a).all() for a in [self.mean,self.scale,*self.weights,*self.biases])):
            raise ValueError("invalid MLP parameters")

    def predict_proba(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=FEATURE_COUNT or not np.isfinite(x).all():
            raise ValueError("invalid frame features")
        x=((x-self.mean)/self.scale).astype(np.float32)
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            x=x@w+b
            if i<len(self.weights)-1:
                x=np.maximum(x,0.)
        x=x-x.max(axis=1,keepdims=True)
        e=np.exp(x)
        return e/e.sum(axis=1,keepdims=True)
