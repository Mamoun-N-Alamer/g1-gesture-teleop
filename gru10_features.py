"""Shared 10 Hz landmark sequence contract. No camera or robot dependencies."""
from collections import deque
from pathlib import Path
import re
import uuid
import numpy as np

FPS = 10
FRAMES = 20
SCHEMA = "g1_gru10_xy_z_v1"
CAPTURE_CLASSES = ("neutral", "wave", "clap", "hands_up", "swipe_up")
ZENODO_CLASSES = tuple(f"zenodo_{i:02}" for i in range(1, 28))
CLASSES = CAPTURE_CLASSES + ZENODO_CLASSES
SDK = {"wave": (26, "high wave"), "clap": (17, "clap"),
       "hands_up": (15, "hands up"), "swipe_up": (23, "right hand up")}
SHAPE = (FRAMES, 2, 21, 3)
FEATURES = 2 * (63 + 3 + 3 + 1 + 1) + 3 + 1
EMPTY = np.full((2, 21, 3), np.nan, dtype=np.float32)


def pack_hands(result, aspect):
    """Slots are MediaPipe handedness, not x-order (clapping hands can cross).
    Aspect scales y to the same coordinate units as x and relative z.
    """
    out = EMPTY.copy()
    hand_data = []
    for i, hand in enumerate(result.hand_landmarks):
        p = np.array([[q.x, q.y * aspect, q.z] for q in hand], np.float32)
        if p.shape != (21, 3) or not np.isfinite(p).all():
            continue
        if np.mean(np.linalg.norm(p[[5, 9, 13, 17], :2] - p[0, :2], axis=1)) < .003:
            continue
        if i >= len(result.handedness) or not result.handedness[i]:
            continue
        category = result.handedness[i][0]
        if category.category_name not in ("Left", "Right"):
            continue
        hand_data.append((float(category.score), int(category.category_name == "Right"), p))
    # If the classifier reports two hands as the same side, retain the more
    # confident one rather than silently swapping identity mid-gesture.
    for _, slot, p in sorted(hand_data, key=lambda v: v[0], reverse=True):
        if not np.isfinite(out[slot]).all():
            out[slot] = p
    return out


class Timeline:
    """Real time grid: distinct captured frames, never repeat stale landmarks.
    Missing time slots are NaN (including when the camera is below 10 FPS).
    A long gap clears history. The sample timestamp is capture arrival time.
    """
    def __init__(self):
        self.origin = None
        self.last = -1
        self.frames = deque(maxlen=FRAMES)
        self.times = deque(maxlen=FRAMES)

    def slot(self, now):
        if self.origin is None:
            return 0
        return int(np.floor((now - self.origin) * FPS + .5))

    def due(self, now):
        return self.origin is None or self.slot(now) > self.last

    def add(self, now, points):
        if not np.isfinite(now) or (self.times and now <= self.times[-1]):
            raise ValueError("timestamps must increase")
        points = np.asarray(points, dtype=np.float32)
        if points.shape != EMPTY.shape or np.isinf(points).any():
            raise ValueError("bad landmark frame")
        if self.origin is None:
            self.origin = now
        idx = self.slot(now)
        if idx <= self.last:
            return False
        if idx - self.last > 5:
            self.frames.clear()
            self.times.clear()
            self.origin = now
            self.last, idx = -1, 0
        for skipped in range(self.last + 1, idx):
            self.frames.append(EMPTY.copy())
            self.times.append(self.origin + skipped / FPS)
        self.frames.append(points.copy())
        self.times.append(now)
        self.last = idx
        return True

    def window(self):
        if len(self.frames) != FRAMES:
            return None
        return np.stack(self.frames)


def validate_clip(raw):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != SHAPE or np.isinf(raw).any():
        raise ValueError(f"expected {SHAPE} with NaN for absent hands")
    finite = np.isfinite(raw)
    if np.any(finite.any(axis=(2, 3)) != finite.all(axis=(2, 3))):
        raise ValueError("partially missing hand: use all NaN for absent hand")
    return raw


def observed(raw):
    return np.isfinite(raw).all(axis=(-2, -1))


def features(raw):
    """Per-hand local shape, camera-plane wrist trajectory, velocity and
    scale; inter-hand geometry. A stationary open palm has zero trajectory.
    Normalize using the whole causal window, never each frame's wrist position
    alone. No synthetic gestures or fabricated hand observations.
    """
    raw = validate_clip(raw)
    mask = observed(raw)
    x = np.zeros((FRAMES, FEATURES), np.float32)
    scales = []
    for k in range(2):
        ok = mask[:, k]
        p = raw[:, k]
        s = np.mean(np.linalg.norm(p[:, [5, 9, 13, 17], :2] - p[:, :1, :2], axis=-1), axis=1)
        scale = float(np.median(s[ok])) if ok.any() else 1.
        scale = max(.003, scale)
        scales.append(scale)
        if not ok.any():
            continue
        wrist = p[:, 0]
        # MediaPipe z is relative to the wrist, not camera depth.
        anchor = wrist[np.flatnonzero(ok)[0]]
        block = x[:, k*71:(k+1)*71]
        block[ok, :63] = ((p[ok] - wrist[ok, None, :]) / scale).reshape(-1, 63)
        block[ok, 63:66] = (wrist[ok] - anchor) / scale
        adjacent = ok[1:] & ok[:-1]
        block[np.flatnonzero(adjacent)+1, 66:69] = (wrist[1:][adjacent] - wrist[:-1][adjacent]) / scale
        block[ok, 69] = np.log(np.maximum(s[ok], .003) / scale)
        block[ok, 70] = 1.
    both = mask.all(axis=1)
    x[both, 142:145] = (raw[both, 1, 0] - raw[both, 0, 0]) / np.mean(scales)
    x[both, 144] = 0.  # z is wrist-local, not inter-hand depth
    x[both, 145] = 1.
    return np.clip(x, -12, 12)


def motion_stats(raw):
    """Diagnostic measured wrist range in palm lengths (no action prediction)."""
    output = []
    for k in range(2):
        p = raw[:, k]
        valid = np.isfinite(p).all(axis=(1, 2))
        if not valid.any():
            output.append((0, 0., 0., 0., 0.))
            continue
        p = p[valid]
        scale = max(.003, float(np.median(np.linalg.norm(p[:, 9, :2] - p[:, 0, :2], axis=1))))
        # A wave can rotate around the wrist: show middle-fingertip range too.
        output.append((len(p), float(np.ptp(p[:, 0, 0])/scale),
                       float(np.ptp(p[:, 12, 0])/scale),
                       float(np.ptp(p[:, 0, 1])/scale),
                       float(np.ptp(p[:, 12, 1])/scale)))
    return output


def save_clip(root, raw, label, group, source):
    if label not in CLASSES or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", group):
        raise ValueError("invalid class/group; group must be a pseudonymous alphanumeric ID")
    raw = validate_clip(raw)
    if label == "neutral" and np.count_nonzero(observed(raw).any(axis=1)) < 10:
        raise ValueError("neutral: show at least one hand in 10 frames; no-hand is already rejected")
    if label != "neutral":
        count = observed(raw).sum(axis=1)
        needed = 2 if label in ("clap", "hands_up") else 1
        if np.count_nonzero(count >= needed) < 14:
            raise ValueError(f"{label}: fewer than 14 usable frames with {needed} hand(s)")
    dest = Path(root) / group / label
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (uuid.uuid4().hex + ".npz")
    np.savez_compressed(path, schema=SCHEMA, fps=FPS, points=raw, label=label,
                        group=group, source=source)
    return path


def read_clip(path):
    with np.load(path, allow_pickle=False) as d:
        if str(d["schema"]) != SCHEMA or int(d["fps"]) != FPS:
            raise ValueError("wrong clip schema/FPS")
        raw = validate_clip(d["points"])
        label, group, source = str(d["label"]), str(d["group"]), str(d["source"])
    if label not in CLASSES or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", group):
        raise ValueError("invalid class/group")
    if source not in ("webcam", "g1", "g1-sdk", "annotated_video"):
        raise ValueError("unknown provenance")
    return raw, label, group, source


class NumpyGRU:
    """Portable inference for PyTorch GRU (reset, update, new gate order)."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            if str(d["schema"]) != SCHEMA or int(d["frames"]) != FRAMES:
                raise ValueError("wrong GRU bundle")
            self.classes = tuple(str(v) for v in d["classes"])
            self.mean, self.std = d["mean"], d["std"]
            self.wi, self.wh, self.bi, self.bh = (d[k] for k in ("wi","wh","bi","bh"))
            self.wo, self.bo = d["wo"], d["bo"]
        h = self.wh.shape[1]
        if (len(set(self.classes)) != len(self.classes) or "neutral" not in self.classes
                or not set(self.classes) <= set(CLASSES) or h != 64):
            raise ValueError("invalid GRU classes/hidden size")
        arrays = (self.mean,self.std,self.wi,self.wh,self.bi,self.bh,self.wo,self.bo)
        shapes = ((FEATURES,), (FEATURES,), (3*h, FEATURES), (3*h,h), (3*h,), (3*h,),
                  (len(self.classes),h), (len(self.classes),))
        if any(a.shape != s or not np.isfinite(a).all() for a,s in zip(arrays,shapes)) or np.any(self.std <= 0):
            raise ValueError("invalid GRU parameters")

    def predict(self, raw):
        x = (features(raw)-self.mean)/self.std
        h = np.zeros(self.wh.shape[1], np.float32)
        def sigmoid(v):
            return 1/(1+np.exp(-np.clip(v,-40,40)))
        for v in x:
            ir, iz, inn = np.split(self.wi@v+self.bi, 3)
            hr, hz, hn = np.split(self.wh@h+self.bh, 3)
            r, z = sigmoid(ir+hr), sigmoid(iz+hz)
            h = (1-z)*np.tanh(inn+r*hn)+z*h
        logits = self.wo@h+self.bo
        p = np.exp(logits-logits.max())
        return p/p.sum()
