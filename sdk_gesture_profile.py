"""Unitree G1 preset gesture candidates. Pure preview logic; never calls the SDK."""
from dataclasses import dataclass
import math
from wave_detector import WaveDetector

# Names and IDs verified against Unitree's public G1 arm action client.
SDK_ACTIONS = {
    11: "two-hand kiss", 12: "left kiss", 13: "right kiss",
    15: "hands up", 17: "clap", 18: "high five", 19: "hug",
    20: "heart", 21: "right heart", 22: "reject", 23: "right hand up",
    24: "x-ray", 25: "face wave", 26: "high wave", 27: "shake hand",
    99: "release arm",
}
# Only winning classes are considered. All other classes remain negatives.
SINGLE = {
    "fist": 99,
    "one": 23, "point": 23,
    "peace": 17,
    "stop": 18,  # HaGRID flat hand; NOT spread palm or STOP request
    "ok": 21,
    "dislike": 22,
    "call": 25,
    "grip": 27,
}
PAIR = {"holy": 11, "hand_heart": 20, "hand_heart2": 20, "xsign": 24}
TRIGGERS = {
    11: "Holy (palms together)",
    12: "Mute on LEFT of mirrored preview",
    13: "Mute on RIGHT of mirrored preview",
    15: "Two peace signs",
    17: "One peace sign",
    18: "One flat palm, fingers together (HaGRID stop)",
    19: "Two spread palms held wide apart",
    20: "Two-hand heart / heart 2",
    21: "OK sign",
    22: "Thumbs down",
    23: "Index up / point",
    24: "Crossed hands (X-sign)",
    25: "Call / shaka sign",
    26: "One spread palm waving side to side",
    27: "Grip (pinched fingers)",
    99: "One closed fist (release candidate, NOT emergency stop)",
}
MIN_HOLD = .35
MIN_FRAMES = 3
MAX_GAP = .25
# Keep a still palm neutral. Center dead zone prevents kiss side ambiguity.
LEFT_ZONE = .42
RIGHT_ZONE = .58
HUG_MIN_SPAN = .50
HUG_MAX_DY = .25


@dataclass(frozen=True)
class Candidate:
    action_id: int
    confidence: float

    @property
    def name(self):
        return SDK_ACTIONS[self.action_id]


def confident(label, probability, threshold):
    return (isinstance(label,str) and math.isfinite(probability)
            and threshold <= probability <= 1 and label != "no_gesture")


def candidate_for_frame(hands, frame_prediction, individual_predictions, threshold=.80):
    """Stateless mapping. A wave is handled only by the temporal interpreter.

    hands are 21x2 normalized raw (unmirrored) MediaPipe coordinates. Single
    preview side is explicit screen position, not anatomical handedness.
    No lower-ranked class can be promoted after rejection.
    """
    n = len(hands)
    if n not in (1,2) or len(individual_predictions) != n:
        return None
    label, probability = frame_prediction
    if n == 1:
        if not confident(label, probability, threshold):
            return None
        if label in SINGLE:
            return Candidate(SINGLE[label], probability)
        if label == "mute":
            display_x = 1. - float(hands[0][0,0])
            if display_x <= LEFT_ZONE:
                return Candidate(12, probability)
            if display_x >= RIGHT_ZONE:
                return Candidate(13, probability)
        return None
    if label in PAIR and confident(label, probability, threshold):
        return Candidate(PAIR[label], probability)
    # Any other recognized two-hand class is explicitly ignored. Do not
    # reinterpret half of an unsupported pair as an unrelated action.
    if label in ("thumb_index2","timeout","take_picture") and confident(label, probability, threshold):
        return None
    (left, pl), (right, pr) = individual_predictions
    if not (confident(left, pl, threshold) and confident(right, pr, threshold)):
        return None
    # Double peace and double spread palm do not exist as frame classes in
    # HaGRIDv2. Require two confident independent classifications instead.
    score = min(pl, pr)
    if left == right == "peace":
        return Candidate(15, score)
    if left == right == "palm":
        dx = abs(float(hands[0][0,0] - hands[1][0,0]))
        dy = abs(float(hands[0][0,1] - hands[1][0,1]))
        if dx >= HUG_MIN_SPAN and dy <= HUG_MAX_DY:
            return Candidate(19, score)
    return None


class Preview:
    """Hold and wave detection for display only, not motion authorization."""
    def __init__(self, threshold=.80):
        if not math.isfinite(threshold) or not .70 <= threshold <= 1:
            raise ValueError("SDK preview threshold must be in [.70,1]")
        self.threshold = threshold
        self.wave = WaveDetector()
        self.last = None
        self._clear()

    def _clear(self):
        self.pending = None
        self.started = None
        self.frames = 0
        self.wave_visible_until = float("-inf")
        self.wave_score = 0.
        self.wave.update(None, 0.)

    def update(self, hands, frame_prediction, individual_predictions, now):
        if not math.isfinite(now) or (self.last is not None and now <= self.last):
            self._clear()
            return None
        if self.last is not None and now - self.last > MAX_GAP:
            self._clear()
        self.last = now
        label, confidence = frame_prediction
        # Palm is never a static action. Only a single confident spread palm
        # with actual wrist reversals can display the high-wave candidate.
        if len(hands) == 1 and label == "palm" and confident(label,confidence,self.threshold):
            self.pending,self.started,self.frames = None,None,0
            if self.wave.update(float(hands[0][0,0]),now):
                self.wave_visible_until = now + .8
                self.wave_score = confidence
            if now < self.wave_visible_until:
                return Candidate(26,min(confidence,self.wave_score))
            return None
        self.wave.update(None,now)
        self.wave_visible_until = float("-inf")
        choice = candidate_for_frame(hands, frame_prediction, individual_predictions, self.threshold)
        if choice is None:
            self.pending,self.started,self.frames = None,None,0
            return None
        if self.pending != choice.action_id:
            self.pending,self.started,self.frames = choice.action_id,now,1
            return None
        self.frames += 1
        if self.frames >= MIN_FRAMES and now-self.started >= MIN_HOLD - 1e-9:
            return choice
        return None
