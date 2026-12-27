#!/usr/bin/env python3
"""Experimental V2 interpretation for local webcam inspection and simulation only.

This module never sends audit packets, uses a separate fixed loopback port, and
does not modify the existing real robot sender, supervisor, or active model.
Legacy classifier label STOP denotes the spread-palm shape, not a V2 command.
"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import socket
import sys
import time

from commands import is_heart, is_hug
from protocol import MAX_PACKET, MIN_PROBA, SOFT_PROBA, finite_number, check
from wave_detector import WaveDetector

HERE = Path(__file__).resolve().parent
CANDIDATE = HERE / "dataset_experiments" / "expanded_model" / "static_gestures_candidate.joblib"
SIM_ADDRESS = ("127.0.0.1", 5006)
SIM_KIND = "simulation-gesture-v2"
SIDES = ("Left", "Right")
SHAPES = {"STOP": "OPEN_PALM", "FIST": "FIST", "POINT": "POINT",
          "LIKE": "LIKE", "SALUTE": "SALUTE", "PEACE": "PEACE", "OTHER": "OTHER"}

# Experimental time-based debounce values, not hardware safety limits.
MAX_FRAME_GAP = .25
FIST_HOLD = .12
RELEASE_HOLD = .35
SINGLE = {
    "POINT": (.20, 2.0, False),
    "LIKE": (.25, 2.5, False),
    "SALUTE": (.12, .25, True),
    "PEACE": (.35, 2.5, False),  # gives the two-hand combo time to appear
}
COMBOS = {
    "HEART": (.20, 3.0),
    "HANDS_UP": (.20, 2.5),
    "HUG": (.25, 3.5),
}
# Direction is part of the simulation-only protocol.
SIM_ARMS = {"POINT", "WAVE", "SALUTE"}
SIM_BOTH = {"CLAP", "HANDS_UP", "HEART", "HUG"}
SIM_ACTIONS = SIM_ARMS | SIM_BOTH | {"STOP", "LIKE"}


class Hold:
    """Consecutive evidence, minimum elapsed time and cooldown; not frame-rate only."""
    def __init__(self, seconds, cooldown=0., repeat=False, frames=3):
        self.seconds, self.cooldown, self.repeat, self.frames = seconds, cooldown, repeat, frames
        self.last_emit = float("-inf")
        self.clear()

    def clear(self):
        self.started, self.count, self.sent = None, 0, False

    def update(self, active, now):
        if not active:
            self.clear()
            return False
        if self.started is None:
            self.started = now
        self.count += 1
        if (self.count >= self.frames and now - self.started >= self.seconds - 1e-9
                and now - self.last_emit >= self.cooldown - 1e-9
                and (self.repeat or not self.sent)):
            self.sent = True
            self.last_emit = now
            return True
        return False


def valid_hand(hand):
    if not isinstance(hand, dict):
        return False
    if hand.get("side") not in SIDES or hand.get("label") not in SHAPES:
        return False
    for key in ("confidence", "wrist_x", "wrist_y"):
        value = hand.get(key)
        if not finite_number(value) or not 0 <= value <= 1:
            return False
    label = hand["label"]
    threshold = SOFT_PROBA if label in ("LIKE", "PEACE", "SALUTE") else MIN_PROBA
    return label == "OTHER" or hand["confidence"] >= threshold


def heart_geometry_valid(hand):
    """Avoid accepting invalid geometry into the reused geometric heart rule."""
    if not finite_number(hand.get("palm_px")) or hand["palm_px"] <= 0:
        return False
    return all(isinstance(hand.get(k), (tuple, list)) and len(hand[k]) == 2
               and all(finite_number(n) for n in hand[k])
               for k in ("thumb_px", "index_px", "mid_mcp_px"))


class InterpreterV2:
    """Translate classified hands into local simulation events.

    FIST suppresses every other gesture immediately while confirmation is
    pending. A confirmed fist latches simulation STOP until the operator
    removes both hands for a deliberate neutral interval. No automatic
    motion starts merely because this latch clears.
    """
    def __init__(self):
        self.fists = {s: Hold(FIST_HOLD) for s in SIDES}
        self.single = {s: {label: Hold(*rule) for label, rule in SINGLE.items()} for s in SIDES}
        self.combos = {name: Hold(*rule) for name, rule in COMBOS.items()}
        self.waves = {s: WaveDetector() for s in SIDES}
        self.last_frame = None
        self.stop_latched = False
        self.release_since = None
        self.status = "READY"

    def clear_motion_evidence(self, now):
        for gates in self.single.values():
            for gate in gates.values():
                gate.clear()
        for gate in self.combos.values():
            gate.clear()
        for wave in self.waves.values():
            wave.update(None, now)

    def clear_all_evidence(self, now):
        self.clear_motion_evidence(now)
        for gate in self.fists.values():
            gate.clear()
        self.release_since = None

    def update(self, hands, now):
        """Return (command, hand, hand_y, confidence) events; never transmit."""
        if not finite_number(now) or (self.last_frame is not None and now <= self.last_frame):
            raise ValueError("frame time must be finite and strictly increasing")
        if self.last_frame is not None and now - self.last_frame > MAX_FRAME_GAP:
            self.clear_all_evidence(now)
        self.last_frame = now

        # Any invalid/duplicate tracking frame cancels partial evidence.
        # It also must not count as the intentional no-hands release interval.
        if not isinstance(hands, (tuple, list)) or any(not valid_hand(h) for h in hands):
            self.clear_all_evidence(now)
            self.status = "STOP LATCHED" if self.stop_latched else "TRACKING INVALID"
            return []
        seen = {h["side"]: h for h in hands}
        if len(seen) != len(hands):
            self.clear_all_evidence(now)
            self.status = "STOP LATCHED" if self.stop_latched else "TRACKING AMBIGUOUS"
            return []

        if self.stop_latched:
            self.clear_motion_evidence(now)
            if hands:
                self.release_since = None
            elif self.release_since is None:
                self.release_since = now
            if self.release_since is not None and now - self.release_since >= RELEASE_HOLD - 1e-9:
                self.stop_latched = False
                self.clear_all_evidence(now)
                self.status = "READY (new gesture required)"
            else:
                self.status = "STOP LATCHED: remove both hands"
            return []

        fist_sides = [side for side in SIDES if side in seen and seen[side]["label"] == "FIST"]
        confirmed = []
        for side in SIDES:
            if self.fists[side].update(side in fist_sides, now):
                confirmed.append(side)
        if fist_sides:
            self.clear_motion_evidence(now)
            self.status = "FIST: confirming STOP"
            if confirmed:
                self.stop_latched = True
                self.status = "STOP LATCHED: remove both hands"
                hand = seen[confirmed[0]]
                return [("STOP", confirmed[0].upper(), hand["wrist_y"], hand["confidence"])]
            return []

        left, right = seen.get("Left"), seen.get("Right")
        active = None
        if left and right:
            if (heart_geometry_valid(left) and heart_geometry_valid(right)
                    and is_heart(left, right)):
                active = "HEART"
            elif left["label"] == right["label"] == "PEACE":
                active = "HANDS_UP"
            elif is_hug(left, right):
                active = "HUG"

        # An active combo wins even while it is still debouncing.
        out = []
        if active:
            for gates in self.single.values():
                for gate in gates.values():
                    gate.clear()
            for wave in self.waves.values():
                wave.update(None, now)
        for name, gate in self.combos.items():
            if gate.update(active == name, now):
                confidence = 1. if name == "HEART" else min(left["confidence"], right["confidence"])
                out.append((name, "BOTH", .5, confidence))
        if active:
            self.status = f"TWO HANDS: {active}"
            return out

        # Only confident, uninterrupted open-palm evidence enters wave tracking.
        # OTHER/unknown cannot generate a wave, even if it moves rapidly.
        for side in SIDES:
            hand = seen.get(side)
            label = hand["label"] if hand else None
            wave = self.waves[side]
            if wave.update(hand["wrist_x"] if label == "STOP" else None, now):
                out.append(("WAVE", side.upper(), hand["wrist_y"], hand["confidence"]))
            for shape, gate in self.single[side].items():
                if gate.update(label == shape, now):
                    command = "CLAP" if shape == "PEACE" else shape
                    direction = "BOTH" if shape == "PEACE" else side.upper()
                    out.append((command, direction, hand["wrist_y"], hand["confidence"]))
        self.status = ("READY" if not hands else "NEUTRAL / TRACKING")
        return out


def packet(command, side, hand_y, confidence, timestamp):
    """The V2 marker makes these packets invalid for existing real audit receivers."""
    return json.dumps({"version": 2, "kind": SIM_KIND, "command": command,
                       "hand": side, "hand_y": hand_y, "confidence": confidence,
                       "timestamp": timestamp}, allow_nan=False).encode("utf-8")


def check_v2(data, now):
    """Only V2 packets are accepted by the V2 simulator, not legacy/audit packets."""
    try:
        if len(data) > MAX_PACKET:
            return None, "oversize packet"
        obj = json.loads(data)
        if not isinstance(obj, dict) or set(obj) != {
                "version", "kind", "command", "hand", "hand_y", "confidence", "timestamp"}:
            return None, "not a V2 simulation packet"
        if type(obj["version"]) is not int or obj["version"] != 2 or obj["kind"] != SIM_KIND:
            return None, "not a V2 simulation packet"
        obj.pop("version")
        obj.pop("kind")
        msg, reason = check(json.dumps(obj, allow_nan=False).encode(), now)
        if msg is None:
            return None, reason
        command, side = msg["command"], msg["hand"]
        if (command not in SIM_ACTIONS
                or (command in SIM_ARMS and side not in ("LEFT", "RIGHT"))
                or (command in SIM_BOTH and side != "BOTH")):
            return None, "invalid V2 command/side"
        return msg, None
    except (TypeError, ValueError, OverflowError):
        return None, "malformed V2 simulation packet"


def preview(args):
    # Lazy import: all interpreter and protocol tests run without cameras/MediaPipe.
    from gestures import camera_hands, classify, load_classifier, show
    if not args.model.is_file():
        raise RuntimeError(f"Missing trusted classifier: {args.model}. Extract the candidate ZIP first, "
                           "or pass --model static_gestures.joblib for comparison.")
    model = load_classifier(args.model)
    interpreter = InterpreterV2()
    is_send = args.mode == "send"
    transport = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if is_send else nullcontext(None)
    print(f"V2 {'SIMULATION ONLY: UDP ' + str(SIM_ADDRESS) if is_send else 'INSPECT: NO UDP'}", flush=True)
    print(f"Model: {args.model}", flush=True)
    print("Legacy label STOP appears as OPEN_PALM. Closed fist requests simulated STOP.", flush=True)
    last = "-"
    with transport as sock:
        frames = camera_hands(args)
        try:
            for frame, hands in frames:
                for line, hand in enumerate(hands, 1):
                    hand["label"], hand["confidence"] = classify(model, hand["vector"])
                    show(frame, f"{hand['side']}: {SHAPES[hand['label']]} {hand['confidence']:.2f}", line)
                for event in interpreter.update(hands, time.monotonic()):
                    command, side, _, _ = event
                    last = f"{side} {command}"
                    print(f"Detected: {last}", flush=True)
                    if sock is not None:
                        sock.sendto(packet(*event, time.time()), SIM_ADDRESS)
                show(frame, f"V2 {'SIM' if is_send else 'INSPECT'}: {interpreter.status}", 3)
                show(frame, f"Last: {last}", 4)
        finally:
            try:
                if sock is not None:
                    sock.sendto(packet("STOP", "BOTH", .5, 1., time.time()), SIM_ADDRESS)
            finally:
                frames.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inspect", "send"))
    parser.add_argument("--model", type=Path, default=CANDIDATE)
    # Deliberately webcam only; not compatible with the G1 SDK or native camera.
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-timeout", type=float, default=2.0)
    args = parser.parse_args()
    args.camera = "webcam"
    if args.camera_index < 0 or not math.isfinite(args.camera_timeout) or args.camera_timeout <= 0:
        parser.error("camera index and timeout must be valid")
    try:
        preview(args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as e:
        sys.exit(f"V2 stopped: {e}")


if __name__ == "__main__":
    main()
