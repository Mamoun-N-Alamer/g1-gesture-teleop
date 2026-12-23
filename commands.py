#!/usr/bin/env python3
"""Turns gestures into commands and sends them over UDP.

python commands.py send       (camera + classifier; pair it with simulate.py)
python commands.py inspect    (recognition + interpreted gestures; no UDP)
python commands.py receive    (prints commands instead of moving the robot)
python commands.py test       (checks the filtering rules, no camera)
"""
import argparse
import json
import math
import socket
import sys
import time
import uuid

from protocol import ADDRESS, COMMANDS, SOFT, MAX_AGE, MIN_PROBA, SOFT_PROBA, check, check_audit, audit_packet, finite_number
from camera_source import add_camera_arguments
from wave_detector import WaveDetector

# command: (frames needed, seconds between sends, repeat while held)
RULES = {
    "STOP": (2, 0.5, True),
    "POINT": (5, 2.0, False),
    "LIKE": (4, 2.5, False),
    "SALUTE": (2, 0.25, True),  # streamed, so the robot holds it as long as you do
    "PEACE": (4, 2.5, False),
    "FIST": (4, 2.5, False),
}
PEACE_TRIGGERS_CLAP = True  # set False to restore the single-hand PEACE V-pose
COMMAND_MAP = {
    "FIST": ("HANDS_UP", "BOTH"),
    **({"PEACE": ("CLAP", "BOTH")} if PEACE_TRIGGERS_CLAP else {}),
}
EXTRA_COMMANDS = ("CLAP", "HANDS_UP", "HEART", "HUG")
SIDES = ("Left", "Right")
COMBO_RULES = {
    "DOUBLE_PEACE": (3, 2.5),
    "HEART": (4, 3.0),
    "HUG": (4, 3.5),
}

# Two-hand geometry thresholds (normalized by average palm size or frame size)
HEART_TIP_RATIO = 0.90     # max thumb-to-thumb and index-to-index gap / avg palm
HEART_KNUCKLE_MIN = 0.65   # min middle-knuckle gap / avg palm (rejects prayer hands)
HEART_ARCH_RATIO = 0.85    # index tips must be closer together than middle knuckles
HEART_HEIGHT_MIN = 0.12    # index midpoint must sit above thumb midpoint
HUG_MIN_SPAN = 0.50        # min |R.wrist_x - L.wrist_x| as fraction of frame width
HUG_MAX_DY = 0.25          # max |R.wrist_y - L.wrist_y| as fraction of frame height


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def heart_metrics(left, right):
    """Return (thumb_gap, index_gap, knuckle_gap, arch_height) / avg_palm, or None."""
    need = ("thumb_px", "index_px", "mid_mcp_px", "palm_px")
    if not all(k in left and k in right for k in need):
        return None
    palm = max(0.5 * (left["palm_px"] + right["palm_px"]), 1e-6)
    d_thumb = _dist(left["thumb_px"], right["thumb_px"])
    d_index = _dist(left["index_px"], right["index_px"])
    d_knuckle = _dist(left["mid_mcp_px"], right["mid_mcp_px"])
    index_mid_y = 0.5 * (left["index_px"][1] + right["index_px"][1])
    thumb_mid_y = 0.5 * (left["thumb_px"][1] + right["thumb_px"][1])
    return (
        d_thumb / palm,
        d_index / palm,
        d_knuckle / palm,
        (thumb_mid_y - index_mid_y) / palm,
    )


def is_heart(left, right):
    metrics = heart_metrics(left, right)
    if metrics is None:
        return False
    t_ratio, i_ratio, k_ratio, dy_ratio = metrics
    return (
        t_ratio <= HEART_TIP_RATIO
        and i_ratio <= HEART_TIP_RATIO
        and k_ratio >= HEART_KNUCKLE_MIN
        and i_ratio < HEART_ARCH_RATIO * k_ratio
        and dy_ratio >= HEART_HEIGHT_MIN
    )


def is_hug(left, right):
    return (
        left["label"] == "STOP"
        and right["label"] == "STOP"
        and abs(right["wrist_x"] - left["wrist_x"]) >= HUG_MIN_SPAN
        and abs(right["wrist_y"] - left["wrist_y"]) <= HUG_MAX_DY
    )


class Gate:
    """Debounces one hand. A single bad frame costs one count, not all of them."""

    def __init__(self):
        self.label, self.count, self.sent = None, 0, False
        self.last = dict.fromkeys(RULES, float("-inf"))

    def reset_tracking(self):
        """Discard partial gesture evidence, without resetting action cooldowns."""
        self.label, self.count, self.sent = None, 0, False

    def update(self, label, now):
        """Return the command to send for this frame, or None."""
        if label in (None, "OTHER") and self.count:
            self.count -= 1
            if not self.count:
                self.label, self.sent = None, False
            return None
        if label not in RULES:
            return None
        if label != self.label:
            self.label, self.count, self.sent = label, 0, False
        frames, cooldown, repeat = RULES[label]
        self.count = min(self.count + 1, frames)
        if self.count >= frames and now - self.last[label] >= cooldown and (repeat or not self.sent):
            self.sent, self.last[label] = True, now
            return label
        return None


class Interpreter:
    """Everything between the classifier and the network, so it can be tested."""

    def __init__(self):
        self.gates = {side: Gate() for side in SIDES}
        self.waves = {side: WaveDetector() for side in SIDES}
        self.combos = {
            name: {"count": 0, "sent": False, "last": float("-inf")}
            for name in COMBO_RULES
        }

    def update(self, hands, now):
        """hands: dicts with side, label, confidence, wrist_x, wrist_y (plus *_px).

        Returns a list of (command, hand, hand_y, confidence).
        """
        seen = {h["side"]: h for h in hands}
        left, right = seen.get("Left"), seen.get("Right")
        both_present = left is not None and right is not None

        if both_present and is_heart(left, right):
            active_combo = "HEART"
        elif both_present and left["label"] == "PEACE" and right["label"] == "PEACE":
            active_combo = "DOUBLE_PEACE"
        elif both_present and is_hug(left, right):
            active_combo = "HUG"
        else:
            active_combo = None

        out = []
        for name, (frames, cooldown) in COMBO_RULES.items():
            st = self.combos[name]
            if name == active_combo:
                st["count"] = min(st["count"] + 1, frames)
                if st["count"] >= frames and not st["sent"] and now - st["last"] >= cooldown:
                    st["sent"], st["last"] = True, now
                    conf = 1.0 if name == "HEART" else min(left["confidence"], right["confidence"])
                    out.append((name, "BOTH", 0.5, conf))
            elif st["count"]:
                st["count"] -= 1
                if not st["count"]:
                    st["sent"] = False

        for side in SIDES:
            gate, wave, hand = self.gates[side], self.waves[side], seen.get(side)
            if hand is None:
                wave.update(None, now)
                gate.update(None, now)
                continue
            if active_combo is not None:
                gate.reset_tracking()
                wave.update(None, now)
                continue
            label = hand["label"]
            # Only an open or unrecognised hand can wave.
            if label in ("STOP", "OTHER"):
                if wave.update(hand["wrist_x"], now):
                    gate.reset_tracking()
                    out.append(("WAVE", side.upper(), hand["wrist_y"], 1.0))
                    continue
                if label == "STOP" and wave.is_moving(now):
                    label = None
            else:
                wave.update(None, now)
            command = gate.update(label, now)
            if command:
                mapped_cmd, mapped_side = COMMAND_MAP.get(command, (command, side.upper()))
                out.append((mapped_cmd, mapped_side, hand["wrist_y"], hand["confidence"]))

        stops = [item for item in out if item[0] == "STOP"]
        return stops or out  # STOP wins over everything in the same frame


def prepare_gesture(command, side, hand_y, confidence, audit=False):
    """Prepare the height field at the sender, not by relaxing the wire parser.

    MediaPipe may estimate a wrist outside the image. During commissioning
    do not offer a motion candidate based on an out-of-frame wrist. A STOP
    request remains conservative and only its unused height is saturated.
    Simulation uses bounded heights for its joint target calculation.
    A non-finite height is a sender error, never a fresh motion candidate.
    """
    if not finite_number(hand_y):
        raise RuntimeError("non-finite wrist height; sender stopped")
    if audit and command != "STOP" and not 0 <= hand_y <= 1:
        return None
    return command, side, round(max(0.0, min(1.0, hand_y)), 3), confidence


# Native camera commissioning: only the already tested right-hand-up
# and both-hands-up gestures are offered. STOP is never filtered here.
NATIVE_AUDIT_COMMANDS = {("POINT", "RIGHT"), ("HANDS_UP", "BOTH")}


def native_audit_allowed(command, side):
    return command == "STOP" or (command, side) in NATIVE_AUDIT_COMMANDS


def send(camera_args=None, audit=False):
    native = getattr(camera_args, "camera", None) == "g1-sdk"
    if native and not audit:
        raise RuntimeError("g1-sdk is only available for local inspection and supervised audit")
    from gestures import camera_hands, classify, load_classifier, show

    model = load_classifier()
    interpreter, last = Interpreter(), "-"
    session = uuid.uuid4().hex
    seq = 0
    print(f"Mode: {'AUDIT (candidate packets; not direct motion)' if audit else 'SIMULATION'}; UDP {ADDRESS}", flush=True)
    if native:
        print("NATIVE AUDIT: POINT RIGHT, HANDS_UP BOTH and STOP only; operator approval still required.", flush=True)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        frames = camera_hands(camera_args)
        try:
            for frame, hands in frames:
                for hand in hands:
                    hand["label"], hand["confidence"] = classify(model, hand["vector"])
                # Heartbeats are tied to distinct, successfully processed frames.
                if audit:
                    sock.sendto(audit_packet(session, seq, time.time()), ADDRESS)
                    seq += 1
                for command, side, hand_y, confidence in interpreter.update(hands, time.monotonic()):
                    if native and not native_audit_allowed(command, side):
                        last = f"{side} {command} ignored (native audit allowlist)"
                        print(last, flush=True)
                        continue
                    gesture = prepare_gesture(command, side, hand_y, confidence, audit)
                    if gesture is None:
                        last = f"{side} {command} ignored (wrist outside frame)"
                        print(last, flush=True)
                        continue
                    command, side, hand_y, confidence = gesture
                    if audit:
                        data = audit_packet(session, seq, time.time(), gesture)
                        seq += 1
                    else:
                        packet = {"command": command, "hand": side, "hand_y": hand_y,
                                  "confidence": confidence, "timestamp": time.time()}
                        data = json.dumps(packet, allow_nan=False).encode()
                    sock.sendto(data, ADDRESS)
                    last = f"{side} {command}"
                for line, hand in enumerate(hands, 1):
                    show(frame, f"{hand['side']}: {hand['label']} {hand['confidence']:.2f}", line)
                show(frame, f"sent: {last}", 3)
                by_side = {h["side"]: h for h in hands}
                if "Left" in by_side and "Right" in by_side:
                    lh, rh = by_side["Left"], by_side["Right"]
                    span = abs(rh["wrist_x"] - lh["wrist_x"])
                    m = heart_metrics(lh, rh)
                    if m is not None:
                        show(frame, f"2H span={span:.2f} | t={m[0]:.2f} i={m[1]:.2f} k={m[2]:.2f} dy={m[3]:.2f}", 4)
        finally:
            frames.close()


def inspect(camera_args=None):
    """Run the real interpreter locally without creating a command socket."""
    from gestures import camera_hands, classify, load_classifier, show

    model = load_classifier()
    interpreter = Interpreter()
    last = "-"
    print("INSPECT: local gesture recognition only; no UDP or motion requests", flush=True)
    frames = camera_hands(camera_args)
    try:
        for frame, hands in frames:
            for line, hand in enumerate(hands, 1):
                hand["label"], hand["confidence"] = classify(model, hand["vector"])
                show(frame, f"{hand['side']}: {hand['label']} {hand['confidence']:.2f}", line)
            for command, side, hand_y, confidence in interpreter.update(hands, time.monotonic()):
                gesture = prepare_gesture(command, side, hand_y, confidence, audit=True)
                last = f"{side} {command}" if gesture else f"{side} {command} (wrist outside frame)"
                print(f"Detected: {last}", flush=True)
            show(frame, f"Detected: {last} | no motion", 3)
    finally:
        frames.close()


def receive():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(ADDRESS)
        print("Listening on", ADDRESS, "(Ctrl+C to quit)")
        while True:
            message, reason = check(sock.recv(1024), time.time())
            text = f"{message['command']} {message['hand']}" if message else f"rejected: {reason}"
            print(time.strftime("%H:%M:%S"), text, flush=True)


def test():
    def hand(side, label, x=0.5, y=0.4, **extra):
        return {"side": side, "label": label, "confidence": 0.9,
                "wrist_x": x, "wrist_y": y, **extra}

    def play(frames):
        interpreter, sent = Interpreter(), []
        for i, hands in enumerate(frames):
            sent += [item[0] for item in interpreter.update(hands, i / 30)]
        return sent

    assert play([[hand("Right", "POINT")]] * 30) == ["POINT"]
    flicker = ["POINT"] * 4 + ["OTHER"] + ["POINT"] * 3
    assert play([[hand("Right", label)] for label in flicker]) == ["POINT"]
    assert play([[hand("Right", "PEACE")]] * 20) == (["CLAP"] if PEACE_TRIGGERS_CLAP else ["PEACE"])
    assert play([[hand("Right", "FIST")]] * 20) == ["HANDS_UP"]
    assert play([[hand("Left", "PEACE"), hand("Right", "PEACE")]] * 20) == ["DOUBLE_PEACE"]
    # A two-hand combo must invalidate earlier partial POINT evidence.
    before_combo = [[hand("Right", "POINT")]] * 4
    combo = [[hand("Left", "PEACE"), hand("Right", "PEACE")]] * 3
    assert play(before_combo + combo + [[hand("Right", "POINT")]] * 4) == ["DOUBLE_PEACE"]
    assert play(before_combo + combo + [[hand("Right", "POINT")]] * 5) == ["DOUBLE_PEACE", "POINT"]

    # Losing tracking clears the moving window as well as the samples.
    detector = WaveDetector()
    for i, x in enumerate([.1, .115, .13, .145, .16]):
        detector.update(x, i * .02)
    assert detector.is_moving(.09)
    detector.update(None, .1)
    assert not detector.is_moving(.11)

    heart_l = hand("Left", "OTHER", x=0.4, y=0.5, thumb_px=(305, 320),
                   index_px=(305, 220), mid_mcp_px=(220, 260), palm_px=100.0)
    heart_r = hand("Right", "OTHER", x=0.6, y=0.5, thumb_px=(335, 320),
                   index_px=(335, 220), mid_mcp_px=(420, 260), palm_px=100.0)
    assert play([[heart_l, heart_r]] * 20) == ["HEART"]

    prayer_l = hand("Left", "OTHER", x=0.48, y=0.5, thumb_px=(310, 300),
                    index_px=(310, 180), mid_mcp_px=(305, 240), palm_px=100.0)
    prayer_r = hand("Right", "OTHER", x=0.52, y=0.5, thumb_px=(330, 300),
                    index_px=(330, 180), mid_mcp_px=(335, 240), palm_px=100.0)
    assert play([[prayer_l, prayer_r]] * 20) == []

    assert play([[hand("Left", "STOP", x=0.15), hand("Right", "STOP", x=0.85)]] * 20) == ["HUG"]
    assert set(play([[hand("Left", "STOP", x=0.40), hand("Right", "STOP", x=0.60)]] * 20)) == {"STOP"}

    waving = [[hand("Right", "STOP", 0.5 + 0.1 * math.sin(2 * math.pi * 2 * i / 30))]
              for i in range(40)]
    assert "WAVE" in play(waving)
    assert set(play([[hand("Right", "STOP")]] * 40)) == {"STOP"}
    assert play([[hand("Left", "STOP"), hand("Right", "LIKE")]] * 3) == ["STOP"]

    # A finite off-image wrist must never produce a malformed packet.
    session = "a" * 32
    for y, bounded in ((-0.1, 0.0), (1.2, 1.0), (-0.0001, 0.0), (1.0001, 1.0)):
        assert prepare_gesture("POINT", "RIGHT", y, .9, audit=True) is None
        stop = prepare_gesture("STOP", "RIGHT", y, .9, audit=True)
        msg, reason = check_audit(audit_packet(session, 1, 100, stop), 100)
        assert reason is None and msg["command"] == "STOP" and msg["hand_y"] == bounded
        sim = prepare_gesture("POINT", "RIGHT", y, .9)
        assert sim[2] == bounded
    for y in (0.0, 0.4, 1.0):
        gesture = prepare_gesture("POINT", "RIGHT", y, .9, audit=True)
        msg, reason = check_audit(audit_packet(session, 1, 100, gesture), 100)
        assert reason is None and msg["hand_y"] == y
    for value in (float("nan"), float("inf"), True):
        try:
            prepare_gesture("POINT", "RIGHT", value, .9, audit=True)
        except RuntimeError:
            pass
        else:
            raise AssertionError("non-finite/invalid height accepted")

    good = {"command": "LIKE", "hand": "LEFT", "hand_y": 0.3,
            "confidence": 0.75, "timestamp": 100.0}
    assert check(json.dumps(good), 100.1)[0]["command"] == "LIKE"
    for extra in EXTRA_COMMANDS:
        assert check(json.dumps({**good, "command": extra}), 100.1)[0]["command"] == extra
    assert check(json.dumps(good), 101.0) == (None, "stale")
    assert check(json.dumps({**good, "command": "BACKFLIP"}), 100.1)[0] is None
    assert check(json.dumps({**good, "command": "STOP"}), 100.1) == (None, "low confidence")
    assert check(b"STOP", 100.1) == (None, "bad packet")
    print("ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("send", "audit"):
        add_camera_arguments(sub.add_parser(name), allow_sdk=(name == "audit"))
    add_camera_arguments(sub.add_parser("inspect", help="Interpret gestures locally; no UDP"),
                         allow_sdk=True)
    sub.add_parser("receive")
    sub.add_parser("test")
    args = parser.parse_args()
    try:
        if args.command in ("send", "audit"):
            send(args, audit=args.command == "audit")
        elif args.command == "inspect":
            inspect(args)
        else:
            {"receive": receive, "test": test}[args.command]()
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        sys.exit(f"Camera/command error: {error}")
