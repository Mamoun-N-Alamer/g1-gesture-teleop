"""Local UDP protocol; standard library only. No camera or robot dependencies."""
import json
import math
import re

ADDRESS = ("127.0.0.1", 5005)
MIN_PROBA = 0.8
SOFT_PROBA = 0.7
MAX_AGE = 0.5
COMMANDS = ("STOP", "POINT", "LIKE", "SALUTE", "PEACE", "FIST", "WAVE",
            "DOUBLE_PEACE", "CLAP", "HANDS_UP", "HEART", "HUG")
SOFT = ("LIKE", "SALUTE", "PEACE", "DOUBLE_PEACE", "CLAP", "HANDS_UP", "HEART", "HUG")
HANDS = ("LEFT", "RIGHT", "BOTH")
MAX_PACKET = 4096
SESSION_RE = re.compile(r"[0-9a-f]{32}")


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _read(data, now):
    try:
        if len(data) > MAX_PACKET:
            return None, "oversize packet"
        raw = json.loads(data)
        if not isinstance(raw, dict):
            return None, "bad packet"
        stamp = raw.get("timestamp")
        if not finite_number(stamp) or not finite_number(now):
            return None, "bad timestamp"
        if not -0.1 <= now - stamp <= MAX_AGE:
            return None, "stale"
        return raw, None
    except (ValueError, TypeError, OverflowError):
        return None, "bad packet"


def _gesture(raw):
    command, hand = raw.get("command"), raw.get("hand")
    y, confidence = raw.get("hand_y"), raw.get("confidence")
    if not isinstance(command, str) or command not in COMMANDS:
        return None, "unknown command"
    if not isinstance(hand, str) or hand not in HANDS:
        return None, "bad hand"
    if not finite_number(y) or not 0 <= y <= 1:
        return None, "bad hand_y"
    if not finite_number(confidence) or not 0 <= confidence <= 1:
        return None, "bad confidence"
    if confidence < (SOFT_PROBA if command in SOFT else MIN_PROBA):
        return None, "low confidence"
    return {"command": command, "hand": hand, "hand_y": float(y)}, None


def check(data, now):
    """Original simulation packet shape; rejects audit messages."""
    raw, reason = _read(data, now)
    if raw is None:
        return None, reason
    if "version" in raw or "kind" in raw:
        return None, "audit packet (not simulation)"
    return _gesture(raw)


def audit_packet(session, seq, timestamp, gesture=None):
    packet = {"version": 1, "session": session, "seq": seq,
              "timestamp": timestamp, "kind": "heartbeat"}
    if gesture is not None:
        command, hand, hand_y, confidence = gesture
        packet.update(kind="gesture", command=command, hand=hand,
                      hand_y=hand_y, confidence=confidence)
    return json.dumps(packet, allow_nan=False).encode("utf-8")


def check_audit(data, now):
    """Versioned audit protocol. Session + sequence allow replay rejection."""
    raw, reason = _read(data, now)
    if raw is None:
        return None, reason
    if type(raw.get("version")) is not int or raw["version"] != 1:
        return None, "unsupported protocol (use commands.py audit)"
    session, seq = raw.get("session"), raw.get("seq")
    if not isinstance(session, str) or not SESSION_RE.fullmatch(session):
        return None, "bad session"
    if type(seq) is not int or not 0 <= seq < 2**63:
        return None, "bad sequence"
    kind = raw.get("kind")
    message = {"kind": kind, "session": session, "seq": seq, "timestamp": raw["timestamp"]}
    if kind == "heartbeat":
        if any(key in raw for key in ("command", "hand", "hand_y", "confidence")):
            return None, "ambiguous heartbeat"
    elif kind == "gesture":
        gesture, reason = _gesture(raw)
        if not gesture:
            return None, reason
        message.update(gesture)
    else:
        return None, "unknown packet kind"
    return message, None
