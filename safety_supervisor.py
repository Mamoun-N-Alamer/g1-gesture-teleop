"""Offline commissioning state machine. Not a safety-rated robot controller.

All outputs are diagnostic candidate mappings. No motion commands are sent.
Timing values are test defaults, not validated hardware safety limits.
"""
import math

CANDIDATES = {
    "POINT": ("right hand up", 23, {"RIGHT"}),
    "WAVE": ("high wave", 26, {"RIGHT"}),
    "CLAP": ("clap", 17, {"BOTH"}),
    "HANDS_UP": ("hands up", 15, {"BOTH"}),
    "HEART": ("heart", 20, {"BOTH"}),
    "HUG": ("hug", 19, {"BOTH"}),
}
EXPECTED = {name: number for name, number, _ in CANDIDATES.values()}
EXPECTED["release arm"] = 99


def resolve(command, hand):
    if command == "STOP":
        return "stop-request", "release arm", 99
    entry = CANDIDATES.get(command)
    if not entry or hand not in entry[2]:
        return "unsupported", None, None
    return "candidate", entry[0], entry[1]


class Supervisor:
    def __init__(self, watchdog=0.75, cooldown=1.5):
        if not math.isfinite(watchdog) or watchdog <= 0:
            raise ValueError("watchdog must be positive and finite")
        if not math.isfinite(cooldown) or cooldown < 0:
            raise ValueError("cooldown must be nonnegative and finite")
        self.watchdog, self.cooldown = watchdog, cooldown
        self.reset()

    def reset(self):
        """Explicit local reset. Requires a new heartbeat before arming."""
        self.state = "DISARMED"
        self.reason = "manual reset"
        self.session = None
        self.last_seq = -1
        self.last_heartbeat = None
        self.last_action = float("-inf")

    def stop(self, reason="operator STOP"):
        self.state, self.reason = "STOPPED", reason

    def fault(self, reason):
        if self.state not in ("STOPPED", "FAULT"):
            self.state, self.reason = "FAULT", reason

    def tick(self, now):
        if self.state == "ARMED" and not self.fresh(now):
            self.fault("camera/sender heartbeat lost")
            return True
        return False

    def fresh(self, now):
        return self.last_heartbeat is not None and 0 <= now - self.last_heartbeat < self.watchdog

    def arm(self, now):
        if self.state != "DISARMED" or not self.fresh(now):
            return False
        self.state, self.reason = "ARMED", "manual dry-run arm"
        return True

    def handle(self, msg, now):
        self.tick(now)
        # The wire parser must already have validated the type, confidence, and
        # timestamp. A valid STOP is deliberately fail-safe: accept it even
        # before session/sequence checks. A local sender could latch STOP but
        # cannot arm or authorize an action. Never use this as a hardware E-stop.
        if msg["kind"] == "gesture" and msg["command"] == "STOP":
            self.stop("gesture STOP request (not an emergency stop)")
            return "stopped", None, None
        if self.state in ("STOPPED", "FAULT"):
            return "latched", None, None
        if self.session is None:
            if msg["kind"] != "heartbeat":
                return "heartbeat required", None, None
            self.session = msg["session"]
        if msg["session"] != self.session:
            if self.state == "ARMED":
                self.fault("sender session changed")
            return "wrong session", None, None
        if msg["seq"] <= self.last_seq:
            return "duplicate/out-of-order", None, None
        self.last_seq = msg["seq"]
        if msg["kind"] == "heartbeat":
            self.last_heartbeat = now
            return "heartbeat", None, None
        if self.state != "ARMED":
            return "disarmed", None, None
        outcome, label, number = resolve(msg["command"], msg["hand"])
        if outcome != "candidate":
            return outcome, None, None
        if now - self.last_action < self.cooldown:
            return "cooldown", None, None
        self.last_action = now
        return "candidate", label, number
