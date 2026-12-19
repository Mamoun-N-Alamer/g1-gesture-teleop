#!/usr/bin/env python3
"""Read-only G1 commissioning and dry-run gesture audit.

Copy to the root of g1-gesture-teleop (reviewed at bdb33a9).
No code path calls ExecuteAction or publishes motor commands.
"""
import argparse
import json
import math
import socket
import time
import unittest

ADDRESS = ("127.0.0.1", 5005)
# Candidate mappings, not hardware approvals.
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
    """Return candidate label/id or a clear rejection; never actuate."""
    if command == "STOP":
        return "stop-request", "release arm", 99
    entry = CANDIDATES.get(command)
    if not entry or hand not in entry[2]:
        return "unsupported", None, None
    return "candidate", entry[0], entry[1]


def validate(data, now, project_check):
    """Use the repository's actual packet checks with extra type/range checks."""
    try:
        raw = json.loads(data)
        if not isinstance(raw, dict):
            return None, "not an object"
        if not all(isinstance(raw.get(k), str) for k in ("command", "hand")):
            return None, "invalid command or hand type"
        for k in ("hand_y", "confidence", "timestamp"):
            value = raw.get(k)
            if type(value) not in (int, float) or not math.isfinite(value):
                return None, f"invalid {k}"
        if not 0 <= raw["hand_y"] <= 1:
            return None, "hand_y outside image"
        return project_check(data, now)
    except (ValueError, TypeError, KeyError, OverflowError):
        return None, "malformed packet"


class Audit:
    """Example latched STOP and duplicate suppression, for dry-run only.

    Restarting the audit is the deliberate rearm action. No motion is possible.
    A heartbeat or actual operator deadman is NOT implemented by this tool.
    """
    def __init__(self):
        self.stopped = False
        self.latest = None

    def handle(self, command, hand, timestamp):
        status, label, action_id = resolve(command, hand)
        if status == "stop-request":
            self.stopped = True
            return status, label, action_id
        if self.stopped:
            return "latched-stop", None, None
        if self.latest is not None and timestamp <= self.latest:
            return "duplicate-or-out-of-order", None, None
        self.latest = timestamp
        return status, label, action_id


def listen():
    from commands import check  # original project validation thresholds
    audit = Audit()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(ADDRESS)
        print(f"[AUDIT ONLY] {ADDRESS}, no SDK calls. Ctrl+C to exit.", flush=True)
        try:
            while True:
                data, _ = sock.recvfrom(4096)
                msg, reason = validate(data, time.time(), check)
                if not msg:
                    print("REJECT:", reason, flush=True)
                    continue
                raw = json.loads(data)
                status, label, action_id = audit.handle(
                    msg["command"], msg["hand"], raw["timestamp"]
                )
                print(f"{status}: {msg['command']} {msg['hand']} "
                      f"-> {label} ({action_id}) [NO MOTION]", flush=True)
        except KeyboardInterrupt:
            print("\nAudit stopped. No robot command sent.")


def sdk_audit():
    from unitree_sdk2py.g1.arm.g1_arm_action_client import (
        G1ArmActionClient, action_map,
    )
    import inspect
    print("ExecuteAction signature:", inspect.signature(G1ArmActionClient.ExecuteAction))
    print("GetActionList signature:", inspect.signature(G1ArmActionClient.GetActionList))
    ok = True
    for label, expected in EXPECTED.items():
        observed = action_map.get(label)
        match = observed == expected
        ok &= match
        print(f"{label:16} expected={expected:2} SDK={observed!s:4} "
              f"{'MATCH' if match else 'MISMATCH'}")
    print("Mapping audit:", "PASS" if ok else "FAIL")
    return ok


def query(iface):
    """Read-only service call; no automatic parsing of firmware list."""
    if not sdk_audit():
        raise SystemExit("SDK mapping mismatch; stop and investigate.")
    if iface not in {name for _, name in socket.if_nameindex()}:
        raise SystemExit(f"Interface {iface!r} does not exist.")
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
    ChannelFactoryInitialize(0, iface)
    client = G1ArmActionClient()
    client.SetTimeout(3.0)  # read-only RPC, not a motion stop deadline
    client.Init()
    code, data = client.GetActionList()
    print("GetActionList return code:", code)
    print("Firmware response:", json.dumps(data, indent=2, default=str))
    if code != 0 or data is None:
        raise SystemExit("No usable action list; do not proceed to live motion.")
    print("Read-only query returned data; manual firmware review still required.")


class Tests(unittest.TestCase):
    def test_right_point(self):
        self.assertEqual(resolve("POINT", "RIGHT"), ("candidate", "right hand up", 23))

    def test_left_point_and_wave_rejected(self):
        for cmd in ("POINT", "WAVE"):
            self.assertEqual(resolve(cmd, "LEFT")[0], "unsupported")

    def test_unsupported(self):
        for cmd in ("LIKE", "SALUTE", "DOUBLE_PEACE", "PEACE", "FIST", "unknown"):
            self.assertEqual(resolve(cmd, "BOTH")[0], "unsupported")

    def test_wrong_hand(self):
        self.assertEqual(resolve("CLAP", "LEFT")[0], "unsupported")

    def test_stop_latches(self):
        a = Audit()
        self.assertEqual(a.handle("CLAP", "BOTH", 1)[0], "candidate")
        self.assertEqual(a.handle("STOP", "RIGHT", 2)[0], "stop-request")
        self.assertEqual(a.handle("CLAP", "BOTH", 3)[0], "latched-stop")
        self.assertEqual(a.handle("STOP", "LEFT", 4)[0], "stop-request")

    def test_replay(self):
        a = Audit()
        self.assertEqual(a.handle("WAVE", "RIGHT", 2)[0], "candidate")
        self.assertEqual(a.handle("WAVE", "RIGHT", 2)[0], "duplicate-or-out-of-order")
        self.assertEqual(a.handle("WAVE", "RIGHT", 1)[0], "duplicate-or-out-of-order")

    def test_malformed(self):
        for raw in (b'[]', b'STOP', b'{"command":[]}', b'{}'):
            self.assertIsNone(validate(raw, 100, lambda *_: self.fail("must reject"))[0])

    def test_nonfinite_and_range(self):
        raw = dict(command="POINT", hand="RIGHT", hand_y=0.5, confidence=0.99, timestamp=100)
        for key, val in (("hand_y", 1.5), ("timestamp", float("nan")), ("confidence", True)):
            self.assertIsNone(validate(json.dumps({**raw, key: val}), 100,
                                       lambda *_: self.fail("must reject"))[0])

    def test_project_validation_preserved(self):
        raw = dict(command="POINT", hand="RIGHT", hand_y=0.5, confidence=0.99, timestamp=100)
        self.assertEqual(validate(json.dumps(raw), 101, lambda *_: (None, "stale")),
                         (None, "stale"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--test", action="store_true")
    group.add_argument("--listen", action="store_true", help="Read local UDP; no SDK")
    group.add_argument("--sdk-audit", action="store_true", help="Check locally installed SDK")
    group.add_argument("--query", action="store_true", help="Read robot action list only")
    parser.add_argument("--iface", help="Confirmed robot Ethernet interface for --query")
    args = parser.parse_args()
    if args.test:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
        )
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if args.listen:
        listen()
    elif args.sdk_audit:
        raise SystemExit(0 if sdk_audit() else 1)
    elif args.query:
        if not args.iface:
            parser.error("--query requires --iface")
        query(args.iface)


if __name__ == "__main__":
    main()
