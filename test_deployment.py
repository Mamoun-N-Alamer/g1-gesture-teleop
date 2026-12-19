"""Hardware-independent regression tests for the commissioning path."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import time
import unittest
from types import SimpleNamespace

from camera_source import FrameGuard, HEADER, MAGIC, PipeCameraSource, read_image_bytes
from protocol import check, check_audit, audit_packet
from safety_supervisor import Supervisor

SESSION = "a" * 32
OTHER_SESSION = "b" * 32
WHEN = 100.0


def packet(seq, gesture=None, session=SESSION):
    return check_audit(audit_packet(session, seq, WHEN, gesture), WHEN)[0]


class ProtocolTests(unittest.TestCase):
    def test_legacy_shape_unchanged(self):
        data = json.dumps(dict(command="POINT", hand="RIGHT", hand_y=.5,
                               confidence=.9, timestamp=WHEN))
        self.assertEqual(check(data, WHEN),
                         ({"command": "POINT", "hand": "RIGHT", "hand_y": .5}, None))

    def test_protocol_separation(self):
        self.assertIsNone(check(audit_packet(SESSION, 0, WHEN), WHEN)[0])
        self.assertIsNone(check_audit(b'{"timestamp":100}', WHEN)[0])

    def test_audit_gesture(self):
        msg = packet(2, ("WAVE", "RIGHT", .5, .9))
        self.assertEqual((msg["command"], msg["kind"], msg["seq"]), ("WAVE", "gesture", 2))

    def test_invalid_legacy(self):
        base = dict(command="POINT", hand="RIGHT", hand_y=.5, confidence=.9, timestamp=WHEN)
        for key, value in (("hand_y", True), ("hand_y", 2), ("command", []),
                           ("confidence", float("nan")), ("timestamp", float("inf")),
                           ("confidence", .2), ("hand", "OTHER")):
            with self.subTest(key=key, value=value):
                self.assertIsNone(check(json.dumps({**base, key: value}), WHEN)[0])

    def test_invalid_audit(self):
        base = json.loads(audit_packet(SESSION, 0, WHEN))
        for key, value in (("version", True), ("seq", -1), ("seq", True), ("session", ""),
                           ("timestamp", WHEN - 1), ("kind", "unknown"), ("hand", "RIGHT")):
            with self.subTest(key=key, value=value):
                self.assertIsNone(check_audit(json.dumps({**base, key: value}), WHEN)[0])

    def test_oversize_and_bad_json(self):
        for invalid in (b"x" * 4097, b"[]", b"{", b"\xff"):
            self.assertIsNone(check_audit(invalid, WHEN)[0])


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.s = Supervisor(watchdog=.75, cooldown=.25)

    def arm(self):
        self.assertEqual(self.s.handle(packet(0), 0)[0], "heartbeat")
        self.assertTrue(self.s.arm(.01))

    def test_starts_disarmed_and_requires_heartbeat(self):
        self.assertFalse(self.s.arm(0))
        self.s.handle(packet(0), 0)
        self.assertEqual(self.s.handle(packet(1, ("POINT", "RIGHT", .5, .9)), .01)[0], "disarmed")

    def test_candidate_only_after_arm(self):
        self.arm()
        self.assertEqual(self.s.handle(packet(1, ("POINT", "RIGHT", .5, .9)), .1),
                         ("candidate", "right hand up", 23))

    def test_wrong_hand_and_unsupported(self):
        self.arm()
        for seq, gesture in enumerate((("POINT", "LEFT", .5, .9),
                                        ("SALUTE", "RIGHT", .5, .9),
                                        ("WAVE", "LEFT", .5, .9)), 1):
            self.assertEqual(self.s.handle(packet(seq, gesture), .1)[0], "unsupported")

    def test_stop_latched_until_reset_and_manual_arm(self):
        self.arm()
        self.s.handle(packet(1, ("STOP", "RIGHT", .5, .9)), .1)
        self.assertEqual(self.s.state, "STOPPED")
        self.assertEqual(self.s.handle(packet(2, ("POINT", "RIGHT", .5, .9)), .2)[0], "latched")
        self.assertFalse(self.s.arm(.2))
        self.s.reset()
        self.assertFalse(self.s.arm(.2))
        self.s.handle(packet(3), .3)
        self.assertTrue(self.s.arm(.31))

    def test_foreign_session_stop_is_deliberately_fail_safe(self):
        self.arm()
        result = self.s.handle(packet(1, ("STOP", "RIGHT", .5, .9), OTHER_SESSION), .1)
        self.assertEqual(result[0], "stopped")
        self.assertEqual(self.s.state, "STOPPED")
        self.assertFalse(self.s.arm(.11))

    def test_out_of_order_stop_is_deliberately_fail_safe(self):
        self.arm()
        self.s.handle(packet(5), .1)
        result = self.s.handle(packet(2, ("STOP", "RIGHT", .5, .9)), .2)
        self.assertEqual(result[0], "stopped")
        self.assertEqual(self.s.state, "STOPPED")
        self.assertFalse(self.s.arm(.21))

    def test_expired_stop_is_rejected_by_wire_parser(self):
        data = audit_packet(SESSION, 1, WHEN - 1, ("STOP", "RIGHT", .5, .9))
        self.assertEqual(check_audit(data, WHEN), (None, "stale"))

    def test_watchdog_and_no_automatic_rearm(self):
        self.arm()
        self.assertTrue(self.s.tick(.75))
        self.assertEqual(self.s.state, "FAULT")
        self.s.handle(packet(1), .76)
        self.assertFalse(self.s.arm(.77))

    def test_duplicate_heartbeat_does_not_extend_watchdog(self):
        self.arm()
        self.assertEqual(self.s.handle(packet(0), .7)[0], "duplicate/out-of-order")
        self.assertTrue(self.s.tick(.75))

    def test_new_sender_session_faults(self):
        self.arm()
        self.s.handle(packet(0, session=OTHER_SESSION), .1)
        self.assertEqual(self.s.state, "FAULT")

    def test_cooldown(self):
        self.arm()
        self.s.handle(packet(1, ("POINT", "RIGHT", .5, .9)), .1)
        self.assertEqual(self.s.handle(packet(2, ("WAVE", "RIGHT", .5, .9)), .2)[0], "cooldown")

    def test_gesture_does_not_refresh_heartbeat(self):
        self.arm()
        self.s.handle(packet(1, ("WAVE", "RIGHT", .5, .9)), .6)
        self.assertTrue(self.s.tick(.75))

    def test_late_command_never_reaches_candidate(self):
        self.arm()
        self.assertEqual(self.s.handle(packet(1, ("WAVE", "RIGHT", .5, .9)), .8)[0], "latched")
        self.assertEqual(self.s.state, "FAULT")


class CameraTests(unittest.TestCase):
    def test_duplicate_frame_timeout(self):
        clock = [0.0]
        guard = FrameGuard(1.0, lambda: clock[0])
        frame = SimpleNamespace(shape=(1, 1, 3), dtype="uint8", tobytes=lambda: b"abc")
        self.assertTrue(guard.accept(frame))
        clock[0] = .5
        self.assertFalse(guard.accept(frame))
        clock[0] = 1.0
        with self.assertRaises(RuntimeError):
            guard.accept(frame)

    def test_new_image_refreshes(self):
        clock = [0.]
        guard = FrameGuard(1., lambda: clock[0])
        self.assertTrue(guard.accept(SimpleNamespace(shape=(1, 1, 3), dtype="uint8", tobytes=lambda: b"abc")))
        clock[0] = .5
        self.assertTrue(guard.accept(SimpleNamespace(shape=(1, 1, 3), dtype="uint8", tobytes=lambda: b"def")))
        clock[0] = 1.
        self.assertFalse(guard.accept(None))

    def test_invalid_dtype_does_not_refresh_frame_guard(self):
        clock = [0.]
        guard = FrameGuard(1., lambda: clock[0])
        good = SimpleNamespace(shape=(1, 1, 3), dtype="uint8", tobytes=lambda: b"abc")
        self.assertTrue(guard.accept(good))
        bad = SimpleNamespace(shape=(1, 1, 3), dtype="float32", tobytes=lambda: b"def")
        clock[0] = .5
        self.assertFalse(guard.accept(bad))
        clock[0] = 1.
        with self.assertRaises(RuntimeError):
            guard.accept(bad)

    def test_camera_library_root_override(self):
        with tempfile.TemporaryDirectory() as root:
            lib = Path(root) / "lib"
            lib.mkdir()
            args = SimpleNamespace(camera_python=sys.executable, host="robot",
                                   api="auto", camera_timeout=2., port=None,
                                   camera_startup_timeout=20.)
            with patch.dict(os.environ, {"G1_TURBOJPEG_ROOT": root,
                                         "LD_LIBRARY_PATH": "/existing"}):
                with patch("camera_source.subprocess.Popen") as popen:
                    PipeCameraSource(args)
                    env = popen.call_args.kwargs["env"]
                    self.assertEqual(env["LD_LIBRARY_PATH"], f"{lib}:/existing")

    def test_pipe_frame(self):
        r, w = os.pipe()
        try:
            os.write(w, HEADER.pack(MAGIC, 1, 1, 3) + b"abc")
            self.assertEqual(read_image_bytes(r, .5), (1, 1, b"abc"))
        finally:
            os.close(r)
            os.close(w)

    def test_pipe_bad_header(self):
        r, w = os.pipe()
        try:
            os.write(w, HEADER.pack(b"NOPE", 1, 1, 3))
            with self.assertRaises(RuntimeError):
                read_image_bytes(r, .5)
        finally:
            os.close(r)
            os.close(w)

    def test_pipe_timeout(self):
        r, w = os.pipe()
        try:
            with self.assertRaises(RuntimeError):
                read_image_bytes(r, .02)
        finally:
            os.close(r)
            os.close(w)

    def test_pipe_partial_eof(self):
        r, w = os.pipe()
        os.write(w, HEADER.pack(MAGIC, 1, 1, 3) + b"a")
        os.close(w)
        try:
            with self.assertRaises(RuntimeError):
                read_image_bytes(r, .5)
        finally:
            os.close(r)


def run_tests():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
