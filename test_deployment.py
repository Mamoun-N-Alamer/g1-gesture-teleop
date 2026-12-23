"""Hardware-independent regression tests for the commissioning path."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import time
import unittest
from types import SimpleNamespace

from camera_source import (FrameGuard, HEADER, MAGIC, PipeCameraSource, read_image_bytes,
                           add_camera_arguments, decode_sdk_image, open_g1_sdk_local, SDK_FRAME_REQUEST)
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


class NativeSDKCameraTests(unittest.TestCase):
    def args(self, **values):
        defaults = dict(camera="g1-sdk", camera_python=sys.executable,
                        sdk_iface="eno1", host="unused", api="auto", port=None,
                        camera_timeout=2., camera_startup_timeout=20.)
        return SimpleNamespace(**{**defaults, **values})

    def test_cli_sdk_opt_in(self):
        import argparse
        parser = argparse.ArgumentParser()
        add_camera_arguments(parser, allow_sdk=True)
        args = parser.parse_args(["--camera", "g1-sdk", "--sdk-iface", "eno1"])
        self.assertEqual(args.camera, "g1-sdk")
        self.assertEqual(args.sdk_iface, "eno1")
        sender = argparse.ArgumentParser()
        add_camera_arguments(sender)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            sender.parse_args(["--camera", "g1-sdk"])

    def test_sdk_default_environment_and_no_turbojpeg_injection(self):
        with tempfile.TemporaryDirectory() as root:
            home = Path(root)
            python = home / "g1-sdk-env/bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            turbo = home / ".local/libjpeg-turbo/lib"
            turbo.mkdir(parents=True)
            with patch("camera_source.Path.home", return_value=home):
                with patch.dict(os.environ, {"G1_TURBOJPEG_ROOT": str(turbo.parent),
                                             "LD_LIBRARY_PATH": "/existing"}):
                    with patch("camera_source.subprocess.Popen") as popen:
                        PipeCameraSource(self.args(camera_python=None))
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[0], str(python))
        self.assertEqual(cmd[cmd.index("--camera") + 1], "g1-sdk")
        self.assertEqual(cmd[cmd.index("--sdk-iface") + 1], "eno1")
        self.assertNotIn("--host", cmd)
        self.assertNotIn("--port", cmd)
        self.assertEqual(popen.call_args.kwargs["env"]["LD_LIBRARY_PATH"], "/existing")

    def test_sdk_iface_required_and_teleimager_options_rejected(self):
        for kwargs in (dict(sdk_iface=None), dict(sdk_iface=""),
                       dict(port=55555), dict(api="direct")):
            with self.subTest(kwargs=kwargs), patch("camera_source.subprocess.Popen") as popen:
                with self.assertRaises(RuntimeError):
                    PipeCameraSource(self.args(**kwargs))
                popen.assert_not_called()

    def test_sdk_decode_good_frame(self):
        cv2, np = Mock(), Mock()
        frame = SimpleNamespace(shape=(1, 2, 3), dtype="uint8", nbytes=6)
        cv2.imdecode.return_value = frame
        result = decode_sdk_image(0, b"\xff\xd8jpeg", cv2, np)
        self.assertIs(result, frame)
        np.frombuffer.assert_called_once_with(b"\xff\xd8jpeg", dtype=np.uint8)
        cv2.imdecode.assert_called_once_with(np.frombuffer.return_value, cv2.IMREAD_COLOR)

    def test_sdk_bad_response_does_not_decode(self):
        for code, data in ((3104, b"\xff\xd8jpeg"), (0, b""), (0, b"bad")):
            with self.subTest(code=code, data=data):
                cv2, np = Mock(), Mock()
                with self.assertRaises(RuntimeError):
                    decode_sdk_image(code, data, cv2, np)
                cv2.imdecode.assert_not_called()

    def test_sdk_invalid_decoded_frame(self):
        for frame in (None, SimpleNamespace(shape=(1, 1, 3), dtype="float32", nbytes=12),
                      SimpleNamespace(shape=(4096, 4096, 3), dtype="uint8", nbytes=50331648)):
            with self.subTest(frame=frame):
                cv2, np = Mock(), Mock()
                cv2.imdecode.return_value = frame
                with self.assertRaises(RuntimeError):
                    decode_sdk_image(0, b"\xff\xd8jpeg", cv2, np)

    def test_native_source_uses_video_client_and_rejects_failed_rpc(self):
        client = Mock()
        client.GetImageSample.side_effect = [(0, b"\xff\xd8jpeg"), (3104, b"")]
        cv2, np, initialize = Mock(), Mock(), Mock()
        frame = SimpleNamespace(shape=(1, 1, 3), dtype="uint8", nbytes=3,
                                tobytes=lambda: b"abc")
        cv2.imdecode.return_value = frame
        modules = {
            "cv2": cv2, "numpy": np,
            "unitree_sdk2py.core.channel": SimpleNamespace(ChannelFactoryInitialize=initialize),
            "unitree_sdk2py.go2.video.video_client": SimpleNamespace(VideoClient=lambda: client),
        }
        with patch.dict(sys.modules, modules):
            with patch("camera_source.time.sleep") as sleep, patch("camera_source.time.monotonic", return_value=1.0):
                source = open_g1_sdk_local(self.args())
                try:
                    self.assertIs(source.read(), frame)
                    with self.assertRaisesRegex(RuntimeError, "3104"):
                        source.read()
                finally:
                    source.close()
        initialize.assert_called_once_with(0, "eno1")
        client.SetTimeout.assert_called_once_with(2.)
        client.Init.assert_called_once()
        self.assertEqual(client.GetImageSample.call_count, 2)
        self.assertGreater(sleep.call_args.args[0], 0)  # rate-limited second request

    def test_sdk_worker_isolates_native_stdout(self):
        # Run the actual worker entrypoint with a fake SDK source. A native
        # library writing to fd 1 must not corrupt the dedicated image pipe.
        script = """
import os
import sys
from types import SimpleNamespace
import g1_camera_worker as worker
class FakeSource:
    n = 0
    def read(self):
        self.n += 1
        if self.n > 1:
            raise RuntimeError("mock capture fault")
        os.write(1, b"native SDK log\\n")
        print("Python SDK log")
        return SimpleNamespace(shape=(1, 1, 3), tobytes=lambda: b"abc")
    def close(self):
        pass
worker.open_g1_sdk_local = lambda args: FakeSource()
sys.argv = ["g1_camera_worker.py", "--camera", "g1-sdk", "--sdk-iface", "eno1"]
sys.exit(worker.main())
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True,
                                input=SDK_FRAME_REQUEST * 2, timeout=5, cwd=Path(__file__).resolve().parent)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, HEADER.pack(MAGIC, 1, 1, 3) + b"abc")
        self.assertIn(b"native SDK log", result.stderr)
        self.assertIn(b"Python SDK log", result.stderr)
        self.assertIn(b"mock capture fault", result.stderr)
        # No demand -> no capture and no binary output, only clean EOF.
        idle = subprocess.run([sys.executable, "-c", script], capture_output=True,
                              input=b"", timeout=5, cwd=Path(__file__).resolve().parent)
        self.assertEqual(idle.returncode, 0)
        self.assertEqual(idle.stdout, b"")
        self.assertNotIn(b"native SDK log", idle.stderr)
        invalid = subprocess.run([sys.executable, "-c", script], capture_output=True,
                                 input=b"X", timeout=5, cwd=Path(__file__).resolve().parent)
        self.assertEqual(invalid.returncode, 1)
        self.assertEqual(invalid.stdout, b"")

    def test_sdk_pull_request_for_each_read(self):
        with patch("camera_source.subprocess.Popen") as popen:
            with patch("camera_source.read_image_bytes", return_value=(1, 1, b"abc")) as read_frame:
                process = popen.return_value
                process.stdin.write.return_value = 1
                source = PipeCameraSource(self.args())
                self.assertEqual(popen.call_args.kwargs["stdin"], subprocess.PIPE)
                self.assertEqual(process.stdin.write.call_count, 0)
                self.assertEqual(source.read().tobytes(), b"abc")
                self.assertEqual(source.read().tobytes(), b"abc")
                self.assertEqual(process.stdin.write.call_count, 2)
                process.stdin.write.assert_called_with(SDK_FRAME_REQUEST)
                self.assertEqual(read_frame.call_args_list[0].args[1], 20.)
                self.assertEqual(read_frame.call_args_list[1].args[1], 2.)
                source.close()
                process.stdin.close.assert_called_once()

    def test_sdk_sender_guard(self):
        from commands import send
        with patch("commands.socket.socket") as sock:
            with self.assertRaisesRegex(RuntimeError, "supervised audit"):
                send(self.args(), audit=False)
            sock.assert_not_called()

    def test_native_audit_allowlist_and_packets(self):
        from commands import send, native_audit_allowed
        from protocol import ADDRESS
        self.assertTrue(native_audit_allowed("POINT", "RIGHT"))
        self.assertTrue(native_audit_allowed("HANDS_UP", "BOTH"))
        for side in ("LEFT", "RIGHT", "BOTH"):
            self.assertTrue(native_audit_allowed("STOP", side))
        for command in ("WAVE", "HUG", "HEART", "LIKE", "CLAP", "SALUTE"):
            for side in ("LEFT", "RIGHT", "BOTH"):
                self.assertFalse(native_audit_allowed(command, side))
        self.assertFalse(native_audit_allowed("POINT", "LEFT"))
        # Feed controlled interpreter outputs to the actual sender, intercept
        # the socket so no UDP or robot calls occur during the unit test.
        def frames():
            yield None, []
        events = [("WAVE", "RIGHT", .5, .9), ("HUG", "BOTH", .5, .9),
                  ("POINT", "RIGHT", .5, .9), ("HANDS_UP", "BOTH", .5, .9),
                  ("STOP", "LEFT", .5, .9)]
        gestures = SimpleNamespace(camera_hands=lambda args: frames(),
                                   classify=Mock(), load_classifier=lambda: None,
                                   show=Mock())
        with patch.dict(sys.modules, {"gestures": gestures}):
            with patch("commands.socket.socket") as socket_factory, patch("commands.time.time", return_value=WHEN):
                with patch("commands.Interpreter.update", return_value=events):
                    with patch("builtins.print"):
                        send(self.args(), audit=True)
        sock = socket_factory.return_value.__enter__.return_value
        packets = []
        for call in sock.sendto.call_args_list:
            data, address = call.args
            self.assertEqual(address, ADDRESS)
            msg, reason = check_audit(data, WHEN)
            self.assertIsNone(reason)
            packets.append(msg)
        self.assertEqual([p["kind"] for p in packets], ["heartbeat", "gesture", "gesture", "gesture"])
        self.assertEqual([p["command"] for p in packets[1:]], ["POINT", "HANDS_UP", "STOP"])
        self.assertEqual([p["seq"] for p in packets], list(range(4)))

    def test_inspect_combined_gestures_without_udp(self):
        from commands import inspect
        # Two open palms sufficiently far apart -> HUG through actual Interpreter.
        def frames():
            for _ in range(5):
                yield None, [dict(side="Left", vector=None, wrist_x=.15, wrist_y=.4),
                             dict(side="Right", vector=None, wrist_x=.85, wrist_y=.4)]

        gestures = SimpleNamespace(camera_hands=lambda args: frames(),
                                   classify=lambda model, vector: ("STOP", .95),
                                   load_classifier=lambda: None, show=Mock())
        with patch.dict(sys.modules, {"gestures": gestures}):
            with patch("commands.socket.socket") as sock, patch("builtins.print") as output:
                inspect(self.args())
                sock.assert_not_called()
                self.assertTrue(any("Detected: BOTH HUG" in str(call)
                                    for call in output.call_args_list))



def run_tests():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
