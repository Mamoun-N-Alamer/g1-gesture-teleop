#!/usr/bin/env python3
"""View the Unitree G1 head camera over Ethernet (video only).

Install the TeleImager viewer matching the server version, in a dedicated venv.
    python g1_camera_preview.py --check
    python g1_camera_preview.py --host 192.168.123.164
    python g1_camera_preview.py --host 192.168.123.164 --port SERVER_COLOR_PORT
    python g1_camera_preview.py --test

No Unitree motion SDK, gesture transmission, or robot control is used.
"""
import argparse
import importlib
import importlib.metadata
import inspect
import math
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from camera_source import FrameGuard, valid_bgr_image

WINDOW = "G1 head camera (Q / Esc to quit)"


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be in 1..65535")
    return port


def detect_backend(import_module=importlib.import_module):
    """Discover the installed package's client API without opening a connection."""
    errors = []
    for module_name, class_name, kind in (
        ("teleimager.image_client", "ImageClient", "discovery"),
        ("teleimager.client", "TeleImageClient", "direct"),
    ):
        try:
            return kind, getattr(import_module(module_name), class_name)
        except (ImportError, AttributeError) as error:
            errors.append(f"{module_name}: {error}")
    raise RuntimeError("No compatible TeleImager client found. Match PC2's "
                       "TeleImager version and check its native JPEG dependency.\n"
                       + "\n".join(errors))


def open_camera(kind, factory, host, port=None, topic="head_camera"):
    """Return (client, read function). No controls or movement commands."""
    if kind == "discovery" and port is None:
        client = factory(host=host, request_bgr=True)
        try:
            config = client.get_cam_config()
            if not isinstance(config, dict) or topic not in config:
                raise RuntimeError(f"Server did not advertise {topic!r}.")
            head = config[topic]
            if not isinstance(head, dict):
                raise RuntimeError("Invalid head-camera configuration.")
            if head.get("enable_zmq") is False or head.get("enable_color_zmq") is False:
                raise RuntimeError("Head camera ZeroMQ color streaming is disabled.")
            print("Head camera configuration:", head, flush=True)
            return client, client.get_head_frame
        except BaseException:
            client.close()
            raise
    if kind == "direct":
        # TeleImager 2.0.x uses zmq_port; 2.1.x uses color_port.
        # In 2.0.8, the public class signature exposes (topic, *args, **kwargs)
        # through __new__, while __init__ declares the actual port argument.
        port_arg = None
        for constructor in (factory, getattr(factory, "__init__", None)):
            try:
                parameters = inspect.signature(constructor).parameters
            except (TypeError, ValueError):
                continue
            port_args = [name for name in ("color_port", "zmq_port")
                         if name in parameters]
            if len(port_args) == 1:
                port_arg = port_args[0]
                break
        if port_arg is None:
            raise RuntimeError("Unrecognized TeleImageClient constructor; "
                               "check the installed TeleImager version.")
        if port is None:
            scan = getattr(factory, "scan", None)
            if not callable(scan):
                raise ValueError("This API requires --port with the confirmed "
                                 "head camera color ZeroMQ port from PC2.")
            try:
                config, from_server = scan(host)
            except Exception as error:
                raise RuntimeError(
                    f"Camera configuration query to {host} failed: {error}. "
                    "Check the camera service on PC2 or supply its confirmed "
                    "head-camera color port with --port."
                ) from error
            # Reject cached configurations: the robot may have changed ports.
            if not from_server:
                raise RuntimeError("Camera configuration server is unreachable; "
                                   "cached configuration not accepted.")
            head = config.get(topic) if isinstance(config, dict) else None
            if not isinstance(head, dict):
                raise RuntimeError(f"Server did not advertise {topic!r}.")
            enable_key, port_key = (("enable_color_zmq", "color_zmq_port")
                                    if port_arg == "color_port"
                                    else ("enable_zmq", "zmq_port"))
            if head.get(enable_key) is not True:
                raise RuntimeError("Head camera ZeroMQ color streaming is disabled "
                                   "or the client/server configuration schemas differ.")
            if port_key not in head:
                raise RuntimeError(f"Head camera config does not contain {port_key}. "
                                   "Verify the PC2 TeleImager version.")
            port = port_number(head[port_key])
            print("Head camera configuration:", head, flush=True)
        client = factory(topic, server_host=host, request_bgr=True, **{port_arg: port})
        return client, client.get_frame
    raise ValueError("Automatic discovery API selected; omit --port or use --api direct.")


def image_data(sample):
    """Accept only nonempty uint8 three-channel BGR images."""
    frame = getattr(sample, "bgr", None)
    return frame if valid_bgr_image(frame) else None


def preview(args, cv2, kind, factory):
    client = None
    try:
        print(f"Connecting to camera at {args.host} ({kind} API).", flush=True)
        print("Video only — no robot motion commands. Ctrl+C to cancel.", flush=True)
        client, read = open_camera(kind, factory, args.host, args.port)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        guard = FrameGuard(args.timeout)
        first = True
        while True:
            sample = read()
            frame = image_data(sample)
            if guard.accept(frame):
                if first:
                    height, width = frame.shape[:2]
                    print(f"Received BGR image: {width} x {height}.", flush=True)
                    first = False
                cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        return 0
    finally:
        try:
            if client is not None:
                client.close()
        finally:
            cv2.destroyAllWindows()


class Tests(unittest.TestCase):
    def test_discovery(self):
        cls = Mock()
        importer = Mock(return_value=SimpleNamespace(ImageClient=cls))
        self.assertEqual(detect_backend(importer), ("discovery", cls))

    def test_direct_fallback(self):
        cls = Mock()
        importer = Mock(side_effect=[ImportError("legacy API absent"),
                                     SimpleNamespace(TeleImageClient=cls)])
        self.assertEqual(detect_backend(importer), ("direct", cls))

    def test_discovery_config(self):
        client = Mock()
        client.get_cam_config.return_value = {"head_camera": {"enable_zmq": True}}
        factory = Mock(return_value=client)
        result, read = open_camera("discovery", factory, "192.168.123.164")
        self.assertIs(result, client)
        self.assertEqual(read, client.get_head_frame)
        factory.assert_called_once_with(host="192.168.123.164", request_bgr=True)

    def test_disabled_camera_closes(self):
        client = Mock()
        client.get_cam_config.return_value = {"head_camera": {"enable_zmq": False}}
        with self.assertRaises(RuntimeError):
            open_camera("discovery", Mock(return_value=client), "robot")
        client.close.assert_called_once()

    def direct_factory(self, port_arg="color_port", client=None):
        factory = Mock(return_value=client or Mock())
        factory.__signature__ = inspect.Signature([
            inspect.Parameter("topic", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            inspect.Parameter("server_host", inspect.Parameter.KEYWORD_ONLY),
            inspect.Parameter(port_arg, inspect.Parameter.KEYWORD_ONLY),
            inspect.Parameter("request_bgr", inspect.Parameter.KEYWORD_ONLY),
        ])
        factory.scan = None
        return factory

    def test_direct_requires_port_without_scan(self):
        factory = self.direct_factory()
        with self.assertRaises(ValueError):
            open_camera("direct", factory, "robot")
        factory.assert_not_called()

    def test_direct_camera(self):
        for port_arg in ("zmq_port", "color_port"):
            with self.subTest(port_arg=port_arg):
                client = Mock()
                factory = self.direct_factory(port_arg, client)
                result, read = open_camera("direct", factory, "robot", 55555)
                self.assertIs(result, client)
                self.assertEqual(read, client.get_frame)
                factory.assert_called_once_with("head_camera", server_host="robot",
                                                request_bgr=True, **{port_arg: 55555})

    def test_direct_208_wrapped_constructor(self):
        # Reproduce the class and __init__ signatures observed on the lab laptop.
        class Client:
            def __new__(cls, topic, *args, **kwargs):
                return super().__new__(cls)

            def __init__(self, camera_topic, server_host, zmq_port, request_bgr=False):
                self.arguments = (camera_topic, server_host, zmq_port, request_bgr)

            def get_frame(self):
                return None

            @staticmethod
            def scan(host):
                return {"head_camera": {"enable_zmq": True, "zmq_port": 55555}}, True

        self.assertNotIn("zmq_port", inspect.signature(Client).parameters)
        self.assertIn("zmq_port", inspect.signature(Client.__init__).parameters)
        for port in (None, 55555):
            with self.subTest(port=port):
                client, read = open_camera("direct", Client, "robot", port)
                self.assertEqual(client.arguments, ("head_camera", "robot", 55555, True))
                self.assertEqual(read, client.get_frame)

    def test_direct_scan_error(self):
        factory = self.direct_factory("zmq_port")
        factory.scan = Mock(side_effect=RuntimeError("Failed to get camera configuration."))
        with self.assertRaisesRegex(RuntimeError, "Check the camera service on PC2"):
            open_camera("direct", factory, "robot")
        factory.assert_not_called()

    def test_direct_scan_fresh_config(self):
        for port_arg, enable_key, config_key in (
            ("zmq_port", "enable_zmq", "zmq_port"),
            ("color_port", "enable_color_zmq", "color_zmq_port"),
        ):
            with self.subTest(port_arg=port_arg):
                factory = self.direct_factory(port_arg)
                factory.scan = Mock(return_value=({"head_camera": {
                    enable_key: True, config_key: 55555}}, True))
                open_camera("direct", factory, "robot")
                factory.scan.assert_called_once_with("robot")
                factory.assert_called_once_with("head_camera", server_host="robot",
                                                request_bgr=True, **{port_arg: 55555})

    def test_direct_rejects_cached_missing_disabled_and_wrong_schema(self):
        valid = {"head_camera": {"enable_zmq": True, "zmq_port": 55555}}
        for config, fresh in (
            (valid, False), ({}, True),
            ({"head_camera": {"enable_zmq": False, "zmq_port": 55555}}, True),
            ({"head_camera": {"enable_color_zmq": True, "color_zmq_port": 55555}}, True),
        ):
            with self.subTest(config=config, fresh=fresh):
                factory = self.direct_factory("zmq_port")
                factory.scan = Mock(return_value=(config, fresh))
                with self.assertRaises(RuntimeError):
                    open_camera("direct", factory, "robot")
                factory.assert_not_called()

    def test_frame_validation(self):
        good = SimpleNamespace(shape=(480, 640, 3), dtype="uint8")
        self.assertIs(image_data(SimpleNamespace(bgr=good)), good)
        for sample in (None, SimpleNamespace(bgr=None),
                       SimpleNamespace(bgr=SimpleNamespace(shape=(0, 640, 3))),
                       SimpleNamespace(bgr=SimpleNamespace(shape=(480, 640), dtype="uint8")),
                       SimpleNamespace(bgr=SimpleNamespace(shape=(480, 640, 3), dtype="float32"))):
            self.assertIsNone(image_data(sample))

    def test_preview_exits_and_closes(self):
        client = Mock()
        client.get_frame.return_value = SimpleNamespace(bgr=SimpleNamespace(shape=(480, 640, 3), dtype="uint8", tobytes=lambda: b"frame"))
        cv2 = Mock()
        cv2.waitKey.return_value = ord("q")
        args = SimpleNamespace(host="robot", port=55555, timeout=2)
        self.assertEqual(preview(args, cv2, "direct", self.direct_factory(client=client)), 0)
        cv2.imshow.assert_called_once()
        client.close.assert_called_once()
        cv2.destroyAllWindows.assert_called_once()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check imports; no connection")
    modes.add_argument("--test", action="store_true", help="Run offline mock tests")
    parser.add_argument("--host", default="192.168.123.164", help="PC2 camera server IP")
    parser.add_argument("--port", type=port_number, help="Confirmed head color ZMQ port (optional when server scan is supported)")
    parser.add_argument("--api", choices=("auto", "discovery", "direct"), default="auto")
    parser.add_argument("--timeout", type=positive_seconds, default=10.0,
                        help="Missing-image polling timeout in seconds; not an RPC timeout")
    args = parser.parse_args()
    if args.test:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        return 0 if result.wasSuccessful() else 1
    try:
        import cv2
        if args.api == "auto" and args.port is None:
            kind, factory = detect_backend()
        elif args.api == "discovery":
            kind = "discovery"
            from teleimager.image_client import ImageClient as factory
        else:
            kind = "direct"
            from teleimager.client import TeleImageClient as factory
        print(f"TeleImager {importlib.metadata.version('teleimager')}; API: {kind}")
        print(f"OpenCV {cv2.__version__}")
        if args.check:
            print("Imports OK. No robot connection attempted.")
            return 0
        return preview(args, cv2, kind, factory)
    except KeyboardInterrupt:
        print("\nPreview cancelled.")
        return 130
    except Exception as error:
        print(f"Camera preview failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
