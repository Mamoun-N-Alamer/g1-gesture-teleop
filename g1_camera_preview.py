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
import math
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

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
        if port is None:
            raise ValueError("This TeleImager API requires --port with the head "
                             "camera's confirmed color ZeroMQ port from PC2.")
        client = factory(topic, server_host=host, color_port=port, request_bgr=True)
        return client, client.get_frame
    raise ValueError("Automatic discovery API selected; omit --port or use --api direct.")


def image_data(sample):
    """Accept only nonempty three-channel BGR images."""
    frame = getattr(sample, "bgr", None)
    shape = getattr(frame, "shape", ())
    if len(shape) != 3 or shape[2] != 3 or not all(n > 0 for n in shape):
        return None
    return frame


def preview(args, cv2, kind, factory):
    client = None
    try:
        print(f"Connecting to camera at {args.host} ({kind} API).", flush=True)
        print("Video only — no robot motion commands. Ctrl+C to cancel.", flush=True)
        client, read = open_camera(kind, factory, args.host, args.port)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        last_frame = time.monotonic()
        first = True
        while True:
            sample = read()
            frame = image_data(sample)
            now = time.monotonic()
            if frame is not None:
                if first:
                    height, width = frame.shape[:2]
                    print(f"Received BGR image: {width} x {height}.", flush=True)
                    first = False
                last_frame = now
                cv2.imshow(WINDOW, frame)
            elif now - last_frame >= args.timeout:
                raise RuntimeError(f"No usable image for {args.timeout:g} seconds. "
                                   "Check PC2 service, camera configuration, cable and versions.")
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

    def test_direct_requires_port(self):
        factory = Mock()
        with self.assertRaises(ValueError):
            open_camera("direct", factory, "robot")
        factory.assert_not_called()

    def test_direct_camera(self):
        client = Mock()
        factory = Mock(return_value=client)
        result, read = open_camera("direct", factory, "robot", 55555)
        self.assertIs(result, client)
        self.assertEqual(read, client.get_frame)
        factory.assert_called_once_with("head_camera", server_host="robot",
                                        color_port=55555, request_bgr=True)

    def test_frame_validation(self):
        good = SimpleNamespace(shape=(480, 640, 3))
        self.assertIs(image_data(SimpleNamespace(bgr=good)), good)
        for sample in (None, SimpleNamespace(bgr=None),
                       SimpleNamespace(bgr=SimpleNamespace(shape=(0, 640, 3))),
                       SimpleNamespace(bgr=SimpleNamespace(shape=(480, 640)))):
            self.assertIsNone(image_data(sample))

    def test_preview_exits_and_closes(self):
        client = Mock()
        client.get_frame.return_value = SimpleNamespace(bgr=SimpleNamespace(shape=(480, 640, 3)))
        cv2 = Mock()
        cv2.waitKey.return_value = ord("q")
        args = SimpleNamespace(host="robot", port=55555, timeout=2)
        self.assertEqual(preview(args, cv2, "direct", Mock(return_value=client)), 0)
        cv2.imshow.assert_called_once()
        client.close.assert_called_once()
        cv2.destroyAllWindows.assert_called_once()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check imports; no connection")
    modes.add_argument("--test", action="store_true", help="Run offline mock tests")
    parser.add_argument("--host", default="192.168.123.164", help="PC2 camera server IP")
    parser.add_argument("--port", type=port_number, help="Confirmed head color ZMQ port (direct API)")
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
