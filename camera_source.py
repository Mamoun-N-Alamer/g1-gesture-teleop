"""Selectable capture input for offline recognition and simulation.
Duplicate image content is a conservative freeze heuristic, not proof of freshness.
"""
import hashlib
import math
import os
from pathlib import Path
import select
import struct
import subprocess
import time


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("timeout must be positive and finite")
    return seconds


def add_camera_arguments(parser):
    parser.add_argument("--camera", choices=("webcam", "g1"), default="webcam")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--host", default="192.168.123.164", help="G1 camera server address")
    parser.add_argument("--port", type=int, help="Confirmed color ZeroMQ port for direct API")
    parser.add_argument("--camera-timeout", type=positive_seconds, default=2.0,
                        help="Timeout for unchanged/missing images (seconds)")
    parser.add_argument("--api", choices=("auto", "discovery", "direct"), default="auto")
    parser.add_argument("--camera-python", default=str(Path.home() / "g1-camera-env/bin/python"),
                        help="Interpreter in the dedicated TeleImager environment")
    parser.add_argument("--camera-startup-timeout", type=positive_seconds, default=20.0)


def valid_bgr_image(frame):
    """Check 8-bit three-channel frames without importing NumPy at module load."""
    shape = getattr(frame, "shape", ())
    return (len(shape) == 3 and shape[2] == 3 and all(n > 0 for n in shape)
            and str(getattr(frame, "dtype", "")) == "uint8")


class FrameGuard:
    def __init__(self, timeout, clock=time.monotonic):
        self.timeout = positive_seconds(timeout)
        self.clock = clock
        self.last_new = clock()
        self.digest = None

    def accept(self, frame):
        if valid_bgr_image(frame):
            digest = hashlib.blake2b(frame.tobytes(), digest_size=16).digest()
            if digest != self.digest:
                self.digest = digest
                self.last_new = self.clock()
                return True
        if self.clock() - self.last_new >= self.timeout:
            raise RuntimeError("No new camera image (missing, invalid or identical frames). "
                               "Check camera service and reconnect.")
        return False


class CameraSource:
    def __init__(self, read, close, timeout, clock=time.monotonic, sleep=time.sleep):
        self._read, self._close = read, close
        self.guard = FrameGuard(timeout, clock)
        self.sleep = sleep
        self.closed = False

    def read(self):
        while not self.closed:
            frame = self._read()
            if self.guard.accept(frame):
                return frame
            self.sleep(0.02)
        raise RuntimeError("Camera source closed")

    def close(self):
        if not self.closed:
            self.closed = True
            self._close()


def open_source(args=None):
    """Open a webcam or G1 image-only subscription; lazily import drivers."""
    if args is None:
        from types import SimpleNamespace
        args = SimpleNamespace(camera="webcam", camera_index=0, camera_timeout=2.0)
    if args.camera == "webcam":
        import cv2
        cap = cv2.VideoCapture(args.camera_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open webcam {args.camera_index}")

        def read():
            ok, frame = cap.read()
            return frame if ok else None

        return CameraSource(read, cap.release, args.camera_timeout)

    return PipeCameraSource(args)


def open_g1_local(args):
    """Used only inside the camera worker's dedicated environment."""
    from g1_camera_preview import detect_backend, open_camera, image_data, port_number
    port = port_number(args.port) if args.port is not None else None
    if args.api == "auto" and port is None:
        kind, factory = detect_backend()
    elif args.api == "discovery":
        from teleimager.image_client import ImageClient as factory
        kind = "discovery"
    else:
        from teleimager.client import TeleImageClient as factory
        kind = "direct"
    client, read = open_camera(kind, factory, args.host, port)
    return CameraSource(lambda: image_data(read()), client.close, args.camera_timeout)


# Local anonymous pipe framing, never exposed on the robot network.
HEADER = struct.Struct("!4sIII")
MAGIC = b"G1IM"
MAX_IMAGE_BYTES = 32 * 1024 * 1024


def read_exact(fd, size, deadline):
    result = bytearray()
    while len(result) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            raise RuntimeError("Camera worker timed out. Check camera server and Ethernet.")
        chunk = os.read(fd, size - len(result))
        if not chunk:
            raise RuntimeError("Camera worker exited; inspect its error above.")
        result.extend(chunk)
    return bytes(result)


def read_image_bytes(fd, timeout):
    deadline = time.monotonic() + timeout
    magic, width, height, length = HEADER.unpack(read_exact(fd, HEADER.size, deadline))
    if (magic != MAGIC or not 1 <= width <= 8192 or not 1 <= height <= 8192
            or length != width * height * 3 or length > MAX_IMAGE_BYTES):
        raise RuntimeError("Invalid camera worker frame header.")
    return width, height, read_exact(fd, length, deadline)


class PipeCameraSource:
    """G1 reader runs in a separate process so TeleImager dependencies stay isolated."""
    def __init__(self, args):
        python = Path(args.camera_python).expanduser()
        if not python.is_file():
            raise RuntimeError(f"Camera interpreter missing: {python}")
        worker = Path(__file__).resolve().with_name("g1_camera_worker.py")
        cmd = [str(python), "-u", str(worker), "--host", args.host, "--api", args.api,
               "--camera-timeout", str(args.camera_timeout)]
        if args.port is not None:
            cmd += ["--port", str(args.port)]
        env = os.environ.copy()
        lib_root = Path(env.get("G1_TURBOJPEG_ROOT", str(Path.home() / ".local/libjpeg-turbo"))).expanduser()
        native = [str(lib_root / name) for name in ("lib64", "lib")
                  if (lib_root / name).is_dir()]
        if native:
            if env.get("LD_LIBRARY_PATH"):
                native.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = ":".join(native)
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0, env=env)
        self.timeout = args.camera_timeout
        self.startup_timeout = args.camera_startup_timeout
        self.first = True
        self.closed = False

    def read(self):
        import numpy as np
        if self.closed:
            raise RuntimeError("Camera worker is closed")
        timeout = self.startup_timeout if self.first else self.timeout
        width, height, data = read_image_bytes(self.process.stdout.fileno(), timeout)
        self.first = False
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).copy()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.process.stdout.close()
