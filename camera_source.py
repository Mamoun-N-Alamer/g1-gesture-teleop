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


def add_camera_arguments(parser, *, allow_sdk=False):
    choices = ("webcam", "g1", "g1-sdk") if allow_sdk else ("webcam", "g1")
    parser.add_argument("--camera", choices=choices, default="webcam")
    if allow_sdk:
        parser.add_argument("--sdk-iface", help="Verified robot Ethernet interface for g1-sdk (e.g. eno1)")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--host", default="192.168.123.164", help="G1 camera server address")
    parser.add_argument("--port", type=int, help="Confirmed color ZeroMQ port for direct API")
    parser.add_argument("--camera-timeout", type=positive_seconds, default=2.0,
                        help="Timeout for unchanged/missing images (seconds)")
    parser.add_argument("--api", choices=("auto", "discovery", "direct"), default="auto")
    parser.add_argument("--camera-python",
                        help="Override worker Python (defaults to ~/g1-camera-env/bin/python or ~/g1-sdk-env/bin/python)")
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
    """Open a webcam or G1 image-only source; lazily import drivers."""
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

    if args.camera not in ("g1", "g1-sdk"):
        raise RuntimeError(f"Unsupported camera source: {args.camera}")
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


def decode_sdk_image(code, data, cv2, np):
    """Reject failed, malformed or oversized native SDK responses."""
    if code != 0:
        raise RuntimeError(f"SDK camera request failed (code {code}); no automatic retry")
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise RuntimeError("Empty or oversized SDK camera image")
    jpeg = bytes(data)
    if not jpeg.startswith(b"\xff\xd8"):
        raise RuntimeError("SDK camera response is not JPEG")
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if not valid_bgr_image(frame) or frame.nbytes > MAX_IMAGE_BYTES:
        raise RuntimeError("SDK camera JPEG did not decode to a bounded uint8 BGR frame")
    return frame


def sdk_interface(args):
    iface = getattr(args, "sdk_iface", None)
    if not iface or not iface.strip():
        raise RuntimeError("g1-sdk requires --sdk-iface with the verified Ethernet interface")
    if args.port is not None or args.api != "auto":
        raise RuntimeError("--port and --api apply only to the TeleImager backend")
    return iface


def open_g1_sdk_local(args):
    """Video-only DDS client, isolated from the perception interpreter."""
    iface = sdk_interface(args)
    import cv2
    import numpy as np
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.video.video_client import VideoClient

    ChannelFactoryInitialize(0, iface)
    client = VideoClient()
    client.SetTimeout(min(3.0, args.camera_timeout))
    client.Init()
    next_request = 0.0

    def read():
        nonlocal next_request
        time.sleep(max(0.0, next_request - time.monotonic()))
        next_request = time.monotonic() + 0.1  # tested upper request rate: 10 Hz
        return decode_sdk_image(*client.GetImageSample(), cv2, np)

    # The isolated process owns the SDK/DDS context. Parent closes the pipe
    # and terminates the process on exit, missing frames or a stalled RPC.
    return CameraSource(read, lambda: None, args.camera_timeout)


# Local anonymous pipe framing, never exposed on the robot network.
HEADER = struct.Struct("!4sIII")
MAGIC = b"G1IM"
SDK_FRAME_REQUEST = b"R"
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
    """Run the selected robot camera in its own dependency/DDS process."""
    def __init__(self, args):
        backend = getattr(args, "camera", "g1")
        if backend not in ("g1", "g1-sdk"):
            raise RuntimeError(f"Unsupported worker backend: {backend}")
        iface = sdk_interface(args) if backend == "g1-sdk" else None
        default_env = "g1-sdk-env" if iface is not None else "g1-camera-env"
        python = Path(args.camera_python or Path.home() / default_env / "bin/python").expanduser()
        if not python.is_file():
            raise RuntimeError(f"Camera interpreter missing: {python}")
        worker = Path(__file__).resolve().with_name("g1_camera_worker.py")
        cmd = [str(python), "-u", str(worker), "--camera", backend,
               "--camera-timeout", str(args.camera_timeout)]
        env = os.environ.copy()
        if backend == "g1-sdk":
            cmd += ["--sdk-iface", iface]
        else:
            cmd += ["--host", args.host, "--api", args.api]
            if args.port is not None:
                cmd += ["--port", str(args.port)]
            lib_root = Path(env.get("G1_TURBOJPEG_ROOT", str(Path.home() / ".local/libjpeg-turbo"))).expanduser()
            native = [str(lib_root / name) for name in ("lib64", "lib")
                      if (lib_root / name).is_dir()]
            if native:
                if env.get("LD_LIBRARY_PATH"):
                    native.append(env["LD_LIBRARY_PATH"])
                env["LD_LIBRARY_PATH"] = ":".join(native)
        self.pull = backend == "g1-sdk"
        # Native snapshots are requested on demand; no prefetch from the
        # camera worker while perception is busy. TeleImager is unchanged.
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                        stdin=subprocess.PIPE if self.pull else None,
                                        bufsize=0, env=env)
        self.timeout = args.camera_timeout
        self.startup_timeout = args.camera_startup_timeout
        self.first = True
        self.closed = False

    def read(self):
        import numpy as np
        if self.closed:
            raise RuntimeError("Camera worker is closed")
        timeout = self.startup_timeout if self.first else self.timeout
        if self.pull:
            try:
                if self.process.stdin.write(SDK_FRAME_REQUEST) != len(SDK_FRAME_REQUEST):
                    raise RuntimeError("Incomplete camera request")
            except (BrokenPipeError, OSError) as error:
                raise RuntimeError("Native camera worker exited; inspect its error above.") from error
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
            try:
                if self.pull:
                    self.process.stdin.close()
            finally:
                self.process.stdout.close()
