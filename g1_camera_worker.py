"""Video-only worker in the selected dedicated camera/SDK environment."""
import argparse
import contextlib
import os
import sys

from camera_source import (add_camera_arguments, open_g1_local, open_g1_sdk_local,
                           HEADER, MAGIC, MAX_IMAGE_BYTES, SDK_FRAME_REQUEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_camera_arguments(parser, allow_sdk=True)
    args = parser.parse_args()
    binary = sys.stdout.buffer
    if args.camera == "g1-sdk":
        # Native DDS/SDK libraries may write directly to fd 1. Keep the
        # original pipe descriptor solely for image packets.
        binary = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    # Third-party Python logs go to stderr, never to the image pipe.
    with contextlib.redirect_stdout(sys.stderr):
        source = None
        try:
            source = (open_g1_sdk_local(args) if args.camera == "g1-sdk"
                      else open_g1_local(args))
            while True:
                if args.camera == "g1-sdk":
                    request = sys.stdin.buffer.read(1)
                    if not request:
                        return 0
                    if request != SDK_FRAME_REQUEST:
                        raise RuntimeError("Invalid native camera frame request")
                frame = source.read()
                height, width = frame.shape[:2]
                data = frame.tobytes()
                if len(data) != width * height * 3 or len(data) > MAX_IMAGE_BYTES:
                    raise RuntimeError("Unexpected image size or pixel type")
                binary.write(HEADER.pack(MAGIC, width, height, len(data)))
                binary.write(data)
                binary.flush()
        except (BrokenPipeError, KeyboardInterrupt):
            return 0
        except Exception as error:
            print(f"G1 camera worker: {error}", file=sys.stderr)
            return 1
        finally:
            try:
                if source is not None:
                    source.close()
            finally:
                if args.camera == "g1-sdk":
                    binary.close()


if __name__ == "__main__":
    sys.exit(main())
