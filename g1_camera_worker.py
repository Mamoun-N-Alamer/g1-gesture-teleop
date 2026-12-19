"""Video-only worker run by the perception process in g1-camera-env."""
import argparse
import contextlib
import sys

from camera_source import add_camera_arguments, open_g1_local, HEADER, MAGIC, MAX_IMAGE_BYTES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_camera_arguments(parser)
    args = parser.parse_args()
    binary = sys.stdout.buffer
    # Third-party Python logs go to stderr, never to the image pipe.
    with contextlib.redirect_stdout(sys.stderr):
        source = None
        try:
            source = open_g1_local(args)
            while True:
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
            if source is not None:
                source.close()


if __name__ == "__main__":
    sys.exit(main())
