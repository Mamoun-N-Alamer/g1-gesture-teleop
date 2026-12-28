# Upstream HaGRID dynamic gesture experiment

This is a separate **recognition-only** experiment using
[ai-forever/dynamic_gestures](https://github.com/ai-forever/dynamic_gestures)
at commit `557a836bf82fce8d36494d0c17e95ca236f5611c`. The original source and
weights are downloaded directly from upstream by the installer, not retrained
or vendored. The existing Dynamic10 MLP and HaGRID33 static recognizer are untouched.

## Start

Run from the G1 project directory:

```bash
bash scripts/setup_upstream_dynamic.sh
~/g1-dynamic-onnx-env/bin/python hagrid_upstream_dynamic.py
```

The setup creates a dedicated ONNX/MediaPipe virtual environment (Python 3.10–3.12)
so it does not overwrite the perception, SDK or camera environments. The
repo's original weights live in the ignored `dataset_experiments/upstream_dynamic`.
The setup script pins the upstream source. If an older version of Python is
used, set `PYTHON=python3.10` (or an available supported Python).
No additional model ZIP is required.

The default webcam preview samples at 10 FPS. To use the Unitree G1 SDK
video-only worker (replace eno1 with the verified robot Ethernet interface):

```bash
~/g1-dynamic-onnx-env/bin/python hagrid_upstream_dynamic.py --camera g1-sdk --sdk-iface eno1
```

Press q to exit. The upstream class label and tracking ID are drawn next to
each hand. The top of the window shows the original event, separate SDK
candidate (if mapped), actual observation FPS and processing time.

## What is actually used

- Original 45-class ONNX image-crop gesture classifier.
- Original OC-SORT tracker, hand class and dynamic action controller.
- Default: MediaPipe provides detected hand bounding boxes plus a margin,
  because the upstream ONNX box detector struggled with its own annotated
  demo images when replayed at 10 Hz. This does not replace the upstream
  classifier or the event logic. The unit box-association score is not a
  learned probability.
- Optional: use the original ONNX detector instead:
  `--detector-source onnx`.
- The original tracking/duration defaults can be compared with
  `--profile original --detector-source onnx`. The wrapper still clips invalid
  boxes, handles stale tracks and fixes CPU ONNX provider configuration.
- The default 10fps profile uses a 24-observation window, four-observation
  default transition minimum, scaled explicit frame thresholds and a more
  permissive track association/distance. These are experimental calibration
  settings, not a claim about the upstream training FPS. Stale observations
  and gaps over roughly 0.48 s clear tracking history. No frame duplication.

## Demonstrate the native upstream gesture

Gestures are **changes between specific hand shapes**, often combined with
translation. Holding a palm upright alone is not a gesture event.

- Left/right: move an open hand sideways, pointing the fingers horizontally
  in the direction of the swipe/transition. Compare the actual upstream
  [examples](https://github.com/ai-forever/dynamic_gestures#dynamic-gestures).
- Two-finger swipes and thumb-direction swipes use the corresponding
  orientation-specific upstream classes.
- Up/down: move the hand vertically while changing between downward and
  upright poses. Our 10 FPS vertical events remain experimental.
- A single ordinary wrist wave, actual clap and two-handed hands-up pose
  **are not native upstream action classes**.

Only two preview mappings are chosen for this experiment: a recognized upward
swipe proposes SDK action 15 (hands up), and two opposing recognized horizontal
swipes by the same track within 3.5 seconds propose SDK action 26 (high wave).
These are *chosen command triggers*, not proof of recognition of a natural
two-hand raise or wave. Other events are displayed without SDK mapping.
No SDK motion requests, no UDP, no physical arm control are in this program.

## Offline checks on actual upstream demo footage

```bash
~/g1-dynamic-onnx-env/bin/python hagrid_upstream_dynamic.py --replay \
  dataset_experiments/upstream_dynamic/images/swipe_left_right.gif \
  dataset_experiments/upstream_dynamic/images/swipe2_left_right.gif \
  dataset_experiments/upstream_dynamic/images/swipe3_left_right.gif
```

This replays distinct original demo frames at a target 10 Hz using the GIF's
timestamps, without repeating frames. In the tested default wrapper, horizontal
swipe examples produced the actual upstream events SWIPE_RIGHT/SWIPE_LEFT,
SWIPE_RIGHT3/SWIPE_LEFT3 and SWIPE_LEFT2. The two tested vertical demo variants
did not emit an event after the stale-tracking protection. The raw unmodified
upstream detector/controller emitted no events on these annotated GIFs at
10 Hz. Demo videos have overlay graphics and are not a representative test
dataset. These are genuine model/footage smoke tests, not accuracy measurements
or proof of reliability on laptop/G1 video. Keep use preview-only.

## Real temporal learning alternative

[Zenodo 16040322](https://zenodo.org/records/16040322) contains 1,701 real 30 FPS
video clips of 27 one-right-hand gesture classes, 21 subjects and start/end
annotations (Fronteddu et al., 2022). It is a better source for a trained
temporal model than generated trajectories of static hand shapes. Sample
distinct frames at 10 Hz, extract landmarks with MediaPipe, train a compact
GRU/TCN on subject-disjoint splits, and add real neutral and two-hand G1 clips.
The data archive was not downloaded or trained in this experiment; the host
returned HTTP 403 for the metadata/file requests. The one-hand dataset does
not directly provide two-hand clap or both-hands-up sequences.
