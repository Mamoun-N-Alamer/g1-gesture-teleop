# G1 Dynamic10 — experimental learned temporal recognizer

This branch leaves `hagrid33.py`, `hagrid_sdk.py`, `wave_detector.py`, the active
static models, and the physical motion bridges unchanged. Use the new script
for dynamic candidates. A single stationary palm or HaGRID static "stop" label
is **not** a command in this script. There is no emergency-stop gesture here.
Keep the robot's independent safety and stop controls.

## Install the model

Download the private model package `G1_Dynamic10_Model.zip` from the chat and
extract its contents into the repository-relative model directory:

```bash
mkdir -p dataset_experiments/dynamic10_model
unzip ~/Downloads/G1_Dynamic10_Model.zip -d dataset_experiments/dynamic10_model
python3 hagrid_dynamic.py --list
python3 hagrid_dynamic.py
```

The same perception virtual environment used with `hagrid33.py` works for
inference (NumPy, MediaPipe and OpenCV). The new model is a portable .npz
loaded without pickle. For training, use scikit-learn 1.7.2. The static
HaGRID33 model is optional; if installed at its usual path, its label is
displayed for diagnostics only, never dispatched by Dynamic10.

Use the native SDK **video-only** source on G1. Set the interface to the actual
connected robot Ethernet interface; for the previously used interface eno1:

```bash
python3 hagrid_dynamic.py --camera g1-sdk --sdk-iface eno1
```

This uses the existing isolated `~/g1-sdk-env/bin/python` video worker.
If the interpreter is elsewhere use `--camera-python /path/to/python`.
Camera frame arrival rate is measured and shown. Video requests are capped
by the existing SDK worker at about 10 per second, not by fake repeated
frames. Webcam / TeleImager previews sample near 10 FPS. Press q to exit.

## Dynamic action candidates

| Camera motion (deliberate, about 1.5–2 seconds) | Candidate | Unitree SDK ID |
|---|---|---:|
| One open hand moves side-to-side at least twice, by wrist rotation or translation | high wave | 26 |
| Two visible hands move toward each other then apart (slow clap, keep both tracked) | clap | 17 |
| Starting with two hands lower, move both noticeably upwards | hands up | 15 |
| Still palm (including fingers together), unrelated motion, uncertain / missing hands | no action | — |

These are selected *operator triggers* mapped to SDK preset IDs, not learned
robot joint trajectories. Other SDK motion presets remain in the separate
static preview. The user can still run `python3 hagrid33.py`. Physical SDK
execution is deliberately not enabled: availability and safety on the robot
must be established independently. The existing actual-robot STOP/arming
logic has not been changed, disabled or bypassed.

### Simulator (optional)

Terminal 1 (existing MuJoCo model / virtual environment required):

```bash
python3 simulate_dynamic10.py
```

Terminal 2 (camera/recognition environment):

```bash
python3 hagrid_dynamic.py --sim
# Or: python3 hagrid_dynamic.py --camera g1-sdk --sdk-iface eno1 --sim
```

The simulator uses local port 5016 and a distinct packet schema that the
existing real robot bridge rejects. It uses existing MuJoCo WAVE, CLAP and
HANDS_UP trajectories; these are simulation analogues, not firmware execution.

## Training approach and limitations

The provided bootstrap MLP has 460 features from a 16-sample, 1.5-second
10 Hz window, two dense layers of 96 and 48 neurons, and four outputs.
Features track wrist and palm-centre displacement, palm orientation, finger
openness, scale and pair spacing. Motion is normalized by palm size; we
do not require the per-frame HaGRID class to stay "palm". A stationary
palm cannot trigger a wave even if the network misclassifies it. Continuous
tracking, high confidence, two successive confirmations and a neutral
re-arm/cooldown reduce unwanted events. Gaps, invalid hands and hand count
changes clear the window. At least 12 actual samples in the 1.5-second
window and no gap over 0.26 s are required; interpolation only aligns timestamp
jitter. Camera arrival times are not guaranteed sensor exposure timestamps.

Bootstrapping used **official HaGRIDv2 static 2D landmark shapes**, transformed
by *procedurally generated trajectories*. The static-source official
subject-disjoint train/validation/test split was used. There are **zero real
dynamic videos** in this bootstrap training. The 13,200 training windows
(2,200 per active class, 6,600 neutral) and 2,100 test windows are synthetic.
Raw test accuracy was 98.52%; after the rejection rules 96.10%; neutral
false positives were 12/1,050 (1.14%) on this generated test, not measured
on the G1. Test recall: high wave 94.57%, clap 87.14%, hands up 98.29%.
The synthetic model is a candidate for testing only, not evidence of
real-world reliability. Simulated movement/rotation fixtures and headless
simulator motion checks passed; genuine camera motion must still be evaluated.

A plausible external real-video source is KARD (DOI
10.17632/k28dtm7tr6.2): it is labeled for high arm wave and clap, not our
full set. Its archive download was blocked by its host, so no KARD data
are included. The robot-camera collection below is the preferred next step.

## Record genuine 10 FPS camera training clips (no videos saved)

Use the actual G1 camera if possible. One take stores only timestamps and
21x2 landmarks per tracked hand, with class/session/camera metadata. No RGB
images or video are saved; data stay locally under the ignored
`dataset_experiments/dynamic10_captures/` directory. Press Space to get a
one-second countdown, perform the gesture when RECORDING appears, then
repeat. Each take lasts around 1.75 s. Keep the intended hand(s) visible
throughout. For hands_up, start low and raise after about 0.3 s. For clap,
separate hands after contact; move slowly and avoid losing either track.
For neutral, record spread palm, fingers-together palm, one-way swipes,
relaxed hand movement, still two-hand poses, other hand shapes. No detected
hands already results in no action, so no-hand clips are not required.

Example train session (replace ID with your own session, and use unique
participant IDs across splits where possible):

```bash
for gesture in high_wave clap hands_up neutral; do
  python3 hagrid_dynamic.py --camera g1-sdk --sdk-iface eno1 \
      --collect "$gesture" --split train --session operator1_train --count 30
done
```

Collect each class in distinct validation and test sessions, e.g. 10 each:

```bash
for split in val test; do
  for gesture in high_wave clap hands_up neutral; do
    python3 hagrid_dynamic.py --camera g1-sdk --sdk-iface eno1 \
        --collect "$gesture" --split "$split" --session "operator2_$split" --count 10
  done
done
```

For real subject-independent testing, use different people for training,
validation and testing; distinct session names alone do not prove subject
independence. Vary distance, left/right waving hand, light, camera height
and movement speed. Real trainer requires >=10 train and >=5 validation and
test clips per class and disjoint session names (larger sets recommended).
You can also import manually labelled 1.75-second segments from your own
local video files, or a permitted public video dataset:

```bash
python3 import_dynamic10_video.py /path/to/clip.mp4 \
  --collect high_wave --split train --session subject03 --start 1.5
```

Trim/label carefully; no clips from the same person/session should appear
in multiple splits. The importer rejects hand-count changes. Train from
captured real sequences into a *different* directory:

```bash
python3 train_dynamic10.py \
  --captures dataset_experiments/dynamic10_captures \
  --output dataset_experiments/dynamic10_real
python3 hagrid_dynamic.py --camera g1-sdk --sdk-iface eno1 \
  --model dataset_experiments/dynamic10_real/dynamic10_mlp.npz
```

Report real test metrics and look at false candidates/latency on continuous
live footage before considering actual physical commands. This model cannot
perform emergency stop or supervise robot motion.

Reproduce the synthetic bootstrap if you already extracted HaGRID33 training
features (see HAGRID33.md):

```bash
python3 train_dynamic10.py --bootstrap dataset_experiments/hagrid33_features.npz \
  --output dataset_experiments/dynamic10_rebuilt
python3 -m unittest test_dynamic10 test_hagrid33 test_sdk_gesture_profile -v
```
