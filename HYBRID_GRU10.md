# G1 hybrid recognition: webcam and 10 FPS Unitree preview

The operator's trained Zenodo baseline (28 classes) reported validation
accuracy 86.32%, validation macro recall 92.10%, test accuracy 82.04%, test
macro recall 82.42%, thresholded correct motion recognition 70.25% and
thresholded neutral false-motion recognition 7.14%. These were
participant-held-out clip metrics from the laptop, not continuous event
accuracy or robot readiness. The model stays unchanged.

The original static HaGRID33 MLP and original `hagrid33.py` stay unchanged,
as do the robot bridges and simulators. The new interface is a **candidate preview by default**, with no SDK action or
network dispatch unless the explicit static + wave or wave-only MuJoCo mode is requested. An
SDK camera connection requests images only. See [HYBRID_MUJOCO.md](HYBRID_MUJOCO.md).

## 1. Free preview

Use the same camera environment as HaGRID33. The default dynamic model is
the operator's already trained Zenodo checkpoint.

```bash
cd ~/g1-gesture-teleop
git switch experiment/gru-dynamic-10fps
git pull --ff-only
source .venv/bin/activate
python3 hybrid_gru10.py
```

Optional camera:

```bash
python3 hybrid_gru10.py --camera g1-sdk --sdk-iface eno1
```

The two original recognizers are still available independently:
`python3 hagrid33.py` and
`python3 gru10.py preview --model dataset_experiments/gru10/zenodo_gru10.npz --show-static`.

This new preview processes each real camera slot once at 10 Hz. The static
MLP recognizes the current pose, the GRU sees the rolling 20-slot window.
It reports the dynamic native ID, confidence and runner-up margin, static
pose, tracking, relative motion and arbitration reason. The raw recognition
may differ from the selected candidate. Stationary spread palm remains
unmapped (not a stop command); the existing flat-hand HaGRID stop class
maps to high-five, not stop. The old heuristic wave detector is NOT used.

## 2. Review native dynamic class meanings

No Zenodo native class maps to an SDK action by default. The metadata
provided numeric IDs, not gesture names. Do not infer a class from its
number. Review actual original videos via the local ZIP:

```bash
python3 zenodo_gru10.py \
  --archive ~/Downloads/hand_gesture_dataset_videos.zip \
  --timings ~/Downloads/hand_gesture_timing_stats.csv \
  --review-class 12
```

Repeat with `--review-class 3`, `--review-user 2`, etc. These are candidate
classes to inspect, **not verified gesture meanings**. If the actual class
matches our intended wave or upward swipe, explicitly map its ID. Example
only AFTER confirming both visually:

```bash
python3 hybrid_gru10.py --map-zenodo 12=wave --map-zenodo 3=swipe_up
```

A wave proposes SDK preset 26 (high wave); one-hand up-swipe proposes 23
(right hand up). Two-hand clap (17) and hands up (15) retain their existing
static triggers; the right-hand-only Zenodo dataset cannot train those
two-handed motions. Native classes not selected remain distractors.

## 3. Measure live performance BEFORE adjusting thresholds

Stationary open palms and other non-command hand activities must not
produce a dynamic event. Test 10 trials; press Space after each. Hold a
neutral pose during the 2s countdown, then perform the stated test gesture
during the 3s GO period. For the neutral class, keep visible hands still or
make casual non-command motions. The neutral score reports any high-confidence
non-neutral GRU prediction, even if unmapped. Candidate events are logged
separately, including static candidates. Try both cameras, separately.

```bash
python3 hybrid_gru10.py --trial-label neutral --trial-count 10
# Only after class 12 is verified to be the intended gesture:
python3 hybrid_gru10.py --trial-label zenodo_12 --trial-count 10
# Add a separately reviewed mapping when testing candidate selection:
python3 hybrid_gru10.py --map-zenodo 12=wave --trial-label zenodo_12 --trial-count 10
```

Add `--camera g1-sdk --sdk-iface eno1` for the robot camera. The per-trial
report includes accepted non-neutral labels, peak top-1 scores, usable
tracked windows, time to first correct high-confidence result, and candidate
events. A neutral trial is successful when it has no accepted non-neutral
prediction. A motion trial is successful when the expected class is
accepted at least once in the GO interval. Trials with fewer than five
usable windows are invalid, not counted as successes. These operator-scored
trials measure live rolling windows (not the offline held-out clip score).
No images, video or landmarks are stored by the live audit; only labels and
scores in `dataset_experiments/gru10/live_validation/`. Separate JSON per run.

The candidate gate starts with a dynamic confidence .80, margin .10, two
fresh confirming slots, minimum 14 of 20 consistently tracked slots,
motion range at least .55 palm lengths over the 2s window and .20 over its
recent eight slots. Static candidates require a quiet recent window
(.25 palm lengths or less) and five fresh confirming slots over .4s.
Dynamic takes priority if eligible. A candidate event is latched until
at least .6s neutral; invalid timestamps/gaps reset pending confirmations.
These are **experimental starting values, not calibrated safety thresholds**.
Using `--threshold` and `--margin` changes only the candidate preview; use
independent live sessions to evaluate changes, and don't tune against the
original held-out test subjects. Only the top predicted class is considered.

## 4. Optional real camera data for a later training revision

After verifying the class, collect real landmark sequences locally with
a new group name and a separate output directory. E.g. class 12 only if
visually confirmed, and neutral:

```bash
for label in zenodo_12 neutral; do
  python3 gru10.py capture --camera g1-sdk --sdk-iface eno1 \
    --group g1_session1 --label "$label" --count 20 \
    --data dataset_experiments/gru10/robot_capture
done
```

That capture does not modify the Zenodo model, existing Zenodo clips, or
static checkpoint. Do not merge live validation/test recordings into
training; use separate sessions and subjects. Repeat with different
operators/backgrounds and retain separate validation/test sessions.
Two-hand motion capture uses the actual `clap` and `hands_up` labels,
but training a combined model with new labels requires enough samples
in each split. Do not overwrite the original baseline.

## Verification and next steps

```bash
python3 -m unittest test_hybrid_gru10 test_hagrid33 test_sdk_gesture_profile -v
```

Software tests cover steady palm rejection, dynamic priority, one event
per latch, re-arm, uncertain/missing tracking, unmapped native classes,
timestamp/gap behavior and live audit scoring. They are not webcam or robot
accuracy results. The operator's trained dynamic weights and cameras are
not available in the execution environment; actual live camera validation
is pending. A separate [static + wave MuJoCo mode](HYBRID_MUJOCO.md) is available for testing
the operator-trained wave class; it does not map native class IDs.
The existing hardware bridge is not part of this experiment.
