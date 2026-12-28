# G1 dynamic gestures: GRU at 10 FPS

This is an isolated, read-only experiment. `python3 hagrid33.py` and
the trained HaGRID33 static MLP are **unchanged**. No motion SDK calls,
UDP or bridge integration. The G1 SDK camera is a video-only source.
Do not run camera recognition as a robot safety mechanism.

## 1. Diagnose real motion before training

With the same environment that already runs HaGRID33:

```bash
python3 gru10.py diagnose
# G1 image-only SDK client (replace eno1 with your verified interface):
python3 gru10.py diagnose --camera g1-sdk --sdk-iface eno1
```

Wave side to side, then hold the hand still. The preview reports real
camera input FPS, 20 grid slots, tracked frames, wrist and fingertip
horizontal and vertical travel in palm lengths. A wave should increase fingertip
travel, and the value should fall after two seconds of holding still.
This is a *diagnostic*, not a gesture classifier. Low tracked-frame
counts, little travel or a repeating frozen camera image need debugging
before training. It does not depend on the HaGRID33 MLP label or
confidence.

## 2. Capture real sequences

Start with **wave versus neutral**. Train two classes independently
before adding the others. For each group, record both classes. Here
`session1`, `session2`, `session3` are separate recording sessions;
ideally use three different people and use pseudonymous participant IDs
instead. Never assign clips from the same person to different groups if
claiming subject-independent evaluation.

```bash
for label in wave neutral; do
  python3 gru10.py capture --group session1 --label "$label" --count 30
done
for label in wave neutral; do
  python3 gru10.py capture --group session2 --label "$label" --count 10
  python3 gru10.py capture --group session3 --label "$label" --count 10
done
```

Press SPACE to start the one-second countdown, then perform the gesture
during the approximately two-second recording. Press SPACE again between
samples; q quits. For neutral, record still palms, still fists, pointing,
different static signs, and casual motions which must not activate the
robot. Keep at least one hand visible. No-hand input already cannot emit a
candidate. Wave naturally at a range of speeds and distances; do not
repeat a single precise trajectory. Include both hands separately.
For the G1 camera append `--camera g1-sdk --sdk-iface eno1` to each capture
command. Include actual robot camera clips from varied distances and
backgrounds before any deployment consideration.

Only time-ordered numerical landmark arrays and class/group/source labels
are stored in `dataset_experiments/gru10/clips/`, ignored by Git. No RGB
frames or recordings are saved by capture. A moving sample requires at
least 14/20 frames with the appropriate number of tracked hands. A
neutral sample requires at least ten frames with a visible hand.
Review label consistency: a recording is supervised by the operator,
not automatically verified against its label.

## 3. Train real GRU, separate environment

Training dependencies are separate from the working static environment.

```bash
python3 -m venv ~/g1-gru-env
~/g1-gru-env/bin/python -m pip install numpy==1.26.4
~/g1-gru-env/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
~/g1-gru-env/bin/python train_gru10.py --validation-group session2 --test-group session3
```

The model is a real 64-unit PyTorch GRU with a linear classification
head, dropout, class-weighted cross entropy, and validation-based early
stopping. Feature scaling is fitted to training clips only. Groups are
disjoint; all classes must appear in every split. Require at least ten
training and three validation/test clips per class; the recommended
30/10/10 is a pilot, not a robust production dataset. Training selects
the best validation macro recall and evaluates once on test clips.
The report records counts, recording-group IDs, source, test accuracy,
per-class recall, confusion matrix and neutral false-candidate fraction
at the threshold.

`dataset_experiments/gru10/gru10.npz` stores numeric weights for NumPy
inference (no torch dependency for preview). `gru10.evaluation.json`
records the offline evaluation. Export is checked against PyTorch on test
clips. Do not use a same-person, different-session score as evidence
of generalization to new users.

## 4. Preview

Back in the original camera environment:

```bash
python3 gru10.py preview --show-static
# Optional Unitree G1 camera:
python3 gru10.py preview --show-static --camera g1-sdk --sdk-iface eno1
```

The preview shows the independent static label, top three dynamic class
probabilities, motion diagnostic and a proposed SDK action only when the
winning learned motion exceeds the threshold (default 0.80) and has
adequate tracking. There is no action dispatch. The neutral class,
unknown/low confidence, or inadequate tracking must produce no candidate.
This threshold is an initial parameter, not a calibrated safety guarantee.
Evaluate continuous neutral and accidental motions, latency, and motion
transitions on held-out camera streams before even simulation mapping.

## 5. Expand after wave vs neutral works

Capture all additional classes in **each** group, retrain, and test.
Available labels and chosen SDK candidates:

| Label | Performed trigger | Preview SDK action |
| --- | --- | --- |
| neutral | stationary or non-command hand activity | none |
| wave | one open hand moving side to side | high wave 26 |
| clap | both palms come together and separate | clap 17 |
| hands_up | raise both hands into view | hands up 15 |
| swipe_up | upward one-hand swipe | right hand up 23 |

These are proposed trigger choices only. The original static 33-class
model is not involved in the temporal classifier. Not every SDK preset
requires a dynamic trigger. Do not remove an existing static gesture.

## 6. Use the Fronteddu et al. real-video dataset

The [Zenodo record](https://zenodo.org/records/16040322) provides a public
archive of 1,701 30-FPS clips spanning 27 right-hand classes and 21
participants (Fronteddu et al., *Computer Networks* 205, 108781, 2022,
[DOI](https://doi.org/10.1016/j.comnet.2022.108781)).
The video ZIP is approximately 22.9 GB. The archive was not accessible
in our execution environment and **no Zenodo clips have been used to
train a model here**. Download/extract locally only after checking
license and available disk; allow space for both ZIP and extracted
files. It has no two-handed clap or hands-up training examples.

Inspect the official gesture definitions and timing CSV; select only
gestures actually matching our meanings. Use real participant IDs as
groups. Manually annotate real 2-second intervals, including neutral
ones where appropriate, using a CSV with these exact columns:

```csv
video,label,group,start_sec
path/to/verified-wave-video.mp4,wave,participant01,1.0
path/to/verified-neutral-video.mp4,neutral,participant01,0.0
```

These filenames and times are illustrative placeholders, not dataset
metadata. Only include intervals whose true label is known. Paths may
be absolute or relative to the manifest. The importer requires a
constant-rate source of at least 10 FPS and samples distinct frames
using its native FPS, extracting the same features used in live
capture. Do not stretch a gesture to fill 2 seconds if that changes
its speed, or label every part of a four-second clip as motion. Support
for explicit intervals is intentional: the archive's exact metadata
format has not been verified. No video is copied by the importer.

```bash
python3 gru10.py import-video --manifest /path/to/verified_intervals.csv
```

Then train with actual subject IDs for the held-out groups, adding
real webcam/G1 neutral and two-hand gesture samples where applicable.
Do not assign a two-hand label to one-hand footage.

## Implementation details

- Distinct images at a nominal 10 Hz; time-grid slots are filled with
  missing masks rather than duplicated frames. Long gaps clear history.
- 20 frames (1.9 seconds from first to last nominal sample), two
  handedness slots, 21 MediaPipe 3D normalized landmarks per hand.
- 146 features per step: local finger shape, wrist trajectory preserved
  relative to the start of the window, wrist velocity, scale, masks
  and pair geometry. y is aspect-corrected; z is MediaPipe's relative
  depth, not a metric camera distance. Handedness errors may cause
  slot loss. No tracking or motion inference from fabricated points.
- Inference-only model is numeric NumPy weights. Preview reports
  candidates, never sends physical commands.

```bash
python3 -m unittest test_gru10 -v
```

The software tests exercise the timeline, missing-data handling,
trajectory features, clip I/O and export parity (torch only when
installed). Test fixtures are not training images or accuracy results.
A trained GRU checkpoint intentionally is not included until real
labeled data has been collected/imported.

### Real-footage diagnostic smoke test

Using the public upstream example GIFs from
[ai-forever/dynamic_gestures](https://github.com/ai-forever/dynamic_gestures),
the diagnostic retained measured horizontal motion in a 10 Hz replay:
`swipe_left_right.gif` had 46/54 sampled frames with a tracked hand and
maximum horizontal fingertip range of about 12.1 palm lengths;
`swipe3_left_right.gif` had 22/30 tracked frames and about 4.7 palm lengths.
The vertical example tracked only 18/38 sampled frames, demonstrating why
the tracker must be checked independently. These clips are diagnostic
smoke tests only; none was used for GRU training, and these are not
classification accuracy measurements. No laptop or G1 live camera was
tested in the execution environment.

## Automatic Zenodo importer

Use [ZENODO_GRU10.md](ZENODO_GRU10.md) for the dedicated importer based on
the actual uploaded dataset documentation and complete timing CSV. It reads
the original ZIP one video at a time, caches real 10 Hz landmarks, and uses
participant-disjoint splits. The manual interval importer remains available
for arbitrary user-provided videos.
