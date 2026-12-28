# Train on Fronteddu et al. videos on your laptop

Dataset: [Zenodo 16040322](https://zenodo.org/records/16040322).
Citation: Fronteddu, G., Porcu, S., Floris, A., & Atzori, L. (2022).
*A dynamic hand gesture recognition dataset for human-computer interfaces*,
Computer Networks 205, 108781.
[DOI](https://doi.org/10.1016/j.comnet.2022.108781).
Check the original dataset terms before redistribution. No author videos,
metadata spreadsheet, or trained model are committed here.

The uploaded Info.docx and complete timing CSV were inspected. The CSV has
567 unique class/participant rows, three trials per row, and 1,701 valid
zero-based inclusive frame intervals. The original is 120 frames at 30 FPS.
The timing values agree with the inclusive interval duration for all trials.
Median gesture duration is about 1.03 seconds; 449 are longer than two seconds.

**The static HaGRID33 model and recognizer are unchanged.** This is a dynamic
recognition experiment only. There is no robot motion or SDK dispatch.

## 1. Audit the completed download

From the existing working camera virtual environment (the one that already
runs hagrid33.py):

```bash
cd ~/g1-gesture-teleop
git switch experiment/gru-dynamic-10fps
git pull --ff-only

python3 zenodo_gru10.py \
  --archive ~/Downloads/hand_gesture_dataset_videos.zip \
  --timings ~/Downloads/hand_gesture_timing_stats.csv \
  --audit
```

No full unzipping is necessary. The importer copies one AVI at a time to a
temporary directory, closes it, and deletes it after extraction. Ensure
enough space for the archive, a temporary AVI, and landmark cache. If you
already extracted the archive, replace `--archive ...` with
`--root dataset_experiments/zenodo_dynamic`.

The audit requires exactly one video for every class (01–27), participant
(01–21), and repetition (1–3). The documentation specifies class_XX/UserYY_
folders and three AVI files. The importer uses explicit repetition suffixes
rather than guessing by alphabetical order. The exact names in the ZIP have
not been inspected in our execution environment. If an unexpected filename is
reported, paste the first 30 AVI names:

```bash
unzip -Z1 ~/Downloads/hand_gesture_dataset_videos.zip | grep -i '\.avi$' | head -30
```

The spreadsheet supplied with the dataset has only four sheets, incomplete
values, an older User22 ID and empty/zero User14 entries. Matching the six
start/end numbers for both Class01 and Class02 shows spreadsheet User22
corresponds to CSV user14. The script accepts the current archive IDs 01–21,
or the complete older participant set 01–13, 15–22 in every class; in the latter
case it reports and applies that one alias. Other inconsistent participant
sets are rejected. All timing values come from the complete CSV, not Excel.

## 2. Smoke test and then extract all 27 classes

```bash
python3 zenodo_gru10.py \
  --archive ~/Downloads/hand_gesture_dataset_videos.zip \
  --timings ~/Downloads/hand_gesture_timing_stats.csv \
  --limit 3
```

Check that trials decode and at least one motion clip is saved. If the
smoke test fails, send the terminal output before running the full extraction.

```bash
python3 zenodo_gru10.py \
  --archive ~/Downloads/hand_gesture_dataset_videos.zip \
  --timings ~/Downloads/hand_gesture_timing_stats.csv
```

The cache saves numerical points for all 40 actual 10 Hz frame samples
(native indices 0, 3, ..., 117). There is **no speed normalization,
interpolation, or fabricated frame**. A fresh MediaPipe tracker is used
per video; the default max input width is 960 px, adjustable with
`--max-width` (0 preserves original resolution). Re-running the command
resumes cached data and deterministically overwrites derived clips rather
than duplicating them. Do not change cache/output paths midway through a run.

Each real video yields at most one 20-slot motion window and one neutral
window. The motion window ends at the last sampled active frame when the
recorded context permits, keeping the complete gesture for short intervals.
For long intervals it uses the trailing contiguous 2s. Two source trials
contain fewer than three active samples on the 10 Hz grid and are excluded
as motions. Other trials may fail hand-tracking quality. Neutral windows
must be fully outside the annotated movement, with a 200 ms guard. The CSV
allows such windows geometrically in 612 videos before landmark quality
checks. They are **non-annotated** motion, not necessarily stationary hands;
include your own real stationary palm and other neutral recordings later.
No-hand windows are excluded. Compare held-out performance with continuous
webcam/G1 testing before considering commands.

Outputs (ignored by Git):
- `dataset_experiments/gru10/zenodo_cache/`: complete 40-frame numeric
  samples, independent of motion windows.
- `dataset_experiments/gru10/zenodo_clips/`: trainable 20-frame numeric
  windows grouped by source participant and native label.
- `dataset_experiments/gru10/zenodo_clips/zenodo_import_report.json`:
  counts of saved windows, rejected windows and decoding errors per run.
  Check the full-run report, not the smoke-test report.

The script returns an error if any video fails decoding. It never overwrites
the video ZIP or timing CSV. The full source ZIP is not required after all
landmarks are successfully cached, but keep it until validation is complete.
If the file names or source FPS do not match the documentation, it stops
rather than guessing labels.

## 3. Fit the 10 FPS GRU on CPU

Use the separate training environment to avoid changing the working camera/
static environment; create it once if you have not done so:

```bash
python3 -m venv ~/g1-gru-env
~/g1-gru-env/bin/python -m pip install numpy==1.26.4
~/g1-gru-env/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

Train native gesture IDs plus neutral. Subjects 01–15 train, 16–18 validate,
19–21 test. The groups are held out by actual CSV participant, not random
frames or windows. Dataset metadata gives 45/9/9 videos per native class
before quality filtering. The trainer requires each split to keep enough
real samples of every learned class and will report missing classes rather
than relaxing the split or silently moving subjects.

```bash
~/g1-gru-env/bin/python train_gru10.py \
  --data dataset_experiments/gru10/zenodo_clips \
  --output dataset_experiments/gru10/zenodo_gru10.npz \
  --validation-group zenodo_u16 --validation-group zenodo_u17 --validation-group zenodo_u18 \
  --test-group zenodo_u19 --test-group zenodo_u20 --test-group zenodo_u21
```

The model learns up to 27 independent native gesture classes plus neutral.
The report measures clip-level macro recall, accuracy, confusion matrix and
neutral false-motion recognition rate on held-out people; those are not
continuous event false-alarm metrics or proof of robot readiness.
Native Zenodo labels are intentionally retained as `zenodo_01` ...
`zenodo_27` because the metadata files do not name their gesture semantics.
Compare the authors' Fig. 2 and actual videos before assigning SDK triggers.
The published paper says the first 25 were adopted from NVIDIA; that does
not prove the exact numbering or suitability of a gesture for our chosen
wave trigger. Train all classes rather than collapsing unknown motions
into mapped SDK gestures.

## 4. Preview independently with static recognition

Back in the existing camera environment:

```bash
python3 gru10.py preview \
  --model dataset_experiments/gru10/zenodo_gru10.npz --show-static
```

Optional camera switches: `--camera g1-sdk --sdk-iface eno1`.

Initially all native classes display a label but **no SDK candidate**.
Review an actual class video directly from ZIP without unpacking it:

```bash
python3 zenodo_gru10.py \
  --archive ~/Downloads/hand_gesture_dataset_videos.zip \
  --timings ~/Downloads/hand_gesture_timing_stats.csv \
  --review-class 12 --review-user 1 --review-trial 1
```

Class 12 is an example to inspect, not a confirmed wave mapping. When
you visually verify which class performs our desired wave and upward swipe,
pass an explicit mapping using `--map-zenodo CLASS=wave` or
`--map-zenodo CLASS=swipe_up` (the CLASS is the numeric dataset ID). These
map only to preview candidate 26 or 23, respectively. They are not physical
commands. All other native classes remain unmapped. No mapping is assumed
from the archive metadata; a single-hand class cannot be labelled clap or
two-hands-up. Those require additional real two-hand samples.

The archive contains right-hand videos captured in a controlled environment.
Add real webcam/G1 footage (especially stationary open palms, left-hand
gestures, distance variation, unstructured background motion and two-hand
motions). Do not enable motion just because a dataset validation score is
high.

## Verification

```bash
python3 -m unittest test_zenodo_gru10 test_gru10 test_hagrid33 -v
```

Actual uploaded metadata was validated (1,701 timing intervals). Software
tests check filenames, the known old participant alias, timing validation,
10Hz coverage/neutral guards, quality, deterministic file export and mapping.
The actual 22.9 GB video ZIP is being downloaded by the operator; it was not
available here. The complete ZIP layout, codec and real classification
performance must be verified locally. No trained Zenodo weights are provided.

A temporary 120-frame 30 FPS AVI made from existing public upstream swipe demo
footage successfully decoded into 40 samples with 39 tracked frames. This was
only a decoder smoke test; it was not Zenodo footage, not used for training,
and produced no reported recognition accuracy.

### Duplicate landmark windows

The trainer audits exact numerical landmark equality before fitting. Identical
windows carrying the same participant ID and class count only once; duplicates
with conflicting labels or participant IDs are excluded in their entirety
from all splits. The original .npz files remain untouched, the held-out groups
are unchanged, and minimum per-class counts still apply to the remaining
unique data. The evaluation JSON records the number and paths of duplicates
and their disposition under `duplicate_audit`. Exact numerical equality
does not detect all near-duplicate videos.

If an earlier trainer stopped at "duplicate landmark clip", pull the latest
branch and repeat the training command in section 3. No dataset re-import
is required.

```bash
~/g1-gru-env/bin/python -m unittest test_gru10_dedup -v
```
