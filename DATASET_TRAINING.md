# Experimental HaGRID training

This is an offline experiment for the existing seven-class Random Forest.
It does **not** change robot commands, STOP priority, motion permissions,
the watchdog, the currently deployed classifier, or the live bridge.

## Source and label choices

Use [HaGRID Sample 30K 384p](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p)
(a ~1 GB ZIP) by Christian Mills, derived from [HaGRID](https://github.com/hukenovs/hagrid)
by Alexander Kapitanov, Andrey Makhlyarchuk and Karina Kvanchiani. See both
dataset cards and the [original license](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf)
before redistributing data, derived features, or models. The archive, extracted
features, and experimental model stay local, not in Git.

| HaGRID annotation | Current static shape label |
| --- | --- |
| palm | STOP (legacy spread-palm shape, NOT necessarily the intended robot command) |
| one | POINT |
| like | LIKE |
| peace | PEACE |
| fist | FIST |
| no_gesture | OTHER |

Salute is trained from our original local recordings. HaGRID's `stop` and
`stop_inverted` classes are deliberately not relabeled as our `STOP` because
their flat-hand poses may overlap with SALUTE. Unknown classes are skipped.
The proposed V2 robot-command mapping (open palm neutral and fist STOP) is a
separate change, not part of this model experiment. Waving, heart, hugging and
other temporal/two-hand gestures remain in the existing command layer.

## 1. Setup and download

Use your existing Python environment with the repository's pinned dependencies.
You should have the repository's original `hand_landmarker.task`, `data/`
and `static_gestures.joblib`. Run from the repository root:

```bash
mkdir -p dataset_experiments
curl -fL --retry 3 -o dataset_experiments/hagrid-sample-30k-384p.zip \
  https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip
```

No Hugging Face Python package or archive extraction is needed. The importer
uses the original annotation JSON, matches the archived image ID to the
annotation, crops the annotated hand with margin, mirrors the image as in
`gestures.py`, and uses the same 63-feature normalization. It rejects
ambiguous/missing hand detection and invalid annotations.

## 2. Extract features and train

```bash
python3 dataset_import.py --archive dataset_experiments/hagrid-sample-30k-384p.zip
python3 train_expanded.py
```

The import targets 1,000 valid landmarks per public gesture and 1,500 OTHER,
for 6,500 public feature vectors if enough are accepted. The existing custom
recordings are added separately during training. For a smaller initial import,
use `--per-class 200 --other 300 --output dataset_experiments/pilot.npz`.
Then run `python3 train_expanded.py --public dataset_experiments/pilot.npz
--output-dir dataset_experiments/pilot_model` on one line.

Each HaGRID participant is deterministically assigned to just one split
(approximately 70% train, 15% validation, 15% test). We sample to these quotas,
without mixing participants. Local recordings are held out by entire file
because the old recordings lack participant IDs; that local test is NOT
subject-disjoint. The baseline is compared only on the same untouched public
test rows, rather than old local data it may have seen.

Training uses 200 trees and balanced subsample class weights. Reports include
raw predictions and predictions with the same confidence rejection thresholds
as the deployed classifier. Neutral/OTHER is the fallback for low confidence.
Check per-class precision, recall, F1, both confusion matrices, and false
positive counts for open palm and fist shapes; do not interpret them as
measured robot STOP-event rates.

Outputs:

- `dataset_experiments/hagrid_features.npz`: 63-dimensional feature vectors,
  source annotation IDs, hashed subject groups, split and extraction metadata.
- `dataset_experiments/expanded_model/static_gestures_candidate.joblib`:
  experimental model, never written over the existing classifier.
- `dataset_experiments/expanded_model/evaluation.json`: per-class metrics,
  confusion matrices, split sizes and baseline comparison.

For a repeat run, choose new `--output` and `--output-dir` paths; prior results
are not overwritten. The importer records MediaPipe/OpenCV versions. Re-extract
using the pinned MediaPipe if a different version was used in an experiment.

## 3. Read-only candidate preview

```bash
python3 gestures.py run --model dataset_experiments/expanded_model/static_gestures_candidate.joblib
```

This classifier preview sends no commands. Only load trusted joblib files.
Never substitute a candidate for the deployed model based on image accuracy
alone. Collect new, independently held-out camera recordings from several
operators (particularly fist, palm, salute, neutral and wave transitions), test
in simulation, and validate the safety supervisor and independent stop
procedure before any separately approved physical test.

## Tests

```bash
python3 -m unittest test_dataset_training -v
python3 gestures.py test
python3 commands.py test
```

The tests check archive matching, subject leakage, bounding boxes, ambiguity,
threshold behavior and the isolated trainer. They cannot replace real camera
and robot commissioning.
