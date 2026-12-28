# Static gesture MLP experiment

The MLP replaces only the experimental static classifier, not MediaPipe, the
existing model file, the gesture meanings, dynamic gestures, or robot control.
No robot bridge changes are included. Start with recognition-only testing.

## Model and data

- 63 normalized landmark coordinates (21 hand landmarks, x/y/z).
- StandardScaler -> 128 ReLU neurons -> 64 ReLU neurons -> 7 outputs:
  STOP (legacy spread-palm shape), POINT, LIKE, SALUTE, PEACE, FIST, OTHER.
- Adam, alpha 0.001, up to 150 iterations, seed 42.
- 7,100 fit samples in the supplied experiment: 4,550 HaGRID + 2,550 local.
- 2,025 calibration samples: 975 HaGRID + 1,050 local.
- Separate tests: 975 HaGRID images and 1,050 local landmark samples.
- Public participant splits are disjoint. Local recording files are disjoint;
  participant IDs are unavailable. These test sets have been used in previous
  benchmarks, so a new operator/session test is still needed.
- Two candidates: regular MLP and sigmoid-calibrated MLP. The Random Forest
  comparison is retrained on exactly the same fit set, using 200 trees.

## Try the trained model

Extract the trusted model package in the repository:

```bash
mkdir -p dataset_experiments/mlp_model
unzip ~/Downloads/G1_Static_MLP_Model.zip -d dataset_experiments/mlp_model
python3 gestures.py run --model dataset_experiments/mlp_model/static_gestures_mlp.joblib
```

The preview sends no motion commands. Use the existing repository virtual
environment and pinned versions in requirements.txt (in particular
scikit-learn 1.7.2). Press q to exit. For an optional comparison, use
static_gestures_mlp_calibrated.joblib instead. Only load trusted joblib files.

The preview will display STOP for a spread palm, because that is the historical
static class name, not the V2 command meaning. It does not stop or move anything.

## Train again

Follow DATASET_TRAINING.md to obtain the public archive and extract its
63-feature NPZ. Keep the repository's local data recordings.

```bash
python3 train_mlp.py --output-dir dataset_experiments/mlp_retrained
python3 -m unittest test_mlp_training
```

Existing model files are never overwritten. The output directory contains both
candidates and evaluation.json, including per-class metrics, confusion matrices,
loss history, and split metadata. Do not commit trained weights or data.

## Results with the existing confidence rejection policy

| Model | Public accuracy | Local accuracy | Local macro F1 |
| --- | ---: | ---: | ---: |
| Random Forest (matched fit set) | 96.00% | 71.90% | 75.11% |
| MLP | 97.95% | 80.95% | 81.25% |
| Calibrated MLP | 97.74% | 79.71% | 80.37% |

The uncalibrated MLP is the initial preview recommendation, not an approved
control model. It correctly detects 144 of 150 local FIST samples versus 104
for the matched Random Forest, but yields 37 false FIST labels out of 900
non-fist samples versus 6 for the Random Forest. Many of the MLP's false FIST
labels are LIKE or OTHER. The calibrated variant still has 34 false FIST
labels. Do not use these metrics as robot stop-event rates.

Next: record more neutral/transition poses, thumbs-up and pointing examples
from new independent operators and camera sessions; especially inspect
FIST/LIKE/OTHER confusions. Keep the experiment read-only until these are
validated. Dynamic gestures and simulator execution are separate work.
