# HaGRID33 static MLP deployment

This branch is based on `gesture-training`. It replaces only the default
static classifier path, using the previously trained HaGRID33 34-output
(33 gestures + neutral) model. The numeric NPZ weights are unchanged.
The existing `gestures.py` collection/training routines and original
`static_gestures.joblib` remain present; the latter is not loaded by default.
No extra dependency or retraining is required.

The existing detector consumes a mirrored webcam image. The adapter converts
the resulting x coordinates back to the original camera orientation and
uses the exact 176-feature preprocessing and NumPy MLP inference from
the existing trained model. Each hand is classified independently so the
original per-hand interpreter and geometric two-hand combinations keep
their contract. High-confidence unsupported HaGRID classes become OTHER;
no lower-ranked class is promoted. Original label-specific rejection
thresholds remain in effect.

| HaGRID class | Existing interpreter label | Existing meaning |
|---|---|---|
| palm | STOP | Spread-palm stop request |
| one / point | POINT | Index finger |
| like | LIKE | Thumbs up |
| stop | SALUTE | Flat fingers-together hand |
| peace | PEACE | V sign |
| fist | FIST | Closed fist |
| all others / uncertain | OTHER | Other / no static command |

These are deliberately the friend branch's meanings, **not** the alternate
SDK profile from the GRU experiment. The original wave detector,
two-hand heart/hug/double-peace logic, motion mappings, UDP, camera,
simulator, audit allowlist, and hardware approval procedures remain
unchanged. The prior simulation-only point-assist and dynamic GRU are not
included. A genuine mute/point confusion remains possible; inspect the
recognition results before any use. The STOP gesture does not substitute
for an independent emergency stop.

## Test

```bash
source .venv/bin/activate
python3 gestures.py run
python3 commands.py inspect
python3 -m unittest test_static_mlp_adapter -v
python3 commands.py test
```

For simulation, run `python3 simulate.py` in terminal 1 and
`python3 commands.py send` in terminal 2. For the native G1 camera, the
existing read-only inspection path remains
`python3 commands.py inspect --camera g1-sdk --sdk-iface eno1`
(use the verified interface). Native audit restrictions are unchanged.
This is software integration, not robot commissioning or validation of
the new classifier's live camera accuracy.

The model was trained on the official HaGRIDv2 annotated landmarks, not
local recordings. The model directory contains the original source notice
and upstream license, which apply to the included weights to the extent
applicable. No dataset frames or landmark samples are added by this change.
