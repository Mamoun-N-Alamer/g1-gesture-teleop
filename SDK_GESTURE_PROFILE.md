# G1 SDK gesture candidate preview

This profile recognizes trigger poses using the existing HaGRIDv2 34-class
MLP. It displays only the 15 motion preset names and the release-arm
candidate currently listed by the public Unitree Python SDK. All other
HaGRID classes remain in the model as distractors, not triggers.

**Recognition only.** There is no motion, no UDP, no SDK import, and no
modification to the physical bridge, simulation, watchdog or active classifier.
An SDK preset name is not proof of availability on the actual robot firmware.
The release-arm candidate is not an emergency stop and does not cancel
motion. A camera classifier is not a safety system.

## Start

Use the same virtual environment and previously extracted model:

```bash
python3 hagrid_sdk.py --list
python3 hagrid_sdk.py
```

The original 33-gesture preview remains available as `python3 hagrid33.py`.
No new model download or retraining is required. Press q to exit.

## Proposed gesture triggers

The action names/IDs follow the public
[Unitree G1 arm action client](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/g1/arm/g1_arm_action_client.py).
These are *chosen trigger mappings*, not a claim the MLP was trained on
Unitree robot motions.

| SDK action | ID | Camera trigger |
|---|---:|---|
| two-hand kiss | 11 | Holy (palms together) |
| left kiss | 12 | Mute sign on left side of the mirrored screen |
| right kiss | 13 | Mute sign on right side of the mirrored screen |
| hands up | 15 | Two peace signs |
| clap | 17 | One peace sign |
| high five | 18 | One flat palm, fingers together (HaGRID stop) |
| hug | 19 | Two spread palms held wide apart |
| heart | 20 | Hand heart or hand heart 2 |
| right heart | 21 | OK sign |
| reject | 22 | Thumbs down |
| right hand up | 23 | Index up (one) or point |
| x-ray | 24 | X-sign (crossed hands) |
| face wave | 25 | Call / shaka sign |
| high wave | 26 | One spread palm waving side-to-side |
| shake hand | 27 | Grip (pinched fingers) |
| release arm | 99 | One closed fist |

Left/right kiss is based on which side of the mirrored preview the wrist
is located, not anatomical handedness. There is a center dead zone.
Right hand up always names the robot's right-arm preset; either operator
hand may form the trigger. The choice of static call sign for face wave
keeps it distinct from actual dynamic high wave. A single spread palm
held still is neutral. A flat palm is a different HaGRID class.

The preview requires 0.80 winning-class confidence by default and at least
0.35 s and three consecutive frames for static candidates. High wave
requires a continuous confident spread-palm sequence with wrist direction
reversals. Pair gestures are evaluated before single-hand interpretations;
two separate peace/palm shapes are additionally checked individually.
The preview does not promote a runner-up class if the winning prediction
is unmapped. Two visible hands do not trigger single-hand candidates.

## Verification and limitations

```bash
python3 -m unittest test_sdk_gesture_profile -v
```

The eight software tests cover all 16 IDs, pair/side restrictions, confidence
rejection, holding, reset and waveform detection. An exploratory run on 170
HaGRIDv2 subset validation still images (five per class) produced 48 matching
static candidates of 70 intended static-trigger examples and 4 unexpected
candidates overall, including 2 of 100 unmapped examples. This checks the
instantaneous mapping, not hold timing, actual dynamic wave, webcam or G1
behavior. No claim that recognition is reliable enough to operate a robot.

Some classes such as holy and xsign performed poorly in previous full-image
tests. Two-peace and double-palm poses and moving waves also need independent
live tests; a missed second hand can cause a different singleton prediction.
Review and approve the gesture meanings before any simulation integration.
