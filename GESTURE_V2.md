# Gesture mapping V2 — webcam and MuJoCo only

V2 separates the static hand-shape label from the robot action. The trained
classifier is not changed. Its legacy `STOP` label denotes the spread-palm
shape; V2 displays that shape as `OPEN_PALM`. This experiment does not change
the current real-robot sender, motion authorization, STOP handling or watchdog.

| Human gesture | V2 simulated response |
|---|---|
| One spread open palm, held still | No command |
| Closed fist, either hand | STOP (clear simulated motions and latch) |
| Side-to-side open-palm wave | WAVE, corresponding arm |
| Index finger | POINT, corresponding arm |
| Thumbs up | LIKE / dance |
| One peace sign | CLAP |
| Two peace signs | HANDS_UP |
| Salute | SALUTE, while held |
| Two-hand heart geometry | HEART |
| Two spread palms wide apart | HUG |
| Unknown / low-confidence | No command |

## Start

Use the same repository Python environment and candidate model already used
for HaGRID training. From the repository root:

```bash
python3 -m unittest test_gesture_v2 -v
python3 gesture_v2.py inspect
```

`inspect` opens only the laptop webcam and displays shape and interpreted
gesture. It creates no UDP socket and sends no motion requests. By default
V2 loads the experimental candidate in
`dataset_experiments/expanded_model/static_gestures_candidate.joblib`.
For the original classifier, add `--model static_gestures.joblib`.

To start actual **MuJoCo simulation** (not the physical robot), open two terminals
in the repository with the project environment active.

Terminal 1:

```bash
python3 simulate_v2.py
```

Terminal 2:

```bash
python3 gesture_v2.py send
```

The two programs use fixed loopback UDP port 5006 and a simulation-specific
version marker that the existing audit parser rejects. Do not pair V2 with
`commands.py audit`, `g1_real_bridge.py`, or other live bridges. V2 does not
offer a native-camera or SDK mode. Existing legacy simulation remains on its
original channel. Press q in the camera window to quit the sender, which sends
a final simulated STOP. Ctrl+C closes the simulator.

## How the filter works

1. A confirmed fist requests simulated STOP. Even a pending fist prevents
   competing gesture events. A latch remains until both hands disappear from
   the camera for at least 0.35 s; a new gesture is required afterward.
2. Two-hand geometry and double peace suppress competing single-hand events.
3. A wave requires consecutive confident open-palm frames and actual wrist
   direction reversals. A stationary palm, a linear translation or moving
   OTHER cannot emit WAVE merely from their static label.
4. Single-hand poses use elapsed hold time, a minimum frame count and cooldown.
   A single peace sign has a longer hold to give double peace time to appear.
5. The simulation receiver ignores a new motion while the previous one is
   active or settling. No rejected command is queued. Repeat the intended
   gesture after the robot is ready. STOP always interrupts; repeated same-arm
   SALUTE is allowed to refresh an existing salute.

This latch and the settling interval are simulation conveniences, not
emergency-stop functions or validated physical timing limits. The camera can
misclassify or lose tracking. Hands disappearing from the camera is not a
physical safety verification. Two hands that enter the frame too far apart
in time can still produce a single-hand event first. Very slow/fast waves,
small motion amplitude and classification flicker can still cause misses.

## Headless physics test

```bash
python3 simulate_v2.py test
```

This uses the existing 29-DoF Unitree MuJoCo scene from the project setup.
It exercises stationary palm, wave, motion admission, point, fist STOP,
latch release, double peace, hug and clap, and checks the model stays upright.
The V2 motion admission gate deliberately avoids rapid, overlapping commands;
it does not repair the underlying legacy controller under arbitrary interrupts.

Do not promote the candidate model or V2 mapping to the real G1 based on these
synthetic and simulation checks. Validate with independent camera recordings
first. The current classifier's local held-out accuracy was 71.5%; it is
not an independently validated safety component.
