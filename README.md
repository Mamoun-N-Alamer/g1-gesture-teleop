# G1 Gesture Teleoperation

Control a simulated 29-DoF Unitree G1 in MuJoCo with one or two hands in front of a webcam, with a dry-run UDP bridge targeting Unitree's `G1ArmActionClient`.

> **Simulation / dry-run only.** Do not run this code against a real robot without completing the checks in *Before any work on a real G1*.

## Gestures

| You show | Command | The G1 (simulation) | `g1_real_bridge.py` |
| --- | --- | --- | --- |
| Open palm, fingers spread, held still | `STOP` | Drops the current motion and eases back to standing | RPC `99` (`release arm`, bypasses cooldown) |
| Index finger | `POINT` | Raises that arm forward, then lowers it | RPC `23` (`right hand up` — right arm only) |
| Side-to-side wave | `WAVE` | Waves with that arm | RPC `26` (`high wave`) |
| Thumbs-up | `LIKE` | Dances for 5 s | `rt/arm_sdk` stub (not wired) |
| Flat hand, fingers together, at your brow | `SALUTE` | Salutes for as long as you do | `rt/arm_sdk` stub (not wired) |
| V sign (`PEACE`)\* | `CLAP` | Claps both hands in front of the chest | RPC `17` (`clap`) |
| Closed fist (`FIST`) | `HANDS_UP` | Raises both arms overhead | RPC `15` (`hands up`) |
| Two hands forming a heart | `HEART` | Brings both hands into a heart pose (geometric rule) | RPC `20` (`heart`) |
| Two open palms held wide apart | `HUG` | Opens and wraps both arms (geometric rule) | RPC `19` (`hug`) |
| V sign with both hands | `DOUBLE_PEACE` | Raises both arms | Skipped (unmapped) |

\*Set `PEACE_TRIGGERS_CLAP = False` in `commands.py` to restore the original single-hand `PEACE` pose (arm raised, other hand on hip).

When both hands are visible, `commands.py` checks combos in order: `HEART`, `DOUBLE_PEACE`, `HUG`, before single-hand rules. `STOP` always wins in the same frame.

## Setup

Ubuntu 22.04, Python 3.10, a webcam, and:

```bash
sudo apt install -y git curl python3-venv
git clone [https://github.com/Mamoun-N-Alamer/g1-gesture-teleop.git](https://github.com/Mamoun-N-Alamer/g1-gesture-teleop.git)
cd g1-gesture-teleop
bash scripts/setup.sh
```

Note from `requirements.txt`: `mediapipe` bundles its own OpenCV—do not install `opencv-python` alongside it.

## Train the classifier

Skip this if the repository already contains `static_gestures.joblib`.

Record each of the seven labels at least twice, keeping only one hand in view and changing distance, angle or lighting between recordings:

```bash
source .venv/bin/activate
for round in 1 2; do
  for label in STOP POINT LIKE SALUTE PEACE FIST OTHER; do
    read -p "Round $round, $label: press Enter "
    python gestures.py collect $label
  done
done
python gestures.py train
```

Each recording takes 150 frames in five guided stages. `OTHER` teaches the classifier when to do nothing, so vary it a lot—but do not include closed fists, since `FIST` is its own class. Check your results with `python gestures.py run`, which sends nothing.

## Run

Terminal 1, the robot:

```bash
source .venv/bin/activate
python simulate.py
```

Terminal 2, the camera (`q` quits):

```bash
source .venv/bin/activate
python commands.py send
```

Other modes (only one receiver can bind UDP port `5005` at a time):

```bash
python commands.py receive       # print validated UDP commands without moving the robot
python extra_motions.py view ALL # preview CLAP, HANDS_UP, HEART and HUG standalone
python g1_real_bridge.py         # dry-run hardware bridge (close simulate.py first)
```

When both hands are in view, `commands.py send` prints live `span`, `t`, `i`, `k` and `dy` values on line 4 to help tune the `HEART` and `HUG` thresholds at the top of `commands.py`.

## How it works

```text
webcam -> gestures.py -> commands.py --UDP 127.0.0.1:5005--> simulate.py (+ extra_motions.py)
                                                         └-> g1_real_bridge.py (dry-run default)
```

| File | Job |
| --- | --- |
| `gestures.py` | MediaPipe finds 21 points per hand. They become 63 numbers that ignore position, size and left or right. A random forest labels them (`STOP`, `POINT`, `LIKE`, `SALUTE`, `PEACE`, `FIST`, `OTHER`). |
| `wave_detector.py` | Detects waving from the wrist's sideways movement. |
| `commands.py` | Debounces single-hand gestures, adds geometric two-hand rules (`HEART`, `HUG`) and `DOUBLE_PEACE`, maps `PEACE`→`CLAP` and `FIST`→`HANDS_UP`, and validates UDP packets. |
| `extra_motions.py` | Pre-solves `CLAP`, `HANDS_UP`, `HEART` and `HUG` arm poses with damped least-squares IK and provides smooth trajectories. |
| `simulate.py` | 500 Hz physics. Gravity compensation on the upper body, ankle and hip feedback for balance, joint targets limited to 2.4 rad/s and clamped torques. |
| `g1_real_bridge.py` | Maps validated UDP commands to `G1ArmActionClient` RPC IDs (`99`, `15`, `17`, `19`, `20`, `23`, `26`) with cooldown and `STOP` preemption. Defaults to `--dry-run`; `LIKE` and `SALUTE` are stubbed for `rt/arm_sdk`. |

The classifier's validation score holds out whole recordings, but it only describes the people and lighting you recorded.

## Tests

```bash
python gestures.py test        # feature math
python commands.py test        # filtering, two-hand rules and packet checks
python extra_motions.py test   # IK pose checks for CLAP, HANDS_UP, HEART and HUG
python simulate.py test        # every motion, headless, without falling
python g1_real_bridge.py --test # RPC mapping, cooldown and STOP preemption
```

They do not test the camera, how well your classifier recognises you, or physical robot hardware.

## Limitations

- `STOP` is **not** an emergency stop. It depends on the camera and classifier, and it moves the robot.
- A hand that is moving sideways does not trigger `STOP`, so hold your palm still.
- The simulator's balance reads the exact centre of mass, which a real robot does not provide.
- UDP is unauthenticated and set to `127.0.0.1`, so both programs run on one computer.
- There is no heartbeat: the robot side cannot tell silence from a crashed sender.
- `g1_real_bridge.py --live` is untested against physical hardware: `POINT LEFT` maps to the right-arm-only `right hand up` action (`23`), `DOUBLE_PEACE` is skipped, and `LIKE`/`SALUTE` (`rt/arm_sdk`) are stubbed.

## Before any work on a real G1

- Leave balance to Unitree's own controller.
- Verify `g1_real_bridge.py`'s `unitree_sdk2py` import path, `ExecuteAction` signature, action IDs (`99`, `15`, `17`, `19`, `20`, `23`, `26`) and `--cooldown` against the robot PC's installed SDK and firmware before using `--live --iface <iface>`.
- The `rt/arm_sdk` channel covers arms and waist, not legs, so the dance cannot go through it as written.
- Add a heartbeat and a watchdog that releases the arms.
- Test on a gantry with someone holding the remote, and check your robot's joint count and firmware.
