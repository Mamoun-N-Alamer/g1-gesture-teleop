# G1 Gesture Teleoperation

Control a simulated 29-DoF Unitree G1 in MuJoCo with one or two hands in front of a webcam, with a separate, non-actuating UDP commissioning receiver for investigating Unitree arm actions.

> **Simulation / read-only commissioning only.** The hardware receiver never sends motor commands. Live motion is deliberately disabled; the physical robot model, firmware, action list and safety procedures still need verification.

## Gestures

| You show | Command | The G1 (simulation) | Audit receiver (no motion) |
| --- | --- | --- | --- |
| Open palm, fingers spread, held still | `STOP` | Drops the current motion and eases back to standing | Latches STOP (no RPC) |
| Index finger | `POINT` | Raises that arm forward, then lowers it | Candidate `23` (right only; rejects left) |
| Side-to-side wave | `WAVE` | Waves with that arm | Candidate `26` (right only; rejects left) |
| Thumbs-up | `LIKE` | Dances for 5 s | Unsupported |
| Flat hand, fingers together, at your brow | `SALUTE` | Salutes for as long as you do | Unsupported |
| V sign (`PEACE`)\* | `CLAP` | Claps both hands in front of the chest | Candidate `17` (`clap`) |
| Closed fist (`FIST`) | `HANDS_UP` | Raises both arms overhead | Candidate `15` (`hands up`) |
| Two hands forming a heart | `HEART` | Brings both hands into a heart pose (geometric rule) | Candidate `20` (`heart`) |
| Two open palms held wide apart | `HUG` | Opens and wraps both arms (geometric rule) | Candidate `19` (`hug`) |
| V sign with both hands | `DOUBLE_PEACE` | Raises both arms | Skipped (unmapped) |

\*Set `PEACE_TRIGGERS_CLAP = False` in `commands.py` to restore the original single-hand `PEACE` pose (arm raised, other hand on hip).

When both hands are visible, `commands.py` checks combos in order: `HEART`, `DOUBLE_PEACE`, `HUG`, before single-hand rules. Active combos clear single-hand tracking history while preserving cooldowns. If a STOP command is emitted, it wins over other commands in the same frame; a combo or wave can suppress recognition of a STOP gesture.

## Setup

Ubuntu 22.04, Python 3.10, a webcam, and:

```bash
sudo apt install -y git curl python3-venv
git clone https://github.com/Mamoun-N-Alamer/g1-gesture-teleop.git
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
python g1_real_bridge.py         # audit receiver (close simulate.py first)
```

When both hands are in view, `commands.py send` prints live `span`, `t`, `i`, `k` and `dy` values on line 4 to help tune the `HEART` and `HUG` thresholds at the top of `commands.py`.

## How it works

```text
webcam or G1 camera -> gestures.py -> commands.py send  -> simulate.py (legacy UDP)
                                └-> commands.py audit -> g1_real_bridge.py (audit UDP)
G1 camera: isolated camera worker -> local pipe -> perception environment
```

| File | Job |
| --- | --- |
| `gestures.py` | MediaPipe finds 21 points per hand. They become 63 numbers that ignore position, size and left or right. A random forest labels them (`STOP`, `POINT`, `LIKE`, `SALUTE`, `PEACE`, `FIST`, `OTHER`). |
| `wave_detector.py` | Detects waving from the wrist's sideways movement. |
| `commands.py` | Debounces single-hand gestures, adds geometric two-hand rules (`HEART`, `HUG`) and `DOUBLE_PEACE`, maps `PEACE`→`CLAP` and `FIST`→`HANDS_UP`, and emits UDP packets. `protocol.py` handles validation independently. |
| `extra_motions.py` | Pre-solves `CLAP`, `HANDS_UP`, `HEART` and `HUG` arm poses with damped least-squares IK and provides smooth trajectories. |
| `simulate.py` | 500 Hz physics. Gravity compensation on the upper body, ankle and hip feedback for balance, joint targets limited to 2.4 rad/s and clamped torques. |
| `g1_real_bridge.py` | Local non-actuating audit receiver: operator commands, candidate action IDs, latched STOP and watchdog. `--live` is disabled. |
| `protocol.py` | Validates and separates legacy simulation packets from versioned audit packets with heartbeat, session and sequence. |
| `safety_supervisor.py` | Audit state transitions, candidate mapping and cooldown. Not a physical safety controller. |
| `camera_source.py`, `g1_camera_worker.py` | Select webcam or G1 head camera and isolate TeleImager in a separate interpreter. |
| `g1_phase1_preflight.py`, `g1_camera_preview.py` | Local SDK audit, read-only action list query, camera dependency check and video preview. |
| `test_deployment.py` | Offline protocol, supervisor and camera regression tests. |

The classifier's validation score holds out whole recordings, but it only describes the people and lighting you recorded.

## Tests

```bash
python gestures.py test        # feature math
python commands.py test        # filtering, two-hand rules and packet checks
python extra_motions.py test   # IK pose checks for CLAP, HANDS_UP, HEART and HUG
python simulate.py test        # every motion, headless, without falling
python g1_real_bridge.py --test # protocol, supervisor, camera framing/timeout tests
python g1_phase1_preflight.py --test
python g1_camera_preview.py --test
```

They do not test the camera, how well your classifier recognises you, or physical robot hardware.

## Read-only physical commissioning

Keep the three existing Python environments separate:

- `.venv`: original perception, classifier and simulation.
- `~/g1-camera-env`: TeleImager, OpenCV and the working native TurboJPEG installation.
- `~/g1-sdk-env`: Unitree SDK2 Python and Cyclone DDS.

Before visiting the robot, run these from the repository:

```bash
.venv/bin/python commands.py test
.venv/bin/python g1_real_bridge.py --test
~/g1-sdk-env/bin/python g1_phase1_preflight.py --test
~/g1-sdk-env/bin/python g1_phase1_preflight.py --sdk-audit
~/g1-camera-env/bin/python g1_camera_preview.py --test
~/g1-camera-env/bin/python g1_camera_preview.py --check
```

Try the dry-run with the laptop camera first. In two separate terminals:

```bash
# Terminal 1
.venv/bin/python g1_real_bridge.py
# Terminal 2 (run separately)
.venv/bin/python commands.py audit --camera webcam
```

In terminal 1, keep your hands out of view and wait for `Camera heartbeat received` before typing `arm`. Type `status` to check the state and heartbeat. Candidate actions are printed only. Type `stop` to latch STOP; `reset` clears the latch but does not arm. Heartbeats are ignored while latched, so a missing/stale heartbeat in STOPPED or FAULT is expected. Remove hands, reset, wait for a fresh heartbeat and explicitly type `arm` again. Close the sender while armed and verify the receiver reports FAULT. Never confuse this test with an emergency stop. `quit` closes the receiver.

At the lab, ask the responsible operator to identify the G1 model, firmware, approved network configuration and safe operating state before connecting the laptop. Confirm the camera host and Ethernet interface; do not assume the example IP is correct.

```bash
ip -br addr
ip route
# Substitute the verified interface name:
~/g1-sdk-env/bin/python g1_phase1_preflight.py --query --iface YOUR_ETHERNET_INTERFACE
# Substitute the verified PC2 camera host:
~/g1-camera-env/bin/python g1_camera_preview.py --host 192.168.123.164
```

Close the preview before starting recognition. Check your gestures on the robot camera without sending anything:

```bash
.venv/bin/python gestures.py run --camera g1 --host 192.168.123.164
```

Then, in two separate terminals:

```bash
# Terminal 1 (candidate logging only)
.venv/bin/python g1_real_bridge.py
# Terminal 2
.venv/bin/python commands.py audit --camera g1 --host 192.168.123.164
```

The direct TeleImager API automatically queries the live server configuration when no port is supplied. It uses `zmq_port` with TeleImager 2.0.x and `color_port` with 2.1.x; use compatible client/server versions. Cached server configurations are rejected. If discovery is unavailable, specify the independently confirmed color ZeroMQ port using `--api direct --port CONFIRMED_COLOR_PORT` in the camera, recognition or sender command. The recognition/sender default to `~/g1-camera-env/bin/python` for their camera worker; override with `--camera-python PATH` if needed. Ensure the native JPEG library is accessible in a new terminal. The worker also looks in `~/.local/libjpeg-turbo/lib64` and `~/.local/libjpeg-turbo/lib`. Set `G1_TURBOJPEG_ROOT=/path/to/install` in the sender environment to override that install root; the existing `LD_LIBRARY_PATH` is preserved. Both webcam and G1 sources require three-channel uint8 BGR frames.

Do not install the original perception dependencies in the camera environment or change the robot's onboard software for this initial read-only stage.

## Limitations and gates before physical movement

- `--live` is disabled on this branch. Candidate IDs are hypotheses to compare against the actual firmware response, not permission to execute an action.
- Software STOP and heartbeat timeout latch the audit receiver, not an emergency stop or a physical release/hold command. A hardware operator must know the approved stop procedure.
- A heartbeat is generated only after a distinct image is processed; repeated identical images can time out, including a static scene. Content equality cannot prove when a robot camera captured an image. The default 0.75-second watchdog and 1.5-second cooldown are diagnostic defaults, not validated robot safety limits.
- A moving palm can be classified as WAVE and two palms may be classified as HUG; gesture STOP does not replace an independent operator stop. The original classifier and gesture rules still require subject- and camera-specific testing.
- UDP is unauthenticated and loopback-only. It is not a safety-rated communication channel. The audit receiver intentionally accepts a well-formed, timestamp-valid STOP before session and sequence checks, including a fresh duplicate or another local session. This can cause a nuisance STOP latch but can never authorize motion. Malformed/expired packets are rejected by the protocol. Other commands and heartbeats must pass session and sequence checks.
- The simulator has exact centre-of-mass information and simulation-specific control. Keep balance with Unitree's supported controller, not the simulation implementation.
- Physical deployment requires confirmed model/firmware, action availability, supported control ownership, operator-approved motion/stop behavior, supervised test conditions and an independently validated safety procedure.
