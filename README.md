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

## Static MLP deployment

This branch defaults to the existing trained HaGRID33 numeric MLP bundled
under `dataset_experiments/hagrid33_model/`. No training or new dependency
is necessary. The original gesture meanings, interpreter, debounce rules,
two-hand combinations, camera paths, simulation, and audit/approval
restrictions remain unchanged. See [MLP deployment notes](MLP_DEPLOYMENT.md).

The original data collection and random-forest training commands remain
available below; their output is not the default inference model in this
MLP deployment branch.

## Train the legacy classifier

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

Each recording takes 150 frames in five guided stages. `OTHER` teaches the classifier when to do nothing, so vary it a lot—but do not include closed fists, since `FIST` is its own class. On the original gesture-training branch, check those legacy results with `python gestures.py run`. On this deployment branch, that command previews the bundled MLP and sends nothing.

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
| `gestures.py` | MediaPipe finds 21 points per hand. The deployed HaGRID33 MLP consumes normalized x/y landmarks and maps to the same original labels (`STOP`, `POINT`, `LIKE`, `SALUTE`, `PEACE`, `FIST`, `OTHER`); the legacy 63-number features are retained for data collection/training. |
| `wave_detector.py` | Detects waving from the wrist's sideways movement. |
| `commands.py` | Debounces single-hand gestures, adds geometric two-hand rules (`HEART`, `HUG`) and `DOUBLE_PEACE`, maps `PEACE`→`CLAP` and `FIST`→`HANDS_UP`, and emits UDP packets. `protocol.py` handles validation independently. |
| `extra_motions.py` | Pre-solves `CLAP`, `HANDS_UP`, `HEART` and `HUG` arm poses with damped least-squares IK and provides smooth trajectories. |
| `simulate.py` | 500 Hz physics. Gravity compensation on the upper body, ankle and hip feedback for balance, joint targets limited to 2.4 rad/s and clamped torques. |
| `g1_real_bridge.py` | Local non-actuating audit receiver: operator commands, candidate action IDs, latched STOP and watchdog. `--live` is disabled. |
| `g1_supervised_bridge.py` | Separate single-action commissioning bridge; rehearsal by default. Only an operator-confirmed right-hand-up request is supported. |
| `protocol.py` | Validates and separates legacy simulation packets from versioned audit packets with heartbeat, session and sequence. |
| `safety_supervisor.py` | Audit state transitions, candidate mapping and cooldown. Not a physical safety controller. |
| `camera_source.py`, `g1_camera_worker.py` | Select webcam, TeleImager or native SDK head-camera input in an isolated interpreter (SDK: inspection and restricted audit). |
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
python test_supervised_bridge.py # mock single-action approval and failure tests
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

### Native G1 camera (SDK VideoClient, inspection and restricted audit)

On an EDU robot where the native camera service is already active, the SDK
`VideoClient.GetImageSample()` may return the head-camera JPEG over DDS
without a TeleImager server. On the tested G1 this returned a JPEG and
displayed live images at a laptop-limited 10 FPS. This is firmware-dependent;
verify the intended camera visually, the frame rate, stability and
classification before considering other uses.

Keep all bridges/UDP senders closed. On the laptop, with the verified robot
Ethernet interface (here `eno1`), SDK and OpenCV installed in
`~/g1-sdk-env`, and the perception requirements in `.venv`:

```bash
# Static labels only, no motion or UDP:
.venv/bin/python gestures.py run --camera g1-sdk --sdk-iface eno1

# Full gesture interpreter (including two-hand/dynamic gestures), no UDP:
.venv/bin/python commands.py inspect --camera g1-sdk --sdk-iface eno1
```

Use one camera process at a time; press q to exit. The SDK worker uses
domain 0 on the explicitly selected interface: connect only to the intended
robot network, as DDS service discovery is not scoped by a PC2 IP.
The worker requests JPEGs on demand (at up to 10 Hz), without prefetching
frames while perception is busy. It decodes BGR via OpenCV, rejects
invalid/identical frames and fails closed on request or pipe errors.
This does not establish sensor capture timestamps or a safety-rated watchdog.
No TeleImager install or robot service changes are needed for this backend.
The existing webcam and TeleImager options are unchanged.

After visual inspection, close the inspection program and use the existing
sequence bridge in **rehearsal mode only** to verify the native-camera
heartbeat, detection and manual approval sequence. In two laptop terminals:

```bash
# Terminal 1: no live flag; simulated robot feedback only.
~/g1-sdk-env/bin/python g1_sequence_bridge.py
# Terminal 2: after Terminal 1 is running.
.venv/bin/python commands.py audit --camera g1-sdk --sdk-iface eno1
```

The new audit path sends only POINT RIGHT, HANDS_UP BOTH and STOP; the
other detected gestures, including WAVE, do not become candidates for
native-camera auditing. STOP behavior is unchanged and does not replace
an independent operator stop. `commands.py send` still rejects the SDK
camera. The audit packets can be consumed by the existing supervised
bridge, which still requires manual approval for each action. Do not use
a live bridge until the native-camera path passes the complete approved
rehearsal and operator review. No motion API, live action list or bridge
safety gate is changed by this addition.

Do not install the original perception dependencies in the camera environment or change the robot's onboard software for this initial read-only stage.

## Limitations and gates before physical movement

- `g1_real_bridge.py --live` remains disabled. The separate supervised commissioning path below allows only one explicitly approved action. All other candidate IDs are hypotheses, not permission to execute an action.
- Software STOP and heartbeat timeout latch the audit receiver, not an emergency stop or a physical release/hold command. A hardware operator must know the approved stop procedure.
- A heartbeat is generated only after a distinct image is processed; repeated identical images can time out, including a static scene. Content equality cannot prove when a robot camera captured an image. The default 0.75-second watchdog and 1.5-second cooldown are diagnostic defaults, not validated robot safety limits.
- A moving palm can be classified as WAVE and two palms may be classified as HUG; gesture STOP does not replace an independent operator stop. The original classifier and gesture rules still require subject- and camera-specific testing.
- UDP is unauthenticated and loopback-only. It is not a safety-rated communication channel. The audit receiver intentionally accepts a well-formed, timestamp-valid STOP before session and sequence checks, including a fresh duplicate or another local session. This can cause a nuisance STOP latch but can never authorize motion. Malformed/expired packets are rejected by the protocol. Other commands and heartbeats must pass session and sequence checks.
- The simulator has exact centre-of-mass information and simulation-specific control. Keep balance with Unitree's supported controller, not the simulation implementation.
- Physical deployment requires confirmed model/firmware, action availability, supported control ownership, operator-approved motion/stop behavior, supervised test conditions and an independently validated safety procedure.

## Supervised single-action commissioning (laptop camera)

For the first gesture-assisted physical test, keep the classifier on the laptop
and use the existing Unitree SDK environment. No robot-side software install
is needed. This is not automatic teleoperation: only `POINT RIGHT` can request
firmware action 23 (`right_hand_up`), and the operator must confirm the individual
request. Every process allows at most one SDK execution attempt. The firmware's
own controller executes the action, not the simulator's joint trajectories.

Close the original audit receiver first (both bridges bind 127.0.0.1:5005).
Run the offline tests, then rehearse without connecting to the robot SDK:

```bash
# Terminal 1
cd ~/g1-gesture-teleop
~/g1-sdk-env/bin/python test_supervised_bridge.py
~/g1-sdk-env/bin/python g1_supervised_bridge.py
```

```bash
# Terminal 2
cd ~/g1-gesture-teleop
.venv/bin/python commands.py audit --camera webcam
```

Keep hands out of view until terminal 1 reports a fresh heartbeat. Type
`arm`, then show a right-hand POINT. Once the candidate is printed, type
`execute 23` in terminal 1 within five seconds. Rehearsal logs the request
and exits without importing the robot SDK. Try STOP, left POINT and sender
loss in separate rehearsals; none may produce an accepted request.

Only after a successful rehearsal and the lab operator's explicit approval,
verify that the Ethernet link is stable, the prior action has completed and
the robot is in a safe supported posture and a firmware-approved operating
state for this particular action. Clear the movement area; the operator must
be present and ready to use the independent approved physical stop procedure.
Do not run competing motion controllers. Use the operator-confirmed interface
and FSM ID, not a guessed ID. For example, if `eno1` and FSM 802 have been
confirmed for this particular robot and session:

```bash
# Terminal 1, with the rehearsal receiver closed
~/g1-sdk-env/bin/python g1_supervised_bridge.py --live --iface eno1 --expected-fsm 802
```

Type `OPERATOR APPROVED` only with the operator's agreement. The bridge queries
the firmware action list and current FSM. Start or restart terminal 2's webcam
audit sender, wait for a fresh heartbeat, and repeat the rehearsal sequence.
The live bridge rechecks the FSM and drains pending UDP packets before accepting
`execute 23`. Do not type it unless the operator agrees at that moment. A
candidate may expire, be replaced or be invalidated by a conflicting gesture,
STOP or watchdog fault. Reset a latch only after the operator has checked the
condition; reset requires a new heartbeat and explicit arm.

For audit packets, a finite wrist height outside the image suppresses the
single-hand motion request at the sender, rather than producing a malformed
packet. STOP requests retain conservative handling by bounding their height.
Simulation height is bounded to [0, 1]. Non-finite heights stop the sender.
The receiver still rejects malformed packets and faults while armed. Ignored
packets in a latched state no longer flood the operator terminal; use
`status` to inspect the latch reason.

The five-second approval window is a commissioning convenience, not a safety
limit or proof that the gesture is still held. A fresh camera heartbeat does
not prove that the robot is safe or that its network link is healthy. STOP,
Ctrl+C, process exit and heartbeat loss inhibit future requests but cannot
guarantee cancellation of a request already sent. A zero RPC return code is
not proof of physical completion. There are no automatic retries or arm release
commands. After any execution attempt, observe the robot and follow the
operator's approved stop/recovery procedure; never restart blindly. Do not
enable other candidate actions or automatic gesture-triggered motion without
separate hardware validation and a reviewed safety design.

### Sequential arm-action commissioning (experimental)

After validating POINT RIGHT -> right_hand_up (23) on the physical G1,
the lab observed `/arm/action/state` transitions 23 -> 99 -> 0.
The independent SDK listener uses `rt/arm/action/state`.
Two DDS publishers were visible during discovery, so these transitions
are diagnostic, not proof of physical readiness or a safety-rated interlock.

Run offline checks:

```bash
python3 -m unittest test_sequence_bridge test_supervised_bridge test_deployment
```

Stop any other bridge on local UDP port 5005. Rehearsal, no robot motion:

```bash
~/g1-sdk-env/bin/python g1_sequence_bridge.py
# Separate terminal:
.venv/bin/python commands.py audit --camera webcam
```

Only after the operator visually confirms readiness, type `ready`,
wait for a fresh heartbeat, type `arm`, perform POINT RIGHT, and type
`execute 23` within the candidate window. The rehearsal explicitly simulates
feedback. Once COMPLETE appears, repeat `ready` and `arm` with a fresh
gesture. Rehearsal also accepts WAVE RIGHT (26), HANDS_UP BOTH (15),
and HUG BOTH (19). This does not validate those actions on hardware.

Read-only SDK topic monitor (does not send commands):

```bash
~/g1-sdk-env/bin/python g1_sequence_bridge.py --monitor --iface eno1
```

Idle may produce no output. First establish that the monitor receives the
same sequence as the already validated single-action test. The live
sequence bridge is experimental, and allows only physically observed
action 23. It never dispatches action 99, automatically retries, or
sends any action based on gesture alone. The lab operator must maintain
exclusive control, approved support/posture, a clear area and an
independent stop procedure, and verify physical readiness each cycle.
Check Ethernet and FSM against the approved state before live use.
No new request is allowed after a fault in the same process. If holding
persists, use the approved operator recovery procedure, not an automatic
release or another command. The diagnostic timeout is not a safety limit.

```bash
~/g1-sdk-env/bin/python g1_sequence_bridge.py --live --iface eno1 --expected-fsm 802
```

Use FSM 802 only if the operator has reconfirmed that mode on the specific
robot and approved the action. RPC success alone is not completion; the
bridge waits for matching feedback, release, idle, and human visual
confirmation before the next action. STOP and quitting block future
requests only; they cannot cancel an accepted physical action.

### Commission another preset (one attempt, not repeat-enabled)

The repeat-enabled physical bridge still permits only action 23.
For individual commissioning, select one of 15 (`both_hands_up`),
26 (`wave_above_head`), or 19 (`hug`). Run a rehearsal for that
specific gesture first. The current classifier sends HANDS_UP BOTH
when it recognizes a FIST (a single closed fist suffices). Waving and
hugging may overlap with STOP recognition; do not bypass STOP.

```bash
~/g1-sdk-env/bin/python g1_sequence_bridge.py --commission-action 15
```

After `ready`, a fresh heartbeat, `arm`, the selected gesture and
`execute 15`, expect simulated completion. The operator must check
that the gesture is reliably recognized and review the specific physical
motion, support/posture, clearance, exclusive control and independent
stop before any live commissioning attempt.

```bash
~/g1-sdk-env/bin/python g1_sequence_bridge.py --live --iface eno1 --expected-fsm 802 --commission-action 15
```

Only use FSM 802 if reconfirmed by the operator for this specific
action. Explicit approval is `OPERATOR APPROVED 15`. The selected
action's firmware ID/name and any advertised FSM restriction are checked;
unverified machine-mode restrictions are rejected. Only the selected
gesture can become a candidate. Confirm it explicitly, monitor the
telemetry and visually verify the resulting motion. No second attempt
is possible within that commissioning session, regardless of outcome.
After completion, quit; keep an independent operator stop available.
A different action may report a different feedback sequence, in which
case this bridge latches a fault rather than assuming completion.
Do not blindly retry. Successful tests do not automatically add an
action to the repeat whitelist. Actions 17 (firmware name clamp) and
20 (firmware machine-mode restriction) remain excluded.

#### Wave commissioning workaround

Human waving and an open-palm STOP are ambiguous in the current
recognizer. A live trial of the natural WAVE trigger is not permitted
in action 26 commissioning. To test the robot's preset wave without
requiring human waving, select the temporary LIKE RIGHT (thumbs-up)
trigger explicitly:

```bash
~/g1-sdk-env/bin/python g1_sequence_bridge.py --commission-action 26 --wave-trigger like
```

This is rehearsal, with no physical movement; it requires fresh heartbeat,
manual ready/arm, a right-hand thumbs-up, and `execute 26`. Actual WAVE
packets are not eligible in this mode. Received STOP packets still latch
unchanged. This does not improve or validate human-wave recognition and
does not alter the sender, existing gesture protocol, or live repeat list.
Only if the specific thumb-up input is reliable in rehearsal and the
lab operator has approved the actual physical preset may the same
one-shot config be considered with `--live --iface eno1 --expected-fsm`
and the operator-confirmed FSM ID. No automatic motion or repeat is enabled.

After action 26 physically moved in the lab, its RPC returned 3104
(Unitree client API timeout). Commissioning now gives the single action
RPC a 15-second response timeout instead of the read-only 3-second
timeout. The heartbeat, feedback/completion timeout, STOP latch, firmware
and FSM checks and no-retry policy are unchanged. A timeout still
faults the session, even if diagnostic telemetry later reports idle.
The physical outcome must be reviewed by the operator. After a fault the
bridge prints changes in arm-state telemetry as read-only evidence;
this cannot authorize a new request or mark a failed RPC complete.
The extended timeout is an experimental adjustment, not a safety limit
or guarantee that the RPC will return successfully.
