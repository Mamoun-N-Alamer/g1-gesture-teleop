# Static MLP + dynamic GRU in MuJoCo (simulation only)

The expanded model `zenodo_wave_gru10.npz` recognizes the operator's right-hand
wave. The original HaGRID static MLP and both trained model files are unchanged.
No left-hand wave capability is claimed.

## Terminal 1: start the simulator

```bash
cd ~/g1-gesture-teleop
git switch experiment/gru-dynamic-10fps
git pull --ff-only
source .venv/bin/activate
python3 simulate_hybrid_gru10.py
```

Expected: `MuJoCo hybrid static + wave listener 127.0.0.1:5018 | NO ROBOT SDK`.
If your existing MuJoCo scene is not under
`~/unitree_mujoco/unitree_robots/g1/scene_29dof.xml`, supply
`--scene /absolute/path/to/scene_29dof.xml`.

## Terminal 2: start the camera

```bash
cd ~/g1-gesture-teleop
source .venv/bin/activate
python3 hybrid_gru10.py \
  --model dataset_experiments/gru10/zenodo_wave_gru10.npz \
  --sim
```

The old `--sim-wave` flag remains wave-only. The default without a flag is
preview only. To also restrict the simulator itself, use
`simulate_hybrid_gru10.py --wave-only`.

## Supported actions

| Operator gesture | Source | SDK ID | Existing simulated motion |
|---|---|---:|---|
| One index finger up / point | MLP | 23 | POINT RIGHT |
| One peace sign | MLP | 17 | CLAP BOTH |
| Two peace signs | MLP | 15 | HANDS_UP BOTH |
| Two spread palms held widely apart | MLP | 19 | HUG BOTH |
| Two-hand heart / heart2 | MLP | 20 | HEART BOTH |
| Closed fist | MLP | 99 | STOP, return to simulated rest |
| Right-hand wave | GRU | 26 | WAVE RIGHT |

Hold a static gesture still for about one second after the history has warmed up.
Watch the preview for `EVENT: ... (MLP)` and `SIM ACK #...: started`.
Wait for each motion to finish before testing another, and lower both hands out
of view for about one second between gestures to clear the latch. If you send
another event too early, it receives a busy ACK rather than restarting the
motion. A deliberate confirmed release can interrupt an active simulated motion
after the recognizer has re-armed; it is not an emergency stop.

### Raised index confused with mute

The static MLP uses hand landmarks; a one-finger "shh" pose and pointing up
can look nearly identical without face context. In combined simulation mode
only, a confident MLP mute result may become an ID 23 POINT candidate if a
single clearly raised, straight index is isolated from the other fingers
and the hand is clearly separated from one detected frontal face. Keep your
face visible and raise the finger beside it, away from the mouth. If the
face is missing, close, or ambiguous, there is no override. Normal MLP
one/point predictions work as before. The original MLP label and score
remain visible; the contextual candidate uses that score for gating, not
as a calibrated probability of point. The assist still requires the usual
static hold and neutral re-arm. No camera images or face landmarks are
stored; the OpenCV local cascade is used only for ambiguous simulation
frames. Use `--no-point-assist` to disable the check.

All other SDK candidates are still recognized but unavailable for dispatch.
The preview displays `NO SIM MOTION` for unsupported static candidates.
A single spread palm alone does not trigger a static action. Only the trained
wave class can dispatch a dynamic action; the other Zenodo classes are not
mapped. The existing trajectories approximate the SDK actions, not exact
manufacturer motions. STOP clears simulator motion; it is not a hardware
release command. No connection is made to the robot motion SDK.

Optional camera input: `--camera g1-sdk --sdk-iface eno1` (use your verified
interface). This changes the camera only.

## Tests and limitations

```bash
python3 -m unittest test_point_assist test_hybrid_sim_wave test_hybrid_gru10 -v
python3 simulate_hybrid_gru10.py --test
```

Headless physics tests use real G1 MuJoCo joints, balance and dynamics, with
generated confirmed events, not the operator's webcam. All five static
motion trajectories and dynamic wave pass movement, upright-balance and
return-to-rest assertions. Release clears an active simulated command.
Local UDP tests verify allowlists, source separation, freshness, duplicate
and busy rejection, and ACK delivery through the simulator entry point.
The local endpoint is fixed to 127.0.0.1:5018, minimum confidence .80, with
no automatic retry or physical-robot protocol. This is not a physical
robot safety boundary. Live camera-to-viewer testing remains necessary.
