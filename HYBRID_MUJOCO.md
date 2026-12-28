# Test the learned GRU wave in MuJoCo (simulation only)

The expanded model `zenodo_wave_gru10.npz` has a genuine operator-recorded
wave class. The operator reports good recognition of a right-hand wave,
but not a left-hand wave. The present simulator test uses the right-hand
wave; it does not infer left-hand support or alter any trained model.

The original static MLP is still displayed. In this explicit mode **only**
a confirmed GRU `wave` event can send a message. Other GRU classes, all
static actions, and all unverified native Zenodo IDs are excluded from
dispatch and cannot latch the wave gate. Preview and guided audit modes
remain non-dispatching. The hardware bridge and original simulation
protocols are unchanged.

## Start the simulation first

Terminal 1 (existing MuJoCo environment):

```bash
cd ~/g1-gesture-teleop
git switch experiment/gru-dynamic-10fps
git pull --ff-only
source .venv/bin/activate
python3 simulate_hybrid_gru10.py
```

Expected:

```text
MuJoCo hybrid wave-only listener 127.0.0.1:5018 | NO ROBOT SDK
Allowed: learned GRU wave -> simulated WAVE RIGHT (SDK ID 26)
```

The normal simulator expects the existing scene at
`~/unitree_mujoco/unitree_robots/g1/scene_29dof.xml`. If yours is elsewhere,
specify `--scene /absolute/path/to/scene_29dof.xml`. If the environment lacks
MuJoCo, use the existing simulator environment that ran `simulate.py`.
Headless test without viewer: `python3 simulate_hybrid_gru10.py --test`.

## Start the camera in a different terminal

Terminal 2 (existing HaGRID/GRU camera environment):

```bash
cd ~/g1-gesture-teleop
source .venv/bin/activate
python3 hybrid_gru10.py \
  --model dataset_experiments/gru10/zenodo_wave_gru10.npz \
  --sim-wave
```

Optional input-only G1 camera settings: `--camera g1-sdk --sdk-iface eno1`.
No physical motion SDK calls occur even with that camera option.

Wave your right hand naturally. Wait for the motion to end, return to a
neutral pose or lower your hand for at least 0.6 seconds, then wave again.
The recognizer sends one event per confirmed gesture, never continuously.

Expected terminal 2:

```text
EVENT: HIGH WAVE ID 26 (GRU)
SIM wave sent #1; awaiting ACK
SIM ACK #1: started
```

Expected terminal 1:

```text
SIM WAVE RIGHT #1: started (93%)
```

The percentage varies with the classifier. The simulator ACK means a
right-arm WAVE motion was installed, not that a physical SDK preset ran.
The existing MuJoCo approximate right-arm WAVE trajectory lasts 3.4 s;
this is not a verified trajectory of the manufacturer preset. A stationary
palm should never dispatch a wave. If no ACK, confirm Terminal 1 is
running and its viewer is open. A busy ACK means the preceding simulated
sequence is still active; it is not restarted. Return to neutral and try
again after the motion completes. Press q to exit the camera and close
the simulator viewer or Ctrl+C in Terminal 1.

## Tests and limitations

```bash
python3 -m unittest test_hybrid_sim_wave test_hybrid_gru10 -v
python3 simulate_hybrid_gru10.py --test
```

The dedicated UDP endpoint is fixed to 127.0.0.1:5018 and uses an independent,
wave-only packet format with a monotonic freshness check, minimum .80
confidence, sequence replay rejection and ACKs; no address override, no
automatic retry and no SDK imports. It is not shared with the physical
bridge or other simulator listeners. It is not a safety/security boundary
for a physical robot.

In our execution environment a headless test routed a valid test event
through the real G1 MuJoCo controller and physics: right shoulder pitch
travel about 1.415 rad, peak torso tilt 0.034 rad, return to rest and no fall.
Duplicate and busy events were rejected. Separate tests verify packet
rejection and real local UDP acknowledgements. These are simulation and
software tests, not tests of the operator's actual webcam or GRU weights.
Live camera-to-viewer testing runs on the operator's computer.
