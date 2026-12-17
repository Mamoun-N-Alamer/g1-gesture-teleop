# G1 Gesture Teleoperation

Control a simulated 29-DoF Unitree G1 in MuJoCo with one or two hands in front of a webcam.

> **Simulation only.** Do not run this code against a real robot.

## Gestures

| You show | Command | The G1 |
| --- | --- | --- |
| Open palm, fingers spread, held still | `STOP` | Drops the current motion and eases back to standing |
| Index finger | `POINT` | Raises that arm forward, then lowers it |
| Side-to-side wave | `WAVE` | Waves with that arm |
| Thumbs-up | `LIKE` | Dances for 5 s |
| Flat hand, fingers together, at your brow | `SALUTE` | Salutes for as long as you do |
| V sign | `PEACE` | Raises that arm, other hand on hip |
| V sign with both hands | `DOUBLE_PEACE` | Raises both arms |

## Setup

Ubuntu 22.04, Python 3.10, a webcam, and:

```bash
sudo apt install -y git curl python3-venv
git clone https://github.com/Mamoun-N-Alamer/g1-gesture-teleop.git
cd g1-gesture-teleop
bash scripts/setup.sh
```

## Train the classifier

Skip this if the repository already contains `static_gestures.joblib`.

Record each of the six labels at least twice, changing distance, angle or lighting between recordings:

```bash
source .venv/bin/activate
for round in 1 2; do
  for label in STOP POINT LIKE SALUTE PEACE OTHER; do
    read -p "Round $round, $label: press Enter "
    python gestures.py collect $label
  done
done
python gestures.py train
```

Each recording takes 150 frames in five guided stages. `OTHER` teaches the classifier when to do nothing, so vary it a lot. Check your results with `python gestures.py run`, which sends nothing.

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

To see the commands without the robot, run `python commands.py receive` in terminal 1.

## How it works

```
webcam -> gestures.py -> commands.py --UDP 127.0.0.1:5005--> simulate.py
```

| File | Job |
| --- | --- |
| `gestures.py` | MediaPipe finds 21 points per hand. They become 63 numbers that ignore position, size and left or right. A random forest labels them. |
| `wave_detector.py` | Detects waving from the wrist's sideways movement. |
| `commands.py` | Needs several frames before sending, tolerates one bad frame, combines two hands, and rejects stale or weak packets. |
| `simulate.py` | 500 Hz physics. Ankle and hip feedback keeps the centre of mass over the feet. Joint targets move at most 2.4 rad/s and torques are clamped. |

The classifier's validation score holds out whole recordings, but it only describes the people and lighting you recorded.

## Tests

```bash
python gestures.py test    # feature math
python commands.py test    # filtering and packet rules
python simulate.py test    # every motion, headless, without falling
```

They do not test the camera or how well your classifier recognises you.

## Limitations

- `STOP` is **not** an emergency stop. It depends on the camera and classifier, and it moves the robot.
- A hand that is moving sideways does not trigger `STOP`, so hold your palm still.
- The simulator's balance reads the exact centre of mass, which a real robot does not provide.
- UDP is unauthenticated and set to `127.0.0.1`, so both programs run on one computer.
- There is no heartbeat: the robot side cannot tell silence from a crashed sender.

## Before any work on a real G1

This needs a separate, supervised control program that is not in this repository.

- Leave balance to Unitree's own controller.
- The `rt/arm_sdk` channel covers arms and waist, not legs, so the dance cannot go through it as written.
- Add a heartbeat and a watchdog that releases the arms.
- Test on a gantry with someone holding the remote, and check your robot's joint count and firmware.
