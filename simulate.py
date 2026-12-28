#!/usr/bin/env python3
"""The Unitree G1 (29 DoF) in MuJoCo obeys gesture commands. SIMULATION ONLY.

python simulate.py          (run 'python commands.py send' in another terminal)
python simulate.py test     (runs every motion headless and checks it stays up)
"""
import math
import socket
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import extra_motions
from protocol import ADDRESS, check

SCENE = Path.home() / "unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
SLEW = 2.4  # rad/s, fastest a joint target may move
EXTRA_MOTIONS = extra_motions.DURATIONS

# Joint names below drop the "_joint" suffix.
STAND = {
    "left_hip_pitch": -0.30, "right_hip_pitch": -0.30,
    "left_knee": 0.60, "right_knee": 0.60,
    "left_ankle_pitch": -0.30, "right_ankle_pitch": -0.30,
    "left_shoulder_roll": 0.22, "right_shoulder_roll": -0.22,
    "left_elbow": 1.0, "right_elbow": 1.0,
}
# Right arm poses, solved offline with inverse kinematics.
SALUTE = {"shoulder_pitch": -0.53, "shoulder_roll": -1.24, "shoulder_yaw": -0.67,
          "elbow": -0.58, "wrist_roll": 0.64, "wrist_pitch": -0.44, "wrist_yaw": 0.66}  # brow
HIP = {"shoulder_pitch": 0.55, "shoulder_roll": -0.68, "shoulder_yaw": -0.15,
       "elbow": 0.21, "wrist_roll": -0.78, "wrist_pitch": -1.53, "wrist_yaw": 0.81}
MIRRORED = ("roll", "yaw")  # these change sign on the left arm

# name: (seconds, seconds to blend in and out)
TIMING = {
    "POINT": (4.6, 0.8),
    "WAVE": (3.4, 0.45),
    "LIKE": (5.0, 0.5),
    "PEACE": (3.2, 0.6),
    "DOUBLE_PEACE": (3.2, 0.6),
    "SALUTE": (1.2, 0.35),
    **{name: (dur, 0.0) for name, dur in EXTRA_MOTIONS.items()},  # self-ramped
}
ARM_MOTIONS = ("POINT", "WAVE")  # one arm each; the rest use the whole body


def arm(side, **angles):
    """arm("LEFT", elbow=1.0) -> {"left_elbow": 1.0}"""
    return {f"{side.lower()}_{joint}": value for joint, value in angles.items()}


def mirror(angles, side):
    """Right-arm angles, adapted to the given side."""
    return {j: -v if side == "LEFT" and j.endswith(MIRRORED) else v for j, v in angles.items()}


def pose(name, side, t, hand_y):
    """Joint angles a motion wants, t seconds after it started."""
    sign = 1.0 if side == "LEFT" else -1.0
    other = "RIGHT" if side == "LEFT" else "LEFT"

    if name == "POINT":
        return arm(side, shoulder_pitch=-1.15, elbow=1.2)
    if name == "WAVE":
        swing = 0.35 * math.sin(2 * math.pi * 1.8 * t)
        return arm(side, shoulder_pitch=-1.35, shoulder_roll=sign * 0.35 + swing, elbow=0.0)
    if name == "SALUTE":
        angles = mirror(SALUTE, side)
        # a higher hand in the camera (smaller hand_y) raises the arm a little
        angles["shoulder_pitch"] += max(-0.12, min(0.12, (hand_y - 0.35) * 0.45))
        return arm(side, **angles)
    if name == "PEACE":
        return {
            **arm(side, shoulder_pitch=-2.40, shoulder_roll=sign * 0.35, elbow=0.6),
            **arm(other, **mirror(HIP, other)),
            "waist_yaw": sign * 0.22,
        }
    if name == "DOUBLE_PEACE":
        return {**arm("LEFT", shoulder_pitch=-2.38, shoulder_roll=0.42, elbow=0.6),
                **arm("RIGHT", shoulder_pitch=-2.38, shoulder_roll=-0.42, elbow=0.6)}

    # LIKE: the dance
    beat = 2 * math.pi * 1.2 * t
    bounce, sway = 0.5 - 0.5 * math.cos(2 * beat), math.sin(beat)
    angles = {"waist_yaw": 0.20 * sway, "waist_roll": -0.06 * sway}
    for leg in ("left", "right"):
        angles[f"{leg}_hip_pitch"] = -0.30 - 0.11 * bounce
        angles[f"{leg}_knee"] = 0.60 + 0.22 * bounce
        angles[f"{leg}_ankle_pitch"] = -0.30 - 0.11 * bounce
        angles[f"{leg}_hip_roll"] = 0.04 * sway
        angles[f"{leg}_ankle_roll"] = -0.04 * sway
    angles.update(arm("LEFT", shoulder_pitch=-0.95 - 0.35 * sway, shoulder_roll=0.38,
                      elbow=0.80 + 0.25 * bounce))
    angles.update(arm("RIGHT", shoulder_pitch=-0.95 + 0.35 * sway, shoulder_roll=-0.38,
                      elbow=0.80 + 0.25 * bounce))
    return angles


class G1:
    def __init__(self):
        if not SCENE.exists():
            sys.exit(f"Missing {SCENE}. Run scripts/setup.sh.")
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        m = self.model

        joints = m.actuator_trnid[:, 0]
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)[:-len("_joint")]
                      for j in joints]
        self.index = {name: i for i, name in enumerate(self.names)}
        self.qadr, self.vadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.low, self.high = m.actuator_ctrlrange.T  # torque limits

        def gains(name):
            if any(k in name for k in ("shoulder", "elbow", "wrist")):
                return (40.0, 1.0) if "wrist" not in name else (20.0, 0.5)
            if "ankle" in name:
                return 80.0, 5.0
            return (200.0, 8.0) if "knee" in name else (150.0, 5.0)

        self.kp, self.kd = np.array([gains(n) for n in self.names]).T
        # gravity compensation for everything above the legs
        self.upper = np.array([not any(k in n for k in ("hip", "knee", "ankle"))
                               for n in self.names])
        self.stand = np.array([STAND.get(n, 0.0) for n in self.names])

        # Pre-solve CLAP, HANDS_UP, HEART, and HUG on a scratch MjData.
        rig = extra_motions.load_arm_rig(m)
        _, self.extra_poses, _ = extra_motions.solve_all_poses(m, mujoco.MjData(m), rig)
        self.extra_left_idx = np.array(
            [self.index[n[:-len("_joint")]] for n in extra_motions.LEFT_JOINTS]
        )
        self.extra_right_idx = np.array(
            [self.index[n[:-len("_joint")]] for n in extra_motions.RIGHT_JOINTS]
        )
        self.extra_neutral = (
            self.stand[self.extra_left_idx].copy(),
            self.stand[self.extra_right_idx].copy(),
        )

        def joint(name):
            return self.index[name]

        self.hip_pitch = [joint("left_hip_pitch"), joint("right_hip_pitch")]
        self.hip_roll = [joint("left_hip_roll"), joint("right_hip_roll")]
        self.ankle_pitch = [joint("left_ankle_pitch"), joint("right_ankle_pitch")]
        self.ankle_roll = [joint("left_ankle_roll"), joint("right_ankle_roll")]
        feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link")
                for s in ("left", "right")]
        self.soles = [g for g in range(m.ngeom)
                      if m.geom_bodyid[g] in feet and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.stand
        mujoco.mj_forward(self.model, self.data)
        lowest = min(self.data.geom_xpos[g][2] - self.model.geom_size[g][0] for g in self.soles)
        self.data.qpos[2] -= lowest  # put the soles on the floor
        mujoco.mj_forward(self.model, self.data)
        self.ref = self.stand.copy()  # rate-limited joint targets
        self.motions = {}             # "LEFT" / "RIGHT" / "BODY" -> motion
        self.previous_error = None

    def command(self, command, hand="RIGHT", hand_y=0.35):
        now = self.data.time
        self.motions = {k: v for k, v in self.motions.items() if now < v["end"]}
        if command == "STOP":  # drop everything; the slew limit eases back to standing
            self.motions.clear()
            return
        side = "BOTH" if command in EXTRA_MOTIONS else ("LEFT" if hand == "LEFT" else "RIGHT")
        duration, ramp = TIMING[command]
        motion = {"name": command, "side": side, "hand_y": hand_y,
                  "start": now, "end": now + duration, "ramp": ramp}
        if command in ARM_MOTIONS:
            current = self.motions.get(side)
            if "BODY" not in self.motions and not (current and current["name"] == command):
                self.motions[side] = motion
            return
        current = self.motions.get("BODY")
        if current and current["name"] == command and current["side"] == side:
            if command == "SALUTE":  # still saluting: keep holding
                current["end"], current["hand_y"] = motion["end"], hand_y
            return
        self.motions = {"BODY": motion}

    def target(self):
        """Standing pose blended with whatever motions are active."""
        now = self.data.time
        target = self.stand.copy()
        for motion in self.motions.values():
            name = motion["name"]
            elapsed = now - motion["start"]
            if name in EXTRA_MOTIONS:
                t_clamped = min(max(0.0, elapsed), EXTRA_MOTIONS[name])
                ql, qr = extra_motions.sample_motion(
                    name, t_clamped, self.extra_poses, self.extra_neutral
                )
                target[self.extra_left_idx] = ql
                target[self.extra_right_idx] = qr
                continue
            edge = min(elapsed, motion["end"] - now) / motion["ramp"]
            weight = 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, edge)))
            angles = pose(name, motion["side"], elapsed, motion["hand_y"])
            for joint_name, angle in angles.items():
                i = self.index[joint_name]
                target[i] += weight * (angle - self.stand[i])
        return target

    def balance(self):
        """Ankle and hip corrections that keep the centre of mass over the feet."""
        d, dt = self.data, self.model.opt.timestep
        w, x, y, z = d.qpos[3:7]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        offset = d.subtree_com[1][:2] - d.geom_xpos[self.soles][:, :2].mean(axis=0)
        cos, sin = math.cos(yaw), math.sin(yaw)
        error = np.array([cos * offset[0] + sin * offset[1],    # forward
                          -sin * offset[0] + cos * offset[1]])  # left
        if self.previous_error is None:
            self.previous_error = error
        speed = (error - self.previous_error) / dt
        self.previous_error = error
        wx, wy = d.qvel[3], d.qvel[4]

        def clamp(value):
            return max(-0.35, min(0.35, value))

        return (
            (self.ankle_pitch, clamp(2.0 * error[0] + 0.35 * speed[0] + 0.55 * pitch + 0.08 * wy)),
            (self.hip_pitch, clamp(0.8 * error[0] + 0.15 * speed[0] + 0.65 * pitch + 0.10 * wy)),
            (self.ankle_roll, clamp(2.0 * error[1] + 0.35 * speed[1] - 0.35 * roll - 0.06 * wx)),
            (self.hip_roll, clamp(0.7 * error[1] + 0.15 * speed[1] - 0.85 * roll - 0.12 * wx)),
        )

    def step(self):
        d, dt = self.data, self.model.opt.timestep
        self.ref += np.clip(self.target() - self.ref, -SLEW * dt, SLEW * dt)
        goal = self.ref.copy()
        for joints, correction in self.balance():
            goal[joints] += correction
        torque = self.kp * (goal - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
        torque += np.where(self.upper, d.qfrc_bias[self.vadr], 0.0)
        d.ctrl[:] = np.clip(torque, self.low, self.high)
        mujoco.mj_step(self.model, d)

    def fallen(self):
        return self.data.qpos[2] < 0.45


def run(address=ADDRESS, packet_check=check, dispatch=None, packet_handler=None):
    """Launch the simulator; optional packet_handler owns raw UDP dispatch and replies."""
    robot = G1()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(address)
    except OSError as error:
        sys.exit(f"Port {address[1]} is busy ({error}). Close other receivers or simulators.")
    sock.setblocking(False)
    dt = robot.model.opt.timestep
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        last, behind = time.perf_counter(), 0.0
        while viewer.is_running():
            now = time.perf_counter()
            behind += min(now - last, 0.05)
            last = now
            while True:  # handle every packet waiting
                try:
                    if packet_handler is None:
                        data = sock.recv(1024)
                    else:
                        data, peer = sock.recvfrom(4097)
                except BlockingIOError:
                    break
                if packet_handler is not None:
                    packet_handler(robot, sock, peer, data)
                    continue
                message, reason = packet_check(data, time.time())
                if message:
                    print(message["command"], message["hand"], flush=True)
                    if dispatch is None:
                        robot.command(**message)
                    else:
                        dispatch(robot, message)
                else:
                    print("rejected:", reason, flush=True)
            while behind >= dt:
                robot.step()
                behind -= dt
            if robot.fallen():
                print("Fell over, standing up again", flush=True)
                robot.reset()
            viewer.sync()
            time.sleep(1 / 120)


def test():
    robot = G1()

    def advance(seconds, message=None, every=0.25):
        """Step the simulation, optionally repeating a command. Returns the worst tilt."""
        worst, steps = 0.0, int(seconds / robot.model.opt.timestep)
        interval = int(every / robot.model.opt.timestep)
        for i in range(steps):
            if message and i % interval == 0:
                robot.command(*message)
            robot.step()
            x, y = robot.data.qpos[4:6]
            worst = max(worst, 2 * math.asin(min(1.0, math.hypot(x, y))))
            assert not robot.fallen(), f"fell at t={robot.data.time:.2f}"
        return worst

    def at(name):
        return robot.data.qpos[robot.qadr[robot.index[name]]]

    assert advance(3.0) < 0.15
    for command in ("POINT", "WAVE", "LIKE", "PEACE", "DOUBLE_PEACE"):
        for side in ("LEFT", "RIGHT"):
            robot.command(command, side)
            tilt = advance(TIMING[command][0] + 1.0)
            assert tilt < 0.35, f"{command} {side} tilted {tilt:.2f} rad"
    for command in EXTRA_MOTIONS:
        robot.command(command, "BOTH")
        tilt = advance(TIMING[command][0] + 1.0)
        print(f"  {command:<12} max_tilt={tilt:.3f} rad")
        assert tilt < 0.35, f"{command} tilted {tilt:.2f} rad"
    for side in ("left", "right"):
        advance(2.0, ("SALUTE", side.upper(), 0.35))
        assert abs(at(f"{side}_elbow") - SALUTE["elbow"]) < 0.15
        advance(2.0)
        assert abs(at(f"{side}_elbow") - STAND[f"{side}_elbow"]) < 0.15
    for command in ("LIKE", "DOUBLE_PEACE", "PEACE", *EXTRA_MOTIONS):  # STOP in the middle
        robot.command(command)
        advance(1.3)
        robot.command("STOP")
        advance(2.0)
        assert np.abs(robot.data.qpos[robot.qadr] - robot.stand).max() < 0.25
    for command in (
        "WAVE", "CLAP", "LIKE", "HANDS_UP", "SALUTE",
        "HEART", "DOUBLE_PEACE", "HUG", "POINT", "PEACE",
    ):
        robot.command(command)  # interrupting each other
        advance(0.7)
    advance(4.0)
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif sys.argv[1:]:
        sys.exit(__doc__)
    else:
        try:
            run()
        except KeyboardInterrupt:
            pass
