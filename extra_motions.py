#!/usr/bin/env python3
"""Standalone MuJoCo builder & previewer for CLAP, HANDS_UP, HEART, and HUG.

Usage:
    python extra_motions.py test              # checks IK error, hand gap, max rad/s
    python extra_motions.py view CLAP         # preview one motion (or HANDS_UP, HEART, HUG)
    python extra_motions.py view ALL          # loop through all 4 motions in MuJoCo
"""
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

LEFT_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]
RIGHT_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Matches unitree_sdk2py.g1.arm.g1_arm_action_client.action_map ("arm" RPC service)
REAL_ARM_ACTION_IDS = {
    "STOP": 99,      # "release arm"
    "HANDS_UP": 15,  # "hands up"
    "CLAP": 17,      # "clap"
    "HUG": 19,       # "hug"
    "HEART": 20,     # "heart"
    "POINT": 23,     # "right hand up"
    "WAVE": 26,      # "high wave"
    "LIKE": None,    # no built-in ID -> custom rt/arm_sdk trajectory
    "SALUTE": None,  # no built-in ID -> custom rt/arm_sdk trajectory
}

DURATIONS = {
    "CLAP": 3.2,
    "HANDS_UP": 3.0,
    "HEART": 3.5,
    "HUG": 3.6,
}

MAX_SIM_VEL = 2.4  # matches simulate.py slew-rate limit (rad/s)


def to_real_action(command: str):
    """Translate a simulation command name to the real G1 backend call."""
    cmd = command.upper()
    if cmd not in REAL_ARM_ACTION_IDS:
        raise ValueError(f"Unknown command: {command}")
    action_id = REAL_ARM_ACTION_IDS[cmd]
    return ("arm_action", action_id) if action_id is not None else ("arm_sdk", None)


def find_model_path() -> Path:
    base = Path.home() / "unitree_mujoco/unitree_robots/g1"
    for name in ("scene_29dof.xml", "g1_29dof.xml"):
        p = base / name
        if p.exists():
            return p
    sys.exit(f"Could not find G1 MuJoCo XML under {base}")


def find_body_id(model, candidates):
    for name in candidates:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid != -1:
            return bid, name
    sys.exit(f"None of these bodies exist in model: {candidates}")


def load_arm_rig(model):
    def joint_indices(names):
        jids, qadr, vadr = [], [], []
        for n in names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            if jid == -1:
                sys.exit(f"Missing joint '{n}' (verify 29-DOF G1 model).")
            jids.append(jid)
            qadr.append(int(model.jnt_qposadr[jid]))
            vadr.append(int(model.jnt_dofadr[jid]))
        return jids, np.array(qadr), np.array(vadr)

    l_jids, l_qadr, l_vadr = joint_indices(LEFT_JOINTS)
    r_jids, r_qadr, r_vadr = joint_indices(RIGHT_JOINTS)
    l_hand_id, l_hand_name = find_body_id(
        model, ("left_rubber_hand", "left_hand_palm", "left_wrist_yaw_link")
    )
    r_hand_id, r_hand_name = find_body_id(
        model, ("right_rubber_hand", "right_hand_palm", "right_wrist_yaw_link")
    )
    l_sh_id, _ = find_body_id(model, ("left_shoulder_pitch_link", "left_shoulder_roll_link"))
    r_sh_id, _ = find_body_id(model, ("right_shoulder_pitch_link", "right_shoulder_roll_link"))
    return {
        "l_jids": l_jids, "l_qadr": l_qadr, "l_vadr": l_vadr,
        "r_jids": r_jids, "r_qadr": r_qadr, "r_vadr": r_vadr,
        "l_hand": l_hand_id, "r_hand": r_hand_id,
        "l_hand_name": l_hand_name, "r_hand_name": r_hand_name,
        "l_sh": l_sh_id, "r_sh": r_sh_id,
    }


def reset_standing(model, data):
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


def joint_limits(model, jids, margin=0.05):
    lo, hi = [], []
    for jid in jids:
        if model.jnt_limited[jid]:
            a, b = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            pad = min(margin, 0.1 * (b - a))
            lo.append(a + pad)
            hi.append(b - pad)
        else:
            lo.append(-np.pi)
            hi.append(np.pi)
    return np.array(lo), np.array(hi)


def solve_arm_ik(model, data, q_base, jids, qadr, vadr, hand_id, target_world, q_bias):
    """Damped least-squares 3D position IK with null-space posture shaping."""
    data.qpos[:] = q_base
    lo, hi = joint_limits(model, jids)
    n = len(vadr)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    lam = 0.04
    k_null = 0.12

    for _ in range(160):
        mujoco.mj_forward(model, data)
        err = target_world - data.xpos[hand_id]
        if np.linalg.norm(err) < 0.005:
            break
        mujoco.mj_jacBody(model, data, jacp, jacr, hand_id)
        J = jacp[:, vadr]
        J_pinv = J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(3))
        N = np.eye(n) - J_pinv @ J
        q_cur = data.qpos[qadr]
        dq = J_pinv @ np.clip(err, -0.05, 0.05) + N @ (k_null * (q_bias[:n] - q_cur))
        dq = np.clip(dq, -0.15, 0.15)
        data.qpos[qadr] = np.clip(q_cur + dq, lo, hi)

    mujoco.mj_forward(model, data)
    err_m = float(np.linalg.norm(target_world - data.xpos[hand_id]))
    return data.qpos[qadr].copy(), err_m


def shoulder_frame(data, rig):
    l_sh = data.xpos[rig["l_sh"]].copy()
    r_sh = data.xpos[rig["r_sh"]].copy()
    mid = 0.5 * (l_sh + r_sh)
    up = np.array([0.0, 0.0, 1.0])
    left = l_sh - r_sh
    left[2] = 0.0
    left /= np.linalg.norm(left)
    fwd = np.cross(left, up)
    return mid, fwd, left, up


def solve_all_poses(model, data, rig):
    """Solve symmetric (left, right) arm joint vectors for all 4 new motions."""
    reset_standing(model, data)
    q0 = data.qpos.copy()
    mid, fwd, left, up = shoulder_frame(data, rig)

    def world_pt(f, y, z):
        return mid + f * fwd + y * left + z * up

    # (forward, left_offset, up_offset, left_elbow_flare_bias) in meters/radians
    specs = {
        "CLAP_OPEN":   (0.30, 0.165, -0.04, 0.30),
        "CLAP_CLOSED": (0.30, 0.070, -0.04, 0.25),  # adjust left_offset if palms touch too early/late
        "HANDS_UP":    (0.14, 0.230,  0.29, 0.35),
        "HEART":       (0.13, 0.065,  0.28, 1.05),  # high roll bias bows elbows outward like a heart
        "HUG_OPEN":    (0.22, 0.340,  0.00, 0.55),
        "HUG_WRAP":    (0.31, 0.125,  0.00, 0.45),
    }

    poses, errors = {}, {}
    for name, (f, y, z, roll_bias) in specs.items():
        lb = np.zeros(len(rig["l_jids"]))
        rb = np.zeros(len(rig["r_jids"]))
        lb[1] = +roll_bias   # left_shoulder_roll > 0 swings outward
        rb[1] = -roll_bias   # right_shoulder_roll < 0 swings outward

        ql, el = solve_arm_ik(
            model, data, q0, rig["l_jids"], rig["l_qadr"], rig["l_vadr"],
            rig["l_hand"], world_pt(f, +y, z), lb,
        )
        qr, er = solve_arm_ik(
            model, data, q0, rig["r_jids"], rig["r_qadr"], rig["r_vadr"],
            rig["r_hand"], world_pt(f, -y, z), rb,
        )
        poses[name] = (ql, qr)
        errors[name] = (el, er)

    reset_standing(model, data)
    return q0, poses, errors


def smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 0.5 * (1.0 - np.cos(np.pi * u))


def blend_pair(a, b, s: float):
    return (1.0 - s) * a[0] + s * b[0], (1.0 - s) * a[1] + s * b[1]


def sample_motion(name: str, t: float, poses: dict, neutral):
    """Return (q_left, q_right) at elapsed time t in [0, DURATIONS[name]]."""
    if name == "CLAP":
        if t < 0.5:
            return blend_pair(neutral, poses["CLAP_OPEN"], smoothstep(t / 0.5))
        if t < 2.7:
            u = (t - 0.5) / 2.2
            s = 0.5 * (1.0 - np.cos(2.0 * np.pi * 4.0 * u))  # 4 smooth claps
            return blend_pair(poses["CLAP_OPEN"], poses["CLAP_CLOSED"], s)
        return blend_pair(poses["CLAP_OPEN"], neutral, smoothstep((t - 2.7) / 0.5))

    if name == "HANDS_UP":
        if t < 0.6:
            return blend_pair(neutral, poses["HANDS_UP"], smoothstep(t / 0.6))
        if t < 2.3:
            return poses["HANDS_UP"]
        return blend_pair(poses["HANDS_UP"], neutral, smoothstep((t - 2.3) / 0.7))

    if name == "HEART":
        if t < 0.7:
            return blend_pair(neutral, poses["HEART"], smoothstep(t / 0.7))
        if t < 2.8:
            return poses["HEART"]
        return blend_pair(poses["HEART"], neutral, smoothstep((t - 2.8) / 0.7))

    if name == "HUG":
        if t < 0.6:
            return blend_pair(neutral, poses["HUG_OPEN"], smoothstep(t / 0.6))
        if t < 1.3:
            return blend_pair(poses["HUG_OPEN"], poses["HUG_WRAP"], smoothstep((t - 0.6) / 0.7))
        if t < 2.5:
            return poses["HUG_WRAP"]
        if t < 3.1:
            return blend_pair(poses["HUG_WRAP"], poses["HUG_OPEN"], smoothstep((t - 2.5) / 0.6))
        return blend_pair(poses["HUG_OPEN"], neutral, smoothstep((t - 3.1) / 0.5))

    raise ValueError(f"Unknown motion: {name}")


def run_tests():
    model = mujoco.MjModel.from_xml_path(str(find_model_path()))
    data = mujoco.MjData(model)
    rig = load_arm_rig(model)
    q0, poses, errors = solve_all_poses(model, data, rig)
    neutral = (q0[rig["l_qadr"]].copy(), q0[rig["r_qadr"]].copy())

    print(f"Loaded {find_model_path().name} | hand bodies: {rig['l_hand_name']}, {rig['r_hand_name']}")
    print("\n--- IK Pose Residuals ---")
    for name, (el, er) in errors.items():
        print(f"  {name:<12} err_L={el*100:.2f} cm  err_R={er*100:.2f} cm")

    print("\n--- Trajectory Checks (dt = 0.01 s) ---")
    dt = 0.01
    for name, dur in DURATIONS.items():
        ts = np.arange(0.0, dur + 1e-9, dt)
        min_gap = float("inf")
        max_vel = 0.0
        prev_q = None
        for t in ts:
            ql, qr = sample_motion(name, float(t), poses, neutral)
            cur_q = np.concatenate([ql, qr])
            if prev_q is not None:
                max_vel = max(max_vel, float(np.max(np.abs(cur_q - prev_q)) / dt))
            prev_q = cur_q
            data.qpos[:] = q0
            data.qpos[rig["l_qadr"]] = ql
            data.qpos[rig["r_qadr"]] = qr
            mujoco.mj_forward(model, data)
            gap = float(np.linalg.norm(data.xpos[rig["l_hand"]] - data.xpos[rig["r_hand"]]))
            min_gap = min(min_gap, gap)

        backend, action_id = to_real_action(name)
        vel_flag = "OK" if max_vel <= MAX_SIM_VEL else "TOO FAST"
        print(
            f"  {name:<10} dur={dur:.1f}s  min_hand_gap={min_gap*100:.1f} cm  "
            f"max_vel={max_vel:.2f} rad/s ({vel_flag})  real={backend}:{action_id}"
        )

    print("\n--- Solved Left/Right Arm Vectors (rad) ---")
    for name, (ql, qr) in poses.items():
        print(f"  {name}_L = {np.round(ql, 3).tolist()}")
        print(f"  {name}_R = {np.round(qr, 3).tolist()}")


def run_viewer(choice: str):
    import mujoco.viewer

    choice = choice.upper()
    queue = list(DURATIONS) if choice == "ALL" else [choice]
    if any(m not in DURATIONS for m in queue):
        sys.exit(f"Choice must be ALL or one of {tuple(DURATIONS)}")

    model = mujoco.MjModel.from_xml_path(str(find_model_path()))
    data = mujoco.MjData(model)
    rig = load_arm_rig(model)
    q0, poses, _ = solve_all_poses(model, data, rig)
    neutral = (q0[rig["l_qadr"]].copy(), q0[rig["r_qadr"]].copy())

    idx = 0
    t_start = time.monotonic()
    print(f"Previewing {queue} (close window to quit)...")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            name = queue[idx]
            dur = DURATIONS[name]
            t = time.monotonic() - t_start
            if t > dur + 0.6:
                idx = (idx + 1) % len(queue)
                t_start = time.monotonic()
                print(f"  -> {queue[idx]} (real action ID: {REAL_ARM_ACTION_IDS[queue[idx]]})")
                continue
            ql, qr = sample_motion(name, min(t, dur), poses, neutral)
            data.qpos[:] = q0
            data.qpos[rig["l_qadr"]] = ql
            data.qpos[rig["r_qadr"]] = qr
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1.0 / 60.0)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "test":
        run_tests()
    elif cmd == "view" and len(sys.argv) == 3:
        run_viewer(sys.argv[2])
    else:
        sys.exit(__doc__)
