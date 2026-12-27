#!/usr/bin/env python3
"""V2-only MuJoCo receiver, motion admission gate, and headless integration test."""
import math
import sys

from gesture_v2 import SIM_ADDRESS, check_v2

SETTLE_SECONDS = 1.0  # simulation tuning only; NOT a real robot safety parameter


class SimulationGate:
    """Reject overlapping motions and wait for a settling interval; never queue.

    STOP always passes through to the simulator. SALUTE from the same side
    may be refreshed while that salute is active, preserving its hold behavior.
    This is independent from the live sender and cannot control a real robot.
    """
    def __init__(self):
        self.blocked_until = float("-inf")
        self.last_time = None

    def apply(self, robot, message):
        now = float(robot.data.time)
        if not math.isfinite(now):
            raise ValueError("invalid simulation clock")
        if self.last_time is not None and now < self.last_time:
            self.blocked_until = now + SETTLE_SECONDS
        self.last_time = now
        command, side = message["command"], message["hand"]
        if command == "STOP":
            robot.command(**message)
            self.blocked_until = now + SETTLE_SECONDS
            return "STOP: simulation motions cleared"

        active = [motion for motion in robot.motions.values() if motion["end"] > now]
        if active:
            same_salute = (len(active) == 1 and command == "SALUTE"
                           and active[0]["name"] == command and active[0]["side"] == side)
            if not same_salute:
                return "IGNORED: previous motion is active; repeat gesture after settling"
        elif now < self.blocked_until:
            return "IGNORED: settling; repeat gesture when standing"

        robot.command(**message)
        self.blocked_until = max((motion["end"] for motion in robot.motions.values()),
                                 default=now) + SETTLE_SECONDS
        return f"ACCEPTED: {command} {side}"

    def dispatch(self, robot, message):
        print(self.apply(robot, message), flush=True)


def test():
    """Drive the actual 29-DoF model using V2 interpreter events and protocol."""
    from gesture_v2 import InterpreterV2, packet
    from simulate import G1, TIMING

    robot = G1()
    gate = SimulationGate()
    v2 = InterpreterV2()
    frame_time = 0.
    worst = 0.
    accepted = []

    def hand(label, side="Right", x=.5):
        return {"side": side, "label": label, "confidence": .95,
                "wrist_x": x, "wrist_y": .4}

    def step_for(seconds):
        nonlocal worst
        for _ in range(round(seconds / robot.model.opt.timestep)):
            robot.step()
            x, y = robot.data.qpos[4:6]
            worst = max(worst, 2 * math.asin(min(1., math.hypot(x, y))))
            if robot.fallen():
                raise AssertionError(f"V2 robot fell at simulation time {robot.data.time:.2f}")

    def frame(hands):
        nonlocal frame_time
        frame_time += 1 / 30
        for event in v2.update(hands, frame_time):
            msg, reason = check_v2(packet(*event, frame_time), frame_time)
            assert msg is not None, reason
            result = gate.apply(robot, msg)
            if result.startswith(("ACCEPTED", "STOP")):
                accepted.append(msg["command"])
        step_for(1 / 30)

    def hold(hands, n=30):
        for _ in range(n):
            frame(hands)

    def neutral(seconds):
        hold([], round(seconds * 30))

    neutral(2.)
    hold([hand("STOP")])
    assert not accepted, "stationary palm generated a command"
    for i in range(60):
        frame([hand("STOP", x=.5 + .10 * math.sin(4 * math.pi *i/30))])
    assert accepted == ["WAVE"], accepted
    # Try to interrupt the active wave with a point: it must not be admitted.
    hold([hand("POINT")], 20)
    assert accepted == ["WAVE"], accepted
    neutral(TIMING["WAVE"][0] + SETTLE_SECONDS)
    hold([hand("POINT")], 15)
    assert accepted[-1] == "POINT", accepted
    # Fist interrupts the simulated motion, latches and blocks other requests.
    hold([hand("FIST"), hand("PEACE", "Left")], 15)
    assert accepted[-1] == "STOP" and not robot.motions and v2.stop_latched
    hold([hand("POINT")], 15)
    assert accepted[-1] == "STOP"
    neutral(SETTLE_SECONDS + .5)
    hold([hand("PEACE", "Left"), hand("PEACE")])
    assert accepted[-1] == "HANDS_UP" and "CLAP" not in accepted
    neutral(TIMING["HANDS_UP"][0] + SETTLE_SECONDS)
    hold([hand("STOP", "Left", .15), hand("STOP", "Right", .85)])
    assert accepted[-1] == "HUG"
    neutral(TIMING["HUG"][0] + SETTLE_SECONDS)
    hold([hand("PEACE")])
    assert accepted[-1] == "CLAP"
    neutral(TIMING["CLAP"][0] + SETTLE_SECONDS)
    assert worst < .35, f"max tilt {worst:.3f} rad"
    print("V2 accepted sequence:", accepted)
    print(f"V2 headless integration passed; max tilt={worst:.3f} rad, no simulated falls.")


def main():
    if sys.argv[1:] == ["test"]:
        test()
        return
    if sys.argv[1:]:
        sys.exit("Usage: python3 simulate_v2.py [test]")
    from simulate import run
    gate = SimulationGate()
    print(f"V2 SIMULATION ONLY: {SIM_ADDRESS}; legacy and real audit packets rejected.", flush=True)
    try:
        run(address=SIM_ADDRESS, packet_check=check_v2, dispatch=gate.dispatch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
