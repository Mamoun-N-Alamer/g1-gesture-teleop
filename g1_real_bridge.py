#!/usr/bin/env python3
"""UDP bridge from g1-gesture-teleop commands to a real Unitree G1.

Dry-run (safe, no SDK or robot needed):
    python g1_real_bridge.py

Self-test (no sockets or camera):
    python g1_real_bridge.py --test

Live hardware (requires unitree_sdk2py and robot Ethernet interface):
    python g1_real_bridge.py --live --iface eth0
"""
import argparse
import socket
import sys
import time

from commands import ADDRESS, check

# Built-in G1ArmActionClient action IDs
RPC_ACTIONS = {
    "STOP": (99, "release arm"),
    "HANDS_UP": (15, "hands up"),
    "CLAP": (17, "clap"),
    "HUG": (19, "hug"),
    "HEART": (20, "heart"),
    "POINT": (23, "right hand up"),
    "WAVE": (26, "high wave"),
}
SDK_ACTIONS = ("LIKE", "SALUTE")  # handled via rt/arm_sdk, not built-in RPC


class DryRunBackend:
    """Logs what would be sent to the real G1 without touching hardware."""

    def execute_rpc(self, action_id, label, command, hand):
        extra = " [note: built-in ID is right-arm]" if command == "POINT" and hand == "LEFT" else ""
        print(f"  [DRY-RUN RPC] id={action_id} ({label}) <- {command} {hand}{extra}", flush=True)

    def handle_sdk(self, command, hand, hand_y):
        print(f"  [DRY-RUN rt/arm_sdk] {command} {hand} hand_y={hand_y:.2f} (not yet wired)", flush=True)

    def release(self):
        print("  [DRY-RUN RPC] id=99 (release arm) on shutdown", flush=True)


class UnitreeArmBackend:
    """Dispatches RPC actions via unitree_sdk2py's G1ArmActionClient.

    Verify import paths, action IDs, and ExecuteAction behavior against the
    unitree_sdk2py version installed on your robot control PC before live use.
    """

    def __init__(self, iface, timeout=10.0):
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize
            from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
        except ImportError as error:
            sys.exit(f"unitree_sdk2py is required for --live mode ({error}).")

        ChannelFactoryInitialize(0, iface)
        self.client = G1ArmActionClient()
        self.client.SetTimeout(timeout)
        self.client.Init()
        print(f"Connected G1ArmActionClient on interface '{iface}'", flush=True)

    def execute_rpc(self, action_id, label, command, hand):
        if command == "POINT" and hand == "LEFT":
            print("  [WARN] POINT LEFT mapped to right-arm RPC id=23", flush=True)
        code = self.client.ExecuteAction(action_id)
        print(f"  [LIVE RPC] id={action_id} ({label}) <- {command} {hand} (rc={code})", flush=True)

    def handle_sdk(self, command, hand, hand_y):
        # Intentionally blocked until rt/arm_sdk weight ramping is implemented & tested.
        print(f"  [SKIP rt/arm_sdk] {command} {hand} hand_y={hand_y:.2f} (stubbed)", flush=True)

    def release(self):
        try:
            code = self.client.ExecuteAction(99)
            print(f"  [LIVE RPC] id=99 (release arm) on shutdown (rc={code})", flush=True)
        except Exception as error:
            print(f"  [WARN] release arm failed on shutdown: {error}", flush=True)


class Bridge:
    """Applies STOP preemption and per-action cooldown before calling a backend."""

    def __init__(self, backend, cooldown=1.5):
        self.backend = backend
        self.cooldown = cooldown
        self.last_rpc_at = float("-inf")
        self.last_like_at = float("-inf")

    def handle(self, command, hand, hand_y, now):
        if command == "STOP":
            action_id, label = RPC_ACTIONS["STOP"]
            self.backend.execute_rpc(action_id, label, command, hand)
            self.last_rpc_at = float("-inf")  # allow an immediate command after STOP
            return ("rpc", action_id)

        if command in RPC_ACTIONS:
            if now - self.last_rpc_at < self.cooldown:
                return ("cooldown", None)
            action_id, label = RPC_ACTIONS[command]
            self.backend.execute_rpc(action_id, label, command, hand)
            self.last_rpc_at = now
            return ("rpc", action_id)

        if command in SDK_ACTIONS:
            # SALUTE streams continuously while held; LIKE is one-shot.
            if command == "LIKE" and now - self.last_like_at < self.cooldown:
                return ("cooldown", None)
            self.backend.handle_sdk(command, hand, hand_y)
            if command == "LIKE":
                self.last_like_at = now
            return ("sdk", command)

        print(f"  [SKIP] unmapped command: {command} {hand}", flush=True)
        return ("skip", None)


def run_tests():
    calls = []

    class FakeBackend:
        def execute_rpc(self, action_id, label, command, hand):
            calls.append(("rpc", action_id, command))

        def handle_sdk(self, command, hand, hand_y):
            calls.append(("sdk", command, hand_y))

        def release(self):
            calls.append(("release", 99, "STOP"))

    b = Bridge(FakeBackend(), cooldown=1.5)
    assert b.handle("CLAP", "BOTH", 0.5, 1.0) == ("rpc", 17)
    assert b.handle("HUG", "BOTH", 0.5, 1.4) == ("cooldown", None)     # blocked by cooldown
    assert b.handle("STOP", "RIGHT", 0.4, 1.5) == ("rpc", 99)           # STOP preempts always
    assert b.handle("HEART", "BOTH", 0.5, 1.6) == ("rpc", 20)           # immediate after STOP
    assert b.handle("HANDS_UP", "BOTH", 0.5, 4.0) == ("rpc", 15)
    assert b.handle("POINT", "RIGHT", 0.4, 6.0) == ("rpc", 23)
    assert b.handle("WAVE", "RIGHT", 0.4, 8.0) == ("rpc", 26)
    assert b.handle("SALUTE", "RIGHT", 0.3, 8.1) == ("sdk", "SALUTE")
    assert b.handle("SALUTE", "RIGHT", 0.25, 8.35) == ("sdk", "SALUTE") # streaming allowed
    assert b.handle("LIKE", "LEFT", 0.5, 8.4) == ("sdk", "LIKE")
    assert b.handle("LIKE", "LEFT", 0.5, 8.8) == ("cooldown", None)
    assert b.handle("DOUBLE_PEACE", "BOTH", 0.5, 9.0) == ("skip", None)
    assert len([c for c in calls if c[0] == "rpc"]) == 6
    print("ok")


def main():
    parser = argparse.ArgumentParser(description="Unitree G1 UDP-to-hardware bridge")
    parser.add_argument("--live", action="store_true", help="Send real RPC commands to the G1")
    parser.add_argument("--iface", default="eth0", help="Network interface connected to the G1")
    parser.add_argument("--cooldown", type=float, default=1.5, help="Min seconds between RPC actions")
    parser.add_argument("--test", action="store_true", help="Run unit tests and exit")
    args = parser.parse_args()

    if args.test:
        run_tests()
        return

    backend = UnitreeArmBackend(args.iface) if args.live else DryRunBackend()
    bridge = Bridge(backend, cooldown=args.cooldown)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(ADDRESS)
    except OSError as error:
        sys.exit(f"Port {ADDRESS[1]} is busy ({error}). Close simulate.py or other receivers first.")
    sock.settimeout(0.2)

    mode = "LIVE" if args.live else "DRY-RUN"
    print(f"[{mode}] Listening on {ADDRESS} (Ctrl+C to release arm and quit)", flush=True)
    try:
        while True:
            try:
                data = sock.recv(1024)
            except socket.timeout:
                continue
            msg, reason = check(data, time.time())
            if not msg:
                print("rejected:", reason, flush=True)
                continue
            bridge.handle(msg["command"], msg["hand"], msg["hand_y"], time.monotonic())
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        backend.release()
        sock.close()


if __name__ == "__main__":
    main()
