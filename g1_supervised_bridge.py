#!/usr/bin/env python3
"""Single-action G1 commissioning bridge: POINT RIGHT -> right_hand_up (23).

Default is a rehearsal. --live requires on-site operator approval, an
independent hardware stop, an approved operating posture and a verified FSM.
This is NOT a safety-rated controller or an emergency stop. Once the RPC is
sent, exiting, STOP or network loss cannot be assumed to cancel the action.
"""
import argparse
import select
import socket
import sys
import time

from protocol import ADDRESS, MAX_PACKET, check_audit
from safety_supervisor import Supervisor

ACTION_ID = 23
ACTION_NAME = "right_hand_up"
CONFIRM_SECONDS = 5.0  # commissioning prompt timeout, not a safety limit
MAX_DRAIN = 256


class Approval:
    def __init__(self):
        self.supervisor = Supervisor()
        self.pending = None
        self.used = False

    def tick(self, now):
        self.supervisor.tick(now)
        if self.pending is not None:
            if self.supervisor.state != "ARMED" or now >= self.pending[1]:
                self.pending = None
                return True
        return False

    def reset(self):
        if self.used:
            return False
        self.pending = None
        self.supervisor.reset()
        return True

    def stop(self):
        self.pending = None
        self.supervisor.stop()

    def fault(self, reason):
        self.pending = None
        self.supervisor.fault(reason)

    def ingest(self, data, wall_now, now):
        self.tick(now)
        msg, reason = check_audit(data, wall_now)
        if msg is None:
            if self.supervisor.state == "ARMED":
                self.fault("Rejected packet: " + reason)
            return "REJECT: " + reason
        result, _, number = self.supervisor.handle(msg, now)
        if self.supervisor.state != "ARMED":
            self.pending = None
        elif result in ("wrong session", "duplicate/out-of-order",
                        "heartbeat required"):
            self.fault(result)
        elif msg["kind"] == "gesture":
            # A different gesture invalidates any outstanding operator prompt,
            # including when it was suppressed by the Supervisor cooldown.
            if msg["command"] != "POINT" or msg["hand"] != "RIGHT":
                self.pending = None
            elif result == "candidate" and number == ACTION_ID:
                self.pending = ((msg["session"], msg["seq"]), now + CONFIRM_SECONDS)
                return "POINT RIGHT candidate: action 23. Operator: type execute 23 within 5 s."
        # A latched supervisor still processes valid STOP requests, but
        # ordinary ignored packets must not flood the operator terminal.
        if result == "latched":
            return None
        if msg["kind"] == "heartbeat" and result == "heartbeat":
            return None
        if msg["kind"] == "gesture":
            return f"{msg['command']} {msg['hand']}: {result} [NO MOTION REQUESTED]"
        return result

    def ready(self, now):
        self.tick(now)
        return (not self.used and self.supervisor.state == "ARMED"
                and self.supervisor.fresh(now) and self.pending is not None)

    def consume(self, token, now):
        if not self.ready(now) or self.pending[0] != token:
            return False
        self.used = True
        self.pending = None
        self.supervisor.stop("one action attempt consumed; restart only with approval")
        return True


class LiveBackend:
    def __init__(self, iface, expected_fsm):
        # Only the --live path imports the SDK or opens DDS.
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        ChannelFactoryInitialize(0, iface)
        self.arm = G1ArmActionClient()
        self.arm.SetTimeout(3.0)
        self.arm.Init()
        self.loco = LocoClient()
        self.loco.SetTimeout(3.0)
        self.loco.Init()
        self.expected_fsm = expected_fsm
        code, actions = self.arm.GetActionList()
        if code != 0 or not isinstance(actions, list) or not actions:
            raise RuntimeError("Cannot verify firmware action list")
        if not isinstance(actions[0], list) or not any(
            isinstance(a, dict) and a.get("id") == ACTION_ID
            and a.get("name") == ACTION_NAME for a in actions[0]
        ):
            raise RuntimeError("Firmware action 23/right_hand_up not verified")
        self.verify_state()

    def verify_state(self):
        result = self.loco.GetFsmId()
        if result != (0, self.expected_fsm):
            raise RuntimeError(f"FSM check failed: {result!r}; expected (0, {self.expected_fsm})")

    def execute(self):
        # No retries or automatic release; both can cause additional movement.
        return self.arm.ExecuteAction(ACTION_ID)


class RehearsalBackend:
    def verify_state(self):
        pass

    def execute(self):
        print("[REHEARSAL] Would request action 23. No motion.", flush=True)
        return None


def execute_if_approved(approval, backend, drain, clock=time.monotonic):
    """Return (attempted, result); recheck after read-only FSM RPC and queue drain."""
    if not approval.ready(clock()):
        print("EXECUTE denied: no fresh armed candidate.", flush=True)
        return False, None
    token = approval.pending[0]
    try:
        backend.verify_state()
    except Exception as exc:
        approval.fault("FSM check failed: " + str(exc))
        print("EXECUTE denied:", exc, flush=True)
        return False, None
    drain()
    if not approval.consume(token, clock()):
        print("EXECUTE denied: candidate changed, expired, STOP or heartbeat fault.", flush=True)
        return False, None
    # From this point any error or Ctrl+C has an uncertain physical outcome.
    # The enclosing loop exits; never retry automatically.
    return True, backend.execute()


def listen(backend, live):
    approval = Approval()
    supervisor = approval.supervisor
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(ADDRESS)
        sock.setblocking(False)
        print(f"[{'LIVE ONE ACTION' if live else 'REHEARSAL'}] {ADDRESS}", flush=True)
        print("Commands: arm, execute 23, stop, reset, status, quit", flush=True)
        print("STOP latches software only; it cannot cancel an accepted robot action.", flush=True)

        def status():
            now = time.monotonic()
            approval.tick(now)
            print(f"[{supervisor.state}] {supervisor.reason}; "
                  f"heartbeat={'fresh' if supervisor.fresh(now) else 'missing/stale'}; "
                  f"candidate={'pending' if approval.pending else 'none'}", flush=True)

        def drain():
            # Process available packets before keyboard approval. Bursts beyond
            # the bound fault rather than delaying approval indefinitely.
            for _ in range(MAX_DRAIN):
                try:
                    data, _ = sock.recvfrom(MAX_PACKET + 1)
                except BlockingIOError:
                    return
                before = (supervisor.state, supervisor.session)
                message = approval.ingest(data, time.time(), time.monotonic())
                if message:
                    print(message, flush=True)
                if before != (supervisor.state, supervisor.session):
                    status()
            approval.fault("UDP backlog exceeded")
            status()

        while True:
            previous = supervisor.state
            expired = approval.tick(time.monotonic())
            if expired or previous != supervisor.state:
                status()
            ready, _, _ = select.select([sock, sys.stdin], [], [], 0.05)
            if sock in ready or sys.stdin in ready:
                drain()
            if sys.stdin not in ready:
                continue
            line = sys.stdin.readline()
            if not line or line.strip().lower() == "quit":
                return 0
            command = line.strip().lower()
            if command == "arm":
                if supervisor.arm(time.monotonic()):
                    supervisor.reason = "manual arm; explicit execute 23 still required"
                else:
                    print("ARM denied: already armed, or reset required / heartbeat missing.", flush=True)
            elif command == "stop":
                approval.stop()
            elif command == "reset":
                approval.reset()
            elif command == "execute 23":
                attempted, result = execute_if_approved(approval, backend, drain)
                if attempted:
                    if live:
                        print(f"SDK return code: {result}; observe physical outcome with operator.", flush=True)
                        print("Exiting after one attempt. Use the operator's approved recovery/stop procedure.", flush=True)
                    return 0 if not live or result == 0 else 1
            elif command not in ("status", ""):
                print("Commands: arm, execute 23, stop, reset, status, quit", flush=True)
            status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="One physical action after local approval; default rehearsal")
    parser.add_argument("--iface", help="Confirmed robot Ethernet interface")
    parser.add_argument("--expected-fsm", type=int, help="Operator-approved FSM ID for this action (not inferred)")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("A local interactive operator terminal is required.")
    if args.live and (not args.iface or args.expected_fsm is None):
        parser.error("--live requires --iface and --expected-fsm")
    try:
        if args.live:
            print("LIVE: clear area, approved support/operating mode and independent stop required.")
            print("The operator must remain present. No automatic cancellation after sending.")
            if input("Type OPERATOR APPROVED to continue: ").strip() != "OPERATOR APPROVED":
                print("Cancelled; no motion requested.")
                return 1
            backend = LiveBackend(args.iface, args.expected_fsm)
        else:
            backend = RehearsalBackend()
        return listen(backend, args.live)
    except KeyboardInterrupt:
        print("\nExited. If a live request was sent, physical motion may continue; use the operator stop procedure.")
        return 130
    except Exception as exc:
        print(f"Bridge stopped: {exc}. If a live request was sent, outcome is uncertain. Do not retry blindly.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
