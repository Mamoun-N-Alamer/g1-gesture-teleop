#!/usr/bin/env python3
"""Non-actuating G1 commissioning receiver.

Start: python g1_real_bridge.py
Sender: python commands.py audit --camera webcam
        python commands.py audit --camera g1 --host <PC2 IP>
Local operator commands: arm, stop, reset, status, quit.

Live motion is deliberately disabled until hardware commissioning and
a separately validated safety system are completed.
"""
import argparse
import select
import socket
import sys
import time

from protocol import ADDRESS, check_audit, MAX_PACKET
from safety_supervisor import Supervisor


def status(supervisor, now):
    print(f"[{supervisor.state}] {supervisor.reason}; "
          f"heartbeat={'fresh' if supervisor.fresh(now) else 'missing/stale'}", flush=True)


def operator_command(line, supervisor, now):
    command = line.strip().lower()
    if command == "arm":
        if not supervisor.arm(now):
            print("ARM denied: reset latched state and wait for a fresh heartbeat.", flush=True)
    elif command == "stop":
        supervisor.stop()
    elif command == "reset":
        supervisor.reset()
    elif command == "quit":
        return False
    elif command not in ("", "status"):
        print("Commands: arm, stop, reset, status, quit", flush=True)
    status(supervisor, now)
    return True


def listen(args):
    supervisor = Supervisor(watchdog=args.watchdog, cooldown=args.cooldown)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(ADDRESS)
        sock.setblocking(False)
        print(f"[AUDIT ONLY] Listening on {ADDRESS}; NO MOTOR COMMANDS", flush=True)
        print("Run commands.py audit in a second terminal. Type arm after heartbeat; "
              "stop, reset, status, quit are local commands.", flush=True)
        inputs = [sock, sys.stdin]
        last_heartbeat_logged = None
        while True:
            if supervisor.tick(time.monotonic()):
                status(supervisor, time.monotonic())
            ready, _, _ = select.select(inputs, [], [], 0.05)
            if sys.stdin in ready:
                line = sys.stdin.readline()
                if not line:
                    inputs.remove(sys.stdin)
                else:
                    if line.strip().lower() == "reset":
                        last_heartbeat_logged = None
                    if not operator_command(line, supervisor, time.monotonic()):
                        break
            if sock in ready:
                try:
                    data, _ = sock.recvfrom(MAX_PACKET + 1)
                except BlockingIOError:
                    continue
                message, reason = check_audit(data, time.time())
                if message is None:
                    print("REJECT:", reason, flush=True)
                    continue
                before = supervisor.state
                result, label, number = supervisor.handle(message, time.monotonic())
                if supervisor.state != before:
                    status(supervisor, time.monotonic())
                if result == "heartbeat":
                    if last_heartbeat_logged != supervisor.session:
                        print("Camera heartbeat received. Type arm to enable dry-run logging.", flush=True)
                        last_heartbeat_logged = supervisor.session
                elif message["kind"] == "gesture":
                    print(f"[{supervisor.state}] {message['command']} {message['hand']}: "
                          f"{result} {label or ''} {number if number is not None else ''} [NO MOTION]",
                          flush=True)
                elif result not in ("latched",):
                    print("REJECT:", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Disabled in this branch")
    parser.add_argument("--iface", help="Reserved; this receiver uses localhost only")
    parser.add_argument("--dry-run", action="store_true", help="Default: dry-run only")
    parser.add_argument("--watchdog", type=float, default=0.75)
    parser.add_argument("--cooldown", type=float, default=1.5)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.live:
        parser.error("Live motion is disabled. Use the preflight read-only query instead.")
    if args.test:
        from test_deployment import run_tests
        return run_tests()
    try:
        listen(args)
    except KeyboardInterrupt:
        print("\nAudit stopped. No robot motion sent.")
    except (OSError, ValueError) as error:
        sys.exit(f"Audit receiver error: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
