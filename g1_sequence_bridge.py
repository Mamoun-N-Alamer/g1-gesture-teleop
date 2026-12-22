#!/usr/bin/env python3
"""Supervised multi-action commissioning, default: simulated feedback only.

Live repeat whitelist: only physically commissioned POINT RIGHT / action 23.
A separate explicit commissioning mode permits one selected, unverified action.
No automatic release, retry, motion on gestures alone, or hardware stop.
The reported arm state is diagnostic telemetry, not a safety interlock.
"""
import argparse
import json
import queue
import select
import socket
import sys
import threading
import time

from g1_supervised_bridge import LiveBackend, CONFIRM_SECONDS, MAX_DRAIN
from protocol import ADDRESS, MAX_PACKET, check_audit
from safety_supervisor import Supervisor, resolve

ACTIONS = {23: "right_hand_up", 26: "wave_above_head", 15: "both_hands_up",
           19: "hug"}
LIVE_ACTIONS = {23}
COMMISSION_ACTIONS = {15, 19, 26}
TOPIC = "rt/arm/action/state"
COMPLETE_TIMEOUT = 35.0  # diagnostic timeout, not a physical safety limit
COMMISSION_RPC_TIMEOUT = 15.0  # wait for one RPC response; never retry


def parse_state(data):
    if not isinstance(data, str) or len(data) > 4096:
        raise ValueError("invalid state message")
    msg = json.loads(data)
    if (not isinstance(msg, dict) or type(msg.get("id")) is not int
            or type(msg.get("holding")) is not bool
            or not isinstance(msg.get("name"), str)):
        raise ValueError("invalid state fields")
    return msg["id"], msg["name"], msg["holding"]


class Sequence:
    def __init__(self, live=False, commission_action=None, wave_trigger="wave"):
        self.live = live
        if wave_trigger not in ("wave", "like") or (
                wave_trigger == "like" and commission_action != 26):
            raise ValueError("alternative wave trigger requires explicit action 26 commissioning")
        if live and commission_action == 26 and wave_trigger != "like":
            raise ValueError("live wave commissioning requires isolated LIKE trigger")
        self.wave_trigger = wave_trigger
        if commission_action is not None and commission_action not in COMMISSION_ACTIONS:
            raise ValueError("unsupported commissioning action")
        self.commission_action = commission_action
        self.allowed = ({commission_action} if commission_action is not None
                        else (LIVE_ACTIONS if live else set(ACTIONS)))
        self.attempted = False
        self.supervisor = Supervisor()
        self.phase = "CHECK"
        self.pending = None
        self.action = None
        self.started = None
        self.rpc_ok = False
        self.completed = 0
        self.reason = "operator must visually confirm ready posture"

    def fault(self, reason):
        if self.phase == "FAULT":
            return
        self.pending = None
        self.phase, self.reason = "FAULT", reason
        self.supervisor.fault(reason)

    def tick(self, now):
        self.supervisor.tick(now)
        if self.supervisor.state in ("FAULT", "STOPPED"):
            self.fault(self.supervisor.reason)
        if self.phase in ("WAIT_ACTION", "ACTIVE", "RELEASING", "WAIT_RPC"):
            if now - self.started >= COMPLETE_TIMEOUT:
                self.fault("arm completion feedback timed out")
        if self.pending and now >= self.pending[2]:
            self.pending = None

    def ready(self, now):
        self.tick(now)
        if self.phase not in ("CHECK", "COMPLETE"):
            return False
        if self.commission_action is not None and self.attempted:
            return False  # one commissioning attempt, including uncertain outcomes
        # Initial/repeated readiness comes from a local human, not ID 0 alone.
        self.supervisor.reset()
        self.phase, self.reason = "READY", "operator confirmed; wait for a new heartbeat"
        self.pending = self.action = self.started = None
        self.rpc_ok = False
        return True

    def arm(self, now):
        self.tick(now)
        return self.phase == "READY" and self.supervisor.arm(now)

    def ingest(self, packet, wall, now):
        self.tick(now)
        if self.phase == "FAULT":
            return None
        msg, reason = check_audit(packet, wall)
        if msg is None:
            if self.supervisor.state == "ARMED":
                self.fault("rejected packet: " + reason)
            return "REJECT: " + reason
        # Keep the sender/protocol and STOP path intact. The optional
        # commissioning-only alias uses an already validated LIKE RIGHT
        # packet for the existing wave candidate, not a raw motion command.
        mapped_msg = msg
        if (self.wave_trigger == "like" and msg["kind"] == "gesture"
                and msg["command"] == "LIKE" and msg["hand"] == "RIGHT"):
            mapped_msg = dict(msg, command="WAVE")
        result, _, aid = self.supervisor.handle(mapped_msg, now)
        if self.supervisor.state in ("STOPPED", "FAULT"):
            self.fault(self.supervisor.reason)
        elif self.supervisor.state == "ARMED" and result in (
                "wrong session", "duplicate/out-of-order", "heartbeat required"):
            self.fault(result)
        elif self.phase == "READY" and self.supervisor.state == "ARMED" and msg["kind"] == "gesture":
            _, _, mapped = resolve(mapped_msg["command"], mapped_msg["hand"])
            if self.wave_trigger == "like" and msg["command"] == "WAVE":
                mapped = None  # natural waving remains ambiguous with STOP
            if mapped not in self.allowed:
                self.pending = None
                return f"{msg['command']} {msg['hand']}: no eligible candidate"
            if self.pending and mapped != self.pending[0]:
                self.pending = None
            if result == "candidate" and self.pending is None:
                self.pending = (aid, (msg["session"], msg["seq"]), now + CONFIRM_SECONDS)
                return f"{msg['command']} {msg['hand']}: candidate {aid}; type execute {aid} within 5 s"
        return None

    def eligible(self, aid, now):
        self.tick(now)
        return (self.phase == "READY" and self.supervisor.state == "ARMED"
                and not (self.commission_action is not None and self.attempted)
                and self.supervisor.fresh(now) and self.pending is not None
                and aid == self.pending[0] and aid in self.allowed)

    def begin(self, aid, token, now):
        if not self.eligible(aid, now) or self.pending[1] != token:
            return False
        self.action, self.started = aid, now
        self.attempted = True
        # Keep the heartbeat watchdog armed but suppress all motion candidates.
        self.pending = None
        self.phase, self.reason = "WAIT_ACTION", "request in flight; no more actions"
        self.rpc_ok = False
        return True

    def result(self, code):
        if self.phase == "FAULT":
            return
        if type(code) is not int or code != 0:
            detail = " (SDK RPC timeout; physical outcome uncertain)" if code == 3104 else ""
            self.fault(f"uncertain action request result: {code!r}{detail}")
            return
        self.rpc_ok = True
        if self.phase == "WAIT_RPC":
            self._complete()

    def _complete(self):
        self.phase = "COMPLETE"
        self.reason = ("commissioning attempt complete; visually verify and quit"
                       if self.commission_action is not None else
                       "telemetry sequence complete; visually verify before ready")
        self.completed += 1

    def feedback(self, data, received):
        if self.phase == "FAULT":
            return
        try:
            aid, name, holding = parse_state(data)
        except (ValueError, TypeError):
            self.fault("malformed arm-state feedback")
            return
        idle = (aid, name, holding) == (0, "", False)
        release = (aid, name, holding) == (99, "release_arm", False)
        if self.phase in ("CHECK", "READY", "COMPLETE"):
            if not idle:
                self.fault("unexpected active arm feedback outside dispatched action")
            return
        if received < self.started:
            self.fault("arm feedback predates dispatch")
            return
        if self.phase in ("WAIT_ACTION", "ACTIVE") and (
                aid == self.action and name == ACTIONS[self.action]):
            self.phase, self.reason = "ACTIVE", f"action {aid} reported; holding={holding}"
        elif self.phase in ("ACTIVE", "RELEASING") and release:
            self.phase, self.reason = "RELEASING", "release reported"
        elif self.phase == "RELEASING" and idle:
            if self.rpc_ok:
                self._complete()
            else:
                self.phase, self.reason = "WAIT_RPC", "idle reported; waiting for request result"
        elif self.phase == "WAIT_RPC" and idle:
            pass
        else:
            self.fault(f"unexpected arm feedback: {(aid, name, holding)!r}")


def verify_commission_action(code, actions, action_id, expected_fsm):
    """Require the selected preset's exact identity and no unverified mode constraint."""
    if (action_id not in COMMISSION_ACTIONS or type(code) is not int or code != 0
            or not isinstance(actions, list) or not actions
            or not isinstance(actions[0], list)):
        raise RuntimeError("Cannot verify firmware action list")
    matches = [a for a in actions[0] if isinstance(a, dict)
               and type(a.get("id")) is int and a["id"] == action_id]
    if len(matches) != 1 or matches[0].get("name") != ACTIONS[action_id]:
        raise RuntimeError("Selected action identity missing or ambiguous")
    entry = matches[0]
    if "mode_machine" in entry:
        raise RuntimeError("Selected action has an unverified machine-mode constraint")
    if "fsm" in entry:
        modes = entry["fsm"]
        if (not isinstance(modes, list) or not all(type(m) is int for m in modes)
                or expected_fsm not in modes):
            raise RuntimeError("Selected action's firmware FSM constraint is not satisfied")


class CommissioningBackend:
    """One explicit attempt for one named preset; never release or retry."""
    def __init__(self, iface, expected_fsm, action_id):
        if action_id not in COMMISSION_ACTIONS:
            raise ValueError("unsupported commissioning action")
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
        self.expected_fsm, self.action_id = expected_fsm, action_id
        self.attempted = False
        code, actions = self.arm.GetActionList()
        verify_commission_action(code, actions, action_id, expected_fsm)
        self.verify_state()
        print(f"Firmware verified: {action_id} / {ACTIONS[action_id]}", flush=True)

    def verify_state(self):
        result = self.loco.GetFsmId()
        if result != (0, self.expected_fsm):
            raise RuntimeError(f"FSM check failed: {result!r}; expected (0, {self.expected_fsm})")

    def execute(self):
        if self.attempted:
            raise RuntimeError("Commissioning attempt already consumed")
        self.attempted = True
        # The action RPC may respond later than a read-only query. Only this
        # single request gets the longer timeout; state/heartbeat guards remain.
        self.arm.SetTimeout(COMMISSION_RPC_TIMEOUT)
        print(f"Commissioning action RPC timeout: {COMMISSION_RPC_TIMEOUT:g} s; no retries", flush=True)
        return self.arm.ExecuteAction(self.action_id)


class Feedback:
    def __init__(self, iface):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
        ChannelFactoryInitialize(0, iface)
        self.messages = queue.Queue(maxsize=512)
        self.overflow = threading.Event()
        self.subscriber = ChannelSubscriber(TOPIC, String_)
        self.subscriber.Init(self.receive, 0)

    def receive(self, msg):
        try:
            self.messages.put_nowait((time.monotonic(), msg.data))
        except queue.Full:
            self.overflow.set()

    def close(self):
        self.subscriber.Close()


def monitor(iface):
    fb = Feedback(iface)
    print(f"[READ ONLY] {TOPIC}; idle may be silent. Ctrl+C to exit.", flush=True)
    last = None
    try:
        while True:
            if fb.overflow.is_set():
                raise RuntimeError("feedback overflow")
            try:
                stamp, data = fb.messages.get(timeout=0.25)
            except queue.Empty:
                continue
            if data != last:
                print(f"{stamp:.3f} {data}", flush=True)
                last = data
    finally:
        fb.close()


def run(backend, fb, live, commission_action=None, wave_trigger="wave"):
    s = Sequence(live, commission_action, wave_trigger)
    if live and commission_action is not None and getattr(backend, "action_id", None) != commission_action:
        raise RuntimeError("Backend action does not match commissioning selection")
    sim = []
    results = queue.Queue(maxsize=1)
    worker = None
    last_fault_feedback = None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(ADDRESS)
        sock.setblocking(False)
        if commission_action is not None:
            mode = ("LIVE ONE COMMISSIONING ATTEMPT" if live
                    else "REHEARSAL - NO MOTION")
            print(f"[{mode}: {commission_action} / {ACTIONS[commission_action]}] {ADDRESS}")
            if wave_trigger == "like":
                print("Commissioning trigger: LIKE RIGHT (thumbs-up). Raw WAVE is not eligible; STOP still latches.")
        else:
            print(f"[{'LIVE REPEAT 23 ONLY' if live else 'REHEARSAL - NO MOTION'}] {ADDRESS}")
        print("Commands: ready, arm, execute ID, status, stop, quit")
        print("Each action needs a new visual check, heartbeat, arm, gesture and approval.")
        print("STOP / quit cannot cancel a previously sent robot action.", flush=True)

        def status():
            print(f"[{s.phase}/{s.supervisor.state}] {s.reason}; "
                  f"heartbeat={'fresh' if s.supervisor.fresh(time.monotonic()) else 'missing/stale'}; "
                  f"candidate={s.pending[0] if s.pending else 'none'}; completed={s.completed}", flush=True)

        def drain():
            nonlocal last_fault_feedback
            # Inspect pending input before any local approval.
            s.tick(time.monotonic())
            for _ in range(MAX_DRAIN):
                try:
                    data, _ = sock.recvfrom(MAX_PACKET + 1)
                except BlockingIOError:
                    break
                msg = s.ingest(data, time.time(), time.monotonic())
                if msg:
                    print(msg, flush=True)
            else:
                s.fault("UDP backlog exceeded")
            if fb:
                if fb.overflow.is_set():
                    s.fault("arm-state feedback queue overflow")
                for _ in range(512):
                    try:
                        stamp, data = fb.messages.get_nowait()
                    except queue.Empty:
                        break
                    s.feedback(data, stamp)
                    # Read-only evidence after a fault: never changes phase
                    # or marks a timed-out request complete.
                    if s.phase == "FAULT" and data != last_fault_feedback:
                        print("[FAULT TELEMETRY - READ ONLY]", repr(data)[:512], flush=True)
                        last_fault_feedback = data
            else:
                while sim and sim[0][0] <= time.monotonic():
                    stamp, data = sim.pop(0)
                    print("[SIMULATED FEEDBACK]", data, flush=True)
                    s.feedback(data, stamp)
            try:
                result = results.get_nowait()
            except queue.Empty:
                pass
            else:
                s.result(result)
            s.tick(time.monotonic())

        def request():
            try:
                results.put_nowait(backend.execute())
            except Exception as exc:
                results.put_nowait(str(exc))

        status()
        while True:
            before = (s.phase, s.supervisor.state, s.pending)
            drain()
            if before != (s.phase, s.supervisor.state, s.pending):
                status()
            readable, _, _ = select.select([sock, sys.stdin], [], [], .05)
            if sys.stdin not in readable:
                continue
            drain()
            raw = sys.stdin.readline()
            if not raw or raw.strip().lower() == "quit":
                break
            cmd = raw.strip().lower()
            if cmd == "ready":
                if worker is not None and worker.is_alive():
                    print("READY denied: previous request still in flight.")
                elif not s.ready(time.monotonic()):
                    print("READY denied: completion or operator recovery required; commissioning cannot repeat and faults cannot be reset here.")
            elif cmd == "arm":
                if not s.arm(time.monotonic()):
                    print("ARM denied: operator ready and fresh heartbeat required.")
            elif cmd == "stop":
                s.fault("operator STOP; no further requests")
            elif cmd.startswith("execute "):
                try:
                    aid = int(cmd.split()[1])
                    if cmd != f"execute {aid}":
                        raise ValueError()
                except (ValueError, IndexError):
                    print("Invalid execute command.")
                    continue
                if not s.eligible(aid, time.monotonic()):
                    print("EXECUTE denied: no matching fresh armed candidate.")
                    continue
                token = s.pending[1]
                try:
                    if live:
                        backend.verify_state()
                except Exception as exc:
                    s.fault("FSM check failed: " + str(exc))
                drain()
                if not s.begin(aid, token, time.monotonic()):
                    print("EXECUTE denied: pending candidate, heartbeat, or robot state changed.")
                elif live:
                    # Only 23 is repeat-enabled; commissioning is a separate one-shot.
                    if aid != (23 if commission_action is None else commission_action):
                        raise RuntimeError("Unexpected dispatch ID")
                    worker = threading.Thread(target=request, daemon=False)
                    worker.start()
                else:
                    print(f"[REHEARSAL] Would request {aid} ({ACTIONS[aid]}). No motion.")
                    s.result(0)
                    now = time.monotonic()
                    sim.extend((now + delay, json.dumps({"id": i, "name": name, "holding": hold}))
                               for delay, i, name, hold in [
                                   (.2, aid, ACTIONS[aid], True),
                                   (.8, 99, "release_arm", False),
                                   (1.1, 0, "", False)])
            elif cmd not in ("status", ""):
                print("Commands: ready, arm, execute ID, status, stop, quit")
            status()
    if worker is not None:
        worker.join()  # do not start subsequent requests while the RPC is outstanding
    print("Exited. If a live action was sent, rely on the operator's approved recovery/stop procedure.")
    return int(s.phase == "FAULT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--monitor", action="store_true", help="read-only SDK arm state listener")
    parser.add_argument("--commission-action", type=int, choices=sorted(COMMISSION_ACTIONS),
                        help="Select one unverified preset; single attempt, rehearsal unless --live")
    parser.add_argument("--wave-trigger", choices=("wave", "like"), default="wave",
                        help="Use LIKE RIGHT only for selected action 26 commissioning")
    parser.add_argument("--iface")
    parser.add_argument("--expected-fsm", type=int)
    args = parser.parse_args()
    if (args.live or args.monitor) and not args.iface:
        parser.error("--iface required")
    if args.live and args.expected_fsm is None:
        parser.error("--expected-fsm required")
    if args.monitor and args.commission_action is not None:
        parser.error("--monitor cannot commission an action")
    if args.wave_trigger == "like" and args.commission_action != 26:
        parser.error("--wave-trigger like requires --commission-action 26")
    if args.live and args.commission_action == 26 and args.wave_trigger != "like":
        parser.error("natural WAVE conflicts with STOP; live action 26 commissioning requires --wave-trigger like")
    if args.monitor:
        try:
            monitor(args.iface)
        except KeyboardInterrupt:
            return 0
    else:
        if not sys.stdin.isatty():
            parser.error("interactive operator terminal required")
        fb = None
        try:
            if args.live:
                if args.commission_action is None:
                    print("LIVE: only action 23; approved posture/support, clear area, exclusive operator control, independent stop.")
                    approval = "OPERATOR APPROVED"
                else:
                    aid = args.commission_action
                    print(f"LIVE COMMISSIONING: unverified preset {aid} / {ACTIONS[aid]}; one attempt only.")
                    print("Operator must review this specific motion, approved support/posture, full swept clearance, exclusive control and independent stop.")
                    approval = f"OPERATOR APPROVED {aid}"
                if input(f"Type {approval} to continue: ").strip() != approval:
                    return 1
                fb = Feedback(args.iface)
                if args.commission_action is None:
                    backend = LiveBackend(args.iface, args.expected_fsm)
                else:
                    backend = CommissioningBackend(args.iface, args.expected_fsm, args.commission_action)
            else:
                backend = None
            return run(backend, fb, args.live, args.commission_action, args.wave_trigger)
        except KeyboardInterrupt:
            print("\nExited. Physical action may continue; use operator stop procedure.")
            return 130
        except Exception as exc:
            print(f"Bridge stopped: {exc}; do not retry uncertain requests blindly.", file=sys.stderr)
            return 1
        finally:
            if fb:
                fb.close()


if __name__ == "__main__":
    sys.exit(main())
