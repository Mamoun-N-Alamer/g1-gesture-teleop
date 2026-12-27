"""Offline V2 recognizer/protocol regression tests. No robot or camera."""
import json
import math
import unittest
from types import SimpleNamespace

from gesture_v2 import (InterpreterV2, SIM_ADDRESS, SIM_KIND, Hold, packet, check_v2)
from protocol import ADDRESS, audit_packet, check, check_audit
from simulate_v2 import SimulationGate, SETTLE_SECONDS


def hand(side="Right", label="STOP", x=.5, y=.4, confidence=.95, **extra):
    return {"side": side, "label": label, "wrist_x": x, "wrist_y": y,
            "confidence": confidence, **extra}


def play(frames, hz=30, interpreter=None):
    v2 = interpreter if interpreter is not None else InterpreterV2()
    return [item for i, hands in enumerate(frames) for item in v2.update(hands, i / hz)]


def commands(events):
    return [e[0] for e in events]


def heart_hands():
    return [
        hand("Left", "OTHER", x=.4, y=.5, thumb_px=(305, 320),
             index_px=(305, 220), mid_mcp_px=(220, 260), palm_px=100.),
        hand("Right", "OTHER", x=.6, y=.5, thumb_px=(335, 320),
             index_px=(335, 220), mid_mcp_px=(420, 260), palm_px=100.),
    ]


class GestureV2Tests(unittest.TestCase):
    def test_palm_stationary_is_neutral(self):
        for hz in (15, 30, 60):
            with self.subTest(hz=hz):
                self.assertEqual(play([[hand()]] * (2 * hz), hz), [])
                self.assertEqual(play([[hand("Left", x=.4), hand(x=.6)]] * hz, hz), [])

    def test_open_palm_wave_without_stop(self):
        for hz in (15, 30, 60):
            frames = [[hand(x=.5 + .10 * math.sin(2 * math.pi * 2 * i / hz))]
                      for i in range(2 * hz)]
            self.assertEqual(commands(play(frames, hz)), ["WAVE"])

    def test_other_and_translation_do_not_wave(self):
        moving_other = [[hand(label="OTHER", x=.5 + .1 * math.sin(4 * math.pi*i/30))]
                        for i in range(60)]
        self.assertEqual(play(moving_other), [])
        self.assertEqual(play([[hand(x=.2 + i/100)] for i in range(60)]), [])

    def test_wave_evidence_does_not_span_tracking_loss(self):
        frames = []
        # Two short motion segments, separated by tracking loss, are not a wave.
        for _ in range(10):
            frames += [[hand(x=x)] for x in (.4, .5, .6, .5, .4)]
            frames += [[]]
        self.assertEqual(play(frames), [])

    def test_fist_stops_and_has_priority(self):
        for hz in (15, 30, 60):
            v2 = InterpreterV2()
            frames = [[hand("Left", "PEACE"), hand("Right", "FIST")]] * hz
            self.assertEqual(commands(play(frames, hz, v2)), ["STOP"])
            self.assertTrue(v2.stop_latched)

    def test_short_fist_does_not_trigger_motion_or_stop(self):
        frames = [[hand("Left", "POINT"), hand("Right", "FIST")]] * 2
        self.assertEqual(play(frames), [])

    def test_fist_latch_requires_no_hands_then_fresh_gesture(self):
        frames = ([[hand(label="FIST")]] * 15 + [[hand(label="POINT")]] * 30
                  + [[]] * 7 + [[hand(label="POINT")]] * 20
                  + [[]] * 15 + [[hand(label="POINT")]] * 30)
        self.assertEqual(commands(play(frames)), ["STOP", "POINT"])

    def test_fist_preview_blocks_existing_partial_motion(self):
        frames = ([[hand(label="POINT")]] * 6
                  + [[hand("Left", "FIST"), hand(label="POINT")]] * 1
                  + [[hand(label="POINT")]] * 6)
        self.assertEqual(play(frames), [])

    def test_double_peace_hands_up_never_clap(self):
        frames = [[hand(label="PEACE")]] * 6
        frames += [[hand("Left", "PEACE"), hand(label="PEACE")]] * 30
        self.assertEqual(commands(play(frames)), ["HANDS_UP"])

    def test_single_peace_and_other_actions(self):
        for label, expected in (("PEACE", "CLAP"), ("POINT", "POINT"), ("LIKE", "LIKE")):
            self.assertEqual(commands(play([[hand(label=label)]] * 60)), [expected])
        self.assertIn("SALUTE", commands(play([[hand(label="SALUTE")]] * 30)))

    def test_heart_and_hug(self):
        heart = heart_hands()
        hug = [hand("Left", x=.15), hand("Right", x=.85)]
        self.assertEqual(commands(play([heart] * 30)), ["HEART"])
        self.assertEqual(commands(play([hug] * 30)), ["HUG"])
        heart[0]["label"] = "FIST"
        self.assertEqual(commands(play([heart] * 30)), ["STOP"])

    def test_invalid_tracking_and_time_gaps(self):
        v2 = InterpreterV2()
        for i in range(5):
            self.assertEqual(v2.update([hand(label="POINT")], i / 30), [])
        self.assertEqual(v2.update([hand(label="POINT")], 1.), [])
        self.assertEqual(v2.update([hand(label="POINT", x=float("nan"))], 1.03), [])
        self.assertEqual(v2.update([hand(label="POINT"), hand(label="POINT")], 1.06), [])
        self.assertEqual(v2.update([hand(label="FIST", confidence=.5)], 1.10), [])
        with self.assertRaises(ValueError):
            v2.update([], 1.10)

    def test_invalid_frames_cannot_release_stop(self):
        v2 = InterpreterV2()
        self.assertEqual(commands(play([[hand(label="FIST")]] * 10, interpreter=v2)), ["STOP"])
        for i in range(10, 40):
            v2.update([hand(x=float("nan"))], i / 30)
        self.assertTrue(v2.stop_latched)

    def test_hold_is_frame_rate_independent(self):
        for hz in (15, 30, 60):
            gate = Hold(.20)
            when = [i / hz for i in range(hz) if gate.update(True, i / hz)]
            self.assertEqual(len(when), 1)
            self.assertAlmostEqual(when[0], .20, places=5)


class V2ProtocolTests(unittest.TestCase):
    def test_isolated_address_and_version(self):
        self.assertNotEqual(SIM_ADDRESS, ADDRESS)
        self.assertEqual(SIM_ADDRESS[0], "127.0.0.1")
        wire = packet("WAVE", "RIGHT", .4, .95, 100.)
        msg, reason = check_v2(wire, 100.1)
        self.assertIsNone(reason)
        self.assertEqual(msg, {"command": "WAVE", "hand": "RIGHT", "hand_y": .4})
        self.assertIsNone(check(wire, 100.1)[0])
        self.assertIsNone(check_audit(wire, 100.1)[0])

    def test_v2_rejects_legacy_and_audit(self):
        legacy = json.dumps({"command":"STOP", "hand":"BOTH", "hand_y":.5,
                             "confidence":1., "timestamp":100.}).encode()
        audit = audit_packet("a"*32, 1, 100., ("STOP", "RIGHT", .4, .95))
        self.assertIsNone(check_v2(legacy, 100.1)[0])
        self.assertIsNone(check_v2(audit, 100.1)[0])

    def test_v2_validates_commands_and_freshness(self):
        for event in (("FIST", "RIGHT", .4, .95), ("HANDS_UP", "RIGHT", .4, .95),
                      ("WAVE", "BOTH", .4, .95), ("STOP", "RIGHT", .4, .79)):
            self.assertIsNone(check_v2(packet(*event, 100.), 100.1)[0])
        self.assertIsNone(check_v2(packet("STOP", "BOTH", .5, 1., 100.), 101.)[0])
        self.assertIsNotNone(check_v2(packet("STOP", "BOTH", .5, 1., 100.), 100.1)[0])
        for corrupt in (b"not json", b"[]", b"x" * 5000):
            self.assertIsNone(check_v2(corrupt, 100.1)[0])


class SimulationGateTests(unittest.TestCase):
    def test_stop_interrupts_and_other_motion_is_not_queued(self):
        class Robot:
            def __init__(self):
                self.data = SimpleNamespace(time=0.)
                self.motions = {}
                self.calls = []
            def command(self, command, hand, hand_y):
                self.calls.append(command)
                if command == "STOP":
                    self.motions.clear()
                else:
                    self.motions = {"BODY": {"name": command, "side": hand,
                                              "end": self.data.time + 3.}}
        robot, gate = Robot(), SimulationGate()
        def event(command, side="RIGHT"):
            return {"command": command, "hand": side, "hand_y": .4}
        self.assertTrue(gate.apply(robot, event("POINT")).startswith("ACCEPTED"))
        robot.data.time = .5
        self.assertTrue(gate.apply(robot, event("WAVE")).startswith("IGNORED"))
        self.assertTrue(gate.apply(robot, event("STOP")).startswith("STOP"))
        self.assertFalse(robot.motions)
        self.assertTrue(gate.apply(robot, event("WAVE")).startswith("IGNORED"))
        robot.data.time += SETTLE_SECONDS + .1
        self.assertEqual(robot.calls, ["POINT", "STOP"])  # no queued request
        self.assertTrue(gate.apply(robot, event("SALUTE")).startswith("ACCEPTED"))
        robot.data.time += .1
        self.assertTrue(gate.apply(robot, event("SALUTE")).startswith("ACCEPTED"))
        self.assertTrue(gate.apply(robot, event("SALUTE", "LEFT")).startswith("IGNORED"))



if __name__ == "__main__":
    unittest.main()
