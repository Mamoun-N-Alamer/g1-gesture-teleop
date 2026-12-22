import json
import unittest

from g1_sequence_bridge import (Sequence, COMPLETE_TIMEOUT, ACTIONS,
                                CommissioningBackend, verify_commission_action, COMMISSION_RPC_TIMEOUT)
from protocol import audit_packet


class TestSequence(unittest.TestCase):
    def setUp(self):
        self.s = Sequence()
        self.t = 100.0
        self.seq = 0
        self.session = "a" * 32

    def feed(self, gesture=None, dt=.01):
        self.t += dt
        self.seq += 1
        packet = audit_packet(self.session, self.seq, self.t, gesture)
        return self.s.ingest(packet, self.t, self.t)

    def heartbeat(self, dt=.01):
        return self.feed(dt=dt)

    def prepare(self, aid=23):
        self.assertTrue(self.s.ready(self.t))
        self.heartbeat()
        self.assertTrue(self.s.arm(self.t))
        gestures = {23: ("POINT", "RIGHT"), 26: ("WAVE", "RIGHT"),
                    15: ("HANDS_UP", "BOTH"), 19: ("HUG", "BOTH")}
        if aid == 26 and self.s.wave_trigger == "like":
            gestures[26] = ("LIKE", "RIGHT")
        self.feed((*gestures[aid], .5, .95))

    def begin(self, aid=23):
        self.prepare(aid)
        self.assertTrue(self.s.begin(aid, self.s.pending[1], self.t))

    def feedback(self, aid, name, holding):
        self.t += .01
        data = json.dumps(dict(id=aid, name=name, holding=holding))
        self.s.feedback(data, self.t)

    def finish(self, aid=23):
        self.s.result(0)
        self.feedback(aid, ACTIONS[aid], True)
        self.feedback(99, "release_arm", False)
        self.feedback(0, "", False)

    def test_multiple_distinct_in_rehearsal(self):
        self.begin()
        self.finish()
        self.assertEqual(self.s.phase, "COMPLETE")
        self.assertEqual(self.s.completed, 1)
        self.begin(26)
        self.finish(26)
        self.assertEqual(self.s.completed, 2)

    def test_live_rejects_uncommissioned_action(self):
        self.s = Sequence(live=True)
        self.prepare(26)
        self.assertFalse(self.s.eligible(26, self.t))
        self.assertIsNone(self.s.pending)

    def test_live_repeats_only_verified_action(self):
        self.s = Sequence(live=True)
        for _ in range(2):
            self.begin()
            self.finish()
        self.assertEqual(self.s.completed, 2)

    def test_commission_one_attempt_for_each_selected_id(self):
        for aid in (15, 19, 26):
            with self.subTest(aid=aid):
                self.s = Sequence(live=True, commission_action=aid,
                                  wave_trigger="like" if aid == 26 else "wave")
                self.begin(aid)
                self.finish(aid)
                self.assertEqual(self.s.completed, 1)
                self.assertFalse(self.s.ready(self.t))
                self.assertFalse(self.s.arm(self.t))
                self.assertFalse(self.s.eligible(aid, self.t))

    def test_commission_rejects_other_candidate(self):
        self.s = Sequence(live=True, commission_action=15)
        self.prepare(23)
        self.assertIsNone(self.s.pending)
        self.assertFalse(self.s.eligible(23, self.t))

    def test_commission_stops_on_fault(self):
        self.s = Sequence(live=True, commission_action=15)
        self.begin(15)
        self.feed(("STOP", "RIGHT", .5, .95))
        self.assertEqual(self.s.phase, "FAULT")
        self.assertFalse(self.s.ready(self.t))

    def test_commission_rehearsal_one_attempt(self):
        self.s = Sequence(commission_action=15)
        self.begin(15)
        self.finish(15)
        self.assertFalse(self.s.ready(self.t))

    def test_other_ids_cannot_be_selected_for_commissioning(self):
        for aid in (0, 17, 20, 23, 99):
            with self.assertRaises(ValueError):
                Sequence(live=True, commission_action=aid)

    def test_commission_firmware_checks(self):
        entry = {"id": 15, "name": "both_hands_up"}
        verify_commission_action(0, [[entry], []], 15, 802)
        verify_commission_action(0, [[dict(entry, fsm=[802])]], 15, 802)
        for actions in ([[dict(entry, name="other")]],
                        [[dict(entry, fsm=[500, 501])]],
                        [[dict(entry, mode_machine=[5, 6])]],
                        [[entry, entry]], [[]], None):
            with self.subTest(actions=actions), self.assertRaises(RuntimeError):
                verify_commission_action(0, actions, 15, 802)

    def test_backend_one_attempt_even_on_error(self):
        from unittest.mock import Mock
        backend = CommissioningBackend.__new__(CommissioningBackend)
        backend.action_id, backend.attempted = 15, False
        backend.arm = Mock()
        backend.arm.ExecuteAction.side_effect = RuntimeError("uncertain")
        with self.assertRaises(RuntimeError):
            backend.execute()
        with self.assertRaises(RuntimeError):
            backend.execute()
        backend.arm.ExecuteAction.assert_called_once_with(15)
        backend.arm.SetTimeout.assert_called_once_with(COMMISSION_RPC_TIMEOUT)

    def test_like_wave_requires_explicit_single_action_selection(self):
        with self.assertRaises(ValueError):
            Sequence(wave_trigger="like")
        with self.assertRaises(ValueError):
            Sequence(live=True, commission_action=26)
        self.s = Sequence()
        self.assertTrue(self.s.ready(self.t))
        self.heartbeat()
        self.assertTrue(self.s.arm(self.t))
        self.feed(("LIKE", "RIGHT", .5, .95))
        self.assertIsNone(self.s.pending)

    def test_like_wave_requires_right_hand(self):
        self.s = Sequence(commission_action=26, wave_trigger="like")
        self.assertTrue(self.s.ready(self.t))
        self.heartbeat()
        self.assertTrue(self.s.arm(self.t))
        self.feed(("LIKE", "LEFT", .5, .95))
        self.assertIsNone(self.s.pending)
        self.feed(("LIKE", "RIGHT", .5, .95))
        self.assertTrue(self.s.eligible(26, self.t))

    def test_raw_wave_rejected_in_alias_commissioning(self):
        self.s = Sequence(commission_action=26, wave_trigger="like")
        self.assertTrue(self.s.ready(self.t))
        self.heartbeat()
        self.assertTrue(self.s.arm(self.t))
        self.feed(("WAVE", "RIGHT", .5, .95))
        self.assertFalse(self.s.eligible(26, self.t))

    def test_stop_overrides_like_candidate(self):
        self.s = Sequence(commission_action=26, wave_trigger="like")
        self.prepare(26)
        self.assertTrue(self.s.eligible(26, self.t))
        self.feed(("STOP", "RIGHT", .5, .95))
        self.assertEqual(self.s.phase, "FAULT")
        self.assertFalse(self.s.eligible(26, self.t))

    def test_no_rearm_until_feedback_and_human(self):
        self.begin()
        self.s.result(0)
        self.assertFalse(self.s.ready(self.t))
        self.assertFalse(self.s.arm(self.t))
        self.feedback(23, ACTIONS[23], True)
        self.assertFalse(self.s.ready(self.t))
        self.feedback(99, "release_arm", False)
        self.assertFalse(self.s.ready(self.t))
        self.feedback(0, "", False)
        self.assertFalse(self.s.arm(self.t))
        self.assertTrue(self.s.ready(self.t))
        self.assertFalse(self.s.arm(self.t))

    def test_feedback_before_rpc_result(self):
        self.begin()
        self.feedback(23, ACTIONS[23], True)
        self.feedback(99, "release_arm", False)
        self.feedback(0, "", False)
        self.assertEqual(self.s.phase, "WAIT_RPC")
        self.assertFalse(self.s.ready(self.t))
        self.s.result(0)
        self.assertEqual(self.s.phase, "COMPLETE")

    def test_repeat_candidate_keeps_token(self):
        self.prepare()
        token = self.s.pending[1]
        self.feed(("POINT", "RIGHT", .5, .95))
        self.assertEqual(self.s.pending[1], token)
        self.assertTrue(self.s.begin(23, token, self.t))

    def test_different_gesture_revokes_candidate(self):
        self.prepare()
        self.feed(("LIKE", "RIGHT", .5, .95))
        self.assertFalse(self.s.eligible(23, self.t))

    def test_no_release_command(self):
        self.prepare()
        self.assertFalse(self.s.eligible(99, self.t))

    def test_early_idle_fault(self):
        self.begin()
        self.feedback(0, "", False)
        self.assertEqual(self.s.phase, "FAULT")

    def test_wrong_action_fault(self):
        self.begin()
        self.feedback(26, ACTIONS[26], True)
        self.assertEqual(self.s.phase, "FAULT")

    def test_unsolicited_motion_fault(self):
        self.feedback(23, ACTIONS[23], True)
        self.assertEqual(self.s.phase, "FAULT")

    def test_nonzero_result_faults_even_after_feedback(self):
        self.begin()
        self.feedback(23, ACTIONS[23], True)
        self.feedback(99, "release_arm", False)
        self.feedback(0, "", False)
        self.s.result(1)
        self.assertEqual(self.s.phase, "FAULT")

    def test_rpc_timeout_is_terminal_even_if_telemetry_indicates_idle(self):
        self.s = Sequence(live=True, commission_action=26, wave_trigger="like")
        self.begin(26)
        self.feedback(26, ACTIONS[26], False)
        self.s.result(3104)
        self.assertEqual(self.s.phase, "FAULT")
        self.assertIn("RPC timeout", self.s.reason)
        self.feedback(99, "release_arm", False)
        self.feedback(0, "", False)
        self.assertEqual(self.s.completed, 0)
        self.assertFalse(self.s.ready(self.t))

    def test_stop_during_action_is_terminal(self):
        self.begin()
        self.feed(("STOP", "RIGHT", .5, .95))
        self.assertEqual(self.s.phase, "FAULT")
        self.assertFalse(self.s.ready(self.t))
        self.finish()
        self.assertEqual(self.s.phase, "FAULT")

    def test_bad_feedback(self):
        self.begin()
        self.s.feedback('{"id":23,"name":"right_hand_up","holding":"true"}', self.t)
        self.assertEqual(self.s.phase, "FAULT")

    def test_heartbeat_loss(self):
        self.begin()
        self.s.tick(self.t + 1)
        self.assertEqual(self.s.phase, "FAULT")
        self.assertFalse(self.s.ready(self.t + 1))

    def test_timeout_with_fresh_heartbeats(self):
        self.begin()
        for _ in range(int(COMPLETE_TIMEOUT / .5) + 1):
            self.heartbeat(.5)
        self.assertEqual(self.s.phase, "FAULT")
        self.assertIn("timed out", self.s.reason)

    def test_expired_candidate(self):
        self.prepare()
        for _ in range(12):
            self.heartbeat(.5)
        self.assertFalse(self.s.eligible(23, self.t))

    def test_old_session_fault(self):
        self.begin()
        self.session = "b" * 32
        self.heartbeat()
        self.assertEqual(self.s.phase, "FAULT")


if __name__ == "__main__":
    unittest.main()
