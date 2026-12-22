import json
import unittest

from g1_sequence_bridge import Sequence, COMPLETE_TIMEOUT, ACTIONS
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
