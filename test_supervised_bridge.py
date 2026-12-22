"""Offline tests: no robot or SDK imports."""
import unittest
from unittest.mock import Mock

from g1_supervised_bridge import Approval, execute_if_approved
from protocol import audit_packet

SESSION = "a" * 32


class Tests(unittest.TestCase):
    def setUp(self):
        self.approval = Approval()
        self.backend = Mock()
        self.seq = 0
        self.now = 10.0
        self.send()
        self.assertTrue(self.approval.supervisor.arm(self.now))

    def send(self, gesture=None, session=SESSION, advance=0.01):
        self.now += advance
        self.seq += 1
        self.approval.ingest(audit_packet(session, self.seq, 100, gesture),
                             100, self.now)

    def point(self):
        self.send(("POINT", "RIGHT", 0.4, 0.99))

    def execute(self, drain=lambda: None):
        return execute_if_approved(self.approval, self.backend, drain,
                                   clock=lambda: self.now)

    def test_no_point_no_action(self):
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_not_called()

    def test_one_explicit_execution_only(self):
        self.point()
        self.backend.execute.assert_not_called()
        self.assertTrue(self.execute()[0])
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_called_once_with()
        self.assertFalse(self.approval.reset())

    def test_other_gesture_invalidates_candidate(self):
        self.point()
        self.send(("CLAP", "BOTH", 0.4, 0.99))
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_not_called()

    def test_left_point_never_allowed(self):
        self.send(("POINT", "LEFT", 0.4, 0.99))
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_not_called()

    def test_stop_during_state_check_prevents_action(self):
        self.point()
        self.assertFalse(self.execute(lambda: self.send(("STOP", "RIGHT", 0.4, 0.99)))[0])
        self.backend.execute.assert_not_called()

    def test_heartbeat_timeout(self):
        self.point()
        self.now += 0.8
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_not_called()

    def test_expired_candidate_with_healthy_heartbeats(self):
        self.point()
        for _ in range(12):
            self.send(advance=0.5)
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_not_called()

    def test_fsm_check_failure(self):
        self.point()
        self.backend.verify_state.side_effect = RuntimeError("changed")
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_not_called()

    def test_invalid_packet_faults(self):
        self.point()
        self.approval.ingest(b"bad", 100, self.now)
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_not_called()

    def test_bad_wire_height_still_faults_and_latch_is_quiet(self):
        self.point()
        self.send(("POINT", "RIGHT", 1.2, .99))
        self.assertEqual(self.approval.supervisor.state, "FAULT")
        self.assertIn("bad hand_y", self.approval.supervisor.reason)
        self.assertFalse(self.execute()[0])
        self.seq += 1
        self.assertIsNone(self.approval.ingest(audit_packet(SESSION, self.seq, 100),
                                               100, self.now))
        self.assertEqual(self.approval.supervisor.state, "FAULT")
        self.backend.execute.assert_not_called()

    def test_foreign_session_faults(self):
        self.point()
        self.send(session="b" * 32)
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_not_called()

    def test_new_candidate_during_approval_not_authorized(self):
        self.point()
        def drain():
            for _ in range(4):
                self.send(advance=0.5)
            self.point()
        self.assertFalse(self.execute(drain)[0])
        self.backend.execute.assert_not_called()

    def test_exception_after_dispatch_consumes_attempt(self):
        self.point()
        self.backend.execute.side_effect = RuntimeError("uncertain")
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertFalse(self.execute()[0])
        self.backend.execute.assert_called_once_with()


if __name__ == "__main__":
    unittest.main(verbosity=2)
