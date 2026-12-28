"""Software tests for localhost-only simulation transport, no camera or SDK."""
import json
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import time

import hybrid_sim_wave as wire
from hybrid_gru10_logic import Choice

SID="b"*32
PEER=("127.0.0.1",40000)


class FakeRobot:
    def __init__(self):
        self.motions={}
        self.data=SimpleNamespace(time=1.)
        self.calls=[]
    def command(self,name,side,y):
        self.calls.append((name,side,y))
        self.motions[side]={"name":name,"side":side,"start":self.data.time,
                            "end":self.data.time+3.4}


class Sink:
    def __init__(self): self.messages=[]
    def sendto(self,data,peer): self.messages.append((data,peer))


class WaveProtocolTests(unittest.TestCase):
    def test_wrong_peer_label_confidence_and_stale(self):
        def validate(b,peer=PEER):return wire.validate(b,peer,10.)[0]
        raw=wire.packet(SID,1,.96,10.)
        self.assertIsNotNone(validate(raw))
        self.assertIsNone(validate(raw,("192.168.123.164",40000)))
        self.assertIsNone(validate(wire.packet(SID,1,.79,10.)))
        self.assertIsNone(validate(wire.packet(SID,1,.96,9.0)))
        self.assertIsNone(validate(wire.packet(SID,1,.96,10.2)))
        for key,value in (("kind","old_dynamic_protocol"),("action_id",17),
                          ("label","zenodo_12"),("source","MLP"),("seq",True),
                          ("confidence",True),("timestamp",None),("session","bad")):
            msg=json.loads(raw);msg[key]=value
            self.assertIsNone(validate(json.dumps(msg).encode()))
        self.assertIsNone(validate(b"x"*513))

    def test_receiver_replay_busy_and_new_event(self):
        robot=FakeRobot();sock=Sink()
        receiver=wire.WaveReceiver(clock=lambda:10.)
        first=wire.packet(SID,1,.96,10.)
        self.assertEqual(receiver.handle(robot,sock,PEER,first),"started")
        self.assertEqual(robot.calls,[("WAVE","RIGHT",.35)])
        self.assertEqual(receiver.handle(robot,sock,PEER,first),"duplicate")
        self.assertEqual(receiver.handle(robot,sock,PEER,wire.packet(SID,2,.96,10.)),"busy")
        self.assertEqual(len(robot.calls),1)
        robot.data.time=5.
        self.assertEqual(receiver.handle(robot,sock,PEER,wire.packet(SID,3,.96,10.)),"started")
        self.assertEqual(len(robot.calls),2)
        self.assertEqual(wire.read_ack(sock.messages[-1][0],SID)["status"],"started")

    def test_simulator_run_routes_udp_and_ack(self):
        # Exercise the real run() entry point without opening a graphical viewer.
        # MuJoCo is required for this integration test, but no scene is loaded.
        try:
            import simulate
        except ModuleNotFoundError as exc:
            if exc.name == "mujoco":
                self.skipTest("MuJoCo not installed")
            raise
        robot = FakeRobot()
        robot.model = SimpleNamespace(opt=SimpleNamespace(timestep=.01))
        robot.step = lambda: None
        robot.fallen = lambda: False
        receiver = wire.WaveReceiver()
        viewer = MagicMock()
        viewer.__enter__.return_value = viewer
        viewer.is_running.side_effect = [True, False]
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener, \
             socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
            client.settimeout(1.)
            def launch(*args):
                client.sendto(wire.packet(SID, 1, .99, time.monotonic()),
                              listener.getsockname())
                return viewer
            with patch.object(simulate, "G1", return_value=robot), \
                 patch.object(simulate.socket, "socket", return_value=listener), \
                 patch.object(simulate.mujoco.viewer, "launch_passive", side_effect=launch):
                simulate.run(address=("127.0.0.1", 0),
                             packet_handler=receiver.handle)
            reply, _ = client.recvfrom(1024)
        self.assertEqual(wire.read_ack(reply, SID)["status"], "started")
        self.assertEqual(robot.calls, [("WAVE", "RIGHT", .35)])

    def test_real_loopback_socket_ack(self):
        # Bind an ephemeral test port, not the actual simulator's port.
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as listener:
            listener.bind(("127.0.0.1",0))
            listener.settimeout(1.)
            with patch.object(wire,"ADDRESS",listener.getsockname()):
                sender=wire.WaveSender()
                try:
                    self.assertFalse(sender.send_event(Choice(26,.99,"MLP","static")))
                    self.assertFalse(sender.send_event(Choice(26,.99,"GRU","zenodo_12")))
                    self.assertFalse(sender.send_event(Choice(17,.99,"GRU","clap")))
                    self.assertTrue(sender.send_event(Choice(26,.99,"GRU","wave")))
                    data,peer=listener.recvfrom(1024)
                    robot=FakeRobot()
                    receiver=wire.WaveReceiver()
                    self.assertEqual(receiver.handle(robot,listener,peer,data),"started")
                    deadline=time.monotonic()+1.
                    while sender.pending and time.monotonic()<deadline:
                        sender.poll()
                        time.sleep(.001)
                    self.assertFalse(sender.pending)
                    self.assertIn("started",sender.status)
                    self.assertEqual(len(robot.calls),1)
                finally:
                    sender.close()


if __name__=="__main__":
    unittest.main()
