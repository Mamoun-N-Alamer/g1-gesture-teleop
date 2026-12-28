#!/usr/bin/env python3
"""MuJoCo hybrid wave-only listener. No robot SDK or physical motion."""
import argparse
import math
from pathlib import Path
import time

from hybrid_sim_wave import ADDRESS, WaveReceiver, packet, read_ack


def headless_test(simulate):
    """Exercise exact wire format -> measured right-arm simulation movement."""
    robot=simulate.G1()
    dt=robot.model.opt.timestep
    receiver=WaveReceiver()
    class LocalSink:
        def __init__(self): self.reply=None
        def sendto(self,data,peer):self.reply=data
    sink=LocalSink()
    def steps(seconds):
        worst=0.
        for _ in range(int(seconds/dt)):
            robot.step()
            assert not robot.fallen(),"simulated G1 fell"
            worst=max(worst,2*math.asin(min(1.,math.hypot(*robot.data.qpos[4:6]))))
        return worst
    steps(3.)
    sid="a"*32
    wire=packet(sid,1,.96,time.monotonic())
    assert receiver.handle(robot,sink,(ADDRESS[0],49152),wire)=="started"
    assert read_ack(sink.reply,sid)["status"]=="started"
    assert receiver.handle(robot,sink,(ADDRESS[0],49152),wire)=="duplicate"
    assert receiver.handle(robot,sink,(ADDRESS[0],49152),packet(sid,2,.96,time.monotonic()))=="busy"
    qadr=robot.qadr[robot.index["right_shoulder_pitch"]]
    baseline=float(robot.data.qpos[qadr])
    max_delta=0.;worst=0.
    for _ in range(int((simulate.TIMING["WAVE"][0]+1.)/dt)):
        robot.step()
        assert not robot.fallen(),"simulated G1 fell"
        max_delta=max(max_delta,abs(float(robot.data.qpos[qadr])-baseline))
        worst=max(worst,2*math.asin(min(1.,math.hypot(*robot.data.qpos[4:6]))))
    assert max_delta>.4, "right-arm trajectory did not move sufficiently"
    assert worst<.35,"simulation wave excessively tilted"
    assert abs(float(robot.data.qpos[qadr])-baseline)<.25,"arm did not return to rest"
    assert not any(m["name"]=="WAVE" and robot.data.time<m["end"] for m in robot.motions.values())
    print(f"HEADLESS PASS: right shoulder travel {max_delta:.3f} rad, peak tilt {worst:.3f} rad, "
          "returned to rest; no fall, duplicate and busy rejected.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test",action="store_true",help="headless packet-to-motion physics test")
    p.add_argument("--scene",type=Path,help="optional local G1 MuJoCo scene XML")
    args=p.parse_args()
    import simulate
    if args.scene is not None:
        simulate.SCENE=args.scene.expanduser().resolve()
    if args.test:
        headless_test(simulate)
        return
    receiver=WaveReceiver()
    print(f"MuJoCo hybrid wave-only listener {ADDRESS[0]}:{ADDRESS[1]} | NO ROBOT SDK",flush=True)
    print("Allowed: learned GRU wave -> simulated WAVE RIGHT (SDK ID 26)",flush=True)
    try:
        simulate.run(address=ADDRESS,packet_handler=receiver.handle)
    except KeyboardInterrupt:
        pass

if __name__=="__main__":
    main()
