#!/usr/bin/env python3
"""MuJoCo hybrid gesture listener. No robot SDK or physical motion."""
import argparse
import math
from pathlib import Path
import time

from hybrid_sim_wave import ADDRESS, STATIC_MOTIONS, WaveReceiver, packet, read_ack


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



def static_headless_test(simulate):
    """Verify every supported static event reaches its actual trajectory."""
    robot=simulate.G1()
    dt=robot.model.opt.timestep
    receiver=WaveReceiver(include_static=True)
    sid="c"*32
    seq=0
    class Sink:
        def sendto(self, data, peer):
            self.reply=data
    sink=Sink()
    def send(action):
        nonlocal seq
        seq+=1
        status=receiver.handle(robot,sink,(ADDRESS[0],49152),
                               packet(sid,seq,.96,time.monotonic(),action,"MLP","static"))
        assert read_ack(sink.reply,sid)["status"]==status
        return status
    def advance(seconds, baseline=None):
        travel=0.; tilt=0.
        for _ in range(int(seconds/dt)):
            robot.step()
            assert not robot.fallen(),"simulated G1 fell"
            tilt=max(tilt,2*math.asin(min(1.,math.hypot(*robot.data.qpos[4:6]))))
            if baseline is not None:
                travel=max(travel,max(abs(robot.data.qpos[robot.qadr[robot.upper]]-baseline)))
        assert tilt<.35,f"excessive tilt {tilt}"
        return travel,tilt
    advance(3.)
    for action,(command,side) in STATIC_MOTIONS.items():
        if action==99:
            continue
        baseline=robot.data.qpos[robot.qadr[robot.upper]].copy()
        assert send(action)=="started",command
        travel,tilt=advance(simulate.TIMING[command][0]+1.,baseline)
        assert travel>.3,f"no significant movement for {command}"
        assert max(abs(robot.data.qpos[robot.qadr[robot.upper]]-baseline))<.3,command
        print(f"STATIC PASS: ID {action} {command}: joint travel {travel:.3f} rad, peak tilt {tilt:.3f} rad",flush=True)
    assert send(23)=="started"
    advance(.7)
    assert send(17)=="busy"
    assert send(99)=="started"
    assert not robot.motions
    advance(2.)
    print("STATIC PASS: ID 99 clears active motion; returned to simulated stand",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test",action="store_true",help="headless packet-to-motion physics test")
    p.add_argument("--wave-only",action="store_true",help="restrict listener to the learned wave")
    p.add_argument("--scene",type=Path,help="optional local G1 MuJoCo scene XML")
    args=p.parse_args()
    import simulate
    if args.scene is not None:
        simulate.SCENE=args.scene.expanduser().resolve()
    if args.test:
        headless_test(simulate)
        if not args.wave_only:
            static_headless_test(simulate)
        return
    receiver=WaveReceiver(include_static=not args.wave_only)
    mode="wave-only" if args.wave_only else "static + wave"
    print(f"MuJoCo hybrid {mode} listener {ADDRESS[0]}:{ADDRESS[1]} | NO ROBOT SDK",flush=True)
    print("Allowed: learned GRU wave -> simulated WAVE RIGHT (SDK ID 26)",flush=True)
    if not args.wave_only:
        print("Allowed static IDs: "+", ".join(f"{i}={m[0]}" for i,m in STATIC_MOTIONS.items()),flush=True)
    try:
        simulate.run(address=ADDRESS,packet_handler=receiver.handle)
    except KeyboardInterrupt:
        pass

if __name__=="__main__":
    main()
