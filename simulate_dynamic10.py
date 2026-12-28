#!/usr/bin/env python3
"""Explicit simulation-only listener, independent of the hardware bridge."""
import json
import math
from dynamic10_features import SDK_IDS, THRESHOLD

SIM_ADDRESS=("127.0.0.1",5016)
SIM_KIND="dynamic10_mujoco_only_v1"
MOTIONS={SDK_IDS["high_wave"]:("WAVE","RIGHT"),SDK_IDS["clap"]:("CLAP","BOTH"),
         SDK_IDS["hands_up"]:("HANDS_UP","BOTH")}

def check(data,now):
    try:
        if len(data)>1024: return None,"oversize"
        msg=json.loads(data)
        if not isinstance(msg,dict) or set(msg)!={"kind","action_id","confidence","timestamp"} or msg["kind"]!=SIM_KIND:
            return None,"not dynamic simulator message"
        aid=msg["action_id"]; conf=msg["confidence"]; stamp=msg["timestamp"]
        if (type(aid) is not int or aid not in MOTIONS or type(conf) not in (int,float)
            or not math.isfinite(conf) or not THRESHOLD<=conf<=1
            or type(stamp) not in (int,float) or not math.isfinite(stamp)
            or not -.1<=now-stamp<=.5):
            return None,"invalid/uncertain/stale"
        command,hand=MOTIONS[aid]
        return {"command":command,"hand":hand,"hand_y":.35},None
    except (ValueError,TypeError,OverflowError): return None,"bad packet"

if __name__=="__main__":
    import simulate
    print("MuJoCo dynamic gesture simulation only, UDP port 5016. No SDK.",flush=True)
    try: simulate.run(address=SIM_ADDRESS,packet_check=check)
    except KeyboardInterrupt: pass
