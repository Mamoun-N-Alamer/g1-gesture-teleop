"""Dedicated loopback-only MuJoCo gesture transport; not a Unitree SDK protocol.
The historic wave-only mode remains the default for transport classes.
"""
import json
import math
import re
import socket
import time
import uuid

ADDRESS=("127.0.0.1",5018)
KIND="hybrid_gru10_mujoco_wave_v1"
ACK_KIND=KIND+"_ack"
MIN_CONFIDENCE=.80
MAX_BYTES=512
MAX_AGE=.50
ACK_WAIT=1.0
SESSION_PATTERN=re.compile(r"[0-9a-f]{32}")
# Existing, physics-tested simulator trajectories only. Do not map unsupported
# SDK IDs to unrelated motions; these are not manufacturer trajectory files.
STATIC_MOTIONS={
    15:("HANDS_UP","BOTH"),
    17:("CLAP","BOTH"),
    19:("HUG","BOTH"),
    20:("HEART","BOTH"),
    23:("POINT","RIGHT"),
    99:("STOP","BOTH"),  # return to simulated rest, not physical release/E-stop
}
WAVE_MOTION=("WAVE","RIGHT")


def motion_for(action_id, source, label, include_static=False):
    if type(action_id) is not int:
        return None
    if action_id==26 and source=="GRU" and label=="wave":
        return WAVE_MOTION
    if include_static and source=="MLP" and label=="static":
        return STATIC_MOTIONS.get(action_id)
    return None


def _session(value):
    return isinstance(value,str) and SESSION_PATTERN.fullmatch(value) is not None


def _num(value):
    return type(value) in (int,float) and math.isfinite(value)


def packet(session,seq,confidence,stamp,action_id=26,source="GRU",label="wave"):
    return json.dumps({"kind":KIND,"session":session,"seq":seq,
                       "action_id":action_id,"source":source,"label":label,
                       "confidence":float(confidence),"timestamp":float(stamp)},
                      separators=(",",":"),allow_nan=False).encode("utf-8")


def validate(data,peer,now,include_static=False):
    """Accept only explicitly supported gesture IDs on localhost."""
    if not isinstance(peer,tuple) or len(peer)<2 or peer[0]!=ADDRESS[0]:
        return None,"non-loopback peer"
    if not isinstance(data,bytes) or len(data)>MAX_BYTES:
        return None,"oversized or non-byte packet"
    try:
        msg=json.loads(data)
        fields={"kind","session","seq","action_id","source","label","confidence","timestamp"}
        if not isinstance(msg,dict) or set(msg)!=fields or msg["kind"]!=KIND:
            return None,"not hybrid simulator protocol"
        if (not _session(msg["session"]) or type(msg["seq"]) is not int or
            not 1<=msg["seq"]<2**53 or
            motion_for(msg["action_id"],msg["source"],msg["label"],include_static) is None):
            return None,"unsupported gesture, source or malformed event"
        if (not _num(msg["confidence"]) or not MIN_CONFIDENCE<=msg["confidence"]<=1 or
            not _num(msg["timestamp"]) or not _num(now) or not -.05<=now-msg["timestamp"]<=MAX_AGE):
            return None,"uncertain, malformed or stale event"
        return msg,None
    except (ValueError,TypeError,OverflowError,UnicodeDecodeError):
        return None,"malformed JSON"


def ack(msg,status):
    return json.dumps({"kind":ACK_KIND,"session":msg["session"],"seq":msg["seq"],
                       "status":status},separators=(",",":")).encode("utf-8")


def read_ack(data,session):
    if len(data)>MAX_BYTES:
        return None
    try:
        msg=json.loads(data)
        if (not isinstance(msg,dict) or set(msg)!={"kind","session","seq","status"}
            or msg["kind"]!=ACK_KIND or msg["session"]!=session or
            type(msg["seq"]) is not int or msg["status"] not in ("started","busy","duplicate","not_started")):
            return None
        return msg
    except (ValueError,TypeError,UnicodeDecodeError):
        return None


class WaveSender:
    """Nonblocking local sender, one packet per confirmed event, never retry."""
    def __init__(self,include_static=False):
        self.include_static=include_static
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        try:
            self.sock.connect(ADDRESS)
            self.sock.setblocking(False)
        except BaseException:
            self.sock.close()
            raise
        self.session=uuid.uuid4().hex
        self.seq=0
        self.pending={}
        self.status="SIM: waiting for confirmed gesture" if include_static else "SIM WAVE: waiting for recognized wave"

    def send_event(self,event):
        if (event is None or motion_for(event.action_id,event.source,event.label,self.include_static) is None or
            not _num(event.confidence) or
            not MIN_CONFIDENCE<=event.confidence<=1):
            return False
        now=time.monotonic()
        self.seq+=1
        try:
            self.sock.send(packet(self.session,self.seq,event.confidence,now,
                                  event.action_id,event.source,event.label))
        except (OSError,ValueError) as exc:
            self.status=f"SIM send failed: {exc}"
            print(self.status,flush=True)
            return False
        self.pending[self.seq]=now
        self.status=f"SIM {event.name} sent #{self.seq}; awaiting ACK"
        print(self.status,flush=True)
        return True

    def poll(self):
        while True:
            try:
                data=self.sock.recv(MAX_BYTES+1)
            except BlockingIOError:
                break
            except OSError:
                self.pending.clear()
                self.status="SIM unavailable: start simulate_hybrid_gru10.py"
                print(self.status,flush=True)
                break
            msg=read_ack(data,self.session)
            if msg is not None and msg["seq"] in self.pending:
                del self.pending[msg["seq"]]
                self.status=f"SIM ACK #{msg['seq']}: {msg['status']}"
                print(self.status,flush=True)
        now=time.monotonic()
        for seq,stamp in list(self.pending.items()):
            if now-stamp>ACK_WAIT:
                del self.pending[seq]
                self.status=f"SIM no ACK #{seq}; check simulator"
                print(self.status,flush=True)
        return self.status

    def close(self):
        self.sock.close()


class WaveReceiver:
    """ACK only after a supported trajectory is installed or release clears it."""
    def __init__(self,clock=time.monotonic,include_static=False):
        self.clock=clock
        self.include_static=include_static
        self.last_seq={}

    def handle(self,robot,sock,peer,data):
        now=self.clock()
        msg,reason=validate(data,peer,now,self.include_static)
        if msg is None:
            print(f"SIM rejected: {reason}",flush=True)
            return None
        # Entries older than the freshness window cannot affect replay
        # rejection. Retain for longer than MAX_AGE to bound memory.
        self.last_seq={s:v for s,v in self.last_seq.items() if now-v[1]<10.}
        sequence=msg["seq"];session=msg["session"]
        prev=self.last_seq.get(session)
        if prev is not None and sequence<=prev[0]:
            status="duplicate"
        else:
            self.last_seq[session]=(sequence,now)
            command,side=motion_for(msg["action_id"],msg["source"],msg["label"],self.include_static)
            if command=="STOP":
                # A deliberate release may interrupt an active simulation action.
                robot.command(command,side,.35)
                status="started" if not robot.motions else "not_started"
            elif any(robot.data.time<m["end"] for m in robot.motions.values()):
                status="busy"
            else:
                robot.command(command,side,.35)
                slot=side if command in ("POINT","WAVE") else "BODY"
                motion=robot.motions.get(slot)
                status=("started" if motion is not None and motion["name"]==command
                        and motion["side"]==side and motion["start"]==robot.data.time
                        else "not_started")
        try:
            sock.sendto(ack(msg,status),peer)
        except OSError:
            print("SIM ACK could not be sent",flush=True)
        command,side=motion_for(msg["action_id"],msg["source"],msg["label"],self.include_static)
        print(f"SIM {command} {side} #{sequence}: {status} ({msg['confidence']:.0%})",flush=True)
        return status
