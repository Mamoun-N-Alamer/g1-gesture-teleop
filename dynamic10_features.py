"""Time-aligned 10 Hz hand-motion features and safe candidate-only inference."""
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
from hagrid33_features import valid_points, palm_scale

HERE = Path(__file__).resolve().parent
MODEL = HERE / "dataset_experiments/dynamic10_model/dynamic10_mlp.npz"
SCHEMA = "g1_dynamic10_xy_v1"
CLASSES = ("clap", "hands_up", "high_wave", "neutral")
SDK_IDS = {"clap": 17, "hands_up": 15, "high_wave": 26}
FRAMES = 16
FPS = 10
WINDOW = (FRAMES - 1) / FPS
MAX_GAP = .26
MIN_REAL = 12
CHANNELS = 23
FEATURES = FRAMES * CHANNELS + CHANNELS * 4
THRESHOLD = .88

def pack(hands):
    """Sort on image x; require every detected hand to be valid."""
    if len(hands) not in (1,2):
        return None
    pts = [valid_points(h) for h in hands]
    if any(p is None for p in pts):
        return None
    return np.stack(sorted(pts,key=lambda p: float(p[[0,5,9,13,17],0].mean())))

def resample(times, frames):
    """Interpolate only timestamp jitter, not missing long intervals."""
    t = np.asarray(times,dtype=float)
    a = np.asarray(frames,dtype=float)
    if (t.ndim != 1 or len(t) < MIN_REAL or a.shape not in
            ((len(t),1,21,2),(len(t),2,21,2)) or not np.isfinite(t).all()
            or not np.isfinite(a).all()):
        return None
    dt = np.diff(t)
    if min(dt) <= 0 or max(dt) > MAX_GAP or t[-1]-t[0] < WINDOW-1e-7:
        return None
    grid = t[-1] - WINDOW + np.arange(FRAMES)/FPS
    if np.count_nonzero(t >= grid[0]-1e-7) < MIN_REAL:
        return None
    flat = a.reshape(len(t),-1)
    return np.stack([np.interp(grid,t,c) for c in flat.T],axis=-1).reshape(FRAMES,*a.shape[1:])

def signals(sequence):
    a=np.asarray(sequence,dtype=float)
    if a.shape not in ((FRAMES,1,21,2),(FRAMES,2,21,2)) or not np.isfinite(a).all():
        raise ValueError("invalid 10 Hz sequence")
    n=a.shape[1]
    wrist=a[:,:,0]
    center=a[:,:,[0,5,9,13,17]].mean(axis=2)
    scale=np.linalg.norm(a[:,:,[5,9,13,17]]-wrist[:,:,None,:],axis=-1).mean(axis=-1)
    if np.min(scale) < .002:
        raise ValueError("invalid hand scale")
    s=np.median(scale,axis=0)
    heading=a[:,:,9]-wrist
    heading=heading / np.maximum(np.linalg.norm(heading,axis=-1,keepdims=True),.002)
    openness=np.linalg.norm(a[:,:,[8,12,16,20]]-wrist[:,:,None,:],axis=-1).mean(axis=-1)/scale
    out=[]
    for i in range(2):
        if i>=n:
            out.append(np.zeros((FRAMES,10)))
            continue
        wr=(wrist[:,i]-wrist[0,i])/s[i]
        ce=(center[:,i]-center[0,i])/s[i]
        out.append(np.column_stack((np.ones(FRAMES),wr,ce,heading[:,i],
                              openness[:,i],np.log(scale[:,i]/s[i]),np.linalg.norm(
                                  a[:,i,8]-a[:,i,20],axis=-1)/scale[:,i])))
    if n==2:
        diff=(center[:,1]-center[:,0])/np.mean(s)
        pair=np.column_stack((diff,np.linalg.norm(diff,axis=-1)))
    else:
        pair=np.zeros((FRAMES,3))
    return np.clip(np.concatenate((*out,pair),axis=1),-15,15)

def features(sequence):
    z=signals(sequence)
    return np.concatenate((z.ravel(),z.mean(0),z.std(0),np.ptp(z,axis=0),z[-1]-z[0])).astype(np.float32)

def turns(x, step):
    anchor=x[0]; last=0; changes=0
    for v in x[1:]:
        if abs(v-anchor)>=step:
            d=1 if v>anchor else -1
            changes+=int(last!=0 and d!=last)
            anchor=v; last=d
    return changes

def motion_gate(label, sequence):
    """Independent conservative rejection: a static pose is never a motion."""
    z=signals(sequence)
    n=sequence.shape[1]
    if label=="high_wave" and n==1:
        # Both wrist/center translation AND rotation-only waving are eligible.
        return any(np.ptp(z[:,i])>=amp and turns(z[:,i],step)>=2
                   for i,amp,step in ((1,.45,.16),(3,.45,.16),(5,.40,.13)))
    if label=="clap" and n==2:
        distance=z[:,22]
        k=int(np.argmin(distance))
        return (2<=k<=FRAMES-3 and max(distance[:k])-distance[k]>=.55
                and max(distance[k+1:])-distance[k]>=.55
                and np.ptp(z[:,3])>=.32 and np.ptp(z[:,13])>=.32)
    if label=="hands_up" and n==2:
        return all(z[-1,i]-z[0,i] <= -.75 for i in (2,12))
    return False

class TemporalMLP:
    def __init__(self,path=MODEL):
        with np.load(path,allow_pickle=False) as d:
            if str(d["schema"])!=SCHEMA:
                raise ValueError("unsupported dynamic model schema")
            self.classes=tuple(str(x) for x in d["classes"])
            self.mean=d["mean"]; self.scale=d["scale"]
            self.weights=[d[f"w{i}"] for i in range(3)]
            self.biases=[d[f"b{i}"] for i in range(3)]
            self.origin=str(d["origin"])
        dims=(FEATURES,96,48,len(CLASSES))
        if (self.classes!=CLASSES or self.mean.shape!=(FEATURES,)
            or self.scale.shape!=(FEATURES,) or np.any(self.scale<=0)
            or any(w.shape!=(dims[i],dims[i+1]) or b.shape!=(dims[i+1],)
                   for i,(w,b) in enumerate(zip(self.weights,self.biases)))
            or not all(np.isfinite(x).all() for x in (self.mean,self.scale,*self.weights,*self.biases))):
            raise ValueError("invalid dynamic model")
    def predict(self,sequence):
        x=((features(sequence)-self.mean)/self.scale).astype(np.float32)
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            x=x@w+b
            if i<2: x=np.maximum(x,0)
        p=np.exp(x-x.max()); p/=p.sum()
        k=int(p.argmax())
        return self.classes[k],float(p[k])

@dataclass(frozen=True)
class Event:
    label: str
    probability: float
    @property
    def action_id(self): return SDK_IDS[self.label]

class Recognizer:
    """Rolling real-time window; no SDK or network calls. One event per onset."""
    def __init__(self,model,threshold=THRESHOLD):
        if not math.isfinite(threshold) or not .70<=threshold<=1:
            raise ValueError("threshold must be in [.70,1]")
        self.model=model; self.threshold=threshold
        self.samples=deque(); self.last=None
        self.candidate=None; self.confirm=0; self.latched=False
        self.neutral_since=None; self.cooldown_until=-math.inf
        self.status="Collecting"; self.score=0.
    def reset(self):
        self.samples.clear(); self.candidate=None; self.confirm=0
        self.neutral_since=None; self.status="Collecting"; self.score=0.
        # A tracking gap never re-arms a fired event. Require reliable neutral.
    def update(self,hands,now):
        if not math.isfinite(now) or (self.last is not None and now<=self.last):
            self.reset(); return None
        gap=self.last is not None and now-self.last>MAX_GAP
        self.last=now
        a=pack(hands)
        if gap or a is None or (self.samples and a.shape!=self.samples[-1][1].shape):
            self.reset()
        if a is None: return None
        self.samples.append((now,a))
        while len(self.samples)>1 and self.samples[1][0]<=now-WINDOW+1e-8:
            self.samples.popleft()
        if len(self.samples)<MIN_REAL: return None
        seq=resample([x[0] for x in self.samples],[x[1] for x in self.samples])
        if seq is None: return None
        label,score=self.model.predict(seq)
        active=label in SDK_IDS and score>=self.threshold and motion_gate(label,seq)
        self.status=label if active else "neutral / uncertain"
        self.score=score
        if not active:
            self.candidate=None; self.confirm=0
            # Only confident neutral, not arbitrary uncertainty, rearms.
            if label=="neutral" and score>=self.threshold:
                if self.neutral_since is None: self.neutral_since=now
                if now-self.neutral_since>=.5 and now>=self.cooldown_until:
                    self.latched=False
            else:
                self.neutral_since=None
            return None
        self.neutral_since=None
        self.confirm=self.confirm+1 if self.candidate==label else 1
        self.candidate=label
        if self.confirm>=2 and not self.latched and now>=self.cooldown_until:
            self.latched=True; self.cooldown_until=now+2.5
            return Event(label,score)
        return None
