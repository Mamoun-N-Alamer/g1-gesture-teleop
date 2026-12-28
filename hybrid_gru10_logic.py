"""Independent 10 Hz hybrid candidate selection. NO SDK or network calls.

Conservative starting parameters for a preview, not a safety supervisor.
"""
from dataclasses import dataclass
import math

import numpy as np

from gru10_features import FRAMES, SDK, observed
from sdk_gesture_profile import SDK_ACTIONS

STATIC_STILL_MAX = .25
DYNAMIC_MOTION_MIN = .55
DYNAMIC_RECENT_MIN = .20
STATIC_HOLD = .40
STATIC_COUNT = 5
DYNAMIC_HOLD = .09
DYNAMIC_COUNT = 2
REARM_TIME = .60
MAX_GAP = .25
KEYS = [0,4,8,12,16,20]


@dataclass(frozen=True)
class Choice:
    action_id: int
    confidence: float
    source: str
    label: str

    @property
    def name(self):
        return SDK_ACTIONS[self.action_id]


@dataclass(frozen=True)
class Decision:
    candidate: Choice | None
    event: Choice | None
    reason: str
    latch: int | None
    recent: float | None
    full: float | None


def motion_range(raw, n, minimum):
    """Motion range in palm lengths; use robust 10th–90th percentile extent
    of observed wrist and fingertip x/y, avoiding depth and absent slots.
    A missing recent observation or unstable identity fails closed.
    """
    if raw is None:
        return None
    mask=observed(raw)
    current=np.flatnonzero(mask[-1])
    if not len(current):
        return None
    window=raw[-n:]
    visible=mask[-n:]
    # Tracking count and identity must be consistent for the recent segment.
    good=np.all(visible==mask[-1], axis=1)
    if np.count_nonzero(good)<minimum:
        return None
    out=[]
    for slot in current:
        p=window[good,slot]
        scales=np.linalg.norm(p[:,9,:2]-p[:,0,:2],axis=1)
        scale=float(np.median(scales))
        if not np.isfinite(scale) or scale<.003:
            return None
        selected=p[:,KEYS,:2]
        delta=np.percentile(selected,90,axis=0)-np.percentile(selected,10,axis=0)
        out.append(float(np.max(np.linalg.norm(delta,axis=1))/scale))
    return max(out)


def tracked(raw, hands):
    if raw is None or hands not in (1,2):
        return False
    mask=observed(raw)
    if int(mask[-1].sum())!=hands:
        return False
    return np.count_nonzero(np.all(mask==mask[-1],axis=1))>=14


def top_prediction(model, raw):
    """Raw model top-1, confidence and top-1/top-2 margin."""
    if raw is None:
        return "waiting",0.,0.
    p=np.asarray(model.predict(raw))
    if p.shape!=(len(model.classes),) or not np.isfinite(p).all() or len(p)<2:
        return "uncertain",0.,0.
    i,j=np.argsort(p)[-2:][::-1]
    return str(model.classes[i]),float(p[i]),float(p[i]-p[j])


class HybridGate:
    """One event per intentional hold, followed by explicit neutral re-arm.

    An event is a display/log candidate ONLY, never authorization.
    """
    def __init__(self, dynamic_threshold=.80, margin=.10):
        if not .5<=dynamic_threshold<=1 or not 0<=margin<=1:
            raise ValueError("invalid dynamic threshold or margin")
        self.threshold=dynamic_threshold
        self.margin=margin
        self.last=None
        self.pending=None
        self.started=None
        self.count=0
        self.latch=None
        self.neutral_since=None

    def _reset_pending(self):
        self.pending=None
        self.started=None
        self.count=0

    def step(self,now,raw,hands,static,label,confidence,margin,mapping):
        if (not math.isfinite(now) or (self.last is not None and now<=self.last)):
            self._reset_pending()
            self.neutral_since=None
            return Decision(None,None,"invalid timestamp",self.latch,None,None)
        if self.last is not None and now-self.last>MAX_GAP:
            self._reset_pending()
            self.neutral_since=None
        self.last=now
        recent=motion_range(raw,5,4)
        dynamic_recent=motion_range(raw,8,5)
        full=motion_range(raw,FRAMES,14)
        chosen=None
        reason="waiting for 20 fresh slots" if raw is None else "no accepted command"
        mapped=mapping.get(label,label)
        if raw is not None and mapped in SDK:
            required=2 if mapped in ("hands_up","clap") else 1
            if (hands==required and tracked(raw,required) and
                math.isfinite(confidence) and confidence>=self.threshold and
                math.isfinite(margin) and margin>=self.margin and
                full is not None and full>=DYNAMIC_MOTION_MIN and
                dynamic_recent is not None and dynamic_recent>=DYNAMIC_RECENT_MIN):
                chosen=Choice(SDK[mapped][0],confidence,"GRU",label)
            else:
                reason="dynamic rejected: confidence, tracking or movement"
        if chosen is None and static is not None and raw is not None and hands in (1,2):
            if recent is not None and recent<=STATIC_STILL_MAX:
                chosen=Choice(static.action_id,static.confidence,"MLP","static")
            else:
                reason="static blocked while moving or tracking uncertain"
        if self.latch is not None:
            # A new action cannot replace a held one. Actual neutral is a
            # consistently unmapped quiet pose or no visible hands.
            neutral=(raw is not None and chosen is None and static is None and
                     (hands==0 or (recent is not None and recent<=STATIC_STILL_MAX)))
            if neutral:
                if self.neutral_since is None:
                    self.neutral_since=now
                elif now-self.neutral_since>=REARM_TIME-1e-9:
                    self.latch=None
                    self.neutral_since=None
            else:
                self.neutral_since=None
            self._reset_pending()
            if self.latch is not None:
                return Decision(chosen,None,"latched: return to neutral",self.latch,recent,full)
            return Decision(None,None,"re-armed",None,recent,full)
        if chosen is None:
            self._reset_pending()
            return Decision(None,None,reason,None,recent,full)
        key=(chosen.action_id,chosen.source,chosen.label)
        if self.pending!=key:
            self.pending=key
            self.started=now
            self.count=1
        else:
            self.count+=1
        hold,count=(DYNAMIC_HOLD,DYNAMIC_COUNT) if chosen.source=="GRU" else (STATIC_HOLD,STATIC_COUNT)
        if self.count>=count and now-self.started>=hold-1e-9:
            self.latch=chosen.action_id
            self.neutral_since=None
            self._reset_pending()
            return Decision(chosen,chosen,"candidate event",self.latch,recent,full)
        return Decision(chosen,None,f"confirming {chosen.source} {self.count}/{count}",None,recent,full)


class TrialMeter:
    """Operator-labelled continuous-window audit; no videos or landmarks.

    A trial scores a hit if the intended motion wins above threshold and
    with adequate one-/two-hand tracking. Neutral trials count ANY accepted
    non-neutral prediction (even if unmapped). This is not the offline
    clip-level score or a robot safety certification.
    """
    def __init__(self,label,start,threshold):
        self.label=label
        self.start=start
        self.threshold=threshold
        self.samples=0
        self.usable=0
        self.accepted={}
        self.first_hit=None
        self.events=[]
        self.peak={}
    def add(self,now,raw,hands,label,confidence,event):
        self.samples+=1
        if event is not None:
            self.events.append({"time_s":round(now-self.start,3),"id":event.action_id,
                                "source":event.source,"confidence":round(event.confidence,4)})
        if not tracked(raw,hands):
            return
        self.usable+=1
        self.peak[label]=max(float(confidence),self.peak.get(label,0.))
        if label!="neutral" and confidence>=self.threshold:
            self.accepted[label]=self.accepted.get(label,0)+1
            if label==self.label and self.first_hit is None:
                self.first_hit=round(now-self.start,3)
    def result(self):
        usable=self.usable>=5
        hit=(not self.accepted) if self.label=="neutral" else self.first_hit is not None
        return {"expected":self.label,"sampled_windows":self.samples,
                "usable_tracked_windows":self.usable,"valid":usable,
                "success":bool(hit) if usable else None,
                "accepted_motion_labels":self.accepted,"peak_confidence":self.peak,
                "first_correct_s":self.first_hit,"candidate_events":self.events}
