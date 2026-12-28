#!/usr/bin/env python3
"""Preview genuine ai-forever/dynamic_gestures with a 10 Hz G1 camera adapter.
No physical commands and no UDP. Original models/tracker/action rules are used.
"""
import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import math
import sys
import time

import cv2
import numpy as np
from camera_source import add_camera_arguments, open_source

HERE=Path(__file__).resolve().parent
UPSTREAM=HERE/"dataset_experiments/upstream_dynamic"
PIN="557a836bf82fce8d36494d0c17e95ca236f5611c"

class LandmarkBoxes:
    """Optional proposal adapter. Classifier and tracker remain upstream."""
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions,vision
        self.mp=mp
        self.detector=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HERE/"hand_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE,num_hands=2,
            min_hand_detection_confidence=.35,min_hand_presence_confidence=.35))
    def __call__(self,frame):
        rgb=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        hands=self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb)).hand_landmarks
        h,w=frame.shape[:2]; boxes=[]
        for hand in hands:
            a=np.array([[p.x*w,p.y*h] for p in hand])
            if a.shape!=(21,2) or not np.isfinite(a).all(): continue
            lo=a.min(0);hi=a.max(0);margin=(hi-lo)*.10
            box=np.r_[np.maximum([0,0],lo-margin),np.minimum([w-1,h-1],hi+margin)].astype(int)
            if min(box[2:]-box[:2])>=5: boxes.append(box)
        # A unit association weight, not a calibrated classifier probability.
        return np.asarray(boxes,dtype=int).reshape(-1,4),np.ones(len(boxes),dtype=float)
    def close(self): self.detector.close()

class ClippedBoxes:
    """Prevent bad boxes/crops at image edges; wraps the original ONNX detector."""
    def __init__(self,detector): self.detector=detector
    def __call__(self,frame):
        boxes,scores=self.detector(frame)
        if not len(boxes):return np.empty((0,4),dtype=int),np.empty(0)
        h,w=frame.shape[:2]
        boxes=np.asarray(boxes).copy()
        boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,w-1)
        boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,h-1)
        valid=(boxes[:,2]-boxes[:,0]>=5)&(boxes[:,3]-boxes[:,1]>=5)
        return boxes[valid].astype(int),np.asarray(scores)[valid]

@dataclass(frozen=True)
class UpstreamEvent:
    track: int
    name: str

LEFT={"SWIPE_LEFT","SWIPE_LEFT2","SWIPE_LEFT3"}
RIGHT={"SWIPE_RIGHT","SWIPE_RIGHT2","SWIPE_RIGHT3"}
UP={"SWIPE_UP","SWIPE_UP2","SWIPE_UP3","FAST_SWIPE_UP"}

class CandidateMap:
    """Explicit demo triggers, not native gesture classes or motion execution."""
    def __init__(self):
        self.last={}
        self.cooldown={}
    def update(self,event,now):
        e=event.name
        # One deliberate upward swipe requests the existing both-hands-up preset.
        if e in UP:
            candidate=(15,"hands up")
        elif e in LEFT|RIGHT:
            side="left" if e in LEFT else "right"
            prev=self.last.get(event.track)
            self.last[event.track]=(side,now)
            if prev and prev[0]!=side and .15<=now-prev[1]<=3.5:
                candidate=(26,"high wave")
                self.last.pop(event.track,None)
            else:return None
        else:return None
        aid,name=candidate
        if now-self.cooldown.get(aid,-math.inf)<2.5:return None
        self.cooldown[aid]=now
        return candidate

class UpstreamPipeline:
    def __init__(self,root=UPSTREAM,source="mediapipe",profile="10fps"):
        root=Path(root).resolve()
        if not (root/"main_controller.py").is_file(): raise FileNotFoundError("Run scripts/setup_upstream_dynamic.sh first")
        for f in ("hand_detector.onnx","crops_classifier.onnx"):
            if not (root/"models"/f).is_file(): raise FileNotFoundError(root/"models"/f)
        sys.path.insert(0,str(root))
        import main_controller
        from utils import targets
        from utils.action_controller import Deque as OriginalDeque
        from onnx_models import OnnxModel
        import onnxruntime as ort
        if Path(main_controller.__file__).resolve().parent!=root:
            raise RuntimeError("conflicting upstream Python import")
        self.targets=targets
        self.now=0.;self.last=None;self.missing_since=None;self.seen_drag=set()
        self.source=source;self.profile=profile;self.mp_boxes=None
        # Fix provider-options mismatch under newer ONNX Runtime and bound CPU threads.
        def provider():
            s=ort.SessionOptions();s.intra_op_num_threads=2;s.inter_op_num_threads=1
            return s,[{}],["CPUExecutionProvider"]
        OnnxModel.get_onnx_provider=staticmethod(provider)
        parent=self
        class LowRateDeque(OriginalDeque):
            def __init__(self,maxlen=30,min_frames=20):
                super().__init__(maxlen,min_frames)
                self.min_absolute_distance=.8
                self.last_observed=None
            def append(self,hand):
                now=parent.now
                if self.last_observed is not None and now-self.last_observed>.48:
                    self.clear();self.action_deque.clear();self.action=None
                if hand.bbox is not None:self.last_observed=now
                # Expire by capture/arrival time as well as frame count.
                while len(self._deque) and now-getattr(self._deque[0],"_g1_time",now)>2.6:
                    self._deque.pop(0)
                hand._g1_time=now
                super().append(hand)
            def check_duration(self,start_index,min_frames=None):
                if start_index is None:return False
                if min_frames is not None:min_frames=max(2,math.ceil(min_frames/3))
                return super().check_duration(start_index,min_frames)
            def check_duration_max(self,start_index,max_frames=10):
                if start_index is None:return False
                return super().check_duration_max(start_index,max(2,math.ceil(max_frames/3)))
        main_controller.Deque=LowRateDeque if profile=="10fps" else OriginalDeque
        params=dict(max_age=5,min_hits=1,iou_threshold=.08,maxlen=24,min_frames=4) if profile=="10fps" else {}
        self.controller=main_controller.MainController(str(root/"models/hand_detector.onnx"),
                    str(root/"models/crops_classifier.onnx"),**params)
        if source=="mediapipe":
            self.mp_boxes=LandmarkBoxes()
            self.controller.detection_model=self.mp_boxes
        else:self.controller.detection_model=ClippedBoxes(self.controller.detection_model)
    def reset(self):
        self.controller.tracks.clear();self.controller.frame_count=0
        self.last=None;self.missing_since=None;self.seen_drag.clear()
    def step(self,frame,now):
        if not math.isfinite(now):raise ValueError("nonfinite camera timestamp")
        if self.last is not None and (now<=self.last or now-self.last>.48):self.reset()
        self.last=self.now=now
        boxes,ids,labels=self.controller(frame)
        if boxes is None or not len(boxes):
            if self.missing_since is None:self.missing_since=now
            elif now-self.missing_since>.48:
                self.controller.tracks.clear();self.seen_drag.clear()
        else:self.missing_since=None
        events=[]
        active={int(t["tracker"].id)+1 for t in self.controller.tracks}
        self.seen_drag.intersection_update(active)
        # Actual upstream event values; do not create an event on a stale/missing track.
        if boxes is not None:
            for tr in self.controller.tracks:
                hand_history=tr["hands"];a=hand_history.action;ident=int(tr["tracker"].id)+1
                if a is None or tr["tracker"].time_since_update!=0:continue
                name=a.name
                if name.startswith("DRAG"):
                    if ident not in self.seen_drag:
                        events.append(UpstreamEvent(ident,name));self.seen_drag.add(ident)
                    continue # keep upstream drag state until its drop
                events.append(UpstreamEvent(ident,name));hand_history.action=None
                self.seen_drag.discard(ident)
        observations=[]
        if boxes is not None:
            for box,tid,label in zip(boxes,ids,labels):
                observations.append((box,int(tid),self.targets[int(label)] if label is not None else "tracking"))
        return observations,events
    def close(self):
        if self.mp_boxes is not None:self.mp_boxes.close()

def gif_frames(path,fps):
    from PIL import Image,ImageSequence
    t=0.;next_at=0.
    with Image.open(path) as im:
        for frame in ImageSequence.Iterator(im):
            dt=frame.info.get("duration",70)/1000
            if t+1e-7>=next_at:
                while next_at<=t+1e-7:next_at+=1/fps
                yield cv2.cvtColor(np.array(frame.convert("RGB")),cv2.COLOR_RGB2BGR),t
            t+=dt

def replay(args,pipeline):
    # Repository demo GIFs already contain overlays and are already mirrored.
    for path in args.replay:
        pipeline.reset();n=det=0;events=[];elapsed=[]
        for frame,t in gif_frames(path,args.fps):
            start=time.perf_counter();obs,out=pipeline.step(frame,t)
            elapsed.append((time.perf_counter()-start)*1000);n+=1;det+=bool(obs)
            events.extend((round(t,2),e.name) for e in out)
        print(f"{path.name}: tracked {det}/{n}, mean {np.mean(elapsed):.1f} ms, events {events}",flush=True)

def preview(args,pipeline):
    source=open_source(args)
    clock=deque(maxlen=30);next_at=None;show_until=0.;last_text="No event";sdk_text="No SDK candidate"
    mapping=CandidateMap()
    try:
        while True:
            frame=source.read();now=time.monotonic()
            if args.camera!="g1-sdk":
                if next_at is None:next_at=now
                if now<next_at-.002:
                    if cv2.waitKey(1)&255==ord("q"):break
                    continue
                next_at+=1/args.fps
                if next_at<now:next_at=now+1/args.fps
            clock.append(now);rate=(len(clock)-1)/(clock[-1]-clock[0]) if len(clock)>1 else 0.
            frame=cv2.flip(frame,1) # matches upstream demo's input convention
            start=time.perf_counter();obs,events=pipeline.step(frame,now)
            ms=(time.perf_counter()-start)*1000
            for event in events:
                last_text=event.name;show_until=now+1.5
                candidate=mapping.update(event,now)
                sdk_text=f"SDK preview: {candidate[1]} ({candidate[0]})" if candidate else "No SDK mapping"
                print(f"UPSTREAM {event.name} track={event.track} | {sdk_text}",flush=True)
            if now>show_until:last_text="No event";sdk_text="No SDK candidate"
            for box,ident,label in obs:
                x0,y0,x1,y1=map(int,box)
                cv2.rectangle(frame,(x0,y0),(x1,y1),(100,220,255),2)
                cv2.putText(frame,f"{ident}: {label}",(x0,max(20,y0-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,(100,220,255),2)
            h,w=frame.shape[:2];cv2.rectangle(frame,(0,0),(w,min(h,84)),(10,10,10),-1)
            for i,(line,color) in enumerate(((f"UPSTREAM: {last_text}",(100,240,150)),(sdk_text,(220,220,220)),
                          (f"{rate:.1f} FPS | {ms:.0f} ms | {args.detector_source} boxes | preview only | q",(220,220,220)))):
                cv2.putText(frame,line,(8,24+i*25),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
            cv2.imshow("HaGRID upstream dynamic (NO ROBOT MOTION)",frame)
            if cv2.waitKey(1)&255==ord("q"):break
    finally:
        source.close();cv2.destroyAllWindows()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=UPSTREAM)
    p.add_argument("--profile",choices=("10fps","original"),default="10fps")
    p.add_argument("--detector-source",choices=("mediapipe","onnx"),default="mediapipe")
    p.add_argument("--fps",type=float,default=10.)
    p.add_argument("--replay",type=Path,nargs="+",help="replay already-mirrored upstream GIF demos (no camera)")
    add_camera_arguments(p,allow_sdk=True)
    a=p.parse_args()
    if not math.isfinite(a.fps) or not 1<=a.fps<=30:p.error("--fps must be 1–30")
    pipe=UpstreamPipeline(a.upstream,a.detector_source,a.profile)
    try:
        if a.replay:replay(a,pipe)
        else:preview(a,pipe)
    except KeyboardInterrupt:pass
    finally:pipe.close()
if __name__=="__main__":main()
