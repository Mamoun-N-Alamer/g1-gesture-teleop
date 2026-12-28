"""Simulation-only disambiguation of MLP mute vs upright index (no training).

A hand-only model cannot reliably distinguish pointing up from shushing.
Use reflected inference for the ambiguous mute class only, plus local
face proximity and one-index geometry. Never override another MLP class.
When geometry alone assists, the mute score is not a point probability.
No images or face data are stored.
"""
import math

import numpy as np
from sdk_gesture_profile import Candidate


def upright_index(points, width, height, relaxed=False):
    """Conservative, scale-independent 2D evidence for one raised index."""
    p=np.asarray(points,dtype=float)
    if (p.shape!=(21,2) or not np.isfinite(p).all() or
        np.any(p<0) or np.any(p>1) or width<=0 or height<=0):
        return False
    p=p*np.array([width,height])
    palm=float(np.mean(np.linalg.norm(p[[5,9,13,17]]-p[0],axis=1)))
    if palm<8:
        return False
    index=p[5:9]
    vector=index[-1]-index[0]
    extent=float(np.linalg.norm(vector))
    path=float(np.linalg.norm(np.diff(index,axis=0),axis=1).sum())
    if extent<(.50 if relaxed else .65)*palm or path<=0 or extent/path<(.88 if relaxed else .94):
        return False
    unit=vector/extent
    if -unit[1]<(.55 if relaxed else .75):  # the "one" pose, not arbitrary sideways pointing
        return False
    # Even knuckles of the folded fingers must be well below the raised tip.
    other=p[[4,12,16,20] if relaxed else [4,9,10,11,12,13,14,15,16,17,18,19,20]]
    clearance=float(np.min((index[-1]-other)@unit))
    if clearance<(.12 if relaxed else .20)*palm:
        return False
    # Reject two extended fingers even if the index is much longer.
    for base in (9,13,17):
        reach=float((p[base+3]-p[base])@unit)
        if reach>(.78 if relaxed else .65)*extent:
            return False
    return True


def away_from_face(points, width, height, faces):
    """Reject unknown/multiple faces or proximity to the single detected face."""
    boxes=np.asarray(faces,dtype=float)
    if boxes.shape!=(1,4) or not np.isfinite(boxes).all():
        return False
    x,y,w,h=boxes[0]
    if w<=0 or h<=0:
        return False
    p=np.asarray(points,dtype=float)*np.array([width,height])
    dx=np.maximum(np.maximum(x-p[:,0],p[:,0]-(x+w)),0)
    dy=np.maximum(np.maximum(y-p[:,1],p[:,1]-(y+h)),0)
    distance=float(np.min(np.hypot(dx,dy)))
    return distance>=.18*max(w,h)


def point_resolution(hands,label,confidence,threshold,width,height,faces,reflected=None):
    """Resolve only a confident single-hand mute result. Never change the raw MLP.

    If reflected inference supports ONE/POINT, a visible distant face lets us
    use that model score without a brittle geometry veto. If face detection
    returns no boxes, require stronger reflected evidence and plausible index
    geometry; this is permitted only by the simulation caller. Near or multiple
    detected faces always veto the assist. Geometry-only requires a distant face.
    """
    if (label!="mute" or len(hands)!=1 or not math.isfinite(confidence)
        or not threshold<=confidence<=1):
        return None,""
    rlabel,rscore=reflected if reflected is not None else ("",0.)
    mirror_point=(rlabel in ("one","point") and math.isfinite(rscore) and threshold<=rscore<=1)
    boxes=np.asarray(faces,dtype=float)
    if boxes.size==0:
        if (mirror_point and rscore>=max(.90,threshold) and
                upright_index(hands[0],width,height,relaxed=True)):
            return Candidate(23,float(rscore)),"Point assist: mirror + index (no face)"
        return None,"Point assist: no face; need strong mirror + index"
    if not away_from_face(hands[0],width,height,boxes):
        return None,"Point assist: face too close or multiple faces"
    if mirror_point:
        return Candidate(23,float(rscore)),"Point assist: reflected MLP point/one"
    if upright_index(hands[0],width,height,relaxed=True):
        return Candidate(23,float(confidence)),"Point assist: raised index (mute score)"
    return None,"Point assist: index shape unclear; mirror not point"


def resolve_point(hands,label,confidence,threshold,width,height,faces,reflected=None):
    """Candidate-only interface for unit tests and callers."""
    return point_resolution(hands,label,confidence,threshold,width,height,faces,reflected)[0]


class PointAssist:
    def __init__(self):
        # OpenCV's bundled frontal-face cascade, loaded once, no new downloads.
        import cv2
        self.cv=cv2
        directory=getattr(getattr(cv2,"data",None),"haarcascades",None)
        self.detector=cv2.CascadeClassifier()
        from pathlib import Path
        filename="haarcascade_frontalface_default.xml"
        paths=[Path(directory)/filename] if directory else []
        paths += [Path("/usr/share/opencv4/haarcascades")/filename,
                  Path("/usr/share/opencv/haarcascades")/filename]
        for path in paths:
            if path.is_file():
                try:
                    if self.detector.load(str(path)):
                        break
                except cv2.error:
                    continue

    def assist(self, frame, hands, label, confidence, threshold, reflected=None):
        if label!="mute" or len(hands)!=1 or confidence<threshold:
            return None,""
        h,w=frame.shape[:2]
        if self.detector.empty():
            candidate,status=point_resolution(hands,label,confidence,threshold,w,h,[],reflected)
            return candidate,status if candidate is not None else "Point assist: face cascade unavailable; mirror not accepted"
        cv=self.cv
        # Use only the current sampled frame (no stale face boxes).
        scale=min(1.,480./w)
        small=cv.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA) if scale<1 else frame
        gray=cv.equalizeHist(cv.cvtColor(small,cv.COLOR_BGR2GRAY))
        try:
            boxes=self.detector.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(35,35))
        except cv.error:
            candidate,status=point_resolution(hands,label,confidence,threshold,w,h,[],reflected)
            return candidate,status if candidate is not None else "Point assist: face detection unavailable; mirror not accepted"
        faces=np.asarray(boxes,dtype=float).reshape(-1,4)
        faces=faces/np.array([small.shape[1]/w,small.shape[0]/h]*2)
        return point_resolution(hands,label,confidence,threshold,w,h,faces,reflected)
