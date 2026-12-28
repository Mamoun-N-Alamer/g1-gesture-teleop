#!/usr/bin/env python3
"""Train a 10 Hz temporal MLP. Bootstrap = synthetic motion of real static shapes.
Real mode = timestamped landmarks captured with hagrid_dynamic.py (no images).
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import sklearn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from dynamic10_features import (CLASSES, SCHEMA, FRAMES, FPS, FEATURES, THRESHOLD,
                                MODEL, features, motion_gate, resample)

SPLITS=("train","val","test")
OPEN=("palm","stop","stop_inverted")
STEPS=np.arange(FRAMES)/FPS

def shape_bank(dataset,split):
    x,y,n=[dataset[f"{split}_{k}"] for k in ("x","y","n")]
    bank={}
    for label in np.unique(y):
        v=x[(y==label)&(n==1)]
        if len(v):
            bank[str(label)]=v[:,1:43].reshape(-1,21,2)
    if not all(k in bank for k in OPEN):
        raise ValueError("missing HaGRID source shapes")
    return bank

def sample_shape(rng,bank,open_hand):
    labels=OPEN if open_hand else tuple(k for k in bank if k not in OPEN)
    b=bank[str(rng.choice(labels))]
    p=b[rng.integers(len(b))].astype(float)
    p-=p[0]
    # Align wrist-to-middle-finger base toward image up; vary orientation below.
    phi=-np.pi/2-np.arctan2(p[9,1],p[9,0])
    p=rotate(p,phi)
    if rng.random()<.5: p[:,0]*=-1
    return p

def rotate(p,angle):
    c,s=np.cos(angle),np.sin(angle)
    return p@np.array([[c,s],[-s,c]])

def smooth(t,start,end):
    z=np.clip((t-start)/(end-start),0,1)
    return z*z*(3-2*z)

def synth(rng,bank,label):
    """Procedural trajectories; NOT filmed dynamic gestures."""
    t=STEPS + rng.normal(0,.013,FRAMES)
    t[0]=0; t[-1]=STEPS[-1]
    count=1 if label=="high_wave" else 2 if label in ("clap","hands_up") else rng.integers(1,3)
    mode=label
    if label=="neutral":
        mode=str(rng.choice(
              ["still","drift","swipe","one_turn","one_bounce","circle","closed_wave","raise_one",
               "jitter","scale"] if count==1 else
              ["still","drift","approach","separate","lower","one_raise","cross","pair_move","jitter","scale"]))
    base=np.array([rng.uniform(.36,.64),rng.uniform(.37,.64)])
    size=rng.uniform(.045,.095)
    offset=np.zeros((FRAMES,count,2))
    angle=np.zeros((FRAMES,count))
    angle+=rng.uniform(-.55,.55,size=(1,count))
    span=rng.uniform(2.0,3.9)
    if count==2:
        offset[:,0,0]=-span/2
        offset[:,1,0]=span/2
        offset[:,:,1]+=rng.uniform(-.25,.25,size=(1,2))
    if mode in ("high_wave","closed_wave"):
        ph=rng.uniform(0,np.pi*2); freq=rng.uniform(.9,1.8)
        cyc=np.sin(2*np.pi*freq*t+ph)
        style=rng.choice(["rotate","translate","both"])
        if style!="rotate": offset[:,0,0]+=rng.uniform(.35,1.35)*cyc
        if style!="translate": angle[:,0]+=rng.uniform(.30,.88)*cyc
        offset[:,0,1]+=rng.uniform(-.18,.18)*np.cos(2*np.pi*freq*t+ph)
    elif mode=="clap":
        # Repeated closing/opening at deliberate speeds. Keep two hands visible.
        phase=rng.uniform(-.3,.6)
        cyc=.5-.5*np.cos(2*np.pi*rng.uniform(.65,1.35)*t+phase)
        inner=rng.uniform(.5,1.25)
        d=span-(span-inner)*cyc
        offset[:,0,0]=-d/2; offset[:,1,0]=d/2
        angle[:,0]+=rng.uniform(.15,.65)*cyc
        angle[:,1]-=rng.uniform(.15,.65)*cyc
    elif mode=="hands_up":
        rise=smooth(t,rng.uniform(0,.30),rng.uniform(.85,1.4))
        offset[:,:,1]-=rise[:,None]*rng.uniform(1.15,2.6,size=(1,2))
        offset[:,:,0]+=rise[:,None]*rng.uniform(-.45,.45,size=(1,2))
    elif mode in ("drift","swipe","one_turn","one_bounce","raise_one","one_raise",
                  "approach","separate","lower","cross","pair_move"):
        ramp=smooth(t,rng.uniform(0,.3),rng.uniform(.85,1.4))
        if mode in ("drift","swipe","pair_move"):
            offset+=ramp[:,None,None]*rng.uniform(-1.8,1.8,size=(1,1,2))
        if mode=="one_turn": angle[:,0]+=ramp*rng.uniform(-1.4,1.4)
        if mode=="one_bounce": offset[:,0,0]+=np.sin(np.pi*ramp)*rng.uniform(-1.5,1.5)
        if mode in ("raise_one","one_raise"): offset[:,0,1]-=ramp*rng.uniform(1.0,2.5)
        if mode=="lower": offset[:,:,1]+=ramp[:,None]*rng.uniform(1,2.5)
        if mode in ("approach","separate","cross"):
            sign=-1 if mode=="separate" else 1
            a=ramp*rng.uniform(.3,1.5)*sign
            offset[:,0,0]+=a; offset[:,1,0]-=a
    elif mode=="circle":
        offset[:,0,0]+=rng.uniform(.3,1)*np.sin(2*np.pi*t*.7)
        offset[:,0,1]+=rng.uniform(.5,1.3)*np.cos(2*np.pi*t*.7)
    elif mode=="jitter":
        offset+=rng.normal(0,.13,size=offset.shape)
        angle+=rng.normal(0,.10,size=angle.shape)
    offset+=rng.normal(0,.025,size=offset.shape)
    offset+=t[:,None,None]*rng.uniform(-.17,.17,size=(1,1,2))
    angle+=rng.normal(0,.025,size=angle.shape)
    arr=np.empty((FRAMES,count,21,2))
    for j in range(count):
        is_open=label!="neutral" or (mode!="closed_wave" and rng.random()<.7)
        p=sample_shape(rng,bank,is_open)
        # Both static pose and movement negatives include open/fingers-together hands.
        local_size=size*rng.uniform(.72,1.25)
        for i in range(FRAMES):
            mag=1+rng.normal(0,.015)
            if mode=="scale": mag+=.23*np.sin(2*np.pi*.6*t[i])
            arr[i,j]=base+local_size*(offset[i,j]+mag*rotate(p,angle[i,j])+rng.normal(0,.018,p.shape))
    # Reproduce camera-order sorting, including negative crossings.
    arr=np.stack([a[np.argsort(a[:,[0,5,9,13,17],0].mean(1))] for a in arr])
    return arr

def synthetic_data(path,seed,quota):
    result={}
    with np.load(path,allow_pickle=False) as d:
        metadata=json.loads(str(d["metadata"]))
        if not metadata.get("subject_and_image_disjoint"):
            raise ValueError("source split not verified")
        for i,split in enumerate(SPLITS):
            rng=np.random.default_rng(seed+i)
            bank=shape_bank(d,split)
            items=[]; labels=[]
            for label in CLASSES:
                n=quota[i]*(3 if label=="neutral" else 1)
                for _ in range(n):
                    items.append(synth(rng,bank,label))
                    labels.append(label)
            # Derive arrays from disjoint original source splits.
            result[split]=(np.stack([features(s) for s in items]),np.asarray(labels),items)
            print(split, Counter(labels),flush=True)
    return result,{"source":"HaGRIDv2 official annotated still hand shapes + synthetic trajectories",
                   "source_splits":"original HaGRID subject-disjoint train/val/test",
                   "real_dynamic_clips":0,"origin":"synthetic_bootstrap"}

def real_data(root):
    result={}; group_sets={}
    for split in SPLITS:
        seq=[]; labels=[]; groups=set()
        for file in sorted((root/split).glob("*/*.npz")):
            with np.load(file,allow_pickle=False) as d:
                label=str(d["label"]); group=str(d["session"])
                if label not in CLASSES or not group or group!=file.parent.name:
                    raise ValueError(f"bad label/session: {file}")
                a=resample(d["times"],d["hands"])
            if a is None:
                print("Skipped incomplete clip",file); continue
            if label=="high_wave" and a.shape[1]!=1 or label in ("clap","hands_up") and a.shape[1]!=2:
                print("Skipped inconsistent hand count",file); continue
            seq.append(a); labels.append(label); groups.add(group)
        if any(labels.count(l)<(10 if split=="train" else 5) for l in CLASSES):
            raise ValueError(f"Need >=10 train and >=5 val/test independent clips per class: {split} {Counter(labels)}")
        if groups & set().union(*group_sets.values()):
            raise ValueError("Session IDs must not overlap across train/val/test")
        group_sets[split]=groups
        result[split]=(np.stack([features(s) for s in seq]),np.asarray(labels),seq)
        print(split,Counter(labels),flush=True)
    return result,{"source":"locally collected camera landmarks","origin":"real_camera",
                   "real_dynamic_clips":sum(len(d[1]) for d in result.values()),
                   "sessions":{k:len(v) for k,v in group_sets.items()},
                   "split_note":"session-ID disjoint; participant independence requires distinct participants"}

def report_for(model,entry):
    x,y,seq=entry
    p=model.predict_proba(x)
    raw=np.asarray(CLASSES)[model.classes_[p.argmax(1)]]
    final=np.asarray([l if l!="neutral" and confidence>=THRESHOLD and motion_gate(l,s) else "neutral"
                      for l,confidence,s in zip(raw,p.max(1),seq)])
    return {"samples":len(y),"raw_accuracy":float(np.mean(raw==y)),
            "gated_accuracy":float(np.mean(final==y)),
            "neutral_false_positive_rate":float(np.mean(final[y=="neutral"]!="neutral")),
            "classification_report":classification_report(y,final,labels=CLASSES,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y,final,labels=CLASSES).tolist()}

def train(args):
    modelpath=args.output/"dynamic10_mlp.npz"; reportpath=args.output/"evaluation.json"
    if modelpath.exists() or reportpath.exists():
        raise FileExistsError("use a new output directory; existing model will not be overwritten")
    if args.captures:
        data,meta=real_data(args.captures)
    else:
        data,meta=synthetic_data(args.bootstrap,args.seed,(args.train_per_class,args.eval_per_class,args.eval_per_class))
    x,y,_=data["train"]
    model=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(96,48),max_iter=90,
                        batch_size=128,alpha=.002,random_state=args.seed,early_stopping=True,
                        n_iter_no_change=9,validation_fraction=.13))
    print("Training",len(y),"windows,",FEATURES,"features",flush=True)
    model.fit(x,np.asarray([CLASSES.index(label) for label in y]))
    net=model.named_steps["mlpclassifier"]; scaler=model.named_steps["standardscaler"]
    report={"metadata":meta,"classes":CLASSES,"fps":FPS,"frames":FRAMES,"threshold":THRESHOLD,
            "iterations":net.n_iter_,"sklearn":sklearn.__version__,"seed":args.seed,
            "training_windows":len(y),"validation":report_for(model,data["val"]),
            "test":report_for(model,data["test"])}
    args.output.mkdir(parents=True,exist_ok=True)
    arrays={f"w{i}":w.astype(np.float32) for i,w in enumerate(net.coefs_)}
    arrays.update({f"b{i}":b.astype(np.float32) for i,b in enumerate(net.intercepts_)})
    with modelpath.open("xb") as f:
        np.savez_compressed(f,schema=SCHEMA,origin=meta["origin"],classes=np.asarray(CLASSES)[model.classes_],
                            mean=scaler.mean_.astype(np.float32),scale=scaler.scale_.astype(np.float32),**arrays)
    with reportpath.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps({k:{m:v for m,v in report[k].items() if m in
                         ("samples","raw_accuracy","gated_accuracy","neutral_false_positive_rate")}
                      for k in ("validation","test")},indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--bootstrap",type=Path,help="existing hagrid33_features.npz (static landmarks; generates synthetic motion)")
    source.add_argument("--captures",type=Path,help="camera-captured split/session clips")
    p.add_argument("--output",type=Path,default=MODEL.parent)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--train-per-class",type=int,default=2200)
    p.add_argument("--eval-per-class",type=int,default=350)
    train(p.parse_args())
