#!/usr/bin/env python3
"""Fit a real GRU using explicitly separated captured/annotated clips.
No synthetic dataset generation and no implicit random frame split.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from gru10_features import FEATURES, FRAMES, SCHEMA, SDK, features, read_clip, NumpyGRU

DEFAULT = Path(__file__).resolve().parent / "dataset_experiments/gru10"


class GRU(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.gru = nn.GRU(FEATURES,64,batch_first=True)
        self.drop = nn.Dropout(.2)
        self.out = nn.Linear(64,n)

    def forward(self,x):
        _,h = self.gru(x)
        return self.out(self.drop(h[-1]))


def clip_fingerprint(raw):
    """Exact numerical equality, including absent-hand NaNs and signed zero.
    No rounding or tolerance-based removal of independently recorded motion.
    """
    canonical = np.array(raw,dtype="<f4",order="C",copy=True)
    canonical[np.isnan(canonical)] = np.nan
    canonical[canonical == 0] = 0.
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def unique_clips(root, val_groups, test_groups):
    """Deduplicate before any group split is materialized.

    Repetitions with the same group and label count once. If matching points
    have inconsistent participant IDs or labels, exclude the entire cluster
    (including every split's copy), so no disputed sample enters evaluation.
    Never modify, rename or delete the original extracted .npz files.
    """
    buckets = {}
    for file in sorted(root.rglob("*.npz")):
        raw,label,group,source = read_clip(file)
        key = clip_fingerprint(raw)
        buckets.setdefault(key,[]).append((file,raw,label,group,source))
    splits = {s:[] for s in ("train","validation","test")}
    def which(group):
        return "validation" if group in val_groups else "test" if group in test_groups else "train"
    intended_classes = set()
    report = {"input_clips":sum(map(len,buckets.values())),
              "same_group_label_duplicates_removed":0,
              "ambiguous_duplicate_clips_excluded":0,
              "duplicate_clusters":[]}
    for records in buckets.values():
        intended_classes.update(r[2] for r in records)
        if len(records)>1:
            labels = {r[2] for r in records}
            groups = {r[3] for r in records}
            ambiguous = len(labels)>1 or len(groups)>1
            report["duplicate_clusters"].append({
                "disposition":"exclude_all" if ambiguous else "keep_first",
                "reason":("conflicting labels or participant IDs" if ambiguous else
                          "same participant and label"),
                "files":[str(r[0].relative_to(root)) for r in records],
                "labels":sorted(labels),"groups":sorted(groups),
                "splits":sorted({which(g) for g in groups})})
            if ambiguous:
                report["ambiguous_duplicate_clips_excluded"]+=len(records)
                continue
            report["same_group_label_duplicates_removed"]+=len(records)-1
        _,raw,label,group,source = records[0]
        splits[which(group)].append((raw,label,group,source))
    report["retained_clips"]=sum(map(len,splits.values()))
    print(f"Landmark audit: {report['input_clips']} input, "
          f"{report['same_group_label_duplicates_removed']} redundant copies skipped, "
          f"{report['ambiguous_duplicate_clips_excluded']} ambiguous copies excluded, "
          f"{report['retained_clips']} unique clips retained",flush=True)
    if report["ambiguous_duplicate_clips_excluded"]:
        print("WARNING: identical clips with different labels or participant IDs "
              "were excluded from ALL splits to prevent evaluation leakage.",flush=True)
    return splits,sorted(intended_classes),report


def load_data(root, val_groups, test_groups):
    groups = set(val_groups) | set(test_groups)
    if set(val_groups)&set(test_groups) or not val_groups or not test_groups:
        raise ValueError("validation and test groups must be different and nonempty")
    splits,classes,report = unique_clips(root,val_groups,test_groups)
    present = {r[2] for rows in splits.values() for r in rows}
    if not groups <= present:
        raise ValueError(f"missing validation/test groups after deduplication: {sorted(groups-present)}")
    if "neutral" not in classes or len(classes)<2:
        raise ValueError("training must contain neutral and >=1 motion class")
    for name,rows in splits.items():
        counts = Counter(r[1] for r in rows)
        minimum = 10 if name=="train" else 3
        insufficient = {label:counts[label] for label in classes if counts[label]<minimum}
        if insufficient:
            raise ValueError(f"{name}: need >= {minimum} unique real clips per class "
                             f"after deduplication; insufficient: {insufficient}")
        print(f"{name}: {dict(counts)} | groups {sorted({r[2] for r in rows})}")
    return splits,classes,report


def metrics(y,p,classes,threshold):
    pred=p.argmax(axis=1)
    cm=np.zeros((len(classes),len(classes)),dtype=int)
    for a,b in zip(y,pred): cm[a,b]+=1
    recall=np.diag(cm)/cm.sum(axis=1)
    neutral=classes.index("neutral")
    accepted=(p.max(axis=1)>=threshold)&(pred!=neutral)
    neg=y==neutral
    pos=~neg
    direct=[i for i,c in enumerate(classes) if c in SDK]
    return {"accuracy":float((pred==y).mean()),"macro_recall":float(recall.mean()),
            "per_class_recall":dict(zip(classes,recall.tolist())),
            "confusion_matrix":cm.tolist(),
            "neutral_false_motion_prediction_rate":float(accepted[neg].mean()),
            "correct_motion_prediction_rate":float((accepted[pos]&(pred[pos]==y[pos])).mean()),
            "neutral_false_direct_sdk_candidate_rate":float((accepted[neg]&np.isin(pred[neg],direct)).mean()) if direct else None,
            "threshold":threshold}


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1,args.threads))
    splits,classes,duplicate_report=load_data(args.data,args.validation_group,args.test_group)
    xy={}
    for name,rows in splits.items():
        xy[name]=(np.stack([features(r[0]) for r in rows]),
                  np.array([classes.index(r[1]) for r in rows],dtype=np.int64))
    x,y=xy["train"]
    mean=x.mean(axis=(0,1)); std=np.maximum(x.std(axis=(0,1)),.05)
    def tensor(z):
        return torch.from_numpy(((z-mean)/std).astype(np.float32))
    train=DataLoader(TensorDataset(tensor(x),torch.from_numpy(y)),batch_size=32,shuffle=True)
    weights=1/np.bincount(y,minlength=len(classes)).astype(np.float32)
    criterion=nn.CrossEntropyLoss(weight=torch.from_numpy(weights/weights.mean()))
    model=GRU(len(classes))
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    def predict(name):
        model.eval()
        with torch.no_grad():
            return model(tensor(xy[name][0])).softmax(dim=-1).numpy()
    best_score=-1.
    best=None
    stale=0
    for epoch in range(args.epochs):
        model.train()
        for batch,target in train:
            optim.zero_grad()
            loss=criterion(model(batch),target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optim.step()
        scores=metrics(xy["validation"][1],predict("validation"),classes,args.threshold)
        score=scores["macro_recall"]
        print(f"epoch {epoch+1:3d} val balanced recall {score:.3f}",flush=True)
        if score>best_score+1e-6:
            best_score=score; stale=0
            best={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=12: break
    model.load_state_dict(best)
    validation=metrics(xy["validation"][1],predict("validation"),classes,args.threshold)
    # Test group is used only after model selection, not for tuning.
    test_probs=predict("test")
    test=metrics(xy["test"][1],test_probs,classes,args.threshold)
    output=args.output
    output.parent.mkdir(parents=True,exist_ok=True)
    s={k:v.cpu().numpy() for k,v in model.state_dict().items()}
    np.savez_compressed(output,schema=SCHEMA,frames=FRAMES,classes=np.array(classes),mean=mean,std=std,
                        wi=s["gru.weight_ih_l0"],wh=s["gru.weight_hh_l0"],
                        bi=s["gru.bias_ih_l0"],bh=s["gru.bias_hh_l0"],
                        wo=s["out.weight"],bo=s["out.bias"])
    # Verify exported NumPy inference agrees with torch on held-out real clips.
    portable=NumpyGRU(output)
    check=np.stack([portable.predict(r[0]) for r in splits["test"]])
    error=float(np.max(np.abs(test_probs-check)))
    if error>1e-4:
        output.unlink()
        raise RuntimeError(f"export parity failed: {error}")
    report={"schema":SCHEMA,"classes":classes,"fps":10,"frames":FRAMES,
            "dataset":{n:{"counts":dict(Counter(r[1] for r in rows)),
                          "groups":sorted({r[2] for r in rows}),
                          "sources":dict(Counter(r[3] for r in rows))} for n,rows in splits.items()},
            "duplicate_audit":duplicate_report,
            "validation":validation,"test":test,"numpy_export_error":error,
            "note":"Clip-level offline evaluation; not continuous camera false-trigger rate or robot readiness. Groups must represent real distinct people for subject-held-out claims."}
    report_path=output.with_suffix(".evaluation.json")
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    print(f"Saved {output} and {report_path}. Preview only.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DEFAULT/"clips")
    p.add_argument("--output",type=Path,default=DEFAULT/"gru10.npz")
    p.add_argument("--validation-group",action="append",required=True)
    p.add_argument("--test-group",action="append",required=True)
    p.add_argument("--epochs",type=int,default=80)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threshold",type=float,default=.8)
    args=p.parse_args()
    if (args.epochs<1 or args.threads<1 or not 0<=args.threshold<=1
            or args.output.suffix!=".npz"):
        p.error("invalid epochs, threads, threshold or .npz output")
    try:
        run(args)
    except (OSError,ValueError,RuntimeError) as e:
        p.exit(1,f"Training error: {e}\n")


if __name__=="__main__":
    main()
