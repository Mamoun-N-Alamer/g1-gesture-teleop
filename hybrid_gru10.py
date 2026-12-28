#!/usr/bin/env python3
"""Unified static MLP + 10Hz GRU command-candidate and guided live audit.
Preview by default; optional local MuJoCo dispatch. No physical robot control.
"""
import argparse
import json
from pathlib import Path
import time
from datetime import datetime, timezone

import cv2
from mediapipe.tasks.python import vision

from camera_source import add_camera_arguments,open_source
from hagrid33 import MODEL as STATIC_MODEL,detector,load_bundle,predict
from hagrid33_features import valid_points,mirror
from gru10_features import CLASSES, FRAMES, Timeline, NumpyGRU, observed
from gru10 import detect, display, preview_mapping
from sdk_gesture_profile import candidate_for_frame
from hybrid_gru10_logic import HybridGate,TrialMeter,top_prediction
from hybrid_sim_wave import WaveSender,MIN_CONFIDENCE,STATIC_MOTIONS
from point_assist import PointAssist

HERE=Path(__file__).resolve().parent
ROOT=HERE/"dataset_experiments/gru10"
MODEL=ROOT/"zenodo_gru10.npz"


def summarize(results):
    valid=[r for r in results if r["valid"]]
    return {"completed":len(results),"valid":len(valid),
            "invalid":len(results)-len(valid),
            "successful":sum(r["success"] is True for r in valid),
            "success_rate":sum(r["success"] is True for r in valid)/len(valid) if valid else None,
            "trials_with_sdk_candidates":sum(bool(r["candidate_events"]) for r in results)}


def run(args):
    mapping=preview_mapping(args.map_zenodo)
    dynamic=NumpyGRU(args.model)
    if any(k not in dynamic.classes for k in mapping):
        raise ValueError("chosen native class is absent from this model")
    if args.trial_label and args.trial_label not in dynamic.classes:
        raise ValueError("trial label not in the trained model")
    simulation=args.sim or args.sim_wave
    if simulation and "wave" not in dynamic.classes:
        raise ValueError("simulation requires the learned wave class in the expanded model")
    static,_=load_bundle(args.static_model)
    gate=HybridGate(args.threshold,args.margin)
    timeline=Timeline()
    count=args.trial_count
    output=args.report
    if args.trial_label:
        output=output or ROOT/"live_validation"/f"{args.camera}_{args.trial_label}_{time.time_ns()}.json"
        if output.exists():
            raise ValueError("report already exists; choose a new report path")
        output.parent.mkdir(parents=True,exist_ok=True)
    trials=[]
    meter=None
    countdown=None
    source=open_source(args)
    stamp=-1
    last_fresh=None
    fps=0.
    last_camera=None
    hands=[]
    lines=["Waiting for landmarks"]
    event_text=""
    event_until=0.
    sender=None
    assist=None
    try:
        if args.sim and not args.no_point_assist:
            assist=PointAssist()
        if simulation:
            sender=WaveSender(include_static=args.sim)
            supported=" + six supported MLP commands" if args.sim else " only"
            print(f"SIMULATION ONLY: learned GRU wave{supported} -> localhost MuJoCo",flush=True)
        with detector(vision.RunningMode.VIDEO) as d:
            while True:
                frame=source.read()
                now=time.monotonic()
                if last_camera is not None:
                    fps=.9*fps+.1/max(now-last_camera,.001)
                last_camera=now
                if timeline.due(now):
                    stamp=max(stamp+1,int(now*1000))
                    pts,raw_hands=detect(d,frame,stamp)
                    timeline.add(now,pts)
                    hands=[p for hand in raw_hands if (p:=valid_points(hand)) is not None]
                    actual=int(observed(pts).sum())
                    if actual!=len(raw_hands) or len(hands)!=len(raw_hands):
                        hands=[]
                        actual=-1  # ambiguous tracking; do not reinterpret as neutral
                    raw=timeline.window()
                    if last_fresh is not None and now-last_fresh>.25:
                        event_text=""
                        event_until=0.
                    last_fresh=now
                    slabel,sprob=predict(static,hands,args.static_threshold)
                    individuals=([ (slabel,sprob) ] if len(hands)==1 else
                                 [predict(static,[h],args.static_threshold) for h in hands])
                    choice=candidate_for_frame(hands,(slabel,sprob),individuals,args.static_threshold)
                    assist_status=""
                    reflected=None
                    corrected=None
                    if assist is not None and slabel=="mute" and len(hands)==1:
                        reflected=predict(static,mirror(hands),args.static_threshold)
                        corrected,assist_status=assist.assist(frame,hands,slabel,sprob,args.static_threshold,reflected)
                        if corrected is not None:
                            choice=corrected
                    label,confidence,margin=top_prediction(dynamic,raw)
                    # Only native trained wave and explicitly supported MLP
                    # commands are allowed to latch in simulation modes.
                    unsupported=(args.sim and choice is not None and choice.action_id not in STATIC_MOTIONS)
                    gate_choice=None if args.sim_wave or unsupported else choice
                    gate_label=("neutral" if simulation and label!="wave" else label)
                    decision=gate.step(now,raw,actual,gate_choice,gate_label,confidence,margin,mapping)
                    if decision.event is not None:
                        e=decision.event
                        event_text=f"EVENT: {e.name.upper()} ID {e.action_id} ({e.source})"
                        event_until=now+1.
                        print(event_text,flush=True)
                        if sender is not None:
                            sender.send_event(e)
                    if args.trial_label:
                        if countdown is not None and now>=countdown:
                            # The countdown provides neutral pre-roll; do not
                            # fabricate a fresh 2s history when motion starts.
                            meter=TrialMeter(args.trial_label,now,args.threshold)
                            countdown=None
                            print(f"GO {args.trial_label} ({len(trials)+1}/{count})",flush=True)
                        if meter is not None:
                            if now-meter.start<=args.trial_seconds:
                                meter.add(now,raw,actual,label,confidence,decision.event)
                            else:
                                trials.append(meter.result())
                                meter=None
                                data={"camera":args.camera,"model":str(args.model),
                                      "created_utc":datetime.now(timezone.utc).isoformat(),
                                      "trial_label":args.trial_label,"threshold":args.threshold,
                                      "mapping":mapping,"trial_seconds":args.trial_seconds,
                                      "summary":summarize(trials),"trials":trials,
                                      "note":"Operator-labelled live stream; not independent subject validation or robot safety."}
                                output.write_text(json.dumps(data,indent=2)+"\n")
                                print(json.dumps({"last_trial":trials[-1],"summary":data["summary"]}),flush=True)
                    if now<event_until:
                        header=event_text
                    elif decision.latch is not None:
                        header=f"NO NEW ACTION | latched ID {decision.latch}"
                    elif decision.candidate:
                        header=f"Confirming {decision.candidate.name} ({decision.candidate.source})"
                    elif unsupported:
                        header=f"NO SIM MOTION: {choice.name} ID {choice.action_id}"
                    else:
                        header="NO NEW SDK ACTION"
                    def fmt(v):return "n/a" if v is None else f"{v:.2f}"
                    static_line=f"Static MLP: {slabel} {sprob:.0%}"
                    if corrected is not None:
                        static_line=f"Static resolved: point | raw MLP: {slabel} {sprob:.0%}"
                    lines=[header,
                           static_line,
                           f"Dynamic GRU: {label} {confidence:.0%} (margin {margin:.0%})",
                           f"Grid {len(timeline.frames)}/{FRAMES} | input {fps:.1f} FPS | hands {max(actual,0)}",
                           f"Motion recent/full: {fmt(decision.recent)}/{fmt(decision.full)} palms",
                           decision.reason,
                           ("MUJOCO STATIC + WAVE | q quit" if args.sim else "MUJOCO WAVE ONLY | q quit") if simulation else "PREVIEW ONLY | q quit"]
                    if reflected is not None:
                        lines.append(f"Reflected MLP: {reflected[0]} {reflected[1]:.0%}")
                    if assist_status:
                        lines.append(assist_status)
                    if args.trial_label:
                        if meter is not None:
                            prompt=f"GO {args.trial_label} | {max(0,args.trial_seconds-(now-meter.start)):.1f}s"
                        elif countdown is not None:
                            prompt=f"Hold neutral. Get ready {max(0,countdown-now):.1f}s"
                        else:
                            prompt=f"{len(trials)}/{count} trials | SPACE start {args.trial_label}"
                        lines.append(prompt)
                shown=lines+[sender.poll()] if sender is not None else lines
                cv2.imshow("G1 hybrid 10Hz - SIM ONLY" if simulation else "G1 hybrid 10Hz - NO ROBOT MOTION",display(frame,hands,shown))
                key=cv2.waitKey(1)&0xff
                if key==ord("q") or (args.trial_label and len(trials)>=count):
                    break
                if (args.trial_label and key==ord(" ") and countdown is None
                    and meter is None):
                    countdown=now+2.0
    finally:
        try:
            source.close()
        finally:
            if sender is not None:
                sender.close()
            cv2.destroyAllWindows()
        if args.trial_label and trials:
            print(f"Live audit saved: {output}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--static-model",type=Path,default=STATIC_MODEL)
    p.add_argument("--threshold",type=float,default=.8)
    p.add_argument("--static-threshold",type=float,default=.8)
    p.add_argument("--margin",type=float,default=.10)
    p.add_argument("--map-zenodo",action="append",default=[],
                   help="reviewed native ID=wave or ID=swipe_up (preview only)")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--sim-wave",action="store_true",help="send learned wave events to localhost MuJoCo only")
    mode.add_argument("--sim",action="store_true",help="send supported static gestures and learned wave to localhost MuJoCo")
    p.add_argument("--no-point-assist",action="store_true",help="disable simulation-only mute/point context check")
    p.add_argument("--trial-label",choices=CLASSES)
    p.add_argument("--trial-count",type=int,default=10)
    p.add_argument("--trial-seconds",type=float,default=3.)
    p.add_argument("--report",type=Path)
    add_camera_arguments(p,allow_sdk=True)
    a=p.parse_args()
    if (not .5<=a.threshold<=1 or not .7<=a.static_threshold<=1 or
        not 0<=a.margin<=1 or a.trial_count<1 or not 2<=a.trial_seconds<=10 or
        (a.report and not a.trial_label)):
        p.error("invalid thresholds, trial settings or report")
    if (a.sim or a.sim_wave) and (a.trial_label or a.map_zenodo or a.threshold<MIN_CONFIDENCE or
                                (a.sim and a.static_threshold<MIN_CONFIDENCE)):
        p.error("simulation requires thresholds >= .80 for dispatched classes, without live audit or native mappings")
    try:
        run(a)
    except KeyboardInterrupt:
        pass
    except (OSError,ValueError,RuntimeError) as e:
        p.exit(1,f"Hybrid preview: {e}\n")


if __name__=="__main__":
    main()
