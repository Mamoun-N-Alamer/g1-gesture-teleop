"""Temporal invariants and optional trained-model regression. No robot connection."""
import unittest
import json
import numpy as np
from dynamic10_features import (FRAMES, SDK_IDS, MODEL, FEATURES, Recognizer,
                                TemporalMLP, motion_gate, features, resample)
from simulate_dynamic10 import check,SIM_KIND
from protocol import check as hardware_packet_check

# Plausible 21-point open hand test fixture (not a real captured sample).
P=np.array([[0,0],[-.27,-.15],[-.50,-.35],[-.72,-.56],[-.87,-.71],
            [-.49,-.78],[-.57,-1.16],[-.57,-1.42],[-.57,-1.63],
            [0,-.99],[0,-1.34],[0,-1.65],[0,-1.83],
            [.35,-.85],[.4,-1.22],[.42,-1.49],[.44,-1.63],
            [.63,-.61],[.72,-.91],[.78,-1.14],[.83,-1.31]])

def hand(angle=0,x=.5,y=.55):
    c,s=np.cos(angle),np.sin(angle)
    return .075*(P@np.array([[c,s],[-s,c]]))+[x,y]

def wave(t,translate=False):
    v=np.sin(2*np.pi*1.45*t)
    return [hand(angle=0 if translate else .65*v,x=.5+.08*v if translate else .5)]

def clap(t):
    d=.025+.13*(.5+.5*np.cos(2*np.pi*.8*t))
    return [hand(x=.5-d,angle=.45),hand(x=.5+d,angle=-.45)]

def hands_up(t):
    z=np.clip((t-.12)/1.1,0,1); z=z*z*(3-2*z)
    return [hand(x=.35,y=.67-.16*z),hand(x=.65,y=.67-.16*z)]

def seq(fn):
    return np.asarray([fn(t) for t in np.arange(FRAMES)/10])

class Stub:
    def __init__(self,label): self.label=label
    def predict(self,sequence): return self.label,.99

class TestDynamic10(unittest.TestCase):
    def test_stationary_palm_vs_rotation(self):
        self.assertFalse(motion_gate("high_wave",seq(lambda t:[hand()])))
        self.assertTrue(motion_gate("high_wave",seq(wave)))
        self.assertTrue(motion_gate("high_wave",seq(lambda t:wave(t,True))))
        self.assertFalse(motion_gate("high_wave",seq(lambda t:[hand(x=.3+.2*t)])))
        self.assertEqual(features(seq(wave)).shape,(FEATURES,))
    def test_missing_and_too_few_frames(self):
        a=seq(wave)
        t=np.arange(FRAMES)/10
        self.assertIsNotNone(resample(t,a))
        self.assertIsNone(resample(t[::2],a[::2]))
        self.assertIsNone(resample(t+np.r_[np.zeros(7),np.ones(9)],a))
        self.assertIsNone(resample(np.zeros(FRAMES),a))
    def test_stationary_never_fires_even_if_model_wrong(self):
        r=Recognizer(Stub("high_wave"))
        for i in range(80):
            self.assertIsNone(r.update([hand()],i*.1))
    def test_rolling_wave_and_no_retrigger(self):
        r=Recognizer(Stub("high_wave"))
        events=[e for i in range(90) if (e:=r.update(wave(i*.1),i*.1))]
        self.assertEqual([e.action_id for e in events],[26])
        r.update([],9.)
        self.assertTrue(r.latched)
        for i in range(91,140):
            self.assertIsNone(r.update(wave(i*.1),i*.1))
    def test_rearm_only_reliably_neutral(self):
        model=Stub("high_wave"); r=Recognizer(model)
        for i in range(30): r.update(wave(i*.1),i*.1)
        self.assertTrue(r.latched)
        model.label="neutral"
        for i in range(30,75): r.update([hand()],i*.1)
        self.assertFalse(r.latched)
        model.label="high_wave"
        events=[e for i in range(75,105) if (e:=r.update(wave(i*.1),i*.1))]
        self.assertEqual([e.action_id for e in events],[26])
    def test_clip_reset_gap(self):
        r=Recognizer(Stub("high_wave"))
        for i in range(10): self.assertIsNone(r.update(wave(i*.1),i*.1))
        self.assertIsNone(r.update(wave(2),2.))
        self.assertEqual(len(r.samples),1)
        self.assertIsNone(r.update(wave(2),2.))
        self.assertEqual(len(r.samples),0)
    def test_sim_protocol_isolation(self):
        for label,aid in SDK_IDS.items():
            msg=json.dumps(dict(kind=SIM_KIND,action_id=aid,confidence=.95,timestamp=100.)).encode()
            self.assertIsNotNone(check(msg,100.)[0])
            self.assertIsNone(check(msg,101.)[0])
            self.assertIsNone(hardware_packet_check(msg,100.)[0])
        msg=json.dumps(dict(kind=SIM_KIND,action_id=99,confidence=.95,timestamp=100.)).encode()
        self.assertIsNone(check(msg,100.)[0])
    @unittest.skipUnless(MODEL.exists(),"bootstrap model not installed")
    def test_pretrained_rotation_and_still(self):
        m=TemporalMLP()
        if m.origin!="synthetic_bootstrap": self.skipTest("bootstrap-specific fixture")
        for fn in (wave,lambda t:wave(t,True)):
            label,p=m.predict(seq(fn))
            self.assertEqual(label,"high_wave")
            self.assertGreaterEqual(p,.88)
        for fn,expected in ((clap,"clap"),(hands_up,"hands_up")):
            label,p=m.predict(seq(fn))
            self.assertEqual(label,expected)
            self.assertGreaterEqual(p,.88)
            r=Recognizer(m)
            events=[e for i in range(30) if (e:=r.update(fn(i*.1),i*.1))]
            self.assertEqual([e.action_id for e in events],[SDK_IDS[expected]])
        label,p=m.predict(seq(lambda t:[hand()]))
        self.assertEqual(label,"neutral")
        r=Recognizer(m)
        events=[e for i in range(45) if (e:=r.update(wave(i*.1),i*.1))]
        self.assertEqual([e.action_id for e in events],[26])

if __name__=="__main__": unittest.main()
