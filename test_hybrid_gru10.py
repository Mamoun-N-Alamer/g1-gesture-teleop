"""Offline software checks, not learned-gesture accuracy tests."""
import unittest
import numpy as np

from hybrid_gru10_logic import HybridGate, TrialMeter, motion_range, tracked
from sdk_gesture_profile import Candidate
from test_gru10 import fixture


def raw_motion():
    raw=fixture()
    # Create a numerical trajectory to exercise gates; NOT training data.
    raw[:,0,:,0]+=np.linspace(0,.15,20)[:,None]
    return raw


class HybridTests(unittest.TestCase):
    def test_static_palm_no_dynamic_event(self):
        gate=HybridGate()
        quiet=fixture()
        self.assertAlmostEqual(motion_range(quiet,5,4),0.)
        for i in range(20):
            result=gate.step(i*.1,quiet,1,None,"zenodo_12",.99,.8,{"zenodo_12":"wave"})
            self.assertIsNone(result.event)

    def test_dynamic_priority_and_one_event(self):
        gate=HybridGate()
        moving=raw_motion()
        self.assertGreater(motion_range(moving,20,14),.55)
        self.assertGreater(motion_range(moving,8,5),.20)
        events=[]
        for i in range(20):
            d=gate.step(i*.1,moving,1,Candidate(23,.98),"zenodo_12",.95,.4,{"zenodo_12":"wave"})
            if d.event:events.append(d.event)
        self.assertEqual([e.action_id for e in events],[26])
        self.assertEqual(events[0].source,"GRU")
        # Holding a different mapped static gesture does not replace latch.
        for i in range(20,30):
            d=gate.step(i*.1,fixture(),1,Candidate(23,.98),"neutral",.95,.5,{})
            self.assertIsNone(d.event)
        for i in range(30,38):
            gate.step(i*.1,fixture(),1,None,"neutral",.95,.5,{})
        self.assertIsNone(gate.latch)
        events=[]
        for i in range(38,46):
            d=gate.step(i*.1,fixture(),1,Candidate(23,.98),"neutral",.95,.5,{})
            if d.event:events.append(d.event)
        self.assertEqual([e.action_id for e in events],[23])

    def test_unmapped_and_ambiguous(self):
        moving=raw_motion()
        for mapping,confidence,margin in (({},.99,.9),({"zenodo_12":"wave"},.79,.5),
                                         ({"zenodo_12":"wave"},.99,.01)):
            gate=HybridGate()
            for i in range(15):
                d=gate.step(i*.1,moving,1,None,"zenodo_12",confidence,margin,mapping)
                self.assertIsNone(d.event)
        two=moving.copy();two[:,1]=two[:,0]+.1
        gate=HybridGate()
        for i in range(15):
            d=gate.step(i*.1,two,2,None,"zenodo_12",.99,.8,{"zenodo_12":"wave"})
            self.assertIsNone(d.event)

    def test_gap_resets_pending(self):
        gate=HybridGate()
        for i in range(4):
            d=gate.step(i*.1,fixture(),1,Candidate(23,.95),"neutral",.99,.8,{})
            self.assertIsNone(d.event)
        d=gate.step(1.,fixture(),1,Candidate(23,.95),"neutral",.99,.8,{})
        self.assertIsNone(d.event)
        d=gate.step(.9,fixture(),1,Candidate(23,.95),"neutral",.99,.8,{})
        self.assertIsNone(d.event)

    def test_missing_tracking_and_trials(self):
        x=fixture()
        bad=x.copy();bad[:8]=np.nan
        self.assertFalse(tracked(bad,1))
        self.assertTrue(tracked(x,1))
        neutral=TrialMeter("neutral",0.,.8)
        for i in range(6):
            neutral.add(i*.1,x,1,"zenodo_12" if i==3 else "neutral",.9,None)
        r=neutral.result()
        self.assertTrue(r["valid"])
        self.assertFalse(r["success"])
        self.assertEqual(r["accepted_motion_labels"],{"zenodo_12":1})
        trial=TrialMeter("zenodo_12",0.,.8)
        for i in range(6):
            trial.add(i*.1,x,1,"zenodo_12" if i==4 else "neutral",.9,None)
        r=trial.result()
        self.assertTrue(r["success"])
        self.assertEqual(r["first_correct_s"],.4)
        badmeter=TrialMeter("neutral",0.,.8)
        for i in range(6):
            badmeter.add(i*.1,bad,1,"neutral",.99,None)
        self.assertIsNone(badmeter.result()["success"])


if __name__=="__main__":
    unittest.main()
