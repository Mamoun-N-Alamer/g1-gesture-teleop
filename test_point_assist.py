"""Synthetic landmark tests, not accuracy estimates or recorded training samples."""
import unittest
import numpy as np

from point_assist import upright_index,resolve_point
from hybrid_gru10_logic import HybridGate
from test_gru10 import fixture

W,H=640,480
# Index extended upward; other fingers bent, with lower tips/knuckles.
POINT=np.array([
    [425,443], [410,417],[400,390],[402,360],[410,350],
    [413,350],[412,313],[411,280],[410,248],
    [437,355],[439,323],[445,339],[442,353],
    [460,364],[462,337],[469,352],[462,366],
    [482,375],[484,350],[491,365],[483,381],
],dtype=float)/[W,H]
FACE=[(180,170,160,160)]


class PointAssistTests(unittest.TestCase):
    def test_upright_point_and_mirror(self):
        self.assertTrue(upright_index(POINT,W,H))
        p=resolve_point([POINT],"mute",.98,.8,W,H,FACE)
        self.assertEqual(p.action_id,23)
        mirrored=POINT.copy();mirrored[:,0]=1-mirrored[:,0]
        self.assertEqual(resolve_point([mirrored],"mute",.98,.8,W,H,
                                       [(W-340,170,160,160)]).action_id,23)

    def test_real_mute_or_unknown_face_not_remapped(self):
        near=[(350,170,160,160)]
        for faces in (near,[],FACE+[(490,100,80,80)]):
            self.assertIsNone(resolve_point([POINT],"mute",.98,.8,W,H,faces))

    def test_other_gestures_and_low_confidence_unchanged(self):
        for label in ("one","point","peace","fist","palm","ok","no_gesture"):
            self.assertIsNone(resolve_point([POINT],label,.99,.8,W,H,FACE))
        self.assertIsNone(resolve_point([POINT],"mute",.79,.8,W,H,FACE))
        self.assertIsNone(resolve_point([POINT,POINT],"mute",.99,.8,W,H,FACE))
        peace=POINT.copy()
        peace[9:13]=np.array([[437,355],[442,313],[444,270],[446,240]])/[W,H]
        self.assertFalse(upright_index(peace,W,H))
        bent=POINT.copy();bent[8]=bent[6]
        self.assertFalse(upright_index(bent,W,H))
        missing=POINT.copy();missing[8]=np.nan
        self.assertFalse(upright_index(missing,W,H))

    def test_assisted_candidate_still_requires_static_hold(self):
        c=resolve_point([POINT],"mute",.98,.8,W,H,FACE)
        gate=HybridGate()
        for i in range(4):
            d=gate.step(i*.1,fixture(),1,c,"neutral",.99,.8,{})
            self.assertIsNone(d.event)
        d=gate.step(.4,fixture(),1,c,"neutral",.99,.8,{})
        self.assertEqual(d.event.action_id,23)
        self.assertEqual(d.event.source,"MLP")


if __name__=="__main__":
    unittest.main()
