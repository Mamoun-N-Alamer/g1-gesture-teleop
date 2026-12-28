"""Synthetic landmark tests, not accuracy estimates or recorded training samples."""
import unittest
import numpy as np

from point_assist import upright_index,resolve_point,point_resolution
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

    def test_mirror_point_with_face_context(self):
        # Model scores are controlled fixtures, not measured recognition accuracy.
        result,status=point_resolution([POINT],"mute",.98,.8,W,H,FACE,("one",.99))
        self.assertEqual(result.action_id,23)
        self.assertEqual(result.confidence,.99)
        self.assertIn("reflected",status)
        for faces in ([(350,170,160,160)],FACE+[(490,100,80,80)]):
            self.assertIsNone(resolve_point([POINT],"mute",.98,.8,W,H,faces,("point",.99)))
        # Real-world projected geometry can be noisy or foreshortened.
        uncertain=POINT.copy()
        uncertain[8]=uncertain[6]
        self.assertFalse(upright_index(uncertain,W,H))
        self.assertEqual(resolve_point([uncertain],"mute",.98,.8,W,H,FACE,("point",.99)).action_id,23)

    def test_missing_face_needs_strong_mirror_and_index(self):
        p=resolve_point([POINT],"mute",.98,.8,W,H,[],("one",.99))
        self.assertEqual(p.action_id,23)
        self.assertEqual(p.confidence,.99)
        for r in (("point",.89),("mute",.99),("peace",.99),None):
            self.assertIsNone(resolve_point([POINT],"mute",.98,.8,W,H,[],r))
        peace=POINT.copy()
        peace[9:13]=np.array([[437,355],[442,313],[444,270],[446,240]])/[W,H]
        self.assertIsNone(resolve_point([peace],"mute",.98,.8,W,H,[],("point",.99)))

    def test_handedness_symmetric_mirror_candidate(self):
        from hagrid33_features import mirror
        mirrored=mirror([POINT])[0]
        for points,faces in ((POINT,FACE),(mirrored,[(W-340,170,160,160)])):
            p=resolve_point([points],"mute",.98,.8,W,H,faces,("one",.99))
            self.assertEqual(p.action_id,23)
        # No remap for any other original class even if mirror predicted one.
        self.assertIsNone(resolve_point([POINT],"peace",.98,.8,W,H,FACE,("one",.99)))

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
