"""The deployed MLP uses exactly the source branch's label/side interface."""
import unittest
from types import SimpleNamespace

import numpy as np

from commands import Interpreter
from hagrid33_features import GESTURES, NumpyMLP, frame_features
from static_mlp_adapter import CLASS_MAP, MODEL, classify_mlp, load_mlp, unmirror_landmarks

# Artificial landmarks for software/inference tests, not training data or
# recognition-accuracy measurements.
XY=np.array([[.40,.78],[.43,.74],[.46,.71],[.48,.69],[.50,.66],
             [.40,.63],[.40,.55],[.40,.46],[.40,.37],
             [.37,.64],[.37,.59],[.38,.62],[.38,.65],
             [.34,.66],[.34,.61],[.35,.64],[.35,.67],
             [.31,.69],[.31,.65],[.32,.68],[.32,.70]])


class FakeMLP:
    classes_=np.array(GESTURES)

    def __init__(self, label, confidence=.97):
        self.label,self.confidence=label,confidence
        self.last=None

    def predict_proba(self, x):
        self.last=np.asarray(x)
        p=np.zeros(len(self.classes_))
        p[self.classes_==self.label]=self.confidence
        other="no_gesture" if self.label!="no_gesture" else "palm"
        p[self.classes_==other]=1-self.confidence
        return p[None,:]


class AdapterTests(unittest.TestCase):
    def test_original_labels_and_confidence(self):
        for label,expected in CLASS_MAP.items():
            model=FakeMLP(label)
            self.assertEqual(classify_mlp(model,XY),(expected,.97))
            np.testing.assert_array_equal(model.last[0],frame_features([XY]))
        for label in ("mute","grip","ok","dislike","no_gesture","hand_heart","peace_inverted"):
            self.assertEqual(classify_mlp(FakeMLP(label),XY)[0],"OTHER")
        for label in ("palm","one","point","fist"):
            self.assertEqual(classify_mlp(FakeMLP(label,.79),XY)[0],"OTHER")
        for label in ("like","stop","peace"):
            self.assertEqual(classify_mlp(FakeMLP(label,.75),XY)[0],CLASS_MAP[label])
            self.assertEqual(classify_mlp(FakeMLP(label,.69),XY)[0],"OTHER")
        self.assertEqual(classify_mlp(FakeMLP("point"),None),("OTHER",0.0))

    def test_mirrored_detector_to_original_coords(self):
        mirrored=[SimpleNamespace(x=1-x,y=y) for x,y in XY]
        np.testing.assert_allclose(unmirror_landmarks(mirrored),XY)

    def test_original_interpreter_command_contract(self):
        for label,command,side in (("point","POINT","RIGHT"),("one","POINT","RIGHT"),
                                   ("fist","HANDS_UP","BOTH"),("peace","CLAP","BOTH"),
                                   ("palm","STOP","RIGHT"),("stop","SALUTE","RIGHT"),
                                   ("like","LIKE","RIGHT")):
            predicted,score=classify_mlp(FakeMLP(label),XY)
            hand={"side":"Right","label":predicted,"confidence":score,"wrist_x":.5,"wrist_y":.5}
            interpreter=Interpreter()
            events=[]
            for i in range(8):
                events.extend(interpreter.update([hand],i/30))
            self.assertTrue(any(e[:2]==(command,side) for e in events),(label,events))

    def test_real_bundled_model_load_and_inference(self):
        model=load_mlp()
        self.assertIsInstance(model,NumpyMLP)
        self.assertEqual(len(model.classes_),34)
        p=model.predict_proba([frame_features([XY])])[0]
        self.assertTrue(np.isfinite(p).all())
        self.assertAlmostEqual(float(p.sum()),1.,places=5)
        self.assertTrue(MODEL.is_file())
        import gestures
        self.assertEqual(gestures.classify(model,{"mlp_xy":XY,"vector":np.zeros(63)}),
                         classify_mlp(model,XY))


if __name__=="__main__":
    unittest.main()
