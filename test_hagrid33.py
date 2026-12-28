"""Offline tests for expanded static recognition schema."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from hagrid33_features import (GESTURES,PAIR_GESTURES,FEATURE_COUNT,frame_features,
                               mirror,decode_probabilities,valid_points,NumpyMLP,SCHEMA)
from train_hagrid33 import check_frame


def hand(x):
    p=np.random.default_rng(12).uniform(.0,.1,(21,2))
    p[0]=[0,0]
    p[[5,9,13,17],1]=.09
    return p+[x,.3]


class Hagrid33Tests(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(len(GESTURES),34)
        self.assertEqual(len(PAIR_GESTURES),7)
        self.assertTrue("no_gesture" in GESTURES)
        self.assertEqual(frame_features([hand(.1)]).shape,(FEATURE_COUNT,))
        self.assertEqual(frame_features([hand(.1),hand(.7)]).shape,(FEATURE_COUNT,))
        self.assertTrue(np.isfinite(frame_features(mirror([hand(.1),hand(.7)]))).all())

    def test_pair_order_invariance(self):
        a,b=hand(.1),hand(.7)
        np.testing.assert_allclose(frame_features([a,b]),frame_features([b,a]))
        self.assertFalse(np.allclose(frame_features([a,b]),frame_features([a,hand(.5)])))

    def test_invalid(self):
        self.assertIsNone(valid_points(np.zeros((21,2))))
        with self.assertRaises(ValueError):
            frame_features([np.zeros((21,2))])
        with self.assertRaises(ValueError):
            frame_features([])

    def test_reject_pair_with_one_hand(self):
        p=np.zeros(len(GESTURES))
        p[GESTURES.index("hand_heart")]=.95
        self.assertEqual(decode_probabilities(GESTURES,p,1)[0],"no_gesture")
        self.assertEqual(decode_probabilities(GESTURES,p,2)[0],"hand_heart")
        self.assertEqual(decode_probabilities(GESTURES,p*.3,2)[0],"no_gesture")

    def test_portable_weights(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.npz"
            dims=(FEATURE_COUNT,192,128,64,len(GESTURES))
            arrays={}
            for i in range(4):
                arrays[f"w{i}"]=np.zeros((dims[i],dims[i+1]),dtype=np.float32)
                arrays[f"b{i}"]=np.zeros(dims[i+1],dtype=np.float32)
            arrays["b3"][GESTURES.index("palm")]=10.
            np.savez_compressed(path,schema=SCHEMA,classes=np.asarray(GESTURES),
                                threshold=.7,mean=np.zeros(FEATURE_COUNT),
                                scale=np.ones(FEATURE_COUNT),**arrays)
            model=NumpyMLP(path)
            p=model.predict_proba([frame_features([hand(.1)])])[0]
            self.assertAlmostEqual(float(p.sum()),1.,places=5)
            self.assertEqual(decode_probabilities(model.classes_,p,1)[0],"palm")

    def test_training_requires_both_hands_for_pair(self):
        a,b=hand(.1).tolist(),hand(.7).tolist()
        row={"labels":["holy","holy"],"hand_landmarks":[a,b],
             "bboxes":[[.09,.29,.13,.13],[.69,.29,.13,.13]],"united_label":["holy"]}
        self.assertIsNotNone(check_frame(row,"holy"))
        row["hand_landmarks"][1]=[]
        self.assertIsNone(check_frame(row,"holy"))

if __name__=="__main__":
    unittest.main()
