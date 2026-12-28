"""Deterministic software tests, NOT gesture training data or accuracy tests."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from gru10_features import (EMPTY, FEATURES, FRAMES, SCHEMA, Timeline, features,
                            motion_stats, save_clip, read_clip, NumpyGRU)

def fixture():
    # Test values only: valid rank and numerical trajectory, not actual hands.
    a=np.full((FRAMES,2,21,3),np.nan,np.float32)
    a[:,0,:,0]=np.arange(21)*.004+.2
    a[:,0,:,1]=np.arange(21)*.002+.2
    a[:,0,:,2]=0.
    return a

class Tests(unittest.TestCase):
    def test_time_grid(self):
        t=Timeline()
        for i in range(20):
            t.add(i/10,EMPTY)
        self.assertEqual(t.window().shape,(20,2,21,3))
        self.assertFalse(t.due(1.91))
        self.assertTrue(t.due(2.01))

    def test_missing_not_repeated(self):
        t=Timeline()
        p=fixture()[0]
        t.add(0.,p)
        t.add(.3,p)
        self.assertEqual(len(t.frames),4)
        self.assertTrue(np.isnan(t.frames[1]).all())
        self.assertTrue(np.isnan(t.frames[2]).all())
        t.add(1.,p)
        self.assertEqual(len(t.frames),1)

    def test_motion_retained(self):
        raw=fixture()
        a=features(raw)
        self.assertEqual(a.shape,(FRAMES,FEATURES))
        self.assertTrue(np.allclose(a[:,63:69],0))
        raw[:,0,:,0]+=np.linspace(0,.2,FRAMES)[:,None]
        b=features(raw)
        self.assertGreater(float(b[-1,63]),1.)
        self.assertGreater(motion_stats(raw)[0][1],1.)
        self.assertTrue(np.isfinite(b).all())
        self.assertTrue(np.all(b[:,71:142]==0))

    def test_io_and_reject(self):
        with tempfile.TemporaryDirectory() as temp:
            file=save_clip(temp,fixture(),"wave","test_group","webcam")
            raw,label,group,src=read_clip(file)
            self.assertEqual((label,group,src),("wave","test_group","webcam"))
            np.testing.assert_equal(raw,fixture())
            with self.assertRaises(ValueError):
                save_clip(temp,fixture(),"clap","test_group","webcam")
            with self.assertRaises(ValueError):
                save_clip(temp, np.stack([EMPTY]*FRAMES),"neutral","test_group","webcam")

    def test_export_parity(self):
        try:
            import torch
            from train_gru10 import GRU
        except ImportError:
            self.skipTest("PyTorch CPU training environment not installed")
        torch.manual_seed(17)
        model=GRU(2).eval()
        raw=fixture()
        raw[:,0,:,0]+=np.linspace(0,.1,FRAMES)[:,None]
        x=features(raw)
        mean=np.zeros(FEATURES,np.float32); std=np.ones(FEATURES,np.float32)
        s={k:v.detach().numpy() for k,v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"test.npz"
            np.savez(path,schema=SCHEMA,frames=FRAMES,classes=["neutral","wave"],mean=mean,std=std,
                     wi=s["gru.weight_ih_l0"],wh=s["gru.weight_hh_l0"],bi=s["gru.bias_ih_l0"],
                     bh=s["gru.bias_hh_l0"],wo=s["out.weight"],bo=s["out.bias"])
            with torch.no_grad():
                expected=model(torch.from_numpy(x[None])).softmax(-1).numpy()[0]
            np.testing.assert_allclose(NumpyGRU(path).predict(raw),expected,atol=1e-5)

if __name__=="__main__":
    unittest.main()
