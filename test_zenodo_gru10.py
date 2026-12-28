"""Metadata and software tests, not a training dataset or accuracy results."""
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np

from zenodo_gru10 import (Trial, EXPECTED_TRIALS, SAMPLE_FRAMES, read_timings,
                           audit_members, parse_member, motion_window,
                           neutral_windows, quality, export_window)
from gru10_features import read_clip
from gru10 import preview_mapping


def layout(old=False):
    return [f"wrapper/class_{c:02}/User{22 if old and u==14 else u:02}_/"
            f"User{22 if old and u==14 else u:02}_{t}.avi"
            for c,u,t in sorted(EXPECTED_TRIALS)]


class ZenodoTest(unittest.TestCase):
    def test_names_and_audit(self):
        self.assertEqual(parse_member("class_03/User02_/Video1.avi"),(3,2,1))
        names,alias=audit_members(layout())
        self.assertEqual(len(names),1701)
        self.assertFalse(alias)
        names,alias=audit_members(layout(True))
        self.assertTrue(alias)
        self.assertIn("User22_",names[(1,14,1)])
        with self.assertRaises(ValueError): audit_members(layout()[:-1])
        with self.assertRaises(ValueError): audit_members(layout()+[layout()[0]])
        with self.assertRaises(ValueError): parse_member("class_01/User01_/unknown.avi")

    def test_timings_strict(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"timing.csv"
            fields=["class","user"]+[f"{name}_{i}" for i in range(1,4)
                                    for name in ("start_frame","end_frame","exec_time")]
            with path.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for c in range(1,28):
                    for u in range(1,22):
                        row={"class":c,"user":u}
                        for t in range(1,4):
                            row.update({f"start_frame_{t}":30,f"end_frame_{t}":59,
                                        f"exec_time_{t}":1.})
                        w.writerow(row)
            self.assertEqual(len(read_timings(path)),1701)
            with path.open("a") as f: f.write("1,1,30,59,1,30,59,1,30,59,1\n")
            with self.assertRaises(ValueError): read_timings(path)

    def test_windows_no_retiming(self):
        short=Trial(1,1,1,36,69)
        idx=motion_window(short)
        self.assertEqual(len(idx),20)
        self.assertTrue(np.all(np.diff(SAMPLE_FRAMES[idx])==3))
        active=np.flatnonzero((SAMPLE_FRAMES>=36)&(SAMPLE_FRAMES<=69))
        self.assertTrue(set(active)<=set(idx))
        long=Trial(12,1,1,1,119)
        self.assertEqual(tuple(motion_window(long)[[0,-1]]),(20,39))
        self.assertIsNone(motion_window(Trial(1,1,1,1,5)))
        neutral=Trial(1,1,1,70,90)
        self.assertTrue(neutral_windows(neutral))
        for w in neutral_windows(neutral):
            self.assertTrue(SAMPLE_FRAMES[w[-1]]<=64 or SAMPLE_FRAMES[w[0]]>=96)

    def test_visible_active_and_export(self):
        # Numeric shape fixture for testing I/O only; no synthetic training.
        p=np.full((40,2,21,3),np.nan,np.float32)
        p[:,1,:,0]=np.arange(21)*.004+.2
        p[:,1,:,1]=np.arange(21)*.002+.2
        p[:,1,:,2]=0
        t=Trial(3,14,2,36,69); idx=motion_window(t)
        self.assertTrue(quality(p,idx,t,True))
        lost=p.copy()
        lost[(SAMPLE_FRAMES>=36)&(SAMPLE_FRAMES<=69)]=np.nan
        self.assertFalse(quality(lost,idx,t,True))
        with tempfile.TemporaryDirectory() as temp:
            out=export_window(Path(temp),p,idx,"zenodo_03",t,"test.avi")
            raw,label,group,src=read_clip(out)
            self.assertEqual(raw.shape,(20,2,21,3))
            self.assertEqual((label,group,src),("zenodo_03","zenodo_u14","annotated_video"))
            self.assertEqual(out,export_window(Path(temp),p,idx,"zenodo_03",t,"test.avi"))
            self.assertEqual(len(list(Path(temp).rglob("*.npz"))),1)

    def test_mapping_explicit(self):
        self.assertEqual(preview_mapping([]),{})
        self.assertEqual(preview_mapping(["12=wave","3=swipe_up"]),{"zenodo_12":"wave","zenodo_03":"swipe_up"})
        for invalid in ("12=clap","28=wave","foo","3=hands_up"):
            with self.assertRaises(ValueError): preview_mapping([invalid])


if __name__=="__main__":
    unittest.main()
