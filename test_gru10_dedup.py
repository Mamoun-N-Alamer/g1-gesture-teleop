"""Test the dataset audit without using synthetic data for model training."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from gru10_features import save_clip
from test_gru10 import fixture
from train_gru10 import clip_fingerprint, load_data, unique_clips


def points(i):
    raw=fixture()
    raw[:,0,:,0]+=i/1000.
    return raw


class DuplicateTests(unittest.TestCase):
    def test_same_group_label_kept_once_without_removal(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            save_clip(root,points(1),"wave","person1","webcam")
            save_clip(root,points(1),"wave","person1","webcam")
            splits,classes,rep=unique_clips(root,["person2"],["person3"])
            self.assertEqual(len(splits["train"]),1)
            self.assertEqual(classes,["wave"])
            self.assertEqual(rep["same_group_label_duplicates_removed"],1)
            self.assertEqual(rep["ambiguous_duplicate_clips_excluded"],0)
            self.assertEqual(len(list(root.rglob("*.npz"))),2)

    def test_cross_participant_and_conflicting_labels_excluded(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for group in ("person1","person2","person3"):
                save_clip(root,points(1),"wave",group,"webcam")
            save_clip(root,points(2),"wave","person1","webcam")
            save_clip(root,points(2),"neutral","person1","webcam")
            save_clip(root,points(3),"wave","person2","webcam")
            splits,classes,rep=unique_clips(root,["person2"],["person3"])
            self.assertEqual(len(splits["train"]),0)
            self.assertEqual(len(splits["validation"]),1)
            self.assertEqual(len(splits["test"]),0)
            self.assertEqual(classes,["neutral","wave"])
            self.assertEqual(rep["ambiguous_duplicate_clips_excluded"],5)
            self.assertEqual(rep["retained_clips"],1)

    def test_insufficient_after_dedup_still_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for n,(group,count) in enumerate((("person1",10),("person2",3),("person3",3))):
                for k,label in enumerate(("wave","neutral")):
                    for i in range(count):
                        j=i if not (group=="person3" and label=="wave") else 0
                        save_clip(root,points(n*40+k*20+j),label,group,"webcam")
            with self.assertRaisesRegex(ValueError,"test: need >= 3 unique real clips.*wave"):
                load_data(root,["person2"],["person3"])

    def test_nan_and_signed_zero_canonicalized(self):
        raw=points(1)
        other=raw.copy()
        other[:,0,:,2]=-0.
        bits=other.view(np.uint32)
        bits[np.isnan(other)]=0x7fc00001
        self.assertEqual(clip_fingerprint(raw),clip_fingerprint(other))


if __name__=="__main__":
    unittest.main()
