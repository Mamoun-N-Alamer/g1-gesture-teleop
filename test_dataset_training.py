"""Offline tests for HaGRID import and experimental training; no camera/robot."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np

from dataset_import import (LABEL_MAP, PUBLIC_LABELS, group_id, subject_split, valid_box,
                            mirrored_crop, matching_hand, records, split_limits)
from train_expanded import LABELS, load_local, load_public, predict_with_rejection, train


def fake_hand(x, y):
    return [SimpleNamespace(x=x, y=y, z=0.) for _ in range(21)]


class DatasetTests(unittest.TestCase):
    def test_labels_and_subjects(self):
        self.assertEqual(LABEL_MAP["palm"], "STOP")
        self.assertNotIn("stop", LABEL_MAP)  # flat palm could be salute
        self.assertEqual(LABEL_MAP["fist"], "FIST")
        self.assertEqual(sum(split_limits(1000).values()), 1000)
        g = group_id("same subject")
        self.assertEqual(subject_split(g, 42), subject_split(g, 42))
        self.assertEqual(len(g), 64)

    def test_bbox_and_match(self):
        self.assertIsNone(valid_box([0, 0, -1, 1]))
        self.assertIsNone(valid_box([0, 0, float("nan"), 1]))
        box = valid_box([.2, .3, .2, .4])
        coords, target = mirrored_crop(box, 640, 480)
        self.assertGreater(coords[2], coords[0])
        center = ((target[0] + target[2]) / 2, (target[1] + target[3]) / 2)
        inside = fake_hand(*center)
        self.assertEqual(matching_hand([inside, fake_hand(-1, -1)], target), 0)
        self.assertIsNone(matching_hand([inside, inside], target))
        self.assertIsNone(matching_hand([fake_hand(-1, -1)], target))

    def test_archive_join_and_ignored_labels(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.zip"
            entries = {
                "present": {"user_id": "person1", "bboxes": [[.1,.2,.1,.2], [.4,.4,.1,.2]],
                            "labels": ["palm", "no_gesture"]},
                "absent": {"user_id": "person1", "bboxes": [[.1,.2,.1,.2]], "labels": ["palm"]},
                "no_subject": {"bboxes": [[.1,.2,.1,.2]], "labels": ["palm"]},
                "excluded": {"user_id":"person2", "bboxes":[[.1,.2,.1,.2]], "labels":["stop"]},
            }
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("root/ann_train_val/palm.json", json.dumps(entries))
                for key in ("present", "no_subject", "excluded"):
                    archive.writestr(f"root/hagrid_30k/train_val_palm/{key}.jpg", b"fixture")
            with zipfile.ZipFile(path) as archive:
                rows, skipped = records(archive, 42)
            self.assertEqual(len(rows), 2)
            self.assertEqual({row[3] for row in rows}, {"STOP", "OTHER"})
            self.assertEqual(len({row[4] for row in rows}), 1)
            self.assertEqual(len({row[5] for row in rows}), 1)
            self.assertEqual(skipped["missing_subject"], 1)


class TrainingTests(unittest.TestCase):
    def make_public(self, path, leak=False):
        rng = np.random.default_rng(3)
        values, labels, groups, splits, origins = [], [], [], [], []
        for s in ("train", "val", "test"):
            for i, label in enumerate(PUBLIC_LABELS):
                for j in range(3):
                    values.append(rng.normal(i, .1, 63))
                    labels.append(label)
                    groups.append(f"{s}-{j}" if not leak else f"same-{j}")
                    splits.append(s)
                    origins.append(f"{s}-{i}-{j}")
        np.savez(path, x=values, y=labels, group=groups, split=splits,
                 origin=origins, metadata=json.dumps({"fixture": True}))

    def make_local(self, path):
        rng = np.random.default_rng(4)
        for i, label in enumerate(LABELS):
            for j in range(3):
                np.save(path / f"{label}_{j}.npy", rng.normal(i, .1, (5, 63)))

    def test_public_leak_rejected(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "public.npz"
            self.make_public(p, leak=True)
            with self.assertRaisesRegex(ValueError, "leakage"):
                load_public(p)

    def test_local_recording_split(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.make_local(p)
            tx, ty, vx, vy, train_names, test_names = load_local(p, 42)
            self.assertFalse(set(train_names) & set(test_names))
            self.assertEqual(set(ty), set(LABELS))
            self.assertEqual(set(vy), set(LABELS))

    def test_thresholds(self):
        class Model:
            classes_ = np.array(["FIST", "LIKE", "STOP"])
            def predict_proba(self, _):
                return np.array([[.79, .1, .11], [.10, .75, .15], [.08, .1, .82]])
        raw, accepted = predict_with_rejection(Model(), np.zeros((3, 63)))
        np.testing.assert_equal(raw, ["FIST", "LIKE", "STOP"])
        np.testing.assert_equal(accepted, ["OTHER", "LIKE", "STOP"])

    def test_training_smoke_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            public = p / "public.npz"
            self.make_public(public)
            self.make_local(p)
            out = p / "out"
            report = train(public, p, out, None, 42, trees=3)
            self.assertTrue(report["experiment_only"])
            self.assertTrue((out / "static_gestures_candidate.joblib").exists())
            self.assertTrue((out / "evaluation.json").exists())
            self.assertFalse((out / "static_gestures.joblib").exists())
            with self.assertRaises(FileExistsError):
                train(public, p, out, None, 42, trees=3)


if __name__ == "__main__":
    unittest.main()
