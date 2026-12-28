"""Offline tests of recording separation and MLP classifier compatibility."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from train_expanded import LABELS, load_local, predict_with_rejection
from train_mlp import create_mlp, split_local, train


class MLPTests(unittest.TestCase):
    def test_split_preserves_previous_test_and_separates_calibration(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for label in LABELS:
                for number in range(4):
                    np.save(folder / f"{label}_{number}.npy", np.full((3, 63), number))
            _, _, _, _, _, previous_test = load_local(folder, 42)
            fit, calibration, test, names = split_local(folder, 42)
            self.assertEqual(names["test"], previous_test)
            for a, b in (("fit", "calibration"), ("fit", "test"), ("calibration", "test")):
                self.assertFalse(set(names[a]) & set(names[b]))
            for x, y in (fit, calibration, test):
                self.assertEqual(x.shape, (len(y), 63))
                self.assertEqual(set(y), set(LABELS))

    def test_requires_non_test_recordings_for_calibration(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for label in LABELS:
                for number in range(2):
                    np.save(folder / f"{label}_{number}.npy", np.zeros((2, 63)))
            with self.assertRaisesRegex(ValueError, "non-test recordings"):
                split_local(folder, 42)

    def test_model_round_trip_and_runtime_classifier_contract(self):
        rng = np.random.default_rng(42)
        y = np.repeat(LABELS, 36)
        x = rng.normal(0, .05, (len(y), 63))
        for i in range(len(LABELS)):
            x[i * 36:(i + 1) * 36, i] += 1
        fit_mask = np.arange(len(x)) % 3 != 0
        model = create_mlp(42).fit(x[fit_mask], y[fit_mask])
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
        calibrated.fit(x[~fit_mask], y[~fit_mask])
        with TemporaryDirectory() as temp:
            for i, candidate in enumerate((model, calibrated)):
                path = Path(temp) / f"test_{i}.joblib"
                joblib.dump(candidate, path)
                restored = joblib.load(path)
                self.assertEqual(restored.n_features_in_, 63)
                self.assertEqual(set(restored.classes_), set(LABELS))
                p = restored.predict_proba(x)
                self.assertEqual(p.shape, (len(y), 7))
                self.assertTrue(np.isfinite(p).all())
                np.testing.assert_allclose(p.sum(axis=1), 1)
                np.testing.assert_allclose(p, candidate.predict_proba(x))
                raw, rejected = predict_with_rejection(restored, x)
                self.assertTrue(set(raw).issubset(LABELS))
                self.assertTrue(set(rejected).issubset(LABELS))

    def test_no_overwrite(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "static_gestures_mlp.joblib").write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                train(folder / "missing.npz", folder, folder)
            self.assertEqual((folder / "static_gestures_mlp.joblib").read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
