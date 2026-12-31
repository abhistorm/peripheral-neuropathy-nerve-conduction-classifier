import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peripheral_neuropathy.features import (build_feature_matrix,
                                           extract_patient_features,
                                           measure_waveform, smooth)
from peripheral_neuropathy.generator import TIME_MS, generate_dataset


class TestMeasureWaveform(unittest.TestCase):
    def _synthetic_cmap(self, onset=4.0, amplitude=8.0, sigma=0.8):
        peak = onset + 1.5
        return -amplitude * np.exp(-0.5 * ((TIME_MS - peak) / sigma) ** 2)

    def test_peak_amplitude_recovered(self):
        m = measure_waveform(self._synthetic_cmap(amplitude=8.0))
        self.assertAlmostEqual(m["peak_amplitude"], 8.0, delta=0.4)

    def test_peak_latency_recovered(self):
        m = measure_waveform(self._synthetic_cmap(onset=4.0))
        self.assertAlmostEqual(m["peak_latency_ms"], 5.5, delta=0.15)

    def test_onset_before_peak(self):
        m = measure_waveform(self._synthetic_cmap())
        self.assertLess(m["onset_latency_ms"], m["peak_latency_ms"])
        self.assertGreater(m["onset_latency_ms"], 2.0)

    def test_area_and_duration_positive(self):
        m = measure_waveform(self._synthetic_cmap())
        self.assertGreater(m["area"], 0.0)
        self.assertGreater(m["duration_ms"], 0.0)
        self.assertGreater(m["half_width_ms"], 0.0)

    def test_larger_amplitude_larger_area(self):
        small = measure_waveform(self._synthetic_cmap(amplitude=2.0))
        large = measure_waveform(self._synthetic_cmap(amplitude=10.0))
        self.assertGreater(large["area"], small["area"])

    def test_smooth_preserves_length_and_reduces_noise(self):
        rng = np.random.default_rng(0)
        noisy = rng.normal(0, 1, 250)
        smoothed = smooth(noisy, 9)
        self.assertEqual(len(smoothed), 250)
        self.assertLess(smoothed.std(), noisy.std())


class TestPatientFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patients = generate_dataset(400, seed=3)
        cls.X, cls.y, cls.names = build_feature_matrix(cls.patients)

    def test_feature_count_and_uniqueness(self):
        self.assertEqual(self.X.shape, (400, 72))
        self.assertEqual(len(self.names), len(set(self.names)))

    def test_all_finite(self):
        self.assertTrue(np.all(np.isfinite(self.X)))

    def test_labels_match_patients(self):
        np.testing.assert_array_equal(
            self.y, [p.label for p in self.patients])

    def test_measured_class_ordering(self):
        # Features are measured from waveforms, yet must recover the
        # physiology: demyelinating slowest, axonal smallest amplitudes.
        def class_mean(feature, label):
            return self.X[self.y == label, self.names.index(feature)].mean()
        self.assertLess(class_mean("agg_mean_cv_ratio", 1),
                        class_mean("agg_mean_cv_ratio", 2))
        self.assertLess(class_mean("agg_mean_cv_ratio", 2),
                        class_mean("agg_mean_cv_ratio", 0))
        self.assertLess(class_mean("agg_geomean_amp_ratio", 2),
                        class_mean("agg_geomean_amp_ratio", 1))
        self.assertGreater(class_mean("agg_mean_dispersion_index", 1),
                           class_mean("agg_mean_dispersion_index", 0))
        self.assertGreater(class_mean("f_wave_persistence", 0),
                           class_mean("f_wave_persistence", 1))

    def test_normal_velocity_near_reference(self):
        idx = self.names.index("agg_mean_cv_ratio")
        self.assertAlmostEqual(float(self.X[self.y == 0, idx].mean()), 1.0,
                               delta=0.08)

    def test_single_patient_dict_matches_matrix_row(self):
        feats = extract_patient_features(self.patients[0])
        row = [feats[name] for name in self.names]
        np.testing.assert_allclose(row, self.X[0])

    def test_empty_cohort_rejected(self):
        with self.assertRaises(ValueError):
            build_feature_matrix([])

    def test_shift_slows_measured_velocity(self):
        shifted = generate_dataset(400, seed=3, shift=True)
        Xs, ys, _ = build_feature_matrix(shifted)
        idx = self.names.index("agg_mean_cv_ratio")
        self.assertLess(Xs[:, idx].mean(), self.X[:, idx].mean())


if __name__ == "__main__":
    unittest.main()
