import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peripheral_neuropathy.generator import (
    CLASS_NAMES, MOTOR_NERVES, N_F_WAVE_TRIALS, N_SAMPLES, SENSORY_NERVES,
    generate_dataset, generate_patient, stratified_patient_split)


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patients = generate_dataset(400, seed=7)

    def test_balanced_classes(self):
        counts = [sum(p.label == c for p in self.patients) for c in range(4)]
        self.assertEqual(counts, [100, 100, 100, 100])

    def test_waveform_shapes(self):
        p = self.patients[0]
        for nerve in MOTOR_NERVES:
            self.assertEqual(p.distal[nerve.name].shape, (N_SAMPLES,))
            self.assertEqual(p.proximal[nerve.name].shape, (N_SAMPLES,))
        for nerve in SENSORY_NERVES:
            self.assertEqual(p.sensory[nerve.name].shape, (N_SAMPLES,))
        self.assertEqual(len(p.f_wave_latencies_ms), N_F_WAVE_TRIALS)

    def test_unique_patient_ids(self):
        ids = [p.patient_id for p in self.patients]
        self.assertEqual(len(ids), len(set(ids)))

    def test_deterministic_with_seed(self):
        a = generate_dataset(40, seed=123)
        b = generate_dataset(40, seed=123)
        for pa, pb in zip(a, b):
            self.assertEqual(pa.label, pb.label)
            np.testing.assert_allclose(pa.distal["median_motor"],
                                       pb.distal["median_motor"])

    def test_different_seed_differs(self):
        a = generate_dataset(40, seed=1)
        b = generate_dataset(40, seed=2)
        self.assertFalse(np.allclose(a[0].distal["median_motor"],
                                     b[0].distal["median_motor"]))

    def test_invalid_label_rejected(self):
        with self.assertRaises(ValueError):
            generate_patient(0, 9, np.random.default_rng(0))

    def test_indivisible_cohort_rejected(self):
        with self.assertRaises(ValueError):
            generate_dataset(41, seed=0)

    def test_class_latent_ordering(self):
        # Demyelinating slowest, axonal lowest amplitude, on average.
        def mean_truth(label, key):
            return np.mean([p.truth[key] for p in self.patients
                            if p.label == label])
        self.assertLess(mean_truth(1, "cv_factor"), mean_truth(2, "cv_factor"))
        self.assertLess(mean_truth(2, "cv_factor"), mean_truth(0, "cv_factor"))
        self.assertLess(mean_truth(2, "amp_factor"), mean_truth(1, "amp_factor"))
        self.assertGreater(mean_truth(1, "dispersion"),
                           mean_truth(0, "dispersion"))
        self.assertGreater(mean_truth(0, "f_persistence"),
                           mean_truth(1, "f_persistence"))

    def test_f_wave_absent_has_zero_amplitude(self):
        for p in self.patients:
            absent = np.isnan(p.f_wave_latencies_ms)
            self.assertTrue(np.all(p.f_wave_amplitudes_mv[absent] == 0.0))

    def test_shift_keeps_same_latent_patients(self):
        plain = generate_dataset(80, seed=5)
        shifted = generate_dataset(80, seed=5, shift=True)
        by_id = {p.patient_id: p for p in shifted}
        for p in plain:
            self.assertEqual(p.label, by_id[p.patient_id].label)
            self.assertAlmostEqual(p.truth["cv_factor"],
                                   by_id[p.patient_id].truth["cv_factor"])

    def test_class_names(self):
        self.assertEqual(CLASS_NAMES,
                         ["normal", "demyelinating", "axonal", "mixed"])


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patients = generate_dataset(400, seed=11)
        cls.train, cls.val, cls.test = stratified_patient_split(
            cls.patients, seed=11)

    def test_split_sizes(self):
        self.assertEqual((len(self.train), len(self.val), len(self.test)),
                         (240, 80, 80))

    def test_patient_disjoint(self):
        sets = [{p.patient_id for p in s}
                for s in (self.train, self.val, self.test)]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])

    def test_stratified(self):
        for split in (self.train, self.val, self.test):
            counts = [sum(p.label == c for p in split) for c in range(4)]
            self.assertEqual(len(set(counts)), 1)

    def test_bad_fractions_rejected(self):
        with self.assertRaises(ValueError):
            stratified_patient_split(self.patients, fractions=(0.5, 0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
