import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peripheral_neuropathy import baseline
from peripheral_neuropathy.metrics import (accuracy, binary_roc_auc,
                                          confusion_matrix, evaluate,
                                          log_loss, macro_f1, per_class_prf,
                                          roc_curve_points)
from peripheral_neuropathy.mlp import MLPClassifier, softmax


class TestMLP(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        probs = softmax(np.random.default_rng(0).normal(size=(10, 4)))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)

    def test_softmax_numerically_stable(self):
        probs = softmax(np.array([[1000.0, 999.0, 0.0, -1000.0]]))
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertGreater(probs[0, 0], 0.7)

    def test_gradient_check(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(9, 6))
        y = rng.integers(0, 4, size=9)
        model = MLPClassifier(6, hidden_dims=(5,), n_classes=4,
                              l2=1e-3, seed=0)
        _, grad_w, grad_b = model.loss_and_grads(X, y)
        eps = 1e-6
        checked = 0
        for params, grads in ((model.weights, grad_w), (model.biases, grad_b)):
            for layer in range(len(params)):
                it = np.nditer(params[layer], flags=["multi_index"])
                for _ in it:
                    idx = it.multi_index
                    original = params[layer][idx]
                    params[layer][idx] = original + eps
                    loss_plus, _, _ = model.loss_and_grads(X, y)
                    params[layer][idx] = original - eps
                    loss_minus, _, _ = model.loss_and_grads(X, y)
                    params[layer][idx] = original
                    numeric = (loss_plus - loss_minus) / (2 * eps)
                    self.assertAlmostEqual(numeric, grads[layer][idx],
                                           delta=1e-5)
                    checked += 1
        self.assertGreater(checked, 50)

    def test_predict_proba_shape_and_sums(self):
        model = MLPClassifier(8, hidden_dims=(6,), seed=0)
        probs = model.predict_proba(np.zeros((5, 8)))
        self.assertEqual(probs.shape, (5, 4))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)

    def test_learns_separable_problem(self):
        rng = np.random.default_rng(1)
        centres = np.eye(4) * 4.0
        X = np.vstack([centres[c] + rng.normal(0, 0.5, size=(60, 4))
                       for c in range(4)])
        y = np.repeat(np.arange(4), 60)
        model = MLPClassifier(4, hidden_dims=(16,), seed=0)
        model.fit(X, y, epochs=40, batch_size=32, lr=5e-3, seed=0)
        self.assertGreater(accuracy(y, model.predict(X)), 0.95)
        self.assertLess(model.history_["train_loss"][-1],
                        model.history_["train_loss"][0])

    def test_parameter_count(self):
        model = MLPClassifier(72, hidden_dims=(64, 32), n_classes=4)
        self.assertEqual(model.count_parameters(),
                         72 * 64 + 64 + 64 * 32 + 32 + 32 * 4 + 4)

    def test_standardisation_uses_training_stats(self):
        rng = np.random.default_rng(2)
        X = rng.normal(5.0, 2.0, size=(50, 3))
        y = rng.integers(0, 4, size=50)
        model = MLPClassifier(3, hidden_dims=(4,), seed=0)
        model.fit(X, y, epochs=2, seed=0)
        np.testing.assert_allclose(model.mean_, X.mean(axis=0))


class TestMetrics(unittest.TestCase):
    def test_accuracy(self):
        self.assertAlmostEqual(accuracy(np.array([0, 1, 2, 3]),
                                        np.array([0, 1, 0, 3])), 0.75)

    def test_confusion_matrix(self):
        cm = confusion_matrix(np.array([0, 0, 1, 1]),
                              np.array([0, 1, 1, 1]), 2)
        np.testing.assert_array_equal(cm, [[1, 1], [0, 2]])

    def test_per_class_prf_known_values(self):
        rows = per_class_prf(np.array([0, 0, 1, 1]),
                             np.array([0, 1, 1, 1]), 2)
        self.assertAlmostEqual(rows[0]["precision"], 1.0)
        self.assertAlmostEqual(rows[0]["recall"], 0.5)
        self.assertAlmostEqual(rows[1]["precision"], 2 / 3)
        self.assertAlmostEqual(rows[1]["recall"], 1.0)
        self.assertEqual(rows[0]["support"], 2)

    def test_macro_f1_perfect_and_chance(self):
        y = np.array([0, 1, 2, 3])
        self.assertAlmostEqual(macro_f1(y, y, 4), 1.0)
        self.assertAlmostEqual(macro_f1(y, np.zeros(4, dtype=int), 4), 0.1)

    def test_log_loss_known_value(self):
        probs = np.array([[0.5, 0.5], [0.25, 0.75]])
        self.assertAlmostEqual(log_loss(np.array([0, 1]), probs),
                               -0.5 * (np.log(0.5) + np.log(0.75)))

    def test_auc_perfect_and_reversed(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(binary_roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(binary_roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)

    def test_auc_with_ties(self):
        y = np.array([0, 1])
        self.assertAlmostEqual(binary_roc_auc(y, np.array([0.5, 0.5])), 0.5)

    def test_roc_curve_endpoints(self):
        fpr, tpr = roc_curve_points(np.array([0, 0, 1, 1]),
                                    np.array([0.1, 0.4, 0.35, 0.8]))
        self.assertEqual((fpr[0], tpr[0]), (0.0, 0.0))
        self.assertEqual((fpr[-1], tpr[-1]), (1.0, 1.0))

    def test_evaluate_bundle_keys(self):
        rng = np.random.default_rng(0)
        probs = softmax(rng.normal(size=(40, 4)))
        y = rng.integers(0, 4, size=40)
        out = evaluate(y, probs, 4, ["a", "b", "c", "d"])
        for key in ("accuracy", "macro_f1", "log_loss", "ovr_roc_auc_macro",
                    "per_class", "confusion_matrix", "n_samples"):
            self.assertIn(key, out)
        self.assertEqual(out["n_samples"], 40)


class TestBaseline(unittest.TestCase):
    def test_textbook_cases(self):
        self.assertEqual(baseline.predict_one(1.0, 1.0, 1.05), 0)   # normal
        self.assertEqual(baseline.predict_one(0.60, 0.85, 1.5), 1)  # demyel.
        self.assertEqual(baseline.predict_one(0.95, 0.30, 1.1), 2)  # axonal
        self.assertEqual(baseline.predict_one(0.65, 0.35, 1.4), 3)  # mixed

    def test_predict_proba_rows_sum_to_one(self):
        names = ["agg_mean_cv_ratio", "agg_geomean_amp_ratio",
                 "agg_mean_dispersion_index"]
        X = np.array([[1.0, 1.0, 1.0], [0.6, 0.3, 1.4]])
        probs = baseline.predict_proba(X, names)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
        np.testing.assert_array_equal(np.argmax(probs, axis=1), [0, 3])


if __name__ == "__main__":
    unittest.main()
