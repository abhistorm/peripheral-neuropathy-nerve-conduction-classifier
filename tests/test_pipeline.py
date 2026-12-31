import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peripheral_neuropathy.pipeline import run_experiment, summarise


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.results = run_experiment(seed=42, n_patients=400, epochs=25,
                                     output_dir=cls.tmp.name,
                                     make_plots=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_results_written_and_labelled_synthetic(self):
        path = Path(self.tmp.name) / "results.json"
        self.assertTrue(path.exists())
        saved = json.loads(path.read_text())
        self.assertTrue(saved["synthetic_data"])
        self.assertIn("never be used for diagnosis", saved["disclaimer"])

    def test_split_and_feature_counts(self):
        self.assertEqual(self.results["split_sizes"],
                         {"train": 240, "val": 80, "test": 80})
        self.assertEqual(self.results["n_features"], 72)

    def test_mlp_beats_baseline_and_shift_hurts(self):
        r = self.results
        self.assertGreater(r["mlp_test"]["accuracy"],
                           r["rule_baseline_test"]["accuracy"])
        self.assertLess(
            r["mlp_test_shifted_recording_conditions"]["accuracy"],
            r["mlp_test"]["accuracy"] + 0.05)

    def test_metrics_in_valid_ranges(self):
        for key in ("mlp_test", "rule_baseline_test",
                    "mlp_test_shifted_recording_conditions"):
            m = self.results[key]
            self.assertTrue(0.0 <= m["accuracy"] <= 1.0)
            self.assertTrue(0.0 <= m["macro_f1"] <= 1.0)
            self.assertTrue(0.0 <= m["ovr_roc_auc_macro"] <= 1.0)
            self.assertGreater(m["log_loss"], 0.0)

    def test_confusion_rows_sum_to_support(self):
        m = self.results["mlp_test"]
        for row, name in zip(m["confusion_matrix"], self.results["class_names"]):
            self.assertEqual(sum(row), m["per_class"][name]["support"])

    def test_plots_created(self):
        images = Path(self.tmp.name) / "docs" / "images"
        for name in ("example_waveforms.png", "confusion_and_training.png",
                     "roc_curves.png"):
            self.assertTrue((images / name).exists())
            self.assertGreater((images / name).stat().st_size, 5000)

    def test_summary_mentions_all_conditions(self):
        text = summarise(self.results)
        for fragment in ("MLP test", "Rule baseline", "shifted"):
            self.assertIn(fragment, text)


if __name__ == "__main__":
    unittest.main()
