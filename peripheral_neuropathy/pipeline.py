"""End-to-end experiment: generate -> features -> train -> evaluate -> report.

All data are synthetic.  The shifted test set contains the same latent test
patients regenerated under cold-limb / electrode-placement shift, so the
stress test measures robustness to recording conditions, not to new patients.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import baseline
from .features import build_feature_matrix
from .generator import (CLASS_NAMES, N_CLASSES, generate_dataset,
                        stratified_patient_split)
from .metrics import evaluate
from .mlp import MLPClassifier
from .plotting import (plot_confusion_and_training, plot_example_waveforms,
                       plot_roc_curves)


def run_experiment(seed: int = 42, n_patients: int = 1600, epochs: int = 80,
                   output_dir: str | Path = ".",
                   make_plots: bool = True) -> dict:
    started = time.time()
    output_dir = Path(output_dir)
    patients = generate_dataset(n_patients=n_patients, seed=seed)
    train, val, test = stratified_patient_split(patients, seed=seed)

    X_train, y_train, names = build_feature_matrix(train)
    X_val, y_val, _ = build_feature_matrix(val)
    X_test, y_test, _ = build_feature_matrix(test)

    # Same latent patients under recording-condition shift; keep test IDs.
    shifted_all = generate_dataset(n_patients=n_patients, seed=seed, shift=True)
    test_ids = {p.patient_id for p in test}
    shifted_test = [p for p in shifted_all if p.patient_id in test_ids]
    shifted_test.sort(key=lambda p: p.patient_id)
    test_sorted = sorted(test, key=lambda p: p.patient_id)
    assert [p.patient_id for p in shifted_test] == \
        [p.patient_id for p in test_sorted]
    X_shift, y_shift, _ = build_feature_matrix(shifted_test)

    model = MLPClassifier(input_dim=X_train.shape[1], hidden_dims=(64, 32),
                          n_classes=N_CLASSES, l2=1e-4, seed=seed)
    model.fit(X_train, y_train, X_val, y_val, epochs=epochs,
              batch_size=64, lr=3e-3, seed=seed)

    probs_val = model.predict_proba(X_val)
    probs_test = model.predict_proba(X_test)
    probs_shift = model.predict_proba(X_shift)

    results = {
        "synthetic_data": True,
        "disclaimer": ("All data are synthetic simulations. This is not a "
                       "medical device and must never be used for diagnosis."),
        "seed": seed,
        "n_patients": n_patients,
        "split_sizes": {"train": len(train), "val": len(val),
                        "test": len(test)},
        "n_features": int(X_train.shape[1]),
        "feature_names": names,
        "model": {
            "architecture": [int(X_train.shape[1]), 64, 32, N_CLASSES],
            "parameters": model.count_parameters(),
            "epochs": epochs,
            "optimizer": "Adam (from scratch)",
            "final_train_loss": model.history_["train_loss"][-1],
            "final_val_accuracy": model.history_["val_acc"][-1],
        },
        "mlp_validation": evaluate(y_val, probs_val, N_CLASSES, CLASS_NAMES),
        "mlp_test": evaluate(y_test, probs_test, N_CLASSES, CLASS_NAMES),
        "rule_baseline_test": evaluate(
            y_test, baseline.predict_proba(X_test, names),
            N_CLASSES, CLASS_NAMES),
        "mlp_test_shifted_recording_conditions": evaluate(
            y_shift, probs_shift, N_CLASSES, CLASS_NAMES),
        "rule_baseline_test_shifted": evaluate(
            y_shift, baseline.predict_proba(X_shift, names),
            N_CLASSES, CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "runtime_seconds": round(time.time() - started, 2),
    }

    if make_plots:
        images = output_dir / "docs" / "images"
        images.mkdir(parents=True, exist_ok=True)
        # Representative example per class: amplitude ratio closest to the
        # class median in the test split (not a cherry-picked extreme).
        amp_idx = names.index("agg_geomean_amp_ratio")
        examples = {}
        for label in range(N_CLASSES):
            rows = np.where(y_test == label)[0]
            median_amp = np.median(X_test[rows, amp_idx])
            best = rows[np.argmin(np.abs(X_test[rows, amp_idx] - median_amp))]
            examples[label] = test[best]
        plot_example_waveforms(examples, images / "example_waveforms.png")
        plot_confusion_and_training(
            np.array(results["mlp_test"]["confusion_matrix"]),
            model.history_, images / "confusion_and_training.png")
        plot_roc_curves(y_test, probs_test,
                        results["mlp_test"]["ovr_roc_auc_per_class"],
                        images / "roc_curves.png")

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results


def summarise(results: dict) -> str:
    lines = ["Synthetic NCS classification (seed "
             f"{results['seed']}, {results['n_patients']} synthetic patients)"]
    for key, label in [
            ("mlp_validation", "MLP validation"),
            ("mlp_test", "MLP test"),
            ("rule_baseline_test", "Rule baseline test"),
            ("mlp_test_shifted_recording_conditions", "MLP test, shifted"),
            ("rule_baseline_test_shifted", "Rule baseline test, shifted")]:
        m = results[key]
        lines.append(
            f"{label:32s} acc {m['accuracy']:.3f}  macro-F1 "
            f"{m['macro_f1']:.3f}  OvR AUC {m['ovr_roc_auc_macro']:.3f}  "
            f"log-loss {m['log_loss']:.3f}")
    return "\n".join(lines)
