"""Figures generated from the actual experiment run (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .generator import CLASS_NAMES, TIME_MS, Patient
from .metrics import roc_curve_points

CLASS_COLOURS = ["#2e7d32", "#1565c0", "#c62828", "#6a1b9a"]


def plot_example_waveforms(patients_by_class: dict[int, Patient],
                           path: Path) -> None:
    """Median motor CMAP (distal + proximal) and sural SNAP per class."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=False)
    for label, patient in sorted(patients_by_class.items()):
        colour = CLASS_COLOURS[label]
        name = CLASS_NAMES[label]
        axes[0].plot(TIME_MS, patient.distal["median_motor"],
                     color=colour, lw=1.6, label=name)
        axes[1].plot(TIME_MS, patient.proximal["median_motor"],
                     color=colour, lw=1.6, label=name)
        axes[2].plot(TIME_MS, patient.sensory["sural_sensory"],
                     color=colour, lw=1.6, label=name)
    axes[0].set_title("Median motor CMAP, distal stimulation")
    axes[1].set_title("Median motor CMAP, proximal stimulation")
    axes[2].set_title("Sural SNAP")
    axes[0].set_ylabel("Amplitude (mV)")
    axes[2].set_ylabel("Amplitude (uV)")
    for ax in axes:
        ax.set_xlabel("Time (ms)")
        ax.set_xlim(0, 18)
        ax.axhline(0, color="grey", lw=0.7)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Representative synthetic waveforms (median amplitude per class)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion_and_training(confusion: np.ndarray, history: dict,
                                path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    cm = np.asarray(confusion, dtype=float)
    normalised = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = axes[0].imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_xticks(range(len(CLASS_NAMES)))
    axes[0].set_yticks(range(len(CLASS_NAMES)))
    axes[0].set_xticklabels(CLASS_NAMES, rotation=30, ha="left", fontsize=8)
    axes[0].set_yticklabels(CLASS_NAMES, fontsize=8)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].set_title("MLP test confusion (row-normalised)")
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            axes[0].text(j, i, f"{int(cm[i, j])}\n{normalised[i, j]:.2f}",
                         ha="center", va="center", fontsize=8,
                         color="white" if normalised[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=axes[0], shrink=0.85)

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    axes[1].plot(epochs, history["train_loss"], label="train")
    if history.get("val_loss"):
        axes[1].plot(epochs, history["val_loss"], label="validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-entropy + L2")
    axes[1].set_title("Training loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    axes[2].plot(epochs, history["train_acc"], label="train")
    if history.get("val_acc"):
        axes[2].plot(epochs, history["val_acc"], label="validation")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_ylim(0, 1.02)
    axes[2].set_title("Accuracy")
    axes[2].grid(alpha=0.25)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_roc_curves(y_true: np.ndarray, probs: np.ndarray,
                    auc_per_class: dict[str, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    for c, name in enumerate(CLASS_NAMES):
        fpr, tpr = roc_curve_points((y_true == c).astype(int), probs[:, c])
        ax.plot(fpr, tpr, color=CLASS_COLOURS[c], lw=1.8,
                label=f"{name} (AUC {auc_per_class[name]:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1.0, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC curves, MLP on held-out test patients")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
