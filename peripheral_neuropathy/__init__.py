"""Peripheral neuropathy nerve conduction classifier (synthetic data only).

Not a medical device.  Never use for diagnosis.
"""

from .generator import CLASS_NAMES, generate_dataset, stratified_patient_split
from .mlp import MLPClassifier
from .pipeline import run_experiment

__all__ = ["CLASS_NAMES", "MLPClassifier", "generate_dataset",
           "run_experiment", "stratified_patient_split"]
__version__ = "1.0.0"
