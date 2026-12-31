"""Synthetic nerve conduction study (NCS) waveform generator.

Every waveform in this project is simulated from the class-conditional
distributions defined here.  No patient data of any kind is used, and the
output must never be treated as a medical measurement.

Physiology encoded (qualitatively, for a teaching / ML benchmark):

* **Normal** -- conduction velocity, amplitude and dispersion all near the
  reference values for each nerve.
* **Demyelinating** -- myelin loss slows conduction markedly, prolongs distal
  and F-wave latencies, increases temporal dispersion and can produce a
  proximal/distal amplitude drop (conduction block), while distal amplitude
  is comparatively preserved.
* **Axonal** -- loss of axons reduces CMAP/SNAP amplitude and area, while
  conduction velocity of the surviving fibres stays near normal.
* **Mixed** -- both mechanisms together.

Each synthetic patient has a continuous severity, so mild cases overlap the
neighbouring classes and the task is not trivially separable.  A patient-level
physiological factor (age-like slowing, overall amplitude scale) is shared
across that patient's nerves, which is why evaluation must split by patient.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASS_NAMES = ["normal", "demyelinating", "axonal", "mixed"]
N_CLASSES = len(CLASS_NAMES)

# Recording window shared by every waveform.
TIME_MS = np.arange(0.0, 25.0, 0.1)  # 250 samples, 0.1 ms apart
N_SAMPLES = len(TIME_MS)
N_F_WAVE_TRIALS = 20


@dataclass(frozen=True)
class MotorNerve:
    name: str
    distance_mm: float          # distal-to-proximal stimulation distance
    base_cv_ms: float           # reference conduction velocity (m/s == mm/ms)
    base_distal_latency_ms: float
    base_amplitude_mv: float    # reference distal CMAP amplitude
    base_duration_ms: float


@dataclass(frozen=True)
class SensoryNerve:
    name: str
    base_peak_latency_ms: float
    base_amplitude_uv: float    # reference SNAP amplitude (microvolts)
    base_duration_ms: float


MOTOR_NERVES = [
    MotorNerve("median_motor", 230.0, 55.0, 3.6, 9.0, 5.0),
    MotorNerve("ulnar_motor", 240.0, 56.0, 3.0, 8.0, 4.6),
    MotorNerve("peroneal_motor", 320.0, 48.0, 4.2, 5.0, 5.4),
    MotorNerve("tibial_motor", 380.0, 46.0, 4.8, 7.0, 6.0),
]

SENSORY_NERVES = [
    SensoryNerve("median_sensory", 3.4, 35.0, 1.8),
    SensoryNerve("ulnar_sensory", 3.0, 25.0, 1.7),
    SensoryNerve("sural_sensory", 4.0, 18.0, 2.0),
    SensoryNerve("radial_sensory", 2.6, 30.0, 1.6),
]

# Reference F-wave minimum latency (tibial) for a healthy synthetic subject.
BASE_F_WAVE_LATENCY_MS = 48.0


@dataclass
class Patient:
    """One synthetic subject: waveforms plus F-wave trials.

    ``truth`` holds the latent generating parameters.  It exists for analysis
    and tests only; the feature extractor never reads it.
    """

    patient_id: int
    label: int
    distal: dict[str, np.ndarray] = field(default_factory=dict)
    proximal: dict[str, np.ndarray] = field(default_factory=dict)
    sensory: dict[str, np.ndarray] = field(default_factory=dict)
    f_wave_latencies_ms: np.ndarray = field(
        default_factory=lambda: np.full(N_F_WAVE_TRIALS, np.nan))
    f_wave_amplitudes_mv: np.ndarray = field(
        default_factory=lambda: np.zeros(N_F_WAVE_TRIALS))
    truth: dict[str, float] = field(default_factory=dict)

    @property
    def label_name(self) -> str:
        return CLASS_NAMES[self.label]


def _class_parameters(label: int, rng: np.random.Generator) -> dict[str, float]:
    """Sample patient-level latent parameters for one class."""
    severity = float(rng.beta(2.0, 2.0))  # 0 = mild, 1 = severe
    if label == 0:  # normal
        cv = rng.normal(1.0, 0.045)
        amp = float(np.exp(rng.normal(0.0, 0.16)))
        dispersion = rng.uniform(0.03, 0.16)
        block = rng.uniform(0.88, 1.0)
        f_persistence = rng.uniform(0.85, 1.0)
        f_latency_factor = rng.normal(1.0, 0.03)
    elif label == 1:  # demyelinating: slow, dispersed, blocked, amp kept
        cv = 0.80 - 0.30 * severity + rng.normal(0.0, 0.03)
        amp = (0.98 - 0.38 * severity) * float(np.exp(rng.normal(0.0, 0.14)))
        dispersion = 0.35 + 0.60 * severity + rng.normal(0.0, 0.05)
        block = rng.uniform(0.42, 0.82)
        f_persistence = rng.uniform(0.10, 0.60)
        f_latency_factor = 1.18 + 0.45 * severity + rng.normal(0.0, 0.04)
    elif label == 2:  # axonal: amplitude lost, velocity near normal
        cv = 0.98 - 0.13 * severity + rng.normal(0.0, 0.03)
        amp = (0.70 - 0.47 * severity) * float(np.exp(rng.normal(0.0, 0.14)))
        dispersion = 0.08 + 0.22 * severity + rng.normal(0.0, 0.04)
        block = rng.uniform(0.84, 1.0)
        f_persistence = rng.uniform(0.40, 0.85)
        f_latency_factor = 1.0 + 0.10 * severity + rng.normal(0.0, 0.03)
    else:  # mixed: both mechanisms
        cv = 0.90 - 0.27 * severity + rng.normal(0.0, 0.03)
        amp = (0.78 - 0.47 * severity) * float(np.exp(rng.normal(0.0, 0.14)))
        dispersion = 0.28 + 0.45 * severity + rng.normal(0.0, 0.05)
        block = rng.uniform(0.58, 0.92)
        f_persistence = rng.uniform(0.20, 0.65)
        f_latency_factor = 1.10 + 0.32 * severity + rng.normal(0.0, 0.04)
    return {
        "severity": severity,
        "cv_factor": float(np.clip(cv, 0.38, 1.12)),
        "amp_factor": float(np.clip(amp, 0.08, 1.6)),
        "dispersion": float(np.clip(dispersion, 0.0, 1.2)),
        "block_factor": float(np.clip(block, 0.3, 1.0)),
        "f_persistence": float(np.clip(f_persistence, 0.0, 1.0)),
        "f_latency_factor": float(f_latency_factor),
    }


def _waveform(onset_ms: float, amplitude: float, duration_ms: float,
              dispersion: float, noise_sd: float,
              rng: np.random.Generator) -> np.ndarray:
    """Biphasic CMAP/SNAP-like waveform from dispersed sub-components.

    The negative phase is a sum of five fibre-group components whose peak
    times spread out with ``dispersion`` (temporal dispersion), followed by a
    smaller positive after-wave.  Phase cancellation is implicit: spreading
    the components lowers and widens the summed peak.
    """
    t = TIME_MS
    peak_ms = onset_ms + 0.38 * duration_ms
    sigma = max(duration_ms / 4.5, 0.12)
    spread = dispersion * 1.1
    offsets = rng.normal(0.0, max(spread, 1e-6), size=5)
    weights = rng.uniform(0.6, 1.4, size=5)
    weights = weights / weights.sum()
    wave = np.zeros_like(t)
    for offset, weight in zip(offsets, weights):
        centre = peak_ms + offset
        # Sharper rising edge than falling edge, as in a real CMAP, so the
        # measured onset latency sits close to the true onset.
        sigma_eff = np.where(t < centre, 0.5 * sigma, sigma)
        wave -= amplitude * weight * np.exp(-0.5 * ((t - centre) / sigma_eff) ** 2)
        wave += (0.32 * amplitude * weight
                 * np.exp(-0.5 * ((t - centre - 2.6 * sigma) / (1.5 * sigma)) ** 2))
    # Baseline wander plus measurement noise.
    phase = rng.uniform(0.0, 2.0 * np.pi)
    wave += 0.01 * amplitude * np.sin(2.0 * np.pi * t / 25.0 + phase)
    wave += rng.normal(0.0, noise_sd, size=t.shape)
    return wave


def generate_patient(patient_id: int, label: int, rng: np.random.Generator,
                     shift: bool = False) -> Patient:
    """Generate one synthetic patient.

    ``shift=True`` applies the distribution-shift stress condition: a cold
    limb (slower conduction, longer duration, slightly larger amplitude)
    combined with poorer electrode placement (smaller recorded amplitude,
    latency jitter, more noise).  The same RNG draws are consumed either way,
    so a shifted dataset generated with the same seed contains the *same*
    latent patients under shifted recording conditions.
    """
    if label not in range(N_CLASSES):
        raise ValueError(f"label must be in [0, {N_CLASSES}), got {label}")
    params = _class_parameters(label, rng)
    # Patient-wide physiology shared across nerves (age-like effects).
    patient_cv = float(rng.normal(1.0, 0.035))
    patient_amp = float(np.exp(rng.normal(0.0, 0.13)))

    cv_shift = 0.85 if shift else 1.0        # cold limb slows conduction
    amp_shift = 1.10 * 0.72 if shift else 1.0  # cold gain, electrode loss
    duration_shift = 1.15 if shift else 1.0
    noise_shift = 1.8 if shift else 1.0

    patient = Patient(patient_id=patient_id, label=label, truth=dict(params))

    for nerve in MOTOR_NERVES:
        nerve_cv = (params["cv_factor"] * patient_cv
                    * float(rng.normal(1.0, 0.04)) * cv_shift)
        nerve_amp = (params["amp_factor"] * patient_amp
                     * float(np.exp(rng.normal(0.0, 0.18))) * amp_shift)
        jitter = float(rng.normal(0.0, 0.16 if shift else 0.02))
        # Distal latency prolongs as conduction slows, but sub-linearly.
        latency_factor = 1.0 + 0.7 * (1.0 / max(nerve_cv, 0.2) - 1.0)
        distal_onset = nerve.base_distal_latency_ms * latency_factor + jitter
        conduction_time = nerve.distance_mm / (nerve.base_cv_ms * nerve_cv)
        proximal_onset = distal_onset + conduction_time
        distal_amp = nerve.base_amplitude_mv * nerve_amp
        # Proximal amplitude additionally suffers conduction block and
        # dispersion-related phase cancellation over the longer segment.
        proximal_amp = (distal_amp * params["block_factor"]
                        / (1.0 + 0.45 * params["dispersion"]))
        distal_duration = (nerve.base_duration_ms
                           * (1.0 + 0.55 * params["dispersion"]) * duration_shift)
        proximal_duration = distal_duration * (1.0 + 0.75 * params["dispersion"])
        patient.distal[nerve.name] = _waveform(
            distal_onset, distal_amp, distal_duration,
            params["dispersion"] * 0.6, 0.03 * noise_shift, rng)
        patient.proximal[nerve.name] = _waveform(
            proximal_onset, proximal_amp, proximal_duration,
            params["dispersion"], 0.03 * noise_shift, rng)

    for nerve in SENSORY_NERVES:
        nerve_cv = (params["cv_factor"] * patient_cv
                    * float(rng.normal(1.0, 0.04)) * cv_shift)
        # Sensory amplitudes fall earlier/harder in axonal loss.
        sensory_amp_factor = params["amp_factor"] ** 1.15
        nerve_amp = (sensory_amp_factor * patient_amp
                     * float(np.exp(rng.normal(0.0, 0.22))) * amp_shift)
        jitter = float(rng.normal(0.0, 0.16 if shift else 0.02))
        latency_factor = 1.0 + 0.7 * (1.0 / max(nerve_cv, 0.2) - 1.0)
        onset = nerve.base_peak_latency_ms * latency_factor + jitter
        duration = (nerve.base_duration_ms
                    * (1.0 + 0.5 * params["dispersion"]) * duration_shift)
        patient.sensory[nerve.name] = _waveform(
            onset, nerve.base_amplitude_uv * nerve_amp, duration,
            params["dispersion"] * 0.7, 1.2 * noise_shift, rng)

    # F-wave trials: persistence, minimum latency and chronodispersion.
    present = rng.random(N_F_WAVE_TRIALS) < params["f_persistence"]
    chronodispersion = 1.5 + 6.0 * params["dispersion"]
    latencies = (BASE_F_WAVE_LATENCY_MS * params["f_latency_factor"]
                 / cv_shift
                 + np.abs(rng.normal(0.0, chronodispersion, N_F_WAVE_TRIALS)))
    amplitudes = np.abs(rng.normal(0.35, 0.15, N_F_WAVE_TRIALS)) \
        * params["amp_factor"]
    patient.f_wave_latencies_ms = np.where(present, latencies, np.nan)
    patient.f_wave_amplitudes_mv = np.where(present, amplitudes, 0.0)
    return patient


def generate_dataset(n_patients: int = 1600, seed: int = 42,
                     shift: bool = False) -> list[Patient]:
    """Balanced synthetic cohort, shuffled deterministically by ``seed``."""
    if n_patients % N_CLASSES != 0:
        raise ValueError("n_patients must be divisible by the number of classes")
    rng = np.random.default_rng(seed)
    patients: list[Patient] = []
    per_class = n_patients // N_CLASSES
    pid = 0
    for label in range(N_CLASSES):
        for _ in range(per_class):
            patients.append(generate_patient(pid, label, rng, shift=shift))
            pid += 1
    order = rng.permutation(len(patients))
    return [patients[i] for i in order]


def stratified_patient_split(patients: list[Patient], seed: int = 42,
                             fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
                             ) -> tuple[list[Patient], list[Patient], list[Patient]]:
    """Patient-disjoint stratified train/val/test split.

    Patients are the sampling unit, so no patient (and none of their nerves)
    can appear in two splits -- the leakage failure mode of nerve-level splits.
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    splits: list[list[Patient]] = [[], [], []]
    for label in range(N_CLASSES):
        group = [p for p in patients if p.label == label]
        idx = rng.permutation(len(group))
        n_train = int(round(fractions[0] * len(group)))
        n_val = int(round(fractions[1] * len(group)))
        for rank, i in enumerate(idx):
            bucket = 0 if rank < n_train else 1 if rank < n_train + n_val else 2
            splits[bucket].append(group[i])
    return splits[0], splits[1], splits[2]
