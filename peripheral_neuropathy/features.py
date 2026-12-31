"""Hand-crafted features measured from the waveforms themselves.

Nothing here reads the generator's latent parameters.  Onset latency, peak
amplitude, negative-phase area and duration are measured from each recorded
waveform; conduction velocity is the stimulation distance divided by the
proximal-minus-distal onset latency difference, exactly as in a real study.
Amplitude and velocity are also expressed as ratios to fixed published-style
reference values per nerve (constants below, set a priori), which is how NCS
results are usually interpreted.
"""

from __future__ import annotations

import numpy as np

from .generator import (MOTOR_NERVES, SENSORY_NERVES, TIME_MS, Patient)

_EPS = 1e-9


def smooth(wave: np.ndarray, window: int = 5) -> np.ndarray:
    """Centred moving average with edge padding (measurement smoothing)."""
    if window <= 1:
        return wave.astype(float).copy()
    pad = window // 2
    padded = np.pad(wave.astype(float), pad, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def _crossing_time(t0: float, t1: float, y0: float, y1: float,
                   threshold: float) -> float:
    if abs(y1 - y0) < _EPS:
        return t0
    frac = (threshold - y0) / (y1 - y0)
    return t0 + float(np.clip(frac, 0.0, 1.0)) * (t1 - t0)


def measure_waveform(wave: np.ndarray, time_ms: np.ndarray = TIME_MS) -> dict[str, float]:
    """Measure onset latency, peak, area and duration of one waveform.

    Onset is the last crossing of 5% of peak amplitude before the negative
    peak (walking back from the peak avoids triggering on baseline noise);
    offset is the first return above that threshold after the peak.
    """
    y = smooth(wave)
    peak_idx = int(np.argmin(y))
    peak_amplitude = float(-y[peak_idx])
    threshold = -0.05 * peak_amplitude

    onset_idx = peak_idx
    while onset_idx > 0 and y[onset_idx] < threshold:
        onset_idx -= 1
    if onset_idx < peak_idx:
        onset = _crossing_time(time_ms[onset_idx], time_ms[onset_idx + 1],
                               y[onset_idx], y[onset_idx + 1], threshold)
    else:
        onset = float(time_ms[peak_idx])

    offset_idx = peak_idx
    while offset_idx < len(y) - 1 and y[offset_idx] < threshold:
        offset_idx += 1
    if offset_idx > peak_idx:
        offset = _crossing_time(time_ms[offset_idx - 1], time_ms[offset_idx],
                                y[offset_idx - 1], y[offset_idx], threshold)
    else:
        offset = float(time_ms[peak_idx])

    lo = max(int(np.searchsorted(time_ms, onset)), 0)
    hi = min(int(np.searchsorted(time_ms, offset)) + 1, len(y))
    negative = np.minimum(y[lo:hi], 0.0)
    area = float(-np.trapz(negative, time_ms[lo:hi])) if hi - lo > 1 else 0.0

    half = -0.5 * peak_amplitude
    below_half = np.where(y < half)[0]
    half_width = (float(time_ms[below_half[-1]] - time_ms[below_half[0]])
                  if len(below_half) > 1 else 0.0)

    return {
        "onset_latency_ms": float(onset),
        "peak_latency_ms": float(time_ms[peak_idx]),
        "peak_amplitude": peak_amplitude,
        "area": area,
        "duration_ms": float(max(offset - onset, 0.0)),
        "half_width_ms": half_width,
    }


def extract_patient_features(patient: Patient) -> dict[str, float]:
    """Fixed-length feature dict for one patient, from waveforms only."""
    feats: dict[str, float] = {}
    cv_ratios, amp_ratios, dispersions = [], [], []

    for nerve in MOTOR_NERVES:
        distal = measure_waveform(patient.distal[nerve.name])
        proximal = measure_waveform(patient.proximal[nerve.name])
        delta = proximal["onset_latency_ms"] - distal["onset_latency_ms"]
        velocity = nerve.distance_mm / delta if delta > 0.2 else 0.0
        cv_ratio = velocity / nerve.base_cv_ms
        amp_ratio = distal["peak_amplitude"] / nerve.base_amplitude_mv
        prox_amp_ratio = (proximal["peak_amplitude"]
                          / max(distal["peak_amplitude"], _EPS))
        prox_area_ratio = proximal["area"] / max(distal["area"], _EPS)
        dispersion_index = (proximal["duration_ms"]
                            / max(distal["duration_ms"], _EPS))
        p = nerve.name
        feats[f"{p}_distal_latency"] = distal["onset_latency_ms"]
        feats[f"{p}_log_amplitude"] = float(np.log(distal["peak_amplitude"] + _EPS))
        feats[f"{p}_amp_ratio"] = amp_ratio
        feats[f"{p}_area"] = distal["area"]
        feats[f"{p}_duration"] = distal["duration_ms"]
        feats[f"{p}_cv"] = velocity
        feats[f"{p}_cv_ratio"] = cv_ratio
        feats[f"{p}_prox_amp_ratio"] = prox_amp_ratio
        feats[f"{p}_prox_area_ratio"] = prox_area_ratio
        feats[f"{p}_dispersion_index"] = dispersion_index
        cv_ratios.append(cv_ratio)
        amp_ratios.append(amp_ratio)
        dispersions.append(dispersion_index)

    sensory_amp_ratios = []
    for nerve in SENSORY_NERVES:
        m = measure_waveform(patient.sensory[nerve.name])
        amp_ratio = m["peak_amplitude"] / nerve.base_amplitude_uv
        p = nerve.name
        feats[f"{p}_peak_latency"] = m["peak_latency_ms"]
        feats[f"{p}_log_amplitude"] = float(np.log(m["peak_amplitude"] + _EPS))
        feats[f"{p}_amp_ratio"] = amp_ratio
        feats[f"{p}_area"] = m["area"]
        feats[f"{p}_duration"] = m["duration_ms"]
        sensory_amp_ratios.append(amp_ratio)
        amp_ratios.append(amp_ratio)

    lat = patient.f_wave_latencies_ms
    present = ~np.isnan(lat)
    feats["f_wave_persistence"] = float(present.mean())
    if present.any():
        vals = lat[present]
        feats["f_wave_min_latency"] = float(vals.min())
        feats["f_wave_mean_latency"] = float(vals.mean())
        feats["f_wave_chronodispersion"] = float(vals.max() - vals.min())
        feats["f_wave_latency_std"] = float(vals.std())
        feats["f_wave_mean_amplitude"] = float(
            patient.f_wave_amplitudes_mv[present].mean())
    else:
        # Absent F-waves: latency features set to a fixed sentinel beyond the
        # plausible range so the model can learn "absent" as its own signal.
        feats["f_wave_min_latency"] = 90.0
        feats["f_wave_mean_latency"] = 95.0
        feats["f_wave_chronodispersion"] = 0.0
        feats["f_wave_latency_std"] = 0.0
        feats["f_wave_mean_amplitude"] = 0.0

    feats["agg_mean_cv_ratio"] = float(np.mean(cv_ratios))
    feats["agg_min_cv_ratio"] = float(np.min(cv_ratios))
    feats["agg_geomean_amp_ratio"] = float(
        np.exp(np.mean(np.log(np.maximum(amp_ratios, _EPS)))))
    feats["agg_geomean_sensory_amp_ratio"] = float(
        np.exp(np.mean(np.log(np.maximum(sensory_amp_ratios, _EPS)))))
    feats["agg_mean_dispersion_index"] = float(np.mean(dispersions))
    feats["agg_max_dispersion_index"] = float(np.max(dispersions))
    return feats


def build_feature_matrix(patients: list[Patient]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Stack per-patient features into (X, y, feature_names)."""
    if not patients:
        raise ValueError("no patients supplied")
    dicts = [extract_patient_features(p) for p in patients]
    names = list(dicts[0].keys())
    X = np.array([[d[name] for name in names] for d in dicts], dtype=float)
    y = np.array([p.label for p in patients], dtype=int)
    if not np.all(np.isfinite(X)):
        raise ValueError("feature matrix contains non-finite values")
    return X, y, names
