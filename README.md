# Peripheral Neuropathy Nerve Conduction Classifier

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-from--scratch%20MLP-orange)
![Tests](https://img.shields.io/badge/tests-54%20passing-brightgreen)
![Data](https://img.shields.io/badge/data-100%25%20synthetic-purple)
![Licence](https://img.shields.io/badge/licence-MIT-lightgrey)

Classifying peripheral neuropathy patterns — **normal**, **demyelinating**,
**axonal** and **mixed** — from nerve conduction study (NCS) waveforms, with a
multilayer perceptron written from scratch in NumPy (hand-derived backprop,
Adam, gradient-checked in the tests), a transparent fixed-threshold rule
baseline, and a recording-condition distribution-shift stress test.

> ⚠️ **All data in this project are synthetic simulations.** No patient data
> is used anywhere. This is **not a medical device**, has never seen a real
> recording, and must **never be used for diagnosis** or any clinical purpose.
> The numbers below measure how well the model learns the simulator's own
> rules — nothing more.

## Why this project

Nerve conduction studies are interpreted through a small set of physiological
ideas: demyelination *slows* conduction and disperses the waveform, axonal
loss *shrinks* amplitudes while velocity is preserved, and mixed disease does
both. That makes NCS a clean testbed for honest ML methodology:

- features **measured from waveforms** (onset latency, amplitude, area,
  duration, proximal/distal ratios, conduction velocity, F-wave statistics),
  never from the generator's hidden parameters;
- **patient-disjoint** train/val/test splits, because nerves from one patient
  share physiology and a nerve-level split would leak;
- a **rule baseline with thresholds fixed a priori**, so the neural net has to
  beat textbook reasoning, not just chance;
- a **distribution-shift stress test** (cold limb + poor electrode placement)
  applied to the *same* latent test patients, because recording conditions are
  where real NCS interpretation gets hard.

## What's inside

| Component | File | What it does |
|---|---|---|
| Waveform generator | `peripheral_neuropathy/generator.py` | Synthetic CMAP/SNAP waveforms for 8 nerves + 20 F-wave trials per patient, class-conditional latency/amplitude/velocity/dispersion/block, continuous severity, patient-level physiology |
| Feature extraction | `peripheral_neuropathy/features.py` | 72 features measured from waveforms only: per-nerve latency, log-amplitude, amplitude ratio, area, duration, velocity, proximal/distal amplitude & area ratios, dispersion index, F-wave persistence/latency/chronodispersion, aggregates |
| MLP from scratch | `peripheral_neuropathy/mlp.py` | 72 → 64 → 32 → 4 ReLU network, softmax cross-entropy, L2, Adam, mini-batches; analytic gradients verified against finite differences |
| Rule baseline | `peripheral_neuropathy/baseline.py` | Fixed thresholds on mean velocity ratio, geometric-mean amplitude ratio and dispersion; no fitted parameters |
| Metrics from scratch | `peripheral_neuropathy/metrics.py` | Accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, one-vs-rest ROC-AUC (Mann–Whitney with midranks), log loss |
| Pipeline + plots | `peripheral_neuropathy/pipeline.py`, `plotting.py` | End-to-end experiment, `results.json`, three figures from the actual run |
| CLI | `peripheral_neuropathy/cli.py`, `scripts/run_experiment.py` | Reproduce everything with one command |
| Tests | `tests/` | 54 `unittest` tests: generator, features, gradient check, metrics, baseline, pipeline |

## Synthetic dataset

1,600 synthetic patients (400 per class, seed 42), split patient-disjoint and
stratified into 960 train / 320 validation / 320 test. Each patient has:

- **4 motor nerves** (median, ulnar, peroneal, tibial), each recorded at a
  distal and a proximal stimulation site — conduction velocity comes from the
  known distance divided by the measured onset-latency difference;
- **4 sensory nerves** (median, ulnar, sural, radial);
- **20 F-wave trials** (persistence, minimum/mean latency, chronodispersion).

Class effects (qualitative, textbook-style): demyelinating patients get
marked slowing, temporal dispersion, proximal amplitude drop (conduction
block) and prolonged, often absent F-waves with relatively preserved distal
amplitude; axonal patients lose amplitude/area with near-normal velocity;
mixed patients get both. A continuous per-patient severity means mild cases
overlap neighbouring classes, so the task is not trivially separable.

![Representative synthetic waveforms](docs/images/example_waveforms.png)

## Results (real measured numbers, seed 42)

Held-out test set: 320 synthetic patients never used in training.

| Model / condition | Accuracy | Macro-F1 | OvR ROC-AUC | Log loss |
|---|---:|---:|---:|---:|
| MLP (validation, 320 patients) | 0.966 | 0.966 | 0.997 | 0.125 |
| **MLP (test)** | **0.950** | **0.950** | **0.997** | **0.212** |
| Rule baseline (test) | 0.728 | 0.727 | 0.819 | 0.886 |
| MLP, shifted recording conditions | 0.847 | 0.843 | 0.957 | 1.043 |
| Rule baseline, shifted | 0.413 | 0.360 | 0.608 | 1.500 |

Per-class performance of the MLP on the test set (80 patients per class):

| Class | Precision | Recall | F1 | OvR AUC |
|---|---:|---:|---:|---:|
| normal | 0.974 | 0.950 | 0.962 | 0.999 |
| demyelinating | 0.918 | 0.975 | 0.945 | 0.996 |
| axonal | 0.951 | 0.963 | 0.957 | 0.999 |
| mixed | 0.961 | 0.912 | 0.936 | 0.995 |

Confusion matrix (rows = true, columns = predicted):

|  | normal | demyelinating | axonal | mixed |
|---|---:|---:|---:|---:|
| **normal** | 76 | 0 | 4 | 0 |
| **demyelinating** | 0 | 78 | 0 | 2 |
| **axonal** | 2 | 0 | 77 | 1 |
| **mixed** | 0 | 7 | 0 | 73 |

![Confusion matrix and training curves](docs/images/confusion_and_training.png)

![One-vs-rest ROC curves](docs/images/roc_curves.png)

## Honest interpretation

- The MLP (95.0% test accuracy) clearly beats the fixed-threshold rules
  (72.8%), mostly by using all 72 features jointly — dispersion, F-wave
  behaviour and per-nerve patterns — instead of three aggregate ratios. The
  rules' weakest point is demyelinating vs mixed (39 of 80 demyelinating
  patients called mixed), because a single amplitude threshold cannot tell
  "amplitude mildly reduced by dispersion" from true axonal loss.
- The remaining MLP errors are exactly where physiology says they should be:
  mixed called demyelinating (7/80, the mild-axonal-loss end of mixed) and
  normal called axonal (4/80, low-amplitude healthy variants). No normal
  patient was called demyelinating and vice versa — velocity separation is
  strong in the simulator.
- **Distribution shift hurts a lot.** Under cold-limb slowing plus electrode
  amplitude loss, MLP accuracy falls from 0.950 to 0.847 and log loss jumps
  from 0.212 to 1.043: the model becomes confidently wrong, mainly calling
  mixed patients demyelinating (34/80) because everything looks slower. The
  rule baseline collapses to 0.413 — fixed thresholds have no defence against
  a systematic velocity shift. This is the most clinically relevant finding in
  the project, and it is a *warning*, not a success.
- Validation loss rises after roughly epoch 15 while validation accuracy stays
  flat: the network keeps sharpening its confidence on training patients
  without generalising better. Earlier stopping or stronger regularisation
  would likely improve calibration (test log loss 0.212 is mediocre for 95%
  accuracy).
- **None of this transfers to real patients.** The simulator encodes my
  textbook-style assumptions; a model scoring 95% here has learned those
  assumptions back. Real NCS data has entrapments, radiculopathies, diabetes,
  age/height effects, technical artefacts and overlapping aetiologies that
  this generator does not model.

## How to run

```bash
pip install -r requirements.txt          # numpy + matplotlib only
python scripts/run_experiment.py         # full run, writes results.json + figures
python -m unittest discover -s tests -v  # 54 tests
```

Options: `--seed`, `--n-patients`, `--epochs`, `--output-dir`, `--no-plots`.
The full experiment (1,600 patients, 80 epochs) takes about 20 seconds.

## Project structure

```
peripheral-neuropathy-nerve-conduction-classifier/
├── peripheral_neuropathy/
│   ├── generator.py    # synthetic CMAP/SNAP/F-wave generation
│   ├── features.py     # 72 waveform-measured features
│   ├── mlp.py          # NumPy MLP, hand-derived backprop + Adam
│   ├── baseline.py     # fixed-threshold rule baseline
│   ├── metrics.py      # metrics from scratch
│   ├── plotting.py     # figures from the actual run
│   ├── pipeline.py     # end-to-end experiment + shift stress test
│   └── cli.py
├── scripts/run_experiment.py
├── tests/              # 54 unittest tests
├── docs/images/        # waveforms, confusion+training, ROC
├── results.json        # real measured metrics from the seed-42 run
├── requirements.txt
└── LICENSE
```

## Limitations

- 100% synthetic data from hand-designed distributions; no real recordings,
  no clinical validation, **not a medical device, never for diagnosis**.
- Four clean classes only — no entrapment, radiculopathy, motor neuron
  disease, myopathy, or combined pathologies; no age/height/sex covariates.
- Waveform morphology is a dispersed-Gaussian approximation, not a
  biophysical fibre model; reference values are plausible constants, not
  laboratory norms.
- Single seed, single split; no cross-validation or confidence intervals.
- The shift stress test is one hand-chosen shift direction, not a survey of
  real recording variability.

## Licence

MIT — see [LICENSE](LICENSE).
