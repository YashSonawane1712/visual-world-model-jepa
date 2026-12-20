# 🔮 Visual JEPA World Model

### Calibrated Action-Conditioned Visual Latent Prediction Under Observation Shifts

**A JEPA-inspired predictive world-modelling study on Gymnasium `Pendulum-v1`.**
A compact CNN-GRU model learns from **rendered RGB frames and applied torque only**, predicts the *latent* representation of future frames with a Gaussian head, and is evaluated for rollout accuracy, uncertainty calibration and robustness to visual corruptions.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red) ![Gymnasium](https://img.shields.io/badge/Gymnasium-Pendulum--v1-green) ![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Technology Stack](#-technology-stack)
- [Method and Architecture](#-method-and-architecture)
- [Dataset](#-dataset)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Reproducing the Study](#-reproducing-the-study)
- [Testing](#-testing)
- [Limitations and Research Integrity](#-limitations-and-research-integrity)
- [Future Improvements](#-future-improvements)
- [License](#-license)
- [Author](#-author)

---

## 🌱 Overview

Pixel-level future-frame generation spends capacity on visual detail that may not matter for predicting how a physical system evolves. This project instead predicts how a *learned latent state* changes under an action, in the spirit of Joint-Embedding Predictive Architectures (JEPA), and asks three controlled questions:

1. Does conditioning on the applied torque improve multi-step latent prediction?
2. Do the predicted variances track the actual prediction errors (calibration)?
3. How do Gaussian noise, brightness shifts and blur on the *observed* frames affect prediction and calibration?

It also compares a CNN-GRU backbone with a ViT + Transformer backbone and ablates the probabilistic head, multi-step training and the anti-collapse regulariser.

> **Scope note.** The model predicts latent vectors, not images, and contains no policy or planner. A 2025 IFAC paper on JEPA state-space models (simple pendulum from images) and 2026 work on uncertainty in JEPA-style world models overlap with this setting; this repository is a controlled empirical study, not a claim of a first visual JEPA for the pendulum.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 👁️ Visual-only inputs | Encoder and predictor receive only RGB frames and torque; simulator state is stored separately and used only for diagnostics. Enforced by tests. |
| 🧠 JEPA-inspired design | Online encoder, EMA target encoder (stop-gradient), action-conditioned latent predictor. |
| 🎲 Probabilistic prediction | Gaussian mean and log-variance heads trained with a multi-step NLL objective. |
| 🔁 Recursive rollouts | Evaluated at horizons 1, 3, 5 and 10 without teacher forcing. |
| 📏 Calibration analysis | Binned predicted-vs-empirical variance, variance ratio, uncertainty-error rank correlation. |
| 🌫️ Observation shifts | Gaussian noise, brightness and blur applied to the context frames (targets stay clean). |
| 🔬 Linear probe | Checks whether pendulum angle/velocity are linearly readable from the latents. |
| 🧪 Ablations | No-action, deterministic MSE, K=1 training, no variance regulariser, ViT+Transformer backbone (optional ViT+SSM, single-frame). |
| ♻️ Reproducible | Seeded data generation, episode-level split, logged configs, environment info and checkpoint hashes; the full model is repeated over three seeds with mean ± sd tables and figures. |

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10+ (tested on 3.12) | Implementation |
| PyTorch | Models and training |
| Gymnasium (`classic-control`) | `Pendulum-v1` simulator and RGB rendering |
| NumPy, pandas, SciPy | Data handling and metrics |
| scikit-learn | Linear probe (ridge regression) |
| Matplotlib | Figures |
| pytest | Unit and acceptance tests |

---

## 🏗️ Method and Architecture

```
 Four RGB frames  o[t-3] o[t-2] o[t-1] o[t]            (64 x 64 x 3, values in [0, 1])
        │
        ▼   shared per-frame encoder (CNN)  ->  4 x 128-d embeddings
        ▼   temporal module (GRU)           ->  context latent z[t]  (128-d)
        │
        │            torque a[t] (normalised to [-1, 1])
        │                    │
        └────────►  Action-conditioned MLP predictor  ◄──────┘
                             │
                  mean mu[t+1], log-variance l[t+1]
                             │   recursive rollout on predicted means
                             ▼
                 mu[t+2] ... mu[t+K]

 Future frames ► EMA target encoder (CNN + GRU, stop-gradient) ► target latents z*[t+1..t+K]

 Loss = (1/K) Σ_k Gaussian-NLL(z*[t+k] | mu, l)  +  β · variance-floor regulariser
```

* **Backbones.** A: CNN + GRU (default). B: ViT (8×8 patches, 4 layers, 4 heads, width 128) + 2-layer Transformer temporal encoder. C (optional): ViT + small diagonal state-space (S4D-style) block in pure PyTorch.
* **Target.** Latent of the *shifted* four-frame window ending at `o[t+k]`, produced by an EMA copy of the online encoder (τ = 0.996, updated after every optimizer step).
* **Implementation choices.** Residual mean update (`mu = z + delta`) and LayerNorm on the predictor input; both are config switches.
* Full method description: [`docs/METHODS.md`](docs/METHODS.md).

---

## 🗂️ Dataset

No external dataset is needed. Data is **generated reproducibly** from the public Gymnasium `Pendulum-v1` simulator:

| Property | Value |
|---|---|
| Episodes | 150 (200 steps each), per-episode seeds derived from global seed 42 |
| Behaviour policy | Uniform random torque in [-2, 2] |
| Frames | Rendered with `render_mode="rgb_array"`, resized to 64×64 RGB (uint8) |
| Alignment | `a_t` is applied between `o_t` and `o_{t+1}` (verified against the Pendulum physics in `scripts/02_validate_data.py`) |
| Split | 70 / 15 / 15 **by episode** (105 / 22 / 23), never by frame |
| Evaluation-only labels | `theta`, `theta_dot` in separate `*_eval.npz` files |

---

## 📊 Results

> All numbers are generated from `results/metrics/` and `results/tables/` of the runs in this repository (held-out test episodes: 23 episodes, 4,324 windows). The **full model was trained with three seeds (42, 43, 44)**; every other variant, the corruption sweep and the probe-by-condition use **seed 42 only**. A difference between a single-run variant and the full model is treated as meaningful only if it is clearly larger than the full model's seed-to-seed spread. No formal significance tests are made. Latent errors are normalised by the variance of each model's own target latents (`nmse`); absolute latent MSE is not comparable across models.

### Full model over three seeds (CNN-GRU, probabilistic, K = 5)

| Seed | nMSE@5 | nMSE@10 | NLL@10 | ρ@1 | ρ@5 | r@1 | r@5 | r@10 |
|---|---|---|---|---|---|---|---|---|
| 42 | 0.0169 | 0.0586 | -2.14 | 0.61 | 0.90 | 0.41 | 0.85 | 1.79 |
| 43 | 0.0246 | 0.0762 | -1.99 | 0.81 | 0.86 | 0.37 | 0.88 | 2.01 |
| 44 | 0.0292 | 0.0969 | -2.09 | 0.90 | 0.96 | 0.30 | 0.90 | 2.13 |
| **mean ± sd** | **0.0236 ± 0.0062** | **0.0773 ± 0.0192** | **-2.07 ± 0.08** | 0.77 ± 0.15 | 0.91 ± 0.05 | 0.36 ± 0.05 | 0.88 ± 0.02 | 1.98 ± 0.17 |

`nMSE` = normalised latent MSE, `ρ` = Spearman correlation between predicted variance and error, `r` = variance ratio (ideal 1; above 1 means overconfident), `sd` = sample standard deviation over the three seeds. The persistence baseline ("the latent does not change") scores nMSE 1.23 at h = 5 on seed 42 (1.13 on average over the seeds; it depends on each model's own latent space). The full per-seed table for all horizons is in `results/tables/table_seeds.csv`.

### Ablations and backbone comparison (test split)

| Model | nMSE@5 | nMSE@10 | NLL@5 | ρ@5 | Probe angle MAE@5 (rad) | Trainable params |
|---|---|---|---|---|---|---|
| **Full model, 3-seed mean ± sd** | **0.0236 ± 0.0062** | **0.0773 ± 0.0192** | -3.00 ± 0.07 | 0.91 ± 0.05 | 0.053 ± 0.011 | 963,040 |
| Full model, seed 42 | 0.0169 | 0.0586 | -2.96 | 0.90 | 0.048 | 963,040 |
| no_action | 0.0311 | 0.1693 | -2.31 | 0.67 | 0.081 | 954,784 |
| deterministic (MSE) | 0.0712 | 0.2145 | n/a | n/a | 0.745 | 930,144 |
| one_step (K=1) | 0.0159 | 0.0947 | +0.82 | 0.71 | 0.036 | 963,040 |
| vit_tf (ViT + Transformer) | 0.0920 | 0.2928 | -1.97 | 0.86 | 0.192 | 1,002,176 |
| no_var_reg | **collapsed** (latent std ≈ 1e-3; error values are not meaningful) | | | | | 963,040 |

**Reading the table.** The deterministic and ViT variants are clearly worse than the full model on accuracy. Removing the torque (`no_action`) is within the seed spread at h = 5 but clearly worse at h = 10 (0.1693 against 0.0773 ± 0.0192, about 2.2 times larger). The one-step model is **not distinguishable from the full model on accuracy**; its problem is calibration (see below). Removing the variance regulariser caused latent collapse. The ViT had not converged within the same 15-epoch budget (its validation loss was still falling), so it should not be read as worse in general. The optional ViT+SSM backbone is implemented and unit-tested but was **not trained** for this study.

### Calibration of the ablations (horizons 5 and 10, seed 42)

| Model | r@5 | r@10 | NLL@10 | NLL@10 after validation rescaling | ρ@10 |
|---|---|---|---|---|---|
| Full model, seed 42 | 0.85 | 1.79 | -2.14 | -2.24 | 0.78 |
| no_action | 1.26 | 13.94 | +4.44 | -0.70 | 0.42 |
| one_step | 9.40 | 83.48 | +37.86 | -1.16 | 0.59 |
| vit_tf | 1.15 | 4.85 | +0.28 | -0.85 | 0.76 |

The variance ratio of the full model is stable across seeds (see the seed table above: 0.36, 0.88 and 1.98 at h = 1, 5, 10), whereas the one-step model is severely overconfident at h = 10 (r = 83). A scalar variance rescaling fitted on the validation split repairs the NLL of the one-step model (+37.86 to -1.16) but cannot repair its ranking (ρ@10 stays at 0.59).

### Training budget and cost (laptop CPU)

| Run | Epochs | Stopped by | Training time (min) | Latency, batch 1 (ms) |
|---|---|---|---|---|
| Full model, seed 42 | 15 | 15-epoch budget | 66 | 6.1 |
| Full model, seed 43 | 15 | 15-epoch budget | 87 | 5.4 |
| Full model, seed 44 | 15 | 15-epoch budget | 66 | 5.7 |
| no_action | 15 | 15-epoch budget | 67 | 5.3 |
| deterministic | 11 | early stop | 63 | 5.4 |
| one_step | 15 | 15-epoch budget | 53 | 10.5 |
| vit_tf | 15 | 15-epoch budget | 205 | 9.4 |
| no_var_reg | 3 | collapse guard | 13 | 5.3 |

Latency was measured for encoding four frames plus a five-step rollout. Identical architectures measured between 5.3 and 10.5 ms, so latency on this shared laptop CPU is too noisy for fine comparisons; training time is the more reliable cost indicator (the ViT needed about three times as long as the CNN-GRU).

### Figures

All figures are generated by `python scripts/06_make_figures.py` from the saved metric files.

**1. Sample frames** — `results/figures/sample_frames.png`

![sample frames](results/figures/sample_frames.png)

Four consecutive 64×64 renders (the model's context window) followed by future frames, with the torque applied after each frame. The pendulum is a thin red rod, so the model sees motion only through small pixel changes across the four frames.

**2. Training curves** — `results/figures/training_curves.png`

![training curves](results/figures/training_curves.png)

Validation (solid) and training (dashed) loss per epoch, with probabilistic models (Gaussian NLL) and the deterministic model (MSE) in separate panels because their losses are on different scales (the extra seeds are summarised in figure 5). Models trained for 15 epochs except `deterministic` (early stop, best epoch 8) and `no_var_reg` (collapse guard, epoch 3). The collapsed run has the lowest loss, which is misleading: constant latents are easy to predict.

**3. Error against rollout horizon** — `results/figures/horizon_error.png`

![horizon error](results/figures/horizon_error.png)

Normalised latent error (left) and raw latent MSE (right) for rollouts of 1, 3, 5 and 10 steps on seed 42; the dashed line is the persistence baseline. Error grows smoothly with horizon for every model, and the learned dynamics are about two orders of magnitude better than persistence at h = 5 (0.0169 against 1.23).

**4. Uncertainty calibration (reliability diagram)** — `results/figures/uncertainty_calibration.png`

![calibration](results/figures/uncertainty_calibration.png)

Windows are binned by predicted variance and compared with the actual squared error; points on the dashed diagonal mean perfect calibration. The full model (seed 42) is close to the diagonal at h = 3 and mostly at h = 5, cautious at h = 1 (below the line) and mildly overconfident at h = 10 (above it).

**5. Seed-to-seed variation** — `results/figures/seed_variation.png` (new)

![seed variation](results/figures/seed_variation.png)

Normalised error (left) and variance ratio (right) for the full model on seeds 42, 43 and 44, with mean ± sample standard deviation. The error varies by a factor of about 1.7 between seeds at h = 5 (0.017 to 0.029), while the variance-ratio pattern is stable. This spread is the yardstick for judging the single-run ablations.

**6. Ablation comparison** — `results/figures/ablation_comparison.png`

![ablation comparison](results/figures/ablation_comparison.png)

Normalised error at h = 5 for each variant that did not collapse. The full-model bar is the three-seed mean with a ±1 sample-sd error bar (the dashed persistence line is also the three-seed mean, 1.13); all other bars are single runs. Deterministic and ViT bars sit well above the full model, whereas `no_action` and `one_step` fall within its seed spread at this horizon.

**7. Physical probe** — `results/figures/latent_probe.png`

![latent probe](results/figures/latent_probe.png)

A ridge probe fitted on training-episode latents predicts pendulum angle on held-out episodes (seed 42 shown). On the target latents the angle error is 0.0043 ± 0.0011 rad over the three seeds (about 0.25°); on predicted latents it grows from 0.015 rad at h = 1 to 0.103 rad at h = 10 (0.103 to 0.145 across the seeds), against about 1.16 rad for a constant guess. Angular velocity read from predicted latents is much less stable between seeds (h = 10: 0.99, 2.98 and 0.72 rad/s for seeds 42, 43, 44; constant guess 3.18), so only the angle result should be treated as robust.

**8. Robustness to pixel noise** — `results/figures/robustness_noise.png`

![noise](results/figures/robustness_noise.png)

Gaussian noise is added to the observed context frames only (targets stay clean; seed 42). At σ = 0.10 the five-step error roughly doubles (0.0169 to 0.0357) and the rank correlation between predicted variance and error falls from 0.90 to 0.47. Accuracy degrades moderately but calibration much more (variance ratio 6.6 at h = 5).

**9. Robustness to brightness and blur** — `results/figures/robustness_brightness.png`, `results/figures/robustness_blur.png`

![brightness](results/figures/robustness_brightness.png) ![blur](results/figures/robustness_blur.png)

Brightness gain/offset changes and blur up to σ = 1 leave the five-step error within about 3% of the clean value. Strong blur (σ = 2) raises it by about 5% at h = 5 and 9% at h = 10. The pendulum pose is a coarse, high-contrast feature that survives these shifts.

### Variance-floor sweep

A validation-only sweep of the variance-floor level γ ∈ {0.25, 0.5, 1.0} (5 epochs each; results in `results/sweep/`, logs in `logs/gamma_*`) selected γ = 1.0 by normalised validation error (0.077 against 0.213 for γ = 0.5 and 0.097 for γ = 0.25). Raw loss was **not** used for selection because it is not comparable across latent scales: γ = 0.25 has the lowest loss but a latent standard deviation of only 0.08.

---

## 📁 Project Structure

```
visual_world_model_jepa/
├── configs/                  default.yaml + ablation / backbone / smoke configs
├── data/                     raw/ (generated, git-ignored), processed/, manifests/
├── src/
│   ├── env/                  Pendulum wrapper (RGB-only model path)
│   ├── data/                 episode collection, manifest/split, window dataset
│   ├── models/               CNN / ViT encoders, GRU / Transformer / SSM temporal modules,
│   │                         EMA target encoder, dynamics predictor, world model
│   ├── losses/               Gaussian NLL, MSE, variance-floor regulariser
│   ├── training/             training loop, early stopping, checkpoints
│   ├── evaluation/           rollout, metrics, calibration, robustness, linear probe, aggregation
│   └── utils/                config, seeding, logging, checkpoints
├── scripts/                  00_smoke_test … 06_make_figures
├── tests/                    environment, dataset/split, shapes, no-state-leakage, training tests
├── checkpoints/              model configs (weights are git-ignored)
├── logs/                     per-run training / validation logs and run metadata
├── results/                  metrics/, tables/, figures/
├── docs/                     METHODS.md, RUN_COMMANDS.md
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
Git, Python 3.10+ (tested on 3.12). An NVIDIA GPU is optional (CUDA is used automatically if available).

### Install (Windows PowerShell)
```powershell
git clone https://github.com/YashSonawane1712/visual-world-model-jepa.git
cd visual-world-model-jepa
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install torch torchvision          # or the CUDA command from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```
On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

### Verify
```powershell
python -m pytest
python scripts/00_smoke_test.py        # tiny end-to-end run (1-2 min), writes to *_smoke folders
```

---

## 🔁 Reproducing the Study

```powershell
python scripts/01_collect_data.py --config configs/default.yaml     # generate 150 episodes + split manifest
python scripts/02_validate_data.py --config configs/default.yaml    # shapes, ranges, leakage, torque alignment
python scripts/03_train.py --config configs/default.yaml            # main model (about 1 h on a laptop CPU)
python scripts/04_evaluate.py --checkpoint checkpoints/best_model.pt
python scripts/05_run_ablations.py --config configs/default.yaml --skip-existing
python scripts/05_run_ablations.py --config configs/default.yaml --only default --seeds 43 44 --no-robustness --skip-existing   # extra seeds of the full model
python scripts/06_make_figures.py                              # figures + results/tables/table_seeds.csv + seed_variation.png
```
More commands (resume, single variants, seeds): [`docs/RUN_COMMANDS.md`](docs/RUN_COMMANDS.md).
Trained weights are not stored in Git; regenerate them with the commands above (seeded).

---

## 🧪 Testing

`python -m pytest` runs 16 tests covering: RGB rendering and torque/frame alignment against the Pendulum physics, episode-level split and manifest reproducibility, tensor shapes for all three backbones, finite losses, stop-gradient and EMA behaviour, collapse detection, checkpoint reload, and a guard that evaluation labels never enter the model's forward path.

---

## ⚠️ Limitations and Research Integrity

* Single simple simulator, random-torque behaviour policy, synthetic corruptions only, no planning or control.
* The full model is repeated over three seeds; all other variants, the corruption sweep and the per-condition probe use one seed (42). Differences are descriptive, not statistically tested, and differences smaller than the full model's seed spread (for example between the full and one-step models at h ≤ 5) cannot be resolved.
* The Gaussian head estimates conditional (aleatoric-style) variance, **not** epistemic uncertainty.
* Latent errors are model-specific; compare normalised error, the persistence baseline and the physical probe instead of raw latent MSE.
* ViT+Transformer and deterministic baselines differ in parameter count (see table); the ViT was not trained to convergence.
* Validation data is used for model and γ selection; the test split is evaluated once.
* No result is hard-coded: all tables and figures are generated from the saved metric files.

---

## 🗺️ Future Improvements

- [ ] Extend the multi-seed repetitions to all variants and to the corruption sweep.
- [ ] Train the optional ViT+SSM backbone (implemented and unit-tested, not trained here).
- [ ] Train the ViT backbone to convergence for a fair backbone comparison.
- [ ] Add ensembles or a last-layer Laplace approximation for epistemic uncertainty.
- [ ] Extend to more environments (e.g. DeepMind Control Suite) and real action-conditioned video.
- [ ] Add a planning/MPC module on top of the learned latent dynamics.

These are directions, not implemented features.

---

## 📄 License

Released under the [MIT License](LICENSE).

---

## 👨‍💻 Author

**Yash Sonawane**, student at MIT School of Computing, MIT Art, Design and Technology University, Pune, India.

- GitHub: [@YashSonawane1712](https://github.com/YashSonawane1712)

*Research code accompanying a manuscript in preparation.*
