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
| ♻️ Reproducible | Seeded data generation, episode-level split, logged configs, environment info and checkpoint hashes. |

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

> All numbers below come from `results/metrics/` and `results/tables/` of the runs in this repository: **single seed (42), held-out test episodes**. No significance claims are made. Latent errors are normalised by the variance of each model's own target latents (`nmse`); absolute latent MSE is not comparable across models.

### Main model (CNN-GRU, probabilistic, K = 5)

| Horizon | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| Normalised latent MSE | 0.0020 | 0.0085 | 0.0169 | 0.0586 |
| Persistence baseline (predict `z_t`) @ h=5 | | | 1.228 | |
| Uncertainty-error Spearman ρ | 0.61 | 0.89 | 0.90 | 0.78 |
| Variance ratio (ideal ≈ 1) | 0.41 | 0.62 | 0.85 | 1.79 |

Probe angle error from predicted latents at horizon 5: **0.048 rad**, against ≈1.16 rad for a constant guess.

### Ablations and backbone comparison (horizon 5, test split)

| Model | nmse@5 | nmse@10 | NLL@5 | ρ@5 | Probe angle MAE@5 (rad) | Trainable params |
|---|---|---|---|---|---|---|
| **default** (CNN-GRU, probabilistic, K=5) | 0.0169 | 0.0586 | -2.958 | 0.90 | 0.048 | 963,040 |
| no_action | 0.0311 | 0.1693 | -2.308 | 0.67 | 0.081 | 954,784 |
| deterministic (MSE) | 0.0712 | 0.2145 | n/a | n/a | 0.745 | 930,144 |
| one_step (K=1) | 0.0159 | 0.0947 | +0.823 | 0.71 | 0.037 | 963,040 |
| vit_tf (ViT + Transformer) | 0.0920 | 0.2928 | -1.965 | 0.86 | 0.192 | 1,002,176 |
| no_var_reg | **collapsed** (latent std ≈ 1e-3; error values are not meaningful) | | | | | 963,040 |

**Reading the table.** Torque conditioning helps most at longer horizons; multi-step training improves long-horizon error and calibration, but not short-horizon error; removing the variance regulariser caused latent collapse; the ViT+Transformer had not converged within the same 15-epoch budget, so it should not be read as worse in general.

### Robustness (context frames corrupted, clean targets)

Gaussian noise degrades both error and uncertainty ranking (at σ = 0.10, horizon-5 normalised error roughly doubles and the uncertainty-error correlation falls from ≈0.90 to ≈0.47). Brightness changes and blur had little effect in the tested ranges.

### Figures

| | |
|---|---|
| ![horizon](results/figures/horizon_error.png) | ![calibration](results/figures/uncertainty_calibration.png) |
| ![noise](results/figures/robustness_noise.png) | ![ablation](results/figures/ablation_comparison.png) |
| ![probe](results/figures/latent_probe.png) | ![training](results/figures/training_curves.png) |

A small validation-only sweep of the variance-floor coefficient (γ ∈ {0.25, 0.5, 1.0}, 5 epochs each) selected γ = 1.0 by normalised validation error; raw loss was *not* used for selection because it is not comparable across latent scales.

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
python scripts/06_make_figures.py
```
More commands (resume, single variants, seeds): [`docs/RUN_COMMANDS.md`](docs/RUN_COMMANDS.md).
Trained weights are not stored in Git; regenerate them with the commands above (seeded).

---

## 🧪 Testing

`python -m pytest` runs 16 tests covering: RGB rendering and torque/frame alignment against the Pendulum physics, episode-level split and manifest reproducibility, tensor shapes for all three backbones, finite losses, stop-gradient and EMA behaviour, collapse detection, checkpoint reload, and a guard that evaluation labels never enter the model's forward path.

---

## ⚠️ Limitations and Research Integrity

* Single simple simulator, random-torque behaviour policy, synthetic corruptions only, no planning or control.
* Single seed for all reported comparisons; differences are descriptive, not statistically tested.
* The Gaussian head estimates conditional (aleatoric-style) variance, **not** epistemic uncertainty.
* Latent errors are model-specific; compare normalised error, the persistence baseline and the physical probe instead of raw latent MSE.
* ViT+Transformer and deterministic baselines differ in parameter count (see table); the ViT was not trained to convergence.
* Validation data is used for model and γ selection; the test split is evaluated once.
* No result is hard-coded: all tables and figures are generated from the saved metric files.

---

## 🗺️ Future Improvements

- [ ] Repeat key comparisons over three or more seeds.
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
