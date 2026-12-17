# Methods description matching the code (draft - fill numbers only from your own result files)

**Data.** We generate episodes from Gymnasium `Pendulum-v1` (`render_mode="rgb_array"`) with uniformly random torques in [-2, 2].
Each episode has up to 200 steps; frames are resized (area interpolation) to 64x64x3 uint8 and normalised to [0,1]. The default study uses
150 episodes with deterministic per-episode seeds derived from global seed 42, split 70/15/15 **by episode** (105/22/23). The numerical state is
stored separately and is used only for diagnostics (action-alignment check, linear probe). Action `a_t` is the torque applied between `o_t` and `o_{t+1}`.

**Model.** A context window of four frames `o_{t-3:t}` is encoded by a shared frame encoder (CNN, or ViT in variant B) into 128-d embeddings and aggregated by a temporal
module (GRU; or a 2-layer Transformer in B) into a context latent `z_t in R^128`. A target encoder with identical architecture is an exponential moving average of the online
encoder (`tau = 0.996`, updated after every optimizer step) and provides stop-gradient targets `z*_{t+k}` computed from the clean shifted window `o_{t+k-3:t+k}`.
An action-conditioned MLP predictor (hidden 256, two layers; input: layer-normalised latent and a 32-d torque embedding, torque normalised to [-1,1]) outputs the mean (residual
update `mu = z + delta`) and an element-wise log-variance clamped to [-8, 4]. Predictions are rolled out recursively for `K=5` steps by feeding back the predicted mean.

**Objective.** `L = (1/K) sum_k NLL_k + beta * L_var`, with `NLL_k = (1/2D) sum_j [exp(-l_j)(z*_j - mu_j)^2 + l_j]` and `L_var = mean_j max(0, gamma - std_j)^2`
(std over the batch of online context latents; gamma = 1, beta = 1). The deterministic baseline replaces NLL by MSE and has no variance head.
Optimisation: AdamW (lr 3e-4, weight decay 1e-4), batch size 32, up to 30 epochs, gradient clipping at 1.0, early stopping (patience 5) on the validation multi-step loss.

**Evaluation.** Rollouts are evaluated at horizons 1, 3, 5, 10 on the held-out test episodes. We report latent MSE, normalised MSE (MSE / variance of target latents), cosine similarity,
Gaussian NLL, the Spearman correlation between per-window mean predicted variance and mean squared latent error, quantile-binned calibration (predicted variance vs empirical squared residual),
and a validation-fitted scalar variance rescaling. Observation shifts (Gaussian noise, brightness/contrast, Gaussian blur) are applied to the four context frames only; targets are clean.
A ridge linear probe fitted on training-split latents tests whether `(cos theta, sin theta, theta_dot)` is linearly decodable; angle error is circular. Parameter counts and inference latency
(warm-up and repetitions logged) are recorded for each backbone.

**Not included.** Pixel reconstruction, policy learning/planning, epistemic uncertainty (ensembles), real-world data.

**Results.** *(Insert only numbers from `results/metrics/**` and `results/tables/*.csv`; mark any experiment that did not run as not completed.)*
