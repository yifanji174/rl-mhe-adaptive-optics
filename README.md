# RL-MHE Adaptive Optics

**Reinforcement learning as a learned residual correction on top of a Moving
Horizon Estimation (MHE) controller for focal-plane segment phasing in large
segmented telescopes (GMT-like geometry, 6 segments).**

<p align="center">
  <img src="assets/simul.gif" width="720"/>
</p>

<p align="center">
  <em>PPO + MHE closed-loop control: the PSF collapses to diffraction-limited
  and the Strehl ratio climbs to &gt; 0.9 within the first ~100 iterations.</em>
</p>

---

## Highlights

- **Hybrid control, not replacement.** A PPO policy learns a small residual
  Δ ∈ [-0.01, 0.01]<sup>6</sup> that is *added* to the MHE control increment at
  each step. This preserves the sample efficiency and convergence guarantees
  of the model-based controller while recovering performance in regimes where
  MHE alone stalls (low Strehl, partial observability, measurement noise).
- **JAX-accelerated training.** Uses [SBX](https://github.com/araffin/sbx)
  (`sbx-rl`) as a drop-in JAX-backed PPO, with
  [stable-baselines3](https://github.com/DLR-RM/stable-baselines3) as the
  PyTorch fallback (auto-detected at runtime).
- **Reward-shaping study.** A sigmoid-mapped short-exposure Strehl concentrates
  the learning gradient in the collapse regime s ∈ [0.3, 0.7] and saturates at
  steady state, outperforming the raw-Strehl ablation.
- **Stacked observations for partial observability.** `N_STACK = 3` consecutive
  PSF frames + 3 MHE commands form a 1218-dim observation that gives the policy
  the temporal context a single 20×20 intensity image cannot.

---

## Results

![SE / LE Strehl comparison](assets/comparison.png)

<!-- Fill these in from the print_summary() output of your run. -->

| Controller                     | SE Strehl (mean last 100) | LE Strehl (mean last 100) | Steps → SE &gt; 0.9 |
| ------------------------------ | :-----------------------: | :-----------------------: | :-----------------: |
| MHE only                       |          0.7184           |           /               |       0.8707        |
| RL + MHE (ε = 0, ablation)     |          0.7808           |        +0.0624            |       0.8643        |
| **RL + MHE (ε = 0.01)**        |          0.8449           |        +0.1265            |       0.9189        |

_(Replace with the numbers printed by `train_rl_mhe.py`.)_

An additional reward-shaping ablation (raw Strehl vs. sigmoid Strehl) is
included as `assets/comparison_ppo_rl_mhe_sigmoid.png` and
`assets/simul_ppo_rl_mhe_sigmoid.gif`.

---

## Method

### Problem

Closed-loop focal-plane sensing and control of a 6-segment primary mirror.
At each step the controller observes a 20×20 on-axis PSF image and must emit a
6-dim command update that drives the focal-plane image toward a
diffraction-limited state.

### Controller

The **MHE controller** (`pripy.algos.MHE`) estimates the current modal state
from a rolling buffer of `(command, measurement)` pairs and produces a
provisional increment. The **RL policy** produces a small residual correction
on top:

```
mhe_increment = com_t − com_{t-1}               # from pripy.algos.MHE
rl_delta      = clip( π_θ(o_t), -0.01, 0.01 )   # from PPO
a_t           = clip( mhe_increment + rl_delta, env.action_space )
```

Setting `rl_delta = 0` exactly reproduces MHE-only behaviour and is the
ε = 0 baseline reported above.

### Observation (1218-dim)

- `N_STACK = 3` flattened and normalised PSF frames  (3 × 400 = 1200 dims)
- `N_STACK = 3` corresponding MHE commands            (3 ×   6 =   18 dims)

### Reward

$$
r_t \;=\; \sigma\bigl(\beta (s_t - \tau)\bigr) \;-\; \alpha \cdot \max(0,\; s_{t-1} - s_t) \;-\; \lambda \cdot \lVert \Delta_t \rVert
$$

with primary-signal mapping $\sigma(\beta(s - \tau))$ (β = 8, τ = 0.5), a
Strehl-drop penalty (α = 3.0), and an action-norm penalty (λ = 0.05).
Setting `USE_SIGMOID_REWARD = False` recovers the raw-Strehl ablation.

---

## Installation

```bash
git clone https://github.com/yifanji174/rl-mhe-adaptive-optics.git
cd rl-mhe-adaptive-optics

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The two upstream research libraries (`pripy`, `segment-phasing-fp-env`) are
installed directly from GitHub via the pins in `requirements.txt`.

---

## Usage

```bash
python train_rl_mhe.py
```

This will:

1. Train PPO for `TRAIN_TIMESTEPS = 200_000` timesteps
   (skipped automatically if `ppo_rl_mhe.zip` already exists).
2. Roll out three 500-step evaluation episodes with seed 0:
   **RL + MHE**, **RL + MHE at ε = 0** (ablation), and **MHE only**.
3. Print the summary table above.
4. Save `simul.gif` (animated PSF + Strehl) and `comparison.png`.

### Pretrained models

Pre-trained checkpoints (5 MB each) are distributed via the
[Releases page](../../releases) rather than committed into git:

| File                          | Description                                 |
| ----------------------------- | ------------------------------------------- |
| `ppo_rl_mhe.zip`              | Main result (sigmoid-shaped reward).        |
| `ppo_rl_mhe_sigmoid.zip`      | Reward-shaping ablation variant.            |

Download either and place it in the repository root before running
`train_rl_mhe.py` to skip training and reproduce the evaluation rollouts
directly.

---

## Repository layout

```
.
├── train_rl_mhe.py              # main training + evaluation script
├── requirements.txt
├── LICENSE                      # MIT
├── assets/                      # figures and animations (displayed above)
│   ├── comparison.png
│   ├── comparison_ppo_rl_mhe_sigmoid.png
│   ├── simul.gif
│   └── simul_ppo_rl_mhe_sigmoid.gif
└── reference/
    └── examples/                # upstream reference examples (see below)
```

---

## Acknowledgements

This project is a research extension built on top of two libraries authored by
**[Jesse Cranney](https://github.com/jcranney)** at the Australian National
University:

- **[`pripy`](https://github.com/jcranney/pripy)** — phase-retrieval and
  reconstruction library; the `MHE` estimator is used directly.
- **[`segment-phasing-fp-env`](https://github.com/jcranney/segment-phasing-fp-env)**
  — Gymnasium environment modelling segmented-mirror phasing dynamics, PSF
  simulation and Strehl metrics, used as the underlying simulator.

The upstream RL-MHE combination was co-developed with Jesse and lives on the
[`autodiff` branch of `jcranney/pripy`](https://github.com/jcranney/pripy/tree/autodiff).
The files under `reference/examples/` are copied verbatim from that upstream
project for convenience and are redistributed under the same MIT license.

---

## License

MIT — see [`LICENSE`](LICENSE).
