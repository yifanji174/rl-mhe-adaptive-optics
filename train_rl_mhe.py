import gymnasium as gym
import numpy as np
import argparse
import json
from dataclasses import asdict, dataclass
from gymnasium import spaces
try:
    from sbx import PPO               # JAX-based PPO (preferred, much faster)
    _USING_JAX_PPO = True
except ImportError:
    from stable_baselines3 import PPO  # PyTorch fallback
    _USING_JAX_PPO = False
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from tqdm import tqdm

import segment_phasing_fp_env
from segment_phasing_fp_env import psf_autodiff as psf
from pripy.algos import MHE


# ===== Default hyperparameters =====
NBUFFER         = 3
N_STACK         = 3      # PSF frames stacked in observation (addresses single-frame limitation)
GAIN            = 0.2
EPISODE_LEN     = 200    # steps per training episode
ROLLOUT_LEN     = 500    # steps for evaluation rollout

DEFAULT_RESIDUAL_BOUND      = 0.01
DEFAULT_TRAIN_TIMESTEPS     = 200_000
DEFAULT_ACTION_PENALTY_COEF = 0.05
DEFAULT_STREHL_DROP_PENALTY = 3.0
DEFAULT_SIGMOID_BETA        = 8.0
DEFAULT_SIGMOID_TAU         = 0.5
DEFAULT_LEARNING_RATE       = 1e-4
DEFAULT_N_STEPS             = 512
DEFAULT_BATCH_SIZE          = 64
DEFAULT_GAMMA               = 0.95
DEFAULT_GAE_LAMBDA          = 0.95
DEFAULT_CLIP_RANGE          = 0.2
DEFAULT_ENT_COEF            = 0.01
DEFAULT_VF_COEF             = 0.5
DEFAULT_MAX_GRAD_NORM       = 0.5


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration values that define one train/evaluate experiment."""

    residual_bound: float | None = DEFAULT_RESIDUAL_BOUND
    reward_variant: str = "sigmoid"  # "sigmoid" or "raw"
    sigmoid_beta: float = DEFAULT_SIGMOID_BETA
    sigmoid_tau: float = DEFAULT_SIGMOID_TAU
    action_penalty_coef: float = DEFAULT_ACTION_PENALTY_COEF
    strehl_drop_penalty: float = DEFAULT_STREHL_DROP_PENALTY
    train_timesteps: int = DEFAULT_TRAIN_TIMESTEPS
    seed: int = 0
    learning_rate: float = DEFAULT_LEARNING_RATE
    n_steps: int = DEFAULT_N_STEPS
    batch_size: int = DEFAULT_BATCH_SIZE
    gamma: float = DEFAULT_GAMMA
    gae_lambda: float = DEFAULT_GAE_LAMBDA
    clip_range: float = DEFAULT_CLIP_RANGE
    ent_coef: float = DEFAULT_ENT_COEF
    vf_coef: float = DEFAULT_VF_COEF
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM

    @property
    def uses_sigmoid_reward(self) -> bool:
        return self.reward_variant == "sigmoid"

    @property
    def bound_tag(self) -> str:
        if self.residual_bound is None:
            return "unbounded"
        return _tag_float(self.residual_bound)

    @property
    def run_tag(self) -> str:
        parts = [self.reward_variant, f"bound{self.bound_tag}"]
        if self.uses_sigmoid_reward:
            parts.extend([
                f"beta{_tag_float(self.sigmoid_beta)}",
                f"tau{_tag_float(self.sigmoid_tau)}",
            ])
        parts.extend([
            f"drop{_tag_float(self.strehl_drop_penalty)}",
            f"act{_tag_float(self.action_penalty_coef)}",
            f"lr{_tag_float(self.learning_rate)}",
            f"n{self.n_steps}",
            f"bs{self.batch_size}",
            f"g{_tag_float(self.gamma)}",
            f"ent{_tag_float(self.ent_coef)}",
            f"seed{self.seed}",
        ])
        return "_".join(parts)

    @property
    def bound_label(self) -> str:
        if self.residual_bound is None:
            return "residual limiter disabled"
        return f"residual <= +/-{self.residual_bound:g}"


def _tag_float(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")

# ----- Primary Strehl-term shaping -----------------------------------------
# Primary reward signal is a sigmoid-mapped short-exposure Strehl ratio:
#     sigma(beta * (strehl - tau))
# Its local slope is beta * sigma(x) * (1 - sigma(x)), so beta and tau
# explicitly control where the learning signal is amplified. Set
# --reward-variant raw to run the raw-Strehl ablation; set
# --strehl-drop-penalty 0 to isolate the primary Strehl term.
def _map_strehl(strehl: float, config: ExperimentConfig) -> float:
    """Apply the primary-signal mapping to an instantaneous Strehl value."""
    if config.uses_sigmoid_reward:
        return float(
            1.0 / (1.0 + np.exp(-config.sigmoid_beta * (strehl - config.sigmoid_tau)))
        )
    return float(strehl)


def _strehl_reward(
    strehl: float,
    prev_strehl: float,
    action_norm: float,
    config: ExperimentConfig,
) -> float:
    """
    Reward = primary signal                        (sigmoid-mapped by default)
           - large penalty when Strehl drops       (promotes stability)
           - small penalty for large RL actions    (suppresses jitter)
    The drop penalty is defined on the raw Strehl difference, independent of
    the primary-signal mapping, so the penalty scale is invariant to the
    choice of reward_variant.
    """
    primary        = _map_strehl(strehl, config)
    drop_penalty   = config.strehl_drop_penalty * max(0.0, prev_strehl - strehl)
    action_penalty = config.action_penalty_coef * action_norm
    return float(primary - drop_penalty - action_penalty)


class RLMHEEnv(gym.Env):
    """
    RL environment wrapping MHE control.

    Observation (1218-dim):
        - N_STACK=3 consecutive normalised PSF frames  (3 x 400 = 1200 dims)
        - N_STACK=3 corresponding MHE commands         (3 x 6   = 18 dims)
      The RL agent receives both temporal context (stacked frames) and the
      full history of MHE control signals associated with those frames.

    Action (6-dim):
        Residual correction added on top of the MHE increment.
        If residual_bound is None, the residual limiter is disabled and only the
        base environment's physical action clipping remains.
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps: int = EPISODE_LEN,
        config: ExperimentConfig | None = None,
    ):
        super().__init__()
        self.config = config or ExperimentConfig()
        self.env = gym.make("SegmentPhasingFP-v0")
        self.env.unwrapped.max_steps = max_steps

        self.model = psf.PSFAutoDiff(ideal=True)
        self.model.state   *= 0.0
        self.model.command *= 0.0
        self.ctrl = MHE.from_model(self.model, nbuffer=NBUFFER, use_jax=True)

        self.nmodes = self.model.state.shape[0]   # 6
        self.nmeas  = 20 * 20                      # 400

        # obs = [frame_{t-2}, frame_{t-1}, frame_t, com_{t-2}, com_{t-1}, com_t]
        psf_dim = N_STACK * self.nmeas     # 1200
        com_dim = N_STACK * self.nmodes    # 18
        self.observation_space = spaces.Box(
            low  = np.concatenate([np.zeros(psf_dim, dtype=np.float32),
                                   np.full(com_dim, -2.0, dtype=np.float32)]),
            high = np.concatenate([np.ones(psf_dim, dtype=np.float32),
                                   np.full(com_dim,  2.0, dtype=np.float32)]),
            dtype=np.float32,
        )

        if self.config.residual_bound is None:
            self.action_space = spaces.Box(
                low=self.env.action_space.low.astype(np.float32),
                high=self.env.action_space.high.astype(np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=-self.config.residual_bound, high=self.config.residual_bound,
                shape=(self.nmodes,), dtype=np.float32,
            )

        self.current_step = 0
        self.frame_buffer = None   # (N_STACK * nmeas,)
        self.com_buffer   = None   # (N_STACK * nmodes,)
        self.x0 = self.x_dm = self.yd = self.com = self.old_com = None
        self.last_raw_obs = None
        self.prev_strehl  = 0.0

    # ------------------------------------------------------------------
    def _preprocess_frame(self, obs) -> np.ndarray:
        return (obs.astype(np.float32) / 65_535.0).flatten()

    def _init_controller_buffers(self):
        self.x0          = np.zeros([NBUFFER, self.nmodes], dtype=np.float64).flatten()
        self.x_dm        = np.zeros([NBUFFER, self.nmodes], dtype=np.float64).flatten()
        self.yd          = np.zeros([NBUFFER, self.nmeas],  dtype=np.float32)
        self.com         = np.zeros(self.nmodes, dtype=np.float32)
        self.old_com     = self.com.copy()
        self.frame_buffer = np.zeros(N_STACK * self.nmeas,  dtype=np.float32)
        self.com_buffer   = np.zeros(N_STACK * self.nmodes, dtype=np.float32)

    def _build_obs(self, normalized_frame: np.ndarray) -> np.ndarray:
        """Shift both buffers left, insert new entries, concatenate."""
        self.frame_buffer[:-self.nmeas]  = self.frame_buffer[self.nmeas:]
        self.frame_buffer[-self.nmeas:]  = normalized_frame
        self.com_buffer[:-self.nmodes]   = self.com_buffer[self.nmodes:]
        self.com_buffer[-self.nmodes:]   = self.com.astype(np.float32)
        return np.concatenate([self.frame_buffer, self.com_buffer])

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed)
        self.current_step = 0
        self.prev_strehl  = 0.0
        self._init_controller_buffers()
        self.last_raw_obs = obs
        self.yd[-1, ...] = obs.flatten()

        normalized = self._preprocess_frame(obs)
        self.frame_buffer[:] = np.tile(normalized, N_STACK)
        # com_buffer already zero-initialised (matching com = zeros)
        init_obs = np.concatenate([self.frame_buffer, self.com_buffer])
        return init_obs, info

    def step(self, action):
        self.current_step += 1

        # Shift MHE buffers
        self.yd[:-1,  ...] = self.yd[1:,  ...]
        self.yd[-1,   ...] = self.last_raw_obs.flatten()
        self.x_dm[:-self.nmodes] = self.x_dm[self.nmodes:]
        self.x_dm[-self.nmodes:] = self.com
        self.old_com = self.com.copy()

        # Run MHE before applying action
        if self.current_step >= NBUFFER:
            x_hat = self.ctrl.get_estimate(self.x0, self.x_dm, self.yd)
            self.com = (1.0 - GAIN) * self.com - GAIN * x_hat
            self.x0[:-self.nmodes] = self.x0[self.nmodes:]
            self.x0[-self.nmodes:] = x_hat

        mhe_increment = self.com - self.old_com
        if self.config.residual_bound is None:
            rl_delta = np.asarray(action, dtype=np.float32)
        else:
            rl_delta = np.clip(
                action,
                -self.config.residual_bound,
                self.config.residual_bound,
            )

        final_action = np.clip(
            mhe_increment + rl_delta,
            self.env.action_space.low,
            self.env.action_space.high,
        )

        obs, _, _, _, info = self.env.step(final_action)
        self.last_raw_obs = obs

        raw_strehl     = float(info.get("se_strehl", 0.0))
        current_strehl = float(np.clip(raw_strehl, 0.0, 1.0))
        reward         = _strehl_reward(current_strehl, self.prev_strehl,
                                        float(np.linalg.norm(rl_delta)),
                                        self.config)
        self.prev_strehl = current_strehl

        terminated = False
        truncated  = self.current_step >= self.env.unwrapped.max_steps

        info = dict(info)
        info["se_strehl"] = current_strehl

        normalized = self._preprocess_frame(obs)
        return self._build_obs(normalized), reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# Run pure MHE (no RL) for comparison
# Buffer handling mirrors RLMHEEnv.step exactly so that zero-residual and MHE-only
# produce identical results with the same seed.
# ---------------------------------------------------------------------------
def run_mhe_only(seed: int = 0) -> tuple[list, list, list]:
    """Run the MHE controller without any RL policy.
    Returns (frames, se_strehls, le_strehls).
    """
    base_env = gym.make("SegmentPhasingFP-v0")
    base_env.unwrapped.max_steps = ROLLOUT_LEN
    mhe_model = psf.PSFAutoDiff(ideal=True)
    mhe_model.state   *= 0.0
    mhe_model.command *= 0.0
    ctrl = MHE.from_model(mhe_model, nbuffer=NBUFFER, use_jax=True)

    nmodes = mhe_model.state.shape[0]
    nmeas  = 20 * 20

    obs, _ = base_env.reset(seed=seed)

    x0   = np.zeros([NBUFFER, nmodes], dtype=np.float64).flatten()
    x_dm = np.zeros([NBUFFER, nmodes], dtype=np.float64).flatten()
    yd   = np.zeros([NBUFFER, nmeas],  dtype=np.float32)
    com  = np.zeros(nmodes, dtype=np.float32)

    last_raw_obs = obs
    yd[-1, ...] = obs.flatten()

    frames     = []
    se_strehls = []
    le_strehls = []

    for step in tqdm(range(1, ROLLOUT_LEN + 1), desc="MHE-only rollout"):
        yd[:-1, ...] = yd[1:, ...]
        yd[-1,  ...] = last_raw_obs.flatten()
        x_dm[:-nmodes] = x_dm[nmodes:]
        x_dm[-nmodes:] = com
        old_com = com.copy()

        if step >= NBUFFER:
            x_hat  = ctrl.get_estimate(x0, x_dm, yd)
            com    = (1.0 - GAIN) * com - GAIN * x_hat
            x0[:-nmodes] = x0[nmodes:]
            x0[-nmodes:] = x_hat

        mhe_increment = com - old_com

        final_action = np.clip(
            mhe_increment,
            base_env.action_space.low,
            base_env.action_space.high,
        )
        obs, _, _, truncated, info = base_env.step(final_action)
        last_raw_obs = obs

        se_strehl = float(np.clip(info.get("se_strehl", 0.0), 0.0, 1.0))
        le_strehl = float(np.clip(info.get("le_strehl", 0.0), 0.0, 1.0))
        frames.append((obs.astype(np.float32) / 65_535.0).reshape(20, 20))
        se_strehls.append(se_strehl)
        le_strehls.append(le_strehl)

        if truncated:
            break

    return frames, se_strehls, le_strehls


# ---------------------------------------------------------------------------
# Run RL+MHE with the residual action forced to zero.
# ---------------------------------------------------------------------------
def run_zero_residual(
    seed: int = 0,
    config: ExperimentConfig | None = None,
) -> tuple[list, list, list]:
    """Run RLMHEEnv with zero residual actions - MHE through the same wrapper.
    Returns (frames, se_strehls, le_strehls).
    """
    env = RLMHEEnv(max_steps=ROLLOUT_LEN, config=config)
    obs, _ = env.reset(seed=seed)

    frames     = []
    se_strehls = []
    le_strehls = []

    for _ in tqdm(range(ROLLOUT_LEN), desc="zero-residual rollout"):
        zero_action = np.zeros(env.nmodes, dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(zero_action)
        # Latest frame = last 400 of the frame section (before com_buffer)
        frame_end = N_STACK * env.nmeas
        frames.append(obs[frame_end - env.nmeas : frame_end].reshape(20, 20).copy())
        se_strehls.append(float(info.get("se_strehl", 0.0)))
        le_strehls.append(float(np.clip(info.get("le_strehl", 0.0), 0.0, 1.0)))
        if terminated or truncated:
            break

    return frames, se_strehls, le_strehls


# ---------------------------------------------------------------------------
# Save GIF
# ---------------------------------------------------------------------------
def save_gif(
    frames: list,
    strehls: list,
    fps: int = 20,
    out: str = "simul.gif",
) -> None:
    n = len(frames)
    print(f"Building GIF ({n} frames @ {fps} fps) ...")

    fig, (ax_psf, ax_sr) = plt.subplots(1, 2, figsize=(10, 4), facecolor="white")

    im = ax_psf.imshow(
        frames[0], cmap="hot", vmin=0.0, vmax=1.0,
        interpolation="nearest", origin="upper",
    )
    ax_psf.set_xticks([])
    ax_psf.set_yticks([])
    title = ax_psf.set_title(
        f"frame 001/{n:03d}, strehl: {strehls[0]:.3f}", fontsize=11,
    )

    ax_sr.set_xlim(0, n)
    ax_sr.set_ylim(0.0, 1.0)
    ax_sr.set_xlabel("#iteration", fontsize=11)
    ax_sr.set_ylabel("Strehl ratio", fontsize=11)
    ax_sr.grid(True, color="#e0e0e0")
    ax_sr.set_facecolor("#eef0f8")
    (line,) = ax_sr.plot([], [], color="#2244cc", linewidth=1.5)

    plt.tight_layout()

    def _update(i):
        im.set_data(frames[i])
        title.set_text(f"frame {i+1:03d}/{n:03d}, strehl: {strehls[i]:.3f}")
        line.set_data(np.arange(1, i + 2), strehls[:i + 1])
        return im, title, line

    anim = FuncAnimation(fig, _update, frames=n, interval=1000 / fps, blit=True)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Save comparison plot: MHE-only vs zero-residual wrapper vs RL+MHE
# ---------------------------------------------------------------------------
def save_comparison(
    se_mhe:  list, le_mhe:  list,
    se_zero: list, le_zero: list,
    se_rl:   list, le_rl:   list,
    config: ExperimentConfig,
    out: str = "comparison.png",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="white")

    datasets = [
        (se_mhe,  le_mhe,  "#888888", "MHE only",                          "--", 2.5),
        (se_zero, le_zero, "#e08800", "RL+MHE  (zero residual)",            "-",  1.5),
        (se_rl,   le_rl,   "#2244cc", f"RL+MHE  ({config.bound_label})", "-", 1.5),
    ]

    titles = ["Short-Exposure (instantaneous) Strehl", "Long-Exposure Strehl"]

    for col, (ax, title) in enumerate(zip(axes, titles)):
        for se_data, le_data, color, label, ls, lw in datasets:
            data = se_data if col == 0 else le_data
            xs   = np.arange(1, len(data) + 1)
            ax.plot(xs, data, color=color, linewidth=lw, linestyle=ls, label=label)

        ax.set_xlim(0, ROLLOUT_LEN)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("#iteration", fontsize=12)
        ax.set_ylabel("Strehl ratio", fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, color="#e0e0e0")
        ax.set_facecolor("#eef0f8")

    plt.suptitle(f"MHE only  vs  RL+MHE (zero residual)  vs  RL+MHE  "
                 f"[N_STACK={N_STACK}, {config.bound_label}]", fontsize=12)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Print summary table
# ---------------------------------------------------------------------------
def print_summary(
    se_mhe:  list, le_mhe:  list,
    se_zero: list, le_zero: list,
    se_rl:   list, le_rl:   list,
    config: ExperimentConfig,
) -> None:
    def mean_last(data, n=100):
        return float(np.mean(data[-n:])) if len(data) >= n else float(np.mean(data))

    def steps_to_threshold(data, thresh=0.9):
        for i, v in enumerate(data):
            if v >= thresh:
                return i + 1
        return None

    rows = [
        ("MHE only",                   se_mhe,  le_mhe),
        ("RL+MHE  zero residual",      se_zero, le_zero),
        (f"RL+MHE  {config.bound_label}", se_rl, le_rl),
    ]

    print("\n" + "="*72)
    print(f"{'Metric':<26} {'SE mean(last100)':<18} {'LE mean(last100)':<18} {'Steps to SE>0.9'}")
    print("-"*72)
    for label, se, le in rows:
        s2t = steps_to_threshold(se, 0.9)
        print(f"{label:<26} {mean_last(se):<18.4f} {mean_last(le):<18.4f} {str(s2t)}")
    print("="*72 + "\n")


def _mean_last(data: list, n: int = 100) -> float:
    return float(np.mean(data[-n:])) if len(data) >= n else float(np.mean(data))


def _steps_to_threshold(data: list, thresh: float = 0.9) -> int | None:
    for i, value in enumerate(data):
        if value >= thresh:
            return i + 1
    return None


def make_metrics(
    se_mhe: list,
    le_mhe: list,
    se_zero: list,
    le_zero: list,
    se_rl: list,
    le_rl: list,
) -> dict:
    metrics = {
        "mhe": {
            "se_mean_last100": _mean_last(se_mhe),
            "le_mean_last100": _mean_last(le_mhe),
            "se_min": float(np.min(se_mhe)),
            "le_min": float(np.min(le_mhe)),
            "steps_to_se_0p9": _steps_to_threshold(se_mhe),
        },
        "zero_residual": {
            "se_mean_last100": _mean_last(se_zero),
            "le_mean_last100": _mean_last(le_zero),
            "se_min": float(np.min(se_zero)),
            "le_min": float(np.min(le_zero)),
            "steps_to_se_0p9": _steps_to_threshold(se_zero),
        },
        "rl_mhe": {
            "se_mean_last100": _mean_last(se_rl),
            "le_mean_last100": _mean_last(le_rl),
            "se_min": float(np.min(se_rl)),
            "le_min": float(np.min(le_rl)),
            "steps_to_se_0p9": _steps_to_threshold(se_rl),
        },
    }
    metrics["improvement_vs_mhe"] = {
        "le_mean_last100_abs": (
            metrics["rl_mhe"]["le_mean_last100"]
            - metrics["mhe"]["le_mean_last100"]
        ),
        "se_mean_last100_abs": (
            metrics["rl_mhe"]["se_mean_last100"]
            - metrics["mhe"]["se_mean_last100"]
        ),
        "se_min_abs": metrics["rl_mhe"]["se_min"] - metrics["mhe"]["se_min"],
    }
    return metrics


def _parse_residual_bound(value: str) -> float | None:
    if value.lower() in {"none", "unbounded", "off"}:
        return None
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("residual bound must be positive, or use 'none'")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate residual RL+MHE controllers.",
    )
    parser.add_argument(
        "--residual-bound",
        type=_parse_residual_bound,
        default=DEFAULT_RESIDUAL_BOUND,
        help="Residual limiter. Use 'none' to disable the residual limiter.",
    )
    parser.add_argument("--reward-variant", choices=("sigmoid", "raw"), default="sigmoid")
    parser.add_argument("--sigmoid-beta", type=float, default=DEFAULT_SIGMOID_BETA)
    parser.add_argument("--sigmoid-tau", type=float, default=DEFAULT_SIGMOID_TAU)
    parser.add_argument("--strehl-drop-penalty", type=float, default=DEFAULT_STREHL_DROP_PENALTY)
    parser.add_argument("--action-penalty-coef", type=float, default=DEFAULT_ACTION_PENALTY_COEF)
    parser.add_argument("--train-timesteps", type=int, default=DEFAULT_TRAIN_TIMESTEPS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--gae-lambda", type=float, default=DEFAULT_GAE_LAMBDA)
    parser.add_argument("--clip-range", type=float, default=DEFAULT_CLIP_RANGE)
    parser.add_argument("--ent-coef", type=float, default=DEFAULT_ENT_COEF)
    parser.add_argument("--vf-coef", type=float, default=DEFAULT_VF_COEF)
    parser.add_argument("--max-grad-norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    parser.add_argument("--output-prefix", default="rl_mhe")
    parser.add_argument("--save-gif", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        residual_bound=args.residual_bound,
        reward_variant=args.reward_variant,
        sigmoid_beta=args.sigmoid_beta,
        sigmoid_tau=args.sigmoid_tau,
        action_penalty_coef=args.action_penalty_coef,
        strehl_drop_penalty=args.strehl_drop_penalty,
        train_timesteps=args.train_timesteps,
        seed=args.seed,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
    )


def checkpoint_name(config: ExperimentConfig) -> str:
    backend = "sbx" if _USING_JAX_PPO else "sb3"
    return f"ppo_rl_mhe_{backend}_{config.run_tag}"


def save_rollout_data(
    out: str,
    config: ExperimentConfig,
    rl_frames: list,
    se_mhe: list,
    le_mhe: list,
    se_zero: list,
    le_zero: list,
    se_rl: list,
    le_rl: list,
) -> None:
    np.savez_compressed(
        out,
        config_json=np.array(json.dumps(asdict(config), sort_keys=True)),
        rl_frames=np.asarray(rl_frames, dtype=np.float32),
        se_mhe=np.asarray(se_mhe, dtype=np.float32),
        le_mhe=np.asarray(le_mhe, dtype=np.float32),
        se_zero=np.asarray(se_zero, dtype=np.float32),
        le_zero=np.asarray(le_zero, dtype=np.float32),
        se_rl=np.asarray(se_rl, dtype=np.float32),
        le_rl=np.asarray(le_rl, dtype=np.float32),
    )
    print(f"Saved: {out}")


def save_metrics_json(
    out: str,
    config: ExperimentConfig,
    se_mhe: list,
    le_mhe: list,
    se_zero: list,
    le_zero: list,
    se_rl: list,
    le_rl: list,
) -> None:
    payload = {
        "config": asdict(config),
        "metrics": make_metrics(se_mhe, le_mhe, se_zero, le_zero, se_rl, le_rl),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os

    args = parse_args()
    config = make_config(args)

    # 1. Train (skipped if the backend-specific checkpoint already exists)
    print(f"PPO backend: {'SBX (JAX)' if _USING_JAX_PPO else 'stable-baselines3 (PyTorch)'}")
    print(f"Experiment config: {json.dumps(asdict(config), sort_keys=True)}")

    model_name = checkpoint_name(config)
    if os.path.exists(f"{model_name}.zip") and not args.force_train:
        print(f"Found existing {model_name}.zip - skipping training, loading model ...")
        model = PPO.load(model_name)
    else:
        train_env = RLMHEEnv(config=config)

        ppo_kwargs = dict(
            policy="MlpPolicy",
            env=train_env,
            verbose=1,
            learning_rate=config.learning_rate,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            clip_range=config.clip_range,
            ent_coef=config.ent_coef,
            vf_coef=config.vf_coef,
            max_grad_norm=config.max_grad_norm,
        )
        if not _USING_JAX_PPO:
            ppo_kwargs["device"] = "cpu"

        model = PPO(**ppo_kwargs)
        print(f"Training PPO for {config.train_timesteps:,} timesteps ...")
        model.learn(total_timesteps=config.train_timesteps)
        model.save(model_name)
        with open(f"{model_name}_config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(config), f, indent=2, sort_keys=True)
        print(f"Model saved -> {model_name}.zip\n")

    # 2. RL+MHE rollout
    print("Rolling out RL+MHE episode ...")
    rl_env = RLMHEEnv(max_steps=ROLLOUT_LEN, config=config)
    obs, _ = rl_env.reset(seed=config.seed)
    rl_frames, rl_se, rl_le = [], [], []
    for _ in tqdm(range(ROLLOUT_LEN), desc="RL+MHE rollout"):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = rl_env.step(action)
        frame_end = N_STACK * rl_env.nmeas
        rl_frames.append(obs[frame_end - rl_env.nmeas : frame_end].reshape(20, 20).copy())
        rl_se.append(float(info.get("se_strehl", 0.0)))
        rl_le.append(float(np.clip(info.get("le_strehl", 0.0), 0.0, 1.0)))
        if terminated or truncated:
            break

    # 3. Zero-residual wrapper rollout
    print("\nRolling out zero-residual episode ...")
    _, zero_se, zero_le = run_zero_residual(seed=config.seed, config=config)

    # 4. MHE-only rollout
    print("\nRolling out MHE-only episode ...")
    mhe_frames, mhe_se, mhe_le = run_mhe_only(seed=config.seed)

    # 5. Summary table
    print_summary(mhe_se, mhe_le, zero_se, zero_le, rl_se, rl_le, config)

    print()
    data_out = f"{args.output_prefix}_{config.run_tag}_rollout.npz"
    metrics_out = f"{args.output_prefix}_{config.run_tag}_metrics.json"
    comparison_out = f"{args.output_prefix}_{config.run_tag}_comparison.png"
    save_rollout_data(
        data_out,
        config,
        rl_frames,
        mhe_se,
        mhe_le,
        zero_se,
        zero_le,
        rl_se,
        rl_le,
    )
    save_metrics_json(
        metrics_out,
        config,
        mhe_se,
        mhe_le,
        zero_se,
        zero_le,
        rl_se,
        rl_le,
    )

    if args.save_gif:
        gif_out = f"{args.output_prefix}_{config.run_tag}_simul.gif"
        save_gif(rl_frames, rl_se, fps=20, out=gif_out)

    save_comparison(
        mhe_se,  mhe_le,
        zero_se, zero_le,
        rl_se,   rl_le,
        config,
        out=comparison_out,
    )

    print("\nDone! Generated files:")
    print(f"  {data_out} <- rollout arrays for plots or artefact visualisations")
    print(f"  {metrics_out} <- summary metrics and experiment config")
    if args.save_gif:
        print(f"  {gif_out} <- optional animated PSF + SE Strehl (RL+MHE)")
    print(f"  {comparison_out} <- SE & LE Strehl: MHE only | zero residual | RL+MHE")
