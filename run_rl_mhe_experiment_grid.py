"""Run or print the ordered RL+MHE experiment grid.

The ordering follows the thesis revision plan:
1. Test whether a residual action limiter is needed before reward shaping.
2. With a selected limiter, test the drop penalty separately.
3. With the selected limiter and drop penalty, test logistic reward shaping.

By default this script prints commands only. Pass --execute to run them.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GridRun:
    stage: str
    label: str
    args: tuple[str, ...]


def _csv_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_grid(args: argparse.Namespace) -> list[GridRun]:
    runs: list[GridRun] = []

    def common(seed: str, stage_prefix: str) -> tuple[str, ...]:
        opts = (
            "--train-timesteps",
            str(args.train_timesteps),
            "--seed",
            seed,
            "--output-prefix",
            f"{args.output_prefix}_{stage_prefix}",
        )
        if args.save_gif:
            opts += ("--save-gif",)
        if args.force_train:
            opts += ("--force-train",)
        return opts

    def add(stage: str, label: str, seed: str, extra: tuple[str, ...]) -> None:
        runs.append(GridRun(stage, f"{label}_seed_{seed}", common(seed, stage) + extra))

    seeds = _csv_values(args.seeds)

    if args.stage in {"all", "action-bound"}:
        for seed in seeds:
            for bound in _csv_values(args.bounds):
                add(
                    "stage1_action_bound",
                    f"raw_nodrop_bound_{bound}",
                    seed,
                    (
                        "--reward-variant",
                        "raw",
                        "--strehl-drop-penalty",
                        "0",
                        "--residual-bound",
                        bound,
                    ),
                )

    if args.stage in {"all", "drop"}:
        for seed in seeds:
            for drop in _csv_values(args.drop_penalties):
                add(
                    "stage2_drop_penalty",
                    f"raw_bound_{args.selected_bound}_drop_{drop}",
                    seed,
                    (
                        "--reward-variant",
                        "raw",
                        "--residual-bound",
                        str(args.selected_bound),
                        "--strehl-drop-penalty",
                        drop,
                    ),
                )

    if args.stage in {"all", "logistic"}:
        logistic_variants: list[tuple[str, str | None, str | None]] = [("raw", None, None)]
        for beta in _csv_values(args.sigmoid_betas):
            logistic_variants.append(("sigmoid", beta, str(args.selected_tau)))
        for tau in _csv_values(args.sigmoid_taus):
            if tau != str(args.selected_tau):
                logistic_variants.append(("sigmoid", str(args.selected_beta), tau))

        for seed in seeds:
            for reward, beta, tau in logistic_variants:
                variant_args = (
                    "--reward-variant",
                    reward,
                    "--residual-bound",
                    str(args.selected_bound),
                    "--strehl-drop-penalty",
                    str(args.selected_drop_penalty),
                )
                label = f"{reward}_bound_{args.selected_bound}_drop_{args.selected_drop_penalty}"
                if beta is not None and tau is not None:
                    variant_args += ("--sigmoid-beta", beta, "--sigmoid-tau", tau)
                    label += f"_beta_{beta}_tau_{tau}"
                add("stage3_logistic_reward", label, seed, variant_args)

    if args.stage in {"all", "ppo"}:
        ppo_variants = []
        for lr in _csv_values(args.learning_rates):
            ppo_variants.append(("lr", lr, ("--learning-rate", lr)))
        for ent in _csv_values(args.ent_coefs):
            ppo_variants.append(("ent", ent, ("--ent-coef", ent)))
        for gamma in _csv_values(args.gammas):
            ppo_variants.append(("gamma", gamma, ("--gamma", gamma)))

        for seed in seeds:
            for name, value, ppo_args in ppo_variants:
                add(
                    "stage4_ppo_tuning",
                    f"ppo_{name}_{value}",
                    seed,
                    (
                        "--reward-variant",
                        "sigmoid",
                        "--residual-bound",
                        str(args.selected_bound),
                        "--strehl-drop-penalty",
                        str(args.selected_drop_penalty),
                        "--sigmoid-beta",
                        str(args.selected_beta),
                        "--sigmoid-tau",
                        str(args.selected_tau),
                    )
                    + ppo_args,
                )

    return runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print or run ordered RL+MHE experiments.")
    parser.add_argument(
        "--stage",
        choices=("all", "action-bound", "drop", "logistic", "ppo"),
        default="all",
    )
    parser.add_argument("--execute", action="store_true", help="Run commands instead of printing them.")
    parser.add_argument("--train-timesteps", type=int, default=200_000)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--bounds", default="none,0.02,0.01,0.005")
    parser.add_argument("--drop-penalties", default="0,1,3")
    parser.add_argument("--sigmoid-betas", default="4,8,12")
    parser.add_argument("--sigmoid-taus", default="0.4,0.5,0.6")
    parser.add_argument("--learning-rates", default="3e-5,1e-4,3e-4")
    parser.add_argument("--ent-coefs", default="0,0.01,0.03")
    parser.add_argument("--gammas", default="0.9,0.95,0.99")
    parser.add_argument("--selected-bound", default="0.01")
    parser.add_argument("--selected-drop-penalty", type=float, default=3.0)
    parser.add_argument("--selected-beta", type=float, default=8.0)
    parser.add_argument("--selected-tau", type=float, default=0.5)
    parser.add_argument("--output-prefix", default="rl_mhe_grid")
    parser.add_argument("--save-gif", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script = Path(__file__).with_name("train_rl_mhe.py")
    runs = build_grid(args)

    for idx, run in enumerate(runs, start=1):
        command = [sys.executable, str(script), *run.args]
        print(f"\n[{idx:02d}/{len(runs):02d}] {run.stage}: {run.label}")
        print(" ".join(command))
        if args.execute:
            subprocess.run(command, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
