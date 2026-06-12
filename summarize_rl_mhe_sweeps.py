"""Summarise RL+MHE sweep outputs into CSV and LaTeX tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def _fmt(value: float | int | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _mean(values: list[float]) -> float:
    return mean(values) if values else float("nan")


def _std(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def load_record(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload["config"]
    metrics = payload["metrics"]
    row = {
        "file": path.name,
        "seed": config["seed"],
        "reward_variant": config["reward_variant"],
        "residual_bound": config["residual_bound"],
        "sigmoid_beta": config["sigmoid_beta"],
        "sigmoid_tau": config["sigmoid_tau"],
        "strehl_drop_penalty": config["strehl_drop_penalty"],
        "action_penalty_coef": config["action_penalty_coef"],
        "learning_rate": config["learning_rate"],
        "n_steps": config["n_steps"],
        "batch_size": config["batch_size"],
        "gamma": config["gamma"],
        "ent_coef": config["ent_coef"],
        "mhe_le": metrics["mhe"]["le_mean_last100"],
        "rl_le": metrics["rl_mhe"]["le_mean_last100"],
        "rl_se": metrics["rl_mhe"]["se_mean_last100"],
        "rl_se_min": metrics["rl_mhe"]["se_min"],
        "le_improvement_abs": metrics["improvement_vs_mhe"]["le_mean_last100_abs"],
        "se_improvement_abs": metrics["improvement_vs_mhe"]["se_mean_last100_abs"],
        "se_min_improvement_abs": metrics["improvement_vs_mhe"]["se_min_abs"],
        "steps_to_se_0p9": metrics["rl_mhe"]["steps_to_se_0p9"],
    }
    return row


def config_key(row: dict) -> tuple:
    return (
        row["reward_variant"],
        row["residual_bound"],
        row["sigmoid_beta"],
        row["sigmoid_tau"],
        row["strehl_drop_penalty"],
        row["action_penalty_coef"],
        row["learning_rate"],
        row["n_steps"],
        row["batch_size"],
        row["gamma"],
        row["ent_coef"],
    )


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[config_key(row)].append(row)

    summary = []
    for key, group in groups.items():
        first = group[0]
        le_values = [float(row["le_improvement_abs"]) for row in group]
        rl_le_values = [float(row["rl_le"]) for row in group]
        se_min_values = [float(row["rl_se_min"]) for row in group]
        summary.append(
            {
                "n_seeds": len(group),
                "reward_variant": first["reward_variant"],
                "residual_bound": first["residual_bound"],
                "sigmoid_beta": first["sigmoid_beta"],
                "sigmoid_tau": first["sigmoid_tau"],
                "strehl_drop_penalty": first["strehl_drop_penalty"],
                "action_penalty_coef": first["action_penalty_coef"],
                "learning_rate": first["learning_rate"],
                "n_steps": first["n_steps"],
                "batch_size": first["batch_size"],
                "gamma": first["gamma"],
                "ent_coef": first["ent_coef"],
                "rl_le_mean": _mean(rl_le_values),
                "rl_le_std": _std(rl_le_values),
                "le_improvement_mean": _mean(le_values),
                "le_improvement_std": _std(le_values),
                "rl_se_min_mean": _mean(se_min_values),
            }
        )
    return sorted(summary, key=lambda row: row["le_improvement_mean"], reverse=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_latex(path: Path, rows: list[dict], limit: int) -> None:
    top = rows[:limit]
    lines = [
        r"\begin{tabular}{@{}l c c c c c@{}}",
        r"\toprule",
        r"Reward & Bound & Drop & PPO lr & $\bar S^{\mathrm{LE}}$ & $\Delta \bar S^{\mathrm{LE}}$ \\",
        r"\midrule",
    ]
    for row in top:
        reward = row["reward_variant"]
        if reward == "sigmoid":
            reward = rf"sigmoid ($\beta={_fmt(row['sigmoid_beta'])},\tau={_fmt(row['sigmoid_tau'])}$)"
        lines.append(
            f"{reward} & {_fmt(row['residual_bound'])} & "
            f"{_fmt(row['strehl_drop_penalty'])} & {_fmt(row['learning_rate'])} & "
            f"{row['rl_le_mean']:.4f} $\\pm$ {row['rl_le_std']:.4f} & "
            f"{row['le_improvement_mean']:+.4f} $\\pm$ {row['le_improvement_std']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarise train_rl_mhe.py sweep metrics.")
    parser.add_argument("paths", nargs="*", default=["*_metrics.json"])
    parser.add_argument("--csv-out", default="rl_mhe_sweep_summary.csv")
    parser.add_argument("--latex-out", default="rl_mhe_sweep_top.tex")
    parser.add_argument("--top", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files: list[Path] = []
    for pattern in args.paths:
        files.extend(sorted(Path(".").glob(pattern)))
    files = sorted(set(files))
    if not files:
        raise SystemExit("No metrics files found.")

    rows = [load_record(path) for path in files]
    summary = aggregate(rows)
    write_csv(Path(args.csv_out), summary)
    write_latex(Path(args.latex_out), summary, args.top)

    print(f"Loaded {len(rows)} metrics files.")
    print(f"Wrote {args.csv_out}")
    print(f"Wrote {args.latex_out}")
    print("Top configuration:")
    print(json.dumps(summary[0], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
