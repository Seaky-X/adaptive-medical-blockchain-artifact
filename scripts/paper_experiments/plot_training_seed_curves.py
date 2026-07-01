from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(r"<WORKSPACE>")
DEFAULT_LOG_DIR = DEFAULT_ROOT / "logs"
DEFAULT_OUTPUT_ROOT = DEFAULT_ROOT / "paper_experiment_outputs"


COLORS = {
    "0": "#2F6F4E",
    "1": "#C77700",
    "2": "#7B5EA7",
    "42": "#1F5A93",
    "43": "#B3453C",
}


def _float(value: object) -> float:
    if value is None:
        return math.nan
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def _last_finite(values: Iterable[float]) -> float:
    for value in reversed(list(values)):
        if math.isfinite(value):
            return value
    return math.nan


def _rolling(values: list[float], window: int) -> list[float]:
    out: list[float] = []
    buf: list[float] = []
    for value in values:
        buf.append(value)
        if len(buf) > window:
            buf.pop(0)
        finite = [x for x in buf if math.isfinite(x)]
        out.append(sum(finite) / len(finite) if finite else math.nan)
    return out


def _read_episode_csv(path: Path) -> dict[str, list[float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    columns = [
        "episode",
        "episode_reward_mean",
        "target_match_rate",
        "pref_match_rate",
        "target_sec_match_rate",
        "target_urg_match_rate",
        "target_nor_match_rate",
        "proposal_m_mean",
        "proposal_n_mean",
        "eval_reward_mean",
        "eval_match_rate",
        "eval_macro_match_rate",
        "eval_m_mean",
        "eval_n_mean",
        "eval_overdue_mean",
        "proto_eval_reward_mean",
        "proto_eval_macro_match_rate",
        "proto_eval_score",
    ]
    data = {col: [] for col in columns}
    for row in rows:
        for col in columns:
            data[col].append(_float(row.get(col)))
    return data


def _read_final_json(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    metrics = payload.get("metrics", payload)
    keys = [
        "eval_reward_mean",
        "eval_match_rate",
        "eval_macro_match_rate",
        "eval_target_sec_match_rate",
        "eval_target_urg_match_rate",
        "eval_target_nor_match_rate",
        "eval_m_mean",
        "eval_n_mean",
        "eval_used_mean",
        "eval_overdue_mean",
        "eval_chain_submit_success_rate",
        "eval_chain_observed_commit_rate",
        "eval_chain_prepare_votes_mean",
        "eval_chain_real_phi_mean",
    ]
    return {key: _float(metrics.get(key)) for key in keys}


def _style_axes(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="both", color="#D7D2C8", alpha=0.55, linewidth=0.8, linestyle="--")
    ax.tick_params(axis="both", which="both", direction="in", length=4, width=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, out_dir: Path, name: str) -> None:
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=240, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)


def _plot_reward(seed_data: dict[str, dict[str, list[float]]], out_dir: Path, window: int) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for seed, data in seed_data.items():
        episodes = data["episode"]
        values = data["episode_reward_mean"]
        color = COLORS.get(seed, None)
        ax.plot(episodes, values, color=color, alpha=0.16, linewidth=0.8)
        ax.plot(episodes, _rolling(values, window), color=color, linewidth=2.0, label=f"seed={seed}")
    _style_axes(ax, f"Training Reward Mean (rolling window={window})", "Reward mean")
    ax.legend(frameon=False, ncol=3)
    _save(fig, out_dir, "fig_training_reward_by_seed")


def _plot_match(seed_data: dict[str, dict[str, list[float]]], out_dir: Path, window: int) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for seed, data in seed_data.items():
        episodes = data["episode"]
        color = COLORS.get(seed, None)
        ax.plot(episodes, _rolling(data["target_match_rate"], window), color=color, linewidth=2.0, label=f"target seed={seed}")
        ax.plot(episodes, _rolling(data["pref_match_rate"], window), color=color, linewidth=1.2, linestyle="--", alpha=0.75, label=f"pref seed={seed}")
    _style_axes(ax, f"Selector Match Rate (rolling window={window})", "Match rate")
    ax.set_ylim(-0.02, 1.04)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    _save(fig, out_dir, "fig_training_match_by_seed")


def _plot_config(seed_data: dict[str, dict[str, list[float]]], out_dir: Path, window: int) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.8), sharex=True)
    for seed, data in seed_data.items():
        episodes = data["episode"]
        color = COLORS.get(seed, None)
        axes[0].plot(episodes, _rolling(data["proposal_m_mean"], window), color=color, linewidth=2.0, label=f"seed={seed}")
        axes[1].plot(episodes, _rolling(data["proposal_n_mean"], window), color=color, linewidth=2.0, label=f"seed={seed}")
    _style_axes(axes[0], f"Committee Size m_t (rolling window={window})", "m mean")
    _style_axes(axes[1], f"Block Size n_t (rolling window={window})", "n mean")
    axes[0].legend(frameon=False, ncol=3)
    _save(fig, out_dir, "fig_training_config_mn_by_seed")


def _plot_eval(seed_data: dict[str, dict[str, list[float]]], out_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.5), sharex=True)
    specs = [
        ("eval_reward_mean", "Validation Reward", "Reward mean"),
        ("eval_macro_match_rate", "Validation Macro Match", "Macro match"),
        ("eval_overdue_mean", "Validation Overdue Pressure", "Overdue mean"),
    ]
    for ax, (col, title, ylabel) in zip(axes, specs):
        for seed, data in seed_data.items():
            episodes = data["episode"]
            values = data[col]
            pairs = [(x, y) for x, y in zip(episodes, values) if math.isfinite(y)]
            if not pairs:
                continue
            xs, ys = zip(*pairs)
            ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.8, color=COLORS.get(seed), label=f"seed={seed}")
        _style_axes(ax, title, ylabel)
    axes[1].set_ylim(-0.02, 1.04)
    axes[0].legend(frameon=False, ncol=3)
    _save(fig, out_dir, "fig_validation_eval_by_seed")


def _plot_final(final_metrics: dict[str, dict[str, float]], out_dir: Path) -> None:
    metrics = [
        ("eval_reward_mean", "Reward"),
        ("eval_match_rate", "Match"),
        ("eval_macro_match_rate", "Macro"),
        ("eval_m_mean", "m mean"),
        ("eval_n_mean", "n mean"),
        ("eval_overdue_mean", "Overdue"),
    ]
    seeds = list(final_metrics.keys())
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        vals = [final_metrics[seed].get(key, math.nan) for seed in seeds]
        colors = [COLORS.get(seed, "#666666") for seed in seeds]
        ax.bar(seeds, vals, color=colors, alpha=0.88)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="both", color="#D7D2C8", alpha=0.55, linewidth=0.8, linestyle="--")
        ax.tick_params(axis="both", which="both", direction="in", length=4, width=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, v in enumerate(vals):
            if math.isfinite(v):
                ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
    _save(fig, out_dir, "fig_final_test_by_seed")


def _write_summary(
    seed_data: dict[str, dict[str, list[float]]],
    final_metrics: dict[str, dict[str, float]],
    out_dir: Path,
    expected_episodes: int,
) -> None:
    fields = [
        "seed",
        "rows",
        "max_episode",
        "complete_expected_episodes",
        "final_test_exists",
        "last_episode_reward_mean",
        "last_target_match_rate",
        "last_pref_match_rate",
        "last_eval_reward_mean",
        "last_eval_match_rate",
        "last_eval_macro_match_rate",
        "last_eval_m_mean",
        "last_eval_n_mean",
        "last_eval_overdue_mean",
        "final_eval_reward_mean",
        "final_eval_match_rate",
        "final_eval_macro_match_rate",
        "final_eval_target_sec_match_rate",
        "final_eval_target_urg_match_rate",
        "final_eval_target_nor_match_rate",
        "final_eval_m_mean",
        "final_eval_n_mean",
        "final_eval_used_mean",
        "final_eval_overdue_mean",
        "final_eval_chain_submit_success_rate",
        "final_eval_chain_observed_commit_rate",
        "final_eval_chain_prepare_votes_mean",
        "final_eval_chain_real_phi_mean",
    ]
    with (out_dir / "training_seed_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for seed, data in seed_data.items():
            max_episode = int(_last_finite(data["episode"]))
            final = final_metrics.get(seed, {})
            row = {
                "seed": seed,
                "rows": len(data["episode"]),
                "max_episode": max_episode,
                "complete_expected_episodes": int(max_episode >= expected_episodes - 1),
                "final_test_exists": int(bool(final)),
                "last_episode_reward_mean": _last_finite(data["episode_reward_mean"]),
                "last_target_match_rate": _last_finite(data["target_match_rate"]),
                "last_pref_match_rate": _last_finite(data["pref_match_rate"]),
                "last_eval_reward_mean": _last_finite(data["eval_reward_mean"]),
                "last_eval_match_rate": _last_finite(data["eval_match_rate"]),
                "last_eval_macro_match_rate": _last_finite(data["eval_macro_match_rate"]),
                "last_eval_m_mean": _last_finite(data["eval_m_mean"]),
                "last_eval_n_mean": _last_finite(data["eval_n_mean"]),
                "last_eval_overdue_mean": _last_finite(data["eval_overdue_mean"]),
            }
            for key in fields:
                if key.startswith("final_eval_"):
                    metric_key = key.removeprefix("final_")
                    row[key] = final.get(metric_key, math.nan)
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot paper training curves across training seeds.")
    parser.add_argument("--log_dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--seeds", default="0,1,42", help="Comma-separated seed list.")
    parser.add_argument("--rolling_window", type=int, default=15)
    parser.add_argument("--expected_episodes", type=int, default=500)
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / f"training_seed_analysis_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_data: dict[str, dict[str, list[float]]] = {}
    final_metrics: dict[str, dict[str, float]] = {}
    missing: list[str] = []
    for seed in [s.strip() for s in args.seeds.split(",") if s.strip()]:
        episode_path = args.log_dir / f"train_episode_metrics_paper_final_seed{seed}.csv"
        final_path = args.log_dir / f"ppo_paper_final_seed{seed}_final_test.json"
        if not episode_path.exists():
            missing.append(str(episode_path))
            continue
        seed_data[seed] = _read_episode_csv(episode_path)
        final = _read_final_json(final_path)
        if final:
            final_metrics[seed] = final

    if not seed_data:
        raise SystemExit(f"No seed episode CSV files found. Missing: {missing}")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.facecolor": "#FBFAF5",
            "figure.facecolor": "#FBFAF5",
            "savefig.facecolor": "#FBFAF5",
            "axes.edgecolor": "#6B6257",
            "text.color": "#2C2925",
            "axes.labelcolor": "#2C2925",
            "xtick.color": "#2C2925",
            "ytick.color": "#2C2925",
        }
    )

    _plot_reward(seed_data, out_dir, args.rolling_window)
    _plot_match(seed_data, out_dir, args.rolling_window)
    _plot_config(seed_data, out_dir, args.rolling_window)
    _plot_eval(seed_data, out_dir)
    if final_metrics:
        _plot_final(final_metrics, out_dir)
    _write_summary(seed_data, final_metrics, out_dir, args.expected_episodes)

    print(f"[PLOT] output_dir={out_dir}")
    if missing:
        print("[PLOT] missing episode CSV:")
        for item in missing:
            print(f"  - {item}")
    missing_final = sorted(set(seed_data) - set(final_metrics))
    if missing_final:
        print("[PLOT] seeds without final_test JSON:", ",".join(missing_final))


if __name__ == "__main__":
    main()

