from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


ROOT = Path(r"<WORKSPACE>")
LOG_DIR = ROOT / "logs"
OUT_ROOT = ROOT / "paper_experiment_outputs"

SEED_COLORS = {
    "0": "#255C8A",
    "1": "#B85C38",
    "42": "#347A4E",
}
PHASE_COLORS = {
    "selector_pretrain": "#E8F0F7",
    "config_pretrain": "#F7EBDD",
    "joint": "#EAF3EA",
}
PHASE_LABELS = {
    "selector_pretrain": "Selector",
    "config_pretrain": "Config",
    "joint": "Joint training",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def polish(ax, ylabel: str | None = None, xlabel: str | None = None) -> None:
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(True, axis="both", color="#D8D8D8", linestyle="--", linewidth=0.5, alpha=0.85)
    ax.tick_params(axis="both", which="both", direction="in", length=4, width=0.8, top=True, right=True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("#333333")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.9)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def rolling(s: pd.Series, window: int = 15) -> pd.Series:
    return s.rolling(window=window, min_periods=max(1, window // 4), center=False).mean()


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else math.nan


def read_episode(seed: str) -> pd.DataFrame:
    path = LOG_DIR / f"train_episode_metrics_paper_final_seed{seed}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df["seed"] = str(seed)
    return df


def read_step_metrics(seed: str) -> pd.DataFrame:
    path = LOG_DIR / f"train_metrics_paper_final_seed{seed}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df["seed"] = str(seed)
    return df


def phase_ranges(ep_df: pd.DataFrame) -> list[tuple[str, int, int]]:
    ranges: list[tuple[str, int, int]] = []
    phase_cols = ep_df[["episode", "train_phase"]].dropna().drop_duplicates()
    for phase, g in phase_cols.groupby("train_phase", sort=False):
        ranges.append((str(phase), int(g["episode"].min()), int(g["episode"].max())))
    return ranges


def shade_phases(ax, ranges: list[tuple[str, int, int]], label_once: bool = False) -> None:
    for phase, lo, hi in ranges:
        color = PHASE_COLORS.get(phase, "#EEEEEE")
        ax.axvspan(lo, hi + 1, color=color, alpha=0.42, linewidth=0)
        if label_once:
            ax.text(
                (lo + hi + 1) / 2,
                0.965,
                PHASE_LABELS.get(phase, phase),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.5,
                color="#555555",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.72},
            )


def panel(ax, label: str) -> None:
    ax.text(-0.08, 1.08, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")


def plot_phase_reward(seed_dfs: dict[str, pd.DataFrame], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.05))
    ranges = phase_ranges(next(iter(seed_dfs.values())))
    shade_phases(ax, ranges, label_once=True)
    for seed, df in seed_dfs.items():
        x = df["episode"]
        y = df["episode_reward_mean"]
        ax.plot(x, y, color=SEED_COLORS.get(seed, "#666666"), linewidth=0.55, alpha=0.18)
        ax.plot(x, rolling(y, 15), color=SEED_COLORS.get(seed, "#666666"), linewidth=1.75, label=f"Seed {seed}")
    ax.set_title("Training reward by phase", pad=8)
    polish(ax, ylabel="Episode reward", xlabel="Episode")
    ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(0.98, 0.91))
    save(fig, out_dir, "fig_a_phase_total_reward")


def plot_reward_decomposition(step_dfs: dict[str, pd.DataFrame], ep_dfs: dict[str, pd.DataFrame], out_dir: Path) -> None:
    rows = []
    keys = ["reward", "reward_config", "reward_selector", "reward_system_penalty"]
    for seed, df in step_dfs.items():
        grouped = df.groupby("episode", as_index=False)[keys].mean()
        grouped["seed"] = seed
        rows.append(grouped)
    merged = pd.concat(rows, ignore_index=True)
    mean_df = merged.groupby("episode", as_index=False)[keys].mean()
    std_df = merged.groupby("episode", as_index=False)[keys].std().fillna(0.0)

    ranges = phase_ranges(next(iter(ep_dfs.values())))
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.1), sharex=True)

    top_specs = [
        ("reward", "Total reward", "#333333"),
        ("reward_config", "Config reward", "#255C8A"),
        ("reward_selector", "Selector shaping reward", "#B85C38"),
    ]
    shade_phases(axes[0], ranges, label_once=True)
    for key, label, color in top_specs:
        y = rolling(mean_df[key], 15)
        sd = rolling(std_df[key], 15)
        axes[0].plot(mean_df["episode"], y, color=color, linewidth=1.7, label=label)
        axes[0].fill_between(mean_df["episode"], y - sd, y + sd, color=color, alpha=0.10, linewidth=0)
    axes[0].set_title("Reward decomposition across training", pad=8)
    polish(axes[0], ylabel="Reward component")
    axes[0].legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(0.98, 0.93))
    panel(axes[0], "(a)")

    shade_phases(axes[1], ranges, label_once=False)
    key = "reward_system_penalty"
    y = rolling(mean_df[key], 15)
    sd = rolling(std_df[key], 15)
    axes[1].plot(mean_df["episode"], y, color="#7A4E9B", linewidth=1.7, label="System penalty")
    axes[1].fill_between(mean_df["episode"], y - sd, y + sd, color="#7A4E9B", alpha=0.12, linewidth=0)
    axes[1].set_title("Penalty term during policy stabilization")
    polish(axes[1], ylabel="Penalty", xlabel="Episode")
    axes[1].legend(frameon=False, loc="upper right")
    panel(axes[1], "(b)")
    save(fig, out_dir, "fig_b_reward_decomposition")


def _episode_eval_points(seed_dfs: dict[str, pd.DataFrame], key: str) -> pd.DataFrame:
    rows = []
    for seed, df in seed_dfs.items():
        cols = ["episode", key]
        tmp = df[cols].copy()
        tmp[key] = pd.to_numeric(tmp[key], errors="coerce")
        tmp = tmp.dropna(subset=[key])
        if tmp.empty:
            continue
        # Some logs repeat the same eval value on the last episode; one point per
        # episode keeps the validation curve readable.
        tmp = tmp.groupby("episode", as_index=False)[key].mean()
        tmp["seed"] = seed
        rows.append(tmp)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["episode", key, "seed"])


def plot_fixed_validation(seed_dfs: dict[str, pd.DataFrame], out_dir: Path) -> None:
    specs = [
        ("proto_eval_reward_mean", "Validation reward", "Reward", "#255C8A"),
        ("proto_eval_macro_match_rate", "Macro channel match", "Rate", "#347A4E"),
        ("proto_eval_score", "Validation score", "Score", "#B85C38"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.95))
    legend_handles = []
    legend_labels = []
    for idx, (key, title, ylabel, color) in enumerate(specs):
        ax = axes[idx]
        points = _episode_eval_points(seed_dfs, key)
        if points.empty:
            ax.text(0.5, 0.5, f"No data: {key}", ha="center", va="center")
            polish(ax, ylabel=ylabel, xlabel="Episode")
            continue
        grouped = points.groupby("episode")[key].agg(["mean", "std"]).reset_index().fillna(0.0)
        seed_line = None
        for seed, g in points.groupby("seed"):
            seed_line, = ax.plot(
                g["episode"],
                g[key],
                color="#7D8B93",
                linewidth=0.9,
                alpha=0.36,
                linestyle="-",
            )
        mean_line, = ax.plot(
            grouped["episode"],
            grouped["mean"],
            color=color,
            linewidth=2.05,
            marker="o",
            markersize=3.0,
        )
        if idx == 0:
            legend_handles = [mean_line, seed_line]
            legend_labels = ["Mean across seeds", "Individual seeds"]
        ax.set_title(title)
        polish(ax, ylabel=ylabel if idx == 0 else None, xlabel="Episode")
        panel(ax, f"({chr(ord('a') + idx)})")
    axes[1].legend(
        legend_handles,
        legend_labels,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.26),
        handlelength=2.4,
    )
    save(fig, out_dir, "fig_c_fixed_validation_convergence")


def plot_fixed_validation_icse_single_column(seed_dfs: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Render Fig. 2/3/4 as one compact horizontal ICSE figure.

    The old version saved three separate figures or a wide double-column
    three-panel figure. For a 10-page IEEE conference layout, this compact
    horizontal version keeps one caption and fits a single column.
    """
    specs = [
        ("proto_eval_reward_mean", "Validation reward", "Reward", "#255C8A", None),
        ("proto_eval_macro_match_rate", "Macro channel match", "Rate", "#347A4E", (-0.02, 1.04)),
        ("proto_eval_score", "Validation score", "Score", "#B85C38", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(3.55, 1.42), sharex=True)
    legend_handles = None
    legend_labels = None

    for idx, (key, title, ylabel, color, ylim) in enumerate(specs):
        ax = axes[idx]
        points = _episode_eval_points(seed_dfs, key)
        if points.empty:
            ax.text(0.5, 0.5, f"No data: {key}", ha="center", va="center")
            polish(ax, ylabel=ylabel, xlabel="Episode" if idx == len(specs) - 1 else None)
            continue

        seed_line = None
        for seed, g in points.groupby("seed"):
            seed_line, = ax.plot(
                g["episode"],
                g[key],
                color="#9AA3A8",
                linewidth=0.75,
                alpha=0.42,
            )

        grouped = points.groupby("episode")[key].agg(["mean"]).reset_index()
        mean_line, = ax.plot(
            grouped["episode"],
            grouped["mean"],
            color=color,
            linewidth=1.9,
            marker="o",
            markersize=2.6,
        )
        if idx == 0:
            legend_handles = [mean_line, seed_line]
            legend_labels = ["Mean across seeds", "Individual seeds"]

        ax.set_title(title, pad=3, fontsize=6.8)
        polish(ax, ylabel=ylabel if idx == 0 else None, xlabel=None)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.text(
            0.02,
            0.95,
            f"({chr(ord('a') + idx)})",
            transform=ax.transAxes,
            fontsize=6.8,
            fontweight="bold",
            va="top",
        )
        ax.tick_params(axis="both", which="both", labelsize=5.8, length=2.2, width=0.55)
        ax.grid(True, axis="both", color="#D8D8D8", linestyle="--", linewidth=0.35, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_linewidth(0.55)

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.52, 0.02),
            handlelength=1.6,
            columnspacing=0.8,
            fontsize=5.8,
        )
    axes[1].set_xlabel("Episode", fontsize=6.2, labelpad=1.5)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.84, bottom=0.27, wspace=0.34)
    save(fig, out_dir, "fig2_validation_trends_icse_single_column")


def plot_fixed_validation_split(seed_dfs: dict[str, pd.DataFrame], out_dir: Path) -> None:
    specs = [
        (
            "proto_eval_reward_mean",
            "Validation reward",
            "Reward",
            "fig_c1_validation_reward_by_seed",
        ),
        (
            "proto_eval_macro_match_rate",
            "Macro channel match",
            "Rate",
            "fig_c2_macro_channel_match_by_seed",
        ),
        (
            "proto_eval_score",
            "Validation score",
            "Score",
            "fig_c3_validation_score_by_seed",
        ),
    ]
    for key, title, ylabel, name in specs:
        fig, ax = plt.subplots(figsize=(4.1, 3.0))
        points = _episode_eval_points(seed_dfs, key)
        if points.empty:
            ax.text(0.5, 0.5, f"No data: {key}", ha="center", va="center")
            polish(ax, ylabel=ylabel, xlabel="Episode")
            save(fig, out_dir, name)
            continue

        for seed, g in points.groupby("seed"):
            ax.plot(
                g["episode"],
                g[key],
                color=SEED_COLORS.get(str(seed), "#666666"),
                linewidth=1.35,
                marker="o",
                markersize=2.6,
                alpha=0.92,
                label=f"Seed {seed}",
            )

        grouped = points.groupby("episode")[key].agg(["mean"]).reset_index()
        ax.plot(
            grouped["episode"],
            grouped["mean"],
            color="#222222",
            linewidth=2.15,
            linestyle="-",
            label="Mean",
        )

        ax.set_title(title)
        polish(ax, ylabel=ylabel, xlabel="Episode")
        ax.legend(frameon=False, ncol=2, loc="best", handlelength=2.0)
        save(fig, out_dir, name)


def _plot_seed_metric_lines(ax, points: pd.DataFrame, key: str, title: str, ylabel: str | None = None) -> None:
    for seed, g in points.groupby("seed"):
        ax.plot(
            g["episode"],
            g[key],
            color=SEED_COLORS.get(str(seed), "#666666"),
            linewidth=1.25,
            marker="o",
            markersize=2.3,
            alpha=0.88,
            label=f"Seed {seed}",
        )
    grouped = points.groupby("episode")[key].agg(["mean"]).reset_index()
    ax.plot(
        grouped["episode"],
        grouped["mean"],
        color="#222222",
        linewidth=2.05,
        linestyle="-",
        label="Mean",
    )
    ax.set_title(title)
    polish(ax, ylabel=ylabel, xlabel="Episode")
    ax.set_ylim(-0.02, 1.04)


def plot_channel_match_breakdown(seed_dfs: dict[str, pd.DataFrame], out_dir: Path) -> None:
    specs = [
        ("proto_eval_target_sec_match_rate", "SEC channel match", "fig_d1_sec_channel_match_by_seed"),
        ("proto_eval_target_urg_match_rate", "URG channel match", "fig_d2_urg_channel_match_by_seed"),
        ("proto_eval_target_nor_match_rate", "NOR channel match", "fig_d3_nor_channel_match_by_seed"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.95), sharey=True)
    legend_handles = None
    legend_labels = None
    for idx, (key, title, _) in enumerate(specs):
        ax = axes[idx]
        points = _episode_eval_points(seed_dfs, key)
        if points.empty:
            ax.text(0.5, 0.5, f"No data: {key}", ha="center", va="center")
            polish(ax, ylabel="Match rate" if idx == 0 else None, xlabel="Episode")
            continue
        _plot_seed_metric_lines(ax, points, key, title, "Match rate" if idx == 0 else None)
        if idx == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
    if legend_handles:
        axes[1].legend(
            legend_handles,
            legend_labels,
            frameon=False,
            ncol=4,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.25),
            handlelength=2.1,
        )
        for ax in axes:
            leg = ax.get_legend()
            if leg is not None and ax is not axes[1]:
                leg.remove()
    save(fig, out_dir, "fig_d_channel_match_breakdown_by_seed")

    for key, title, name in specs:
        fig, ax = plt.subplots(figsize=(4.1, 3.0))
        points = _episode_eval_points(seed_dfs, key)
        if points.empty:
            ax.text(0.5, 0.5, f"No data: {key}", ha="center", va="center")
            polish(ax, ylabel="Match rate", xlabel="Episode")
        else:
            _plot_seed_metric_lines(ax, points, key, title, "Match rate")
            ax.legend(frameon=False, ncol=2, loc="best", handlelength=2.0)
        save(fig, out_dir, name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,42")
    parser.add_argument(
        "--out_dir",
        default=str(OUT_ROOT / "paper_figures_reward_phase_convergence"),
    )
    args = parser.parse_args()
    seeds = [s.strip() for s in str(args.seeds).replace(";", ",").split(",") if s.strip()]
    out_dir = Path(args.out_dir)

    setup_style()
    ep_dfs = {seed: read_episode(seed) for seed in seeds}
    step_dfs = {seed: read_step_metrics(seed) for seed in seeds}
    plot_phase_reward(ep_dfs, out_dir)
    plot_reward_decomposition(step_dfs, ep_dfs, out_dir)
    plot_fixed_validation(ep_dfs, out_dir)
    plot_fixed_validation_icse_single_column(ep_dfs, out_dir)
    plot_fixed_validation_split(ep_dfs, out_dir)
    plot_channel_match_breakdown(ep_dfs, out_dir)
    print(f"[PLOT] output={out_dir}")


if __name__ == "__main__":
    main()

