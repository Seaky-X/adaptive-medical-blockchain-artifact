#!/usr/bin/env python3
"""Plot external baseline comparison figures for the paper."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "Proposed PPO-Dyn": "#245C8A",
    "MC-DSC-style": "#B45F3A",
    "MEdge-Chain-style": "#3F7A56",
}

MARKERS = {
    "Proposed PPO-Dyn": "o",
    "MC-DSC-style": "s",
    "MEdge-Chain-style": "^",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _paper_axes(ax: plt.Axes) -> None:
    ax.tick_params(direction="in", length=5, width=1.0, top=True, right=True)
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.72, color="#D8D8D8", alpha=0.78)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


def _minmax(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = series.astype(float)
    lo = float(values.min())
    hi = float(values.max())
    if abs(hi - lo) < 1e-12:
        return pd.Series(np.ones(len(values)), index=values.index)
    out = (values - lo) / (hi - lo)
    return out if higher_is_better else 1.0 - out


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_normalized_profile(df: pd.DataFrame, out_dir: Path) -> None:
    plot_df = df.copy()
    plot_df["reward_score"] = _minmax(plot_df["reward_mean"], higher_is_better=True)
    plot_df["match_score"] = plot_df["match_mean"].astype(float)
    plot_df["macro_score"] = plot_df["macro_mean"].astype(float)
    plot_df["fairness_score"] = plot_df["service_fairness"].astype(float)
    plot_df["overdue_control"] = _minmax(plot_df["overdue_mean"], higher_is_better=False)
    plot_df["resource_eff_score"] = _minmax(plot_df["resource_eff"], higher_is_better=True)

    metrics = [
        ("reward_score", "Reward"),
        ("match_score", "Match"),
        ("macro_score", "Macro"),
        ("fairness_score", "Fairness"),
        ("overdue_control", "Overdue\ncontrol"),
        ("resource_eff_score", "Resource\nefficiency"),
    ]
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(7.3, 4.45))
    for _, row in plot_df.iterrows():
        method = str(row["method"])
        y = [float(row[col]) for col, _ in metrics]
        is_proposed = method == "Proposed PPO-Dyn"
        ax.plot(
            x,
            y,
            marker=MARKERS.get(method, "o"),
            markersize=7.2 if is_proposed else 6.2,
            linewidth=2.3 if is_proposed else 1.75,
            color=COLORS.get(method, "#555555"),
            alpha=0.98 if is_proposed else 0.9,
            label=method,
            zorder=3 if is_proposed else 2,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(-0.04, 1.04)
    ax.set_ylabel("Normalized score (higher is better)")
    ax.set_title("Overall comparison with external paper-style baselines")
    _paper_axes(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=3)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    _save(fig, out_dir, "fig_external_baseline_normalized_profile")


def plot_raw_core_metrics(df: pd.DataFrame, out_dir: Path) -> None:
    metrics = [
        ("reward_mean", "Average reward", "Reward"),
        ("match_mean", "Channel match", "Match rate"),
        ("macro_mean", "Macro channel match", "Macro match"),
        ("overdue_mean", "Overdue pressure", "Overdue"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0))
    methods = df["method"].astype(str).tolist()
    x = np.arange(len(methods))
    for ax, (col, title, ylabel) in zip(axes.ravel(), metrics):
        y = df[col].astype(float).to_numpy()
        ax.plot(
            x,
            y,
            color="#245C8A",
            marker="o",
            linewidth=1.8,
            markersize=5.8,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(["Proposed", "MC-DSC", "MEdge"], rotation=0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        _paper_axes(ax)
    fig.tight_layout(w_pad=2.0, h_pad=1.6)
    _save(fig, out_dir, "fig_external_baseline_raw_core_metrics")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(r"<PROJECT_ROOT>\paper_outputs\external_baseline_comparison\external_baseline_overall_comparison.csv"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(r"<PROJECT_ROOT>\paper_outputs\external_baseline_comparison\figures"),
    )
    args = parser.parse_args()

    _style()
    df = pd.read_csv(args.input)
    order = ["Proposed PPO-Dyn", "MC-DSC-style", "MEdge-Chain-style"]
    df["rank"] = df["method"].map({name: i for i, name in enumerate(order)})
    df = df.sort_values("rank").reset_index(drop=True)
    plot_normalized_profile(df, args.output_dir)
    plot_raw_core_metrics(df, args.output_dir)
    print(f"[OK] figures={args.output_dir}")


if __name__ == "__main__":
    main()

