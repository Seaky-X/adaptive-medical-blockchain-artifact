from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABELS = {
    "proposed_dynamic": "Proposed dynamic",
    "fixed_mn_policy_channel": "Policy channel, fixed m/n",
    "max_pressure_fixed_mn": "Max-pressure channel, fixed m/n",
    "policy_channel_small_mn": "Policy channel, small m/n",
    "policy_channel_large_mn": "Policy channel, large m/n",
    "max_pressure_small_mn": "Max-pressure channel, small m/n",
    "max_pressure_large_mn": "Max-pressure channel, large m/n",
}

SHORT_LABELS = {
    "proposed_dynamic": "Dyn",
    "fixed_mn_policy_channel": "PF",
    "max_pressure_fixed_mn": "MF",
    "policy_channel_small_mn": "PS",
    "policy_channel_large_mn": "PL",
    "max_pressure_small_mn": "MS",
    "max_pressure_large_mn": "ML",
}

ORDER = [
    "proposed_dynamic",
    "fixed_mn_policy_channel",
    "max_pressure_fixed_mn",
    "policy_channel_small_mn",
    "policy_channel_large_mn",
    "max_pressure_small_mn",
    "max_pressure_large_mn",
]

COLORS = {
    "proposed_dynamic": "#245C8A",
    "fixed_mn_policy_channel": "#A76F2B",
    "max_pressure_fixed_mn": "#6F8F3A",
    "policy_channel_small_mn": "#8E6BAE",
    "policy_channel_large_mn": "#B85C38",
    "max_pressure_small_mn": "#5D8E8C",
    "max_pressure_large_mn": "#7A7A7A",
}

MARKERS = {
    "proposed_dynamic": "*",
    "fixed_mn_policy_channel": "o",
    "max_pressure_fixed_mn": "s",
    "policy_channel_small_mn": "^",
    "policy_channel_large_mn": "v",
    "max_pressure_small_mn": "D",
    "max_pressure_large_mn": "P",
}

ANNOTATION_OFFSETS = {
    "proposed_dynamic": (1.5, 0.006),
    "fixed_mn_policy_channel": (-8.4, -0.009),
    "max_pressure_fixed_mn": (1.1, 0.006),
    "policy_channel_small_mn": (-4.6, -0.014),
    "policy_channel_large_mn": (-7.2, 0.006),
    "max_pressure_small_mn": (1.1, 0.009),
    "max_pressure_large_mn": (1.1, -0.006),
}


def _set_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.7,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _paper_axes(ax: plt.Axes) -> None:
    ax.tick_params(direction="in", length=5, width=1.0, top=True, right=True)
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.8, alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _load_boundary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["variant"].isin(ORDER)].copy()
    rank = {name: i for i, name in enumerate(ORDER)}
    df["rank"] = df["variant"].map(rank)
    df = df.sort_values("rank").reset_index(drop=True)
    df["label"] = df["variant"].map(LABELS)
    df["short_label"] = df["variant"].map(SHORT_LABELS)
    return df


def plot_tradeoff_scatter(df: pd.DataFrame, out_dir: Path) -> None:
    reward = df["eval_reward_mean_mean"].to_numpy(dtype=float)
    cmap = plt.get_cmap("YlGnBu")
    norm = plt.Normalize(float(np.nanmin(reward)), float(np.nanmax(reward)))

    fig, ax = plt.subplots(figsize=(7.2, 4.85))
    for _, row in df.iterrows():
        variant = str(row["variant"])
        marker = MARKERS.get(variant, "o")
        is_proposed = variant == "proposed_dynamic"
        is_policy_boundary = variant in {"policy_channel_small_mn", "policy_channel_large_mn"}
        marker_size = 240 if is_proposed else (185 if is_policy_boundary else 115)
        edge_color = "#111111" if is_proposed else "white"
        point_color = cmap(norm(float(row["eval_reward_mean_mean"])))
        line_width = 0.95 if is_proposed else 0.85
        scatter_kwargs = {
            "s": marker_size,
            "marker": marker,
            "linewidth": line_width,
            "zorder": 3,
        }
        if is_policy_boundary:
            scatter_kwargs.update({"facecolors": "none", "edgecolors": point_color, "linewidth": 1.8, "zorder": 4})
        else:
            scatter_kwargs.update({"color": point_color, "edgecolor": edge_color})
        ax.scatter(
            float(row["eval_used_mean_mean"]),
            float(row["eval_resource_efficiency_mean"]),
            **scatter_kwargs,
        )
        dx, dy = ANNOTATION_OFFSETS.get(variant, (1.0, 0.004))
        ax.annotate(
            str(row["short_label"]),
            xy=(float(row["eval_used_mean_mean"]), float(row["eval_resource_efficiency_mean"])),
            xytext=(float(row["eval_used_mean_mean"]) + dx, float(row["eval_resource_efficiency_mean"]) + dy),
            fontsize=9.2,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, alpha=0.65),
        )

    ax.set_title("Throughput-resource efficiency trade-off")
    ax.set_xlabel("Processed transactions per round")
    ax.set_ylabel("Resource efficiency")
    ax.set_xlim(31.5, 94.5)
    ax.set_ylim(0.078, 0.268)
    _paper_axes(ax)

    from matplotlib.lines import Line2D

    method_handles = [
        Line2D(
            [0],
            [0],
            marker=MARKERS.get(variant, "o"),
            color="none",
            markerfacecolor="#D7D7D7",
            markeredgecolor="#444444",
            markeredgewidth=0.8,
            markersize=8.5 if variant != "proposed_dynamic" else 11,
            label=f"{SHORT_LABELS[variant]}: {LABELS[variant]}",
        )
        for variant in ORDER
    ]
    ax.legend(
        handles=method_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        columnspacing=1.1,
        handletextpad=0.6,
    )
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        fraction=0.046,
        pad=0.03,
    )
    cbar.set_label("Average reward")
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 1.0))
    _save(fig, out_dir, "fig_54_boundary_tradeoff_scatter")


def plot_boundary_bars(df: pd.DataFrame, out_dir: Path) -> None:
    chosen = [
        "proposed_dynamic",
        "fixed_mn_policy_channel",
        "max_pressure_fixed_mn",
        "policy_channel_large_mn",
        "max_pressure_large_mn",
    ]
    bar_df = df[df["variant"].isin(chosen)].copy()
    x = np.arange(len(bar_df))

    specs = [
        ("eval_reward_mean_mean", "eval_reward_mean_std", "Average reward", "Reward"),
        ("eval_resource_efficiency_mean", "eval_resource_efficiency_std", "Resource efficiency", "Efficiency"),
        ("eval_used_mean_mean", "eval_used_mean_std", "Processed transactions", "Transactions/round"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.65))
    for ax, (mean_col, std_col, title, ylabel) in zip(axes, specs):
        colors = [COLORS.get(v, "#444444") for v in bar_df["variant"]]
        ax.bar(
            x,
            bar_df[mean_col].to_numpy(dtype=float),
            yerr=bar_df[std_col].to_numpy(dtype=float),
            color=colors,
            edgecolor="#222222",
            linewidth=0.7,
            capsize=3,
            alpha=0.92,
        )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(bar_df["short_label"], rotation=0)
        _paper_axes(ax)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=COLORS.get(str(row["variant"]), "#444444"), edgecolor="#222222",
              label=f"{row['short_label']}: {row['label']}")
        for _, row in bar_df.iterrows()
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        columnspacing=1.2,
        handlelength=1.2,
    )
    fig.tight_layout(rect=(0.0, 0.15, 1.0, 1.0), w_pad=2.1)
    _save(fig, out_dir, "fig_54_boundary_reward_efficiency_throughput")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("backend_refactor_workspace/result/paper_results_20260517/05_summary_tables/boundary.csv"),
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("backend_refactor_workspace/result/paper_results_20260517/01_figures/boundary_tradeoff"),
    )
    args = parser.parse_args()

    _set_paper_style()
    df = _load_boundary(args.input)
    plot_tradeoff_scatter(df, args.out_dir)
    plot_boundary_bars(df, args.out_dir)
    print(f"[OK] figures -> {args.out_dir}")


if __name__ == "__main__":
    main()

