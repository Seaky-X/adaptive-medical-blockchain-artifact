from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


DEFAULT_INPUT = (
    r"<WORKSPACE>\result"
    r"\paper_results_20260517\01_figures\ablation_5_4_unified_after_pbft_recover"
    r"\paper_5_4_ablation_summary.csv"
)

DEFAULT_OUTPUT_DIR = (
    r"<WORKSPACE>\result"
    r"\paper_results_20260517\01_figures\ablation_5_4_tradeoff_dual_axis_final"
)

METHOD_ORDER = [
    "proposed_dynamic",
    "fixed_mn_policy_channel",
    "max_pressure_fixed_mn",
    "no_vrf",
    "no_real_feedback_local",
]

SHORT_LABELS = {
    "proposed_dynamic": "Dyn",
    "fixed_mn_policy_channel": "Fixed",
    "max_pressure_fixed_mn": "Heur",
    "no_vrf": "No-VRF",
    "no_real_feedback_local": "No-real",
}

COLORS = {
    "proposed_dynamic": "#d9b44a",
    "fixed_mn_policy_channel": "#6f8197",
    "max_pressure_fixed_mn": "#7f9a7a",
    "no_vrf": "#b06a63",
    "no_real_feedback_local": "#b9b2aa",
}

EDGES = {
    "proposed_dynamic": "#6f5520",
    "fixed_mn_policy_channel": "#465364",
    "max_pressure_fixed_mn": "#52664f",
    "no_vrf": "#70433f",
    "no_real_feedback_local": "#736d68",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.linewidth": 1.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["variant"].isin(METHOD_ORDER)].copy()
    if df.empty:
        raise SystemExit(f"No expected variants found in {path}")
    df["method_rank"] = df["variant"].map({name: idx for idx, name in enumerate(METHOD_ORDER)})
    df = df.sort_values("eval_used_mean", ascending=False).reset_index(drop=True)
    return df


def plot_tradeoff(df: pd.DataFrame, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(df))
    labels = [SHORT_LABELS.get(v, str(v)) for v in df["variant"]]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
    bars = ax1.bar(
        x,
        df["eval_used_mean"],
        width=0.58,
        color=[COLORS.get(v, "#b9b2aa") for v in df["variant"]],
        edgecolor=[EDGES.get(v, "#736d68") for v in df["variant"]],
        linewidth=0.85,
        alpha=0.94,
        label="Processed transactions",
        zorder=2,
    )
    for bar, variant in zip(bars, df["variant"]):
        if variant == "proposed_dynamic":
            bar.set_hatch("///")

    ax1.set_title("Throughput and resource-efficiency trade-off", pad=12)
    ax1.set_xlabel("Method")
    ax1.set_ylabel("Processed transactions per round")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(True, which="major", axis="both", linestyle="--", linewidth=0.55, color="#D8D8D8", alpha=0.88)
    ax1.set_axisbelow(True)
    ax1.tick_params(direction="in", length=4.5, width=0.9, top=True, right=False)
    ax1.spines["top"].set_visible(True)
    ax1.spines["right"].set_visible(False)
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=5))
    used_max = float(df["eval_used_mean"].max())
    ax1.set_ylim(0, used_max * 1.18)

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        df["eval_resource_efficiency"],
        color="#4d4d4d",
        marker="o",
        markersize=5.2,
        markerfacecolor="white",
        markeredgecolor="#4d4d4d",
        linewidth=1.9,
        label="Resource efficiency",
        zorder=4,
    )
    ax2.set_ylabel("Resource efficiency")
    ax2.tick_params(direction="in", length=4.5, width=0.9, top=True, right=True)
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5))
    eff_min = float(df["eval_resource_efficiency"].min())
    eff_max = float(df["eval_resource_efficiency"].max())
    eff_pad = max((eff_max - eff_min) * 0.30, 0.004)
    ax2.set_ylim(eff_min - eff_pad, eff_max + eff_pad)

    for i, row in df.iterrows():
        ax2.annotate(
            f"{row['eval_resource_efficiency']:.3f}",
            (i, row["eval_resource_efficiency"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.2,
            color="#4d4d4d",
        )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot paper 5.4 throughput-resource efficiency trade-off.")
    parser.add_argument("--input_csv", default=DEFAULT_INPUT)
    parser.add_argument("--out_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stem", default="fig_54_tradeoff_dual_axis_final")
    args = parser.parse_args()

    setup_style()
    df = load_data(Path(args.input_csv))
    plot_tradeoff(df, Path(args.out_dir), args.stem)
    print(f"[OK] trade-off figure -> {Path(args.out_dir)}")


if __name__ == "__main__":
    main()

