from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch


METHOD_LABELS = {
    "proposed_dynamic": "Proposed dynamic",
    "fixed_mn_policy_channel": "Fixed m/n",
    "max_pressure_fixed_mn": "Heuristic channel",
    "round_robin_fixed_mn": "Round robin",
    "no_vrf": "No VRF",
    "no_real_feedback_local": "No real-chain feedback",
}

SHORT_LABELS = {
    "proposed_dynamic": "Dyn",
    "fixed_mn_policy_channel": "Fixed",
    "max_pressure_fixed_mn": "Heur",
    "round_robin_fixed_mn": "RR",
    "no_vrf": "No-VRF",
    "no_real_feedback_local": "No-real",
}

COLORS = {
    # Muted academic palette: the proposed method keeps a warm yellow accent,
    # while baselines use low-saturation companion colors for print-friendly
    # contrast without looking like a presentation palette.
    "proposed_dynamic": "#d9b44a",
    "fixed_mn_policy_channel": "#6f8197",
    "max_pressure_fixed_mn": "#7f9a7a",
    "round_robin_fixed_mn": "#9a8778",
    "no_vrf": "#b06a63",
    "no_real_feedback_local": "#b9b2aa",
}

EDGES = {
    "proposed_dynamic": "#6f5520",
    "fixed_mn_policy_channel": "#465364",
    "max_pressure_fixed_mn": "#52664f",
    "round_robin_fixed_mn": "#63554a",
    "no_vrf": "#70433f",
    "no_real_feedback_local": "#736d68",
}

HATCHES = {
    "proposed_dynamic": "",
    "fixed_mn_policy_channel": "///",
    "max_pressure_fixed_mn": "\\\\\\",
    "round_robin_fixed_mn": "--",
    "no_vrf": "xx",
    "no_real_feedback_local": "..",
}

LINE_COLORS = {
    "prepare": "#d9b44a",
    "commit": "#6f8197",
    "certificate": "#7f9a7a",
}

LINE_EDGES = {
    "prepare": "#6f5520",
    "commit": "#465364",
    "certificate": "#52664f",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.2,
            "axes.linewidth": 1.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "hatch.linewidth": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _paper_axes(ax: plt.Axes) -> None:
    ax.tick_params(direction="in", length=4.5, width=0.9, top=True, right=True)
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.55, color="#D8D8D8", alpha=0.88)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _f(value: object) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else math.nan
    except Exception:
        return math.nan


def _read_summary(path: Path) -> pd.DataFrame:
    if not path or not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _extract(summary: pd.DataFrame, variant: str, label_variant: str | None = None, source: str = "") -> dict[str, object] | None:
    if summary.empty or "variant" not in summary.columns:
        return None
    subset = summary[summary["variant"].astype(str) == variant]
    if subset.empty:
        return None
    row = subset.iloc[0].to_dict()
    out = {
        "variant": label_variant or variant,
        "source": source,
        "n": int(_f(row.get("n", 0)) or 0),
    }
    keys = [
        "eval_reward_mean",
        "eval_match_rate",
        "eval_macro_match_rate",
        "eval_used_mean",
        "eval_overdue_mean",
        "eval_pool_after_max_mean",
        "eval_overdue_live_max_mean",
        "eval_resource_efficiency",
        "eval_cost_per_tx",
        "eval_chain_real_phi_mean",
        "eval_chain_real_S_mean",
        "eval_chain_real_D_mean",
        "eval_chain_real_E_mean",
        "eval_chain_submit_success_rate",
        "eval_chain_observed_commit_rate",
        "eval_chain_evidence_recorded_rate",
        "eval_chain_dynamic_bft_agent_rate",
        "eval_chain_rpc_error_count",
        "eval_chain_prepare_votes_mean",
        "eval_chain_commit_votes_mean",
        "eval_chain_certificate_signer_mean",
    ]
    for key in keys:
        out[key] = _f(row.get(f"{key}_mean"))
        out[f"{key}_std"] = _f(row.get(f"{key}_std"))
    return out


def build_ablation_rows(args: argparse.Namespace) -> pd.DataFrame:
    core = _read_summary(Path(args.core_summary)) if args.core_summary else pd.DataFrame()
    no_vrf = _read_summary(Path(args.no_vrf_summary)) if args.no_vrf_summary else pd.DataFrame()
    no_real = _read_summary(Path(args.no_real_feedback_summary)) if args.no_real_feedback_summary else pd.DataFrame()

    rows: list[dict[str, object]] = []
    for variant in ("proposed_dynamic", "fixed_mn_policy_channel", "max_pressure_fixed_mn"):
        item = _extract(core, variant, source="core")
        if item:
            rows.append(item)
    item = _extract(no_vrf, "proposed_dynamic", label_variant="no_vrf", source="no_vrf")
    if item:
        rows.append(item)
    item = _extract(no_real, "no_real_feedback_local", source="no_real_feedback")
    if item:
        rows.append(item)
    return pd.DataFrame(rows)


def _bar(ax: plt.Axes, df: pd.DataFrame, value: str, title: str, ylabel: str) -> None:
    labels = [SHORT_LABELS.get(v, v) for v in df["variant"]]
    y = df[value].astype(float).to_numpy()
    err_col = f"{value}_std"
    yerr = df[err_col].astype(float).to_numpy() if err_col in df.columns else None
    bars = ax.bar(
        labels,
        y,
        yerr=yerr,
        capsize=3,
        color=[COLORS.get(v, "#eeeeee") for v in df["variant"]],
        edgecolor=[EDGES.get(v, "#555555") for v in df["variant"]],
        linewidth=0.85,
        alpha=0.96,
        error_kw={"elinewidth": 0.75, "ecolor": "#555555", "capthick": 0.75},
    )
    for bar, variant in zip(bars, df["variant"]):
        hatch = HATCHES.get(str(variant), "")
        if hatch:
            bar.set_hatch(hatch)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    _paper_axes(ax)


def plot_main_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65))
    _bar(axes[0], df, "eval_reward_mean", "Average reward", "Reward")
    _bar(axes[1], df, "eval_chain_real_phi_mean", "Real-chain utility", r"$\Phi$")
    _bar(axes[2], df, "eval_resource_efficiency", "Resource efficiency", "Efficiency")
    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig_54_ablation_reward_phi_efficiency")


def plot_system_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65))
    _bar(axes[0], df, "eval_used_mean", "Processed transactions", "Transactions/round")
    _bar(axes[1], df, "eval_overdue_live_max_mean", "Maximum overdue pressure", "Overdue")
    _bar(axes[2], df, "eval_chain_observed_commit_rate", "Observed commit rate", "Rate")
    axes[2].set_ylim(0.0, 1.08)
    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig_54_ablation_used_overdue_commit")


def plot_vote_binding(df: pd.DataFrame, out_dir: Path) -> None:
    subset = df[df["eval_chain_prepare_votes_mean"].notna()].copy()
    if subset.empty:
        return
    labels = [SHORT_LABELS.get(v, v) for v in subset["variant"]]
    x = range(len(subset))
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(
        x,
        subset["eval_chain_prepare_votes_mean"].astype(float),
        marker="o",
        color=LINE_COLORS["prepare"],
        markeredgecolor=LINE_EDGES["prepare"],
        markeredgewidth=0.8,
        linewidth=1.8,
        label="Prepare votes",
    )
    ax.plot(
        x,
        subset["eval_chain_commit_votes_mean"].astype(float),
        marker="s",
        color=LINE_COLORS["commit"],
        markeredgecolor=LINE_EDGES["commit"],
        markeredgewidth=0.8,
        linewidth=1.8,
        linestyle="--",
        label="Commit votes",
    )
    ax.plot(
        x,
        subset["eval_chain_certificate_signer_mean"].astype(float),
        marker="^",
        color=LINE_COLORS["certificate"],
        markeredgecolor=LINE_EDGES["certificate"],
        markeredgewidth=0.8,
        linewidth=1.8,
        linestyle="-.",
        label="Certificate signers",
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_title(r"Observed certificate size under $m_t$")
    ax.set_ylabel("Observed count")
    _paper_axes(ax)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    _save(fig, out_dir, "fig_54_ablation_vote_certificate_binding")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper 5.4 ablation tables and figures.")
    parser.add_argument("--core_summary", default="")
    parser.add_argument("--no_vrf_summary", default="")
    parser.add_argument("--no_real_feedback_summary", default="")
    parser.add_argument(
        "--out_dir",
        default=r"<WORKSPACE>\result\paper_results_20260517\01_figures\ablation_5_4",
    )
    args = parser.parse_args()

    _style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = build_ablation_rows(args)
    if df.empty:
        raise SystemExit("No ablation rows were loaded. Check summary CSV paths.")
    df["method"] = df["variant"].map(METHOD_LABELS).fillna(df["variant"])
    df["short"] = df["variant"].map(SHORT_LABELS).fillna(df["variant"])
    df.to_csv(out_dir / "paper_5_4_ablation_summary.csv", index=False, encoding="utf-8-sig")
    plot_main_ablation(df, out_dir)
    plot_system_ablation(df, out_dir)
    plot_vote_binding(df, out_dir)
    legend_handles = [
        Patch(facecolor=COLORS[v], edgecolor=EDGES[v], hatch=HATCHES[v], label=SHORT_LABELS[v])
        for v in df["variant"]
        if v in COLORS
    ]
    if legend_handles:
        fig = plt.figure(figsize=(6.4, 0.55))
        fig.legend(handles=legend_handles, ncol=len(legend_handles), frameon=False, loc="center")
        _save(fig, out_dir, "fig_54_ablation_palette_legend")
    print(f"[OK] 5.4 ablation outputs -> {out_dir}")


if __name__ == "__main__":
    main()

