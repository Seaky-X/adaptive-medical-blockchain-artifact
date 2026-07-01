from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(r"<WORKSPACE>")
LOG_DIR = ROOT / "logs"
EXP_DIR = ROOT / "paper_experiment_outputs"

SEED_COLORS = {
    "0": "#2B5C8A",
    "1": "#B85C38",
    "42": "#3D7A57",
}
SCENE_COLORS = {
    "Real": "#2B5C8A",
    "Balanced": "#5F7F95",
    "SEC-heavy": "#B85C38",
    "URG-heavy": "#C78A2C",
    "NOR-heavy": "#3D7A57",
}


def fnum(value: Any) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else math.nan
    except Exception:
        return math.nan


def rolling(values: list[float], window: int) -> list[float]:
    buf: list[float] = []
    out: list[float] = []
    for value in values:
        buf.append(value)
        if len(buf) > window:
            buf.pop(0)
        finite = [x for x in buf if math.isfinite(x)]
        out.append(sum(finite) / len(finite) if finite else math.nan)
    return out


def read_episode(seed: str) -> dict[str, list[float]]:
    path = LOG_DIR / f"train_episode_metrics_paper_final_seed{seed}.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = [
        "episode",
        "episode_return",
        "episode_reward_mean",
        "target_match_rate",
        "eval_reward_mean",
        "eval_macro_match_rate",
        "eval_overdue_mean",
        "proposal_m_mean",
        "proposal_n_mean",
    ]
    return {col: [fnum(r.get(col)) for r in rows] for col in cols}


def seed_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("fisco_full_validation_seed"):
            return part.replace("fisco_full_validation_seed", "")
    return "unknown"


def read_fisco_results() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    scenes: list[dict[str, Any]] = []
    for path in sorted(EXP_DIR.glob("fisco_full_validation_seed*/fisco_contract_submit_*_final_test.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {})
        seed = seed_from_path(path)
        row = {
            "seed": seed,
            "reward": fnum(metrics.get("eval_reward_mean")),
            "match": fnum(metrics.get("eval_match_rate")),
            "macro": fnum(metrics.get("eval_macro_match_rate")),
            "m": fnum(metrics.get("eval_m_mean")),
            "n": fnum(metrics.get("eval_n_mean")),
            "overdue": fnum(metrics.get("eval_overdue_mean")),
            "submit": fnum(metrics.get("eval_chain_submit_success_rate")),
            "commit": fnum(metrics.get("eval_chain_observed_commit_rate")),
            "evidence": fnum(metrics.get("eval_chain_evidence_recorded_rate")),
            "prepare_votes": fnum(metrics.get("eval_chain_prepare_votes_mean")),
            "commit_votes": fnum(metrics.get("eval_chain_commit_votes_mean")),
            "S": fnum(metrics.get("eval_chain_real_S_mean")),
            "D": fnum(metrics.get("eval_chain_real_D_mean")),
            "E": fnum(metrics.get("eval_chain_real_E_mean")),
            "Phi": fnum(metrics.get("eval_chain_real_phi_mean")),
        }
        rows.append(row)
        for item in metrics.get("eval_scene_breakdown", []) or []:
            label = {
                "real": "Real",
                "balanced": "Balanced",
                "sec_heavy": "SEC-heavy",
                "urg_heavy": "URG-heavy",
                "nor_heavy": "NOR-heavy",
            }.get(str(item.get("scene")), str(item.get("scene")))
            scenes.append(
                {
                    "seed": seed,
                    "scene": label,
                    "match": fnum(item.get("target_match_rate")),
                    "macro": fnum(item.get("macro_match_rate")),
                    "m": fnum(item.get("m_mean")),
                    "n": fnum(item.get("n_mean")),
                    "overdue": fnum(item.get("overdue_mean")),
                    "Phi": fnum(item.get("chain_real_phi_mean")),
                }
            )
    return rows, scenes


def mean_std(rows: list[dict[str, Any]], group_key: str, value_key: str) -> tuple[list[str], list[float], list[float]]:
    groups = []
    for row in rows:
        group = str(row[group_key])
        if group not in groups:
            groups.append(group)
    means, stds = [], []
    for group in groups:
        vals = [fnum(row[value_key]) for row in rows if str(row[group_key]) == group]
        vals = [v for v in vals if math.isfinite(v)]
        means.append(mean(vals) if vals else math.nan)
        stds.append(stdev(vals) if len(vals) > 1 else 0.0)
    return groups, means, stds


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


def panel(ax, label: str) -> None:
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
        ha="left",
    )


def polish(ax, ylabel: str | None = None, xlabel: str | None = None) -> None:
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(True, axis="both", linestyle="--", linewidth=0.5, color="#D8D8D8", alpha=0.85)
    ax.tick_params(axis="both", which="both", direction="in", length=4, width=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.8)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_reward(out_dir: Path, seeds: list[str]) -> None:
    data = {seed: read_episode(seed) for seed in seeds}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.75))
    specs = [
        ("episode_return", "Episode return", "Return"),
        ("episode_reward_mean", "Mean reward per round", "Reward"),
    ]
    labels = ["(a)", "(b)"]
    for ax, (key, title, ylabel), label in zip(axes, specs, labels):
        for seed in seeds:
            x = data[seed]["episode"]
            raw = data[seed][key]
            smooth = rolling(raw, 15)
            ax.plot(x, raw, linewidth=0.55, alpha=0.18, color=SEED_COLORS.get(seed))
            ax.plot(x, smooth, linewidth=1.55, color=SEED_COLORS.get(seed), label=f"Seed {seed}")
        ax.set_title(title)
        polish(ax, ylabel=ylabel, xlabel="Episode")
        panel(ax, label)
    axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(1.12, 1.28))
    save(fig, out_dir, "fig_01_training_reward_volatility_polished")


def plot_training_policy(out_dir: Path, seeds: list[str]) -> None:
    data = {seed: read_episode(seed) for seed in seeds}
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True)
    specs = [
        ("target_match_rate", "Target-channel match", "Rate"),
        ("proposal_m_mean", "Committee size", r"$m_t$"),
        ("proposal_n_mean", "Block size", r"$n_t$"),
    ]
    labels = ["(a)", "(b)", "(c)"]
    for ax, (key, title, ylabel), label in zip(axes, specs, labels):
        for seed in seeds:
            x = data[seed]["episode"]
            raw = data[seed][key]
            smooth = rolling(raw, 15)
            ax.plot(x, raw, linewidth=0.45, alpha=0.12, color=SEED_COLORS.get(seed))
            ax.plot(x, smooth, linewidth=1.55, color=SEED_COLORS.get(seed), label=f"Seed {seed}")
        ax.set_title(title)
        polish(ax, ylabel=ylabel, xlabel="Episode")
        panel(ax, label)
        if key == "target_match_rate":
            ax.set_ylim(-0.02, 1.04)
    axes[0].legend(frameon=False, ncol=3, loc="upper right")
    save(fig, out_dir, "fig_02_training_policy_dynamics_polished")


def plot_validation_overall(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    seeds = [str(r["seed"]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    specs = [
        ("reward", "Reward", "Reward"),
        ("match", "Match rate", "Rate"),
        ("macro", "Macro match", "Rate"),
    ]
    for ax, (key, title, ylabel), label in zip(axes, specs, ["(a)", "(b)", "(c)"]):
        vals = [fnum(r[key]) for r in rows]
        ax.bar(seeds, vals, width=0.56, color=[SEED_COLORS.get(s) for s in seeds], edgecolor="#333333", linewidth=0.5)
        ax.set_title(title)
        polish(ax, ylabel=ylabel, xlabel="Seed")
        panel(ax, label)
        if "match" in key:
            ax.set_ylim(0, 1.05)
    save(fig, out_dir, "fig_03_test_overall_polished")


def plot_chain_closure(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    seeds = [str(r["seed"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    x = range(len(seeds))
    width = 0.23
    metrics = [("submit", "Submit"), ("commit", "Commit"), ("evidence", "Evidence")]
    colors = ["#2B5C8A", "#B85C38", "#3D7A57"]
    for i, (key, name) in enumerate(metrics):
        vals = [fnum(r[key]) for r in rows]
        axes[0].bar([v + (i - 1) * width for v in x], vals, width=width, color=colors[i], label=name)
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(seeds)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Closed-loop rates")
    polish(axes[0], ylabel="Rate", xlabel="Seed")
    axes[0].legend(frameon=False, ncol=3, loc="lower center")
    panel(axes[0], "(a)")

    m_vals = [fnum(r["m"]) for r in rows]
    prepare = [fnum(r["prepare_votes"]) for r in rows]
    commit = [fnum(r["commit_votes"]) for r in rows]
    axes[1].scatter(m_vals, prepare, s=42, color="#2B5C8A", label="Prepare votes")
    axes[1].scatter(m_vals, commit, s=42, marker="x", color="#B85C38", label="Commit votes")
    low, high = min(m_vals) - 0.25, max(m_vals) + 0.25
    axes[1].plot([low, high], [low, high], linestyle="--", linewidth=1.0, color="#555555", label=r"Votes = $m_t$")
    axes[1].set_title("Dynamic committee evidence")
    polish(axes[1], ylabel="Observed votes", xlabel=r"PPO $m_t$")
    axes[1].legend(frameon=False, loc="upper left")
    panel(axes[1], "(b)")
    save(fig, out_dir, "fig_04_test_chain_closure_polished")


def plot_scene_adaptation(out_dir: Path, scenes: list[dict[str, Any]]) -> None:
    scene_order = ["Real", "Balanced", "SEC-heavy", "URG-heavy", "NOR-heavy"]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0))
    specs = [
        ("match", "Channel matching", "Rate"),
        ("m", "Committee size", r"$m_t$"),
        ("n", "Block size", r"$n_t$"),
        ("Phi", "Real-chain utility", r"$\Phi$"),
    ]
    for ax, (key, title, ylabel), label in zip(axes.ravel(), specs, ["(a)", "(b)", "(c)", "(d)"]):
        groups, vals, errs = mean_std(scenes, "scene", key)
        order_vals = []
        order_errs = []
        for scene in scene_order:
            if scene in groups:
                idx = groups.index(scene)
                order_vals.append(vals[idx])
                order_errs.append(errs[idx])
            else:
                order_vals.append(math.nan)
                order_errs.append(0.0)
        ax.bar(
            scene_order,
            order_vals,
            yerr=order_errs,
            capsize=2.5,
            width=0.62,
            color=[SCENE_COLORS[s] for s in scene_order],
            edgecolor="#333333",
            linewidth=0.45,
        )
        ax.set_title(title)
        polish(ax, ylabel=ylabel)
        ax.tick_params(axis="x", rotation=24)
        panel(ax, label)
        if key == "match":
            ax.set_ylim(0, 1.05)
    save(fig, out_dir, "fig_05_test_scene_adaptation_polished")


def plot_sde_phi(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    metrics = [("S", "Security"), ("D", "Delay utility"), ("E", "Cost utility"), ("Phi", "Overall utility")]
    seeds = [str(r["seed"]) for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.45))
    for ax, (key, title), label in zip(axes, metrics, ["(a)", "(b)", "(c)", "(d)"]):
        vals = [fnum(r[key]) for r in rows]
        ax.bar(seeds, vals, width=0.58, color=[SEED_COLORS.get(s) for s in seeds], edgecolor="#333333", linewidth=0.45)
        ax.set_title(title)
        polish(ax, ylabel="Value", xlabel="Seed")
        panel(ax, label)
    save(fig, out_dir, "fig_06_test_real_chain_sde_phi_polished")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate polished English paper figures.")
    parser.add_argument("--output_dir", type=Path, default=EXP_DIR / "paper_figures_polished")
    parser.add_argument("--seeds", default="0,1,42")
    args = parser.parse_args()
    setup_style()
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    rows, scene_rows = read_fisco_results()
    rows = [r for r in rows if str(r["seed"]) in seeds]
    scene_rows = [r for r in scene_rows if str(r["seed"]) in seeds]
    rows.sort(key=lambda r: seeds.index(str(r["seed"])) if str(r["seed"]) in seeds else 999)
    plot_training_reward(args.output_dir, seeds)
    plot_training_policy(args.output_dir, seeds)
    plot_validation_overall(args.output_dir, rows)
    plot_chain_closure(args.output_dir, rows)
    plot_scene_adaptation(args.output_dir, scene_rows)
    plot_sde_phi(args.output_dir, rows)
    print(f"[POLISHED] output_dir={args.output_dir}")


if __name__ == "__main__":
    main()

