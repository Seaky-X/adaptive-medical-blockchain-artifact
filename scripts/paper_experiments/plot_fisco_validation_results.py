from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(r"<WORKSPACE>")
DEFAULT_INPUT_ROOT = DEFAULT_ROOT / "paper_experiment_outputs"
DEFAULT_OUTPUT_ROOT = DEFAULT_ROOT / "paper_experiment_outputs"

COLORS = {
    "0": "#2F6F4E",
    "1": "#C77700",
    "42": "#1F5A93",
    "Proposed": "#2F6F4E",
    "Fixed m,n": "#A65E2E",
    "Max pressure": "#1F5A93",
    "Round robin": "#7B5EA7",
}

OVERALL_KEYS = [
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
    "eval_chain_live_rate",
    "eval_chain_submit_success_rate",
    "eval_chain_observed_commit_rate",
    "eval_chain_evidence_recorded_rate",
    "eval_chain_dynamic_bft_agent_rate",
    "eval_chain_prepare_votes_mean",
    "eval_chain_commit_votes_mean",
    "eval_chain_certificate_signer_mean",
    "eval_chain_real_S_mean",
    "eval_chain_real_D_mean",
    "eval_chain_real_E_mean",
    "eval_chain_real_phi_mean",
]

SCENE_KEYS = [
    "reward_mean",
    "target_match_rate",
    "macro_match_rate",
    "m_mean",
    "n_mean",
    "used_mean",
    "overdue_mean",
    "chain_real_S_mean",
    "chain_real_D_mean",
    "chain_real_E_mean",
    "chain_real_phi_mean",
]


def _float(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _seed_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("fisco_full_validation_seed"):
            return part.replace("fisco_full_validation_seed", "")
    name = path.name
    for token in name.replace(".", "_").split("_"):
        if token.startswith("seed") and token[4:].isdigit():
            return token[4:]
    return "unknown"


def _read_result(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", {})
    seed = _seed_from_path(path)
    row: dict[str, Any] = {
        "seed": seed,
        "path": str(path),
        "checkpoint_path": payload.get("checkpoint_path", ""),
        "backend": payload.get("chain", {}).get("backend", ""),
        "run_id": payload.get("chain", {}).get("run_id", ""),
    }
    for key in OVERALL_KEYS:
        row[key] = _float(metrics.get(key))

    scene_rows: list[dict[str, Any]] = []
    for item in metrics.get("eval_scene_breakdown", []) or []:
        srow: dict[str, Any] = {"seed": seed, "scene": item.get("scene", "")}
        for key in SCENE_KEYS:
            srow[key] = _float(item.get(key))
        scene_rows.append(srow)
    return row, scene_rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in OVERALL_KEYS:
        vals = [_float(row.get(key)) for row in rows]
        vals = [v for v in vals if math.isfinite(v)]
        if not vals:
            continue
        out.append(
            {
                "metric": key,
                "mean": mean(vals),
                "std": stdev(vals) if len(vals) > 1 else 0.0,
                "n": len(vals),
            }
        )
    return out


def _summarize_scene(scene_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scenes = sorted({str(row.get("scene", "")) for row in scene_rows})
    out: list[dict[str, Any]] = []
    for scene in scenes:
        subset = [row for row in scene_rows if str(row.get("scene", "")) == scene]
        for key in SCENE_KEYS:
            vals = [_float(row.get(key)) for row in subset]
            vals = [v for v in vals if math.isfinite(v)]
            if not vals:
                continue
            out.append(
                {
                    "scene": scene,
                    "metric": key,
                    "mean": mean(vals),
                    "std": stdev(vals) if len(vals) > 1 else 0.0,
                    "n": len(vals),
                }
            )
    return out


def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, axis="both", color="#D7D2C8", alpha=0.6, linestyle="--", linewidth=0.8)
    ax.tick_params(axis="both", which="both", direction="in", length=4, width=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_seed_overall(rows: list[dict[str, Any]], out_dir: Path) -> None:
    metrics = [
        ("eval_reward_mean", "Reward"),
        ("eval_match_rate", "Match"),
        ("eval_macro_match_rate", "Macro Match"),
        ("eval_overdue_mean", "Overdue"),
        ("eval_m_mean", "m mean"),
        ("eval_n_mean", "n mean"),
    ]
    seeds = [str(row["seed"]) for row in rows]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        vals = [_float(row.get(key)) for row in rows]
        ax.bar(seeds, vals, color=[COLORS.get(seed, "#666") for seed in seeds], alpha=0.88)
        _style(ax, title)
        for idx, val in enumerate(vals):
            if math.isfinite(val):
                ax.text(idx, val, f"{val:.3g}", ha="center", va="bottom", fontsize=8)
    _save(fig, out_dir, "fig_fisco_seed_overall")


def _plot_chain_closure(rows: list[dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    seeds = [str(row["seed"]) for row in rows]
    width = 0.22
    x = list(range(len(rows)))
    closure_specs = [
        ("eval_chain_submit_success_rate", "submit"),
        ("eval_chain_observed_commit_rate", "commit"),
        ("eval_chain_evidence_recorded_rate", "evidence"),
    ]
    for offset, (key, label) in zip([-width, 0, width], closure_specs):
        vals = [_float(row.get(key)) for row in rows]
        axes[0].bar([i + offset for i in x], vals, width=width, label=label)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seeds)
    axes[0].set_ylim(0, 1.08)
    _style(axes[0], "FISCO Closed-loop Rates", "Rate")
    axes[0].legend(frameon=False, ncol=3, fontsize=8)

    axes[1].scatter([_float(row.get("eval_m_mean")) for row in rows], [_float(row.get("eval_chain_prepare_votes_mean")) for row in rows], s=70, label="prepare")
    axes[1].scatter([_float(row.get("eval_m_mean")) for row in rows], [_float(row.get("eval_chain_commit_votes_mean")) for row in rows], s=42, marker="x", label="commit")
    low = min(_float(row.get("eval_m_mean")) for row in rows) - 0.3
    high = max(_float(row.get("eval_m_mean")) for row in rows) + 0.3
    axes[1].plot([low, high], [low, high], color="#555", linewidth=1, linestyle="--", label="votes = m")
    axes[1].set_xlabel("PPO m_mean")
    axes[1].set_ylabel("Observed votes mean")
    _style(axes[1], "m_t Controls BFT Certificate Size")
    axes[1].legend(frameon=False, fontsize=8)
    _save(fig, out_dir, "fig_fisco_chain_closure")


def _plot_real_metrics(rows: list[dict[str, Any]], out_dir: Path) -> None:
    metrics = [
        ("eval_chain_real_S_mean", "Security S"),
        ("eval_chain_real_D_mean", "Delay utility D"),
        ("eval_chain_real_E_mean", "Cost utility E"),
        ("eval_chain_real_phi_mean", "Utility Phi"),
    ]
    seeds = [str(row["seed"]) for row in rows]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8))
    for ax, (key, title) in zip(axes, metrics):
        vals = [_float(row.get(key)) for row in rows]
        ax.bar(seeds, vals, color=[COLORS.get(seed, "#666") for seed in seeds], alpha=0.88)
        _style(ax, title)
        for idx, val in enumerate(vals):
            if math.isfinite(val):
                ax.text(idx, val, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    _save(fig, out_dir, "fig_fisco_real_sde_phi")


def _scene_mean_map(scene_summary: list[dict[str, Any]], metric: str) -> dict[str, tuple[float, float]]:
    out = {}
    for row in scene_summary:
        if row["metric"] == metric:
            out[str(row["scene"])] = (_float(row["mean"]), _float(row["std"]))
    return out


def _plot_scene_breakdown(scene_summary: list[dict[str, Any]], out_dir: Path) -> None:
    scenes = ["real", "balanced", "sec_heavy", "urg_heavy", "nor_heavy"]
    labels = ["Real", "Balanced", "SEC", "URG", "NOR"]
    specs = [
        ("target_match_rate", "Target Match", "Rate"),
        ("m_mean", "Committee Size m_t", "m mean"),
        ("n_mean", "Block Size n_t", "n mean"),
        ("chain_real_phi_mean", "Real-chain Phi", "Phi"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    for ax, (metric, title, ylabel) in zip(axes.ravel(), specs):
        data = _scene_mean_map(scene_summary, metric)
        vals = [data.get(scene, (math.nan, math.nan))[0] for scene in scenes]
        errs = [data.get(scene, (math.nan, math.nan))[1] for scene in scenes]
        ax.bar(labels, vals, yerr=errs, capsize=3, color="#2F6F4E", alpha=0.86)
        _style(ax, title, ylabel)
        ax.tick_params(axis="x", rotation=20)
    _save(fig, out_dir, "fig_fisco_scene_breakdown")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and plot FISCO full-validation final-test results.")
    parser.add_argument("--input_root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--pattern", default="fisco_full_validation_seed*/fisco_contract_submit_*_final_test.json")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / f"fisco_validation_analysis_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.input_root.glob(args.pattern), key=lambda p: _seed_from_path(p))
    if not paths:
        raise SystemExit(f"No final-test JSON files found under {args.input_root} with pattern {args.pattern}")

    rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    for path in paths:
        row, scenes = _read_result(path)
        rows.append(row)
        scene_rows.extend(scenes)

    summary = _summarize(rows)
    scene_summary = _summarize_scene(scene_rows)

    _write_csv(out_dir / "fisco_overall_by_seed.csv", rows, ["seed", "path", "checkpoint_path", "backend", "run_id"] + OVERALL_KEYS)
    _write_csv(out_dir / "fisco_overall_summary.csv", summary, ["metric", "mean", "std", "n"])
    _write_csv(out_dir / "fisco_scene_by_seed.csv", scene_rows, ["seed", "scene"] + SCENE_KEYS)
    _write_csv(out_dir / "fisco_scene_summary.csv", scene_summary, ["scene", "metric", "mean", "std", "n"])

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
    _plot_seed_overall(rows, out_dir)
    _plot_chain_closure(rows, out_dir)
    _plot_real_metrics(rows, out_dir)
    _plot_scene_breakdown(scene_summary, out_dir)

    print(f"[FISCO-PLOT] output_dir={out_dir}")
    print(f"[FISCO-PLOT] files={len(paths)}")


if __name__ == "__main__":
    main()

