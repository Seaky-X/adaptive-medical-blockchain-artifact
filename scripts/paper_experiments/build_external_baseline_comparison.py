#!/usr/bin/env python3
"""Build paper-ready comparison tables for external paper-style baselines.

This script intentionally keeps the proposed method and external reproductions
separate at source level, then writes normalized CSV tables for paper drafting.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value in ("", None):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _stat(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return mean(values), stdev(values)


def _fmt(value: float) -> str:
    return f"{value:.6f}"


def _load_proposed(summary_csv: Path) -> dict[str, object]:
    rows = _read_csv(summary_csv)
    proposed = next((r for r in rows if r.get("variant") == "proposed_dynamic"), None)
    if proposed is None:
        raise RuntimeError(f"proposed_dynamic row not found: {summary_csv}")

    m_mean = _float(proposed, "eval_m_mean_mean")
    n_mean = _float(proposed, "eval_n_mean_mean")
    used_mean = _float(proposed, "eval_used_mean_mean")
    resource_eff = used_mean / max(m_mean * n_mean, 1e-9)

    return {
        "method": "Proposed PPO-Dyn",
        "version": "fisco_ablation_core_seed0_full/proposed_dynamic",
        "comparison_role": "main_method",
        "n": proposed.get("n", ""),
        "reward_mean": _fmt(_float(proposed, "eval_reward_mean_mean")),
        "reward_std": _fmt(_float(proposed, "eval_reward_mean_std")),
        "match_mean": _fmt(_float(proposed, "eval_match_rate_mean")),
        "match_std": _fmt(_float(proposed, "eval_match_rate_std")),
        "macro_mean": _fmt(_float(proposed, "eval_macro_match_rate_mean")),
        "macro_std": _fmt(_float(proposed, "eval_macro_match_rate_std")),
        "m_mean": _fmt(m_mean),
        "m_std": _fmt(_float(proposed, "eval_m_mean_std")),
        "n_mean": _fmt(n_mean),
        "n_std": _fmt(_float(proposed, "eval_n_mean_std")),
        "used_mean": _fmt(used_mean),
        "used_std": _fmt(_float(proposed, "eval_used_mean_std")),
        "overdue_mean": _fmt(_float(proposed, "eval_overdue_mean_mean")),
        "overdue_std": _fmt(_float(proposed, "eval_overdue_mean_std")),
        "resource_eff": _fmt(resource_eff),
        "service_fairness": _fmt(_float(proposed, "eval_service_fairness_jain_mean")),
        "chain_submit_success": _fmt(_float(proposed, "eval_chain_submit_success_rate_mean")),
        "chain_observed_commit": _fmt(_float(proposed, "eval_chain_observed_commit_rate_mean")),
        "chain_rpc_errors": _fmt(_float(proposed, "eval_chain_rpc_error_count_mean")),
        "chain_real_phi": _fmt(_float(proposed, "eval_chain_real_phi_mean_mean")),
        "notes": "PPO jointly outputs ch_t,m_t,n_t; real FISCO/dynamic-BFT closed loop enabled.",
    }


def _aggregate_external(by_seed_csv: Path, mode_label: str) -> list[dict[str, object]]:
    rows = _read_csv(by_seed_csv)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    out: list[dict[str, object]] = []
    for method, group_rows in sorted(grouped.items()):
        method_name = {
            "medge_chain_style_calibrated": "MEdge-Chain-style",
            "mc_dsc_style_calibrated": "MC-DSC-style",
            "medge_chain_style_strict": "MEdge-Chain-style strict",
            "mc_dsc_style_strict": "MC-DSC-style strict",
        }.get(method, method)

        def values(key: str) -> list[float]:
            return [_float(r, key) for r in group_rows if r.get(key, "") != ""]

        reward_mean, reward_std = _stat(values("reward"))
        match_mean, match_std = _stat(values("match"))
        macro_mean, macro_std = _stat(values("macro"))
        m_mean, m_std = _stat(values("m_mean"))
        n_mean, n_std = _stat(values("n_mean"))
        used_mean, used_std = _stat(values("used"))
        overdue_mean, overdue_std = _stat(values("overdue_mean"))
        resource_eff_mean, _ = _stat(values("resource_eff"))
        fairness_mean, _ = _stat(values("service_fairness"))
        phi_mean, _ = _stat(values("phi"))

        out.append(
            {
                "method": method_name,
                "version": f"baseline_formula_{mode_label}_full/{method}",
                "comparison_role": "external_formula_baseline",
                "n": len(group_rows),
                "reward_mean": _fmt(reward_mean),
                "reward_std": _fmt(reward_std),
                "match_mean": _fmt(match_mean),
                "match_std": _fmt(match_std),
                "macro_mean": _fmt(macro_mean),
                "macro_std": _fmt(macro_std),
                "m_mean": _fmt(m_mean),
                "m_std": _fmt(m_std),
                "n_mean": _fmt(n_mean),
                "n_std": _fmt(n_std),
                "used_mean": _fmt(used_mean),
                "used_std": _fmt(used_std),
                "overdue_mean": _fmt(overdue_mean),
                "overdue_std": _fmt(overdue_std),
                "resource_eff": _fmt(resource_eff_mean),
                "service_fairness": _fmt(fairness_mean),
                "chain_submit_success": "",
                "chain_observed_commit": "",
                "chain_rpc_errors": "",
                "chain_real_phi": _fmt(phi_mean),
                "notes": "Formula reproduction baseline; calibrated mode is the main fair comparison.",
            }
        )
    return out


def _external_scene_table(summary_csv: Path) -> list[dict[str, object]]:
    rows = _read_csv(summary_csv)
    out: list[dict[str, object]] = []
    for row in rows:
        method = row.get("method", "")
        out.append(
            {
                "method": {
                    "medge_chain_style_calibrated": "MEdge-Chain-style",
                    "mc_dsc_style_calibrated": "MC-DSC-style",
                }.get(method, method),
                "scene": row.get("scene", ""),
                "reward_mean": row.get("reward_mean", ""),
                "match_mean": row.get("match_mean", ""),
                "macro_mean": row.get("macro_mean", row.get("macro_match_mean", "")),
                "m_mean": row.get("m_mean_mean", row.get("m_mean", "")),
                "n_mean": row.get("n_mean_mean", row.get("n_mean", "")),
                "used_mean": row.get("used_mean", row.get("used", "")),
                "overdue_mean": row.get("overdue_mean_mean", row.get("overdue_mean", "")),
                "resource_eff": row.get("resource_eff_mean", row.get("resource_eff", "")),
                "phi": row.get("phi_mean", row.get("phi", "")),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--proposed_summary",
        type=Path,
        default=Path(
            r"<WORKSPACE>\paper_experiment_outputs"
            r"\fisco_ablation_core_seed0_full\ablation_summary.csv"
        ),
    )
    parser.add_argument(
        "--baseline_dir",
        type=Path,
        default=Path(r"<PROJECT_ROOT>\paper_outputs\baseline_formula_calibrated_full"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(r"<PROJECT_ROOT>\paper_outputs\external_baseline_comparison"),
    )
    parser.add_argument("--mode_label", default="calibrated")
    args = parser.parse_args()

    overall_rows = [_load_proposed(args.proposed_summary)]
    overall_rows.extend(_aggregate_external(args.baseline_dir / "by_seed.csv", args.mode_label))

    fields = [
        "method",
        "version",
        "comparison_role",
        "n",
        "reward_mean",
        "reward_std",
        "match_mean",
        "match_std",
        "macro_mean",
        "macro_std",
        "m_mean",
        "m_std",
        "n_mean",
        "n_std",
        "used_mean",
        "used_std",
        "overdue_mean",
        "overdue_std",
        "resource_eff",
        "service_fairness",
        "chain_submit_success",
        "chain_observed_commit",
        "chain_rpc_errors",
        "chain_real_phi",
        "notes",
    ]
    _write_csv(args.output_dir / "external_baseline_overall_comparison.csv", overall_rows, fields)

    scene_rows = _external_scene_table(args.baseline_dir / "summary.csv")
    _write_csv(
        args.output_dir / "external_baseline_scene_comparison.csv",
        scene_rows,
        [
            "method",
            "scene",
            "reward_mean",
            "match_mean",
            "macro_mean",
            "m_mean",
            "n_mean",
            "used_mean",
            "overdue_mean",
            "resource_eff",
            "phi",
        ],
    )

    print(f"[OK] output={args.output_dir}")
    print(f"[OK] overall={args.output_dir / 'external_baseline_overall_comparison.csv'}")
    print(f"[OK] scene={args.output_dir / 'external_baseline_scene_comparison.csv'}")


if __name__ == "__main__":
    main()

