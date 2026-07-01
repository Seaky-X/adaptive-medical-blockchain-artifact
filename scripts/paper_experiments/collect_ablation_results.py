from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any


METRICS = [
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
    "eval_incoming_sec_share",
    "eval_incoming_urg_share",
    "eval_incoming_nor_share",
    "eval_served_sec_share",
    "eval_served_urg_share",
    "eval_served_nor_share",
    "eval_service_rate_sec",
    "eval_service_rate_urg",
    "eval_service_rate_nor",
    "eval_service_fairness_jain",
    "eval_served_share_fairness_jain",
    "eval_selection_demand_gap_l1",
    "eval_served_demand_gap_l1",
    "eval_pool_after_sec_mean",
    "eval_pool_after_urg_mean",
    "eval_pool_after_nor_mean",
    "eval_pool_after_max_mean",
    "eval_overdue_live_sec_mean",
    "eval_overdue_live_urg_mean",
    "eval_overdue_live_nor_mean",
    "eval_overdue_live_max_mean",
    "eval_overdue_frac_sec_mean",
    "eval_overdue_frac_urg_mean",
    "eval_overdue_frac_nor_mean",
    "eval_overdue_frac_max_mean",
    "eval_chain_submit_success_rate",
    "eval_chain_observed_commit_rate",
    "eval_chain_rpc_error_count",
    "eval_chain_evidence_recorded_rate",
    "eval_chain_dynamic_bft_agent_rate",
    "eval_chain_prepare_votes_mean",
    "eval_chain_commit_votes_mean",
    "eval_chain_certificate_signer_mean",
    "eval_chain_real_S_mean",
    "eval_chain_real_D_mean",
    "eval_chain_real_E_mean",
    "eval_chain_real_t_cons_mean",
    "eval_chain_real_e_cons_mean",
    "eval_chain_real_phi_mean",
    "eval_reward_system_penalty_mean",
    "eval_clip_pen_mean",
    "eval_goal_overshoot_pen_mean",
    "eval_n_overalloc_pen_mean",
    "eval_n_overalloc_excess_mean",
    "eval_selected_n_utilization_mean",
    "eval_resource_penalty_scale",
    "eval_resource_score_weight",
    "eval_block_utilization",
    "eval_used_per_committee",
    "eval_resource_efficiency",
    "eval_matched_used_per_committee",
    "eval_macro_matched_used_per_committee",
    "eval_delay_per_tx",
    "eval_cost_per_tx",
    "eval_effective_phi_per_resource",
    "eval_resource_score_index",
    "eval_resource_aware_reward_mean",
]


def fnum(value: Any) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else math.nan
    except Exception:
        return math.nan


def parse_seed(path: Path, metrics: dict[str, Any]) -> str:
    # Prefer the runner's output tag when available in the filename.
    for token in path.stem.replace(".", "_").split("_"):
        if token.startswith("seed") and token[4:].isdigit():
            return token[4:]
    value = metrics.get("seed", "")
    return str(value) if value != "" else "unknown"


def load_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", payload)
    if not isinstance(metrics, dict):
        return payload, {}
    return payload, metrics


def collect_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*final_test.json")):
        payload, metrics = load_json(path)
        if not metrics:
            continue
        variant = path.parent.name
        row: dict[str, Any] = {
            "variant": variant,
            "seed": parse_seed(path, metrics),
            "file": str(path),
            "checkpoint_path": payload.get("checkpoint_path", ""),
            "backend": payload.get("chain", {}).get("backend", ""),
            "action_override_channel_mode": str(metrics.get("eval_action_override_channel_mode", "")),
            "action_override_mn_mode": str(metrics.get("eval_action_override_mn_mode", "")),
        }
        for key in METRICS:
            row[key] = fnum(metrics.get(key))
        _add_derived_efficiency(row, prefix="eval_")
        rows.append(row)
    return rows


def _add_derived_efficiency(row: dict[str, Any], prefix: str = "eval_") -> None:
    used = fnum(row.get(f"{prefix}used_mean"))
    m_mean = fnum(row.get(f"{prefix}m_mean"))
    n_mean = fnum(row.get(f"{prefix}n_mean"))
    match = fnum(row.get(f"{prefix}match_rate"))
    macro = fnum(row.get(f"{prefix}macro_match_rate"))
    t_cons = fnum(row.get(f"{prefix}chain_real_t_cons_mean"))
    e_cons = fnum(row.get(f"{prefix}chain_real_e_cons_mean"))
    phi = fnum(row.get(f"{prefix}chain_real_phi_mean"))

    if not math.isfinite(used):
        used = 0.0
    if not math.isfinite(m_mean) or m_mean <= 1e-12:
        m_mean = math.nan
    if not math.isfinite(n_mean) or n_mean <= 1e-12:
        n_mean = math.nan
    if not math.isfinite(match):
        match = 0.0
    if not math.isfinite(macro):
        macro = 0.0
    if not math.isfinite(t_cons):
        t_cons = 0.0
    if not math.isfinite(e_cons):
        e_cons = 0.0
    if not math.isfinite(phi):
        phi = 0.0

    resource = m_mean * n_mean if math.isfinite(m_mean) and math.isfinite(n_mean) else math.nan
    row[f"{prefix}block_utilization"] = used / n_mean if math.isfinite(n_mean) else math.nan
    row[f"{prefix}used_per_committee"] = used / m_mean if math.isfinite(m_mean) else math.nan
    row[f"{prefix}resource_efficiency"] = used / resource if math.isfinite(resource) and resource > 1e-12 else math.nan
    row[f"{prefix}matched_used_per_committee"] = used * match / m_mean if math.isfinite(m_mean) else math.nan
    row[f"{prefix}macro_matched_used_per_committee"] = used * macro / m_mean if math.isfinite(m_mean) else math.nan
    row[f"{prefix}delay_per_tx"] = t_cons / max(1e-12, used)
    row[f"{prefix}cost_per_tx"] = e_cons / max(1e-12, used)
    row[f"{prefix}effective_phi_per_resource"] = (
        phi * match / resource if math.isfinite(resource) and resource > 1e-12 else math.nan
    )
    util = fnum(row.get(f"{prefix}selected_n_utilization_mean"))
    if not math.isfinite(util):
        util = row[f"{prefix}block_utilization"] if math.isfinite(row[f"{prefix}block_utilization"]) else 0.0
    row[f"{prefix}resource_score_index"] = float(
        (row[f"{prefix}resource_efficiency"] if math.isfinite(row[f"{prefix}resource_efficiency"]) else 0.0)
        + util
        - row[f"{prefix}cost_per_tx"]
        - row[f"{prefix}delay_per_tx"]
    )
    score_weight = fnum(row.get(f"{prefix}resource_score_weight"))
    if not math.isfinite(score_weight):
        score_weight = 0.0
    reward = fnum(row.get(f"{prefix}reward_mean"))
    if math.isfinite(reward):
        row[f"{prefix}resource_aware_reward_mean"] = float(
            reward + score_weight * row[f"{prefix}resource_score_index"]
        )


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    variants = sorted({str(row["variant"]) for row in rows})
    out: list[dict[str, Any]] = []
    for variant in variants:
        subset = [row for row in rows if str(row["variant"]) == variant]
        row: dict[str, Any] = {"variant": variant, "n": len(subset)}
        for key in METRICS:
            vals = [fnum(item.get(key)) for item in subset]
            vals = [v for v in vals if math.isfinite(v)]
            row[f"{key}_mean"] = mean(vals) if vals else math.nan
            row[f"{key}_std"] = stdev(vals) if len(vals) > 1 else 0.0
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect FISCO ablation final-test JSON files.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--by_seed_csv", default="")
    parser.add_argument("--summary_csv", default="")
    args = parser.parse_args()

    root = Path(args.input_dir)
    rows = collect_rows(root)
    if not rows:
        raise SystemExit(f"No final-test JSON files found under {root}")

    by_seed_csv = Path(args.by_seed_csv) if args.by_seed_csv else root / "ablation_by_seed.csv"
    summary_csv = Path(args.summary_csv) if args.summary_csv else root / "ablation_summary.csv"

    by_seed_fields = [
        "variant",
        "seed",
        "file",
        "checkpoint_path",
        "backend",
        "action_override_channel_mode",
        "action_override_mn_mode",
    ] + METRICS
    summary_rows = summarize(rows)
    summary_fields = ["variant", "n"]
    for key in METRICS:
        summary_fields.extend([f"{key}_mean", f"{key}_std"])

    write_csv(by_seed_csv, rows, by_seed_fields)
    write_csv(summary_csv, summary_rows, summary_fields)
    print(f"[COLLECT] by_seed={by_seed_csv}")
    print(f"[COLLECT] summary={summary_csv}")


if __name__ == "__main__":
    main()

