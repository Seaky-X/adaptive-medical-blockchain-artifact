from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


FIELDS = [
    "variant",
    "file",
    "eval_return",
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
    "eval_chain_rpc_error_count",
    "eval_chain_dynamic_bft_agent_rate",
    "eval_chain_prepare_votes_mean",
    "eval_chain_commit_votes_mean",
    "eval_chain_certificate_signer_mean",
    "eval_chain_real_S_mean",
    "eval_chain_real_D_mean",
    "eval_chain_real_E_mean",
    "eval_chain_real_phi_mean",
    "eval_chain_real_t_cons_mean",
    "eval_chain_real_e_cons_mean",
]


def load_metrics(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    metrics = obj.get("metrics", obj)
    if not isinstance(metrics, dict):
        return {}
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()

    root = Path(args.input_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        metrics = load_metrics(path)
        if not metrics:
            continue
        variant = path.parent.name
        row: dict[str, Any] = {"variant": variant, "file": str(path)}
        for field in FIELDS:
            if field in ("variant", "file"):
                continue
            row[field] = metrics.get(field, "")
        rows.append(row)

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()

