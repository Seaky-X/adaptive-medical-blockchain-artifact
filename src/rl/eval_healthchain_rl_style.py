# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chain.backends import build_chain_backend
from chain.runtime.tx_source import PrototypeTxSource
from env.blockchain_env import BlockchainEnv, BlockchainEnvConfig
from env.physionet2012 import PhysioNet2012Stream
from rl.baselines.healthchain_rl_style import apply_healthchain_rl_style_mn_override


CHANNELS = ["SEC", "URG", "NOR"]


def _safe_ratio(num: float, den: float) -> float:
    return float(num) / float(den) if float(den) > 1e-12 else 0.0


def _jain(values: Iterable[float]) -> float:
    vals = [max(0.0, float(v)) for v in values]
    if not vals:
        return 0.0
    s = float(sum(vals))
    ss = float(sum(v * v for v in vals))
    return float((s * s) / (len(vals) * ss)) if ss > 1e-12 else 0.0


def _efficiency_metrics(metrics: Dict[str, Any], prefix: str = "eval_") -> None:
    used = float(metrics.get(f"{prefix}used_mean", 0.0) or 0.0)
    m_mean = float(metrics.get(f"{prefix}m_mean", 0.0) or 0.0)
    n_mean = float(metrics.get(f"{prefix}n_mean", 0.0) or 0.0)
    match = float(metrics.get(f"{prefix}match_rate", 0.0) or 0.0)
    macro = float(metrics.get(f"{prefix}macro_match_rate", 0.0) or 0.0)
    t_cons = float(metrics.get(f"{prefix}chain_real_t_cons_mean", 0.0) or 0.0)
    e_cons = float(metrics.get(f"{prefix}chain_real_e_cons_mean", 0.0) or 0.0)
    phi = float(metrics.get(f"{prefix}chain_real_phi_mean", 0.0) or 0.0)
    resource = m_mean * n_mean if m_mean > 1e-12 and n_mean > 1e-12 else 0.0
    metrics[f"{prefix}block_utilization"] = _safe_ratio(used, n_mean)
    metrics[f"{prefix}used_per_committee"] = _safe_ratio(used, m_mean)
    metrics[f"{prefix}resource_efficiency"] = _safe_ratio(used, resource)
    metrics[f"{prefix}matched_used_per_committee"] = _safe_ratio(used * match, m_mean)
    metrics[f"{prefix}macro_matched_used_per_committee"] = _safe_ratio(used * macro, m_mean)
    metrics[f"{prefix}delay_per_tx"] = _safe_ratio(t_cons, max(1e-12, used))
    metrics[f"{prefix}cost_per_tx"] = _safe_ratio(e_cons, max(1e-12, used))
    metrics[f"{prefix}effective_phi_per_resource"] = _safe_ratio(phi * match, resource)


def _load_stream(data_mode: str, set_dir: str, outcomes: str, seed: int) -> tuple[str, Optional[PhysioNet2012Stream]]:
    mode = str(data_mode)
    if mode == "physionet" and os.path.isdir(set_dir) and os.path.isfile(outcomes):
        return mode, PhysioNet2012Stream(
            set_dir=set_dir,
            outcomes_path=outcomes,
            seed=int(seed),
            shuffle=False,
            cache=True,
        )
    if mode == "physionet":
        print("[WARN] data_mode=physionet but set_dir/outcomes invalid -> fallback synthetic.")
    return "synthetic", None


def _make_backend(args: argparse.Namespace, cfg: BlockchainEnvConfig):
    backend_kind = str(args.chain_backend or "").strip()
    if not backend_kind or backend_kind.lower() in {"none", "off"}:
        return None
    return build_chain_backend(
        backend_kind,
        node_count=int(args.validator_count),
        validator_count=int(args.validator_count),
        max_capacity=int(cfg.max_txpool_capacity),
        committee_update_interval=int(cfg.committee_update_interval),
        seed=int(args.seed),
        rpc_endpoint=str(args.chain_rpc_endpoint),
        chain_id=str(args.chain_id),
        rpc_timeout_s=float(args.chain_rpc_timeout_s),
        strict_rpc=bool(int(args.chain_rpc_strict)),
        execution_mode=str(args.chain_execution_mode),
        reset_policy=str(args.chain_reset_policy),
        run_id=str(args.chain_run_id),
        method_snapshot=str(args.chain_rpc_method_snapshot),
        method_select=str(args.chain_rpc_method_select),
        method_round=str(args.chain_rpc_method_round),
        method_ingest=str(args.chain_rpc_method_ingest),
        method_reset=str(args.chain_rpc_method_reset),
        shadow_consensus_rpc=bool(int(args.chain_shadow_consensus_rpc)),
        base_latency_ms=float(args.local_base_latency_ms),
        latency_jitter_ms=float(args.local_latency_jitter_ms),
        node_failure_prob=float(args.local_node_failure_prob),
        confirmation_delay_rounds=int(args.local_confirmation_delay_rounds),
        snapshot_lag_rounds=int(args.local_snapshot_lag_rounds),
        recruitment_window=float(args.local_recruitment_window),
    )


def _heuristic_channel(env: BlockchainEnv, mode: str, step_idx: int) -> str:
    mode = str(mode or "max_pressure").strip()
    if mode in CHANNELS:
        return mode
    if mode == "round_robin":
        return CHANNELS[int(step_idx) % len(CHANNELS)]
    if mode == "target":
        try:
            ch = str(env.peek_selector_targets().get("selector_target_ch", "NOR"))
            return ch if ch in CHANNELS else "NOR"
        except Exception:
            return "NOR"
    try:
        now_round = int(getattr(env, "round_id", 0))
        _, _, q_cnt, oldest_wait, mean_dims = env._pending_mass_and_stats(now_round=now_round)
        qr = env.txpool.queue_risk(
            now_round=now_round,
            max_scan=2000,
            grace_rounds=env._overdue_grace_map(),
        )
        if mode == "max_queue":
            scores = {ch: float(q_cnt.get(ch, 0.0)) for ch in CHANNELS}
        elif mode == "max_overdue":
            scores = {ch: float(q_cnt.get(ch, 0.0)) * float(qr.get(ch, {}).get("overdue_frac", 0.0)) for ch in CHANNELS}
        else:
            scores = env._compute_channel_pressure(q_cnt=q_cnt, oldest_wait=oldest_wait, mean_dims=mean_dims, qr=qr)
        return max(CHANNELS, key=lambda ch: float(scores.get(ch, 0.0)))
    except Exception:
        return "NOR"


def _build_base_action(env: BlockchainEnv, ch: str) -> np.ndarray:
    a = np.zeros((5,), dtype=np.float32)
    a[CHANNELS.index(ch if ch in CHANNELS else "NOR")] = 1.0
    try:
        mid_m = int(round((int(env.cfg.m_min) + int(env.cfg.m_max)) / 2.0))
        a[3] = float(env._encode_execution_committee_level(mid_m))
    except Exception:
        a[3] = 0.5
    a[4] = 0.5
    return a


def _mean_counter(counter: Counter[str], denom: float) -> Dict[str, float]:
    return {ch: float(counter[ch] / max(1e-12, denom)) for ch in CHANNELS}


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    data_mode, stream = _load_stream(args.data_mode, args.set_dir, args.outcomes, int(args.seed))
    cfg = BlockchainEnvConfig(
        max_steps=int(args.steps_per_scene),
        m_min=int(args.m_min),
        m_max=int(args.m_max),
        n_min=int(args.n_min),
        n_max=int(args.n_max),
        tx_gen_rate=int(args.tx_gen_rate),
        max_txpool_capacity=int(args.max_txpool_capacity),
        execution_validator_count=int(args.validator_count),
        total_nodes=int(max(args.validator_count, args.m_max)),
        committee_update_interval=int(args.committee_update_interval),
        align_execution_budget=bool(int(args.align_execution_budget)),
        include_execution_hints=bool(int(args.include_execution_hints)),
        deadline_compress=float(args.deadline_compress),
        overdue_grace_sec=int(args.overdue_grace_sec),
        overdue_grace_urg=int(args.overdue_grace_urg),
        overdue_grace_nor=int(args.overdue_grace_nor),
        seed=int(args.seed),
    )
    resource_penalty_scale = float(max(0.0, args.resource_penalty_scale))
    if abs(resource_penalty_scale - 1.0) > 1e-9:
        cfg.lambda_clip *= resource_penalty_scale
        cfg.lambda_goal_overshoot *= resource_penalty_scale
        cfg.lambda_n_overalloc *= resource_penalty_scale
        cfg.reward_system_penalty_scale *= resource_penalty_scale

    backend = _make_backend(args, cfg)
    tx_source = None
    if backend is not None:
        tx_source = PrototypeTxSource(
            data_mode=data_mode,
            scene_mode="real",
            tx_gen_rate=int(cfg.tx_gen_rate),
            seed=int(args.seed),
            sec_deadline_range=tuple(cfg.sec_deadline_range),
            urg_deadline_range=tuple(cfg.urg_deadline_range),
            nor_deadline_range=tuple(cfg.nor_deadline_range),
            deadline_compress=float(cfg.deadline_compress),
            physio_stream=stream,
        )

    scenes = ["real", "balanced", "sec_heavy", "urg_heavy", "nor_heavy"] if data_mode == "physionet" else ["balanced", "sec_heavy", "urg_heavy", "nor_heavy"]
    scenes = scenes[: max(1, int(args.scene_count))]
    total_return = 0.0
    total_steps = 0
    match_cnt = 0
    target_total: Counter[str] = Counter()
    target_match: Counter[str] = Counter()
    incoming_counts: Counter[str] = Counter()
    served_counts: Counter[str] = Counter()
    pool_after_sums: Counter[str] = Counter()
    overdue_live_sums: Counter[str] = Counter()
    overdue_frac_sums: Counter[str] = Counter()
    m_sum = n_sum = used_sum = goal_sum = overdue_sum = 0.0
    chain_observed_steps = chain_live_steps = chain_rpc_error_count = 0
    chain_submit_attempted_sum = chain_submit_success_sum = 0.0
    chain_observed_commit_sum = chain_evidence_recorded_sum = chain_dynamic_bft_agent_sum = 0.0
    chain_candidate_node_sum = chain_candidate_node_max = 0.0
    chain_prepare_vote_sum = chain_commit_vote_sum = chain_certificate_signer_sum = 0.0
    chain_last_height = chain_last_fisco_block = chain_last_pbft_view = 0.0
    chain_real_metric_steps = 0
    chain_real_S_sum = chain_real_D_sum = chain_real_E_sum = 0.0
    chain_real_t_cons_sum = chain_real_e_cons_sum = chain_real_phi_sum = 0.0

    scene_breakdown: List[Dict[str, Any]] = []
    for scene in scenes:
        if stream is not None:
            stream.set_scene_mode(scene)
        if backend is not None:
            backend.reset()
        if tx_source is not None:
            tx_source.scene_mode = scene
            if tx_source.physio_stream is not None:
                tx_source.physio_stream.set_scene_mode(scene)
            backend.ingest(tx_source.sample_round(round_id=0))
        env = BlockchainEnv(cfg=cfg, data_mode=data_mode, physio_stream=stream, seed=int(args.seed), chain_backend=backend)
        env.reset()
        scene_ret = 0.0
        scene_steps = 0
        scene_match = 0
        scene_target_total: Counter[str] = Counter()
        scene_target_match: Counter[str] = Counter()
        scene_m_sum = scene_n_sum = scene_used_sum = scene_overdue_sum = 0.0
        for step_idx in range(int(cfg.max_steps)):
            ch = _heuristic_channel(env, str(args.channel_mode), int(step_idx))
            action = _build_base_action(env, ch)
            action = apply_healthchain_rl_style_mn_override(action, env, CHANNELS)
            _, _, reward, done, info = env.step(action)
            if tx_source is not None and backend is not None:
                backend.ingest(tx_source.sample_round(round_id=int(env.round_id)))

            scene_ret += float(reward)
            total_return += float(reward)
            total_steps += 1
            scene_steps += 1
            sel_ch = str(info.get("selected_ch", ch))
            target_ch = str(info.get("selector_target_ch", info.get("oracle_ch", sel_ch)))
            if target_ch in CHANNELS:
                target_total[target_ch] += 1
                scene_target_total[target_ch] += 1
                hit = int(target_ch == sel_ch)
                target_match[target_ch] += hit
                scene_target_match[target_ch] += hit
                match_cnt += hit
                scene_match += hit
            for c in CHANNELS:
                incoming_counts[c] += float(info.get(f"incoming_gen_{c}", info.get(f"gen_{c}", 0.0)) or 0.0)
                served_counts[c] += float(info.get(f"served_cnt_{c}", 0.0) or 0.0)
                pool_after_sums[c] += float(info.get(f"pool_after_{c}", 0.0) or 0.0)
                overdue_live_sums[c] += float(info.get(f"overdue_live_cnt_{c}", 0.0) or 0.0)
                overdue_frac_sums[c] += float(info.get(f"overdue_live_frac_{c}", 0.0) or 0.0)
            selected_m = float(info.get("selected_m_exec", info.get("selected_m", 0.0)) or 0.0)
            selected_n = float(info.get("selected_n", 0.0) or 0.0)
            used_n = float(info.get("selected_n_used", 0.0) or 0.0)
            m_sum += selected_m
            n_sum += selected_n
            used_sum += used_n
            goal_sum += float(info.get("selected_n_goal", 0.0) or 0.0)
            scene_m_sum += selected_m
            scene_n_sum += selected_n
            scene_used_sum += used_n
            overdue_step = sum(float(info.get(f"overdue_live_cnt_{c}", 0.0) or 0.0) for c in CHANNELS)
            overdue_sum += overdue_step
            scene_overdue_sum += overdue_step

            backend_rpc_method = str(info.get("backend_rpc_method", "") or "").strip()
            fisco_probe_mode = str(info.get("fisco_probe_mode", "") or "").strip().lower()
            if backend_rpc_method or fisco_probe_mode:
                chain_observed_steps += 1
                chain_live_steps += int(fisco_probe_mode == "live")
                chain_rpc_error_count += int(bool(str(info.get("backend_rpc_error", "") or "").strip()))
                chain_submit_attempted_sum += float(info.get("fisco_submit_attempted", 0.0) or 0.0)
                chain_submit_success_sum += float(info.get("fisco_submit_success", 0.0) or 0.0)
                chain_observed_commit_sum += float(info.get("backend_observed_commit", 0.0) or 0.0)
                evidence_version = str(info.get("fisco_round_evidence_version", "") or "").strip()
                chain_evidence_recorded_sum += float(bool(str(info.get("fisco_certificate_hash", "") or "").strip()) and evidence_version in {"2", "3"})
                chain_dynamic_bft_agent_sum += float(info.get("dynamic_bft_agent_mode", 0.0) or 0.0)
                candidate_count = float(info.get("fisco_candidate_node_count", 0.0) or 0.0)
                chain_candidate_node_sum += candidate_count
                chain_candidate_node_max = max(chain_candidate_node_max, candidate_count)
                chain_prepare_vote_sum += float(info.get("pbft_prepare_votes", 0.0) or 0.0)
                chain_commit_vote_sum += float(info.get("pbft_commit_votes", 0.0) or 0.0)
                chain_certificate_signer_sum += float(info.get("certificate_signer_count", 0.0) or 0.0)
                chain_last_height = float(info.get("chain_height", chain_last_height) or chain_last_height)
                chain_last_fisco_block = float(info.get("fisco_block_number", chain_last_fisco_block) or chain_last_fisco_block)
                chain_last_pbft_view = float(info.get("fisco_pbft_view", chain_last_pbft_view) or chain_last_pbft_view)
                if str(info.get("backend_observed_utility_source", "") or "").strip():
                    real_s = float(info.get("backend_observed_S", 0.0) or 0.0)
                    real_d = float(info.get("backend_observed_D", 0.0) or 0.0)
                    real_e = float(info.get("backend_observed_E", 0.0) or 0.0)
                    w_s = float(info.get("utility_w_security", 1.0 / 3.0) or 0.0)
                    w_d = float(info.get("utility_w_delay", 1.0 / 3.0) or 0.0)
                    w_e = float(info.get("utility_w_cost", 1.0 / 3.0) or 0.0)
                    w_sum = max(1e-12, w_s + w_d + w_e)
                    chain_real_metric_steps += 1
                    chain_real_S_sum += real_s
                    chain_real_D_sum += real_d
                    chain_real_E_sum += real_e
                    chain_real_t_cons_sum += float(info.get("backend_observed_t_cons", 0.0) or 0.0)
                    chain_real_e_cons_sum += float(info.get("backend_observed_e_cons", 0.0) or 0.0)
                    chain_real_phi_sum += float((w_s * real_s + w_d * real_d + w_e * real_e) / w_sum)
            if done:
                break
        scene_denom = float(max(1, scene_steps))
        scene_macro_parts = [
            float(scene_target_match[c] / scene_target_total[c])
            for c in CHANNELS
            if scene_target_total[c] > 0
        ]
        scene_breakdown.append({
            "scene": scene,
            "steps": int(scene_steps),
            "return": float(scene_ret),
            "reward_mean": float(scene_ret / scene_denom),
            "target_match_rate": float(scene_match / scene_denom),
            "macro_match_rate": float(np.mean(scene_macro_parts)) if scene_macro_parts else 0.0,
            "m_mean": float(scene_m_sum / scene_denom),
            "n_mean": float(scene_n_sum / scene_denom),
            "used_mean": float(scene_used_sum / scene_denom),
            "overdue_mean": float(scene_overdue_sum / scene_denom),
        })

    denom = float(max(1, total_steps))
    chain_denom = float(max(1, chain_observed_steps))
    chain_submit_denom = float(max(1.0, chain_submit_attempted_sum))
    chain_real_denom = float(max(1, chain_real_metric_steps))
    macro_parts = [float(target_match[c] / target_total[c]) for c in CHANNELS if target_total[c] > 0]
    incoming_total = float(max(1e-12, sum(incoming_counts[c] for c in CHANNELS)))
    served_total = float(max(1e-12, sum(served_counts[c] for c in CHANNELS)))
    incoming_share = _mean_counter(incoming_counts, incoming_total)
    served_share = _mean_counter(served_counts, served_total)
    service_rate = {c: float(min(1.0, _safe_ratio(served_counts[c], incoming_counts[c]))) for c in CHANNELS}
    metrics: Dict[str, Any] = {
        "eval_return": float(total_return / float(max(1, len(scenes)))),
        "eval_reward_mean": float(total_return / denom),
        "eval_match_rate": float(match_cnt / denom),
        "eval_macro_match_rate": float(np.mean(macro_parts)) if macro_parts else 0.0,
        "eval_target_sec_match_rate": float(target_match["SEC"] / target_total["SEC"]) if target_total["SEC"] > 0 else 0.0,
        "eval_target_urg_match_rate": float(target_match["URG"] / target_total["URG"]) if target_total["URG"] > 0 else 0.0,
        "eval_target_nor_match_rate": float(target_match["NOR"] / target_total["NOR"]) if target_total["NOR"] > 0 else 0.0,
        "eval_score": float(total_return / denom),
        "eval_m_mean": float(m_sum / denom),
        "eval_n_mean": float(n_sum / denom),
        "eval_used_mean": float(used_sum / denom),
        "eval_goal_mean": float(goal_sum / denom),
        "eval_overdue_mean": float(overdue_sum / denom),
        "eval_incoming_sec_share": float(incoming_share["SEC"]),
        "eval_incoming_urg_share": float(incoming_share["URG"]),
        "eval_incoming_nor_share": float(incoming_share["NOR"]),
        "eval_served_sec_share": float(served_share["SEC"]),
        "eval_served_urg_share": float(served_share["URG"]),
        "eval_served_nor_share": float(served_share["NOR"]),
        "eval_service_rate_sec": float(service_rate["SEC"]),
        "eval_service_rate_urg": float(service_rate["URG"]),
        "eval_service_rate_nor": float(service_rate["NOR"]),
        "eval_service_fairness_jain": float(_jain(service_rate.values())),
        "eval_pool_after_sec_mean": float(pool_after_sums["SEC"] / denom),
        "eval_pool_after_urg_mean": float(pool_after_sums["URG"] / denom),
        "eval_pool_after_nor_mean": float(pool_after_sums["NOR"] / denom),
        "eval_pool_after_max_mean": float(max(pool_after_sums[c] / denom for c in CHANNELS)),
        "eval_overdue_live_sec_mean": float(overdue_live_sums["SEC"] / denom),
        "eval_overdue_live_urg_mean": float(overdue_live_sums["URG"] / denom),
        "eval_overdue_live_nor_mean": float(overdue_live_sums["NOR"] / denom),
        "eval_overdue_live_max_mean": float(max(overdue_live_sums[c] / denom for c in CHANNELS)),
        "eval_overdue_frac_sec_mean": float(overdue_frac_sums["SEC"] / denom),
        "eval_overdue_frac_urg_mean": float(overdue_frac_sums["URG"] / denom),
        "eval_overdue_frac_nor_mean": float(overdue_frac_sums["NOR"] / denom),
        "eval_overdue_frac_max_mean": float(max(overdue_frac_sums[c] / denom for c in CHANNELS)),
        "eval_resource_penalty_scale": float(resource_penalty_scale),
        "eval_resource_score_weight": float(args.resource_score_weight),
        "eval_chain_observed_steps": int(chain_observed_steps),
        "eval_chain_live_rate": float(chain_live_steps / chain_denom),
        "eval_chain_rpc_error_count": int(chain_rpc_error_count),
        "eval_chain_submit_attempt_rate": float(chain_submit_attempted_sum / chain_denom),
        "eval_chain_submit_success_rate": float(chain_submit_success_sum / chain_submit_denom),
        "eval_chain_observed_commit_rate": float(chain_observed_commit_sum / chain_denom),
        "eval_chain_evidence_recorded_rate": float(chain_evidence_recorded_sum / chain_denom),
        "eval_chain_dynamic_bft_agent_rate": float(chain_dynamic_bft_agent_sum / chain_denom),
        "eval_chain_candidate_node_count_mean": float(chain_candidate_node_sum / chain_denom),
        "eval_chain_candidate_node_count_max": float(chain_candidate_node_max),
        "eval_chain_prepare_votes_mean": float(chain_prepare_vote_sum / chain_denom),
        "eval_chain_commit_votes_mean": float(chain_commit_vote_sum / chain_denom),
        "eval_chain_certificate_signer_mean": float(chain_certificate_signer_sum / chain_denom),
        "eval_chain_last_height": int(chain_last_height),
        "eval_chain_last_fisco_block": int(chain_last_fisco_block),
        "eval_chain_last_pbft_view": int(chain_last_pbft_view),
        "eval_chain_real_metric_steps": int(chain_real_metric_steps),
        "eval_chain_real_S_mean": float(chain_real_S_sum / chain_real_denom),
        "eval_chain_real_D_mean": float(chain_real_D_sum / chain_real_denom),
        "eval_chain_real_E_mean": float(chain_real_E_sum / chain_real_denom),
        "eval_chain_real_t_cons_mean": float(chain_real_t_cons_sum / chain_real_denom),
        "eval_chain_real_e_cons_mean": float(chain_real_e_cons_sum / chain_real_denom),
        "eval_chain_real_phi_mean": float(chain_real_phi_sum / chain_real_denom),
        "eval_action_override_channel_mode": str(args.channel_mode),
        "eval_action_override_mn_mode": "healthchain_rl_style",
        "eval_scene_breakdown": scene_breakdown,
    }
    _efficiency_metrics(metrics, prefix="eval_")
    metrics["eval_resource_score_index"] = float(
        metrics.get("eval_resource_efficiency", 0.0)
        + metrics.get("eval_block_utilization", 0.0)
        - metrics.get("eval_cost_per_tx", 0.0)
        - metrics.get("eval_delay_per_tx", 0.0)
    )
    metrics["eval_resource_aware_reward_mean"] = float(
        metrics.get("eval_reward_mean", 0.0)
        + float(args.resource_score_weight) * metrics["eval_resource_score_index"]
    )
    return metrics


def write_metrics_csv(path: str, metrics: Dict[str, Any]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a separated Healthchain-RL-style baseline.")
    p.add_argument("--data_mode", choices=["physionet", "synthetic"], default="physionet")
    p.add_argument("--set_dir", default="")
    p.add_argument("--outcomes", default="")
    p.add_argument("--checkpoint_path", default="")
    p.add_argument("--output", required=True)
    p.add_argument("--metrics_csv", default="")
    p.add_argument("--episode_metrics_csv", default="")
    p.add_argument("--scene_count", type=int, default=5)
    p.add_argument("--steps_per_scene", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--validator_count", type=int, default=31)
    p.add_argument("--m_min", type=int, default=4)
    p.add_argument("--m_max", type=int, default=11)
    p.add_argument("--n_min", type=int, default=20)
    p.add_argument("--n_max", type=int, default=220)
    p.add_argument("--tx_gen_rate", type=int, default=120)
    p.add_argument("--max_txpool_capacity", type=int, default=10000)
    p.add_argument("--committee_update_interval", type=int, default=10)
    p.add_argument("--align_execution_budget", type=int, default=0)
    p.add_argument("--include_execution_hints", type=int, default=0)
    p.add_argument("--deadline_compress", type=float, default=1.0)
    p.add_argument("--overdue_grace_sec", type=int, default=8)
    p.add_argument("--overdue_grace_urg", type=int, default=4)
    p.add_argument("--overdue_grace_nor", type=int, default=6)
    p.add_argument("--resource_penalty_scale", type=float, default=1.0)
    p.add_argument("--resource_score_weight", type=float, default=0.0)
    p.add_argument("--channel_mode", default="max_pressure", choices=["max_pressure", "target", "max_queue", "max_overdue", "round_robin", "SEC", "URG", "NOR"])
    p.add_argument("--chain_backend", default="fisco_bcos")
    p.add_argument("--chain_rpc_endpoint", default="http://127.0.0.1:28545/")
    p.add_argument("--chain_rpc_timeout_s", type=float, default=30.0)
    p.add_argument("--chain_rpc_strict", type=int, default=0)
    p.add_argument("--chain_id", default="pbft_vrf_testnet")
    p.add_argument("--chain_execution_mode", default="train")
    p.add_argument("--chain_reset_policy", default="session")
    p.add_argument("--chain_run_id", default="")
    p.add_argument("--chain_rpc_method_snapshot", default="rl_getTxPoolSnapshot")
    p.add_argument("--chain_rpc_method_select", default="rl_onBlockSelected")
    p.add_argument("--chain_rpc_method_round", default="rl_runConsensusRound")
    p.add_argument("--chain_rpc_method_ingest", default="rl_ingestTxs")
    p.add_argument("--chain_rpc_method_reset", default="rl_reset")
    p.add_argument("--chain_shadow_consensus_rpc", type=int, default=0)
    p.add_argument("--local_base_latency_ms", type=float, default=0.0)
    p.add_argument("--local_latency_jitter_ms", type=float, default=0.0)
    p.add_argument("--local_node_failure_prob", type=float, default=0.0)
    p.add_argument("--local_confirmation_delay_rounds", type=int, default=0)
    p.add_argument("--local_snapshot_lag_rounds", type=int, default=0)
    p.add_argument("--local_recruitment_window", type=float, default=0.25)
    args = p.parse_args()

    metrics = run_eval(args)
    payload = {
        "baseline": "healthchain_rl_style",
        "checkpoint_path": str(args.checkpoint_path),
        "chain": {"backend": str(args.chain_backend), "endpoint": str(args.chain_rpc_endpoint)},
        "metrics": metrics,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_metrics_csv(args.metrics_csv, metrics)
    write_metrics_csv(args.episode_metrics_csv, metrics)
    print(f"[HEALTHCHAIN-RL-STYLE] output={out}")
    print(
        "healthchain_rl_style score={score:.3f} reward={reward:.3f} match={match:.3f} "
        "macro={macro:.3f} m_mean={m:.2f} n_mean={n:.2f} used={used:.2f} "
        "submit_success={submit:.3f} observed_commit={commit:.3f}".format(
            score=float(metrics.get("eval_score", 0.0)),
            reward=float(metrics.get("eval_reward_mean", 0.0)),
            match=float(metrics.get("eval_match_rate", 0.0)),
            macro=float(metrics.get("eval_macro_match_rate", 0.0)),
            m=float(metrics.get("eval_m_mean", 0.0)),
            n=float(metrics.get("eval_n_mean", 0.0)),
            used=float(metrics.get("eval_used_mean", 0.0)),
            submit=float(metrics.get("eval_chain_submit_success_rate", 0.0)),
            commit=float(metrics.get("eval_chain_observed_commit_rate", 0.0)),
        )
    )


if __name__ == "__main__":
    main()


