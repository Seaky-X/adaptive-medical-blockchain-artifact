# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional

from .backends import build_chain_backend
from .policy_controller import PolicyController
from .prototype import PrototypeChainBundle
from .runtime.tx_source import PrototypeTxSource
from env.blockchain_env import BlockchainEnv, BlockchainEnvConfig
from env.physionet2012 import PhysioNet2012Stream


@dataclass
class PrototypeRunnerConfig:
    checkpoint_path: str
    rounds: int = 50
    data_mode: str = "synthetic"
    scene_mode: str = "real"
    tx_gen_rate: int = 120
    committee_update_interval: int = 10
    set_dir: str = ""
    outcomes: str = ""
    seed: int = 0
    include_execution_hints: bool = True
    allow_partial_load: bool = True
    execution_validator_count: int = 11
    backend_kind: str = "local_multinode"
    max_txpool_capacity: int = 10000
    local_base_latency_ms: float = 0.0
    local_latency_jitter_ms: float = 0.0
    local_node_failure_prob: float = 0.0
    local_confirmation_delay_rounds: int = 0
    local_snapshot_lag_rounds: int = 0
    local_recruitment_window: float = 1.0


class PrototypeRunner:
    """Local closed-loop runner for the PBFT+VRF prototype chain."""

    def __init__(self, cfg: PrototypeRunnerConfig):
        self.cfg = cfg
        stream = None
        if str(cfg.data_mode) == "physionet":
            stream = PhysioNet2012Stream(
                set_dir=str(cfg.set_dir),
                outcomes_path=str(cfg.outcomes),
                seed=int(cfg.seed),
                shuffle=True,
                cache=True,
            )
            stream.set_scene_mode(str(cfg.scene_mode))
        self.bundle = PrototypeChainBundle(
            backend=build_chain_backend(
                kind=str(cfg.backend_kind),
                node_count=int(cfg.execution_validator_count),
                max_capacity=int(cfg.max_txpool_capacity),
                committee_update_interval=int(cfg.committee_update_interval),
                seed=int(cfg.seed),
                base_latency_ms=float(cfg.local_base_latency_ms),
                latency_jitter_ms=float(cfg.local_latency_jitter_ms),
                node_failure_prob=float(cfg.local_node_failure_prob),
                confirmation_delay_rounds=int(cfg.local_confirmation_delay_rounds),
                snapshot_lag_rounds=int(cfg.local_snapshot_lag_rounds),
                recruitment_window=float(cfg.local_recruitment_window),
            )
        )
        env_cfg = BlockchainEnvConfig(
            max_steps=int(cfg.rounds),
            warmup_rounds=0,
            shared_mn_action=True,
            committee_update_interval=int(cfg.committee_update_interval),
            tx_gen_rate=int(cfg.tx_gen_rate),
            execution_validator_count=int(getattr(self.bundle.runtime, "node_count", int(cfg.execution_validator_count))),
            align_execution_budget=True,
            include_execution_hints=bool(cfg.include_execution_hints),
            max_txpool_capacity=int(cfg.max_txpool_capacity),
        )
        self.env = BlockchainEnv(
            cfg=env_cfg,
            data_mode=str(cfg.data_mode),
            physio_stream=stream,
            seed=int(cfg.seed),
            chain_backend=self.bundle.backend,
        )
        self.controller = PolicyController(
            env=self.env,
            checkpoint_path=str(cfg.checkpoint_path),
            device="cpu",
            allow_partial_load=bool(cfg.allow_partial_load),
        )
        self.tx_source = PrototypeTxSource(
            data_mode=str(cfg.data_mode),
            scene_mode=str(cfg.scene_mode),
            tx_gen_rate=int(cfg.tx_gen_rate),
            seed=int(cfg.seed),
            physio_stream=stream,
        )

    def bootstrap(self) -> None:
        self.bundle.reset()
        initial_records = self.tx_source.sample_round(round_id=int(self.env.round_id))
        self.bundle.ingest(initial_records)
        self.env.reset()

    def run(self, deterministic: bool = True) -> List[Dict[str, float]]:
        self.bootstrap()
        telemetry: List[Dict[str, float]] = []
        for _ in range(int(self.cfg.rounds)):
            decision = self.controller.decide(
                deterministic=bool(deterministic),
                now_round=int(self.env.round_id),
            )
            _, _, reward, done, info = self.env.step(
                decision.action,
                policy_metadata=dict(decision.decoded.get("decision_meta", decision.metadata)),
            )
            telemetry.append({
                "round_id": int(info.get("round_id", self.env.round_id - 1)),
                "reward": float(reward),
                "reward_system": float(info.get("reward_system", reward)),
                "reward_proxy": float(info.get("reward_proxy", 0.0)),
                "reward_system_base": float(info.get("reward_system_base", 0.0)),
                "reward_system_delta": float(info.get("reward_system_delta", 0.0)),
                "reward_system_penalty": float(info.get("reward_system_penalty", 0.0)),
                "req": str(info.get("req", "NOR")),
                "selected_ch": str(info.get("selected_ch", "NOR")),
                "oracle_ch": str(info.get("oracle_ch", "NOR")),
                "selector_target_ch": str(info.get("selector_target_ch", "NOR")),
                "dominant_pref": str(info.get("dominant_pref", "NOR")),
                "policy_selected_ch": str(info.get("policy_selected_ch", decision.decoded.get("policy_selected_ch", ""))),
                "policy_selector_prob_SEC": float(info.get("policy_selector_prob_SEC", decision.decoded.get("policy_selector_prob_SEC", 0.0)) or 0.0),
                "policy_selector_prob_URG": float(info.get("policy_selector_prob_URG", decision.decoded.get("policy_selector_prob_URG", 0.0)) or 0.0),
                "policy_selector_prob_NOR": float(info.get("policy_selector_prob_NOR", decision.decoded.get("policy_selector_prob_NOR", 0.0)) or 0.0),
                "policy_selector_entropy": float(info.get("policy_selector_entropy", decision.decoded.get("policy_selector_entropy", 0.0)) or 0.0),
                "policy_selector_decision_mode": str(info.get("policy_selector_decision_mode", decision.decoded.get("policy_selector_decision_mode", ""))),
                "env_selector_guidance_mode": str(info.get("env_selector_guidance_mode", "")),
                "selected_m_raw": int(info.get("selected_m_raw", info.get("selected_m", 0))),
                "selected_m_exec": int(info.get("selected_m_exec", info.get("selected_m", 0))),
                "selected_m": int(info.get("selected_m_exec", info.get("selected_m", 0))),
                "selected_n_raw": int(info.get("selected_n_raw", info.get("selected_n", 0))),
                "selected_n": int(info.get("selected_n", 0)),
                "selected_n_used": int(info.get("selected_n_used", 0)),
                "external_n_budget_cap": float(info.get("external_n_budget_cap", 0) or 0),
                "incoming_gen_SEC": int(info.get("incoming_gen_SEC", 0)),
                "incoming_gen_URG": int(info.get("incoming_gen_URG", 0)),
                "incoming_gen_NOR": int(info.get("incoming_gen_NOR", 0)),
                "incoming_req_share_SEC": float(info.get("incoming_req_share_SEC", 0.0)),
                "incoming_req_share_URG": float(info.get("incoming_req_share_URG", 0.0)),
                "incoming_req_share_NOR": float(info.get("incoming_req_share_NOR", 0.0)),
                "backlog_delta_reward": float(info.get("backlog_delta_reward", 0.0)),
                "overdue_delta_reward": float(info.get("overdue_delta_reward", 0.0)),
                "wait_delta_reward": float(info.get("wait_delta_reward", 0.0)),
                "committee_epoch": int(info.get("committee_epoch", 0)),
                "committee_updated": int(info.get("committee_updated", 0)),
                "committee_size": int(info.get("committee_size", 0)),
                "committee_requested_size": int(info.get("committee_requested_size", 0)),
                "committee_online_count": int(info.get("committee_online_count", 0)),
                "committee_honest_count": int(info.get("committee_honest_count", 0)),
                "committee_malicious_count": int(info.get("committee_malicious_count", 0)),
                "pbft_prepare_votes": int(info.get("pbft_prepare_votes", 0)),
                "pbft_commit_votes": int(info.get("pbft_commit_votes", 0)),
                "pbft_event_count": int(info.get("pbft_event_count", 0)),
                "certificate_signer_count": int(info.get("certificate_signer_count", 0)),
                "block_hash": str(info.get("block_hash", "")),
                "chain_height": int(info.get("chain_height", getattr(self.bundle.runtime, "chain_height", 0))),
                "ledger_height": int(info.get("ledger_height", getattr(getattr(self.bundle.runtime, "ledger", None), "height", 0))),
                "backend_finalized_chain_height": int(info.get("backend_finalized_chain_height", 0)),
                "backend_pending_confirmations": int(info.get("backend_pending_confirmations", 0)),
                "backend_extra_latency_s": float(info.get("backend_extra_latency_s", 0.0)),
                "backend_effective_malicious_ratio": float(info.get("backend_effective_malicious_ratio", info.get("malicious_ratio", 0.0))),
                "committee_recruiter_leader_id": int(info.get("committee_recruiter_leader_id", -1)),
                "committee_recruited_count": int(info.get("committee_recruited_count", 0)),
                "committee_backfill_count": int(info.get("committee_backfill_count", 0)),
                "committee_delayed_candidate_count": int(info.get("committee_delayed_candidate_count", 0)),
                "committee_recruitment_window": float(info.get("committee_recruitment_window", 0.0)),
                "vrf_valid_count": int(info.get("vrf_valid_count", 0)),
                "vrf_output_count": int(info.get("vrf_output_count", 0)),
            })
            next_records = self.tx_source.sample_round(round_id=int(self.env.round_id))
            self.bundle.ingest(next_records)
            if bool(done):
                break
        return telemetry

    def export_ledger_json(self, out_path: str) -> None:
        path = Path(str(out_path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.bundle.runtime.ledger.to_rows(), ensure_ascii=False, indent=2), encoding="utf-8")

    def export_events_jsonl(self, out_path: str) -> None:
        path = Path(str(out_path))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for event in getattr(self.bundle.runtime, "transport_events", []):
                f.write(json.dumps({
                    "round_id": int(event.round_id),
                    "phase": str(event.phase),
                    "sender_id": int(event.sender_id),
                    "receiver_id": int(event.receiver_id),
                    "payload_hash": str(event.payload_hash),
                }, ensure_ascii=False) + "\n")

    @staticmethod
    def summarize_telemetry(telemetry: List[Dict[str, float]]) -> Dict[str, float]:
        if not telemetry:
            return {
                "rounds": 0,
                "reward_mean": 0.0,
                "commit_rate": 0.0,
                "committee_update_rate": 0.0,
                "mean_committee_size": 0.0,
                "mean_committee_requested_size": 0.0,
                "mean_committee_online": 0.0,
                "mean_committee_honest": 0.0,
                "mean_prepare_votes": 0.0,
                "mean_commit_votes": 0.0,
                "mean_selected_m_raw": 0.0,
                "mean_selected_m_exec": 0.0,
                "mean_selected_m": 0.0,
                "mean_selected_n_raw": 0.0,
                "mean_selected_n": 0.0,
                "mean_selected_n_used": 0.0,
                "mean_external_n_budget_cap": 0.0,
                "mean_n_budget_utilization": 0.0,
                "mean_n_cap_utilization": 0.0,
                "mean_reward_system": 0.0,
                "mean_reward_proxy": 0.0,
                "mean_reward_system_base": 0.0,
                "mean_reward_system_delta": 0.0,
                "mean_reward_system_penalty": 0.0,
                "mean_backlog_delta_reward": 0.0,
                "mean_overdue_delta_reward": 0.0,
                "mean_wait_delta_reward": 0.0,
                "last_chain_height": 0,
                "last_ledger_height": 0,
                "last_backend_finalized_chain_height": 0,
                "mean_backend_pending_confirmations": 0.0,
                "mean_backend_extra_latency_s": 0.0,
                "mean_backend_effective_malicious_ratio": 0.0,
                "mean_committee_recruited_count": 0.0,
                "mean_committee_backfill_count": 0.0,
                "mean_committee_delayed_candidate_count": 0.0,
                "mean_committee_recruitment_window": 0.0,
                "mean_vrf_valid_count": 0.0,
                "sel_sec_share": 0.0,
                "sel_urg_share": 0.0,
                "sel_nor_share": 0.0,
                "req_sec_share": 0.0,
                "req_urg_share": 0.0,
                "req_nor_share": 0.0,
                "req_alignment_gap": 0.0,
                "urg_overselect": 0.0,
                "max_selected_share": 0.0,
                "selection_balance": 0.0,
                "low_target_penalty": 0.0,
                "match_req_rate": 0.0,
                "match_selector_target_rate": 0.0,
                "match_oracle_rate": 0.0,
                "match_pref_rate": 0.0,
                "target_sec_match_rate": 0.0,
                "target_urg_match_rate": 0.0,
                "target_nor_match_rate": 0.0,
                "min_target_match_rate": 0.0,
            }
        rounds = float(len(telemetry))
        selected_counts = {"SEC": 0.0, "URG": 0.0, "NOR": 0.0}
        req_counts = {"SEC": 0.0, "URG": 0.0, "NOR": 0.0}
        incoming_counts = {"SEC": 0.0, "URG": 0.0, "NOR": 0.0}
        req_match = 0.0
        selector_target_match = 0.0
        oracle_match = 0.0
        pref_match = 0.0
        n_budget_util_sum = 0.0
        n_budget_util_cnt = 0.0
        n_cap_util_sum = 0.0
        n_cap_util_cnt = 0.0
        target_stats = {
            "SEC": {"count": 0.0, "match": 0.0},
            "URG": {"count": 0.0, "match": 0.0},
            "NOR": {"count": 0.0, "match": 0.0},
        }
        for row in telemetry:
            selected_ch = str(row.get("selected_ch", "NOR"))
            req = str(row.get("req", "NOR"))
            oracle_ch = str(row.get("oracle_ch", "NOR"))
            selector_target_ch = str(row.get("selector_target_ch", "NOR"))
            dominant_pref = str(row.get("dominant_pref", req))
            selected_counts[selected_ch] = selected_counts.get(selected_ch, 0.0) + 1.0
            req_counts[req] = req_counts.get(req, 0.0) + 1.0
            incoming_counts["SEC"] += float(row.get("incoming_gen_SEC", 0.0) or 0.0)
            incoming_counts["URG"] += float(row.get("incoming_gen_URG", 0.0) or 0.0)
            incoming_counts["NOR"] += float(row.get("incoming_gen_NOR", 0.0) or 0.0)
            req_match += float(selected_ch == req)
            selector_target_match += float(selected_ch == selector_target_ch)
            oracle_match += float(selected_ch == oracle_ch)
            pref_match += float(selected_ch == dominant_pref)
            target_stats.setdefault(selector_target_ch, {"count": 0.0, "match": 0.0})
            target_stats[selector_target_ch]["count"] += 1.0
            target_stats[selector_target_ch]["match"] += float(selected_ch == selector_target_ch)
            selected_n = float(row.get("selected_n", 0.0) or 0.0)
            selected_n_used = float(row.get("selected_n_used", 0.0) or 0.0)
            selected_n_cap = float(row.get("external_n_budget_cap", 0.0) or 0.0)
            if selected_n > 0.0:
                n_budget_util_sum += float(selected_n_used / selected_n)
                n_budget_util_cnt += 1.0
            if selected_n_cap > 0.0:
                n_cap_util_sum += float(selected_n_used / selected_n_cap)
                n_cap_util_cnt += 1.0
        target_sec_match = float(target_stats["SEC"]["match"] / max(1.0, target_stats["SEC"]["count"]))
        target_urg_match = float(target_stats["URG"]["match"] / max(1.0, target_stats["URG"]["count"]))
        target_nor_match = float(target_stats["NOR"]["match"] / max(1.0, target_stats["NOR"]["count"]))
        sel_sec_share = float(selected_counts.get("SEC", 0.0) / rounds)
        sel_urg_share = float(selected_counts.get("URG", 0.0) / rounds)
        sel_nor_share = float(selected_counts.get("NOR", 0.0) / rounds)
        incoming_total = float(sum(incoming_counts.values()))
        if incoming_total > 0.0:
            req_sec_share = float(incoming_counts.get("SEC", 0.0) / incoming_total)
            req_urg_share = float(incoming_counts.get("URG", 0.0) / incoming_total)
            req_nor_share = float(incoming_counts.get("NOR", 0.0) / incoming_total)
        else:
            req_sec_share = float(req_counts.get("SEC", 0.0) / rounds)
            req_urg_share = float(req_counts.get("URG", 0.0) / rounds)
            req_nor_share = float(req_counts.get("NOR", 0.0) / rounds)
        req_alignment_gap = float(
            (
                abs(sel_sec_share - req_sec_share)
                + abs(sel_urg_share - req_urg_share)
                + abs(sel_nor_share - req_nor_share)
            ) / 3.0
        )
        urg_overselect = float(max(0.0, sel_urg_share - req_urg_share - 0.05))
        low_target_penalty = float(
            max(0.0, 0.25 - target_sec_match)
            + max(0.0, 0.25 - target_urg_match)
            + max(0.0, 0.25 - target_nor_match)
        ) / 3.0
        return {
            "rounds": int(len(telemetry)),
            "reward_mean": float(sum(float(row["reward"]) for row in telemetry) / rounds),
            "commit_rate": float(sum(1.0 for row in telemetry if str(row.get("block_hash", ""))) / rounds),
            "committee_update_rate": float(sum(float(row.get("committee_updated", 0)) for row in telemetry) / rounds),
            "mean_committee_size": float(sum(float(row.get("committee_size", 0)) for row in telemetry) / rounds),
            "mean_committee_requested_size": float(sum(float(row.get("committee_requested_size", 0)) for row in telemetry) / rounds),
            "mean_committee_online": float(sum(float(row.get("committee_online_count", 0)) for row in telemetry) / rounds),
            "mean_committee_honest": float(sum(float(row.get("committee_honest_count", 0)) for row in telemetry) / rounds),
            "mean_prepare_votes": float(sum(float(row.get("pbft_prepare_votes", 0)) for row in telemetry) / rounds),
            "mean_commit_votes": float(sum(float(row.get("pbft_commit_votes", 0)) for row in telemetry) / rounds),
            "mean_selected_m_raw": float(sum(float(row.get("selected_m_raw", row.get("selected_m", 0))) for row in telemetry) / rounds),
            "mean_selected_m_exec": float(sum(float(row.get("selected_m_exec", row.get("selected_m", 0))) for row in telemetry) / rounds),
            "mean_selected_m": float(sum(float(row.get("selected_m_exec", row.get("selected_m", 0))) for row in telemetry) / rounds),
            "mean_selected_n_raw": float(sum(float(row.get("selected_n_raw", row.get("selected_n", 0))) for row in telemetry) / rounds),
            "mean_selected_n": float(sum(float(row.get("selected_n", 0)) for row in telemetry) / rounds),
            "mean_selected_n_used": float(sum(float(row.get("selected_n_used", 0)) for row in telemetry) / rounds),
            "mean_external_n_budget_cap": float(sum(float(row.get("external_n_budget_cap", 0)) for row in telemetry) / rounds),
            "mean_n_budget_utilization": float(n_budget_util_sum / max(1.0, n_budget_util_cnt)),
            "mean_n_cap_utilization": float(n_cap_util_sum / max(1.0, n_cap_util_cnt)),
            "mean_reward_system": float(sum(float(row.get("reward_system", 0.0)) for row in telemetry) / rounds),
            "mean_reward_proxy": float(sum(float(row.get("reward_proxy", 0.0)) for row in telemetry) / rounds),
            "mean_reward_system_base": float(sum(float(row.get("reward_system_base", 0.0)) for row in telemetry) / rounds),
            "mean_reward_system_delta": float(sum(float(row.get("reward_system_delta", 0.0)) for row in telemetry) / rounds),
            "mean_reward_system_penalty": float(sum(float(row.get("reward_system_penalty", 0.0)) for row in telemetry) / rounds),
            "mean_backlog_delta_reward": float(sum(float(row.get("backlog_delta_reward", 0.0)) for row in telemetry) / rounds),
            "mean_overdue_delta_reward": float(sum(float(row.get("overdue_delta_reward", 0.0)) for row in telemetry) / rounds),
            "mean_wait_delta_reward": float(sum(float(row.get("wait_delta_reward", 0.0)) for row in telemetry) / rounds),
            "last_chain_height": int(telemetry[-1].get("chain_height", 0)),
            "last_ledger_height": int(telemetry[-1].get("ledger_height", 0)),
            "last_backend_finalized_chain_height": int(telemetry[-1].get("backend_finalized_chain_height", 0)),
            "mean_backend_pending_confirmations": float(sum(float(row.get("backend_pending_confirmations", 0.0)) for row in telemetry) / rounds),
            "mean_backend_extra_latency_s": float(sum(float(row.get("backend_extra_latency_s", 0.0)) for row in telemetry) / rounds),
            "mean_backend_effective_malicious_ratio": float(sum(float(row.get("backend_effective_malicious_ratio", row.get("malicious_ratio", 0.0))) for row in telemetry) / rounds),
            "mean_committee_recruited_count": float(sum(float(row.get("committee_recruited_count", 0.0)) for row in telemetry) / rounds),
            "mean_committee_backfill_count": float(sum(float(row.get("committee_backfill_count", 0.0)) for row in telemetry) / rounds),
            "mean_committee_delayed_candidate_count": float(sum(float(row.get("committee_delayed_candidate_count", 0.0)) for row in telemetry) / rounds),
            "mean_committee_recruitment_window": float(sum(float(row.get("committee_recruitment_window", 0.0)) for row in telemetry) / rounds),
            "mean_vrf_valid_count": float(sum(float(row.get("vrf_valid_count", 0.0)) for row in telemetry) / rounds),
            "sel_sec_share": sel_sec_share,
            "sel_urg_share": sel_urg_share,
            "sel_nor_share": sel_nor_share,
            "req_sec_share": req_sec_share,
            "req_urg_share": req_urg_share,
            "req_nor_share": req_nor_share,
            "req_alignment_gap": req_alignment_gap,
            "urg_overselect": urg_overselect,
            "max_selected_share": float(max(selected_counts.get("SEC", 0.0), selected_counts.get("URG", 0.0), selected_counts.get("NOR", 0.0)) / rounds),
            "selection_balance": float(1.0 - (max(selected_counts.get("SEC", 0.0), selected_counts.get("URG", 0.0), selected_counts.get("NOR", 0.0)) / rounds)),
            "low_target_penalty": float(low_target_penalty),
            "match_req_rate": float(req_match / rounds),
            "match_selector_target_rate": float(selector_target_match / rounds),
            "match_oracle_rate": float(oracle_match / rounds),
            "match_pref_rate": float(pref_match / rounds),
            "target_sec_match_rate": float(target_sec_match),
            "target_urg_match_rate": float(target_urg_match),
            "target_nor_match_rate": float(target_nor_match),
            "min_target_match_rate": float(min(
                target_sec_match,
                target_urg_match,
                target_nor_match,
            )),
        }


def run_local_prototype(
    checkpoint_path: str,
    *,
    rounds: int = 50,
    data_mode: str = "synthetic",
    scene_mode: str = "real",
    tx_gen_rate: int = 120,
    committee_update_interval: int = 10,
    set_dir: str = "",
    outcomes: str = "",
    seed: int = 0,
) -> List[Dict[str, float]]:
    runner = PrototypeRunner(
        PrototypeRunnerConfig(
            checkpoint_path=str(checkpoint_path),
            rounds=int(rounds),
            data_mode=str(data_mode),
            scene_mode=str(scene_mode),
            tx_gen_rate=int(tx_gen_rate),
            committee_update_interval=int(committee_update_interval),
            set_dir=str(set_dir),
            outcomes=str(outcomes),
            seed=int(seed),
        )
    )
    return runner.run(deterministic=True)

