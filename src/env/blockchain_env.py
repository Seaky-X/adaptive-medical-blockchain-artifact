# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Dynamic main-channel selection blockchain environment with aging anti-starvation.

Compared with the previous fixed pipeline version:
1) RL outputs channel-selection scores and either per-channel configs or one shared (m,n) for the selected channel.
2) Each round only ONE main channel is served.
3) Aging penalties prevent starvation: if any channel waits too long, reward is heavily reduced.
4) alpha/beta/gamma still come from full-pool calibrated demand totals plus chain/history correction.
5) Consensus is delegated to a more explicit leader-based consensus simulator.
"""

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Any, List
import math
import numpy as np

from chain.action_mapping import (
    budget_to_level,
    derive_channel_n_budget_caps,
    estimate_committee_honest_count,
    map_budget_level,
    map_committee_level,
    map_committee_requested_size,
    committee_size_to_level,
)
from chain.adapters import (
    BlockSelection,
    ConsensusRoundRequest,
    ExternalConsensusAdapter,
    ExternalTxPoolAdapter,
    PendingTxRecord,
    TxPoolSnapshot,
    merge_consensus_result,
)
from chain import ChainBackend, ChainBackendBundle
from env.txpool import TxPool, TxPoolConfig, Tx
from env.consensus import ConsensusModule
from env.physionet2012 import PhysioNet2012Stream


def _clip01(x: float) -> float:
    return float(np.clip(float(x), 0.0, 1.0))


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value in (None, ""):
        return float(default)
    try:
        return float(value)
    except Exception:
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    if value in (None, ""):
        return int(default)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return int(value)
    text = str(value).strip()
    if not text:
        return int(default)
    try:
        if text.startswith(("0x", "0X")):
            return int(text, 16)
        if "." in text:
            return int(float(text))
        return int(text)
    except Exception:
        return int(default)


def _softmax_temperature(values: np.ndarray, temp: float) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    tau = float(max(1e-6, temp))
    shift = vals - float(np.max(vals))
    probs = np.exp(shift / tau)
    probs = probs / float(max(1e-12, np.sum(probs)))
    return probs.astype(np.float64)


def _binom_tail_prob(m: int, p: float, k_min: int) -> float:
    p = float(np.clip(p, 1e-9, 1.0 - 1e-9))
    s = 0.0
    for k in range(int(k_min), int(m) + 1):
        s += math.comb(int(m), int(k)) * (p ** k) * ((1.0 - p) ** (m - k))
    return float(np.clip(s, 0.0, 1.0))


def _p_pbft_secure(m: int, rho: float) -> float:
    m = int(max(1, m))
    f = int((m - 1) // 3)
    return float(np.clip(1.0 - _binom_tail_prob(m, rho, f + 1), 0.0, 1.0))


def _m_req_from_rho(rho: float, p_req: float, m_min: int, m_max: int) -> int:
    rho = float(np.clip(rho, 0.0, 0.49))
    p_req = float(np.clip(p_req, 0.50, 0.999))
    for m in range(int(m_min), int(m_max) + 1):
        if _p_pbft_secure(m, rho) >= p_req:
            return int(m)
    return int(m_max)


@dataclass(init=False)
class BlockchainEnvConfig:
    max_steps: int = 50
    warmup_rounds: int = 2
    m_min: int = 3
    m_max: int = 300
    n_min: int = 20
    n_max: int = 2000
    tx_gen_rate: int = 120
    max_txpool_capacity: int = 10000
    sec_deadline_range: Tuple[int, int] = (14, 24)
    urg_deadline_range: Tuple[int, int] = (4, 8)
    nor_deadline_range: Tuple[int, int] = (10, 18)
    q_priv: float = 0.80
    q_urg: float = 0.80
    min_thr: float = 0.55
    override_channel: bool = False
    total_nodes: int = 50
    base_malicious_ratio: float = 0.20
    offline_prob: float = 0.05
    committee_update_interval: int = 10
    execution_validator_count: int = 0
    align_execution_budget: bool = False
    include_execution_hints: bool = False
    selector_execution_mix: float = 0.14
    selector_execution_budget_mix: float = 0.40
    selector_execution_service_mix: float = 0.35
    selector_execution_health_mix: float = 0.25
    selector_execution_temp: float = 0.55
    selector_execution_uniform_mix: float = 0.20
    selector_execution_pref_guard: float = 0.60
    selector_execution_disagreement_penalty: float = 0.45
    selector_execution_peak_penalty: float = 0.35
    selector_target_debt_mix: float = 0.16
    selector_target_exec_mix: float = 0.10
    selector_target_dynamic_activation: float = 0.36
    selector_target_dynamic_pref_gap_relax: float = 0.12
    selector_target_debt_temp: float = 0.45
    selector_priority_scale_sec: float = 1.00
    selector_priority_scale_urg: float = 0.96
    selector_priority_scale_nor: float = 1.08
    selector_debt_scale_sec: float = 1.02
    selector_debt_scale_urg: float = 0.96
    selector_debt_scale_nor: float = 1.04
    selector_target_channel_support_floor: float = 0.16
    selector_target_support_mix_priority: float = 0.70
    selector_target_support_mix_debt: float = 0.30
    selector_target_sec_guard_margin: float = 0.12
    selector_target_sec_bonus: float = 0.18
    selector_target_urg_guard_margin: float = 0.10
    selector_target_urg_penalty: float = 0.08
    selector_target_nor_guard_margin: float = 0.12
    selector_target_nor_bonus: float = 0.22
    starvation_debt_gain: float = 0.12
    starvation_debt_decay_selected: float = 0.82
    starvation_debt_decay_idle: float = 0.94
    selector_online_semantic_coef: float = 0.34
    selector_online_semantic_gap_floor: float = 0.06
    selector_online_semantic_max_mix: float = 0.35
    selector_guidance_affects_execution: bool = False
    selector_online_semantic_logit_coef: float = 1.00
    selector_online_hard_gate_gap: float = 0.16
    selector_online_hard_gate_bonus: float = 1.00
    selector_online_hard_gate_debt_cap: float = 0.06
    selector_online_hard_gate_gap_sec: float = 0.12
    selector_online_hard_gate_gap_urg: float = 0.17
    selector_online_hard_gate_gap_nor: float = 0.10
    selector_online_channel_support_floor: float = 0.16
    selector_online_sec_bonus_coef: float = 0.55
    selector_online_sec_bonus_gap: float = 0.16
    selector_online_urg_penalty_coef: float = 0.35
    selector_online_urg_penalty_gap: float = 0.14
    selector_online_nor_bonus_coef: float = 0.75
    selector_online_nor_bonus_gap: float = 0.16
    selector_target_semantic_clear_floor: float = 0.08
    selector_target_semantic_clear_strength: float = 0.80
    net_bw_mbps: float = 50.0
    base_net_lat: float = 0.10

    reward_scale: float = 1.0
    throughput_bonus: float = 0.03
    throughput_bonus_sec_scale: float = 1.00
    throughput_bonus_urg_scale: float = 0.65
    throughput_bonus_nor_scale: float = 0.90
    queue_penalty: float = 0.12
    miss_penalty: float = 2.0
    lambda_age: float = 0.20
    lambda_overdue: float = 0.60
    lambda_secure_fail: float = 4.0
    lambda_m_under: float = 0.70
    lambda_m_over: float = 0.30
    lambda_clip: float = 0.01
    lambda_goal_overshoot: float = 0.045
    goal_overshoot_slack: float = 0.08
    lambda_clip_sec_scale: float = 1.20
    lambda_clip_urg_scale: float = 1.00
    lambda_clip_nor_scale: float = 0.85
    lambda_goal_overshoot_sec_scale: float = 1.60
    lambda_goal_overshoot_urg_scale: float = 1.20
    lambda_goal_overshoot_nor_scale: float = 1.00
    goal_overshoot_slack_sec: float = 0.12
    goal_overshoot_slack_urg: float = 0.08
    goal_overshoot_slack_nor: float = 0.10
    clip_goal_floor_mix_sec: float = 0.55
    clip_goal_floor_mix_urg: float = 0.10
    clip_goal_floor_mix_nor: float = 0.45
    lambda_n_overalloc: float = 0.05
    lambda_n_overalloc_sec_scale: float = 1.25
    lambda_n_overalloc_urg_scale: float = 0.90
    lambda_n_overalloc_nor_scale: float = 1.10
    n_overalloc_util_floor: float = 0.88
    n_overalloc_arrival_mix: float = 0.40
    n_overalloc_overdue_mix: float = 0.50
    n_overalloc_min_excess: float = 2.0
    lambda_starve_hard: float = 3.2
    lambda_starve_soft: float = 0.42
    age_penalty_global_residual_scale: float = 0.28
    age_penalty_focus_scale: float = 0.68
    age_penalty_focus_mismatch_keep: float = 0.45
    lambda_select_align: float = 0.90
    lambda_pref_align: float = 1.10
    reward_select_align_scale: float = 1.0
    reward_pref_align_scale: float = 1.0
    reward_cfg_consistency_scale: float = 1.0
    reward_pressure_cfg_scale: float = 1.0
    reward_semantic_cfg_scale: float = 1.0
    reward_semantic_order_scale: float = 1.0
    reward_pressure_service_scale: float = 1.0
    reward_active_diff_scale: float = 1.0
    reward_system_base_scale: float = 1.0
    reward_system_delta_scale: float = 1.0
    reward_system_penalty_scale: float = 1.0
    reward_selector_scale: float = 1.0
    reward_config_scale: float = 1.0
    selector_target_match_bonus: float = 1.00
    selector_target_support_reward_floor: float = 0.18
    selector_target_mismatch_penalty: float = 1.35
    selector_target_mismatch_sec_bonus: float = 0.58
    selector_target_mismatch_nor_bonus: float = 0.28
    pressure_service_mismatch_dampen: float = 0.55
    selector_target_cfg_gate_dampen: float = 0.85
    selector_target_cfg_gate_floor: float = 0.18
    lambda_cfg_consistency: float = 0.80
    lambda_pressure_cfg: float = 1.00
    lambda_service_pressure: float = 1.05
    lambda_backlog_delta: float = 0.55
    lambda_overdue_delta: float = 0.80
    lambda_wait_delta: float = 0.35
    selector_target_delta_scale: float = 1.10
    config_service_delta_scale: float = 0.95
    config_service_delta_mismatch_keep: float = 0.45
    sec_ignore_risk_floor: float = 0.35
    sec_ignore_penalty_scale: float = 0.45
    sec_ignore_relief_credit: float = 0.90
    sec_ignore_target_boost: float = 0.20
    sec_ignore_pref_boost: float = 0.10
    sec_ignore_penalty_cap: float = 0.80
    lambda_semantic_cfg: float = 1.10
    lambda_semantic_order: float = 0.80
    semantic_anchor_mix: float = 0.18
    sec_select_target_bonus: float = 0.42
    sec_pref_target_bonus: float = 0.30
    sec_service_reward_scale: float = 1.90
    sec_target_system_negative_relief: float = 0.62
    sec_target_proxy_negative_relief: float = 0.32
    sec_target_penalty_relief: float = 0.58
    n_goal_cap_arrival_mix: float = 0.60
    n_goal_cap_overdue_mix: float = 1.10
    n_goal_cap_slack: float = 0.10
    n_goal_cap_slack_sec: float = 0.24
    n_goal_cap_slack_urg: float = 0.18
    n_goal_cap_slack_nor: float = 0.08
    n_goal_cap_queue_bonus_sec: float = 0.18
    n_goal_cap_queue_bonus_urg: float = 0.12
    n_goal_cap_queue_bonus_nor: float = 0.06
    override_pressure_margin: float = 0.12
    override_wait_trigger: float = 1.00
    override_overdue_trigger: float = 0.18
    override_pref_gap_relax: float = 0.12
    override_mix_temp: float = 0.55
    override_max_mix: float = 0.75
    override_activation_threshold: float = 0.18
    override_urg_extra_margin: float = 0.10
    override_urg_extra_wait: float = 0.20
    override_urg_extra_overdue: float = 0.12
    override_urg_mix_scale: float = 0.60

    lat_ref: float = 1.0
    eng_ref: float = 1.0

    p_secure_req_sec_min: float = 0.82
    p_secure_req_sec_max: float = 0.97
    p_secure_req_urg_min: float = 0.60
    p_secure_req_urg_max: float = 0.83
    p_secure_req_nor_min: float = 0.62
    p_secure_req_nor_max: float = 0.88

    # preference aggregation over all pending calibrated demands
    pref_floor: float = 0.10
    pending_mix: float = 0.58
    arrival_mix: float = 0.14
    deficit_mix: float = 0.14
    chain_mix: float = 0.14
    pref_score_temp: float = 0.38

    # starvation thresholds in rounds
    tmax_sec: int = 20
    tmax_urg: int = 8
    tmax_nor: int = 16
    startup_grace_steps: int = 20
    lambda_active_diff: float = 0.25
    overdue_grace_sec: int = 8
    overdue_grace_urg: int = 4
    overdue_grace_nor: int = 6
    deadline_compress: float = 1.0
    shared_mn_action: bool = False
    sec_goal_delta_action: bool = True
    sec_goal_delta_ratio: float = 0.45
    sec_goal_delta_floor: float = 18.0
    sec_goal_delta_max_span: float = 52.0
    urg_goal_delta_action: bool = True
    urg_goal_delta_ratio: float = 0.40
    urg_goal_delta_floor: float = 8.0
    urg_goal_delta_max_span: float = 28.0
    nor_goal_delta_action: bool = True
    nor_goal_delta_ratio: float = 0.55
    nor_goal_delta_floor: float = 16.0
    nor_goal_delta_max_span: float = 54.0

    cond_dim: int = 6
    seed: int = 0
    channels: tuple = ("SEC", "URG", "NOR")
    hard_enforce_sec: bool = False
    hard_enforce_urg: bool = False
    hard_enforce_nor: bool = False

    def __init__(self, **kwargs: Any):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
        self.max_steps = int(max(1, getattr(self, "max_steps", 50)))
        self.warmup_rounds = int(max(0, getattr(self, "warmup_rounds", 2)))
        self.m_min = int(max(1, getattr(self, "m_min", 8)))
        self.m_max = int(max(self.m_min, getattr(self, "m_max", 28)))
        self.n_min = int(max(0, getattr(self, "n_min", 20)))
        self.n_max = int(max(self.n_min, getattr(self, "n_max", 220)))
        self.tx_gen_rate = int(max(0, getattr(self, "tx_gen_rate", 120)))
        self.max_txpool_capacity = int(max(100, getattr(self, "max_txpool_capacity", 10000)))
        self.total_nodes = int(max(4, getattr(self, "total_nodes", 50)))
        self.committee_update_interval = int(max(1, getattr(self, "committee_update_interval", 10)))
        self.execution_validator_count = int(max(0, getattr(self, "execution_validator_count", 0)))
        self.align_execution_budget = bool(getattr(self, "align_execution_budget", False))
        self.include_execution_hints = bool(getattr(self, "include_execution_hints", False))
        self.selector_execution_mix = float(np.clip(getattr(self, "selector_execution_mix", 0.28), 0.0, 1.0))
        self.selector_execution_budget_mix = float(max(0.0, getattr(self, "selector_execution_budget_mix", 0.40)))
        self.selector_execution_service_mix = float(max(0.0, getattr(self, "selector_execution_service_mix", 0.35)))
        self.selector_execution_health_mix = float(max(0.0, getattr(self, "selector_execution_health_mix", 0.25)))
        self.selector_execution_temp = float(max(1e-3, getattr(self, "selector_execution_temp", 0.55)))
        self.selector_execution_uniform_mix = float(np.clip(getattr(self, "selector_execution_uniform_mix", 0.20), 0.0, 1.0))
        self.selector_execution_pref_guard = float(np.clip(getattr(self, "selector_execution_pref_guard", 0.60), 0.0, 1.0))
        self.selector_execution_disagreement_penalty = float(np.clip(getattr(self, "selector_execution_disagreement_penalty", 0.45), 0.0, 1.0))
        self.selector_execution_peak_penalty = float(np.clip(getattr(self, "selector_execution_peak_penalty", 0.35), 0.0, 1.0))
        self.selector_target_debt_mix = float(np.clip(getattr(self, "selector_target_debt_mix", 0.28), 0.0, 0.80))
        self.selector_target_exec_mix = float(np.clip(getattr(self, "selector_target_exec_mix", 0.10), 0.0, 0.40))
        self.selector_target_dynamic_activation = float(np.clip(getattr(self, "selector_target_dynamic_activation", 0.18), 0.0, 0.95))
        self.selector_target_dynamic_pref_gap_relax = float(max(1e-6, getattr(self, "selector_target_dynamic_pref_gap_relax", 0.12)))
        self.selector_target_debt_temp = float(max(1e-3, getattr(self, "selector_target_debt_temp", 0.45)))
        self.selector_priority_scale_sec = float(np.clip(getattr(self, "selector_priority_scale_sec", 1.00), 0.50, 2.00))
        self.selector_priority_scale_urg = float(np.clip(getattr(self, "selector_priority_scale_urg", 0.96), 0.30, 1.50))
        self.selector_priority_scale_nor = float(np.clip(getattr(self, "selector_priority_scale_nor", 1.08), 0.50, 2.00))
        self.selector_debt_scale_sec = float(np.clip(getattr(self, "selector_debt_scale_sec", 1.02), 0.50, 2.00))
        self.selector_debt_scale_urg = float(np.clip(getattr(self, "selector_debt_scale_urg", 0.96), 0.30, 1.50))
        self.selector_debt_scale_nor = float(np.clip(getattr(self, "selector_debt_scale_nor", 1.04), 0.50, 2.00))
        self.selector_target_channel_support_floor = float(np.clip(getattr(self, "selector_target_channel_support_floor", 0.16), 0.0, 0.60))
        self.selector_target_support_mix_priority = float(np.clip(getattr(self, "selector_target_support_mix_priority", 0.70), 0.0, 1.0))
        self.selector_target_support_mix_debt = float(np.clip(getattr(self, "selector_target_support_mix_debt", 0.30), 0.0, 1.0))
        support_mix_total = max(1e-6, self.selector_target_support_mix_priority + self.selector_target_support_mix_debt)
        self.selector_target_support_mix_priority /= support_mix_total
        self.selector_target_support_mix_debt /= support_mix_total
        self.selector_target_sec_guard_margin = float(np.clip(getattr(self, "selector_target_sec_guard_margin", 0.12), 0.0, 0.80))
        self.selector_target_sec_bonus = float(np.clip(getattr(self, "selector_target_sec_bonus", 0.18), 0.0, 1.50))
        self.selector_target_urg_guard_margin = float(np.clip(getattr(self, "selector_target_urg_guard_margin", 0.10), 0.0, 0.60))
        self.selector_target_urg_penalty = float(np.clip(getattr(self, "selector_target_urg_penalty", 0.08), 0.0, 0.95))
        self.selector_target_nor_guard_margin = float(np.clip(getattr(self, "selector_target_nor_guard_margin", 0.12), 0.0, 0.80))
        self.selector_target_nor_bonus = float(np.clip(getattr(self, "selector_target_nor_bonus", 0.22), 0.0, 1.50))
        self.selector_target_semantic_clear_floor = float(np.clip(getattr(self, "selector_target_semantic_clear_floor", 0.08), 0.0, 0.50))
        self.selector_target_semantic_clear_strength = float(np.clip(getattr(self, "selector_target_semantic_clear_strength", 0.80), 0.0, 1.0))
        self.starvation_debt_gain = float(max(0.0, getattr(self, "starvation_debt_gain", 0.24)))
        self.starvation_debt_decay_selected = float(np.clip(getattr(self, "starvation_debt_decay_selected", 0.72), 0.0, 1.0))
        self.starvation_debt_decay_idle = float(np.clip(getattr(self, "starvation_debt_decay_idle", 0.96), 0.0, 1.0))
        self.selector_online_semantic_coef = float(np.clip(getattr(self, "selector_online_semantic_coef", 0.34), 0.0, 2.0))
        self.selector_online_semantic_gap_floor = float(np.clip(getattr(self, "selector_online_semantic_gap_floor", 0.06), 0.0, 0.50))
        self.selector_online_semantic_max_mix = float(np.clip(getattr(self, "selector_online_semantic_max_mix", 0.35), 0.0, 1.0))
        self.selector_guidance_affects_execution = bool(getattr(self, "selector_guidance_affects_execution", False))
        self.selector_online_semantic_logit_coef = float(np.clip(getattr(self, "selector_online_semantic_logit_coef", 1.00), 0.0, 4.0))
        self.selector_online_hard_gate_gap = float(np.clip(getattr(self, "selector_online_hard_gate_gap", 0.16), 0.0, 0.80))
        self.selector_online_hard_gate_bonus = float(np.clip(getattr(self, "selector_online_hard_gate_bonus", 1.00), 0.0, 4.0))
        self.selector_online_hard_gate_debt_cap = float(np.clip(getattr(self, "selector_online_hard_gate_debt_cap", 0.06), 0.0, 0.80))
        self.selector_online_hard_gate_gap_sec = float(np.clip(getattr(self, "selector_online_hard_gate_gap_sec", 0.12), 0.0, 0.80))
        self.selector_online_hard_gate_gap_urg = float(np.clip(getattr(self, "selector_online_hard_gate_gap_urg", 0.17), 0.0, 0.80))
        self.selector_online_hard_gate_gap_nor = float(np.clip(getattr(self, "selector_online_hard_gate_gap_nor", 0.10), 0.0, 0.80))
        self.selector_online_channel_support_floor = float(np.clip(getattr(self, "selector_online_channel_support_floor", 0.16), 0.0, 0.60))
        self.selector_online_sec_bonus_coef = float(np.clip(getattr(self, "selector_online_sec_bonus_coef", 0.55), 0.0, 3.0))
        self.selector_online_sec_bonus_gap = float(np.clip(getattr(self, "selector_online_sec_bonus_gap", 0.16), 1e-6, 0.80))
        self.selector_online_urg_penalty_coef = float(np.clip(getattr(self, "selector_online_urg_penalty_coef", 0.35), 0.0, 3.0))
        self.selector_online_urg_penalty_gap = float(np.clip(getattr(self, "selector_online_urg_penalty_gap", 0.14), 1e-6, 0.80))
        self.selector_online_nor_bonus_coef = float(np.clip(getattr(self, "selector_online_nor_bonus_coef", 0.75), 0.0, 3.0))
        self.selector_online_nor_bonus_gap = float(np.clip(getattr(self, "selector_online_nor_bonus_gap", 0.16), 1e-6, 0.80))
        self.channels = tuple(str(x) for x in getattr(self, "channels", ("SEC", "URG", "NOR")))
        self.semantic_anchor_mix = float(np.clip(getattr(self, "semantic_anchor_mix", 0.18), 0.0, 1.0))
        self.reward_cfg_consistency_scale = float(max(0.0, getattr(self, "reward_cfg_consistency_scale", 1.0)))
        self.reward_pressure_cfg_scale = float(max(0.0, getattr(self, "reward_pressure_cfg_scale", 1.0)))
        self.reward_semantic_cfg_scale = float(max(0.0, getattr(self, "reward_semantic_cfg_scale", 1.0)))
        self.reward_semantic_order_scale = float(max(0.0, getattr(self, "reward_semantic_order_scale", 1.0)))
        self.reward_pressure_service_scale = float(max(0.0, getattr(self, "reward_pressure_service_scale", 1.0)))
        self.reward_active_diff_scale = float(max(0.0, getattr(self, "reward_active_diff_scale", 1.0)))
        self.reward_selector_scale = float(max(0.0, getattr(self, "reward_selector_scale", 1.0)))
        self.reward_config_scale = float(max(0.0, getattr(self, "reward_config_scale", 1.0)))
        self.selector_target_match_bonus = float(max(0.0, getattr(self, "selector_target_match_bonus", 1.00)))
        self.selector_target_support_reward_floor = float(np.clip(getattr(self, "selector_target_support_reward_floor", 0.18), 0.0, 0.60))
        self.selector_target_mismatch_penalty = float(np.clip(getattr(self, "selector_target_mismatch_penalty", 1.35), 0.0, 3.0))
        self.selector_target_mismatch_sec_bonus = float(np.clip(getattr(self, "selector_target_mismatch_sec_bonus", 0.58), 0.0, 2.0))
        self.selector_target_mismatch_nor_bonus = float(np.clip(getattr(self, "selector_target_mismatch_nor_bonus", 0.28), 0.0, 2.0))
        self.pressure_service_mismatch_dampen = float(np.clip(getattr(self, "pressure_service_mismatch_dampen", 0.55), 0.0, 0.95))
        self.selector_target_cfg_gate_dampen = float(np.clip(getattr(self, "selector_target_cfg_gate_dampen", 0.85), 0.0, 1.50))
        self.selector_target_cfg_gate_floor = float(np.clip(getattr(self, "selector_target_cfg_gate_floor", 0.18), 0.0, 1.0))
        self.lambda_backlog_delta = float(max(0.0, getattr(self, "lambda_backlog_delta", 0.55)))
        self.lambda_overdue_delta = float(max(0.0, getattr(self, "lambda_overdue_delta", 0.80)))
        self.lambda_wait_delta = float(max(0.0, getattr(self, "lambda_wait_delta", 0.35)))
        self.selector_target_delta_scale = float(max(0.0, getattr(self, "selector_target_delta_scale", 1.10)))
        self.shared_mn_action = bool(getattr(self, "shared_mn_action", False))
        self.pref_score_temp = float(max(1e-3, getattr(self, "pref_score_temp", 0.38)))
        self.sec_goal_delta_action = bool(getattr(self, "sec_goal_delta_action", True))
        self.sec_goal_delta_ratio = float(max(0.0, getattr(self, "sec_goal_delta_ratio", 0.45)))
        self.sec_goal_delta_floor = float(max(0.0, getattr(self, "sec_goal_delta_floor", 18.0)))
        self.sec_goal_delta_max_span = float(max(0.0, getattr(self, "sec_goal_delta_max_span", 52.0)))
        self.urg_goal_delta_action = bool(getattr(self, "urg_goal_delta_action", True))
        self.urg_goal_delta_ratio = float(max(0.0, getattr(self, "urg_goal_delta_ratio", 0.40)))
        self.urg_goal_delta_floor = float(max(0.0, getattr(self, "urg_goal_delta_floor", 8.0)))
        self.urg_goal_delta_max_span = float(max(0.0, getattr(self, "urg_goal_delta_max_span", 28.0)))
        self.nor_goal_delta_action = bool(getattr(self, "nor_goal_delta_action", True))
        self.nor_goal_delta_ratio = float(max(0.0, getattr(self, "nor_goal_delta_ratio", 0.55)))
        self.nor_goal_delta_floor = float(max(0.0, getattr(self, "nor_goal_delta_floor", 16.0)))
        self.nor_goal_delta_max_span = float(max(0.0, getattr(self, "nor_goal_delta_max_span", 54.0)))
        self.throughput_bonus_sec_scale = float(max(0.0, getattr(self, "throughput_bonus_sec_scale", 1.00)))
        self.throughput_bonus_urg_scale = float(max(0.0, getattr(self, "throughput_bonus_urg_scale", 0.65)))
        self.throughput_bonus_nor_scale = float(max(0.0, getattr(self, "throughput_bonus_nor_scale", 0.95)))
        self.goal_overshoot_slack_sec = float(max(0.0, getattr(self, "goal_overshoot_slack_sec", 0.12)))
        self.goal_overshoot_slack_urg = float(max(0.0, getattr(self, "goal_overshoot_slack_urg", 0.08)))
        self.goal_overshoot_slack_nor = float(max(0.0, getattr(self, "goal_overshoot_slack_nor", 0.10)))
        self.clip_goal_floor_mix_sec = float(np.clip(getattr(self, "clip_goal_floor_mix_sec", 0.55), 0.0, 1.0))
        self.clip_goal_floor_mix_urg = float(np.clip(getattr(self, "clip_goal_floor_mix_urg", 0.10), 0.0, 1.0))
        self.clip_goal_floor_mix_nor = float(np.clip(getattr(self, "clip_goal_floor_mix_nor", 0.45), 0.0, 1.0))
        self.lambda_n_overalloc = float(max(0.0, getattr(self, "lambda_n_overalloc", 0.03)))
        self.lambda_n_overalloc_sec_scale = float(max(0.0, getattr(self, "lambda_n_overalloc_sec_scale", 1.25)))
        self.lambda_n_overalloc_urg_scale = float(max(0.0, getattr(self, "lambda_n_overalloc_urg_scale", 0.70)))
        self.lambda_n_overalloc_nor_scale = float(max(0.0, getattr(self, "lambda_n_overalloc_nor_scale", 1.00)))
        self.n_overalloc_util_floor = float(np.clip(getattr(self, "n_overalloc_util_floor", 0.82), 0.0, 1.0))
        self.n_overalloc_arrival_mix = float(max(0.0, getattr(self, "n_overalloc_arrival_mix", 0.40)))
        self.n_overalloc_overdue_mix = float(max(0.0, getattr(self, "n_overalloc_overdue_mix", 0.50)))
        self.n_overalloc_min_excess = float(max(0.0, getattr(self, "n_overalloc_min_excess", 4.0)))
        self.age_penalty_global_residual_scale = float(np.clip(getattr(self, "age_penalty_global_residual_scale", 0.35), 0.0, 1.0))
        self.age_penalty_focus_scale = float(max(0.0, getattr(self, "age_penalty_focus_scale", 0.80)))
        self.age_penalty_focus_mismatch_keep = float(np.clip(getattr(self, "age_penalty_focus_mismatch_keep", 0.45), 0.0, 1.0))
        self.n_goal_cap_slack_sec = float(max(0.0, getattr(self, "n_goal_cap_slack_sec", 0.24)))
        self.n_goal_cap_slack_urg = float(max(0.0, getattr(self, "n_goal_cap_slack_urg", 0.18)))
        self.n_goal_cap_slack_nor = float(max(0.0, getattr(self, "n_goal_cap_slack_nor", 0.12)))
        self.n_goal_cap_queue_bonus_sec = float(max(0.0, getattr(self, "n_goal_cap_queue_bonus_sec", 0.18)))
        self.n_goal_cap_queue_bonus_urg = float(max(0.0, getattr(self, "n_goal_cap_queue_bonus_urg", 0.12)))
        self.n_goal_cap_queue_bonus_nor = float(max(0.0, getattr(self, "n_goal_cap_queue_bonus_nor", 0.10)))
        self.config_service_delta_scale = float(max(0.0, getattr(self, "config_service_delta_scale", 0.95)))
        self.sec_ignore_risk_floor = float(np.clip(getattr(self, "sec_ignore_risk_floor", 0.35), 0.0, 0.95))
        self.sec_ignore_penalty_scale = float(max(0.0, getattr(self, "sec_ignore_penalty_scale", 0.45)))
        self.sec_ignore_relief_credit = float(np.clip(getattr(self, "sec_ignore_relief_credit", 0.90), 0.0, 2.0))
        self.sec_ignore_target_boost = float(np.clip(getattr(self, "sec_ignore_target_boost", 0.20), 0.0, 1.0))
        self.sec_ignore_pref_boost = float(np.clip(getattr(self, "sec_ignore_pref_boost", 0.10), 0.0, 1.0))
        self.sec_ignore_penalty_cap = float(max(0.0, getattr(self, "sec_ignore_penalty_cap", 0.80)))
        self.sec_target_system_negative_relief = float(np.clip(getattr(self, "sec_target_system_negative_relief", 0.40), 0.0, 0.80))
        self.sec_target_proxy_negative_relief = float(np.clip(getattr(self, "sec_target_proxy_negative_relief", 0.18), 0.0, 0.80))
        self.sec_target_penalty_relief = float(np.clip(getattr(self, "sec_target_penalty_relief", 0.34), 0.0, 0.80))
        self.config_service_delta_mismatch_keep = float(np.clip(getattr(self, "config_service_delta_mismatch_keep", 0.45), 0.0, 1.0))


class BlockchainEnv:
    CHANNELS = ("SEC", "URG", "NOR")

    def __init__(self, cfg: BlockchainEnvConfig, data_mode: str = "physionet",
                 physio_stream: Optional[PhysioNet2012Stream] = None, seed: int = 0,
                 txpool_adapter: Optional[ExternalTxPoolAdapter] = None,
                 consensus_adapter: Optional[ExternalConsensusAdapter] = None,
                 chain_backend: Optional[ChainBackend] = None):
        self.cfg = cfg
        self.data_mode = str(data_mode)
        self.stream = physio_stream
        self.rng = np.random.RandomState(int(seed))
        self.chain_backend = chain_backend
        self.chain_backend_bundle: Optional[ChainBackendBundle] = None
        if self.chain_backend is not None:
            self.chain_backend_bundle = ChainBackendBundle(self.chain_backend)
            if txpool_adapter is None:
                txpool_adapter = self.chain_backend_bundle.txpool_adapter
            if consensus_adapter is None:
                consensus_adapter = self.chain_backend_bundle.consensus_adapter
        self.txpool_adapter = txpool_adapter
        self.consensus_adapter = consensus_adapter
        self.txpool = TxPool(cfg=TxPoolConfig(max_capacity=int(cfg.max_txpool_capacity)), seed=int(seed))
        self.consensus = ConsensusModule(total_nodes=int(cfg.total_nodes),
                                         base_malicious_ratio=float(cfg.base_malicious_ratio),
                                         offline_prob=float(cfg.offline_prob),
                                         committee_update_interval=int(cfg.committee_update_interval),
                                         seed=int(seed))
        self.action_dim = 5 if bool(getattr(cfg, "shared_mn_action", False)) else 9
        self.cond_dim = int(cfg.cond_dim)
        self.round_id = 0
        self.step_id = 0
        self.ep_return = 0.0
        self._last_miss_rate = {ch: 0.0 for ch in self.CHANNELS}
        self._last_gen_cnt = {ch: 0 for ch in self.CHANNELS}
        self._last_gen_mass = np.zeros((3,), dtype=np.float64)
        self._last_served_mass = np.zeros((3,), dtype=np.float64)
        self._last_pending_mass = np.ones((3,), dtype=np.float64)
        self._prev_chain = {"sec": 0.8, "lat": 0.5, "eff": 0.5}
        self._prev_exec = {
            "commit_success": 1.0,
            "committee_online_ratio": 1.0,
            "committee_honest_ratio": 1.0,
            "prepare_vote_ratio": 1.0,
            "commit_vote_ratio": 1.0,
            "certificate_signer_ratio": 1.0,
            "budget_utilization": 1.0,
            "cap_utilization": 1.0,
        }
        self._prev_channel_health = {ch: 0.55 for ch in self.CHANNELS}
        self._starvation_debt = {ch: 0.0 for ch in self.CHANNELS}
        self._curr_pref = (1/3, 1/3, 1/3, 'NOR', {})
        self._last_selected_ch = 'NOR'
        self._last_external_snapshot_meta: Dict[str, Any] = {}
        self._pending_policy_decision_meta: Dict[str, Any] = {}
        s0, _ = self.reset()
        self.state_dim = int(len(s0))

    @staticmethod
    def _record_to_tx(record: Any, fallback_ch: str) -> Tx:
        if isinstance(record, Tx):
            return record
        if isinstance(record, dict):
            src = record
            ch = str(src.get("ch", fallback_ch))
            return Tx(
                tx_id=int(src.get("tx_id", 0)),
                created_round=int(src.get("created_round", 0)),
                deadline_round=int(src.get("deadline_round", 0)),
                ch=ch,
                urgency=float(src.get("urgency", 0.0)),
                privacy=float(src.get("privacy", 0.0)),
                complexity=float(src.get("complexity", 0.0)),
                size_bytes=int(src.get("size_bytes", 512)),
                record_id=str(src.get("record_id", "")),
            )
        ch = str(getattr(record, "ch", fallback_ch))
        return Tx(
            tx_id=int(getattr(record, "tx_id", 0)),
            created_round=int(getattr(record, "created_round", 0)),
            deadline_round=int(getattr(record, "deadline_round", 0)),
            ch=ch,
            urgency=float(getattr(record, "urgency", 0.0)),
            privacy=float(getattr(record, "privacy", 0.0)),
            complexity=float(getattr(record, "complexity", 0.0)),
            size_bytes=int(getattr(record, "size_bytes", 512)),
            record_id=str(getattr(record, "record_id", "")),
        )

    @staticmethod
    def _tx_to_record(tx: Tx) -> PendingTxRecord:
        return PendingTxRecord(
            tx_id=int(tx.tx_id),
            created_round=int(tx.created_round),
            deadline_round=int(tx.deadline_round),
            ch=str(tx.ch),
            urgency=float(tx.urgency),
            privacy=float(tx.privacy),
            complexity=float(tx.complexity),
            size_bytes=int(tx.size_bytes),
            record_id=str(tx.record_id),
        )

    def _external_chain_mode(self) -> bool:
        return self.txpool_adapter is not None or self.consensus_adapter is not None

    def _committee_epoch_info(self, now_round: Optional[int] = None) -> Dict[str, int]:
        round_id = int(self.round_id if now_round is None else now_round)
        interval = int(max(1, getattr(self.cfg, "committee_update_interval", 1)))
        return {
            "committee_epoch": int(round_id // interval),
            "committee_update_due": int(round_id % interval == 0),
            "committee_update_interval": interval,
        }

    def sync_from_external_chain(self, now_round: Optional[int] = None) -> Optional[TxPoolSnapshot]:
        if self.txpool_adapter is None:
            return None
        round_id = int(self.round_id if now_round is None else now_round)
        snapshot = self.txpool_adapter.fetch_snapshot(round_id=round_id).normalized()
        self.txpool.reset()

        pending_txs: List[Tx] = []
        for ch in self.CHANNELS:
            for record in snapshot.pending.get(ch, []):
                pending_txs.append(self._record_to_tx(record, fallback_ch=ch))
        if pending_txs:
            self.txpool.add_many(pending_txs)

        gen_cnt = {ch: 0 for ch in self.CHANNELS}
        gen_mass = np.zeros((3,), dtype=np.float64)
        for ch in self.CHANNELS:
            for record in snapshot.recent_arrivals.get(ch, []):
                tx = self._record_to_tx(record, fallback_ch=ch)
                gen_cnt[ch] += 1
                gen_mass += np.asarray(
                    [float(tx.privacy), float(tx.urgency), float(tx.complexity)],
                    dtype=np.float64,
                )
        self._last_gen_cnt = dict(gen_cnt)
        self._last_gen_mass = gen_mass.astype(np.float64)
        self._last_external_snapshot_meta = dict(snapshot.meta or {})
        return snapshot

    def _execution_validator_count(self) -> int:
        if int(getattr(self.cfg, "execution_validator_count", 0)) > 0:
            return int(self.cfg.execution_validator_count)
        return int(self.cfg.total_nodes)

    def _uses_deployable_action_space(self) -> bool:
        return bool(getattr(self.cfg, "shared_mn_action", False)) and bool(getattr(self.cfg, "align_execution_budget", False))

    def _execution_committee_bounds(self) -> tuple[int, int]:
        """Policy committee range; candidate validators are tracked separately."""
        lo = int(max(1, int(getattr(self.cfg, "m_min", 4))))
        hi_cfg = int(max(lo, int(getattr(self.cfg, "m_max", lo))))
        validator_count = int(max(lo, self._execution_validator_count()))
        return lo, int(min(hi_cfg, validator_count))

    def _effective_execution_committee_size(self, raw_m: int) -> int:
        lo, hi = self._execution_committee_bounds()
        if not bool(getattr(self.cfg, "align_execution_budget", False)):
            return int(np.clip(int(raw_m), lo, hi))
        return int(np.clip(int(raw_m), lo, hi))

    def _decode_execution_committee_size(self, level: float) -> int:
        lo, hi = self._execution_committee_bounds()
        return int(self._decode_int(float(level), lo, hi))

    def _encode_execution_committee_level(self, committee_size: int) -> float:
        lo, hi = self._execution_committee_bounds()
        if hi <= lo:
            return 0.0
        return float(np.clip((float(committee_size) - float(lo)) / float(hi - lo), 0.0, 1.0))

    def _execution_n_budget_cap_from_committee(self, ch: str, committee_size: int, rho: float) -> int:
        honest_hint = int(estimate_committee_honest_count(
            committee_size=int(max(1, committee_size)),
            malicious_ratio=float(rho),
        ))
        caps = derive_channel_n_budget_caps(
            committee_size=int(max(1, committee_size)),
            honest_count=int(honest_hint),
        )
        return int(max(0, caps.get(str(ch), 0)))

    def _decode_execution_budget_n(self, level: float, ch: str, committee_size: int, rho: float) -> tuple[int, int]:
        if self.txpool_adapter is None and self._uses_deployable_action_space():
            budget_cap_opt = int(self._execution_n_budget_cap_from_committee(str(ch), int(committee_size), float(rho)))
        else:
            budget_cap_opt = self._execution_n_budget_cap(str(ch), int(committee_size), float(rho))
        budget_cap = int(
            self._execution_n_budget_cap_from_committee(str(ch), int(committee_size), float(rho))
            if budget_cap_opt is None else budget_cap_opt
        )
        selected_n = int(map_budget_level(
            float(level),
            budget_cap=int(budget_cap),
            budget_floor=0,
        ))
        return int(selected_n), int(budget_cap)

    def _encode_execution_budget_level(self, target_n: int, budget_cap: Optional[int]) -> float:
        if budget_cap is None:
            return float(np.clip(
                (float(target_n) - float(self.cfg.n_min))
                / float(max(1, self.cfg.n_max - self.cfg.n_min)),
                0.0,
                1.0,
            ))
        return float(budget_to_level(
            int(max(0, target_n)),
            budget_cap=int(max(0, budget_cap)),
            budget_floor=0,
        ))

    def _execution_n_budget_cap(self, ch: str, raw_m: int, rho: float) -> Optional[int]:
        if self.txpool_adapter is not None:
            key = f"external_n_budget_cap_{str(ch)}"
            meta = dict(getattr(self, "_last_external_snapshot_meta", {}) or {})
            if key in meta:
                try:
                    return int(meta[key])
                except Exception:
                    return None
        if not bool(getattr(self.cfg, "align_execution_budget", False)):
            return None
        committee_size = int(self._effective_execution_committee_size(int(raw_m)))
        return int(self._execution_n_budget_cap_from_committee(str(ch), int(committee_size), float(rho)))

    def _current_execution_hints(self, now_round: Optional[int] = None, rho: Optional[float] = None) -> Dict[str, float]:
        round_id = int(self.round_id if now_round is None else now_round)
        committee_info = self._committee_epoch_info(round_id)
        meta = dict(getattr(self, "_last_external_snapshot_meta", {}) or {})
        def _meta_int(*keys: str, default: int = 0) -> int:
            for key in keys:
                if key not in meta:
                    continue
                try:
                    return int(float(meta.get(key)))
                except Exception:
                    continue
            return int(default)

        if self.txpool_adapter is not None and meta:
            validator_limit = int(max(4, self._execution_validator_count()))
            raw_committee_hint = _meta_int(
                "prototype_committee_size_hint",
                "external_candidate_node_count",
                "fisco_candidate_node_count",
                "external_sealer_count",
                "external_peer_count",
                default=4,
            )
            # Real FISCO may expose a larger validator pool (for example 31
            # nodes) while the trained policy still uses a deployable committee
            # action range (for example m=4..11). Clip the hint into the policy's
            # configured execution range instead of changing state dimensionality
            # or feeding out-of-distribution values.
            committee_hint = int(np.clip(max(4, raw_committee_hint), 4, validator_limit))
            online_raw = _meta_int(
                "prototype_committee_online_hint",
                "external_peer_count",
                "external_sealer_count",
                "external_candidate_node_count",
                default=committee_hint,
            )
            chain_live = int(_meta_int("external_chain_live", default=1))
            online_hint = int(np.clip(online_raw, 0, committee_hint))
            if chain_live <= 0:
                online_hint = int(min(online_hint, max(0, committee_hint - 1)))
            rho_hint = float(
                np.clip(
                    float(meta.get(
                        "prototype_malicious_ratio_hint",
                        float(self.consensus.cached_malicious_ratio if rho is None else rho),
                    )),
                    0.0,
                    0.49,
                )
            )
            honest_default = int(estimate_committee_honest_count(
                committee_size=int(max(1, committee_hint)),
                malicious_ratio=float(rho_hint),
            ))
            honest_hint = int(np.clip(_meta_int("prototype_committee_honest_hint", default=honest_default), 1, committee_hint))
            malicious_hint = int(np.clip(_meta_int("prototype_committee_malicious_hint", default=max(0, committee_hint - honest_hint)), 0, committee_hint))
            malicious_ratio_hint = float(np.clip(
                meta.get("prototype_malicious_ratio_hint", float(malicious_hint) / float(max(1, committee_hint))),
                0.0,
                0.49,
            ))
            derived_caps = derive_channel_n_budget_caps(committee_size=int(committee_hint), honest_count=int(honest_hint))
            caps = {}
            for ch in self.CHANNELS:
                cap_value = _meta_int(f"external_n_budget_cap_{ch}", default=0)
                caps[ch] = int(max(0, cap_value if cap_value > 0 else int(derived_caps.get(ch, 0))))
        elif bool(getattr(self.cfg, "align_execution_budget", False)):
            cached_requested = int(getattr(self.consensus, "cached_requested_m", 0))
            if cached_requested <= 0:
                cached_requested = int(round(0.5 * (float(self.cfg.m_min) + float(self.cfg.m_max))))
            committee_hint = int(self._effective_execution_committee_size(cached_requested))
            rho_hint = float(
                np.clip(
                    float(self.consensus.cached_malicious_ratio if rho is None else rho),
                    0.0,
                    0.49,
                )
            )
            honest_hint = int(estimate_committee_honest_count(committee_size=int(committee_hint), malicious_ratio=float(rho_hint)))
            online_hint = int(committee_hint)
            malicious_hint = int(max(0, committee_hint - honest_hint))
            malicious_ratio_hint = float(np.clip(float(malicious_hint) / float(max(1, committee_hint)), 0.0, 0.49))
            caps = derive_channel_n_budget_caps(committee_size=int(committee_hint), honest_count=int(honest_hint))
        else:
            committee_hint = 0
            online_hint = 0
            honest_hint = 0
            malicious_hint = 0
            malicious_ratio_hint = 0.0
            caps = {ch: 0 for ch in self.CHANNELS}
        return {
            "committee_size_hint": int(committee_hint),
            "committee_online_hint": int(online_hint),
            "committee_honest_hint": int(honest_hint),
            "committee_malicious_hint": int(malicious_hint),
            "committee_online_ratio_hint": float(np.clip(float(online_hint) / float(max(1, committee_hint)), 0.0, 1.0)),
            "committee_honest_ratio_hint": float(np.clip(float(honest_hint) / float(max(1, committee_hint)), 0.0, 1.0)),
            "committee_malicious_ratio_hint": float(malicious_ratio_hint),
            "committee_update_due": int(committee_info["committee_update_due"]),
            "committee_epoch_progress": float((round_id % max(1, committee_info["committee_update_interval"])) / float(max(1, committee_info["committee_update_interval"]))),
            "n_budget_cap_SEC": int(caps["SEC"]),
            "n_budget_cap_URG": int(caps["URG"]),
            "n_budget_cap_NOR": int(caps["NOR"]),
        }

    def _external_n_budget_cap(self, ch: str) -> Optional[int]:
        meta = dict(getattr(self, "_last_external_snapshot_meta", {}) or {})
        key = f"external_n_budget_cap_{str(ch)}"
        if key not in meta:
            return None
        try:
            return int(meta[key])
        except Exception:
            return None

    def _resolve_effective_rho(self, rho: Optional[float] = None) -> float:
        if rho is not None:
            return float(np.clip(float(rho), 0.0, 0.49))
        meta = dict(getattr(self, "_last_external_snapshot_meta", {}) or {})
        if "prototype_malicious_ratio_hint" in meta:
            try:
                return float(np.clip(float(meta["prototype_malicious_ratio_hint"]), 0.0, 0.49))
            except Exception:
                pass
        committee_hint = int(max(1, meta.get("prototype_committee_size_hint", 0)))
        honest_hint = int(max(0, meta.get("prototype_committee_honest_hint", 0)))
        if committee_hint > 0 and honest_hint > 0:
            return float(np.clip(1.0 - (float(honest_hint) / float(max(1, committee_hint))), 0.0, 0.49))
        return float(np.clip(self.consensus.sample_dynamic_malicious_ratio(), 0.0, 0.49))

    def _update_prev_exec_feedback(
        self,
        *,
        main_ch: str,
        consensus_result: Dict[str, float],
        selected_n: int,
        used_n: int,
        execution_n_budget_cap: Optional[int],
    ) -> None:
        committee_size = int(max(1, consensus_result.get("committee_size", 0) or 1))
        online_count = int(np.clip(int(consensus_result.get("committee_online_count", 0) or 0), 0, committee_size))
        honest_count = int(np.clip(int(consensus_result.get("committee_honest_count", 0) or 0), 0, committee_size))
        prepare_votes = int(np.clip(int(consensus_result.get("pbft_prepare_votes", 0) or 0), 0, committee_size))
        commit_votes = int(np.clip(int(consensus_result.get("pbft_commit_votes", 0) or 0), 0, committee_size))
        signer_count = int(np.clip(int(consensus_result.get("certificate_signer_count", 0) or 0), 0, committee_size))
        budget_util = float(used_n) / float(max(1, int(selected_n))) if int(selected_n) > 0 else 0.0
        if execution_n_budget_cap is not None and int(execution_n_budget_cap) > 0:
            cap_util = float(used_n) / float(max(1, int(execution_n_budget_cap)))
        else:
            cap_util = float(budget_util)
        commit_success = float(bool(consensus_result.get("commit", 0))) if committee_size > 0 else 0.0
        online_ratio = float(np.clip(float(online_count) / float(max(1, committee_size)), 0.0, 1.0))
        honest_ratio = float(np.clip(float(honest_count) / float(max(1, committee_size)), 0.0, 1.0))
        prepare_ratio = float(np.clip(float(prepare_votes) / float(max(1, committee_size)), 0.0, 1.0))
        commit_ratio = float(np.clip(float(commit_votes) / float(max(1, committee_size)), 0.0, 1.0))
        signer_ratio = float(np.clip(float(signer_count) / float(max(1, committee_size)), 0.0, 1.0))
        self._prev_exec = {
            "commit_success": float(commit_success),
            "committee_online_ratio": float(online_ratio),
            "committee_honest_ratio": float(honest_ratio),
            "prepare_vote_ratio": float(prepare_ratio),
            "commit_vote_ratio": float(commit_ratio),
            "certificate_signer_ratio": float(signer_ratio),
            "budget_utilization": float(np.clip(budget_util, 0.0, 1.25)),
            "cap_utilization": float(np.clip(cap_util, 0.0, 1.25)),
        }
        channel_health = float(np.clip(
            0.28 * commit_success
            + 0.18 * honest_ratio
            + 0.16 * online_ratio
            + 0.14 * commit_ratio
            + 0.10 * prepare_ratio
            + 0.07 * signer_ratio
            + 0.04 * np.clip(budget_util, 0.0, 1.0)
            + 0.03 * np.clip(cap_util, 0.0, 1.0),
            0.0,
            1.0,
        ))
        for ch in self.CHANNELS:
            prev = float(self._prev_channel_health.get(ch, 0.55))
            if ch == str(main_ch):
                self._prev_channel_health[ch] = float(np.clip(0.70 * prev + 0.30 * channel_health, 0.0, 1.0))
            else:
                self._prev_channel_health[ch] = float(np.clip(0.92 * prev + 0.08 * 0.50, 0.0, 1.0))

    def _notify_external_block_selected(
        self,
        round_id: int,
        main_ch: str,
        selected_m: int,
        selected_n: int,
        used_n: int,
        txs: List[Tx],
        decision_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.txpool_adapter is None:
            return
        committee_info = self._committee_epoch_info(round_id)
        selection = BlockSelection(
            round_id=int(round_id),
            channel=str(main_ch),
            selected_m=int(selected_m),
            selected_n=int(selected_n),
            used_n=int(used_n),
            committee_epoch=int(committee_info["committee_epoch"]),
            committee_update_due=bool(committee_info["committee_update_due"]),
            committee_update_interval=int(committee_info["committee_update_interval"]),
            txs=[self._tx_to_record(tx) for tx in txs],
            meta=dict(decision_meta or {}),
        )
        self.txpool_adapter.on_block_selected(selection)

    def _run_consensus_round(
        self,
        main_ch: str,
        selected_m: int,
        selected_n: int,
        used_n: int,
        picked: List[Tx],
        rho: float,
        now_round: int,
        decision_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        if self.consensus_adapter is None:
            effective_selected_m = int(selected_m) if self._uses_deployable_action_space() else int(
                self._effective_execution_committee_size(int(selected_m))
                if bool(getattr(self.cfg, "align_execution_budget", False))
                else int(selected_m)
            )
            return self.consensus.consensus_round(
                m=int(effective_selected_m),
                n=int(used_n),
                net_bw_mbps=float(self.cfg.net_bw_mbps),
                base_net_lat=float(self.cfg.base_net_lat),
                round_id=int(now_round),
                malicious_ratio=float(rho),
            )
        committee_info = self._committee_epoch_info(now_round)
        req = ConsensusRoundRequest(
            round_id=int(now_round),
            channel=str(main_ch),
            selected_m=int(selected_m),
            selected_n=int(selected_n),
            used_n=int(used_n),
            committee_epoch=int(committee_info["committee_epoch"]),
            committee_update_due=bool(committee_info["committee_update_due"]),
            committee_update_interval=int(committee_info["committee_update_interval"]),
            malicious_ratio=float(rho),
            net_bw_mbps=float(self.cfg.net_bw_mbps),
            base_net_lat=float(self.cfg.base_net_lat),
            txs=[self._tx_to_record(tx) for tx in picked],
            meta={
                "m_min": int(self.cfg.m_min),
                "m_max": int(self.cfg.m_max),
                "n_min": int(self.cfg.n_min),
                "n_max": int(self.cfg.n_max),
                "selected_m_is_exec": int(self._uses_deployable_action_space()),
                **dict(decision_meta or {}),
            },
        )
        return merge_consensus_result(self.consensus_adapter.run_round(req))

    def _normalize_action(self, action: Any) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.size < self.action_dim:
            a = np.concatenate([a, np.zeros((self.action_dim - a.size,), dtype=np.float32)], axis=0)
        return np.clip(a[:self.action_dim], 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _json_safe_policy_value(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return [BlockchainEnv._json_safe_policy_value(v) for v in value.reshape(-1).tolist()]
        if isinstance(value, (list, tuple)):
            return [BlockchainEnv._json_safe_policy_value(v) for v in value]
        if isinstance(value, dict):
            return {
                str(k): BlockchainEnv._json_safe_policy_value(v)
                for k, v in value.items()
                if not str(k).startswith("_")
            }
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def set_policy_decision_metadata(self, metadata: Optional[Dict[str, Any]]) -> None:
        """Attach controller-side policy evidence to the next chain execution."""
        self._pending_policy_decision_meta = self._json_safe_policy_value(dict(metadata or {}))

    def _consume_policy_decision_metadata(self, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        merged: Dict[str, Any] = {}
        if self._pending_policy_decision_meta:
            merged.update(dict(self._pending_policy_decision_meta))
        self._pending_policy_decision_meta = {}
        if metadata:
            merged.update(dict(self._json_safe_policy_value(dict(metadata))))
        return merged

    @staticmethod
    def _decode_int(x: float, lo: int, hi: int) -> int:
        return int(round(int(lo) + float(np.clip(x, 0.0, 1.0)) * float(int(hi) - int(lo))))

    def _iter_pending(self):
        for ch in self.CHANNELS:
            for tx in self.txpool.qs.get(ch, []):
                yield ch, tx

    def _overdue_grace_map(self) -> Dict[str, int]:
        return {
            "SEC": int(max(0, getattr(self.cfg, "overdue_grace_sec", 0))),
            "URG": int(max(0, getattr(self.cfg, "overdue_grace_urg", 0))),
            "NOR": int(max(0, getattr(self.cfg, "overdue_grace_nor", 0))),
        }

    def _pending_mass_and_stats(self, now_round: int):
        p_sum = u_sum = c_sum = 0.0
        p_risk = u_risk = c_risk = 0.0
        q_cnt = {ch: 0 for ch in self.CHANNELS}
        oldest_wait = {ch: 0.0 for ch in self.CHANNELS}
        mean_dims = {ch: np.zeros((3,), dtype=np.float64) for ch in self.CHANNELS}
        grace_map = self._overdue_grace_map()
        for ch, tx in self._iter_pending():
            p = float(tx.privacy); u = float(tx.urgency); c = float(tx.complexity)
            p_sum += p; u_sum += u; c_sum += c
            q_cnt[ch] += 1
            mean_dims[ch] += np.asarray([p, u, c], dtype=np.float64)
            age = float(max(0, int(now_round) - int(tx.created_round)))
            ttl = float(max(1, int(tx.deadline_round) - int(tx.created_round)))
            overdue_rounds = max(0.0, float(int(now_round) - int(tx.deadline_round) + 1))
            overdue = float(np.clip(overdue_rounds / float(max(1, grace_map[ch] + 1)), 0.0, 1.0))
            risk = float(np.clip(0.45 * (age / ttl) + 0.55 * overdue, 0.0, 1.0))
            p_risk += p * risk; u_risk += u * risk; c_risk += c * risk
            oldest_wait[ch] = max(oldest_wait[ch], age)
        for ch in self.CHANNELS:
            if q_cnt[ch] > 0:
                mean_dims[ch] = mean_dims[ch] / float(q_cnt[ch])
        return (np.asarray([p_sum, u_sum, c_sum], dtype=np.float64),
                np.asarray([p_risk, u_risk, c_risk], dtype=np.float64),
                q_cnt, oldest_wait, mean_dims)

    def _compute_channel_pressure(
        self,
        q_cnt: Dict[str, int],
        oldest_wait: Dict[str, float],
        mean_dims: Dict[str, np.ndarray],
        qr: Dict[str, Dict[str, float]],
    ) -> Dict[str, float]:
        q_total = float(max(1, sum(q_cnt.values())))
        tmax = {"SEC": float(self.cfg.tmax_sec), "URG": float(self.cfg.tmax_urg), "NOR": float(self.cfg.tmax_nor)}
        grace = self._overdue_grace_map()
        pri: Dict[str, float] = {}
        for ch in self.CHANNELS:
            share = float(q_cnt[ch]) / q_total
            overdue_frac = float(qr.get(ch, {}).get("overdue_frac", 0.0))
            overdue_rounds = float(qr.get(ch, {}).get("overdue_rounds_mean", 0.0)) / float(max(1, grace[ch] + 1))
            wait_gap = float(max(0.0, oldest_wait[ch] - tmax[ch])) / float(max(1.0, tmax[ch] + grace[ch]))
            age_ratio = float(oldest_wait[ch]) / float(max(1.0, tmax[ch]))
            dims = mean_dims[ch]
            own_dim = float(dims[0] if ch == "SEC" else (dims[1] if ch == "URG" else dims[2]))
            wait_scale = {"SEC": 1.00, "URG": 0.72, "NOR": 0.88}[ch]
            age_scale = {"SEC": 0.90, "URG": 0.68, "NOR": 0.82}[ch]
            priority_scale = {
                "SEC": float(self.cfg.selector_priority_scale_sec),
                "URG": float(self.cfg.selector_priority_scale_urg),
                "NOR": float(self.cfg.selector_priority_scale_nor),
            }[ch]
            pri_raw = (
                0.28 * share
                + 0.24 * overdue_frac
                + 0.18 * overdue_rounds
                + 0.18 * wait_gap * wait_scale
                + 0.07 * age_ratio * age_scale
                + 0.05 * own_dim
            )
            pri[ch] = float(np.clip(pri_raw * priority_scale, 0.0, 1.5))
        return pri

    def _compute_channel_priority(self, now_round: int) -> Dict[str, float]:
        _, _, q_cnt, oldest_wait, mean_dims = self._pending_mass_and_stats(now_round=now_round)
        qr = self.txpool.queue_risk(
            now_round=now_round,
            max_scan=2000,
            grace_rounds=self._overdue_grace_map(),
        )
        return self._compute_channel_pressure(q_cnt=q_cnt, oldest_wait=oldest_wait, mean_dims=mean_dims, qr=qr)

    def _summarize_pref_probs(self, probs: np.ndarray) -> Tuple[np.ndarray, str, float]:
        vec = np.asarray(probs, dtype=np.float64)
        if float(np.sum(vec)) > 1e-12:
            vec = vec / float(np.sum(vec))
        else:
            vec = np.asarray([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
        pref_ch = self.CHANNELS[int(np.argmax(vec))]
        sorted_vals = np.sort(vec)
        pref_gap = float(sorted_vals[-1] - sorted_vals[-2])
        return vec, str(pref_ch), float(pref_gap)

    def _estimate_candidate_block_size(
        self,
        ch: str,
        q_cnt: Dict[str, int],
        qr: Dict[str, Dict[str, float]],
    ) -> int:
        queue_len = int(max(0, q_cnt.get(ch, 0)))
        if queue_len <= 0:
            return 0
        total_q = float(max(1, sum(q_cnt.values())))
        q_share = float(queue_len) / total_q
        recent_arrival = float(self._last_gen_cnt.get(ch, 0))
        overdue_live_est = float(queue_len) * float(qr.get(ch, {}).get("overdue_frac", 0.0))
        queue_cap_bonus = {
            "SEC": float(self.cfg.n_goal_cap_queue_bonus_sec),
            "URG": float(self.cfg.n_goal_cap_queue_bonus_urg),
            "NOR": float(self.cfg.n_goal_cap_queue_bonus_nor),
        }[ch] * q_share * float(max(1.0, self.cfg.n_max - self.cfg.n_min))
        estimate = int(np.clip(
            round(
                float(queue_len)
                + float(self.cfg.n_goal_cap_arrival_mix) * recent_arrival
                + float(self.cfg.n_goal_cap_overdue_mix) * overdue_live_est
                + queue_cap_bonus
            ),
            1,
            self.cfg.n_max,
        ))
        return int(max(1, min(queue_len, estimate)))

    def _compute_candidate_block_profiles(
        self,
        now_round: int,
        q_cnt: Optional[Dict[str, int]] = None,
        qr: Optional[Dict[str, Dict[str, float]]] = None,
        mean_dims: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        if q_cnt is None or mean_dims is None:
            _, _, q_cnt_now, _, mean_dims_now = self._pending_mass_and_stats(now_round=now_round)
            if q_cnt is None:
                q_cnt = q_cnt_now
            if mean_dims is None:
                mean_dims = mean_dims_now
        if qr is None:
            qr = self.txpool.queue_risk(
                now_round=int(now_round),
                max_scan=2000,
                grace_rounds=self._overdue_grace_map(),
            )
        profiles: Dict[str, Dict[str, Any]] = {}
        for ch in self.CHANNELS:
            candidate_n = int(self._estimate_candidate_block_size(ch, q_cnt=q_cnt, qr=qr))
            probs = np.asarray([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
            if candidate_n > 0 and self.txpool.qs.get(ch):
                txs = sorted(
                    self.txpool.qs.get(ch, []),
                    key=lambda tx: (int(tx.deadline_round), int(tx.created_round)),
                )[:candidate_n]
                mass = np.zeros((3,), dtype=np.float64)
                for tx in txs:
                    mass += np.asarray(
                        [float(tx.privacy), float(tx.urgency), float(tx.complexity)],
                        dtype=np.float64,
                    )
                if float(np.sum(mass)) > 1e-12:
                    probs = mass / float(np.sum(mass))
                else:
                    dims = np.asarray(mean_dims.get(ch, np.zeros((3,), dtype=np.float64)), dtype=np.float64)
                    probs = dims / float(max(1e-12, np.sum(dims))) if float(np.sum(dims)) > 1e-12 else probs
                pref_probs, pref_ch, pref_gap = self._summarize_pref_probs(probs)
            else:
                pref_probs = np.asarray(probs, dtype=np.float64)
                pref_ch = str(ch)
                pref_gap = 0.0
            profiles[ch] = {
                "candidate_n": int(candidate_n),
                "alpha": float(pref_probs[0]),
                "beta": float(pref_probs[1]),
                "gamma": float(pref_probs[2]),
                "pref_probs": np.asarray(pref_probs, dtype=np.float64),
                "pref_ch": str(pref_ch),
                "pref_gap": float(pref_gap),
            }
        return profiles

    def _compute_main_channel_plan(
        self,
        *,
        main_ch: str,
        alpha: float,
        beta: float,
        gamma: float,
        q0: Dict[str, int],
        qr_before: Dict[str, Dict[str, float]],
        priorities: Dict[str, float],
        rho: float,
    ) -> Dict[str, Any]:
        p_req, m_ctrl, n_ctrl, n_tgt = self._compute_channel_targets(alpha, beta, gamma)
        m_req = {ch: int(_m_req_from_rho(rho, p_req[ch], self.cfg.m_min, self.cfg.m_max)) for ch in self.CHANNELS}
        pressure = {ch: float(np.clip(priorities[ch], 0.0, 1.25)) for ch in self.CHANNELS}
        pref_probs, pref_ch, pref_gap = self._summarize_pref_probs(np.asarray([alpha, beta, gamma], dtype=np.float64))
        q_total_before = float(max(1, sum(q0.values())))
        rho_risk = float(np.clip((rho - 0.08) / 0.30, 0.0, 1.0))
        m_goal: Dict[str, int] = {}
        n_goal: Dict[str, int] = {}
        n_goal_semantic: Dict[str, int] = {}
        n_goal_cap: Dict[str, int] = {}
        m_span = float(max(1.0, self.cfg.m_max - self.cfg.m_min))
        n_span = float(max(1.0, self.cfg.n_max - self.cfg.n_min))
        for ch in self.CHANNELS:
            base_m_goal = self._decode_int(m_ctrl[ch], self.cfg.m_min, self.cfg.m_max)
            q_share = float(q0[ch]) / q_total_before
            overdue_frac = float(qr_before.get(ch, {}).get("overdue_frac", 0.0))
            stale_frac = float(qr_before.get(ch, {}).get("stale_frac", 0.0))
            recent_arrival = float(self._last_gen_cnt.get(ch, 0))
            overdue_live_est = float(q0[ch]) * overdue_frac
            m_bias = {"SEC": 0.10, "URG": -0.02, "NOR": 0.00}[ch]
            if pref_ch == ch:
                if ch == "SEC":
                    m_bias += 0.06 + 0.08 * pref_gap
                elif ch == "URG":
                    m_bias -= 0.03 + 0.04 * pref_gap
                else:
                    m_bias += 0.02 * pref_gap
            if ch == "SEC":
                m_risk_push = (
                    0.22 * rho_risk
                    + 0.08 * pressure[ch]
                    + 0.06 * overdue_frac
                    + (0.05 + 0.05 * pref_gap if pref_ch == ch else 0.0)
                )
                m_relief = 0.02 * (0.45 * pressure[ch] + 0.35 * overdue_frac + 0.20 * q_share)
            elif ch == "URG":
                m_risk_push = (
                    0.07 * rho_risk
                    + 0.04 * pressure[ch]
                    + 0.02 * overdue_frac
                    + 0.02 * stale_frac
                    + (0.01 + 0.02 * pref_gap if pref_ch == ch else 0.0)
                )
                m_relief = 0.15 * (0.50 * pressure[ch] + 0.30 * overdue_frac + 0.20 * q_share)
            else:
                m_risk_push = (
                    0.08 * rho_risk
                    + 0.04 * pressure[ch]
                    + 0.03 * overdue_frac
                    + (0.02 + 0.03 * pref_gap if pref_ch == ch else 0.0)
                )
                m_relief = 0.10 * (0.45 * pressure[ch] + 0.30 * overdue_frac + 0.25 * q_share)
            relaxed = base_m_goal + round((m_bias + m_risk_push - m_relief) * m_span)
            m_goal[ch] = int(np.clip(
                max(m_req[ch], relaxed),
                self.cfg.m_min,
                self.cfg.m_max,
            ))
            n_bias = {"SEC": 0.14, "URG": -0.03, "NOR": 0.04}[ch]
            if pref_ch == ch:
                if ch == "SEC":
                    n_bias += 0.05 + 0.06 * pref_gap
                elif ch == "URG":
                    n_bias -= 0.02 + 0.03 * pref_gap
                else:
                    n_bias += 0.02 + 0.03 * pref_gap
            n_boost = {"SEC": 0.18, "URG": 0.14, "NOR": 0.14}[ch] * (
                0.45 * pressure[ch]
                + 0.25 * overdue_frac
                + 0.15 * stale_frac
                + 0.15 * q_share
            )
            n_semantic_goal = int(np.clip(
                n_tgt[ch] + round((n_bias + n_boost) * n_span),
                self.cfg.n_min,
                self.cfg.n_max,
            ))
            n_goal_semantic[ch] = int(n_semantic_goal)
            queue_cap_bonus = {
                "SEC": float(self.cfg.n_goal_cap_queue_bonus_sec),
                "URG": float(self.cfg.n_goal_cap_queue_bonus_urg),
                "NOR": float(self.cfg.n_goal_cap_queue_bonus_nor),
            }[ch] * q_share * n_span
            queue_cap = int(np.clip(
                round(
                    float(q0[ch])
                    + float(self.cfg.n_goal_cap_arrival_mix) * recent_arrival
                    + float(self.cfg.n_goal_cap_overdue_mix) * overdue_live_est
                    + queue_cap_bonus
                ),
                self.cfg.n_min,
                self.cfg.n_max,
            ))
            n_goal_cap[ch] = int(queue_cap)
            if n_semantic_goal > queue_cap:
                cap_slack = {
                    "SEC": float(self.cfg.n_goal_cap_slack_sec),
                    "URG": float(self.cfg.n_goal_cap_slack_urg),
                    "NOR": float(self.cfg.n_goal_cap_slack_nor),
                }[ch]
                n_goal[ch] = int(np.clip(
                    round(queue_cap + cap_slack * float(n_semantic_goal - queue_cap)),
                    self.cfg.n_min,
                    self.cfg.n_max,
                ))
            else:
                n_goal[ch] = int(n_semantic_goal)
        return {
            "p_req": dict(p_req),
            "m_ctrl": dict(m_ctrl),
            "n_ctrl": dict(n_ctrl),
            "n_tgt": dict(n_tgt),
            "m_req": dict(m_req),
            "m_goal": dict(m_goal),
            "n_goal": dict(n_goal),
            "n_goal_semantic": dict(n_goal_semantic),
            "n_goal_cap": dict(n_goal_cap),
            "pressure": dict(pressure),
            "pref_probs": np.asarray(pref_probs, dtype=np.float64),
            "pref_ch": str(pref_ch),
            "pref_gap": float(pref_gap),
        }

    def _build_selector_target(
        self,
        priorities: Dict[str, float],
        q_cnt: Dict[str, int],
        candidate_n_targets: Dict[str, int],
        execution_hints: Dict[str, float],
        oldest_wait: Dict[str, float],
        qr: Dict[str, Dict[str, float]],
    ) -> Dict[str, Any]:
        priority_vals = np.asarray([priorities["SEC"], priorities["URG"], priorities["NOR"]], dtype=np.float64)
        priority_probs = _softmax_temperature(priority_vals, 0.16)
        pref_probs = np.asarray(priority_probs, dtype=np.float64)
        pref_probs, pref_ch, pref_gap = self._summarize_pref_probs(pref_probs)
        oracle_ch = str(pref_ch)
        pref_idx = int(self.CHANNELS.index(pref_ch))
        tmax = {"SEC": float(self.cfg.tmax_sec), "URG": float(self.cfg.tmax_urg), "NOR": float(self.cfg.tmax_nor)}
        cand_wait_ratio = float(oldest_wait.get(oracle_ch, 0.0)) / float(max(1.0, tmax[oracle_ch]))
        cand_overdue = float(qr.get(oracle_ch, {}).get("overdue_frac", 0.0))
        pressure_margin = 0.0
        override_strength = 0.0
        override_active = 0
        semantic_target_probs = np.asarray(priority_probs, dtype=np.float64)
        semantic_target_probs = semantic_target_probs / float(max(1e-12, np.sum(semantic_target_probs)))
        selector_target_probs = np.asarray(semantic_target_probs, dtype=np.float64)
        guidance_base_probs = np.asarray(semantic_target_probs, dtype=np.float64)
        debt_scores = []
        total_q = float(max(1, sum(q_cnt.values())))
        for ch in self.CHANNELS:
            wait_ratio = float(np.clip(float(oldest_wait.get(ch, 0.0)) / float(max(1.0, tmax[ch])), 0.0, 2.0)) / 2.0
            overdue_frac = float(np.clip(qr.get(ch, {}).get("overdue_frac", 0.0), 0.0, 1.0))
            stale_frac = float(np.clip(qr.get(ch, {}).get("stale_frac", 0.0), 0.0, 1.0))
            miss_rate = float(np.clip(self._last_miss_rate.get(ch, 0.0), 0.0, 1.0))
            prev_health = float(np.clip(self._prev_channel_health.get(ch, 0.55), 0.0, 1.0))
            debt_state = float(np.clip(self._starvation_debt.get(ch, 0.0), 0.0, 1.5)) / 1.5
            queue_share = float(q_cnt.get(ch, 0)) / total_q
            debt_scale = {
                "SEC": float(self.cfg.selector_debt_scale_sec),
                "URG": float(self.cfg.selector_debt_scale_urg),
                "NOR": float(self.cfg.selector_debt_scale_nor),
            }[ch]
            debt_scores.append(float(
                0.38 * debt_state
                + 0.18 * queue_share
                + 0.18 * wait_ratio
                + 0.14 * overdue_frac
                + 0.05 * stale_frac
                + 0.04 * miss_rate
                + 0.03 * (1.0 - prev_health)
            ) * debt_scale)
        debt_scores = np.asarray(debt_scores, dtype=np.float64)
        debt_probs = _softmax_temperature(debt_scores, float(self.cfg.selector_target_debt_temp))
        debt_probs = debt_probs / float(max(1e-12, np.sum(debt_probs)))
        exec_budget_scores = []
        exec_health_scores = []
        for ch in self.CHANNELS:
            budget_cap = float(execution_hints.get(f"n_budget_cap_{ch}", 0.0))
            target_need = float(max(1, candidate_n_targets.get(ch, 1)))
            queue_need = float(max(1, q_cnt.get(ch, 0)))
            budget_fit = float(np.clip(budget_cap / target_need, 0.0, 1.0))
            serviceable_ratio = float(np.clip(min(queue_need, max(0.0, budget_cap)) / queue_need, 0.0, 1.0))
            prev_health = float(np.clip(self._prev_channel_health.get(ch, 0.55), 0.0, 1.0))
            exec_budget_scores.append(float(
                float(self.cfg.selector_execution_budget_mix) * budget_fit
                + float(self.cfg.selector_execution_service_mix) * serviceable_ratio
            ))
            exec_health_scores.append(float(self.cfg.selector_execution_health_mix) * prev_health)
        exec_scores = np.asarray(exec_budget_scores, dtype=np.float64) + np.asarray(exec_health_scores, dtype=np.float64)
        exec_probs = np.asarray([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
        if float(np.sum(exec_scores)) > 1e-12:
            exec_probs = _softmax_temperature(exec_scores, float(self.cfg.selector_execution_temp))
            uniform = np.full_like(exec_probs, 1.0 / float(len(self.CHANNELS)))
            exec_probs = (
                (1.0 - float(self.cfg.selector_execution_uniform_mix)) * exec_probs
                + float(self.cfg.selector_execution_uniform_mix) * uniform
            )
            exec_probs = exec_probs / float(max(1e-12, np.sum(exec_probs)))
            exec_mix = float(self.cfg.selector_execution_mix)
            pref_idx = int(self.CHANNELS.index(pref_ch))
            oracle_idx = int(self.CHANNELS.index(oracle_ch))
            exec_idx = int(np.argmax(exec_probs))
            exec_peak = float(np.max(exec_probs))
            pref_support = float(exec_probs[pref_idx])
            oracle_support = float(exec_probs[oracle_idx])
            concentration_penalty = float(np.clip((exec_peak - 0.55) / 0.35, 0.0, 1.0))
            disagreement_penalty = 1.0 if exec_idx not in (pref_idx, oracle_idx) else 0.0
            agreement_scale = float(
                np.clip(
                    0.35
                    + float(self.cfg.selector_execution_pref_guard) * pref_support
                    + (1.0 - float(self.cfg.selector_execution_pref_guard)) * oracle_support
                    - float(self.cfg.selector_execution_disagreement_penalty) * disagreement_penalty
                    - float(self.cfg.selector_execution_peak_penalty) * concentration_penalty,
                    0.08,
                    1.0,
                )
            )
            if bool(getattr(self.cfg, "include_execution_hints", False)):
                prev_commit = float(np.clip(self._prev_exec.get("commit_success", 1.0), 0.0, 1.0))
                prev_commit_ratio = float(np.clip(self._prev_exec.get("commit_vote_ratio", 1.0), 0.0, 1.0))
                exec_mix *= float(np.clip(0.25 + 0.45 * prev_commit + 0.30 * prev_commit_ratio, 0.15, 1.0))
            exec_mix *= agreement_scale
            selector_guidance_probs = (
                (1.0 - exec_mix) * guidance_base_probs
                + exec_mix * exec_probs
            )
        else:
            selector_guidance_probs = np.asarray(guidance_base_probs, dtype=np.float64)
        debt_idx = int(np.argmax(debt_probs))
        debt_peak = float(np.max(debt_probs))
        debt_gate = float(
            np.clip(
                (debt_peak - float(self.cfg.selector_target_dynamic_activation))
                / float(max(1e-6, 1.0 - float(self.cfg.selector_target_dynamic_activation))),
                0.0,
                1.0,
            )
        )
        if debt_idx == pref_idx:
            debt_relax = 1.0
        else:
            debt_relax = float(
                np.clip(
                    (float(self.cfg.selector_target_dynamic_pref_gap_relax) - pref_gap)
                    / float(max(1e-6, float(self.cfg.selector_target_dynamic_pref_gap_relax))),
                    0.0,
                    1.0,
                )
            )
        debt_mix = float(self.cfg.selector_target_debt_mix) * debt_gate * debt_relax
        exec_target_mix = 0.0
        if float(np.sum(exec_scores)) > 1e-12:
            exec_idx = int(np.argmax(exec_probs))
            exec_peak = float(np.max(exec_probs))
            exec_gate = float(np.clip((exec_peak - 0.40) / 0.40, 0.0, 1.0))
            exec_relax = 1.0 if exec_idx in (pref_idx, debt_idx) else debt_relax
            exec_target_mix = float(self.cfg.selector_target_exec_mix) * exec_gate * exec_relax * max(0.35, debt_gate)
        semantic_clear_gate = float(
            np.clip(
                (pref_gap - float(self.cfg.selector_target_semantic_clear_floor))
                / float(max(1e-6, 0.24 - float(self.cfg.selector_target_semantic_clear_floor))),
                0.0,
                1.0,
            )
        )
        semantic_clear_strength = float(self.cfg.selector_target_semantic_clear_strength) * semantic_clear_gate
        debt_mix *= float(max(0.0, 1.0 - semantic_clear_strength))
        exec_target_mix *= float(max(0.20, 1.0 - 0.65 * semantic_clear_strength))
        target_base = float(max(0.0, 1.0 - debt_mix - exec_target_mix))
        selector_target_probs = (
            target_base * semantic_target_probs
            + debt_mix * debt_probs
            + exec_target_mix * exec_probs
        )
        urg_idx = int(self.CHANNELS.index("URG"))
        sec_idx = int(self.CHANNELS.index("SEC"))
        nor_idx = int(self.CHANNELS.index("NOR"))
        support_probs = (
            float(self.cfg.selector_target_support_mix_priority) * priority_probs
            + float(self.cfg.selector_target_support_mix_debt) * debt_probs
        )
        support_probs = support_probs / float(max(1e-12, np.sum(support_probs)))
        support_floor = float(self.cfg.selector_target_channel_support_floor)
        sec_support_gate = float(
            np.clip(
                (float(support_probs[sec_idx]) - support_floor) / float(max(1e-6, 1.0 - support_floor)),
                0.0,
                1.0,
            )
        )
        urg_support_gate = float(
            np.clip(
                (float(support_probs[urg_idx]) - support_floor) / float(max(1e-6, 1.0 - support_floor)),
                0.0,
                1.0,
            )
        )
        nor_support_gate = float(
            np.clip(
                (float(support_probs[nor_idx]) - support_floor) / float(max(1e-6, 1.0 - support_floor)),
                0.0,
                1.0,
            )
        )
        sec_deficit = float(max(selector_target_probs[urg_idx], selector_target_probs[nor_idx]) - selector_target_probs[sec_idx])
        sec_guard = float(
            np.clip(
                (float(self.cfg.selector_target_sec_guard_margin) - sec_deficit)
                / float(max(1e-6, float(self.cfg.selector_target_sec_guard_margin))),
                0.0,
                1.0,
            )
        )
        if sec_guard > 0.0 and sec_support_gate > 0.0:
            sec_boost = 1.0 + float(self.cfg.selector_target_sec_bonus) * sec_guard * sec_support_gate
            selector_target_probs[sec_idx] *= sec_boost
            selector_target_probs = selector_target_probs / float(max(1e-12, np.sum(selector_target_probs)))
        urg_adv = float(selector_target_probs[urg_idx] - max(selector_target_probs[sec_idx], selector_target_probs[nor_idx]))
        urg_guard = float(
            np.clip(
                (float(self.cfg.selector_target_urg_guard_margin) - urg_adv)
                / float(max(1e-6, float(self.cfg.selector_target_urg_guard_margin))),
                0.0,
                1.0,
            )
        )
        if urg_guard > 0.0:
            urg_penalty = float(self.cfg.selector_target_urg_penalty) * urg_guard * (0.55 + 0.45 * (1.0 - urg_support_gate))
            urg_keep = float(np.clip(1.0 - urg_penalty, 0.10, 1.0))
            selector_target_probs[urg_idx] *= urg_keep
            selector_target_probs = selector_target_probs / float(max(1e-12, np.sum(selector_target_probs)))
        nor_deficit = float(max(selector_target_probs[sec_idx], selector_target_probs[urg_idx]) - selector_target_probs[nor_idx])
        nor_guard = float(
            np.clip(
                (float(self.cfg.selector_target_nor_guard_margin) - nor_deficit)
                / float(max(1e-6, float(self.cfg.selector_target_nor_guard_margin))),
                0.0,
                1.0,
            )
        )
        if nor_guard > 0.0 and nor_support_gate > 0.0:
            nor_boost = 1.0 + float(self.cfg.selector_target_nor_bonus) * nor_guard * nor_support_gate
            selector_target_probs[nor_idx] *= nor_boost
            selector_target_probs = selector_target_probs / float(max(1e-12, np.sum(selector_target_probs)))
        selector_guidance_probs = selector_guidance_probs / float(max(1e-12, np.sum(selector_guidance_probs)))
        selector_target_probs = selector_target_probs / float(max(1e-12, np.sum(selector_target_probs)))
        selector_target_ch = self.CHANNELS[int(np.argmax(selector_target_probs))]
        selector_sorted = np.sort(selector_target_probs)
        selector_gap = float(selector_sorted[-1] - selector_sorted[-2])
        return {
            "oracle_ch": str(oracle_ch),
            "oracle_probs": priority_probs,
            "pref_ch": str(pref_ch),
            "pref_probs": pref_probs,
            "pref_gap": float(pref_gap),
            "semantic_target_ch": str(self.CHANNELS[int(np.argmax(semantic_target_probs))]),
            "semantic_target_probs": semantic_target_probs,
            "selector_target_ch": str(selector_target_ch),
            "selector_target_probs": selector_target_probs,
            "selector_target_gap": float(selector_gap),
            "selector_guidance_ch": str(self.CHANNELS[int(np.argmax(selector_guidance_probs))]),
            "selector_guidance_probs": selector_guidance_probs,
            "selector_debt_ch": str(self.CHANNELS[debt_idx]),
            "selector_debt_probs": debt_probs,
            "selector_debt_scores": debt_scores,
            "selector_target_debt_mix": float(debt_mix),
            "selector_target_exec_mix": float(exec_target_mix),
            "selector_target_semantic_clear_gate": float(semantic_clear_gate),
            "selector_support_probs": support_probs,
            "selector_execution_probs": exec_probs,
            "selector_execution_scores": exec_scores,
            "override_active": int(override_active),
            "override_ch": str(pref_ch),
            "override_strength": float(override_strength),
            "override_pressure_margin": float(pressure_margin),
            "override_wait_ratio": float(cand_wait_ratio),
            "override_overdue_frac": float(cand_overdue),
        }

    def peek_selector_targets(self) -> Dict[str, Any]:
        now_round = int(self.round_id)
        if self.txpool_adapter is not None:
            self.sync_from_external_chain(now_round=now_round)
        grace_map = self._overdue_grace_map()
        _, _, q_cnt_before, oldest_wait_before, mean_dims_before = self._pending_mass_and_stats(now_round=now_round)
        qr_before = self.txpool.queue_risk(
            now_round=now_round,
            max_scan=2000,
            grace_rounds=grace_map,
        )
        global_alpha, global_beta, global_gamma, global_req, _ = self._compute_global_preference(update_cache=False)
        candidate_profiles = self._compute_candidate_block_profiles(
            now_round=now_round,
            q_cnt=q_cnt_before,
            qr=qr_before,
            mean_dims=mean_dims_before,
        )
        candidate_n_targets = {
            ch: int(candidate_profiles[ch]["candidate_n"])
            for ch in self.CHANNELS
        }
        rho = self._resolve_effective_rho()
        execution_hints = self._current_execution_hints(now_round=now_round, rho=float(rho))
        priorities = self._compute_channel_pressure(
            q_cnt=q_cnt_before,
            oldest_wait=oldest_wait_before,
            mean_dims=mean_dims_before,
            qr=qr_before,
        )
        sel_dbg = self._build_selector_target(
            priorities=priorities,
            q_cnt=q_cnt_before,
            candidate_n_targets=candidate_n_targets,
            execution_hints=execution_hints,
            oldest_wait=oldest_wait_before,
            qr=qr_before,
        )
        oracle_probs = np.asarray(sel_dbg["oracle_probs"], dtype=np.float64)
        pref_probs = np.asarray(sel_dbg["pref_probs"], dtype=np.float64)
        semantic_probs = np.asarray(sel_dbg["semantic_target_probs"], dtype=np.float64)
        target_probs = np.asarray(sel_dbg["selector_target_probs"], dtype=np.float64)
        guidance_probs = np.asarray(sel_dbg["selector_guidance_probs"], dtype=np.float64)
        support_probs = np.asarray(sel_dbg.get("selector_support_probs", oracle_probs), dtype=np.float64)
        return {
            "req": str(sel_dbg["semantic_target_ch"]),
            "global_req": str(global_req),
            "global_alpha": float(global_alpha),
            "global_beta": float(global_beta),
            "global_gamma": float(global_gamma),
            "oracle_ch": str(sel_dbg["oracle_ch"]),
            "oracle_prob_SEC": float(oracle_probs[0]),
            "oracle_prob_URG": float(oracle_probs[1]),
            "oracle_prob_NOR": float(oracle_probs[2]),
            "pref_prob_SEC": float(pref_probs[0]),
            "pref_prob_URG": float(pref_probs[1]),
            "pref_prob_NOR": float(pref_probs[2]),
            "pref_ch": str(sel_dbg["pref_ch"]),
            "pref_gap": float(sel_dbg["pref_gap"]),
            "semantic_target_ch": str(self.CHANNELS[int(np.argmax(semantic_probs))]),
            "semantic_target_prob_SEC": float(semantic_probs[0]),
            "semantic_target_prob_URG": float(semantic_probs[1]),
            "semantic_target_prob_NOR": float(semantic_probs[2]),
            "selector_target_ch": str(sel_dbg["selector_target_ch"]),
            "selector_target_prob_SEC": float(target_probs[0]),
            "selector_target_prob_URG": float(target_probs[1]),
            "selector_target_prob_NOR": float(target_probs[2]),
            "selector_support_prob_SEC": float(support_probs[0]),
            "selector_support_prob_URG": float(support_probs[1]),
            "selector_support_prob_NOR": float(support_probs[2]),
            "selector_guidance_ch": str(sel_dbg["selector_guidance_ch"]),
            "selector_guidance_prob_SEC": float(guidance_probs[0]),
            "selector_guidance_prob_URG": float(guidance_probs[1]),
            "selector_guidance_prob_NOR": float(guidance_probs[2]),
            "override_active": int(sel_dbg["override_active"]),
            "override_ch": str(sel_dbg["override_ch"]),
            "override_strength": float(sel_dbg["override_strength"]),
            "override_pressure_margin": float(sel_dbg["override_pressure_margin"]),
            "override_wait_ratio": float(sel_dbg["override_wait_ratio"]),
            "override_overdue_frac": float(sel_dbg["override_overdue_frac"]),
        }

    def peek_policy_context(self, now_round: Optional[int] = None, rho: Optional[float] = None) -> Dict[str, Any]:
        round_id = int(self.round_id if now_round is None else now_round)
        if self.txpool_adapter is not None:
            self.sync_from_external_chain(now_round=round_id)
        q0 = {ch: int(self.txpool.q_len(ch)) for ch in self.CHANNELS}
        grace_map = self._overdue_grace_map()
        _, _, q_cnt_before, oldest_wait_before, mean_dims_before = self._pending_mass_and_stats(now_round=round_id)
        qr_before = self.txpool.queue_risk(
            now_round=round_id,
            max_scan=2000,
            grace_rounds=grace_map,
        )
        global_alpha, global_beta, global_gamma, global_req, dbg_pref = self._compute_global_preference(update_cache=True)
        candidate_profiles = self._compute_candidate_block_profiles(
            now_round=round_id,
            q_cnt=q0,
            qr=qr_before,
            mean_dims=mean_dims_before,
        )
        candidate_n_targets = {
            ch: int(candidate_profiles[ch]["candidate_n"])
            for ch in self.CHANNELS
        }
        rho = self._resolve_effective_rho(rho)
        execution_hints = self._current_execution_hints(now_round=round_id, rho=float(rho))
        priorities = self._compute_channel_pressure(
            q_cnt=q_cnt_before,
            oldest_wait=oldest_wait_before,
            mean_dims=mean_dims_before,
            qr=qr_before,
        )
        selector_dbg = self._build_selector_target(
            priorities=priorities,
            q_cnt=q_cnt_before,
            candidate_n_targets=candidate_n_targets,
            execution_hints=execution_hints,
            oldest_wait=oldest_wait_before,
            qr=qr_before,
        )
        preview_ch = str(selector_dbg["selector_target_ch"])
        preview_profile = candidate_profiles[preview_ch]
        stage2_plan = self._compute_main_channel_plan(
            main_ch=preview_ch,
            alpha=float(preview_profile["alpha"]),
            beta=float(preview_profile["beta"]),
            gamma=float(preview_profile["gamma"]),
            q0=q0,
            qr_before=qr_before,
            priorities=priorities,
            rho=float(rho),
        )
        return {
            "round_id": round_id,
            "state": self._get_state(now_round=round_id, rho=float(rho)),
            "q0": dict(q0),
            "alpha": float(preview_profile["alpha"]),
            "beta": float(preview_profile["beta"]),
            "gamma": float(preview_profile["gamma"]),
            "global_alpha": float(global_alpha),
            "global_beta": float(global_beta),
            "global_gamma": float(global_gamma),
            "req": str(selector_dbg["semantic_target_ch"]),
            "global_req": str(global_req),
            "preview_ch": str(preview_ch),
            "rho": float(rho),
            "dbg_pref": dict(dbg_pref),
            "priorities": dict(priorities),
            "selector_dbg": dict(selector_dbg),
            "candidate_profiles": {
                ch: {
                    "candidate_n": int(candidate_profiles[ch]["candidate_n"]),
                    "alpha": float(candidate_profiles[ch]["alpha"]),
                    "beta": float(candidate_profiles[ch]["beta"]),
                    "gamma": float(candidate_profiles[ch]["gamma"]),
                    "pref_ch": str(candidate_profiles[ch]["pref_ch"]),
                    "pref_gap": float(candidate_profiles[ch]["pref_gap"]),
                }
                for ch in self.CHANNELS
            },
            "p_req": dict(stage2_plan["p_req"]),
            "m_req": dict(stage2_plan["m_req"]),
            "m_goal": dict(stage2_plan["m_goal"]),
            "n_goal": dict(stage2_plan["n_goal"]),
            "n_goal_semantic": dict(stage2_plan["n_goal_semantic"]),
            "n_goal_cap": dict(stage2_plan["n_goal_cap"]),
            "execution_hints": dict(execution_hints),
            "committee": dict(self._committee_epoch_info(round_id)),
        }

    def _generate_transactions(self, now_round: int) -> None:
        bs = int(max(1, self.cfg.tx_gen_rate))
        txs: List[Tx] = []
        gen_cnt = {ch: 0 for ch in self.CHANNELS}
        gen_mass = np.zeros((3,), dtype=np.float64)
        sec_dl, urg_dl, nor_dl = self.cfg.sec_deadline_range, self.cfg.urg_deadline_range, self.cfg.nor_deadline_range
        if self.data_mode == 'physionet' and self.stream is not None:
            batch = self.stream.sample_batch(batch_size=bs,
                                             q_priv=float(self.cfg.q_priv), q_urg=float(self.cfg.q_urg), min_thr=float(self.cfg.min_thr),
                                             sec_deadline_range=sec_dl, urg_deadline_range=urg_dl, nor_deadline_range=nor_dl,
                                             deadline_compress=float(getattr(self.cfg, "deadline_compress", 1.0)))
            for d in batch:
                ch = str(d.channel) if bool(self.cfg.override_channel) and getattr(d, 'channel', '') else 'NOR'
                if ch not in self.CHANNELS:
                    ch = 'NOR'
                if ch == 'SEC': dlo, dhi = sec_dl
                elif ch == 'URG': dlo, dhi = urg_dl
                else: dlo, dhi = nor_dl
                deadline_round = int(now_round + int(getattr(d, 'deadline_offset', self.rng.randint(int(dlo), int(dhi) + 1))))
                gen_cnt[ch] += 1
                gen_mass += np.asarray([float(d.privacy), float(d.urgency), float(d.complexity)], dtype=np.float64)
                txs.append(Tx(tx_id=int(self.rng.randint(0, 1_000_000_000)), created_round=int(now_round),
                              deadline_round=int(deadline_round), ch=str(ch), urgency=float(d.urgency), privacy=float(d.privacy),
                              complexity=float(d.complexity), size_bytes=int(200 + 800 * self.rng.rand()), record_id=str(getattr(d, 'record_id', -1))))
        else:
            for _ in range(bs):
                u = float(self.rng.rand()); p = float(self.rng.rand()); c = float(self.rng.rand())
                ch = 'SEC' if p >= u and p >= c else ('URG' if u >= p and u >= c else 'NOR')
                dlo, dhi = sec_dl if ch == 'SEC' else (urg_dl if ch == 'URG' else nor_dl)
                deadline_round = int(now_round + int(self.rng.randint(int(dlo), int(dhi) + 1)))
                gen_cnt[ch] += 1
                gen_mass += np.asarray([p, u, c], dtype=np.float64)
                txs.append(Tx(tx_id=int(self.rng.randint(0, 1_000_000_000)), created_round=int(now_round), deadline_round=int(deadline_round), ch=str(ch), urgency=u, privacy=p, complexity=c, size_bytes=int(200 + 800 * self.rng.rand()), record_id='-1'))
        self._last_gen_cnt = dict(gen_cnt)
        self._last_gen_mass = gen_mass.astype(np.float64)
        self.txpool.add_many(txs)

    def _compute_global_preference(self, update_cache: bool = False):
        pending_mass, risk_mass, q_cnt, oldest_wait, mean_dims = self._pending_mass_and_stats(now_round=int(self.round_id))
        qr = self.txpool.queue_risk(
            now_round=int(self.round_id),
            max_scan=2000,
            grace_rounds=self._overdue_grace_map(),
        )
        gen_mass = self._last_gen_mass.copy()
        demand_prev = self._last_pending_mass + self._last_gen_mass
        deficit = np.maximum(0.0, demand_prev - self._last_served_mass)
        if float(pending_mass.sum()) > 1e-12:
            pending_mass_norm = pending_mass / float(pending_mass.sum())
        else:
            pending_mass_norm = np.asarray([1/3, 1/3, 1/3], dtype=np.float64)
        if float(gen_mass.sum()) > 1e-12:
            gen_mass = gen_mass / float(gen_mass.sum())
        else:
            gen_mass = np.asarray([1/3, 1/3, 1/3], dtype=np.float64)
        if float(deficit.sum()) > 1e-12:
            deficit = deficit / float(deficit.sum())
        else:
            deficit = np.asarray([1/3, 1/3, 1/3], dtype=np.float64)
        chain_corr = np.asarray([
            max(0.0, 1.0 - float(self._prev_chain.get('sec', 0.8))),
            max(0.0, float(self._prev_chain.get('lat', 0.5))),
            max(0.0, 1.0 - float(self._prev_chain.get('eff', 0.5))),
        ], dtype=np.float64)
        if float(chain_corr.sum()) > 1e-12:
            chain_corr = chain_corr / float(chain_corr.sum())
        else:
            chain_corr = np.asarray([1/3, 1/3, 1/3], dtype=np.float64)
        if float(risk_mass.sum()) > 1e-12:
            risk_mass_norm = risk_mass / float(risk_mass.sum())
        else:
            risk_mass_norm = np.asarray([1/3, 1/3, 1/3], dtype=np.float64)
        semantic_mass = (
            float(self.cfg.pending_mix) * pending_mass_norm
            + float(self.cfg.arrival_mix) * gen_mass
            + float(self.cfg.deficit_mix) * deficit
        )
        semantic_mass = semantic_mass / float(max(1e-12, semantic_mass.sum()))
        total_q = float(max(1, sum(q_cnt.values())))
        q_share = {
            ch: float(q_cnt[ch]) / total_q
            for ch in self.CHANNELS
        }
        tmax = {'SEC': float(self.cfg.tmax_sec), 'URG': float(self.cfg.tmax_urg), 'NOR': float(self.cfg.tmax_nor)}
        debt_norm = {
            ch: float(np.clip(self._starvation_debt.get(ch, 0.0), 0.0, 1.5)) / 1.5
            for ch in self.CHANNELS
        }
        wait_ratio = {
            ch: float(np.clip(float(oldest_wait.get(ch, 0.0)) / float(max(1.0, tmax[ch])), 0.0, 2.0)) / 2.0
            for ch in self.CHANNELS
        }
        overdue_frac = {
            ch: float(np.clip(qr.get(ch, {}).get('overdue_frac', 0.0), 0.0, 1.0))
            for ch in self.CHANNELS
        }
        stale_frac = {
            ch: float(np.clip(qr.get(ch, {}).get('stale_frac', 0.0), 0.0, 1.0))
            for ch in self.CHANNELS
        }
        health_gap = {
            ch: float(np.clip(1.0 - float(self._prev_channel_health.get(ch, 0.55)), 0.0, 1.0))
            for ch in self.CHANNELS
        }
        score_sec = float(
            0.56 * semantic_mass[0]
            + 0.12 * gen_mass[0]
            + 0.20 * q_share['SEC']
            + 0.18 * overdue_frac['SEC']
            + 0.10 * debt_norm['SEC']
            + 0.06 * health_gap['SEC']
            + 0.05 * chain_corr[0]
            + 0.08 * risk_mass_norm[0]
        )
        score_urg = float(
            0.40 * semantic_mass[1]
            + 0.06 * gen_mass[1]
            + 0.05 * q_share['URG']
            + 0.14 * wait_ratio['URG']
            + 0.08 * overdue_frac['URG']
            + 0.06 * debt_norm['URG']
            + 0.02 * health_gap['URG']
            + 0.04 * chain_corr[1]
            + 0.05 * risk_mass_norm[1]
        )
        score_nor = float(
            0.54 * semantic_mass[2]
            + 0.10 * gen_mass[2]
            + 0.18 * q_share['NOR']
            + 0.08 * overdue_frac['NOR']
            + 0.12 * stale_frac['NOR']
            + 0.08 * debt_norm['NOR']
            + 0.05 * health_gap['NOR']
            + 0.07 * chain_corr[2]
            + 0.06 * risk_mass_norm[2]
        )
        score_vec = np.asarray([score_sec, score_urg, score_nor], dtype=np.float64)
        probs = _softmax_temperature(score_vec, float(self.cfg.pref_score_temp))
        probs = float(self.cfg.pref_floor) * np.asarray([1/3, 1/3, 1/3], dtype=np.float64) + (1.0 - float(self.cfg.pref_floor)) * probs
        probs = probs / float(max(1e-12, probs.sum()))
        alpha, beta, gamma = [float(x) for x in probs.tolist()]
        req = 'SEC' if alpha >= beta and alpha >= gamma else ('URG' if beta >= alpha and beta >= gamma else 'NOR')
        dbg = {
            'p_sec': float(alpha), 'p_urg': float(beta), 'p_nor': float(gamma),
            'priv_mass': float(pending_mass[0]), 'urg_mass': float(pending_mass[1]), 'comp_mass': float(pending_mass[2]),
            'pref_score_sec': float(score_sec), 'pref_score_urg': float(score_urg), 'pref_score_nor': float(score_nor),
            'pool_SEC': int(q_cnt['SEC']), 'pool_URG': int(q_cnt['URG']), 'pool_NOR': int(q_cnt['NOR']),
            'oldest_wait_SEC': float(oldest_wait['SEC']), 'oldest_wait_URG': float(oldest_wait['URG']), 'oldest_wait_NOR': float(oldest_wait['NOR']),
        }
        if update_cache:
            self._curr_pref = (alpha, beta, gamma, req, dbg)
        return alpha, beta, gamma, req, dbg

    def _compute_channel_targets(self, alpha: float, beta: float, gamma: float):
        def c(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
            return float(np.clip(x, lo, hi))
        m_ctrl = {
            'SEC': c(0.62 + 0.22 * alpha + 0.06 * beta + 0.10 * gamma, 0.55, 0.98),
            'URG': c(0.08 + 0.10 * alpha + 0.18 * beta + 0.04 * gamma, 0.02, 0.42),
            'NOR': c(0.22 + 0.12 * alpha + 0.10 * beta + 0.22 * gamma, 0.12, 0.65),
        }
        p_req = {
            'SEC': float(self.cfg.p_secure_req_sec_min + m_ctrl['SEC'] * (self.cfg.p_secure_req_sec_max - self.cfg.p_secure_req_sec_min)),
            'URG': float(self.cfg.p_secure_req_urg_min + m_ctrl['URG'] * (self.cfg.p_secure_req_urg_max - self.cfg.p_secure_req_urg_min)),
            'NOR': float(self.cfg.p_secure_req_nor_min + m_ctrl['NOR'] * (self.cfg.p_secure_req_nor_max - self.cfg.p_secure_req_nor_min)),
        }
        n_ctrl = {
            'SEC': c(0.52 + 0.26 * alpha + 0.06 * beta + 0.10 * gamma, 0.38, 0.98),
            'URG': c(0.05 + 0.08 * alpha + 0.18 * beta + 0.03 * gamma, 0.02, 0.45),
            'NOR': c(0.26 + 0.08 * alpha + 0.12 * beta + 0.22 * gamma, 0.18, 0.78),
        }
        n_tgt = {ch: int(round(self.cfg.n_min + n_ctrl[ch] * float(self.cfg.n_max - self.cfg.n_min))) for ch in self.CHANNELS}
        return p_req, m_ctrl, n_ctrl, n_tgt

    def reset(self):
        self.txpool.reset()
        self.round_id = 0
        self.step_id = 0
        self.ep_return = 0.0
        self._last_miss_rate = {ch: 0.0 for ch in self.CHANNELS}
        self._last_gen_cnt = {ch: 0 for ch in self.CHANNELS}
        self._last_gen_mass = np.zeros((3,), dtype=np.float64)
        self._last_served_mass = np.zeros((3,), dtype=np.float64)
        self._last_pending_mass = np.ones((3,), dtype=np.float64)
        self._prev_chain = {"sec": 0.8, "lat": 0.5, "eff": 0.5}
        self._prev_exec = {
            "commit_success": 1.0,
            "committee_online_ratio": 1.0,
            "committee_honest_ratio": 1.0,
            "prepare_vote_ratio": 1.0,
            "commit_vote_ratio": 1.0,
            "certificate_signer_ratio": 1.0,
            "budget_utilization": 1.0,
            "cap_utilization": 1.0,
        }
        self._prev_channel_health = {ch: 0.55 for ch in self.CHANNELS}
        self._starvation_debt = {ch: 0.0 for ch in self.CHANNELS}
        self._last_selected_ch = 'NOR'
        self._pending_policy_decision_meta = {}
        if self.txpool_adapter is not None:
            self.sync_from_external_chain(now_round=0)
        else:
            # Build a small initial backlog without advancing time to the point where
            # transactions expire before the first learnable step.
            for _ in range(int(self.cfg.warmup_rounds)):
                self._generate_transactions(now_round=0)
        a, b, g, req, dbg = self._compute_global_preference(update_cache=True)
        return self._get_state(), np.ones((3,), dtype=np.float32)

    def step(self, action, policy_metadata: Optional[Dict[str, Any]] = None):
        self.step_id += 1
        now_round = int(self.round_id)
        policy_decision_meta = self._consume_policy_decision_metadata(policy_metadata)
        if self.txpool_adapter is not None:
            self.sync_from_external_chain(now_round=now_round)
        q0 = {ch: int(self.txpool.q_len(ch)) for ch in self.CHANNELS}
        incoming_gen_before = {ch: int(self._last_gen_cnt.get(ch, 0)) for ch in self.CHANNELS}
        incoming_total_before = float(max(1, sum(incoming_gen_before.values())))
        grace_map = self._overdue_grace_map()
        _, _, q_cnt_before, oldest_wait_before, mean_dims_before = self._pending_mass_and_stats(now_round=now_round)
        qr_before = self.txpool.queue_risk(
            now_round=int(now_round),
            max_scan=2000,
            grace_rounds=grace_map,
        )

        global_alpha, global_beta, global_gamma, global_req, dbg_pref = self._compute_global_preference(update_cache=True)
        candidate_profiles = self._compute_candidate_block_profiles(
            now_round=now_round,
            q_cnt=q_cnt_before,
            qr=qr_before,
            mean_dims=mean_dims_before,
        )
        candidate_n_targets = {
            ch: int(candidate_profiles[ch]["candidate_n"])
            for ch in self.CHANNELS
        }
        rho = self._resolve_effective_rho()
        execution_hints = self._current_execution_hints(now_round=now_round, rho=float(rho))
        priorities = self._compute_channel_pressure(
            q_cnt=q_cnt_before,
            oldest_wait=oldest_wait_before,
            mean_dims=mean_dims_before,
            qr=qr_before,
        )
        selector_dbg = self._build_selector_target(
            priorities=priorities,
            q_cnt=q_cnt_before,
            candidate_n_targets=candidate_n_targets,
            execution_hints=execution_hints,
            oldest_wait=oldest_wait_before,
            qr=qr_before,
        )
        oracle_ch = str(selector_dbg["oracle_ch"])
        selector_target_ch = str(selector_dbg["selector_target_ch"])
        req = str(selector_dbg["semantic_target_ch"])
        selector_pref_vals = np.asarray(selector_dbg["pref_probs"], dtype=np.float64)
        selector_pref_ch = str(selector_dbg["pref_ch"])
        selector_pref_gap = float(selector_dbg["pref_gap"])

        a = self._normalize_action(action)
        policy_sel_probs = np.asarray([float(a[0]), float(a[1]), float(a[2])], dtype=np.float64)
        policy_sel_probs = np.clip(policy_sel_probs, 1e-6, None)
        policy_sel_probs = policy_sel_probs / float(max(1e-12, np.sum(policy_sel_probs)))
        selector_target_probs = np.asarray(selector_dbg["selector_target_probs"], dtype=np.float64)
        selector_target_probs = np.clip(selector_target_probs, 1e-6, None)
        selector_target_probs = selector_target_probs / float(max(1e-12, np.sum(selector_target_probs)))
        semantic_online_gap = float(selector_dbg["selector_target_gap"])
        semantic_online_gate = float(
            np.clip(
                (semantic_online_gap - float(self.cfg.selector_online_semantic_gap_floor))
                / float(max(1e-6, 0.35 - float(self.cfg.selector_online_semantic_gap_floor))),
                0.0,
                1.0,
            )
        )
        policy_entropy = float(
            -np.sum(policy_sel_probs * np.log(np.clip(policy_sel_probs, 1e-6, None))) / math.log(float(len(self.CHANNELS)))
        )
        uncertainty_gate = float(np.clip(policy_entropy, 0.0, 1.0))
        bias_gate = float(np.clip(float(self.cfg.selector_online_semantic_logit_coef) / 1.25, 0.20, 1.40))
        semantic_online_mix_raw = float(
            min(
                float(self.cfg.selector_online_semantic_max_mix),
                float(self.cfg.selector_online_semantic_coef)
                * bias_gate
                * semantic_online_gate
                * (0.30 + 0.70 * uncertainty_gate),
            )
        )
        guidance_affects_execution = bool(getattr(self.cfg, "selector_guidance_affects_execution", False))
        semantic_online_mix = float(semantic_online_mix_raw if guidance_affects_execution else 0.0)
        semantic_bias_coef = float(semantic_online_mix)
        guided_sel_probs = (
            (1.0 - semantic_online_mix_raw) * policy_sel_probs
            + semantic_online_mix_raw * selector_target_probs
        )
        guided_sel_probs = np.clip(guided_sel_probs, 1e-6, None)
        guided_sel_probs = guided_sel_probs / float(max(1e-12, np.sum(guided_sel_probs)))
        execution_sel_probs = (
            (1.0 - semantic_online_mix) * policy_sel_probs
            + semantic_online_mix * selector_target_probs
        )
        execution_sel_probs = np.clip(execution_sel_probs, 1e-6, None)
        execution_sel_probs = execution_sel_probs / float(max(1e-12, np.sum(execution_sel_probs)))
        semantic_hard_gate = 0
        sel_scores = {'SEC': float(execution_sel_probs[0]), 'URG': float(execution_sel_probs[1]), 'NOR': float(execution_sel_probs[2])}
        main_ch = max(sel_scores, key=sel_scores.get)
        policy_decision_meta.update({
            "env_policy_sel_score_SEC": float(policy_sel_probs[0]),
            "env_policy_sel_score_URG": float(policy_sel_probs[1]),
            "env_policy_sel_score_NOR": float(policy_sel_probs[2]),
            "env_guided_sel_score_SEC": float(guided_sel_probs[0]),
            "env_guided_sel_score_URG": float(guided_sel_probs[1]),
            "env_guided_sel_score_NOR": float(guided_sel_probs[2]),
            "env_final_sel_score_SEC": float(execution_sel_probs[0]),
            "env_final_sel_score_URG": float(execution_sel_probs[1]),
            "env_final_sel_score_NOR": float(execution_sel_probs[2]),
            "env_selected_ch": str(main_ch),
            "env_selector_target_ch": str(selector_target_ch),
            "env_selector_online_semantic_mix": float(semantic_online_mix),
            "env_selector_online_semantic_mix_raw": float(semantic_online_mix_raw),
            "env_selector_guidance_mode": "online_guided" if float(semantic_online_mix) > 1e-9 else "policy_only",
        })
        selected_profile = dict(candidate_profiles[main_ch])
        alpha = float(selected_profile["alpha"])
        beta = float(selected_profile["beta"])
        gamma = float(selected_profile["gamma"])
        block_pref_ch = str(selected_profile["pref_ch"])
        block_pref_gap = float(selected_profile["pref_gap"])
        stage2_plan = self._compute_main_channel_plan(
            main_ch=str(main_ch),
            alpha=float(alpha),
            beta=float(beta),
            gamma=float(gamma),
            q0=q0,
            qr_before=qr_before,
            priorities=priorities,
            rho=float(rho),
        )
        p_req = dict(stage2_plan["p_req"])
        m_ctrl = dict(stage2_plan["m_ctrl"])
        n_ctrl = dict(stage2_plan["n_ctrl"])
        n_tgt = dict(stage2_plan["n_tgt"])
        m_req = dict(stage2_plan["m_req"])
        pressure = dict(stage2_plan["pressure"])
        config_pref_vals = np.asarray(stage2_plan["pref_probs"], dtype=np.float64)
        config_pref_ch = str(stage2_plan["pref_ch"])
        config_pref_gap = float(stage2_plan["pref_gap"])
        n_span = float(max(1.0, self.cfg.n_max - self.cfg.n_min))
        m_goal = dict(stage2_plan["m_goal"])
        n_goal = dict(stage2_plan["n_goal"])
        n_goal_semantic = dict(stage2_plan["n_goal_semantic"])
        n_goal_cap = dict(stage2_plan["n_goal_cap"])

        shared_mn_action = bool(getattr(self.cfg, "shared_mn_action", False))
        deployable_action_space = bool(self._uses_deployable_action_space())
        proposal_m = None
        proposal_n = None
        action_m_level = None
        action_n_level = None
        if shared_mn_action:
            action_m_level = float(np.clip(a[3], 0.0, 1.0))
            action_n_level = float(np.clip(a[4], 0.0, 1.0))
            m_raw = {ch: 0 for ch in self.CHANNELS}
            n_raw = {ch: 0 for ch in self.CHANNELS}
        else:
            # decode per-channel configs
            m_raw = {
                'SEC': self._decode_int(a[3], self.cfg.m_min, self.cfg.m_max),
                'URG': self._decode_int(a[5], self.cfg.m_min, self.cfg.m_max),
                'NOR': self._decode_int(a[7], self.cfg.m_min, self.cfg.m_max),
            }
            n_raw = {
                'SEC': self._decode_int(a[4], self.cfg.n_min, self.cfg.n_max),
                'URG': self._decode_int(a[6], self.cfg.n_min, self.cfg.n_max),
                'NOR': self._decode_int(a[8], self.cfg.n_min, self.cfg.n_max),
            }

        q_total_before = float(max(1, sum(q_cnt_before.values())))
        if shared_mn_action:
            if deployable_action_space:
                selected_m_exec = int(self._decode_execution_committee_size(action_m_level))
                selected_m = int(selected_m_exec)
                proposal_m = int(selected_m_exec)
                m_map = {ch: 0 for ch in self.CHANNELS}
                m_map[main_ch] = int(selected_m_exec)
                selected_n_exec, execution_n_budget_cap = self._decode_execution_budget_n(
                    action_n_level,
                    ch=str(main_ch),
                    committee_size=int(selected_m_exec),
                    rho=float(rho),
                )
                proposal_n = int(selected_n_exec)
                selected_n = int(selected_n_exec)
            else:
                proposal_m = self._decode_int(action_m_level, self.cfg.m_min, self.cfg.m_max)
                proposal_n = self._decode_int(action_n_level, self.cfg.n_min, self.cfg.n_max)
                selected_m = int(proposal_m)
                if main_ch == 'SEC' and bool(self.cfg.hard_enforce_sec):
                    selected_m = int(max(selected_m, m_req['SEC']))
                if main_ch == 'URG' and bool(self.cfg.hard_enforce_urg):
                    selected_m = int(max(selected_m, m_req['URG']))
                if main_ch == 'NOR' and bool(self.cfg.hard_enforce_nor):
                    selected_m = int(max(selected_m, m_req['NOR']))
                m_map = {ch: 0 for ch in self.CHANNELS}
                m_map[main_ch] = int(selected_m)
                selected_n = int(proposal_n)
                goal_delta_cfg = None
                if main_ch == 'SEC' and bool(getattr(self.cfg, "sec_goal_delta_action", True)):
                    goal_delta_cfg = (
                        float(self.cfg.sec_goal_delta_ratio),
                        float(self.cfg.sec_goal_delta_floor),
                        float(self.cfg.sec_goal_delta_max_span),
                    )
                elif main_ch == 'URG' and bool(getattr(self.cfg, "urg_goal_delta_action", True)):
                    goal_delta_cfg = (
                        float(self.cfg.urg_goal_delta_ratio),
                        float(self.cfg.urg_goal_delta_floor),
                        float(self.cfg.urg_goal_delta_max_span),
                    )
                elif main_ch == 'NOR' and bool(getattr(self.cfg, "nor_goal_delta_action", True)):
                    goal_delta_cfg = (
                        float(self.cfg.nor_goal_delta_ratio),
                        float(self.cfg.nor_goal_delta_floor),
                        float(self.cfg.nor_goal_delta_max_span),
                    )
                if goal_delta_cfg is not None:
                    goal_ratio, goal_floor, goal_max_span = goal_delta_cfg
                    goal_center = float(n_goal[main_ch])
                    goal_span = float(min(
                        goal_max_span,
                        max(
                            goal_floor,
                            goal_ratio * max(1.0, goal_center),
                        ),
                    ))
                    goal_delta = float(2.0 * action_n_level - 1.0)
                    selected_n = int(np.clip(
                        round(goal_center + goal_delta * goal_span),
                        self.cfg.n_min,
                        self.cfg.n_max,
                    ))
                    proposal_n = int(selected_n)
            n_cfg = {ch: 0 for ch in self.CHANNELS}
            n_cfg[main_ch] = int(selected_n)
        else:
            m_map = dict(m_raw)
            if bool(self.cfg.hard_enforce_sec):
                m_map['SEC'] = int(max(m_map['SEC'], m_req['SEC']))
            if bool(self.cfg.hard_enforce_urg):
                m_map['URG'] = int(max(m_map['URG'], m_req['URG']))
            if bool(self.cfg.hard_enforce_nor):
                m_map['NOR'] = int(max(m_map['NOR'], m_req['NOR']))
            n_cfg = dict(n_raw)
        if bool(getattr(self.cfg, "align_execution_budget", False)):
            m_exec_map = {
                ch: (
                    int(m_map[ch])
                    if deployable_action_space
                    else int(self._effective_execution_committee_size(int(m_map[ch])))
                )
                if int(m_map[ch]) > 0 else 0
                for ch in self.CHANNELS
            }
            exec_m_bound_min, exec_m_bound_max = self._execution_committee_bounds()
            exec_m_min = float(exec_m_bound_min)
            exec_m_max = float(exec_m_bound_max)
            m_req_eff = {
                ch: int(self._effective_execution_committee_size(int(m_req[ch])))
                for ch in self.CHANNELS
            }
            m_goal_eff = {
                ch: int(self._effective_execution_committee_size(int(m_goal[ch])))
                for ch in self.CHANNELS
            }
        else:
            m_exec_map = {ch: int(m_map[ch]) for ch in self.CHANNELS}
            exec_m_min = float(self.cfg.m_min)
            exec_m_max = float(self.cfg.m_max)
            m_req_eff = {ch: int(m_req[ch]) for ch in self.CHANNELS}
            m_goal_eff = {ch: int(m_goal[ch]) for ch in self.CHANNELS}
        selected_n_raw = int(n_cfg[main_ch])
        execution_n_budget_cap = (
            int(self._execution_n_budget_cap_from_committee(str(main_ch), int(m_map[main_ch]), float(rho)))
            if deployable_action_space and int(m_map[main_ch]) > 0
            else self._execution_n_budget_cap(main_ch, int(m_map[main_ch]), float(rho))
        )
        if execution_n_budget_cap is not None and not deployable_action_space:
            n_cfg[main_ch] = int(np.clip(
                min(int(n_cfg[main_ch]), int(execution_n_budget_cap)),
                self.cfg.n_min,
                self.cfg.n_max,
            ))
        n_used = {ch: 0 for ch in self.CHANNELS}
        n_used[main_ch] = int(min(int(n_cfg[main_ch]), int(q0[main_ch])))
        policy_decision_meta.update({
            "selected_ch": str(main_ch),
            "selected_m": int(m_map[main_ch]),
            "selected_m_exec": int(m_exec_map[main_ch]),
            "selected_n": int(n_cfg[main_ch]),
            "selected_n_raw": int(selected_n_raw),
            "selected_n_used": int(n_used[main_ch]),
            "selected_n_goal": int(n_goal[main_ch]),
            "external_n_budget_cap": int(execution_n_budget_cap) if execution_n_budget_cap is not None else 0,
        })

        # serve ONE selected channel this round
        popped_map = {ch: [] for ch in self.CHANNELS}
        res_ch = {ch: {"S": 0.0, "D": 0.0, "E": 0.0, "t_cons": 0.0, "e_cons": 0.0, "commit": 0} for ch in self.CHANNELS}
        picked = self.txpool.select_for_block(ch=main_ch, n_used=int(n_used[main_ch]), now_round=now_round)
        popped_map[main_ch] = list(picked)
        self._notify_external_block_selected(
            round_id=now_round,
            main_ch=main_ch,
            selected_m=int(m_map[main_ch]),
            selected_n=int(n_cfg[main_ch]),
            used_n=int(n_used[main_ch]),
            txs=list(picked),
            decision_meta=policy_decision_meta,
        )
        if int(n_used[main_ch]) > 0:
            res_ch[main_ch] = self._run_consensus_round(
                main_ch=main_ch,
                selected_m=int(m_map[main_ch]),
                selected_n=int(n_cfg[main_ch]),
                used_n=int(n_used[main_ch]),
                picked=list(picked),
                rho=float(rho),
                now_round=int(now_round),
                decision_meta=policy_decision_meta,
            )
        T_conf = {ch: float(res_ch[ch].get('t_cons', 0.0)) for ch in self.CHANNELS}

        missed_now = self.txpool.drop_expired(now_round=now_round, grace_rounds=grace_map)
        served_cnt = {ch: int(len(popped_map.get(ch, []))) for ch in self.CHANNELS}
        pool_after = {ch: int(self.txpool.q_len(ch)) for ch in self.CHANNELS}
        missed_rate = {}
        qr_after = self.txpool.queue_risk(
            now_round=int(now_round),
            max_scan=2000,
            grace_rounds=grace_map,
        )
        _, _, q_cnt_after_now, oldest_wait_after, _ = self._pending_mass_and_stats(now_round=now_round)
        overdue_live_before = {
            ch: int(round(float(q0[ch]) * float(qr_before.get(ch, {}).get("overdue_frac", 0.0))))
            for ch in self.CHANNELS
        }
        overdue_live_cnt = {
            ch: int(round(float(pool_after[ch]) * float(qr_after.get(ch, {}).get("overdue_frac", 0.0))))
            for ch in self.CHANNELS
        }
        for ch in self.CHANNELS:
            missed_cnt = float(missed_now.get(ch, 0))
            popped_cnt = float(len(popped_map.get(ch, [])))
            remain_cnt = float(self.txpool.q_len(ch))
            denom = max(1.0, missed_cnt + popped_cnt + remain_cnt)
            missed_rate[ch] = float(np.clip(missed_cnt / denom, 0.0, 1.0))
        self._last_miss_rate = dict(missed_rate)

        phi_main = 0.0
        cost_main = 0.0
        lat_ref = float(max(1e-6, self.cfg.lat_ref))
        eng_ref = float(max(1e-6, self.cfg.eng_ref))
        waste_pen = {}
        tmax = {'SEC': float(self.cfg.tmax_sec), 'URG': float(self.cfg.tmax_urg), 'NOR': float(self.cfg.tmax_nor)}
        oldest_wait = dict(oldest_wait_before)

        for ch in self.CHANNELS:
            waste = float(max(0.0, n_cfg[ch] - q0[ch])) / float(max(1.0, self.cfg.n_max - self.cfg.n_min))
            waste_pen[ch] = float(self.cfg.lambda_clip) * waste

        S = float(res_ch[main_ch].get('S', 0.0))
        L = float(1.0 / (1.0 + T_conf[main_ch] / lat_ref)) if n_used[main_ch] > 0 else 0.0
        eta = float(res_ch[main_ch].get('E', 0.0))
        if not (0.0 <= eta <= 1.0):
            eta = float(1.0 / (1.0 + float(res_ch[main_ch].get('e_cons', 0.0)) / eng_ref))
        utility_profile = {
            'SEC': np.asarray([0.60, 0.25, 0.15], dtype=np.float64),
            'URG': np.asarray([0.15, 0.70, 0.15], dtype=np.float64),
            'NOR': np.asarray([0.20, 0.25, 0.55], dtype=np.float64),
        }
        utility_global_w = np.asarray([alpha, beta, gamma], dtype=np.float64)
        utility_global_w = utility_global_w / float(max(1e-12, np.sum(utility_global_w)))
        ch_w = utility_profile[main_ch]
        phi_global = float(utility_global_w[0] * S + utility_global_w[1] * L + utility_global_w[2] * eta)
        phi_channel = float(ch_w[0] * S + ch_w[1] * L + ch_w[2] * eta)
        phi_main = float(phi_global)

        queue_cost = float(self.cfg.queue_penalty) * float(q0[main_ch]) / float(max(1.0, self.cfg.max_txpool_capacity))
        age_cost = float(self.cfg.lambda_age) * float(qr_before.get(main_ch, {}).get('age_norm_mean', 0.0))
        overdue_cost = float(self.cfg.lambda_overdue) * (
            float(qr_before.get(main_ch, {}).get('overdue_frac', 0.0))
            + 0.50 * float(qr_before.get(main_ch, {}).get('stale_frac', 0.0))
        )
        secure_fail_cost = float(self.cfg.lambda_secure_fail) * float(max(0.0, p_req[main_ch] - S))
        m_over = float(max(0.0, m_exec_map[main_ch] - m_req_eff[main_ch])) / float(max(1.0, exec_m_max - exec_m_min))
        m_under = float(max(0.0, m_req_eff[main_ch] - m_exec_map[main_ch])) / float(max(1.0, exec_m_max - exec_m_min))
        cost_main = float(queue_cost + age_cost + overdue_cost + secure_fail_cost + self.cfg.lambda_m_over * m_over + self.cfg.lambda_m_under * m_under + waste_pen[main_ch] + self.cfg.miss_penalty * missed_rate[main_ch])

        # selection alignment: reward if RL chooses the aged-priority channel
        priority_probs = np.asarray(selector_dbg["oracle_probs"], dtype=np.float64)
        selector_target_probs = np.asarray(selector_dbg["selector_target_probs"], dtype=np.float64)
        semantic_target_probs = np.asarray(selector_dbg["semantic_target_probs"], dtype=np.float64)
        selector_support_probs = np.asarray(selector_dbg.get("selector_support_probs", selector_dbg["oracle_probs"]), dtype=np.float64)
        selector_support_probs = selector_support_probs / float(max(1e-12, np.sum(selector_support_probs)))
        semantic_target_ch = str(self.CHANNELS[int(np.argmax(semantic_target_probs))])
        target_ch = str(selector_target_ch)
        target_idx = int(np.argmax(selector_target_probs))
        main_idx = ['SEC', 'URG', 'NOR'].index(main_ch)
        demand_margin = float(selector_target_probs[main_idx] - np.max(np.delete(selector_target_probs, main_idx)))
        oracle_pressure = float(priorities[oracle_ch])
        selected_pressure = float(priorities[main_ch])
        selected_target_prob = float(selector_target_probs[main_idx])
        target_prob = float(np.max(selector_target_probs))
        second_target_prob = float(np.partition(selector_target_probs, -2)[-2])
        selector_margin = float(target_prob - second_target_prob)
        target_support = float(selector_support_probs[target_idx])
        target_support_floor = float(self.cfg.selector_target_support_reward_floor)
        target_support_gate = float(
            np.clip(
                (target_support - target_support_floor) / float(max(1e-6, 1.0 - target_support_floor)),
                0.0,
                1.0,
            )
        )
        mismatch_target_scale = {
            'SEC': 1.0 + float(self.cfg.selector_target_mismatch_sec_bonus),
            'URG': 1.0,
            'NOR': 1.0 + float(self.cfg.selector_target_mismatch_nor_bonus),
        }[target_ch]
        mismatch_gate = float(target_support_gate * (0.35 + 0.65 * selector_margin))
        select_target_scale = {'SEC': 1.12, 'URG': 1.00, 'NOR': 1.18}[target_ch]
        select_align_reward = float(self.cfg.reward_select_align_scale) * float(self.cfg.lambda_select_align) * select_target_scale * float(
            1.35 * (selected_target_prob - (1.0 / 3.0))
            - 0.90 * max(0.0, target_prob - selected_target_prob)
        )
        if main_ch == target_ch:
            select_align_reward += float(self.cfg.reward_select_align_scale) * float(self.cfg.lambda_select_align) * float(0.20 + 0.80 * selector_margin)
            if main_ch == 'SEC':
                select_align_reward += float(self.cfg.reward_select_align_scale) * float(self.cfg.sec_select_target_bonus) * float(0.35 + 0.65 * selector_margin)
        else:
            mismatch_penalty = float(self.cfg.reward_select_align_scale) * float(self.cfg.selector_target_mismatch_penalty) * mismatch_target_scale * mismatch_gate * float(
                0.20 + 0.80 * max(selector_margin, target_prob - selected_target_prob)
            )
            select_align_reward -= mismatch_penalty
        selected_pref_prob = float(selector_pref_vals[main_idx])
        best_pref_prob = float(np.max(selector_pref_vals))
        pref_target_scale = {'SEC': 1.10, 'URG': 1.00, 'NOR': 1.16}[selector_pref_ch]
        pref_align_base = float(self.cfg.reward_pref_align_scale) * float(self.cfg.lambda_pref_align) * float(
            1.20 * (selected_pref_prob - (1.0 / 3.0))
            - 0.75 * max(0.0, best_pref_prob - selected_pref_prob)
        )
        pref_weight = float(max(0.0, 1.0 - 0.70 * float(selector_dbg["override_strength"])))
        pref_align_reward = float(pref_weight * pref_target_scale * pref_align_base)
        if main_ch == selector_pref_ch:
            pref_align_reward += pref_weight * float(self.cfg.reward_pref_align_scale) * float(self.cfg.lambda_pref_align) * float(0.10 + 0.60 * selector_pref_gap)
            if main_ch == 'SEC':
                pref_align_reward += pref_weight * float(self.cfg.reward_pref_align_scale) * float(self.cfg.sec_pref_target_bonus) * float(0.30 + 0.70 * selector_pref_gap)

        main_overdue_before = float(overdue_live_before[main_ch])
        serve_ratio = float(n_used[main_ch]) / float(max(1, q0[main_ch]))
        overdue_relief = float(min(float(n_used[main_ch]), main_overdue_before)) / float(max(1.0, main_overdue_before))
        service_scale = float(self.cfg.sec_service_reward_scale) if main_ch == 'SEC' else 1.0
        pressure_service_reward = service_scale * float(self.cfg.lambda_service_pressure) * float(0.5 + pressure[main_ch]) * float(0.55 * serve_ratio + 0.45 * overdue_relief)
        if main_ch != target_ch:
            pressure_service_reward *= float(
                max(
                    0.20,
                    1.0 - float(self.cfg.pressure_service_mismatch_dampen) * mismatch_target_scale * mismatch_gate,
                )
            )

        total_pool_before = float(max(1, sum(q0.values())))
        total_pool_after = float(max(1, sum(pool_after.values())))
        max_backlog_share_before = float(max(float(q0[ch]) / total_pool_before for ch in self.CHANNELS))
        max_backlog_share_after = float(max(float(pool_after[ch]) / total_pool_after for ch in self.CHANNELS))
        avg_overdue_before = float(np.mean([float(qr_before.get(ch, {}).get("overdue_frac", 0.0)) for ch in self.CHANNELS]))
        avg_overdue_after = float(np.mean([float(qr_after.get(ch, {}).get("overdue_frac", 0.0)) for ch in self.CHANNELS]))
        worst_overdue_before = float(max(float(qr_before.get(ch, {}).get("overdue_frac", 0.0)) for ch in self.CHANNELS))
        worst_overdue_after = float(max(float(qr_after.get(ch, {}).get("overdue_frac", 0.0)) for ch in self.CHANNELS))
        worst_wait_before = float(max(float(oldest_wait_before[ch]) / max(1.0, tmax[ch]) for ch in self.CHANNELS))
        worst_wait_after = float(max(float(oldest_wait_after[ch]) / max(1.0, tmax[ch]) for ch in self.CHANNELS))
        target_queue_share_before = float(q0[target_ch]) / total_pool_before
        target_queue_share_after = float(pool_after[target_ch]) / total_pool_after
        target_overdue_before = float(qr_before.get(target_ch, {}).get("overdue_frac", 0.0)) + 0.50 * float(qr_before.get(target_ch, {}).get("stale_frac", 0.0))
        target_overdue_after = float(qr_after.get(target_ch, {}).get("overdue_frac", 0.0)) + 0.50 * float(qr_after.get(target_ch, {}).get("stale_frac", 0.0))
        target_wait_before = float(oldest_wait_before[target_ch]) / max(1.0, tmax[target_ch])
        target_wait_after = float(oldest_wait_after[target_ch]) / max(1.0, tmax[target_ch])
        selected_queue_share_before = float(q0[main_ch]) / total_pool_before
        selected_queue_share_after = float(pool_after[main_ch]) / total_pool_after
        selected_overdue_before = float(qr_before.get(main_ch, {}).get("overdue_frac", 0.0)) + 0.50 * float(qr_before.get(main_ch, {}).get("stale_frac", 0.0))
        selected_overdue_after = float(qr_after.get(main_ch, {}).get("overdue_frac", 0.0)) + 0.50 * float(qr_after.get(main_ch, {}).get("stale_frac", 0.0))
        selected_wait_before = float(oldest_wait_before[main_ch]) / max(1.0, tmax[main_ch])
        selected_wait_after = float(oldest_wait_after[main_ch]) / max(1.0, tmax[main_ch])
        sec_queue_share_before = float(q0['SEC']) / total_pool_before
        sec_queue_share_after = float(pool_after['SEC']) / total_pool_after
        sec_overdue_before = float(qr_before.get('SEC', {}).get("overdue_frac", 0.0)) + 0.50 * float(qr_before.get('SEC', {}).get("stale_frac", 0.0))
        sec_overdue_after = float(qr_after.get('SEC', {}).get("overdue_frac", 0.0)) + 0.50 * float(qr_after.get('SEC', {}).get("stale_frac", 0.0))
        sec_wait_before = float(oldest_wait_before['SEC']) / max(1.0, tmax['SEC'])
        sec_wait_after = float(oldest_wait_after['SEC']) / max(1.0, tmax['SEC'])
        backlog_delta_reward = float(self.cfg.lambda_backlog_delta) * float(max_backlog_share_before - max_backlog_share_after)
        overdue_delta_reward = float(self.cfg.lambda_overdue_delta) * float(
            (avg_overdue_before - avg_overdue_after) + 0.60 * (worst_overdue_before - worst_overdue_after)
        )
        wait_delta_reward = float(self.cfg.lambda_wait_delta) * float(worst_wait_before - worst_wait_after)
        target_backlog_delta_reward = 0.30 * float(target_queue_share_before - target_queue_share_after)
        target_overdue_delta_reward = 0.85 * float(target_overdue_before - target_overdue_after)
        target_wait_delta_reward = 0.40 * float(target_wait_before - target_wait_after)
        selector_target_delta_reward = float(self.cfg.selector_target_delta_scale) * (
            target_backlog_delta_reward
            + target_overdue_delta_reward
            + target_wait_delta_reward
        )
        if main_ch == target_ch:
            selector_target_delta_reward *= float(1.0 + 0.35 * mismatch_gate)
        else:
            selector_target_delta_reward *= 0.25
        selected_backlog_delta_reward = 0.20 * float(selected_queue_share_before - selected_queue_share_after)
        selected_overdue_delta_reward = 0.55 * float(selected_overdue_before - selected_overdue_after)
        selected_wait_delta_reward = 0.30 * float(selected_wait_before - selected_wait_after)
        config_service_delta_reward = float(self.cfg.config_service_delta_scale) * (
            selected_backlog_delta_reward
            + selected_overdue_delta_reward
            + selected_wait_delta_reward
        )
        if main_ch == target_ch:
            config_service_delta_reward *= float(1.0 + 0.35 * pressure[main_ch] + 0.20 * mismatch_gate)
        else:
            config_service_delta_reward *= float(self.cfg.config_service_delta_mismatch_keep)
        sec_risk_before = float(np.clip(
            0.20 * sec_queue_share_before + 0.45 * sec_overdue_before + 0.35 * sec_wait_before,
            0.0,
            1.5,
        ))
        sec_risk_after = float(np.clip(
            0.20 * sec_queue_share_after + 0.45 * sec_overdue_after + 0.35 * sec_wait_after,
            0.0,
            1.5,
        ))
        sec_ignore_gate = float(
            np.clip(
                (sec_risk_before - float(self.cfg.sec_ignore_risk_floor)) / float(max(1e-6, 1.0 - float(self.cfg.sec_ignore_risk_floor))),
                0.0,
                1.0,
            )
        )
        sec_ignore_gate = float(sec_ignore_gate * sec_ignore_gate)
        sec_queue_relief = float(max(0.0, sec_queue_share_before - sec_queue_share_after))
        sec_overdue_relief = float(max(0.0, sec_overdue_before - sec_overdue_after))
        sec_wait_relief = float(max(0.0, sec_wait_before - sec_wait_after))
        sec_relief = float(np.clip(
            0.25 * sec_queue_relief + 0.45 * sec_overdue_relief + 0.30 * sec_wait_relief,
            0.0,
            1.0,
        ))
        sec_ignore_penalty = 0.0
        if main_ch != 'SEC':
            sec_ignore_penalty = float(self.cfg.sec_ignore_penalty_scale) * sec_ignore_gate * float(
                max(0.0, 1.0 - float(self.cfg.sec_ignore_relief_credit) * sec_relief)
            )
            if target_ch == 'SEC':
                sec_ignore_penalty *= float(1.0 + float(self.cfg.sec_ignore_target_boost))
            if selector_pref_ch == 'SEC':
                sec_ignore_penalty *= float(1.0 + float(self.cfg.sec_ignore_pref_boost))
            sec_ignore_penalty = float(min(sec_ignore_penalty, float(self.cfg.sec_ignore_penalty_cap)))

        m_range = float(max(1.0, exec_m_max - exec_m_min))
        n_range = float(max(1.0, self.cfg.n_max - self.cfg.n_min))
        pref_sorted = np.sort(config_pref_vals)
        pref_conf = float(pref_sorted[-1] - pref_sorted[-2])
        band_score = lambda x, lo, hi: float(
            np.clip(
                1.0 - abs(float(x) - 0.5 * (float(lo) + float(hi))) / max(1e-6, 0.5 * (float(hi) - float(lo))),
                -1.0,
                1.0,
            )
        )
        semantic_cfg_match = 0.0
        semantic_cfg_reward = 0.0
        semantic_order_reward = 0.0
        semantic_m_target = 0.0
        semantic_n_target = 0.0
        if shared_mn_action:
            m_hat_eff_sel = float(np.clip((float(m_exec_map[main_ch]) - exec_m_min) / m_range, 0.0, 1.0))
            n_hat_sel = float(np.clip((float(n_cfg[main_ch]) - self.cfg.n_min) / n_range, 0.0, 1.0))
            m_goal_hat_sel = float(np.clip((float(m_goal_eff[main_ch]) - exec_m_min) / m_range, 0.0, 1.0))
            n_goal_hat_sel = float(np.clip((float(n_goal[main_ch]) - self.cfg.n_min) / n_range, 0.0, 1.0))
            cfg_consistency = 1.0 - 1.10 * abs(m_hat_eff_sel - m_goal_hat_sel) - 1.10 * abs(n_hat_sel - n_goal_hat_sel)
            cfg_consistency = float(np.clip(cfg_consistency, -1.0, 1.0))
            n_gap_low = max(0.0, n_goal_hat_sel - n_hat_sel)
            n_gap_high = max(0.0, n_hat_sel - n_goal_hat_sel)
            m_gap_high = max(0.0, m_hat_eff_sel - m_goal_hat_sel)
            m_gap_low = max(0.0, m_goal_hat_sel - m_hat_eff_sel)
            shape_now = 0.5 * abs(m_hat_eff_sel - 0.5) + 0.5 * abs(n_hat_sel - 0.5)
            shape_goal = 0.5 * abs(m_goal_hat_sel - 0.5) + 0.5 * abs(n_goal_hat_sel - 0.5)
            spread_now = float(shape_now)
            active_diff_match = float(np.clip(1.0 - abs(shape_now - shape_goal), 0.0, 1.0))
            active_diff_reward = float(self.cfg.lambda_active_diff) * pref_conf * float(active_diff_match - 0.5)
            semantic_m_target = float(np.clip(m_ctrl[main_ch], 0.0, 1.0))
            semantic_n_target = float(np.clip(n_ctrl[main_ch], 0.0, 1.0))
            semantic_cfg_match = float(np.clip(
                1.0
                - 1.35 * abs(m_hat_eff_sel - semantic_m_target)
                - 1.35 * abs(n_hat_sel - semantic_n_target),
                -1.0,
                1.0,
            ))
            order_score = float(np.clip(
                1.0
                - 0.90 * abs(m_hat_eff_sel - semantic_m_target)
                - 0.90 * abs(n_hat_sel - semantic_n_target),
                -1.0,
                1.0,
            ))
            semantic_cfg_reward = float(self.cfg.lambda_semantic_cfg) * float(0.30 + pref_conf + 0.50 * pressure[main_ch]) * semantic_cfg_match
            semantic_order_reward = float(self.cfg.lambda_semantic_order) * float(order_score)
        else:
            m_hat = {ch: float(np.clip((float(m_raw[ch]) - self.cfg.m_min) / float(max(1.0, self.cfg.m_max - self.cfg.m_min)), 0.0, 1.0)) for ch in self.CHANNELS}
            m_hat_eff = {ch: float(np.clip((float(m_exec_map[ch]) - exec_m_min) / m_range, 0.0, 1.0)) for ch in self.CHANNELS}
            n_hat = {ch: float(np.clip((float(n_raw[ch]) - self.cfg.n_min) / n_range, 0.0, 1.0)) for ch in self.CHANNELS}
            m_goal_hat = {ch: float(np.clip((float(m_goal_eff[ch]) - exec_m_min) / m_range, 0.0, 1.0)) for ch in self.CHANNELS}
            n_goal_hat = {ch: float(np.clip((float(n_goal[ch]) - self.cfg.n_min) / n_range, 0.0, 1.0)) for ch in self.CHANNELS}
            if req == 'URG':
                other_m = 0.5 * (m_hat['SEC'] + m_hat['NOR'])
                other_n = 0.5 * (n_hat['SEC'] + n_hat['NOR'])
                cfg_consistency = 0.5 * ((other_m - m_hat['URG']) + (other_n - n_hat['URG']))
            elif req == 'SEC':
                other_m = 0.5 * (m_hat['URG'] + m_hat['NOR'])
                other_n = 0.5 * (n_hat['URG'] + n_hat['NOR'])
                cfg_consistency = 0.5 * ((m_hat['SEC'] - other_m) + (n_hat['SEC'] - other_n))
            else:
                m_mid = 1.0 - abs(m_hat['NOR'] - 0.5 * (m_hat['SEC'] + m_hat['URG']))
                n_mid = 1.0 - abs(n_hat['NOR'] - 0.5 * (n_hat['SEC'] + n_hat['URG']))
                cfg_consistency = 0.5 * (m_mid + n_mid) - 0.5
            cfg_consistency = float(np.clip(cfg_consistency, -1.0, 1.0))
            n_gap_low = max(0.0, n_goal_hat[main_ch] - n_hat[main_ch])
            n_gap_high = max(0.0, n_hat[main_ch] - n_goal_hat[main_ch])
            m_gap_high = max(0.0, m_hat_eff[main_ch] - m_goal_hat[main_ch])
            m_gap_low = max(0.0, m_goal_hat[main_ch] - m_hat_eff[main_ch])
            spread_now = float(np.std(list(m_hat.values())) + np.std(list(n_hat.values())))
            active_diff_reward = float(self.cfg.lambda_active_diff) * pref_conf * spread_now
        if shared_mn_action:
            if main_ch == 'SEC':
                pressure_cfg_match = 1.0 - 1.05 * n_gap_low - 0.60 * n_gap_high - 1.15 * m_gap_high - 0.75 * m_gap_low
            elif main_ch == 'URG':
                pressure_cfg_match = 1.0 - 1.00 * n_gap_low - 1.35 * n_gap_high - 0.80 * m_gap_high - 0.30 * m_gap_low
            else:
                pressure_cfg_match = 1.0 - 1.50 * n_gap_low - 0.25 * n_gap_high - 0.85 * m_gap_high - 0.25 * m_gap_low
        else:
            pressure_cfg_match = 1.0 - 1.35 * n_gap_low - 0.35 * n_gap_high - 0.95 * m_gap_high - 0.20 * m_gap_low
        pressure_cfg_match = float(np.clip(pressure_cfg_match, -1.0, 1.0))
        pressure_cfg_reward = float(self.cfg.lambda_pressure_cfg) * float(0.35 + pressure[main_ch]) * pressure_cfg_match

        clip_pen = 0.0
        goal_overshoot_pen = 0.0
        n_overalloc_pen = 0.0
        n_overalloc_ref_used = 0.0
        n_overalloc_excess_used = 0.0
        n_overalloc_pen_excess_used = 0.0
        n_utilization_used = float(n_used[main_ch]) / float(max(1, int(n_cfg[main_ch])))
        clip_ref_used = 0.0
        goal_ref_used = 0.0
        clip_scale_used = 1.0
        goal_overshoot_scale_used = 1.0
        if shared_mn_action:
            queue_ref_raw = (
                float(q0[main_ch])
                + 0.60 * float(self._last_gen_cnt.get(main_ch, 0))
                + 0.80 * float(overdue_live_before[main_ch])
            )
            clip_floor_mix = {
                'SEC': float(self.cfg.clip_goal_floor_mix_sec),
                'URG': float(self.cfg.clip_goal_floor_mix_urg),
                'NOR': float(self.cfg.clip_goal_floor_mix_nor),
            }[main_ch]
            clip_ref = max(queue_ref_raw, clip_floor_mix * float(n_goal[main_ch]))
            clip_scale = {
                'SEC': float(self.cfg.lambda_clip_sec_scale),
                'URG': float(self.cfg.lambda_clip_urg_scale),
                'NOR': float(self.cfg.lambda_clip_nor_scale),
            }[main_ch]
            excess = max(0.0, float(n_cfg[main_ch]) - clip_ref)
            clip_pen = float(self.cfg.lambda_clip) * clip_scale * excess
            goal_slack = {
                'SEC': float(self.cfg.goal_overshoot_slack_sec),
                'URG': float(self.cfg.goal_overshoot_slack_urg),
                'NOR': float(self.cfg.goal_overshoot_slack_nor),
            }[main_ch]
            goal_scale = {
                'SEC': float(self.cfg.lambda_goal_overshoot_sec_scale),
                'URG': float(self.cfg.lambda_goal_overshoot_urg_scale),
                'NOR': float(self.cfg.lambda_goal_overshoot_nor_scale),
            }[main_ch]
            goal_ref = float(n_goal[main_ch]) + goal_slack * float(n_span)
            goal_overshoot_pen = float(self.cfg.lambda_goal_overshoot) * goal_scale * max(0.0, float(n_cfg[main_ch]) - goal_ref)
            clip_ref_used = float(clip_ref)
            goal_ref_used = float(goal_ref)
            clip_scale_used = float(clip_scale)
            goal_overshoot_scale_used = float(goal_scale)
        else:
            for ch in self.CHANNELS:
                queue_ref = (
                    float(q0[ch])
                    + 0.60 * float(self._last_gen_cnt.get(ch, 0))
                    + 0.80 * float(overdue_live_before[ch])
                )
                excess = max(0.0, float(n_cfg[ch]) - queue_ref)
                clip_pen += float(self.cfg.lambda_clip) * excess

        n_overalloc_ref = max(
            float(n_used[main_ch]),
            float(q0[main_ch])
            + float(self.cfg.n_overalloc_arrival_mix) * float(self._last_gen_cnt.get(main_ch, 0))
            + float(self.cfg.n_overalloc_overdue_mix) * float(overdue_live_before[main_ch]),
        )
        n_overalloc_excess = max(
            0.0,
            float(n_cfg[main_ch]) - n_overalloc_ref - float(self.cfg.n_overalloc_min_excess),
        )
        n_overalloc_pen_excess = min(
            n_overalloc_excess,
            max(1.0, 0.75 * float(n_span)),
        )
        if n_overalloc_excess > 0.0:
            overalloc_scale = {
                'SEC': float(self.cfg.lambda_n_overalloc_sec_scale),
                'URG': float(self.cfg.lambda_n_overalloc_urg_scale),
                'NOR': float(self.cfg.lambda_n_overalloc_nor_scale),
            }[main_ch]
            util_gap = max(0.0, float(self.cfg.n_overalloc_util_floor) - n_utilization_used)
            n_overalloc_pen = (
                float(self.cfg.lambda_n_overalloc)
                * overalloc_scale
                * n_overalloc_pen_excess
                * (0.35 + util_gap)
            )
        n_overalloc_ref_used = float(n_overalloc_ref)
        n_overalloc_excess_used = float(n_overalloc_excess)
        n_overalloc_pen_excess_used = float(n_overalloc_pen_excess)

        # hard and soft anti-starvation aging penalties on ALL channels.
        # During the first few steps of an episode, reduce the penalty so the
        # policy can explore before the environment enters full starvation mode.
        age_hard_pen_global = 0.0
        age_soft_pen_global = 0.0
        age_scale = 0.0 if int(self.step_id) <= int(self.cfg.startup_grace_steps) else 1.0
        for ch in self.CHANNELS:
            ow = float(oldest_wait_after[ch])
            overdue_frac = float(qr_after.get(ch, {}).get('overdue_frac', 0.0))
            stale_frac = float(qr_after.get(ch, {}).get('stale_frac', 0.0))
            age_soft_pen_global += age_scale * float(self.cfg.lambda_starve_soft) * (
                0.70 * float(ow / max(1.0, tmax[ch])) + 0.30 * overdue_frac
            )
            if ow > float(tmax[ch]):
                age_hard_pen_global += age_scale * float(self.cfg.lambda_starve_hard) * (
                    0.70 * float((ow - float(tmax[ch])) / max(1.0, tmax[ch] + grace_map[ch]))
                    + 0.30 * stale_frac
                )
        age_focus_mismatch_keep = 1.0 if main_ch == target_ch else float(self.cfg.age_penalty_focus_mismatch_keep)
        age_focus_wait = float(oldest_wait_after[target_ch])
        age_focus_overdue = float(qr_after.get(target_ch, {}).get('overdue_frac', 0.0))
        age_focus_stale = float(qr_after.get(target_ch, {}).get('stale_frac', 0.0))
        age_soft_pen_focus = age_scale * age_focus_mismatch_keep * float(self.cfg.lambda_starve_soft) * (
            0.70 * float(age_focus_wait / max(1.0, tmax[target_ch])) + 0.30 * age_focus_overdue
        )
        age_hard_pen_focus = 0.0
        if age_focus_wait > float(tmax[target_ch]):
            age_hard_pen_focus = age_scale * age_focus_mismatch_keep * float(self.cfg.lambda_starve_hard) * (
                0.70 * float((age_focus_wait - float(tmax[target_ch])) / max(1.0, tmax[target_ch] + grace_map[target_ch]))
                + 0.30 * age_focus_stale
            )
        age_soft_pen = (
            float(self.cfg.age_penalty_global_residual_scale) * age_soft_pen_global
            + float(self.cfg.age_penalty_focus_scale) * age_soft_pen_focus
        )
        age_hard_pen = (
            float(self.cfg.age_penalty_global_residual_scale) * age_hard_pen_global
            + float(self.cfg.age_penalty_focus_scale) * age_hard_pen_focus
        )

        throughput_bonus_scale = {
            'SEC': float(self.cfg.throughput_bonus_sec_scale),
            'URG': float(self.cfg.throughput_bonus_urg_scale),
            'NOR': float(self.cfg.throughput_bonus_nor_scale),
        }[main_ch]
        throughput_bonus = (
            0.50
            * float(self.cfg.throughput_bonus)
            * throughput_bonus_scale
            * float(math.log1p(float(n_used[main_ch])))
        )
        reward_unscaled = float(phi_main - cost_main)
        reward_system_base = (
            float(self.cfg.reward_scale) * reward_unscaled
            + throughput_bonus
        )
        reward_system_delta = (
            backlog_delta_reward
            + overdue_delta_reward
            + wait_delta_reward
        )
        reward_system_penalty = (
            clip_pen
            + goal_overshoot_pen
            + n_overalloc_pen
            + age_soft_pen
            + age_hard_pen
        )
        reward_system_signal = (
            float(self.cfg.reward_system_base_scale) * reward_system_base
            + float(self.cfg.reward_system_delta_scale) * reward_system_delta
        )
        reward_cfg_proxy_raw = (
            float(self.cfg.reward_cfg_consistency_scale) * float(self.cfg.lambda_cfg_consistency) * cfg_consistency
            + float(self.cfg.reward_pressure_cfg_scale) * pressure_cfg_reward
            + float(self.cfg.reward_semantic_cfg_scale) * semantic_cfg_reward
            + float(self.cfg.reward_semantic_order_scale) * semantic_order_reward
            + float(self.cfg.reward_pressure_service_scale) * pressure_service_reward
            + float(self.cfg.reward_active_diff_scale) * active_diff_reward
            + config_service_delta_reward
        )
        target_match_scale = {
            'SEC': 1.0 + float(self.cfg.selector_target_mismatch_sec_bonus),
            'URG': 1.0,
            'NOR': 1.0 + float(self.cfg.selector_target_mismatch_nor_bonus),
        }[target_ch]
        target_match_reward = float(self.cfg.reward_select_align_scale) * float(self.cfg.selector_target_match_bonus) * target_match_scale * (
            (0.21 + 0.88 * mismatch_gate) if main_ch == target_ch else -(0.26 + 0.84 * mismatch_gate)
        )
        reward_match = float(select_align_reward + pref_align_reward + target_match_reward)
        reward_system_positive = float(max(0.0, reward_system_signal))
        reward_system_negative = float(min(0.0, reward_system_signal))
        reward_proxy_positive = float(max(0.0, reward_cfg_proxy_raw))
        reward_proxy_negative = float(min(0.0, reward_cfg_proxy_raw))
        cfg_gate_scale = {'SEC': 1.10, 'URG': 1.45, 'NOR': 0.95}[target_ch]
        cfg_gate_floor = {
            'SEC': max(0.10, float(self.cfg.selector_target_cfg_gate_floor) * 0.90),
            'URG': max(0.05, float(self.cfg.selector_target_cfg_gate_floor) * 0.45),
            'NOR': min(0.30, max(float(self.cfg.selector_target_cfg_gate_floor), float(self.cfg.selector_target_cfg_gate_floor) * 1.10)),
        }[target_ch]
        reward_cfg_gate = 1.0
        if main_ch != target_ch:
            reward_cfg_gate = float(
                max(
                    cfg_gate_floor,
                    1.0 - float(self.cfg.selector_target_cfg_gate_dampen) * cfg_gate_scale * mismatch_target_scale * mismatch_gate,
                )
            )
        sec_target_relief_gate = 0.0
        if main_ch == 'SEC' and target_ch == 'SEC':
            sec_target_relief_gate = float(
                np.clip(
                    target_support_gate * (0.35 + 0.65 * selector_margin),
                    0.0,
                    1.0,
                )
            )
        system_negative_keep = float(
            np.clip(
                1.0 - float(self.cfg.sec_target_system_negative_relief) * sec_target_relief_gate,
                0.20,
                1.0,
            )
        )
        proxy_negative_keep = float(
            np.clip(
                1.0 - float(self.cfg.sec_target_proxy_negative_relief) * sec_target_relief_gate,
                0.30,
                1.0,
            )
        )
        system_penalty_keep = float(
            np.clip(
                1.0 - float(self.cfg.sec_target_penalty_relief) * sec_target_relief_gate,
                0.35,
                1.0,
            )
        )
        reward_config = float(self.cfg.reward_config_scale) * (
            float(reward_cfg_gate) * (reward_system_positive + reward_proxy_positive)
            + (system_negative_keep * reward_system_negative + proxy_negative_keep * reward_proxy_negative)
            - float(self.cfg.reward_system_penalty_scale) * system_penalty_keep * reward_system_penalty
        )
        reward_selector = float(self.cfg.reward_selector_scale) * (
            reward_match + selector_target_delta_reward
        )
        reward_selector -= float(sec_ignore_penalty)
        reward_system = float(reward_config)
        reward_proxy = float(reward_selector)
        reward = float(reward_config + reward_selector)
        execution_hints = self._current_execution_hints(now_round=now_round, rho=float(rho))
        self.ep_return += reward

        # update historical masses for next preference
        pending_after, _, _, _, _ = self._pending_mass_and_stats(now_round=now_round)
        served_mass = np.zeros((3,), dtype=np.float64)
        for tx in popped_map[main_ch]:
            served_mass += np.asarray([float(tx.privacy), float(tx.urgency), float(tx.complexity)], dtype=np.float64)
        self._last_pending_mass = pending_after
        self._last_served_mass = served_mass
        self._prev_chain = {
            'sec': _clip01(S),
            'lat': _clip01(float(T_conf[main_ch]) / float(max(1e-6, lat_ref))),
            'eff': _clip01(eta),
        }
        self._update_prev_exec_feedback(
            main_ch=str(main_ch),
            consensus_result=dict(res_ch.get(main_ch, {})),
            selected_n=int(n_cfg[main_ch]),
            used_n=int(n_used[main_ch]),
            execution_n_budget_cap=execution_n_budget_cap,
        )
        self._update_starvation_debt(
            q_before=q0,
            q_after=pool_after,
            oldest_wait_before=oldest_wait_before,
            qr_before=qr_before,
            missed_rate=missed_rate,
            main_ch=str(main_ch),
            used_n=n_used,
            overdue_relief=float(overdue_relief),
        )
        self._last_selected_ch = str(main_ch)

        self.round_id += 1
        if self.txpool_adapter is None:
            self._generate_transactions(now_round=int(self.round_id))
        else:
            self.sync_from_external_chain(now_round=int(self.round_id))
        self._compute_global_preference(update_cache=True)

        done = bool(self.step_id >= int(self.cfg.max_steps))
        info = {
            'episode_return': float(self.ep_return), 'reward_unscaled': float(reward_unscaled), 'reward': float(reward),
            'action_mode': ('shared_mn' if shared_mn_action else 'per_channel'),
            'rho': float(rho), 'req': str(req), 'selected_ch': str(main_ch), 'oracle_ch': str(oracle_ch),
            'alpha': float(alpha), 'beta': float(beta), 'gamma': float(gamma),
            'global_alpha': float(global_alpha), 'global_beta': float(global_beta), 'global_gamma': float(global_gamma), 'global_req': str(global_req),
            'block_pref_ch': str(block_pref_ch), 'block_pref_gap': float(block_pref_gap),
            'pool_SEC': int(q0['SEC']), 'pool_URG': int(q0['URG']), 'pool_NOR': int(q0['NOR']),
            'pool_after_SEC': int(pool_after['SEC']), 'pool_after_URG': int(pool_after['URG']), 'pool_after_NOR': int(pool_after['NOR']),
            'selected_mask_SEC': int(main_ch == 'SEC'), 'selected_mask_URG': int(main_ch == 'URG'), 'selected_mask_NOR': int(main_ch == 'NOR'),
            'gen_SEC': int(self._last_gen_cnt.get('SEC', 0)), 'gen_URG': int(self._last_gen_cnt.get('URG', 0)), 'gen_NOR': int(self._last_gen_cnt.get('NOR', 0)),
            'miss_rate_SEC': float(missed_rate['SEC']), 'miss_rate_URG': float(missed_rate['URG']), 'miss_rate_NOR': float(missed_rate['NOR']),
            'm_SEC': int(m_map['SEC']), 'm_URG': int(m_map['URG']), 'm_NOR': int(m_map['NOR']),
            'n_SEC': int(n_cfg['SEC']), 'n_URG': int(n_cfg['URG']), 'n_NOR': int(n_cfg['NOR']),
            'n_used_SEC': int(n_used['SEC']), 'n_used_URG': int(n_used['URG']), 'n_used_NOR': int(n_used['NOR']),
            'served_cnt_SEC': int(served_cnt['SEC']), 'served_cnt_URG': int(served_cnt['URG']), 'served_cnt_NOR': int(served_cnt['NOR']),
            'expired_cnt_SEC': int(missed_now.get('SEC', 0)), 'expired_cnt_URG': int(missed_now.get('URG', 0)), 'expired_cnt_NOR': int(missed_now.get('NOR', 0)),
            'stale_drop_cnt_SEC': int(missed_now.get('SEC', 0)), 'stale_drop_cnt_URG': int(missed_now.get('URG', 0)), 'stale_drop_cnt_NOR': int(missed_now.get('NOR', 0)),
            'overdue_live_cnt_SEC': int(overdue_live_cnt['SEC']), 'overdue_live_cnt_URG': int(overdue_live_cnt['URG']), 'overdue_live_cnt_NOR': int(overdue_live_cnt['NOR']),
            'overdue_live_frac_SEC': float(qr_after.get('SEC', {}).get('overdue_frac', 0.0)),
            'overdue_live_frac_URG': float(qr_after.get('URG', {}).get('overdue_frac', 0.0)),
            'overdue_live_frac_NOR': float(qr_after.get('NOR', {}).get('overdue_frac', 0.0)),
            'm_req_SEC': int(m_req['SEC']), 'm_req_URG': int(m_req['URG']), 'm_req_NOR': int(m_req['NOR']),
            'p_req_SEC': float(p_req['SEC']), 'p_req_URG': float(p_req['URG']), 'p_req_NOR': float(p_req['NOR']),
            'T_conf_SEC': float(T_conf['SEC']), 'T_conf_URG': float(T_conf['URG']), 'T_conf_NOR': float(T_conf['NOR']),
            'throughput': float(sum(float(n_used[ch]) for ch in self.CHANNELS)),
            'throughput_focus': float(math.log1p(float(n_used[main_ch]))),
            'reward_system': float(reward_system),
            'reward_proxy': float(reward_proxy),
            'reward_system_base': float(reward_system_base),
            'reward_system_delta': float(reward_system_delta),
            'reward_system_penalty': float(reward_system_penalty),
            'reward_system_signal': float(reward_system_signal),
            'reward_cfg_proxy': float(reward_cfg_proxy_raw),
            'reward_cfg_gate': float(reward_cfg_gate),
            'sec_target_relief_gate': float(sec_target_relief_gate),
            'sec_system_negative_keep': float(system_negative_keep),
            'sec_proxy_negative_keep': float(proxy_negative_keep),
            'sec_system_penalty_keep': float(system_penalty_keep),
            'reward_config': float(reward_config),
            'reward_selector': float(reward_selector),
            'reward_match': float(reward_match),
            'reward_target_match': float(target_match_reward),
            'selector_target_delta_reward': float(selector_target_delta_reward),
            'target_backlog_delta_reward': float(target_backlog_delta_reward),
            'target_overdue_delta_reward': float(target_overdue_delta_reward),
            'target_wait_delta_reward': float(target_wait_delta_reward),
            'config_service_delta_reward': float(config_service_delta_reward),
            'sec_ignore_penalty': float(sec_ignore_penalty),
            'sec_ignore_gate': float(sec_ignore_gate),
            'sec_risk_before': float(sec_risk_before),
            'sec_risk_after': float(sec_risk_after),
            'sec_relief': float(sec_relief),
            'sec_queue_share_before': float(sec_queue_share_before),
            'sec_queue_share_after': float(sec_queue_share_after),
            'sec_overdue_before': float(sec_overdue_before),
            'sec_overdue_after': float(sec_overdue_after),
            'sec_wait_before': float(sec_wait_before),
            'sec_wait_after': float(sec_wait_after),
            'selected_backlog_delta_reward': float(selected_backlog_delta_reward),
            'selected_overdue_delta_reward': float(selected_overdue_delta_reward),
            'selected_wait_delta_reward': float(selected_wait_delta_reward),
            'cfg_consistency_reward': float(self.cfg.lambda_cfg_consistency * cfg_consistency),
            'pressure_cfg_match': float(pressure_cfg_match),
            'pressure_cfg_reward': float(pressure_cfg_reward),
            'semantic_cfg_match': float(semantic_cfg_match),
            'semantic_cfg_reward': float(semantic_cfg_reward),
            'semantic_order_reward': float(semantic_order_reward),
            'pressure_service_reward': float(pressure_service_reward),
            'select_align_reward': float(select_align_reward),
            'pref_align_reward': float(pref_align_reward),
            'active_diff_reward': float(active_diff_reward),
            'clip_pen': float(clip_pen),
            'goal_overshoot_pen': float(goal_overshoot_pen),
            'n_overalloc_pen': float(n_overalloc_pen),
            'selected_n_utilization': float(n_utilization_used),
            'selected_n_overalloc_ref': float(n_overalloc_ref_used),
            'selected_n_overalloc_excess': float(n_overalloc_excess_used),
            'selected_n_overalloc_pen_excess': float(n_overalloc_pen_excess_used),
            'age_soft_pen': float(age_soft_pen),
            'age_hard_pen': float(age_hard_pen),
            'age_soft_pen_global': float(age_soft_pen_global),
            'age_hard_pen_global': float(age_hard_pen_global),
            'age_soft_pen_focus': float(age_soft_pen_focus),
            'age_hard_pen_focus': float(age_hard_pen_focus),
            'age_scale': float(age_scale),
            'oldest_wait_SEC': float(oldest_wait['SEC']), 'oldest_wait_URG': float(oldest_wait['URG']), 'oldest_wait_NOR': float(oldest_wait['NOR']),
            'S_main': float(S), 'L_main': float(L), 'E_main': float(eta), 'phi_global_main': float(phi_global), 'phi_channel_main': float(phi_channel),
            'utility_w_security': float(utility_global_w[0]), 'utility_w_delay': float(utility_global_w[1]), 'utility_w_cost': float(utility_global_w[2]), 'phi_main': float(phi_main),
            'spread_now': float(spread_now),
            'demand_margin': float(demand_margin),
            'dominant_pref': str(selector_pref_ch),
            'dominant_gap': float(selector_pref_gap),
            'oracle_prob_SEC': float(priority_probs[0]), 'oracle_prob_URG': float(priority_probs[1]), 'oracle_prob_NOR': float(priority_probs[2]),
            'pref_prob_SEC': float(selector_pref_vals[0]), 'pref_prob_URG': float(selector_pref_vals[1]), 'pref_prob_NOR': float(selector_pref_vals[2]),
            'semantic_target_ch': str(self.CHANNELS[int(np.argmax(selector_dbg['semantic_target_probs']))]),
            'semantic_target_prob_SEC': float(selector_dbg['semantic_target_probs'][0]), 'semantic_target_prob_URG': float(selector_dbg['semantic_target_probs'][1]), 'semantic_target_prob_NOR': float(selector_dbg['semantic_target_probs'][2]),
            'selector_target_ch': str(selector_target_ch),
            'selector_target_prob_SEC': float(selector_target_probs[0]), 'selector_target_prob_URG': float(selector_target_probs[1]), 'selector_target_prob_NOR': float(selector_target_probs[2]),
            'selector_guidance_ch': str(selector_dbg['selector_guidance_ch']),
            'selector_guidance_prob_SEC': float(selector_dbg['selector_guidance_probs'][0]), 'selector_guidance_prob_URG': float(selector_dbg['selector_guidance_probs'][1]), 'selector_guidance_prob_NOR': float(selector_dbg['selector_guidance_probs'][2]),
            'selector_debt_ch': str(selector_dbg['selector_debt_ch']),
            'selector_debt_prob_SEC': float(selector_dbg['selector_debt_probs'][0]), 'selector_debt_prob_URG': float(selector_dbg['selector_debt_probs'][1]), 'selector_debt_prob_NOR': float(selector_dbg['selector_debt_probs'][2]),
            'selector_target_debt_mix': float(selector_dbg['selector_target_debt_mix']), 'selector_target_exec_mix': float(selector_dbg['selector_target_exec_mix']), 'selector_target_semantic_clear_gate': float(selector_dbg['selector_target_semantic_clear_gate']),
            'override_active': int(selector_dbg['override_active']), 'override_ch': str(selector_dbg['override_ch']), 'override_strength': float(selector_dbg['override_strength']),
            'override_pressure_margin': float(selector_dbg['override_pressure_margin']), 'override_wait_ratio': float(selector_dbg['override_wait_ratio']), 'override_overdue_frac': float(selector_dbg['override_overdue_frac']),
            'priority_SEC': float(priorities['SEC']), 'priority_URG': float(priorities['URG']), 'priority_NOR': float(priorities['NOR']),
            'starvation_debt_SEC': float(self._starvation_debt['SEC']), 'starvation_debt_URG': float(self._starvation_debt['URG']), 'starvation_debt_NOR': float(self._starvation_debt['NOR']),
            'policy_sel_score_SEC': float(policy_sel_probs[0]), 'policy_sel_score_URG': float(policy_sel_probs[1]), 'policy_sel_score_NOR': float(policy_sel_probs[2]),
            'policy_selected_ch': str(policy_decision_meta.get('policy_selected_ch', '')),
            'policy_selector_prob_SEC': float(policy_decision_meta.get('policy_selector_prob_SEC', policy_sel_probs[0]) or 0.0),
            'policy_selector_prob_URG': float(policy_decision_meta.get('policy_selector_prob_URG', policy_sel_probs[1]) or 0.0),
            'policy_selector_prob_NOR': float(policy_decision_meta.get('policy_selector_prob_NOR', policy_sel_probs[2]) or 0.0),
            'policy_selector_entropy': float(policy_decision_meta.get('policy_selector_entropy', 0.0) or 0.0),
            'policy_selector_decision_mode': str(policy_decision_meta.get('policy_selector_decision_mode', policy_decision_meta.get('selector_decision_mode', ''))),
            'env_selector_guidance_mode': str(policy_decision_meta.get('env_selector_guidance_mode', '')),
            'selector_online_semantic_mix': float(semantic_online_mix),
            'selector_online_semantic_mix_raw': float(semantic_online_mix_raw),
            'selector_guidance_affects_execution': int(guidance_affects_execution),
            'selector_online_bias_coef': float(semantic_bias_coef),
            'selector_online_hard_gate': int(semantic_hard_gate),
            'sel_score_SEC': float(sel_scores['SEC']), 'sel_score_URG': float(sel_scores['URG']), 'sel_score_NOR': float(sel_scores['NOR']),
            'selected_n_raw': int(selected_n_raw),
            'external_n_budget_cap': int(execution_n_budget_cap) if execution_n_budget_cap is not None else "",
            'selected_m_raw': int(m_map[main_ch]),
            'selected_m_exec': int(m_exec_map[main_ch]),
            'selected_m': int(m_map[main_ch]), 'selected_n': int(n_cfg[main_ch]), 'selected_n_used': int(n_used[main_ch]),
            'selected_m_req': int(m_req[main_ch]), 'selected_m_req_exec': int(m_req_eff[main_ch]), 'selected_m_goal': int(m_goal[main_ch]), 'selected_m_goal_exec': int(m_goal_eff[main_ch]), 'selected_n_goal': int(n_goal[main_ch]),
            'selected_n_goal_semantic': int(n_goal_semantic[main_ch]), 'selected_n_goal_cap': int(n_goal_cap[main_ch]),
            'selected_clip_ref': float(clip_ref_used), 'selected_goal_ref': float(goal_ref_used),
            'selected_clip_scale': float(clip_scale_used), 'selected_goal_overshoot_scale': float(goal_overshoot_scale_used),
            'selected_n_overalloc_pen': float(n_overalloc_pen),
            'semantic_m_target': float(semantic_m_target), 'semantic_n_target': float(semantic_n_target),
            'selected_pressure': float(pressure[main_ch]), 'selected_overdue_frac': float(qr_before.get(main_ch, {}).get('overdue_frac', 0.0)),
            'selected_overdue_before': float(main_overdue_before), 'selected_serve_ratio': float(serve_ratio), 'selected_overdue_relief': float(overdue_relief),
            'incoming_gen_SEC': int(incoming_gen_before['SEC']), 'incoming_gen_URG': int(incoming_gen_before['URG']), 'incoming_gen_NOR': int(incoming_gen_before['NOR']),
            'incoming_req_share_SEC': float(incoming_gen_before['SEC'] / incoming_total_before), 'incoming_req_share_URG': float(incoming_gen_before['URG'] / incoming_total_before), 'incoming_req_share_NOR': float(incoming_gen_before['NOR'] / incoming_total_before),
            'candidate_n_SEC': int(candidate_profiles['SEC']['candidate_n']), 'candidate_n_URG': int(candidate_profiles['URG']['candidate_n']), 'candidate_n_NOR': int(candidate_profiles['NOR']['candidate_n']),
            'candidate_alpha_SEC': float(candidate_profiles['SEC']['alpha']), 'candidate_beta_SEC': float(candidate_profiles['SEC']['beta']), 'candidate_gamma_SEC': float(candidate_profiles['SEC']['gamma']),
            'candidate_alpha_URG': float(candidate_profiles['URG']['alpha']), 'candidate_beta_URG': float(candidate_profiles['URG']['beta']), 'candidate_gamma_URG': float(candidate_profiles['URG']['gamma']),
            'candidate_alpha_NOR': float(candidate_profiles['NOR']['alpha']), 'candidate_beta_NOR': float(candidate_profiles['NOR']['beta']), 'candidate_gamma_NOR': float(candidate_profiles['NOR']['gamma']),
            'backlog_delta_reward': float(backlog_delta_reward), 'overdue_delta_reward': float(overdue_delta_reward), 'wait_delta_reward': float(wait_delta_reward),
            'execution_committee_size_hint': int(execution_hints['committee_size_hint']),
            'execution_committee_honest_hint': int(execution_hints['committee_honest_hint']),
            'execution_budget_cap_SEC': int(execution_hints['n_budget_cap_SEC']),
            'execution_budget_cap_URG': int(execution_hints['n_budget_cap_URG']),
            'execution_budget_cap_NOR': int(execution_hints['n_budget_cap_NOR']),
            'committee_size': int(res_ch[main_ch].get('committee_size', 0)),
            'committee_requested_size': int(res_ch[main_ch].get('committee_requested_size', m_exec_map[main_ch])),
            'committee_online_count': int(res_ch[main_ch].get('committee_online_count', 0)),
            'committee_honest_count': int(res_ch[main_ch].get('committee_honest_count', 0)),
            'committee_malicious_count': int(res_ch[main_ch].get('committee_malicious_count', 0)),
            'backup_fill_used': int(res_ch[main_ch].get('backup_fill_used', 0)),
            'pbft_prepare_votes': int(res_ch[main_ch].get('pbft_prepare_votes', 0)),
            'pbft_commit_votes': int(res_ch[main_ch].get('pbft_commit_votes', 0)),
            'pbft_event_count': int(res_ch[main_ch].get('pbft_event_count', 0)),
            'certificate_signer_count': int(res_ch[main_ch].get('certificate_signer_count', 0)),
            'committee_epoch': int(res_ch[main_ch].get('committee_epoch', self._committee_epoch_info(now_round)['committee_epoch'])),
            'committee_updated': int(res_ch[main_ch].get('committee_updated', self._committee_epoch_info(now_round)['committee_update_due'])),
            'committee_update_interval': int(res_ch[main_ch].get('committee_update_interval', self._committee_epoch_info(now_round)['committee_update_interval'])),
            't_recruit': float(res_ch[main_ch].get('t_recruit', 0.0)), 't_build': float(res_ch[main_ch].get('t_build', 0.0)),
            't_pbft': float(res_ch[main_ch].get('t_pbft', 0.0)), 't_vrf': float(res_ch[main_ch].get('t_vrf', 0.0)),
            'leader_prev_id': _safe_float(res_ch[main_ch].get('leader_prev_id', -1.0), -1.0), 'leader_next_id': _safe_float(res_ch[main_ch].get('leader_next_id', -1.0), -1.0),
            'leader_prev_id_raw': str(res_ch[main_ch].get('leader_prev_id', '')),
            'leader_next_id_raw': str(res_ch[main_ch].get('leader_next_id', '')),
            'block_hash': str(res_ch[main_ch].get('block_hash', '')),
            'chain_height': int(res_ch[main_ch].get('chain_height', 0)),
            'ledger_height': int(res_ch[main_ch].get('ledger_height', 0)),
            'backend_name': str(res_ch[main_ch].get('backend_name', '')),
            'backend_async': int(res_ch[main_ch].get('backend_async', 0)),
            'backend_snapshot_lag_rounds': int(dict(getattr(self, "_last_external_snapshot_meta", {}) or {}).get('backend_snapshot_lag_rounds', 0)),
            'backend_confirmation_delay_rounds': int(res_ch[main_ch].get('backend_confirmation_delay_rounds', 0)),
            'backend_pending_confirmations': int(res_ch[main_ch].get('backend_pending_confirmations', 0)),
            'backend_finalized_chain_height': int(res_ch[main_ch].get('backend_finalized_chain_height', 0)),
            'backend_extra_latency_s': float(res_ch[main_ch].get('backend_extra_latency_s', 0.0)),
            'backend_base_latency_ms': float(res_ch[main_ch].get('backend_base_latency_ms', 0.0)),
            'backend_latency_jitter_ms': float(res_ch[main_ch].get('backend_latency_jitter_ms', 0.0)),
            'backend_node_failure_prob': float(res_ch[main_ch].get('backend_node_failure_prob', 0.0)),
            'backend_recruitment_window': float(res_ch[main_ch].get('backend_recruitment_window', 0.0)),
            'backend_effective_malicious_ratio': float(res_ch[main_ch].get('backend_effective_malicious_ratio', res_ch[main_ch].get('malicious_ratio', 0.0))),
            'backend_rpc_method': str(res_ch[main_ch].get('backend_rpc_method', '')),
            'backend_rpc_elapsed_s': float(res_ch[main_ch].get('backend_rpc_elapsed_s', 0.0)),
            'backend_rpc_error': str(res_ch[main_ch].get('backend_rpc_error', '')),
            'backend_rpc_warning': str(res_ch[main_ch].get('backend_rpc_warning', '')),
            'backend_rpc_shadow_bypassed': int(res_ch[main_ch].get('backend_rpc_shadow_bypassed', 0)),
            'real_chain_dry_run': int(res_ch[main_ch].get('real_chain_dry_run', 0)),
            'backend_execution_mode': str(res_ch[main_ch].get('backend_execution_mode', '')),
            'backend_reward_source': str(res_ch[main_ch].get('backend_reward_source', '')),
            'backend_reset_policy': str(res_ch[main_ch].get('backend_reset_policy', '')),
            'backend_run_id': str(res_ch[main_ch].get('backend_run_id', '')),
            'backend_session_id': str(res_ch[main_ch].get('backend_session_id', '')),
            'backend_observed_commit': _safe_int(res_ch[main_ch].get('backend_observed_commit', 0), 0),
            'backend_observed_chain_height': _safe_int(res_ch[main_ch].get('backend_observed_chain_height', 0), 0),
            'backend_observed_ledger_height': _safe_int(res_ch[main_ch].get('backend_observed_ledger_height', 0), 0),
            'backend_observed_block_hash': str(res_ch[main_ch].get('backend_observed_block_hash', '')),
            'backend_observed_S': _safe_float(res_ch[main_ch].get('backend_observed_S', 0.0), 0.0),
            'backend_observed_D': _safe_float(res_ch[main_ch].get('backend_observed_D', 0.0), 0.0),
            'backend_observed_E': _safe_float(res_ch[main_ch].get('backend_observed_E', 0.0), 0.0),
            'backend_observed_t_cons': _safe_float(res_ch[main_ch].get('backend_observed_t_cons', 0.0), 0.0),
            'backend_observed_e_cons': _safe_float(res_ch[main_ch].get('backend_observed_e_cons', 0.0), 0.0),
            'backend_observed_utility_source': str(res_ch[main_ch].get('backend_observed_utility_source', '')),
            'backend_observed_message_count': _safe_int(res_ch[main_ch].get('backend_observed_message_count', 0), 0),
            'backend_observed_payload_kb': _safe_float(res_ch[main_ch].get('backend_observed_payload_kb', 0.0), 0.0),
            'backend_observed_quorum_need': _safe_int(res_ch[main_ch].get('backend_observed_quorum_need', 0), 0),
            'backend_observed_quorum_margin': _safe_float(res_ch[main_ch].get('backend_observed_quorum_margin', 0.0), 0.0),
            'fisco_group_id': str(res_ch[main_ch].get('fisco_group_id', '')),
            'fisco_consensus_mode': str(res_ch[main_ch].get('fisco_consensus_mode', '')),
            'fisco_wrapper_commit_mode': str(res_ch[main_ch].get('fisco_wrapper_commit_mode', '')),
            'fisco_selected_main_channel': str(res_ch[main_ch].get('fisco_selected_main_channel', '')),
            'fisco_candidate_node_count': _safe_int(res_ch[main_ch].get('fisco_candidate_node_count', 0), 0),
            'fisco_probe_mode': str(res_ch[main_ch].get('fisco_probe_mode', '')),
            'fisco_block_number': _safe_int(res_ch[main_ch].get('fisco_block_number', 0), 0),
            'fisco_block_limit': _safe_int(res_ch[main_ch].get('fisco_block_limit', 0), 0),
            'fisco_pending_tx_size': _safe_int(res_ch[main_ch].get('fisco_pending_tx_size', 0), 0),
            'fisco_pbft_view': _safe_int(res_ch[main_ch].get('fisco_pbft_view', 0), 0),
            'fisco_submit_attempted': _safe_int(res_ch[main_ch].get('fisco_submit_attempted', 0), 0),
            'fisco_submit_success': _safe_int(res_ch[main_ch].get('fisco_submit_success', 0), 0),
            'fisco_submitted_tx_hash': str(res_ch[main_ch].get('fisco_submitted_tx_hash', '')),
            'fisco_receipt_status': _safe_int(res_ch[main_ch].get('fisco_receipt_status', 0), 0),
            'fisco_receipt_block_number': _safe_int(res_ch[main_ch].get('fisco_receipt_block_number', 0), 0),
            'fisco_submit_warning': str(res_ch[main_ch].get('fisco_submit_warning', '')),
            'fisco_payload_hash': str(res_ch[main_ch].get('fisco_payload_hash', '')),
            'fisco_tx_root': str(res_ch[main_ch].get('fisco_tx_root', '')),
            'fisco_committee_root': str(res_ch[main_ch].get('fisco_committee_root', '')),
            'fisco_certificate_hash': str(res_ch[main_ch].get('fisco_certificate_hash', '')),
            'fisco_round_evidence_version': str(res_ch[main_ch].get('fisco_round_evidence_version', '')),
            'committee_insufficient': _safe_int(res_ch[main_ch].get('committee_insufficient', 0), 0),
            'committee_response_deadline_s': _safe_float(res_ch[main_ch].get('committee_response_deadline_s', 0.0), 0.0),
            'committee_response_mean_s': _safe_float(res_ch[main_ch].get('committee_response_mean_s', 0.0), 0.0),
            'committee_response_p95_s': _safe_float(res_ch[main_ch].get('committee_response_p95_s', 0.0), 0.0),
            'dynamic_bft_agent_mode': _safe_int(res_ch[main_ch].get('dynamic_bft_agent_mode', 0), 0),
            'dynamic_bft_agent_endpoint_count': _safe_int(res_ch[main_ch].get('dynamic_bft_agent_endpoint_count', 0), 0),
            'dynamic_bft_agent_response_count': _safe_int(res_ch[main_ch].get('dynamic_bft_agent_response_count', 0), 0),
            'dynamic_bft_agent_valid_response_count': _safe_int(res_ch[main_ch].get('dynamic_bft_agent_valid_response_count', 0), 0),
            'dynamic_bft_commit_response_count': _safe_int(res_ch[main_ch].get('dynamic_bft_commit_response_count', 0), 0),
            'dynamic_bft_commit_valid_count': _safe_int(res_ch[main_ch].get('dynamic_bft_commit_valid_count', 0), 0),
            'dynamic_bft_commit_deadline_s': _safe_float(res_ch[main_ch].get('dynamic_bft_commit_deadline_s', 0.0), 0.0),
            'dynamic_bft_candidate_block_hash': str(res_ch[main_ch].get('dynamic_bft_candidate_block_hash', '')),
            'dynamic_bft_prepare_root': str(res_ch[main_ch].get('dynamic_bft_prepare_root', '')),
            'dynamic_bft_commit_root': str(res_ch[main_ch].get('dynamic_bft_commit_root', '')),
            'dynamic_bft_vrf_root': str(res_ch[main_ch].get('dynamic_bft_vrf_root', '')),
            'dynamic_bft_vrf_source': str(res_ch[main_ch].get('dynamic_bft_vrf_source', '')),
            'dynamic_bft_vrf_agent_response_count': _safe_int(res_ch[main_ch].get('dynamic_bft_vrf_agent_response_count', 0), 0),
            'dynamic_bft_vrf_agent_valid_count': _safe_int(res_ch[main_ch].get('dynamic_bft_vrf_agent_valid_count', 0), 0),
            'committee_recruiter_leader_id': _safe_int(res_ch[main_ch].get('committee_recruiter_leader_id', -1), -1),
            'committee_recruiter_leader_id_raw': str(res_ch[main_ch].get('committee_recruiter_leader_id', '')),
            'committee_recruited_count': _safe_int(res_ch[main_ch].get('committee_recruited_count', 0), 0),
            'committee_backfill_count': _safe_int(res_ch[main_ch].get('committee_backfill_count', 0), 0),
            'committee_delayed_candidate_count': _safe_int(res_ch[main_ch].get('committee_delayed_candidate_count', 0), 0),
            'committee_recruitment_window': _safe_float(res_ch[main_ch].get('committee_recruitment_window', 0.0), 0.0),
            'vrf_seed_hex': str(res_ch[main_ch].get('vrf_seed_hex', '')),
            'vrf_randomness_hex': str(res_ch[main_ch].get('vrf_randomness_hex', '')),
            'vrf_output_count': _safe_int(res_ch[main_ch].get('vrf_output_count', 0), 0),
            'fisco_vrf_root': str(res_ch[main_ch].get('fisco_vrf_root', '')),
        }
        if shared_mn_action and proposal_m is not None and proposal_n is not None:
            info['proposal_m'] = int(proposal_m)
            info['proposal_n'] = int(proposal_n)
            info['action_m_level'] = float(action_m_level if action_m_level is not None else 0.0)
            info['action_n_level'] = float(action_n_level if action_n_level is not None else 0.0)
            info['action_m_lo'] = ""
            info['action_m_hi'] = ""
            info['action_n_lo'] = ""
            info['action_n_hi'] = ""
        info.update(dbg_pref)
        return self._get_state(), np.ones((3,), dtype=np.float32), reward, done, info

    def _get_state(self, now_round: Optional[int] = None, rho: Optional[float] = None):
        round_id = int(self.round_id if now_round is None else now_round)
        pending_mass, _, q_cnt, oldest_wait, mean_dims = self._pending_mass_and_stats(now_round=int(round_id))
        grace_map = self._overdue_grace_map()
        qr = self.txpool.queue_risk(now_round=int(round_id), max_scan=2000, grace_rounds=grace_map)
        candidate_profiles = self._compute_candidate_block_profiles(
            now_round=int(round_id),
            q_cnt=q_cnt,
            qr=qr,
            mean_dims=mean_dims,
        )
        priorities = self._compute_channel_pressure(
            q_cnt=q_cnt,
            oldest_wait=oldest_wait,
            mean_dims=mean_dims,
            qr=qr,
        )
        selector_probs, _, _ = self._summarize_pref_probs(
            _softmax_temperature(
                np.asarray([priorities["SEC"], priorities["URG"], priorities["NOR"]], dtype=np.float64),
                0.16,
            )
        )
        tmax = {'SEC': float(self.cfg.tmax_sec), 'URG': float(self.cfg.tmax_urg), 'NOR': float(self.cfg.tmax_nor)}
        state = []
        total = float(max(1, sum(q_cnt.values())))
        for ch in self.CHANNELS:
            q = q_cnt[ch]
            candidate = candidate_profiles[ch]
            dims = mean_dims[ch]
            state.extend([
                float(q) / float(max(1.0, self.cfg.max_txpool_capacity)),
                float(q) / total,
                float(dims[0]), float(dims[1]), float(dims[2]),
                float(oldest_wait[ch]) / float(max(1.0, tmax[ch])),
                float(qr.get(ch, {}).get('age_norm_mean', 0.0)),
                float(qr.get(ch, {}).get('overdue_frac', 0.0)),
                float(qr.get(ch, {}).get('overdue_rounds_mean', 0.0)) / float(max(1.0, grace_map[ch] + 1)),
                float(self._last_miss_rate.get(ch, 0.0)),
                1.0 if self._last_selected_ch == ch else 0.0,
                float(np.clip(self._starvation_debt.get(ch, 0.0), 0.0, 1.5)) / 1.5,
                float(candidate.get("candidate_n", 0)) / float(max(1, self.cfg.n_max)),
                float(candidate.get("alpha", 1.0 / 3.0)),
                float(candidate.get("beta", 1.0 / 3.0)),
                float(candidate.get("gamma", 1.0 / 3.0)),
            ])
        state.extend([
            float(selector_probs[0]), float(selector_probs[1]), float(selector_probs[2]),
            float(self._prev_chain.get('sec', 0.8)),
            float(self._prev_chain.get('lat', 0.5)),
            float(self._prev_chain.get('eff', 0.5)),
            float(round_id) / float(max(1, self.cfg.max_steps + self.cfg.warmup_rounds)),
            float(self.consensus.base_malicious_ratio),
            float(self.cfg.net_bw_mbps) / 100.0,
            float(self.cfg.base_net_lat),
        ])
        if bool(getattr(self.cfg, "include_execution_hints", False)):
            hints = self._current_execution_hints(now_round=round_id, rho=rho)
            validator_scale = float(max(1, self._execution_validator_count()))
            committee_hint = float(hints["committee_size_hint"])
            honest_hint = float(hints["committee_honest_hint"])
            online_hint = float(hints["committee_online_hint"])
            state.extend([
                committee_hint / validator_scale,
                online_hint / float(max(1.0, committee_hint)),
                honest_hint / float(max(1.0, committee_hint)),
                float(hints["committee_malicious_ratio_hint"]),
                float(hints["committee_update_due"]),
                float(hints["committee_epoch_progress"]),
                float(hints["n_budget_cap_SEC"]) / float(max(1, self.cfg.n_max)),
                float(hints["n_budget_cap_URG"]) / float(max(1, self.cfg.n_max)),
                float(hints["n_budget_cap_NOR"]) / float(max(1, self.cfg.n_max)),
                float(self._prev_exec.get("commit_success", 1.0)),
                float(self._prev_exec.get("committee_online_ratio", 1.0)),
                float(self._prev_exec.get("committee_honest_ratio", 1.0)),
                float(self._prev_exec.get("prepare_vote_ratio", 1.0)),
                float(self._prev_exec.get("commit_vote_ratio", 1.0)),
                float(self._prev_exec.get("certificate_signer_ratio", 1.0)),
                float(self._prev_exec.get("budget_utilization", 1.0)),
                float(self._prev_exec.get("cap_utilization", 1.0)),
                float(self._prev_channel_health.get("SEC", 0.55)),
                float(self._prev_channel_health.get("URG", 0.55)),
                float(self._prev_channel_health.get("NOR", 0.55)),
            ])
        s = np.asarray(state, dtype=np.float32)
        if not np.all(np.isfinite(s)):
            s = np.nan_to_num(s, nan=0.0, posinf=1.0, neginf=-1.0)
        return s.astype(np.float32)

    def _update_starvation_debt(
        self,
        *,
        q_before: Dict[str, int],
        q_after: Dict[str, int],
        oldest_wait_before: Dict[str, float],
        qr_before: Dict[str, Dict[str, float]],
        missed_rate: Dict[str, float],
        main_ch: str,
        used_n: Dict[str, int],
        overdue_relief: float,
    ) -> None:
        tmax = {"SEC": float(self.cfg.tmax_sec), "URG": float(self.cfg.tmax_urg), "NOR": float(self.cfg.tmax_nor)}
        total_q_before = float(max(1, sum(q_before.values())))
        commit_success = float(np.clip(self._prev_exec.get("commit_success", 1.0), 0.0, 1.0))
        for ch in self.CHANNELS:
            prev = float(np.clip(self._starvation_debt.get(ch, 0.0), 0.0, 1.5))
            queue_share = float(q_before.get(ch, 0)) / total_q_before
            wait_ratio = float(np.clip(float(oldest_wait_before.get(ch, 0.0)) / float(max(1.0, tmax[ch])), 0.0, 2.0)) / 2.0
            overdue_frac = float(np.clip(qr_before.get(ch, {}).get("overdue_frac", 0.0), 0.0, 1.0))
            stale_frac = float(np.clip(qr_before.get(ch, {}).get("stale_frac", 0.0), 0.0, 1.0))
            miss = float(np.clip(missed_rate.get(ch, 0.0), 0.0, 1.0))
            prev_health = float(np.clip(self._prev_channel_health.get(ch, 0.55), 0.0, 1.0))
            backlog_delta = float(np.clip(
                (float(q_after.get(ch, 0)) - float(q_before.get(ch, 0)))
                / float(max(1.0, float(q_before.get(ch, 0)) + 1.0)),
                -1.0,
                1.0,
            ))
            distress = float(np.clip(
                0.18 * queue_share
                + 0.22 * wait_ratio
                + 0.24 * overdue_frac
                + 0.12 * stale_frac
                + 0.14 * miss
                + 0.10 * (1.0 - prev_health)
                + 0.08 * max(0.0, backlog_delta),
                0.0,
                1.5,
            ))
            debt = float(self.cfg.starvation_debt_decay_idle) * prev + float(self.cfg.starvation_debt_gain) * distress
            if ch == str(main_ch):
                queue_before = float(max(1, q_before.get(ch, 0)))
                serve_ratio = float(np.clip(float(used_n.get(ch, 0)) / queue_before, 0.0, 1.0))
                relief = float(np.clip(
                    0.55 * serve_ratio
                    + 0.30 * float(np.clip(overdue_relief, 0.0, 1.0))
                    + 0.15 * commit_success,
                    0.0,
                    1.0,
                ))
                debt = float(max(0.0, debt * (1.0 - float(self.cfg.starvation_debt_decay_selected) * relief)))
            self._starvation_debt[ch] = float(np.clip(debt, 0.0, 1.5))

