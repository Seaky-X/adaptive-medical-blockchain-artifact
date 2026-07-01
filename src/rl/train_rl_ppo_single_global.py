# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import csv
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import sys
import numpy as np
from datetime import datetime

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rl.ppo import PPOAgent, PPOConfig, RolloutBuffer
from chain.backends import build_chain_backend
from chain.prototype import PrototypeChainBundle
from chain.prototype_runner import PrototypeRunner
from chain.runtime.tx_source import PrototypeTxSource
from env.blockchain_env import BlockchainEnv, BlockchainEnvConfig
from env.physionet2012 import PhysioNet2012Stream

PROTO_SCORE_VERSION = "proto_balanced_v3"

CSV_FIELDS = [
    "episode", "step", "reward", "episode_return",
    "train_phase", "selector_forced", "teacher_force_prob", "rollout_policy_scope", "rollout_force_target_selector",
    "req", "selected_ch", "oracle_ch", "selector_target_ch", "action_mode", "alpha", "beta", "gamma", "global_alpha", "global_beta", "global_gamma", "global_req", "block_pref_ch", "block_pref_gap", "rho",
    "pool_SEC", "pool_URG", "pool_NOR",
    "pool_after_SEC", "pool_after_URG", "pool_after_NOR",
    "selected_mask_SEC", "selected_mask_URG", "selected_mask_NOR",
    "oldest_wait_SEC", "oldest_wait_URG", "oldest_wait_NOR",
    "gen_SEC", "gen_URG", "gen_NOR",
    "incoming_gen_SEC", "incoming_gen_URG", "incoming_gen_NOR",
    "incoming_req_share_SEC", "incoming_req_share_URG", "incoming_req_share_NOR",
    "candidate_n_SEC", "candidate_n_URG", "candidate_n_NOR",
    "candidate_alpha_SEC", "candidate_beta_SEC", "candidate_gamma_SEC",
    "candidate_alpha_URG", "candidate_beta_URG", "candidate_gamma_URG",
    "candidate_alpha_NOR", "candidate_beta_NOR", "candidate_gamma_NOR",
    "proposal_m", "proposal_n",
    "action_m_level", "action_n_level", "action_m_lo", "action_m_hi", "action_n_lo", "action_n_hi",
    "m_SEC", "m_URG", "m_NOR", "n_SEC", "n_URG", "n_NOR",
    "n_used_SEC", "n_used_URG", "n_used_NOR",
    "served_cnt_SEC", "served_cnt_URG", "served_cnt_NOR",
    "expired_cnt_SEC", "expired_cnt_URG", "expired_cnt_NOR",
    "stale_drop_cnt_SEC", "stale_drop_cnt_URG", "stale_drop_cnt_NOR",
    "overdue_live_cnt_SEC", "overdue_live_cnt_URG", "overdue_live_cnt_NOR",
    "overdue_live_frac_SEC", "overdue_live_frac_URG", "overdue_live_frac_NOR",
    "m_req_SEC", "m_req_URG", "m_req_NOR",
    "p_req_SEC", "p_req_URG", "p_req_NOR",
    "T_conf_SEC", "T_conf_URG", "T_conf_NOR",
    "S_main", "L_main", "E_main", "phi_global_main", "phi_channel_main", "phi_main", "utility_w_security", "utility_w_delay", "utility_w_cost",
    "throughput", "throughput_focus", "reward_unscaled", "reward_system", "reward_proxy", "reward_config", "reward_selector", "reward_system_base", "reward_system_delta", "reward_system_penalty", "reward_system_signal", "reward_cfg_proxy", "reward_cfg_gate", "sec_target_relief_gate", "sec_system_negative_keep", "sec_proxy_negative_keep", "sec_system_penalty_keep", "reward_match", "reward_target_match", "selector_target_delta_reward", "target_backlog_delta_reward", "target_overdue_delta_reward", "target_wait_delta_reward", "config_service_delta_reward", "selected_backlog_delta_reward", "selected_overdue_delta_reward", "selected_wait_delta_reward",
    "cfg_consistency_reward", "pressure_cfg_match", "pressure_cfg_reward", "semantic_cfg_match", "semantic_cfg_reward", "semantic_order_reward", "pressure_service_reward", "backlog_delta_reward", "overdue_delta_reward", "wait_delta_reward", "select_align_reward", "pref_align_reward", "active_diff_reward", "clip_pen", "goal_overshoot_pen", "n_overalloc_pen", "selected_n_utilization", "selected_n_overalloc_ref", "selected_n_overalloc_excess", "selected_n_overalloc_pen_excess", "age_soft_pen", "age_hard_pen", "age_soft_pen_global", "age_hard_pen_global", "age_soft_pen_focus", "age_hard_pen_focus", "age_scale", "spread_now", "demand_margin",
    "dominant_pref", "dominant_gap",
    "pref_score_sec", "pref_score_urg", "pref_score_nor",
    "oracle_prob_SEC", "oracle_prob_URG", "oracle_prob_NOR",
    "pref_prob_SEC", "pref_prob_URG", "pref_prob_NOR",
    "semantic_target_ch",
    "semantic_target_prob_SEC", "semantic_target_prob_URG", "semantic_target_prob_NOR",
    "selector_target_prob_SEC", "selector_target_prob_URG", "selector_target_prob_NOR",
    "selector_guidance_ch",
    "selector_guidance_prob_SEC", "selector_guidance_prob_URG", "selector_guidance_prob_NOR",
    "selector_debt_ch", "selector_debt_prob_SEC", "selector_debt_prob_URG", "selector_debt_prob_NOR",
    "selector_target_debt_mix", "selector_target_exec_mix", "selector_target_semantic_clear_gate",
    "starvation_debt_SEC", "starvation_debt_URG", "starvation_debt_NOR",
    "override_active", "override_ch", "override_strength", "override_pressure_margin", "override_wait_ratio", "override_overdue_frac",
    "priority_SEC", "priority_URG", "priority_NOR",
    "backend_name", "backend_async", "backend_snapshot_lag_rounds", "backend_confirmation_delay_rounds",
    "backend_pending_confirmations", "backend_finalized_chain_height", "backend_extra_latency_s",
    "chain_height", "ledger_height", "block_hash",
    "backend_base_latency_ms", "backend_latency_jitter_ms", "backend_node_failure_prob", "backend_recruitment_window", "backend_effective_malicious_ratio",
    "backend_rpc_method", "backend_rpc_elapsed_s", "backend_rpc_error", "backend_rpc_warning", "backend_rpc_shadow_bypassed", "real_chain_dry_run",
    "backend_execution_mode", "backend_reward_source", "backend_reset_policy", "backend_run_id", "backend_session_id",
    "backend_observed_commit", "backend_observed_chain_height", "backend_observed_ledger_height", "backend_observed_block_hash",
    "backend_observed_S", "backend_observed_D", "backend_observed_E", "backend_observed_t_cons", "backend_observed_e_cons",
    "fisco_group_id", "fisco_consensus_mode", "fisco_wrapper_commit_mode", "fisco_selected_main_channel",
    "fisco_candidate_node_count", "fisco_probe_mode", "fisco_block_number", "fisco_block_limit", "fisco_pending_tx_size", "fisco_pbft_view",
    "fisco_submit_attempted", "fisco_submit_success", "fisco_submitted_tx_hash", "fisco_receipt_status", "fisco_receipt_block_number", "fisco_submit_warning",
    "fisco_payload_hash", "fisco_tx_root", "fisco_committee_root", "fisco_certificate_hash", "fisco_round_evidence_version",
    "committee_insufficient", "committee_response_deadline_s", "committee_response_mean_s", "committee_response_p95_s",
    "dynamic_bft_agent_mode", "dynamic_bft_agent_endpoint_count", "dynamic_bft_agent_response_count", "dynamic_bft_agent_valid_response_count",
    "dynamic_bft_commit_response_count", "dynamic_bft_commit_valid_count", "dynamic_bft_commit_deadline_s",
    "dynamic_bft_candidate_block_hash", "dynamic_bft_prepare_root", "dynamic_bft_commit_root",
    "dynamic_bft_vrf_root", "dynamic_bft_vrf_source", "dynamic_bft_vrf_agent_response_count", "dynamic_bft_vrf_agent_valid_count", "fisco_vrf_root",
    "committee_recruiter_leader_id", "committee_recruited_count", "committee_backfill_count",
    "committee_delayed_candidate_count", "committee_recruitment_window", "vrf_seed_hex", "vrf_randomness_hex", "vrf_output_count",
    "committee_requested_size", "committee_online_count", "committee_honest_count", "committee_malicious_count",
    "recruit_ratio", "vrf_valid_count", "pbft_prepare_votes", "pbft_commit_votes", "certificate_signer_count",
    "policy_sel_score_SEC", "policy_sel_score_URG", "policy_sel_score_NOR", "selector_online_semantic_mix", "selector_online_semantic_mix_raw", "selector_guidance_affects_execution", "selector_online_bias_coef", "selector_online_hard_gate",
    "selector_online_guidance_scale", "selector_online_semantic_coef_active", "selector_online_semantic_max_mix_active",
    "selected_m_raw", "selected_m_exec", "selected_m", "selected_n_raw", "selected_n", "selected_n_used", "selected_m_req", "selected_m_req_exec", "selected_m_goal", "selected_m_goal_exec", "selected_n_goal", "selected_n_goal_semantic", "selected_n_goal_cap", "selected_clip_ref", "selected_goal_ref", "selected_clip_scale", "selected_goal_overshoot_scale", "selected_n_overalloc_pen", "semantic_m_target", "semantic_n_target", "selected_pressure", "selected_overdue_frac", "selected_overdue_before", "selected_serve_ratio", "selected_overdue_relief",
    "episode_reward_mean", "req_majority_ep", "sel_majority_ep",
    "target_match_rate_ep", "target_clear_match_rate_ep", "target_clear_coverage_ep", "target_gap_mean_ep",
    "target_sec_match_rate_ep", "target_urg_match_rate_ep", "target_nor_match_rate_ep",
    "proposal_m_mean_ep", "proposal_n_mean_ep",
    "major_exec_ch", "major_exec_m", "major_exec_n", "major_exec_used", "major_exec_goal", "major_exec_pressure",
    "update_mode", "update_policy_scope", "joint_schedule_phase", "config_late_soft_lock", "config_late_soft_lock_active", "joint_selector_boost_remaining", "joint_selector_adaptive_target", "joint_selector_adaptive_pref", "joint_selector_adaptive_clear", "joint_block_phase", "joint_block_round", "joint_block_repeat", "joint_block_remaining", "joint_block_gate_target", "joint_block_gate_pref", "joint_block_gate_clear", "update_loss", "update_loss_pi", "update_loss_vf", "update_entropy",
    "update_loss_sel", "update_loss_sel_aux", "update_loss_req_align", "update_loss_sel_pref_guard", "update_loss_sel_urg_overselect", "update_loss_sel_collapse", "update_loss_sel_anchor_kl", "update_loss_cfg_anchor", "update_loss_ref_order", "update_loss_ref_anchor", "update_loss_cfg_ref", "update_loss_cfg_goal", "update_selector_bc_coef",
    "selector_refresh_loss", "selector_refresh_acc", "selector_refresh_steps", "selector_replay_size",
    "selector_refresh_sec_frac", "selector_refresh_urg_frac", "selector_refresh_nor_frac",
    "takeover_candidate", "takeover_pre_active", "takeover_ready", "takeover_active", "takeover_value_mode", "takeover_freeze_selector", "takeover_freeze_backbone", "takeover_eval_window_remaining", "takeover_cooldown_eval_remaining", "takeover_balance_gate", "takeover_scene_gate_gate", "takeover_balance_ok", "takeover_scene_gate_ok", "takeover_reward_ok", "takeover_ready_score",
    "takeover_selector_gate_ok", "takeover_selector_recent_pref", "takeover_selector_recent_clear", "takeover_selector_recent_cov", "takeover_selector_recent_target", "takeover_selector_recent_target_clear", "takeover_selector_recent_target_cov", "takeover_selector_proto_target", "takeover_selector_proto_sec", "takeover_joint_elapsed",
    "eval_return", "eval_reward_mean", "eval_match_rate", "eval_oracle_match_rate", "eval_pref_match_rate", "eval_macro_match_rate", "eval_target_sec_match_rate", "eval_target_urg_match_rate", "eval_target_nor_match_rate", "eval_score", "eval_guidance_disabled", "eval_weighted_return", "eval_weighted_match_rate", "eval_weighted_pref_match_rate", "eval_weighted_macro_match_rate", "eval_weighted_overdue_mean", "eval_weighted_score", "eval_split_role",
    "guided_eval_return", "guided_eval_reward_mean", "guided_eval_match_rate", "guided_eval_oracle_match_rate", "guided_eval_pref_match_rate", "guided_eval_macro_match_rate", "guided_eval_target_sec_match_rate", "guided_eval_target_urg_match_rate", "guided_eval_target_nor_match_rate", "guided_eval_score", "guided_eval_guidance_disabled", "guided_eval_weighted_return", "guided_eval_weighted_match_rate", "guided_eval_weighted_pref_match_rate", "guided_eval_weighted_macro_match_rate", "guided_eval_weighted_overdue_mean", "guided_eval_weighted_score", "guided_eval_split_role",
    "proto_eval_reward_mean", "proto_eval_commit_rate", "proto_eval_match_req_rate", "proto_eval_match_selector_target_rate", "proto_eval_match_oracle_rate", "proto_eval_match_pref_rate", "proto_eval_target_sec_match_rate", "proto_eval_target_urg_match_rate", "proto_eval_target_nor_match_rate", "proto_eval_min_target_match_rate", "proto_eval_macro_match_rate", "proto_eval_sel_sec_share", "proto_eval_sel_urg_share", "proto_eval_sel_nor_share", "proto_eval_req_sec_share", "proto_eval_req_urg_share", "proto_eval_req_nor_share", "proto_eval_req_alignment_gap", "proto_eval_urg_overselect", "proto_eval_balanced_gate_penalty", "proto_eval_scene_gate_penalty", "proto_eval_max_selected_share", "proto_eval_selection_balance", "proto_eval_low_target_penalty", "proto_eval_m_exec_mean", "proto_eval_n_mean", "proto_eval_used_n_mean", "proto_eval_budget_utilization", "proto_eval_cap_utilization", "proto_eval_reward_system_mean", "proto_eval_reward_proxy_mean", "proto_eval_reward_system_base_mean", "proto_eval_reward_system_delta_mean", "proto_eval_reward_system_penalty_mean", "proto_eval_reward_score", "proto_eval_balanced_score", "proto_eval_score", "proto_eval_guidance_disabled", "proto_eval_split_role", "proto_eval_score_version",
    "proto_eval_backlog_delta_reward", "proto_eval_overdue_delta_reward", "proto_eval_wait_delta_reward",
    "eval_sel_sec_share", "eval_sel_urg_share", "eval_sel_nor_share",
    "guided_eval_sel_sec_share", "guided_eval_sel_urg_share", "guided_eval_sel_nor_share",
    "eval_m_mean", "eval_n_mean", "eval_used_mean", "eval_goal_mean", "eval_overdue_mean",
    "guided_eval_m_mean", "guided_eval_n_mean", "guided_eval_used_mean", "guided_eval_goal_mean", "guided_eval_overdue_mean",
    "committee_size", "backup_fill_used", "t_recruit", "t_build", "t_pbft", "t_vrf",
    "leader_prev_id", "leader_next_id", "leader_prev_id_raw", "leader_next_id_raw",
    "committee_recruiter_leader_id_raw",
]

EPISODE_FIELDS = [
    "episode", "scene", "train_phase", "teacher_force_mean", "episode_return", "episode_reward_mean",
    "req_majority", "sel_majority",
    "pref_match_rate", "pref_clear_match_rate", "pref_clear_coverage", "pref_gap_mean",
    "target_match_rate", "target_clear_match_rate", "target_clear_coverage", "target_gap_mean",
    "target_sec_match_rate", "target_urg_match_rate", "target_nor_match_rate",
    "selector_online_guidance_scale", "selector_online_semantic_coef_active", "selector_online_semantic_max_mix_active", "selector_guidance_affects_execution",
    "backend_name", "backend_execution_mode", "backend_rpc_method",
    "committee_size", "committee_requested_size", "committee_recruited_count", "committee_backfill_count",
    "leader_prev_id", "leader_next_id", "leader_prev_id_raw", "leader_next_id_raw",
    "committee_recruiter_leader_id", "committee_recruiter_leader_id_raw",
    "vrf_output_count", "vrf_valid_count",
    "fisco_consensus_mode", "fisco_wrapper_commit_mode", "fisco_selected_main_channel",
    "fisco_candidate_node_count", "fisco_pending_tx_size", "fisco_pbft_view",
    "fisco_submit_attempted", "fisco_submit_success", "fisco_receipt_status",
    "proposal_m_mean", "proposal_n_mean",
    "major_exec_ch", "major_exec_m", "major_exec_n", "major_exec_used", "major_exec_goal", "major_exec_pressure",
    "update_mode", "update_policy_scope", "joint_schedule_phase", "config_late_soft_lock", "config_late_soft_lock_active", "joint_selector_boost_remaining", "joint_selector_adaptive_target", "joint_selector_adaptive_pref", "joint_selector_adaptive_clear", "joint_block_phase", "joint_block_round", "joint_block_repeat", "joint_block_remaining", "joint_block_gate_target", "joint_block_gate_pref", "joint_block_gate_clear", "update_loss", "update_loss_pi", "update_loss_vf", "update_entropy",
    "update_loss_sel", "update_loss_sel_aux", "update_loss_req_align", "update_loss_sel_pref_guard", "update_loss_sel_urg_overselect", "update_loss_sel_collapse", "update_loss_sel_anchor_kl", "update_loss_cfg_anchor", "update_loss_ref_order", "update_loss_ref_anchor", "update_loss_cfg_ref", "update_loss_cfg_goal", "update_selector_bc_coef",
    "selector_refresh_loss", "selector_refresh_acc", "selector_refresh_steps", "selector_replay_size",
    "selector_refresh_sec_frac", "selector_refresh_urg_frac", "selector_refresh_nor_frac",
    "takeover_candidate", "takeover_pre_active", "takeover_ready", "takeover_active", "takeover_value_mode", "takeover_freeze_selector", "takeover_freeze_backbone", "takeover_eval_window_remaining", "takeover_cooldown_eval_remaining", "takeover_balance_gate", "takeover_scene_gate_gate", "takeover_balance_ok", "takeover_scene_gate_ok", "takeover_reward_ok", "takeover_ready_score",
    "takeover_selector_gate_ok", "takeover_selector_recent_pref", "takeover_selector_recent_clear", "takeover_selector_recent_cov", "takeover_selector_recent_target", "takeover_selector_recent_target_clear", "takeover_selector_recent_target_cov", "takeover_selector_proto_target", "takeover_selector_proto_sec", "takeover_joint_elapsed",
    "eval_return", "eval_reward_mean", "eval_match_rate", "eval_oracle_match_rate", "eval_pref_match_rate", "eval_macro_match_rate", "eval_target_sec_match_rate", "eval_target_urg_match_rate", "eval_target_nor_match_rate", "eval_score", "eval_guidance_disabled", "eval_weighted_return", "eval_weighted_match_rate", "eval_weighted_pref_match_rate", "eval_weighted_macro_match_rate", "eval_weighted_overdue_mean", "eval_weighted_score", "eval_split_role",
    "guided_eval_return", "guided_eval_reward_mean", "guided_eval_match_rate", "guided_eval_oracle_match_rate", "guided_eval_pref_match_rate", "guided_eval_macro_match_rate", "guided_eval_target_sec_match_rate", "guided_eval_target_urg_match_rate", "guided_eval_target_nor_match_rate", "guided_eval_score", "guided_eval_guidance_disabled", "guided_eval_weighted_return", "guided_eval_weighted_match_rate", "guided_eval_weighted_pref_match_rate", "guided_eval_weighted_macro_match_rate", "guided_eval_weighted_overdue_mean", "guided_eval_weighted_score", "guided_eval_split_role",
    "proto_eval_reward_mean", "proto_eval_commit_rate", "proto_eval_match_req_rate", "proto_eval_match_selector_target_rate", "proto_eval_match_oracle_rate", "proto_eval_match_pref_rate", "proto_eval_target_sec_match_rate", "proto_eval_target_urg_match_rate", "proto_eval_target_nor_match_rate", "proto_eval_min_target_match_rate", "proto_eval_macro_match_rate", "proto_eval_sel_sec_share", "proto_eval_sel_urg_share", "proto_eval_sel_nor_share", "proto_eval_req_sec_share", "proto_eval_req_urg_share", "proto_eval_req_nor_share", "proto_eval_req_alignment_gap", "proto_eval_urg_overselect", "proto_eval_balanced_gate_penalty", "proto_eval_scene_gate_penalty", "proto_eval_max_selected_share", "proto_eval_selection_balance", "proto_eval_low_target_penalty", "proto_eval_m_exec_mean", "proto_eval_n_mean", "proto_eval_used_n_mean", "proto_eval_budget_utilization", "proto_eval_cap_utilization", "proto_eval_reward_system_mean", "proto_eval_reward_proxy_mean", "proto_eval_reward_system_base_mean", "proto_eval_reward_system_delta_mean", "proto_eval_reward_system_penalty_mean", "proto_eval_reward_score", "proto_eval_balanced_score", "proto_eval_score", "proto_eval_guidance_disabled", "proto_eval_split_role", "proto_eval_score_version",
    "proto_eval_backlog_delta_reward", "proto_eval_overdue_delta_reward", "proto_eval_wait_delta_reward",
    "eval_sel_sec_share", "eval_sel_urg_share", "eval_sel_nor_share",
    "guided_eval_sel_sec_share", "guided_eval_sel_urg_share", "guided_eval_sel_nor_share",
    "eval_m_mean", "eval_n_mean", "eval_used_mean", "eval_goal_mean", "eval_overdue_mean",
    "guided_eval_m_mean", "guided_eval_n_mean", "guided_eval_used_mean", "guided_eval_goal_mean", "guided_eval_overdue_mean",
]


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--steps_per_ep", type=int, default=50)
    p.add_argument("--update_every_ep", type=int, default=4)
    p.add_argument("--data_mode", type=str, default="physionet", choices=["physionet", "synthetic"])
    p.add_argument("--set_dir", type=str, default="rl/data/set-a")
    p.add_argument("--outcomes", type=str, default="rl/data/Outcomes-a.txt")
    p.add_argument("--warmup_rounds", type=int, default=2)
    p.add_argument("--tx_gen_rate", type=int, default=120)
    p.add_argument("--max_txpool_capacity", type=int, default=10000)
    p.add_argument("--m_min", type=int, default=8)
    p.add_argument("--m_max", type=int, default=28)
    p.add_argument("--n_min", type=int, default=20)
    p.add_argument("--n_max", type=int, default=220)
    p.add_argument("--committee_update_interval", type=int, default=10)
    p.add_argument("--execution_validator_count", type=int, default=11)
    p.add_argument("--align_execution_budget", type=int, default=1)
    p.add_argument("--include_execution_hints", type=int, default=1)
    p.add_argument("--allow_partial_load", type=int, default=1)
    p.add_argument("--prototype_finetune", type=int, default=0)
    p.add_argument("--prototype_chain_backend", type=str, default="local_multinode")
    p.add_argument("--prototype_chain_rpc_endpoint", type=str, default="")
    p.add_argument("--prototype_chain_id", type=str, default="real_chain")
    p.add_argument("--prototype_chain_rpc_timeout_s", type=float, default=5.0)
    p.add_argument("--prototype_chain_rpc_strict", type=int, default=0)
    p.add_argument("--prototype_chain_execution_mode", type=str, default="train", choices=["shadow", "execute", "train"])
    p.add_argument("--prototype_chain_reset_policy", type=str, default="session", choices=["session", "hard", "none"])
    p.add_argument("--prototype_chain_run_id", type=str, default="")
    p.add_argument("--prototype_chain_rpc_method_snapshot", type=str, default="rl_getTxPoolSnapshot")
    p.add_argument("--prototype_chain_rpc_method_select", type=str, default="rl_onBlockSelected")
    p.add_argument("--prototype_chain_rpc_method_round", type=str, default="rl_runConsensusRound")
    p.add_argument("--prototype_chain_rpc_method_ingest", type=str, default="rl_ingestTxs")
    p.add_argument("--prototype_chain_rpc_method_reset", type=str, default="rl_reset")
    p.add_argument("--prototype_chain_shadow_consensus_rpc", type=int, default=0)
    p.add_argument("--prototype_local_base_latency_ms", type=float, default=0.0)
    p.add_argument("--prototype_local_latency_jitter_ms", type=float, default=0.0)
    p.add_argument("--prototype_local_node_failure_prob", type=float, default=0.0)
    p.add_argument("--prototype_local_confirmation_delay_rounds", type=int, default=0)
    p.add_argument("--prototype_local_snapshot_lag_rounds", type=int, default=0)
    p.add_argument("--prototype_local_recruitment_window", type=float, default=1.0)
    p.add_argument("--sec_deadline_lo", type=int, default=14)
    p.add_argument("--sec_deadline_hi", type=int, default=24)
    p.add_argument("--urg_deadline_lo", type=int, default=4)
    p.add_argument("--urg_deadline_hi", type=int, default=8)
    p.add_argument("--nor_deadline_lo", type=int, default=10)
    p.add_argument("--nor_deadline_hi", type=int, default=18)
    p.add_argument("--deadline_compress", type=float, default=1.0)
    p.add_argument("--overdue_grace_sec", type=int, default=8)
    p.add_argument("--overdue_grace_urg", type=int, default=4)
    p.add_argument("--overdue_grace_nor", type=int, default=6)
    p.add_argument("--n_goal_cap_arrival_mix", type=float, default=0.60)
    p.add_argument("--n_goal_cap_overdue_mix", type=float, default=1.10)
    p.add_argument("--n_goal_cap_slack", type=float, default=0.10)
    p.add_argument("--override_pressure_margin", type=float, default=0.12)
    p.add_argument("--override_wait_trigger", type=float, default=1.00)
    p.add_argument("--override_overdue_trigger", type=float, default=0.18)
    p.add_argument("--override_pref_gap_relax", type=float, default=0.12)
    p.add_argument("--override_mix_temp", type=float, default=0.55)
    p.add_argument("--override_max_mix", type=float, default=0.75)
    p.add_argument("--override_activation_threshold", type=float, default=0.18)
    p.add_argument("--override_urg_extra_margin", type=float, default=0.10)
    p.add_argument("--override_urg_extra_wait", type=float, default=0.20)
    p.add_argument("--override_urg_extra_overdue", type=float, default=0.12)
    p.add_argument("--override_urg_mix_scale", type=float, default=0.60)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--update_epochs", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.20)
    p.add_argument("--vf_coef", type=float, default=0.50)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--round_log", type=str, default="compact", choices=["off", "compact"])
    p.add_argument("--eval_every_ep", type=int, default=20)
    p.add_argument("--eval_scene_count", type=int, default=5)
    p.add_argument("--eval_use_weighted_for_selection", type=int, default=0)
    p.add_argument("--eval_scene_weight_real", type=float, default=0.20)
    p.add_argument("--eval_scene_weight_balanced", type=float, default=0.20)
    p.add_argument("--eval_scene_weight_sec", type=float, default=0.20)
    p.add_argument("--eval_scene_weight_urg", type=float, default=0.20)
    p.add_argument("--eval_scene_weight_nor", type=float, default=0.20)
    p.add_argument("--eval_disable_online_guidance", type=int, default=1)
    p.add_argument("--eval_freeze_reward_scales", type=int, default=1)
    p.add_argument("--guided_eval_enable", type=int, default=0)
    p.add_argument("--selector_guidance_affects_execution", type=int, default=0)
    p.add_argument("--selector_online_guidance_decay_enable", type=int, default=1)
    p.add_argument("--selector_online_guidance_decay_start_ratio", type=float, default=0.25)
    p.add_argument("--selector_online_guidance_decay_end_ratio", type=float, default=0.90)
    p.add_argument("--selector_online_guidance_final_scale", type=float, default=0.28)
    p.add_argument("--selector_warmup_ep", type=int, default=220)
    p.add_argument("--selector_pretrain_ep", type=int, default=50)
    p.add_argument("--config_pretrain_ep", type=int, default=10)
    p.add_argument("--selector_bc_coef", type=float, default=1.0)
    p.add_argument("--selector_bc_floor", type=float, default=0.34)
    p.add_argument("--selector_teacher_force_ep", type=int, default=100)
    p.add_argument("--selector_teacher_force_start", type=float, default=0.30)
    p.add_argument("--selector_teacher_force_floor", type=float, default=0.08)
    p.add_argument("--selector_pretrain_force_start", type=float, default=0.85)
    p.add_argument("--selector_pretrain_force_end", type=float, default=0.20)
    p.add_argument("--selector_teacher_force_sec_boost", type=float, default=1.60)
    p.add_argument("--selector_teacher_force_urg_boost", type=float, default=0.95)
    p.add_argument("--selector_teacher_force_nor_boost", type=float, default=1.80)
    p.add_argument("--selector_target_sharpness", type=float, default=3.0)
    p.add_argument("--selector_joint_coef", type=float, default=4.2)
    p.add_argument("--selector_target_sec_coef", type=float, default=2.60)
    p.add_argument("--selector_target_urg_coef", type=float, default=1.45)
    p.add_argument("--selector_target_nor_coef", type=float, default=1.90)
    p.add_argument("--selector_hard_sample_boost", type=float, default=1.80)
    p.add_argument("--selector_aux_epochs", type=int, default=3)
    p.add_argument("--selector_aux_coef", type=float, default=2.1)
    p.add_argument("--selector_req_align_coef", type=float, default=0.08)
    p.add_argument("--selector_req_align_sec_weight", type=float, default=1.28)
    p.add_argument("--selector_req_align_urg_weight", type=float, default=1.10)
    p.add_argument("--selector_req_align_nor_weight", type=float, default=1.30)
    p.add_argument("--selector_pref_guard_coef", type=float, default=0.18)
    p.add_argument("--selector_target_obey_margin", type=float, default=0.03)
    p.add_argument("--selector_target_obey_sec_coef", type=float, default=1.75)
    p.add_argument("--selector_target_obey_urg_coef", type=float, default=1.20)
    p.add_argument("--selector_target_obey_nor_coef", type=float, default=1.22)
    p.add_argument("--selector_collapse_coef", type=float, default=0.22)
    p.add_argument("--selector_urg_overselect_coef", type=float, default=0.17)
    p.add_argument("--selector_urg_overselect_margin", type=float, default=0.05)
    p.add_argument("--selector_anchor_cfg_coef", type=float, default=0.12)
    p.add_argument("--joint_cfg_detach_backbone", type=int, default=1)
    p.add_argument("--joint_block_enable", type=int, default=0)
    p.add_argument("--joint_block_start_ep", type=int, default=0)
    p.add_argument("--joint_block_selector_ep", type=int, default=6)
    p.add_argument("--joint_block_config_ep", type=int, default=18)
    p.add_argument("--joint_block_gate_window", type=int, default=8)
    p.add_argument("--joint_block_gate_target", type=float, default=0.62)
    p.add_argument("--joint_block_gate_pref", type=float, default=0.58)
    p.add_argument("--joint_block_gate_clear", type=float, default=0.60)
    p.add_argument("--joint_block_selector_repeat_max", type=int, default=2)
    p.add_argument("--joint_alternating_enable", type=int, default=0)
    p.add_argument("--joint_cfg_only_cycle_ep", type=int, default=3)
    p.add_argument("--joint_selector_maint_cycle_ep", type=int, default=1)
    p.add_argument("--joint_selector_maint_start_ep", type=int, default=0)
    p.add_argument("--joint_selector_adaptive_enable", type=int, default=0)
    p.add_argument("--joint_selector_adaptive_window", type=int, default=6)
    p.add_argument("--joint_selector_adaptive_min_target", type=float, default=0.68)
    p.add_argument("--joint_selector_adaptive_min_pref", type=float, default=0.62)
    p.add_argument("--joint_selector_adaptive_min_clear", type=float, default=0.68)
    p.add_argument("--joint_selector_adaptive_boost_ep", type=int, default=1)
    p.add_argument("--joint_cfg_only_proxy_adv_scale", type=float, default=0.20)
    p.add_argument("--joint_selector_maint_system_adv_scale", type=float, default=0.35)
    p.add_argument("--joint_selector_maint_proxy_adv_scale", type=float, default=1.10)
    p.add_argument("--joint_selector_maint_bc_scale", type=float, default=1.15)
    p.add_argument("--joint_selector_maint_joint_scale", type=float, default=1.15)
    p.add_argument("--joint_selector_maint_aux_scale", type=float, default=1.10)
    p.add_argument("--joint_selector_maint_req_align_scale", type=float, default=1.10)
    p.add_argument("--joint_selector_maint_pref_guard_scale", type=float, default=1.10)
    p.add_argument("--joint_selector_maint_teacher_force_scale", type=float, default=1.15)
    p.add_argument("--joint_selector_anchor_enable", type=int, default=1)
    p.add_argument("--joint_selector_anchor_kl_coef", type=float, default=0.03)
    p.add_argument("--joint_selector_anchor_cfg_scale", type=float, default=0.0)
    p.add_argument("--reward_selector_scale", type=float, default=1.25)
    p.add_argument("--reward_config_scale", type=float, default=0.88)
    p.add_argument("--selector_target_delta_scale", type=float, default=0.98)
    p.add_argument("--best_match_weight", type=float, default=110.0)
    p.add_argument("--best_macro_match_weight", type=float, default=70.0)
    p.add_argument("--best_pref_weight", type=float, default=35.0)
    p.add_argument("--best_oracle_weight", type=float, default=18.0)
    p.add_argument("--best_overdue_weight", type=float, default=0.02)
    p.add_argument("--prototype_eval_every_ep", type=int, default=20)
    p.add_argument("--prototype_eval_rounds", type=int, default=40)
    p.add_argument("--prototype_eval_scene_count", type=int, default=5)
    p.add_argument("--prototype_best_reward_weight", type=float, default=1.0)
    p.add_argument("--prototype_best_req_weight", type=float, default=20.0)
    p.add_argument("--prototype_best_target_weight", type=float, default=30.0)
    p.add_argument("--prototype_best_macro_weight", type=float, default=20.0)
    p.add_argument("--prototype_best_nor_weight", type=float, default=35.0)
    p.add_argument("--prototype_best_min_target_weight", type=float, default=42.0)
    p.add_argument("--prototype_best_balance_weight", type=float, default=24.0)
    p.add_argument("--prototype_best_collapse_penalty_weight", type=float, default=30.0)
    p.add_argument("--prototype_best_low_target_penalty_weight", type=float, default=31.0)
    p.add_argument("--prototype_best_req_gap_weight", type=float, default=18.0)
    p.add_argument("--prototype_best_urg_overselect_weight", type=float, default=19.0)
    p.add_argument("--prototype_balanced_target_floor", type=float, default=0.12)
    p.add_argument("--prototype_balanced_share_floor", type=float, default=0.07)
    p.add_argument("--prototype_balanced_gate_weight", type=float, default=76.0)
    p.add_argument("--prototype_class_target_floor", type=float, default=0.23)
    p.add_argument("--prototype_sec_target_floor", type=float, default=0.32)
    p.add_argument("--prototype_sec_target_weight", type=float, default=4.4)
    p.add_argument("--prototype_class_target_drop_margin", type=float, default=0.10)
    p.add_argument("--prototype_best_budget_util_weight", type=float, default=0.5)
    p.add_argument("--prototype_best_cap_util_weight", type=float, default=0.2)
    p.add_argument("--prototype_best_commit_weight", type=float, default=6.0)
    p.add_argument("--no_load", action="store_true")
    p.add_argument("--model_path", type=str, default="logs/ppo_dynamic_aging.pt")
    p.add_argument("--save_final_model", type=int, default=1)
    p.add_argument("--metrics_csv", type=str, default="")
    p.add_argument("--episode_metrics_csv", type=str, default="")
    p.add_argument("--stage1_ratio", type=float, default=0.4)
    p.add_argument("--real_prob_stage2", type=float, default=0.7)
    p.add_argument("--joint_scene_balanced_weight", type=float, default=0.10)
    p.add_argument("--joint_scene_sec_weight", type=float, default=0.40)
    p.add_argument("--joint_scene_urg_weight", type=float, default=0.10)
    p.add_argument("--joint_scene_nor_weight", type=float, default=0.40)
    p.add_argument("--prototype_real_prob_stage2", type=float, default=0.05)
    p.add_argument("--prototype_joint_scene_balanced_weight", type=float, default=0.34)
    p.add_argument("--prototype_joint_scene_sec_weight", type=float, default=0.39)
    p.add_argument("--prototype_joint_scene_urg_weight", type=float, default=0.01)
    p.add_argument("--prototype_joint_scene_nor_weight", type=float, default=0.29)
    p.add_argument("--prototype_selector_late_start_ratio", type=float, default=0.75)
    p.add_argument("--prototype_selector_bc_late_scale", type=float, default=1.10)
    p.add_argument("--prototype_teacher_force_late_scale", type=float, default=0.50)
    p.add_argument("--prototype_selector_joint_late_scale", type=float, default=1.05)
    p.add_argument("--prototype_selector_aux_late_scale", type=float, default=0.95)
    p.add_argument("--prototype_align_reward_base_scale", type=float, default=0.10)
    p.add_argument("--prototype_align_reward_late_scale", type=float, default=0.10)
    p.add_argument("--prototype_req_align_late_scale", type=float, default=1.15)
    p.add_argument("--config_late_stabilize_enable", type=int, default=0)
    p.add_argument("--config_late_start_ratio", type=float, default=0.55)
    p.add_argument("--config_late_min_joint_ep", type=int, default=80)
    p.add_argument("--config_late_patience", type=int, default=1)
    p.add_argument("--config_late_reward_margin", type=float, default=0.20)
    p.add_argument("--config_late_lr_scale", type=float, default=0.25)
    p.add_argument("--config_late_update_epochs_scale", type=float, default=0.50)
    p.add_argument("--config_late_ent_scale", type=float, default=0.35)
    p.add_argument("--config_late_anchor_cfg_scale", type=float, default=8.0)
    p.add_argument("--config_late_anchor_kl_coef", type=float, default=0.0)
    p.add_argument("--config_late_freeze_selector", type=int, default=1)
    p.add_argument("--config_late_force_target_prob", type=float, default=0.0)
    p.add_argument("--config_late_system_force_target_prob", type=float, default=0.0)
    p.add_argument("--config_late_free_teacher_force_cap", type=float, default=0.05)
    p.add_argument("--config_late_free_selector_grad_scale", type=float, default=0.45)
    p.add_argument("--config_late_system_drop_margin", type=float, default=0.25)
    p.add_argument("--config_late_system_lr_scale", type=float, default=0.60)
    p.add_argument("--config_late_system_update_epochs_scale", type=float, default=1.00)
    p.add_argument("--config_late_system_ent_scale", type=float, default=0.70)
    p.add_argument("--config_late_system_anchor_cfg_scale", type=float, default=2.5)
    p.add_argument("--config_late_system_reward_system_scale", type=float, default=1.35)
    p.add_argument("--config_late_system_reward_proxy_scale", type=float, default=0.45)
    p.add_argument("--config_late_restore_best_on_enable", type=int, default=0)
    p.add_argument("--config_late_eval_window", type=int, default=3)
    p.add_argument("--config_late_score_drop_margin", type=float, default=0.75)
    p.add_argument("--config_late_hold_after_regress", type=int, default=0)
    p.add_argument("--config_late_hold_max_ep", type=int, default=0)
    p.add_argument("--config_late_soft_lock_after_success", type=int, default=0)
    p.add_argument("--config_late_soft_lock_after_hold", type=int, default=0)
    p.add_argument("--prototype_joint_cfg_selector_bc_enable", type=int, default=0)
    p.add_argument("--prototype_joint_cfg_selector_bc_start_ratio", type=float, default=0.60)
    p.add_argument("--prototype_scene_adapt_enable", type=int, default=0)
    p.add_argument("--prototype_scene_adapt_late_gain_scale", type=float, default=0.55)
    p.add_argument("--prototype_scene_schedule_late_ema_scale", type=float, default=0.55)
    p.add_argument("--prototype_proxy_reward_late_scale", type=float, default=0.60)
    p.add_argument("--prototype_proxy_reward_takeover_scale", type=float, default=0.20)
    p.add_argument("--prototype_reward_takeover_start_ratio", type=float, default=0.45)
    p.add_argument("--prototype_takeover_enable", type=int, default=0)
    p.add_argument("--prototype_takeover_min_joint_full_ep", type=int, default=80)
    p.add_argument("--prototype_takeover_selector_gate_enable", type=int, default=1)
    p.add_argument("--prototype_takeover_selector_gate_window", type=int, default=12)
    p.add_argument("--prototype_takeover_selector_gate_min_pref", type=float, default=0.66)
    p.add_argument("--prototype_takeover_selector_gate_min_clear", type=float, default=0.70)
    p.add_argument("--prototype_takeover_selector_gate_min_target", type=float, default=0.66)
    p.add_argument("--prototype_takeover_selector_gate_min_target_clear", type=float, default=0.70)
    p.add_argument("--prototype_takeover_selector_gate_min_coverage", type=float, default=0.60)
    p.add_argument("--prototype_takeover_selector_gate_require_proto", type=int, default=1)
    p.add_argument("--prototype_takeover_selector_gate_min_proto_target", type=float, default=0.55)
    p.add_argument("--final_test_enable", type=int, default=0)
    p.add_argument("--final_test_set_dir", type=str, default="rl/data/set-b")
    p.add_argument("--final_test_outcomes", type=str, default="rl/data/Outcomes-b.txt")
    p.add_argument("--final_test_scene_count", type=int, default=5)
    p.add_argument("--final_test_model_selector", type=str, default="best_score", choices=["best_score", "best_match", "best_macro", "best_return", "best_proto", "current"])
    p.add_argument("--final_test_disable_online_guidance", type=int, default=1)
    p.add_argument("--final_test_output", type=str, default="")
    p.add_argument("--final_test_chain_backend", type=str, default="")
    p.add_argument("--final_test_chain_rpc_endpoint", type=str, default="")
    p.add_argument("--final_test_chain_id", type=str, default="")
    p.add_argument("--final_test_chain_rpc_timeout_s", type=float, default=-1.0)
    p.add_argument("--final_test_chain_rpc_strict", type=int, default=-1)
    p.add_argument("--final_test_chain_execution_mode", type=str, default="", choices=["", "shadow", "execute", "train"])
    p.add_argument("--final_test_chain_reset_policy", type=str, default="", choices=["", "session", "hard", "none"])
    p.add_argument("--final_test_chain_run_id", type=str, default="")
    p.add_argument("--final_test_chain_shadow_consensus_rpc", type=int, default=-1)
    p.add_argument("--final_test_force_m", type=int, default=0)
    p.add_argument("--final_test_force_n", type=int, default=-1)
    p.add_argument("--final_test_resource_penalty_scale", type=float, default=1.0)
    p.add_argument("--final_test_resource_score_weight", type=float, default=0.0)
    p.add_argument(
        "--final_test_channel_mode",
        type=str,
        default="",
        choices=["", "policy", "round_robin", "SEC", "URG", "NOR", "target", "max_pressure", "max_queue", "max_overdue"],
    )
    p.add_argument("--prototype_takeover_selector_gate_min_proto_sec", type=float, default=0.16)
    p.add_argument("--prototype_takeover_min_balance", type=float, default=0.10)
    p.add_argument("--prototype_takeover_max_scene_gate", type=float, default=0.80)
    p.add_argument("--prototype_takeover_lr_scale", type=float, default=0.25)
    p.add_argument("--prototype_takeover_ent_scale", type=float, default=0.50)
    p.add_argument("--prototype_takeover_update_epochs_scale", type=float, default=0.50)
    p.add_argument("--prototype_takeover_anchor_kl_coef", type=float, default=0.35)
    p.add_argument("--prototype_takeover_anchor_cfg_scale", type=float, default=8.0)
    p.add_argument("--prototype_takeover_system_adv_scale", type=float, default=1.0)
    p.add_argument("--prototype_takeover_proxy_adv_scale", type=float, default=0.30)
    p.add_argument("--prototype_takeover_selector_joint_scale", type=float, default=0.20)
    p.add_argument("--prototype_takeover_selector_aux_scale", type=float, default=0.16)
    p.add_argument("--prototype_takeover_selector_req_align_scale", type=float, default=0.35)
    p.add_argument("--prototype_takeover_selector_pref_guard_scale", type=float, default=0.85)
    p.add_argument("--prototype_takeover_selector_urg_scale", type=float, default=1.20)
    p.add_argument("--prototype_takeover_selector_collapse_scale", type=float, default=1.80)
    p.add_argument("--prototype_takeover_anchor_refresh_delta", type=float, default=0.25)
    p.add_argument("--prototype_takeover_eval_window", type=int, default=3)
    p.add_argument("--prototype_takeover_cooldown_eval_window", type=int, default=1)
    p.add_argument("--prototype_takeover_restore_on_regress", type=int, default=1)
    p.add_argument("--prototype_takeover_restore_best_on_start", type=int, default=1)
    p.add_argument("--prototype_takeover_freeze_scene_schedule", type=int, default=1)
    p.add_argument("--prototype_takeover_eval_every_ep", type=int, default=5)
    p.add_argument("--prototype_takeover_freeze_selector", type=int, default=1)
    p.add_argument("--prototype_takeover_freeze_backbone", type=int, default=1)
    p.add_argument("--prototype_joint_late_freeze_selector", type=int, default=1)
    p.add_argument("--prototype_joint_late_freeze_backbone", type=int, default=1)
    p.add_argument("--prototype_pre_takeover_freeze_selector", type=int, default=1)
    p.add_argument("--prototype_pre_takeover_freeze_backbone", type=int, default=1)
    p.add_argument("--prototype_joint_late_selector_grad_scale", type=float, default=0.20)
    p.add_argument("--prototype_pre_takeover_selector_grad_scale", type=float, default=0.12)
    p.add_argument("--prototype_takeover_selector_grad_scale", type=float, default=0.08)
    p.add_argument("--prototype_restore_best_selector_on_takeover", type=int, default=1)
    p.add_argument("--prototype_joint_late_force_target_selector", type=int, default=0)
    p.add_argument("--prototype_pre_takeover_force_target_selector", type=int, default=0)
    p.add_argument("--prototype_takeover_force_target_selector", type=int, default=0)
    p.add_argument("--prototype_joint_late_config_policy_only", type=int, default=1)
    p.add_argument("--prototype_pre_takeover_config_policy_only", type=int, default=1)
    p.add_argument("--prototype_takeover_config_policy_only", type=int, default=1)
    p.add_argument("--selector_refresh_enable", type=int, default=1)
    p.add_argument("--selector_refresh_capacity", type=int, default=6000)
    p.add_argument("--selector_refresh_batch", type=int, default=384)
    p.add_argument("--selector_refresh_epochs", type=int, default=1)
    p.add_argument("--selector_refresh_every_update", type=int, default=1)
    p.add_argument("--selector_refresh_lr_scale", type=float, default=0.45)
    p.add_argument("--selector_refresh_entropy_coef", type=float, default=0.002)
    p.add_argument("--selector_refresh_update_backbone", type=int, default=0)
    p.add_argument("--selector_refresh_allow_forced_cfg", type=int, default=0)
    p.add_argument("--selector_refresh_allow_hold", type=int, default=1)
    p.add_argument("--selector_refresh_sec_sample_weight", type=float, default=1.25)
    p.add_argument("--selector_refresh_urg_sample_weight", type=float, default=1.30)
    p.add_argument("--selector_refresh_nor_sample_weight", type=float, default=0.90)
    p.add_argument("--selector_refresh_gap_sample_boost", type=float, default=0.45)
    p.add_argument("--selector_refresh_min_sec_frac", type=float, default=0.12)
    p.add_argument("--selector_refresh_min_nor_frac", type=float, default=0.12)
    p.add_argument("--selector_refresh_max_urg_frac", type=float, default=0.82)
    p.add_argument("--selector_refresh_target_ema", type=float, default=0.25)
    p.add_argument("--selector_refresh_soft_balance_strength", type=float, default=0.60)
    p.add_argument("--selector_refresh_stratified_enable", type=int, default=1)
    p.add_argument("--selector_refresh_sample_replace", type=int, default=1)
    p.add_argument("--prototype_pre_takeover_ready_score_min", type=int, default=1)
    p.add_argument("--prototype_takeover_ready_score_min", type=int, default=2)
    p.add_argument("--prototype_pre_takeover_lr_scale", type=float, default=0.60)
    p.add_argument("--prototype_pre_takeover_ent_scale", type=float, default=0.85)
    p.add_argument("--prototype_pre_takeover_update_epochs_scale", type=float, default=0.75)
    p.add_argument("--prototype_pre_takeover_anchor_kl_coef", type=float, default=0.12)
    p.add_argument("--prototype_pre_takeover_anchor_cfg_scale", type=float, default=2.5)
    p.add_argument("--prototype_pre_takeover_system_adv_scale", type=float, default=1.20)
    p.add_argument("--prototype_pre_takeover_proxy_adv_scale", type=float, default=0.60)
    p.add_argument("--prototype_pre_takeover_selector_joint_scale", type=float, default=0.45)
    p.add_argument("--prototype_pre_takeover_selector_aux_scale", type=float, default=0.32)
    p.add_argument("--prototype_pre_takeover_selector_req_align_scale", type=float, default=0.35)
    p.add_argument("--prototype_pre_takeover_selector_pref_guard_scale", type=float, default=0.70)
    p.add_argument("--prototype_pre_takeover_selector_urg_scale", type=float, default=0.80)
    p.add_argument("--prototype_pre_takeover_selector_collapse_scale", type=float, default=1.25)
    p.add_argument("--prototype_pre_takeover_reward_base_scale", type=float, default=1.0)
    p.add_argument("--prototype_pre_takeover_reward_delta_scale", type=float, default=1.35)
    p.add_argument("--prototype_pre_takeover_reward_penalty_scale", type=float, default=0.70)
    p.add_argument("--prototype_pre_takeover_proxy_reward_scale", type=float, default=0.28)
    p.add_argument("--prototype_scene_schedule_ema", type=float, default=0.38)
    p.add_argument("--prototype_takeover_patience", type=int, default=4)
    p.add_argument("--prototype_takeover_score_delta", type=float, default=0.18)
    p.add_argument("--prototype_takeover_min_eval_before_stop", type=int, default=4)
    p.add_argument("--prototype_restore_best_proto_reward_on_finish", type=int, default=1)
    p.add_argument("--prototype_takeover_reward_base_scale", type=float, default=1.0)
    p.add_argument("--prototype_takeover_reward_delta_scale", type=float, default=1.80)
    p.add_argument("--prototype_takeover_reward_penalty_scale", type=float, default=0.40)
    p.add_argument("--prototype_scene_adapt_gain", type=float, default=2.0)
    p.add_argument("--prototype_scene_target_floor", type=float, default=0.48)
    p.add_argument("--prototype_scene_real_floor", type=float, default=0.15)
    return p


def _resolve(root: Path, p: str) -> str:
    if not p:
        return p
    return p if os.path.isabs(p) else str((root / p).resolve())


def _inherit_str(value: str, fallback: str) -> str:
    resolved = str(value).strip()
    return resolved if resolved else str(fallback)


def _inherit_float(value: float, fallback: float) -> float:
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return float(fallback) if resolved < 0.0 else resolved


def _inherit_int(value: int, fallback: int) -> int:
    try:
        resolved = int(value)
    except (TypeError, ValueError):
        return int(fallback)
    return int(fallback) if resolved < 0 else resolved


def _prepare_log_path(path: Path) -> Path:
    try:
        if path.exists():
            path.unlink()
        return path
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return path.with_name(f"{path.stem}_{ts}{path.suffix}")


def _weighted_scene_choice(rng: np.random.RandomState, scenes: List[str], weights: List[float]) -> str:
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 1e-9, None)
    w = w / float(np.sum(w))
    return str(rng.choice(scenes, p=w))


def _choose_scene(ep: int,
                  total_ep: int,
                  stage1_ratio: float,
                  real_prob_stage2: float,
                  rng: np.random.RandomState,
                  joint_scene_weights: Dict[str, float]) -> str:
    stage1_end = int(round(float(total_ep) * float(stage1_ratio)))
    warm_semantic_end = max(1, int(round(stage1_end * 0.5)))
    if ep < warm_semantic_end:
        return str(rng.choice(["sec_heavy", "urg_heavy", "nor_heavy"]))
    if ep < stage1_end:
        return str(rng.choice(["balanced", "sec_heavy", "urg_heavy", "nor_heavy"]))
    if rng.rand() < float(real_prob_stage2):
        return "real"
    scenes = ["balanced", "sec_heavy", "urg_heavy", "nor_heavy"]
    weights = [float(joint_scene_weights.get(scene, 1.0)) for scene in scenes]
    return _weighted_scene_choice(rng, scenes, weights)


def _adapt_prototype_scene_schedule(base_weights: Dict[str, float],
                                    proto_eval_info: Dict[str, Any],
                                    *,
                                    base_real_prob: float,
                                    gain: float,
                                    target_floor: float,
                                    real_floor: float) -> Tuple[Dict[str, float], float]:
    weights = {str(k): float(v) for k, v in base_weights.items()}
    reward_mean = float(proto_eval_info.get("proto_eval_reward_mean", 0.0))
    reward_system = float(proto_eval_info.get("proto_eval_reward_system_mean", reward_mean))
    reward_proxy = float(proto_eval_info.get("proto_eval_reward_proxy_mean", 0.0))
    balance = float(proto_eval_info.get("proto_eval_selection_balance", 0.0))
    backlog_delta = float(proto_eval_info.get("proto_eval_backlog_delta_reward", 0.0))
    overdue_delta = float(proto_eval_info.get("proto_eval_overdue_delta_reward", 0.0))
    wait_delta = float(proto_eval_info.get("proto_eval_wait_delta_reward", 0.0))
    scene_gate = float(proto_eval_info.get("proto_eval_scene_gate_penalty", 0.0))
    sel_urg_share = float(proto_eval_info.get("proto_eval_sel_urg_share", 0.0))
    req_urg_share = float(proto_eval_info.get("proto_eval_req_urg_share", sel_urg_share))
    urg_overselect = max(0.0, sel_urg_share - req_urg_share - 0.06)
    sec_target_rate = float(proto_eval_info.get("proto_eval_target_sec_match_rate", target_floor))
    sec_target_bad = max(0.0, float(target_floor) - sec_target_rate)
    collapse = max(0.0, float(proto_eval_info.get("proto_eval_max_selected_share", 0.0)) - 0.55)
    reward_bad = max(0.0, -reward_system)
    proxy_bad = max(0.0, reward_proxy)
    backlog_bad = max(0.0, -backlog_delta)
    overdue_bad = max(0.0, -overdue_delta)
    wait_bad = max(0.0, -wait_delta)
    balance_bad = max(0.0, max(0.18, float(target_floor) * 0.45) - balance)
    scene_gain = float(max(0.0, gain))
    scene_scale = {
        "sec_heavy": 1.0 + scene_gain * (0.90 * scene_gate + 0.55 * sec_target_bad + 0.35 * backlog_bad + 0.30 * overdue_bad + 0.18 * urg_overselect + 0.08 * proxy_bad),
        "urg_heavy": 1.0 + scene_gain * (0.18 * reward_bad + 0.08 * backlog_bad + 0.08 * overdue_bad - 0.30 * urg_overselect + 0.05 * proxy_bad),
        "nor_heavy": 1.0 + scene_gain * (1.00 * scene_gate + 0.40 * backlog_bad + 0.35 * wait_bad + 0.35 * urg_overselect + 0.08 * proxy_bad),
        "balanced": 1.0 + scene_gain * (0.85 * balance_bad + 0.25 * sec_target_bad + 0.60 * scene_gate + 0.30 * reward_bad + 0.35 * collapse + 0.30 * urg_overselect + 0.10 * proxy_bad),
    }
    adapted = {
        scene: max(1e-3, float(weights.get(scene, 1.0)) * float(scene_scale.get(scene, 1.0)))
        for scene in ("balanced", "sec_heavy", "urg_heavy", "nor_heavy")
    }
    real_scale = float(np.clip(1.0 - 0.50 * scene_gate - 0.30 * balance_bad - 0.25 * collapse - 0.25 * urg_overselect, 0.35, 1.0))
    adapted_real_prob = float(np.clip(float(base_real_prob) * real_scale, float(real_floor), float(base_real_prob)))
    return adapted, adapted_real_prob


def _clone_env_cfg(cfg: BlockchainEnvConfig) -> BlockchainEnvConfig:
    return BlockchainEnvConfig(**dict(cfg.__dict__))


def _selector_online_guidance_scale(ep: int,
                                    total_ep: int,
                                    *,
                                    enabled: bool,
                                    start_ratio: float,
                                    end_ratio: float,
                                    final_scale: float) -> float:
    if not bool(enabled):
        return 1.0
    total = max(1, int(total_ep) - 1)
    progress = float(np.clip(float(ep) / float(total), 0.0, 1.0))
    start = float(np.clip(start_ratio, 0.0, 1.0))
    end = float(np.clip(end_ratio, 0.0, 1.0))
    final = float(np.clip(final_scale, 0.0, 1.0))
    if end <= start:
        return final if progress >= end else 1.0
    if progress <= start:
        return 1.0
    if progress >= end:
        return final
    frac = float((progress - start) / max(1e-6, end - start))
    return float(1.0 + frac * (final - 1.0))


def _apply_selector_online_guidance(cfg: BlockchainEnvConfig,
                                    *,
                                    base_coef: float,
                                    base_max_mix: float,
                                    scale: float) -> None:
    if not bool(getattr(cfg, "selector_guidance_affects_execution", False)):
        cfg.selector_online_semantic_coef = 0.0
        cfg.selector_online_semantic_max_mix = 0.0
        return
    active_scale = float(np.clip(scale, 0.0, 1.0))
    cfg.selector_online_semantic_coef = float(max(0.0, base_coef)) * active_scale
    cfg.selector_online_semantic_max_mix = float(max(0.0, base_max_mix)) * active_scale


def _disable_selector_online_guidance(cfg: BlockchainEnvConfig) -> None:
    cfg.selector_online_semantic_coef = 0.0
    cfg.selector_online_semantic_max_mix = 0.0


def _scene_weight_map_from_args(args: argparse.Namespace, prefix: str) -> Dict[str, float]:
    return {
        "real": float(getattr(args, f"{prefix}_scene_weight_real")),
        "balanced": float(getattr(args, f"{prefix}_scene_weight_balanced")),
        "sec_heavy": float(getattr(args, f"{prefix}_scene_weight_sec")),
        "urg_heavy": float(getattr(args, f"{prefix}_scene_weight_urg")),
        "nor_heavy": float(getattr(args, f"{prefix}_scene_weight_nor")),
    }


def _normalized_scene_weights(scenes: List[str], weight_map: Optional[Dict[str, float]]) -> Dict[str, float]:
    if not scenes:
        return {}
    if not weight_map:
        uni = 1.0 / float(len(scenes))
        return {str(scene): float(uni) for scene in scenes}
    weights = np.asarray([max(0.0, float(weight_map.get(str(scene), 0.0))) for scene in scenes], dtype=np.float64)
    if not np.any(weights > 0.0):
        uni = 1.0 / float(len(scenes))
        return {str(scene): float(uni) for scene in scenes}
    weights = weights / float(np.sum(weights))
    return {str(scene): float(weights[idx]) for idx, scene in enumerate(scenes)}


def _jain_fairness(values: List[float]) -> float:
    if not values:
        return 0.0
    vals = [max(0.0, float(v)) for v in values]
    denom = float(len(vals)) * float(sum(v * v for v in vals))
    return float((sum(vals) ** 2) / denom) if denom > 1e-12 else 0.0


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if float(den) > 1e-12 else 0.0


def _append_efficiency_metrics(metrics: Dict[str, Any], prefix: str = "eval_") -> None:
    used = float(metrics.get(f"{prefix}used_mean", 0.0) or 0.0)
    m_mean = float(metrics.get(f"{prefix}m_mean", 0.0) or 0.0)
    n_mean = float(metrics.get(f"{prefix}n_mean", 0.0) or 0.0)
    match = float(metrics.get(f"{prefix}match_rate", 0.0) or 0.0)
    macro = float(metrics.get(f"{prefix}macro_match_rate", 0.0) or 0.0)
    t_cons = float(metrics.get(f"{prefix}chain_real_t_cons_mean", 0.0) or 0.0)
    e_cons = float(metrics.get(f"{prefix}chain_real_e_cons_mean", 0.0) or 0.0)
    phi = float(metrics.get(f"{prefix}chain_real_phi_mean", 0.0) or 0.0)

    capacity = max(1e-12, n_mean)
    committee = max(1e-12, m_mean)
    resource_budget = max(1e-12, m_mean * n_mean)
    used_safe = max(1e-12, used)

    metrics[f"{prefix}block_utilization"] = float(used / capacity)
    metrics[f"{prefix}used_per_committee"] = float(used / committee)
    metrics[f"{prefix}resource_efficiency"] = float(used / resource_budget)
    metrics[f"{prefix}matched_used_per_committee"] = float(used * match / committee)
    metrics[f"{prefix}macro_matched_used_per_committee"] = float(used * macro / committee)
    metrics[f"{prefix}delay_per_tx"] = float(t_cons / used_safe)
    metrics[f"{prefix}cost_per_tx"] = float(e_cons / used_safe)
    metrics[f"{prefix}effective_phi_per_resource"] = float(phi * match / resource_budget)


def _weighted_eval_score(eval_info: Dict[str, Any], args: argparse.Namespace) -> float:
    return float(
        float(eval_info.get("eval_weighted_return", 0.0))
        + float(args.best_match_weight) * float(eval_info.get("eval_weighted_match_rate", 0.0))
        + float(args.best_macro_match_weight) * float(eval_info.get("eval_weighted_macro_match_rate", 0.0))
        + float(args.best_pref_weight) * float(eval_info.get("eval_weighted_pref_match_rate", 0.0))
        - float(args.best_overdue_weight) * float(eval_info.get("eval_weighted_overdue_mean", 0.0))
    )


def _eval_score(eval_info: Dict[str, Any], args: argparse.Namespace) -> float:
    use_weighted = bool(int(getattr(args, "eval_use_weighted_for_selection", 0))) and ("eval_weighted_match_rate" in eval_info)
    return_key = "eval_weighted_return" if use_weighted else "eval_return"
    match_key = "eval_weighted_match_rate" if use_weighted else "eval_match_rate"
    macro_key = "eval_weighted_macro_match_rate" if use_weighted else "eval_macro_match_rate"
    pref_key = "eval_weighted_pref_match_rate" if use_weighted else "eval_pref_match_rate"
    overdue_key = "eval_weighted_overdue_mean" if use_weighted else "eval_overdue_mean"
    return float(
        float(eval_info.get(return_key, 0.0))
        + float(args.best_match_weight) * float(eval_info.get(match_key, 0.0))
        + float(args.best_macro_match_weight) * float(eval_info.get(macro_key, 0.0))
        + float(args.best_oracle_weight) * float(eval_info.get("eval_oracle_match_rate", 0.0))
        + float(args.best_pref_weight) * float(eval_info.get(pref_key, 0.0))
        - float(args.best_overdue_weight) * float(eval_info.get(overdue_key, 0.0))
    )


def _resolve_final_test_checkpoint(args: argparse.Namespace,
                                   *,
                                   current_path: Path,
                                   best_score_path: Path,
                                   best_match_path: Path,
                                   best_macro_path: Path,
                                   best_return_path: Path,
                                   best_proto_path: Path) -> Optional[Path]:
    selector = str(args.final_test_model_selector)
    mapping = {
        "current": current_path,
        "best_score": best_score_path,
        "best_match": best_match_path,
        "best_macro": best_macro_path,
        "best_return": best_return_path,
        "best_proto": best_proto_path,
    }
    path = mapping.get(selector)
    if path is None:
        return None
    if selector == "current":
        return path
    return path if path.exists() else None


def _prefix_eval_info(eval_info: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in eval_info.items():
        if str(key).startswith("eval_"):
            out[f"{prefix}_{key}"] = value
    return out


def _build_prototype_bundle(*,
                            backend_kind: str,
                            execution_validator_count: int,
                            max_txpool_capacity: int,
                            committee_update_interval: int,
                            seed: int,
                            rpc_endpoint: str = "",
                            chain_id: str = "real_chain",
                            rpc_timeout_s: float = 5.0,
                            rpc_strict: bool = False,
                            chain_execution_mode: str = "train",
                            chain_reset_policy: str = "session",
                            chain_run_id: str = "",
                            rpc_method_snapshot: str = "rl_getTxPoolSnapshot",
                            rpc_method_select: str = "rl_onBlockSelected",
                            rpc_method_round: str = "rl_runConsensusRound",
                            rpc_method_ingest: str = "rl_ingestTxs",
                            rpc_method_reset: str = "rl_reset",
                            chain_shadow_consensus_rpc: bool = False,
                            local_base_latency_ms: float = 0.0,
                            local_latency_jitter_ms: float = 0.0,
                            local_node_failure_prob: float = 0.0,
                            local_confirmation_delay_rounds: int = 0,
                            local_snapshot_lag_rounds: int = 0,
                            local_recruitment_window: float = 1.0) -> PrototypeChainBundle:
    backend = build_chain_backend(
        kind=str(backend_kind),
        node_count=int(execution_validator_count),
        max_capacity=int(max_txpool_capacity),
        committee_update_interval=int(committee_update_interval),
        seed=int(seed),
        rpc_endpoint=str(rpc_endpoint),
        chain_id=str(chain_id),
        rpc_timeout_s=float(rpc_timeout_s),
        strict_rpc=bool(rpc_strict),
        execution_mode=str(chain_execution_mode),
        reset_policy=str(chain_reset_policy),
        run_id=str(chain_run_id),
        method_snapshot=str(rpc_method_snapshot),
        method_select=str(rpc_method_select),
        method_round=str(rpc_method_round),
        method_ingest=str(rpc_method_ingest),
        method_reset=str(rpc_method_reset),
        shadow_consensus_rpc=bool(chain_shadow_consensus_rpc),
        base_latency_ms=float(local_base_latency_ms),
        latency_jitter_ms=float(local_latency_jitter_ms),
        node_failure_prob=float(local_node_failure_prob),
        confirmation_delay_rounds=int(local_confirmation_delay_rounds),
        snapshot_lag_rounds=int(local_snapshot_lag_rounds),
        recruitment_window=float(local_recruitment_window),
    )
    return PrototypeChainBundle(backend=backend)


def _bundle_validator_count(bundle: PrototypeChainBundle, fallback: int) -> int:
    runtime = getattr(bundle, "runtime", None)
    return int(getattr(runtime, "node_count", fallback))


def _apply_final_test_action_override(
    action: np.ndarray,
    eval_env: BlockchainEnv,
    *,
    step_idx: int,
    force_m: int = 0,
    force_n: int = -1,
    channel_mode: str = "",
) -> np.ndarray:
    """Final-test only override used for clean ablation baselines."""
    a = np.asarray(action, dtype=np.float32).copy()
    if a.shape[0] < 5:
        return a

    channels = list(getattr(eval_env, "CHANNELS", ("SEC", "URG", "NOR")))
    mode = str(channel_mode or "").strip()
    if mode and mode != "policy":
        if mode == "round_robin":
            ch_idx = int(step_idx) % int(max(1, len(channels)))
        elif mode == "target":
            try:
                target_ch = str(eval_env.peek_selector_targets().get("selector_target_ch", ""))
                ch_idx = channels.index(target_ch) if target_ch in channels else int(np.argmax(a[:3]))
            except Exception:
                ch_idx = int(np.argmax(a[:3]))
        elif mode in {"max_pressure", "max_queue", "max_overdue"}:
            try:
                now_round = int(getattr(eval_env, "round_id", 0))
                _, _, q_cnt, oldest_wait, mean_dims = eval_env._pending_mass_and_stats(now_round=now_round)
                qr = eval_env.txpool.queue_risk(
                    now_round=now_round,
                    max_scan=2000,
                    grace_rounds=eval_env._overdue_grace_map(),
                )
                if mode == "max_queue":
                    scores = {ch: float(q_cnt.get(ch, 0)) for ch in channels}
                elif mode == "max_overdue":
                    scores = {
                        ch: float(q_cnt.get(ch, 0)) * float(qr.get(ch, {}).get("overdue_frac", 0.0))
                        for ch in channels
                    }
                else:
                    scores = eval_env._compute_channel_pressure(
                        q_cnt=q_cnt,
                        oldest_wait=oldest_wait,
                        mean_dims=mean_dims,
                        qr=qr,
                    )
                ch_idx = channels.index(max(channels, key=lambda ch: float(scores.get(ch, 0.0))))
            except Exception:
                ch_idx = int(np.argmax(a[:3]))
        elif mode in channels:
            ch_idx = channels.index(mode)
        else:
            ch_idx = int(np.argmax(a[:3]))
        a[:3] = 0.0
        a[int(np.clip(ch_idx, 0, len(channels) - 1))] = 1.0

    if int(force_m) > 0:
        try:
            a[3] = float(eval_env._encode_execution_committee_level(int(force_m)))
        except Exception:
            lo = float(getattr(eval_env.cfg, "m_min", 4))
            hi = float(max(lo + 1.0, getattr(eval_env.cfg, "m_max", lo + 1.0)))
            a[3] = float(np.clip((float(force_m) - lo) / (hi - lo), 0.0, 1.0))

    if int(force_n) >= 0:
        ch_idx = int(np.clip(int(np.argmax(a[:3])), 0, len(channels) - 1))
        ch = str(channels[ch_idx])
        try:
            m_for_budget = int(force_m) if int(force_m) > 0 else int(eval_env._decode_execution_committee_size(float(a[3])))
        except Exception:
            m_for_budget = int(force_m) if int(force_m) > 0 else int(getattr(eval_env.cfg, "m_min", 4))
        try:
            rho = float(eval_env._resolve_effective_rho())
            budget_cap = eval_env._execution_n_budget_cap(str(ch), int(m_for_budget), float(rho))
            a[4] = float(eval_env._encode_execution_budget_level(int(force_n), budget_cap))
        except Exception:
            lo = float(getattr(eval_env.cfg, "n_min", 0))
            hi = float(max(lo + 1.0, getattr(eval_env.cfg, "n_max", lo + 1.0)))
            a[4] = float(np.clip((float(force_n) - lo) / (hi - lo), 0.0, 1.0))

    return np.clip(a, 0.0, 1.0).astype(np.float32)


def _run_deterministic_eval(agent: PPOAgent,
                            env_cfg: BlockchainEnvConfig,
                            data_mode: str,
                            set_dir: str,
                            outcomes: str,
                            seed: int,
                            scene_count: int,
                            scene_weight_map: Optional[Dict[str, float]] = None,
                            prototype_finetune: bool = False,
                            prototype_chain_backend: str = "local_multinode",
                            prototype_chain_rpc_endpoint: str = "",
                            prototype_chain_id: str = "real_chain",
                            prototype_chain_rpc_timeout_s: float = 5.0,
                            prototype_chain_rpc_strict: bool = False,
                            prototype_chain_execution_mode: str = "train",
                            prototype_chain_reset_policy: str = "session",
                            prototype_chain_run_id: str = "",
                            prototype_chain_rpc_method_snapshot: str = "rl_getTxPoolSnapshot",
                            prototype_chain_rpc_method_select: str = "rl_onBlockSelected",
                            prototype_chain_rpc_method_round: str = "rl_runConsensusRound",
                            prototype_chain_rpc_method_ingest: str = "rl_ingestTxs",
                            prototype_chain_rpc_method_reset: str = "rl_reset",
                            prototype_chain_shadow_consensus_rpc: bool = False,
                            prototype_local_base_latency_ms: float = 0.0,
                            prototype_local_latency_jitter_ms: float = 0.0,
                            prototype_local_node_failure_prob: float = 0.0,
                            prototype_local_confirmation_delay_rounds: int = 0,
                            prototype_local_snapshot_lag_rounds: int = 0,
                            prototype_local_recruitment_window: float = 0.25,
                            disable_online_guidance: bool = False,
                            split_role: str = "validation",
                            final_test_force_m: int = 0,
                            final_test_force_n: int = -1,
                            final_test_resource_penalty_scale: float = 1.0,
                            final_test_resource_score_weight: float = 0.0,
                            final_test_channel_mode: str = "") -> Dict[str, float]:
    eval_mode = str(data_mode)
    eval_stream: Optional[PhysioNet2012Stream] = None
    if eval_mode == "physionet":
        if (not os.path.isdir(set_dir)) or (not os.path.isfile(outcomes)):
            eval_mode = "synthetic"
        else:
            eval_stream = PhysioNet2012Stream(
                set_dir=set_dir,
                outcomes_path=outcomes,
                seed=int(seed),
                shuffle=False,
                cache=True,
            )
    prototype_bundle: Optional[PrototypeChainBundle] = None
    prototype_tx_source: Optional[PrototypeTxSource] = None
    eval_cfg = _clone_env_cfg(env_cfg)
    resource_penalty_scale = float(max(0.0, final_test_resource_penalty_scale))
    if abs(resource_penalty_scale - 1.0) > 1e-9:
        # Final-test-only stress knob: make over-sized m/n visibly pay for
        # wasted capacity without changing the PPO action-generation path.
        eval_cfg.lambda_clip *= resource_penalty_scale
        eval_cfg.lambda_goal_overshoot *= resource_penalty_scale
        eval_cfg.lambda_n_overalloc *= resource_penalty_scale
        eval_cfg.reward_system_penalty_scale *= resource_penalty_scale
    if bool(disable_online_guidance):
        _disable_selector_online_guidance(eval_cfg)
    if bool(prototype_finetune):
        prototype_bundle = _build_prototype_bundle(
            backend_kind=str(prototype_chain_backend),
            execution_validator_count=int(eval_cfg.execution_validator_count),
            max_txpool_capacity=int(eval_cfg.max_txpool_capacity),
            committee_update_interval=int(eval_cfg.committee_update_interval),
            seed=int(seed),
            rpc_endpoint=str(prototype_chain_rpc_endpoint),
            chain_id=str(prototype_chain_id),
            rpc_timeout_s=float(prototype_chain_rpc_timeout_s),
            rpc_strict=bool(prototype_chain_rpc_strict),
            chain_execution_mode=str(prototype_chain_execution_mode),
            chain_reset_policy=str(prototype_chain_reset_policy),
            chain_run_id=str(prototype_chain_run_id),
            rpc_method_snapshot=str(prototype_chain_rpc_method_snapshot),
            rpc_method_select=str(prototype_chain_rpc_method_select),
            rpc_method_round=str(prototype_chain_rpc_method_round),
            rpc_method_ingest=str(prototype_chain_rpc_method_ingest),
            rpc_method_reset=str(prototype_chain_rpc_method_reset),
            chain_shadow_consensus_rpc=bool(prototype_chain_shadow_consensus_rpc),
            local_base_latency_ms=float(prototype_local_base_latency_ms),
            local_latency_jitter_ms=float(prototype_local_latency_jitter_ms),
            local_node_failure_prob=float(prototype_local_node_failure_prob),
            local_confirmation_delay_rounds=int(prototype_local_confirmation_delay_rounds),
            local_snapshot_lag_rounds=int(prototype_local_snapshot_lag_rounds),
            local_recruitment_window=float(prototype_local_recruitment_window),
        )
        eval_cfg.execution_validator_count = _bundle_validator_count(prototype_bundle, int(eval_cfg.execution_validator_count))
        prototype_tx_source = PrototypeTxSource(
            data_mode=str(eval_mode),
            scene_mode="real",
            tx_gen_rate=int(eval_cfg.tx_gen_rate),
            seed=int(seed),
            sec_deadline_range=tuple(eval_cfg.sec_deadline_range),
            urg_deadline_range=tuple(eval_cfg.urg_deadline_range),
            nor_deadline_range=tuple(eval_cfg.nor_deadline_range),
            deadline_compress=float(eval_cfg.deadline_compress),
            physio_stream=eval_stream,
        )
    eval_env = BlockchainEnv(
        cfg=eval_cfg,
        data_mode=eval_mode,
        physio_stream=eval_stream,
        seed=int(seed),
        chain_backend=(prototype_bundle.backend if prototype_bundle is not None else None),
    )
    scenes: List[str]
    if eval_mode == "physionet":
        scenes = ["real", "balanced", "sec_heavy", "urg_heavy", "nor_heavy"]
    else:
        scenes = ["balanced", "sec_heavy", "urg_heavy", "nor_heavy"]
    scenes = scenes[: max(1, int(scene_count))]
    norm_scene_weights = _normalized_scene_weights(scenes, scene_weight_map)

    total_return = 0.0
    total_steps = 0
    match_cnt = 0
    oracle_match_cnt = 0
    pref_match_cnt = 0
    target_total: Counter[str] = Counter()
    target_match: Counter[str] = Counter()
    sel_counts: Counter[str] = Counter()
    incoming_counts: Counter[str] = Counter()
    served_counts: Counter[str] = Counter()
    pool_after_sums: Counter[str] = Counter()
    overdue_live_sums: Counter[str] = Counter()
    overdue_frac_sums: Counter[str] = Counter()
    m_sum = 0.0
    n_sum = 0.0
    used_sum = 0.0
    goal_sum = 0.0
    overdue_sum = 0.0
    scene_returns: List[float] = []
    weighted_return = 0.0
    weighted_match = 0.0
    weighted_pref = 0.0
    weighted_macro = 0.0
    weighted_overdue = 0.0
    chain_observed_steps = 0
    chain_live_steps = 0
    chain_rpc_error_count = 0
    chain_rpc_elapsed_sum = 0.0
    chain_submit_attempted_sum = 0.0
    chain_submit_success_sum = 0.0
    chain_candidate_node_sum = 0.0
    chain_candidate_node_max = 0.0
    chain_prepare_vote_sum = 0.0
    chain_commit_vote_sum = 0.0
    chain_certificate_signer_sum = 0.0
    chain_evidence_recorded_sum = 0.0
    chain_dynamic_bft_agent_sum = 0.0
    chain_dynamic_bft_prepare_response_sum = 0.0
    chain_dynamic_bft_commit_response_sum = 0.0
    chain_dynamic_bft_commit_valid_sum = 0.0
    chain_dynamic_bft_vrf_response_sum = 0.0
    chain_dynamic_bft_vrf_valid_sum = 0.0
    chain_observed_commit_sum = 0.0
    chain_last_height = 0.0
    chain_last_fisco_block = 0.0
    chain_last_pbft_view = 0.0
    chain_real_metric_steps = 0
    chain_real_S_sum = 0.0
    chain_real_D_sum = 0.0
    chain_real_E_sum = 0.0
    chain_real_t_cons_sum = 0.0
    chain_real_e_cons_sum = 0.0
    chain_real_phi_sum = 0.0
    reward_system_penalty_sum = 0.0
    clip_pen_sum = 0.0
    goal_overshoot_pen_sum = 0.0
    n_overalloc_pen_sum = 0.0
    n_overalloc_excess_sum = 0.0
    selected_n_utilization_sum = 0.0
    scene_breakdown: List[Dict[str, Any]] = []

    for scene in scenes:
        scene_weight = float(norm_scene_weights.get(str(scene), 0.0))
        if eval_stream is not None:
            eval_stream.set_scene_mode(str(scene))
        if prototype_bundle is not None and prototype_tx_source is not None:
            prototype_bundle.reset()
            prototype_tx_source.scene_mode = str(scene)
            if prototype_tx_source.physio_stream is not None:
                prototype_tx_source.physio_stream.set_scene_mode(str(scene))
            prototype_bundle.ingest(prototype_tx_source.sample_round(round_id=0))
        s, _ = eval_env.reset()
        ep_ret = 0.0
        scene_steps = 0
        scene_match_cnt = 0
        scene_pref_match_cnt = 0
        scene_overdue_sum = 0.0
        scene_target_total: Counter[str] = Counter()
        scene_target_match: Counter[str] = Counter()
        scene_sel_counts: Counter[str] = Counter()
        scene_incoming_counts: Counter[str] = Counter()
        scene_served_counts: Counter[str] = Counter()
        scene_pool_after_sums: Counter[str] = Counter()
        scene_overdue_live_sums: Counter[str] = Counter()
        scene_overdue_frac_sums: Counter[str] = Counter()
        scene_m_sum = 0.0
        scene_n_sum = 0.0
        scene_used_sum = 0.0
        scene_goal_sum = 0.0
        scene_chain_observed_steps = 0
        scene_chain_submit_attempted_sum = 0.0
        scene_chain_submit_success_sum = 0.0
        scene_chain_observed_commit_sum = 0.0
        scene_chain_real_metric_steps = 0
        scene_chain_real_S_sum = 0.0
        scene_chain_real_D_sum = 0.0
        scene_chain_real_E_sum = 0.0
        scene_chain_real_t_cons_sum = 0.0
        scene_chain_real_e_cons_sum = 0.0
        scene_chain_real_phi_sum = 0.0
        scene_reward_system_penalty_sum = 0.0
        scene_clip_pen_sum = 0.0
        scene_goal_overshoot_pen_sum = 0.0
        scene_n_overalloc_pen_sum = 0.0
        scene_n_overalloc_excess_sum = 0.0
        scene_selected_n_utilization_sum = 0.0
        for _ in range(int(eval_env.cfg.max_steps)):
            a, _ = agent.act_deterministic(s)
            a = _apply_final_test_action_override(
                a,
                eval_env,
                step_idx=int(scene_steps),
                force_m=int(final_test_force_m),
                force_n=int(final_test_force_n),
                channel_mode=str(final_test_channel_mode),
            )
            ns, _, r, done, info = eval_env.step(a)
            if prototype_bundle is not None and prototype_tx_source is not None:
                prototype_bundle.ingest(prototype_tx_source.sample_round(round_id=int(eval_env.round_id)))
                s = np.asarray(
                    eval_env.peek_policy_context(now_round=int(eval_env.round_id)).get("state", ns),
                    dtype=np.float32,
                )
            else:
                s = ns
            backend_rpc_method = str(info.get("backend_rpc_method", "") or "").strip()
            fisco_probe_mode = str(info.get("fisco_probe_mode", "") or "").strip().lower()
            if backend_rpc_method or fisco_probe_mode:
                chain_observed_steps += 1
                scene_chain_observed_steps += 1
                chain_live_steps += int(fisco_probe_mode == "live")
                chain_rpc_elapsed_sum += float(info.get("backend_rpc_elapsed_s", 0.0) or 0.0)
                chain_rpc_error_count += int(bool(str(info.get("backend_rpc_error", "") or "").strip()))
                chain_submit_attempted_sum += float(info.get("fisco_submit_attempted", 0.0) or 0.0)
                chain_submit_success_sum += float(info.get("fisco_submit_success", 0.0) or 0.0)
                scene_chain_submit_attempted_sum += float(info.get("fisco_submit_attempted", 0.0) or 0.0)
                scene_chain_submit_success_sum += float(info.get("fisco_submit_success", 0.0) or 0.0)
                candidate_count = float(info.get("fisco_candidate_node_count", 0.0) or 0.0)
                chain_candidate_node_sum += candidate_count
                chain_candidate_node_max = max(chain_candidate_node_max, candidate_count)
                chain_prepare_vote_sum += float(info.get("pbft_prepare_votes", 0.0) or 0.0)
                chain_commit_vote_sum += float(info.get("pbft_commit_votes", 0.0) or 0.0)
                chain_certificate_signer_sum += float(info.get("certificate_signer_count", 0.0) or 0.0)
                evidence_version = str(info.get("fisco_round_evidence_version", "") or "").strip()
                chain_evidence_recorded_sum += float(
                    bool(str(info.get("fisco_certificate_hash", "") or "").strip())
                    and evidence_version in {"2", "3"}
                )
                chain_dynamic_bft_agent_sum += float(info.get("dynamic_bft_agent_mode", 0.0) or 0.0)
                chain_dynamic_bft_prepare_response_sum += float(info.get("dynamic_bft_agent_response_count", 0.0) or 0.0)
                chain_dynamic_bft_commit_response_sum += float(info.get("dynamic_bft_commit_response_count", 0.0) or 0.0)
                chain_dynamic_bft_commit_valid_sum += float(info.get("dynamic_bft_commit_valid_count", 0.0) or 0.0)
                chain_dynamic_bft_vrf_response_sum += float(info.get("dynamic_bft_vrf_agent_response_count", 0.0) or 0.0)
                chain_dynamic_bft_vrf_valid_sum += float(info.get("dynamic_bft_vrf_agent_valid_count", 0.0) or 0.0)
                chain_observed_commit_sum += float(info.get("backend_observed_commit", 0.0) or 0.0)
                scene_chain_observed_commit_sum += float(info.get("backend_observed_commit", 0.0) or 0.0)
                chain_last_height = float(info.get("chain_height", chain_last_height) or chain_last_height)
                chain_last_fisco_block = float(info.get("fisco_block_number", chain_last_fisco_block) or chain_last_fisco_block)
                chain_last_pbft_view = float(info.get("fisco_pbft_view", chain_last_pbft_view) or chain_last_pbft_view)
                real_metric_source = str(info.get("backend_observed_utility_source", "") or "").strip()
                if real_metric_source:
                    real_s = float(info.get("backend_observed_S", 0.0) or 0.0)
                    real_d = float(info.get("backend_observed_D", 0.0) or 0.0)
                    real_e = float(info.get("backend_observed_E", 0.0) or 0.0)
                    real_t = float(info.get("backend_observed_t_cons", 0.0) or 0.0)
                    real_cost = float(info.get("backend_observed_e_cons", 0.0) or 0.0)
                    w_s = float(info.get("utility_w_security", 1.0 / 3.0) or 0.0)
                    w_d = float(info.get("utility_w_delay", 1.0 / 3.0) or 0.0)
                    w_e = float(info.get("utility_w_cost", 1.0 / 3.0) or 0.0)
                    w_sum = float(max(1e-12, w_s + w_d + w_e))
                    real_phi = float((w_s * real_s + w_d * real_d + w_e * real_e) / w_sum)
                    chain_real_metric_steps += 1
                    chain_real_S_sum += real_s
                    chain_real_D_sum += real_d
                    chain_real_E_sum += real_e
                    chain_real_t_cons_sum += real_t
                    chain_real_e_cons_sum += real_cost
                    chain_real_phi_sum += real_phi
                    scene_chain_real_metric_steps += 1
                    scene_chain_real_S_sum += real_s
                    scene_chain_real_D_sum += real_d
                    scene_chain_real_E_sum += real_e
                    scene_chain_real_t_cons_sum += real_t
                    scene_chain_real_e_cons_sum += real_cost
                    scene_chain_real_phi_sum += real_phi
            ep_ret += float(r)
            total_steps += 1
            dom_pref = str(info.get("dominant_pref", info.get("req", "NOR")))
            sel_ch = str(info.get("selected_ch", "NOR"))
            selector_target_ch = str(info.get("selector_target_ch", info.get("oracle_ch", sel_ch)))
            oracle_ch = str(info.get("oracle_ch", sel_ch))
            match_cnt += int(selector_target_ch == sel_ch)
            oracle_match_cnt += int(oracle_ch == sel_ch)
            pref_match_cnt += int(dom_pref == sel_ch)
            scene_match_cnt += int(selector_target_ch == sel_ch)
            scene_pref_match_cnt += int(dom_pref == sel_ch)
            target_total[selector_target_ch] += 1
            target_match[selector_target_ch] += int(selector_target_ch == sel_ch)
            scene_target_total[selector_target_ch] += 1
            scene_target_match[selector_target_ch] += int(selector_target_ch == sel_ch)
            sel_counts[sel_ch] += 1
            scene_sel_counts[sel_ch] += 1
            for ch in ["SEC", "URG", "NOR"]:
                incoming_v = float(info.get(f"incoming_gen_{ch}", info.get(f"gen_{ch}", 0.0)) or 0.0)
                served_v = float(info.get(f"served_cnt_{ch}", 0.0) or 0.0)
                pool_v = float(info.get(f"pool_after_{ch}", 0.0) or 0.0)
                overdue_live_v = float(info.get(f"overdue_live_cnt_{ch}", 0.0) or 0.0)
                overdue_frac_v = float(info.get(f"overdue_live_frac_{ch}", 0.0) or 0.0)
                incoming_counts[ch] += incoming_v
                served_counts[ch] += served_v
                pool_after_sums[ch] += pool_v
                overdue_live_sums[ch] += overdue_live_v
                overdue_frac_sums[ch] += overdue_frac_v
                scene_incoming_counts[ch] += incoming_v
                scene_served_counts[ch] += served_v
                scene_pool_after_sums[ch] += pool_v
                scene_overdue_live_sums[ch] += overdue_live_v
                scene_overdue_frac_sums[ch] += overdue_frac_v
            m_sum += float(info.get("selected_m_exec", info.get("selected_m", 0.0)))
            n_sum += float(info.get("selected_n", 0.0))
            used_sum += float(info.get("selected_n_used", 0.0))
            goal_sum += float(info.get("selected_n_goal", 0.0))
            scene_m_sum += float(info.get("selected_m_exec", info.get("selected_m", 0.0)))
            scene_n_sum += float(info.get("selected_n", 0.0))
            scene_used_sum += float(info.get("selected_n_used", 0.0))
            scene_goal_sum += float(info.get("selected_n_goal", 0.0))
            reward_system_penalty_sum += float(info.get("reward_system_penalty", 0.0) or 0.0)
            clip_pen_sum += float(info.get("clip_pen", 0.0) or 0.0)
            goal_overshoot_pen_sum += float(info.get("goal_overshoot_pen", 0.0) or 0.0)
            n_overalloc_pen_sum += float(info.get("n_overalloc_pen", 0.0) or 0.0)
            n_overalloc_excess_sum += float(info.get("selected_n_overalloc_excess", 0.0) or 0.0)
            selected_n_utilization_sum += float(info.get("selected_n_utilization", 0.0) or 0.0)
            scene_reward_system_penalty_sum += float(info.get("reward_system_penalty", 0.0) or 0.0)
            scene_clip_pen_sum += float(info.get("clip_pen", 0.0) or 0.0)
            scene_goal_overshoot_pen_sum += float(info.get("goal_overshoot_pen", 0.0) or 0.0)
            scene_n_overalloc_pen_sum += float(info.get("n_overalloc_pen", 0.0) or 0.0)
            scene_n_overalloc_excess_sum += float(info.get("selected_n_overalloc_excess", 0.0) or 0.0)
            scene_selected_n_utilization_sum += float(info.get("selected_n_utilization", 0.0) or 0.0)
            overdue_sum += (
                float(info.get("overdue_live_cnt_SEC", 0.0))
                + float(info.get("overdue_live_cnt_URG", 0.0))
                + float(info.get("overdue_live_cnt_NOR", 0.0))
            )
            scene_overdue_sum += (
                float(info.get("overdue_live_cnt_SEC", 0.0))
                + float(info.get("overdue_live_cnt_URG", 0.0))
                + float(info.get("overdue_live_cnt_NOR", 0.0))
            )
            scene_steps += 1
            if done:
                break
        total_return += ep_ret
        scene_returns.append(float(ep_ret))
        scene_denom_local = float(max(1, scene_steps))
        scene_macro_parts: List[float] = []
        for ch in ["SEC", "URG", "NOR"]:
            ch_total = float(scene_target_total[ch])
            if ch_total > 0:
                scene_macro_parts.append(float(scene_target_match[ch] / ch_total))
        scene_macro = float(np.mean(scene_macro_parts)) if scene_macro_parts else 0.0
        scene_chain_denom = float(max(1, scene_chain_observed_steps))
        scene_chain_submit_denom = float(max(1.0, scene_chain_submit_attempted_sum))
        scene_real_denom = float(max(1, scene_chain_real_metric_steps))
        scene_incoming_total = float(max(1e-12, sum(float(scene_incoming_counts[ch]) for ch in ["SEC", "URG", "NOR"])))
        scene_served_total = float(max(1e-12, sum(float(scene_served_counts[ch]) for ch in ["SEC", "URG", "NOR"])))
        scene_selected_total = float(max(1e-12, sum(float(scene_sel_counts[ch]) for ch in ["SEC", "URG", "NOR"])))
        scene_incoming_share = {
            ch: float(scene_incoming_counts[ch] / scene_incoming_total) for ch in ["SEC", "URG", "NOR"]
        }
        scene_served_share = {
            ch: float(scene_served_counts[ch] / scene_served_total) for ch in ["SEC", "URG", "NOR"]
        }
        scene_selected_share = {
            ch: float(scene_sel_counts[ch] / scene_selected_total) for ch in ["SEC", "URG", "NOR"]
        }
        scene_service_rate = {
            ch: float(min(1.0, _safe_ratio(scene_served_counts[ch], scene_incoming_counts[ch])))
            for ch in ["SEC", "URG", "NOR"]
        }
        scene_pool_after_mean = {
            ch: float(scene_pool_after_sums[ch] / scene_denom_local) for ch in ["SEC", "URG", "NOR"]
        }
        scene_overdue_live_mean = {
            ch: float(scene_overdue_live_sums[ch] / scene_denom_local) for ch in ["SEC", "URG", "NOR"]
        }
        scene_overdue_frac_mean = {
            ch: float(scene_overdue_frac_sums[ch] / scene_denom_local) for ch in ["SEC", "URG", "NOR"]
        }
        scene_selection_demand_gap = float(
            0.5 * sum(abs(scene_selected_share[ch] - scene_incoming_share[ch]) for ch in ["SEC", "URG", "NOR"])
        )
        scene_served_demand_gap = float(
            0.5 * sum(abs(scene_served_share[ch] - scene_incoming_share[ch]) for ch in ["SEC", "URG", "NOR"])
        )
        scene_row = {
            "scene": str(scene),
            "steps": int(scene_steps),
            "return": float(ep_ret),
            "reward_mean": float(ep_ret / scene_denom_local),
            "target_match_rate": float(scene_match_cnt / scene_denom_local),
            "pref_match_rate": float(scene_pref_match_cnt / scene_denom_local),
            "macro_match_rate": float(scene_macro),
            "target_sec_match_rate": float(
                scene_target_match["SEC"] / scene_target_total["SEC"]
                if scene_target_total["SEC"] > 0 else 0.0
            ),
            "target_urg_match_rate": float(
                scene_target_match["URG"] / scene_target_total["URG"]
                if scene_target_total["URG"] > 0 else 0.0
            ),
            "target_nor_match_rate": float(
                scene_target_match["NOR"] / scene_target_total["NOR"]
                if scene_target_total["NOR"] > 0 else 0.0
            ),
            "target_sec_count": int(scene_target_total["SEC"]),
            "target_urg_count": int(scene_target_total["URG"]),
            "target_nor_count": int(scene_target_total["NOR"]),
            "target_sec_match_count": int(scene_target_match["SEC"]),
            "target_urg_match_count": int(scene_target_match["URG"]),
            "target_nor_match_count": int(scene_target_match["NOR"]),
            "sel_sec_share": float(scene_sel_counts["SEC"] / scene_denom_local),
            "sel_urg_share": float(scene_sel_counts["URG"] / scene_denom_local),
            "sel_nor_share": float(scene_sel_counts["NOR"] / scene_denom_local),
            "incoming_sec_share": float(scene_incoming_share["SEC"]),
            "incoming_urg_share": float(scene_incoming_share["URG"]),
            "incoming_nor_share": float(scene_incoming_share["NOR"]),
            "served_sec_share": float(scene_served_share["SEC"]),
            "served_urg_share": float(scene_served_share["URG"]),
            "served_nor_share": float(scene_served_share["NOR"]),
            "service_rate_sec": float(scene_service_rate["SEC"]),
            "service_rate_urg": float(scene_service_rate["URG"]),
            "service_rate_nor": float(scene_service_rate["NOR"]),
            "service_fairness_jain": float(_jain_fairness([scene_service_rate[ch] for ch in ["SEC", "URG", "NOR"]])),
            "served_share_fairness_jain": float(_jain_fairness([scene_served_share[ch] for ch in ["SEC", "URG", "NOR"]])),
            "selection_demand_gap_l1": float(scene_selection_demand_gap),
            "served_demand_gap_l1": float(scene_served_demand_gap),
            "pool_after_sec_mean": float(scene_pool_after_mean["SEC"]),
            "pool_after_urg_mean": float(scene_pool_after_mean["URG"]),
            "pool_after_nor_mean": float(scene_pool_after_mean["NOR"]),
            "pool_after_max_mean": float(max(scene_pool_after_mean.values())),
            "overdue_live_sec_mean": float(scene_overdue_live_mean["SEC"]),
            "overdue_live_urg_mean": float(scene_overdue_live_mean["URG"]),
            "overdue_live_nor_mean": float(scene_overdue_live_mean["NOR"]),
            "overdue_live_max_mean": float(max(scene_overdue_live_mean.values())),
            "overdue_frac_sec_mean": float(scene_overdue_frac_mean["SEC"]),
            "overdue_frac_urg_mean": float(scene_overdue_frac_mean["URG"]),
            "overdue_frac_nor_mean": float(scene_overdue_frac_mean["NOR"]),
            "overdue_frac_max_mean": float(max(scene_overdue_frac_mean.values())),
            "m_mean": float(scene_m_sum / scene_denom_local),
            "n_mean": float(scene_n_sum / scene_denom_local),
            "used_mean": float(scene_used_sum / scene_denom_local),
            "goal_mean": float(scene_goal_sum / scene_denom_local),
            "reward_system_penalty_mean": float(scene_reward_system_penalty_sum / scene_denom_local),
            "clip_pen_mean": float(scene_clip_pen_sum / scene_denom_local),
            "goal_overshoot_pen_mean": float(scene_goal_overshoot_pen_sum / scene_denom_local),
            "n_overalloc_pen_mean": float(scene_n_overalloc_pen_sum / scene_denom_local),
            "n_overalloc_excess_mean": float(scene_n_overalloc_excess_sum / scene_denom_local),
            "selected_n_utilization_mean": float(scene_selected_n_utilization_sum / scene_denom_local),
            "overdue_mean": float(scene_overdue_sum / scene_denom_local),
            "chain_observed_steps": int(scene_chain_observed_steps),
            "chain_submit_success_rate": float(scene_chain_submit_success_sum / scene_chain_submit_denom),
            "chain_observed_commit_rate": float(scene_chain_observed_commit_sum / scene_chain_denom),
            "chain_real_metric_steps": int(scene_chain_real_metric_steps),
            "chain_real_S_mean": float(scene_chain_real_S_sum / scene_real_denom),
            "chain_real_D_mean": float(scene_chain_real_D_sum / scene_real_denom),
            "chain_real_E_mean": float(scene_chain_real_E_sum / scene_real_denom),
            "chain_real_t_cons_mean": float(scene_chain_real_t_cons_sum / scene_real_denom),
            "chain_real_e_cons_mean": float(scene_chain_real_e_cons_sum / scene_real_denom),
            "chain_real_phi_mean": float(scene_chain_real_phi_sum / scene_real_denom),
        }
        _append_efficiency_metrics(scene_row, prefix="")
        scene_breakdown.append(scene_row)
        weighted_return += scene_weight * float(ep_ret)
        weighted_match += scene_weight * float(scene_match_cnt / scene_denom_local)
        weighted_pref += scene_weight * float(scene_pref_match_cnt / scene_denom_local)
        weighted_macro += scene_weight * float(scene_macro)
        weighted_overdue += scene_weight * float(scene_overdue_sum / scene_denom_local)

    denom = float(max(1, total_steps))
    scene_denom = float(max(1, len(scene_returns)))
    target_match_rate: Dict[str, float] = {}
    macro_parts: List[float] = []
    for ch in ["SEC", "URG", "NOR"]:
        ch_total = float(target_total[ch])
        ch_rate = float(target_match[ch] / ch_total) if ch_total > 0 else 0.0
        target_match_rate[ch] = ch_rate
        if ch_total > 0:
            macro_parts.append(ch_rate)
    eval_macro_match_rate = float(np.mean(macro_parts)) if macro_parts else 0.0
    chain_denom = float(max(1, chain_observed_steps))
    chain_submit_attempt_denom = float(max(1.0, chain_submit_attempted_sum))
    chain_real_denom = float(max(1, chain_real_metric_steps))
    incoming_total = float(max(1e-12, sum(float(incoming_counts[ch]) for ch in ["SEC", "URG", "NOR"])))
    served_total = float(max(1e-12, sum(float(served_counts[ch]) for ch in ["SEC", "URG", "NOR"])))
    selected_total = float(max(1e-12, sum(float(sel_counts[ch]) for ch in ["SEC", "URG", "NOR"])))
    incoming_share = {ch: float(incoming_counts[ch] / incoming_total) for ch in ["SEC", "URG", "NOR"]}
    served_share = {ch: float(served_counts[ch] / served_total) for ch in ["SEC", "URG", "NOR"]}
    selected_share = {ch: float(sel_counts[ch] / selected_total) for ch in ["SEC", "URG", "NOR"]}
    service_rate = {
        ch: float(min(1.0, _safe_ratio(served_counts[ch], incoming_counts[ch])))
        for ch in ["SEC", "URG", "NOR"]
    }
    pool_after_mean = {ch: float(pool_after_sums[ch] / denom) for ch in ["SEC", "URG", "NOR"]}
    overdue_live_mean = {ch: float(overdue_live_sums[ch] / denom) for ch in ["SEC", "URG", "NOR"]}
    overdue_frac_mean = {ch: float(overdue_frac_sums[ch] / denom) for ch in ["SEC", "URG", "NOR"]}
    selection_demand_gap = float(
        0.5 * sum(abs(selected_share[ch] - incoming_share[ch]) for ch in ["SEC", "URG", "NOR"])
    )
    served_demand_gap = float(
        0.5 * sum(abs(served_share[ch] - incoming_share[ch]) for ch in ["SEC", "URG", "NOR"])
    )
    out = {
        "eval_return": float(total_return / scene_denom),
        "eval_reward_mean": float(total_return / denom),
        "eval_match_rate": float(match_cnt / denom),
        "eval_oracle_match_rate": float(oracle_match_cnt / denom),
        "eval_pref_match_rate": float(pref_match_cnt / denom),
        "eval_macro_match_rate": eval_macro_match_rate,
        "eval_target_sec_match_rate": float(target_match_rate["SEC"]),
        "eval_target_urg_match_rate": float(target_match_rate["URG"]),
        "eval_target_nor_match_rate": float(target_match_rate["NOR"]),
        "eval_score": 0.0,
        "eval_sel_sec_share": float(sel_counts["SEC"] / denom),
        "eval_sel_urg_share": float(sel_counts["URG"] / denom),
        "eval_sel_nor_share": float(sel_counts["NOR"] / denom),
        "eval_incoming_sec_share": float(incoming_share["SEC"]),
        "eval_incoming_urg_share": float(incoming_share["URG"]),
        "eval_incoming_nor_share": float(incoming_share["NOR"]),
        "eval_served_sec_share": float(served_share["SEC"]),
        "eval_served_urg_share": float(served_share["URG"]),
        "eval_served_nor_share": float(served_share["NOR"]),
        "eval_service_rate_sec": float(service_rate["SEC"]),
        "eval_service_rate_urg": float(service_rate["URG"]),
        "eval_service_rate_nor": float(service_rate["NOR"]),
        "eval_service_fairness_jain": float(_jain_fairness([service_rate[ch] for ch in ["SEC", "URG", "NOR"]])),
        "eval_served_share_fairness_jain": float(_jain_fairness([served_share[ch] for ch in ["SEC", "URG", "NOR"]])),
        "eval_selection_demand_gap_l1": float(selection_demand_gap),
        "eval_served_demand_gap_l1": float(served_demand_gap),
        "eval_pool_after_sec_mean": float(pool_after_mean["SEC"]),
        "eval_pool_after_urg_mean": float(pool_after_mean["URG"]),
        "eval_pool_after_nor_mean": float(pool_after_mean["NOR"]),
        "eval_pool_after_max_mean": float(max(pool_after_mean.values())),
        "eval_overdue_live_sec_mean": float(overdue_live_mean["SEC"]),
        "eval_overdue_live_urg_mean": float(overdue_live_mean["URG"]),
        "eval_overdue_live_nor_mean": float(overdue_live_mean["NOR"]),
        "eval_overdue_live_max_mean": float(max(overdue_live_mean.values())),
        "eval_overdue_frac_sec_mean": float(overdue_frac_mean["SEC"]),
        "eval_overdue_frac_urg_mean": float(overdue_frac_mean["URG"]),
        "eval_overdue_frac_nor_mean": float(overdue_frac_mean["NOR"]),
        "eval_overdue_frac_max_mean": float(max(overdue_frac_mean.values())),
        "eval_m_mean": float(m_sum / denom),
        "eval_n_mean": float(n_sum / denom),
        "eval_used_mean": float(used_sum / denom),
        "eval_goal_mean": float(goal_sum / denom),
        "eval_reward_system_penalty_mean": float(reward_system_penalty_sum / denom),
        "eval_clip_pen_mean": float(clip_pen_sum / denom),
        "eval_goal_overshoot_pen_mean": float(goal_overshoot_pen_sum / denom),
        "eval_n_overalloc_pen_mean": float(n_overalloc_pen_sum / denom),
        "eval_n_overalloc_excess_mean": float(n_overalloc_excess_sum / denom),
        "eval_selected_n_utilization_mean": float(selected_n_utilization_sum / denom),
        "eval_resource_penalty_scale": float(resource_penalty_scale),
        "eval_resource_score_weight": float(max(0.0, final_test_resource_score_weight)),
        "eval_overdue_mean": float(overdue_sum / denom),
        "eval_guidance_disabled": int(bool(disable_online_guidance)),
        "eval_weighted_return": float(weighted_return),
        "eval_weighted_match_rate": float(weighted_match),
        "eval_weighted_pref_match_rate": float(weighted_pref),
        "eval_weighted_macro_match_rate": float(weighted_macro),
        "eval_weighted_overdue_mean": float(weighted_overdue),
        "eval_weighted_score": 0.0,
        "eval_split_role": str(split_role),
        "eval_chain_observed_steps": int(chain_observed_steps),
        "eval_chain_live_rate": float(chain_live_steps / chain_denom),
        "eval_chain_rpc_error_count": int(chain_rpc_error_count),
        "eval_chain_rpc_elapsed_mean": float(chain_rpc_elapsed_sum / chain_denom),
        "eval_chain_submit_attempt_rate": float(chain_submit_attempted_sum / chain_denom),
        "eval_chain_submit_success_rate": float(chain_submit_success_sum / chain_submit_attempt_denom),
        "eval_chain_candidate_node_count_mean": float(chain_candidate_node_sum / chain_denom),
        "eval_chain_candidate_node_count_max": float(chain_candidate_node_max),
        "eval_chain_prepare_votes_mean": float(chain_prepare_vote_sum / chain_denom),
        "eval_chain_commit_votes_mean": float(chain_commit_vote_sum / chain_denom),
        "eval_chain_certificate_signer_mean": float(chain_certificate_signer_sum / chain_denom),
        "eval_chain_evidence_recorded_rate": float(chain_evidence_recorded_sum / chain_denom),
        "eval_chain_dynamic_bft_agent_rate": float(chain_dynamic_bft_agent_sum / chain_denom),
        "eval_chain_dynamic_bft_prepare_response_mean": float(chain_dynamic_bft_prepare_response_sum / chain_denom),
        "eval_chain_dynamic_bft_commit_response_mean": float(chain_dynamic_bft_commit_response_sum / chain_denom),
        "eval_chain_dynamic_bft_commit_valid_mean": float(chain_dynamic_bft_commit_valid_sum / chain_denom),
        "eval_chain_dynamic_bft_vrf_response_mean": float(chain_dynamic_bft_vrf_response_sum / chain_denom),
        "eval_chain_dynamic_bft_vrf_valid_mean": float(chain_dynamic_bft_vrf_valid_sum / chain_denom),
        "eval_chain_observed_commit_rate": float(chain_observed_commit_sum / chain_denom),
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
        "eval_scene_count_actual": int(len(scene_breakdown)),
        "eval_scene_breakdown": scene_breakdown,
        "eval_action_override_channel_mode": str(final_test_channel_mode or "policy"),
        "eval_action_override_force_m": int(final_test_force_m),
        "eval_action_override_force_n": int(final_test_force_n),
    }
    _append_efficiency_metrics(out, prefix="eval_")
    resource_score_weight = float(max(0.0, final_test_resource_score_weight))
    resource_penalty_index = float(
        out.get("eval_resource_efficiency", 0.0)
        + out.get("eval_selected_n_utilization_mean", 0.0)
        - out.get("eval_cost_per_tx", 0.0)
        - out.get("eval_delay_per_tx", 0.0)
    )
    out["eval_resource_score_index"] = float(resource_penalty_index)
    out["eval_resource_aware_reward_mean"] = float(
        out.get("eval_reward_mean", 0.0) + resource_score_weight * resource_penalty_index
    )
    return out


def _run_prototype_eval(agent: PPOAgent,
                        env_cfg: BlockchainEnvConfig,
                        data_mode: str,
                        set_dir: str,
                        outcomes: str,
                        seed: int,
                        scene_count: int,
                        rounds: int,
                        prototype_chain_backend: str = "local_multinode",
                        prototype_chain_rpc_endpoint: str = "",
                        prototype_chain_id: str = "real_chain",
                        prototype_chain_rpc_timeout_s: float = 5.0,
                        prototype_chain_rpc_strict: bool = False,
                        prototype_chain_execution_mode: str = "train",
                        prototype_chain_reset_policy: str = "session",
                        prototype_chain_run_id: str = "",
                        prototype_chain_rpc_method_snapshot: str = "rl_getTxPoolSnapshot",
                        prototype_chain_rpc_method_select: str = "rl_onBlockSelected",
                        prototype_chain_rpc_method_round: str = "rl_runConsensusRound",
                        prototype_chain_rpc_method_ingest: str = "rl_ingestTxs",
                        prototype_chain_rpc_method_reset: str = "rl_reset",
                        prototype_chain_shadow_consensus_rpc: bool = False,
                        prototype_local_base_latency_ms: float = 0.0,
                        prototype_local_latency_jitter_ms: float = 0.0,
                        prototype_local_node_failure_prob: float = 0.0,
                        prototype_local_confirmation_delay_rounds: int = 0,
                        prototype_local_snapshot_lag_rounds: int = 0,
                        prototype_local_recruitment_window: float = 0.25,
                        disable_online_guidance: bool = False) -> Dict[str, float]:
    eval_mode = str(data_mode)
    eval_stream: Optional[PhysioNet2012Stream] = None
    if eval_mode == "physionet":
        if (not os.path.isdir(set_dir)) or (not os.path.isfile(outcomes)):
            eval_mode = "synthetic"
        else:
            eval_stream = PhysioNet2012Stream(
                set_dir=set_dir,
                outcomes_path=outcomes,
                seed=int(seed),
                shuffle=False,
                cache=True,
            )
    scenes: List[str]
    if eval_mode == "physionet":
        scenes = ["real", "balanced", "sec_heavy", "urg_heavy", "nor_heavy"]
    else:
        scenes = ["balanced", "sec_heavy", "urg_heavy", "nor_heavy"]
    scenes = scenes[: max(1, int(scene_count))]
    summary_rows: List[Dict[str, float]] = []

    for idx, scene in enumerate(scenes):
        scene_stream = eval_stream
        if scene_stream is not None:
            scene_stream.set_scene_mode(str(scene))
        bundle = _build_prototype_bundle(
            backend_kind=str(prototype_chain_backend),
            execution_validator_count=int(env_cfg.execution_validator_count),
            max_txpool_capacity=int(env_cfg.max_txpool_capacity),
            committee_update_interval=int(env_cfg.committee_update_interval),
            seed=int(seed) + int(idx),
            rpc_endpoint=str(prototype_chain_rpc_endpoint),
            chain_id=str(prototype_chain_id),
            rpc_timeout_s=float(prototype_chain_rpc_timeout_s),
            rpc_strict=bool(prototype_chain_rpc_strict),
            chain_execution_mode=str(prototype_chain_execution_mode),
            chain_reset_policy=str(prototype_chain_reset_policy),
            chain_run_id=str(prototype_chain_run_id),
            rpc_method_snapshot=str(prototype_chain_rpc_method_snapshot),
            rpc_method_select=str(prototype_chain_rpc_method_select),
            rpc_method_round=str(prototype_chain_rpc_method_round),
            rpc_method_ingest=str(prototype_chain_rpc_method_ingest),
            rpc_method_reset=str(prototype_chain_rpc_method_reset),
            chain_shadow_consensus_rpc=bool(prototype_chain_shadow_consensus_rpc),
            local_base_latency_ms=float(prototype_local_base_latency_ms),
            local_latency_jitter_ms=float(prototype_local_latency_jitter_ms),
            local_node_failure_prob=float(prototype_local_node_failure_prob),
            local_confirmation_delay_rounds=int(prototype_local_confirmation_delay_rounds),
            local_snapshot_lag_rounds=int(prototype_local_snapshot_lag_rounds),
            local_recruitment_window=float(prototype_local_recruitment_window),
        )
        runner = PrototypeRunner.__new__(PrototypeRunner)
        runner.cfg = None  # type: ignore[assignment]
        runner.bundle = bundle
        scene_env_cfg = BlockchainEnvConfig(**dict(env_cfg.__dict__))
        if bool(disable_online_guidance):
            _disable_selector_online_guidance(scene_env_cfg)
        runner.env = BlockchainEnv(
            cfg=scene_env_cfg,
            data_mode=str(eval_mode),
            physio_stream=scene_stream,
            seed=int(seed) + int(idx),
            chain_backend=bundle.backend,
        )
        runner.tx_source = PrototypeTxSource(
            data_mode=str(eval_mode),
            scene_mode=str(scene),
            tx_gen_rate=int(env_cfg.tx_gen_rate),
            seed=int(seed) + int(idx),
            physio_stream=scene_stream,
        )
        runner.bundle.reset()
        initial_records = runner.tx_source.sample_round(round_id=int(runner.env.round_id))
        runner.bundle.ingest(initial_records)
        runner.env.reset()
        telemetry: List[Dict[str, float]] = []
        for _ in range(int(rounds)):
            s = np.asarray(
                runner.env.peek_policy_context(now_round=int(runner.env.round_id)).get("state", runner.env._get_state()),
                dtype=np.float32,
            )
            a, _ = agent.act_deterministic(s)
            _, _, reward, done, info = runner.env.step(a)
            telemetry.append({
                "round_id": int(info.get("round_id", runner.env.round_id - 1)),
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
                "dominant_pref": str(info.get("dominant_pref", info.get("req", "NOR"))),
                "selected_m_raw": int(info.get("selected_m_raw", info.get("selected_m_exec", info.get("selected_m", 0)))),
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
                "chain_height": int(info.get("chain_height", getattr(getattr(runner.bundle, "runtime", None), "chain_height", 0))),
                "ledger_height": int(info.get("ledger_height", getattr(getattr(getattr(runner.bundle, "runtime", None), "ledger", None), "height", 0))),
                "backend_finalized_chain_height": int(info.get("backend_finalized_chain_height", 0)),
                "backend_pending_confirmations": int(info.get("backend_pending_confirmations", 0)),
                "backend_extra_latency_s": float(info.get("backend_extra_latency_s", 0.0)),
                "backend_effective_malicious_ratio": float(info.get("backend_effective_malicious_ratio", info.get("malicious_ratio", 0.0))),
            })
            next_records = runner.tx_source.sample_round(round_id=int(runner.env.round_id))
            runner.bundle.ingest(next_records)
            if bool(done):
                break
        summary = PrototypeRunner.summarize_telemetry(telemetry)
        summary["scene"] = str(scene)
        summary_rows.append(summary)

    denom = float(max(1, len(summary_rows)))
    scene_gate_penalty = 0.0
    for row in summary_rows:
        scene_name = str(row.get("scene", ""))
        sec_sel = float(row.get("sel_sec_share", 0.0))
        urg_sel = float(row.get("sel_urg_share", 0.0))
        nor_sel = float(row.get("sel_nor_share", 0.0))
        sec_match = float(row.get("target_sec_match_rate", 0.0))
        urg_match = float(row.get("target_urg_match_rate", 0.0))
        nor_match = float(row.get("target_nor_match_rate", 0.0))
        if scene_name == "balanced":
            scene_gate_penalty += (
                max(0.0, 0.10 - sec_sel)
                + max(0.0, 0.10 - urg_sel)
                + max(0.0, 0.10 - nor_sel)
            )
        elif scene_name == "sec_heavy":
            scene_gate_penalty += 1.25 * max(0.0, 0.35 - sec_match)
        elif scene_name == "nor_heavy":
            scene_gate_penalty += 1.25 * max(0.0, 0.35 - nor_match)
        elif scene_name == "urg_heavy":
            scene_gate_penalty += 1.25 * max(0.0, 0.35 - urg_match)
    macro_target_rates = [
        float(sum(float(row[f"target_{ch.lower()}_match_rate"]) for row in summary_rows) / denom)
        for ch in ("SEC", "URG", "NOR")
    ]
    max_selected_share = float(sum(float(row["max_selected_share"]) for row in summary_rows) / denom)
    selection_balance = float(sum(float(row["selection_balance"]) for row in summary_rows) / denom)
    min_target_match_rate = float(sum(float(row["min_target_match_rate"]) for row in summary_rows) / denom)
    low_target_penalty = float(sum(float(row["low_target_penalty"]) for row in summary_rows) / denom)
    return {
        "proto_eval_reward_mean": float(sum(float(row["reward_mean"]) for row in summary_rows) / denom),
        "proto_eval_commit_rate": float(sum(float(row["commit_rate"]) for row in summary_rows) / denom),
        "proto_eval_match_req_rate": float(sum(float(row["match_req_rate"]) for row in summary_rows) / denom),
        "proto_eval_match_selector_target_rate": float(sum(float(row["match_selector_target_rate"]) for row in summary_rows) / denom),
        "proto_eval_match_oracle_rate": float(sum(float(row["match_oracle_rate"]) for row in summary_rows) / denom),
        "proto_eval_match_pref_rate": float(sum(float(row["match_pref_rate"]) for row in summary_rows) / denom),
        "proto_eval_target_sec_match_rate": float(macro_target_rates[0]),
        "proto_eval_target_urg_match_rate": float(macro_target_rates[1]),
        "proto_eval_target_nor_match_rate": float(macro_target_rates[2]),
        "proto_eval_min_target_match_rate": float(min_target_match_rate),
        "proto_eval_macro_match_rate": float(np.mean(macro_target_rates)) if macro_target_rates else 0.0,
        "proto_eval_sel_sec_share": float(sum(float(row["sel_sec_share"]) for row in summary_rows) / denom),
        "proto_eval_sel_urg_share": float(sum(float(row["sel_urg_share"]) for row in summary_rows) / denom),
        "proto_eval_sel_nor_share": float(sum(float(row["sel_nor_share"]) for row in summary_rows) / denom),
        "proto_eval_req_sec_share": float(sum(float(row.get("req_sec_share", 0.0)) for row in summary_rows) / denom),
        "proto_eval_req_urg_share": float(sum(float(row.get("req_urg_share", 0.0)) for row in summary_rows) / denom),
        "proto_eval_req_nor_share": float(sum(float(row.get("req_nor_share", 0.0)) for row in summary_rows) / denom),
        "proto_eval_req_alignment_gap": float(sum(float(row.get("req_alignment_gap", 0.0)) for row in summary_rows) / denom),
        "proto_eval_urg_overselect": float(sum(float(row.get("urg_overselect", 0.0)) for row in summary_rows) / denom),
        "proto_eval_balanced_gate_penalty": 0.0,
        "proto_eval_scene_gate_penalty": float(scene_gate_penalty),
        "proto_eval_max_selected_share": float(max_selected_share),
        "proto_eval_selection_balance": float(selection_balance),
        "proto_eval_low_target_penalty": float(low_target_penalty),
        "proto_eval_m_exec_mean": float(sum(float(row["mean_selected_m_exec"]) for row in summary_rows) / denom),
        "proto_eval_n_mean": float(sum(float(row["mean_selected_n"]) for row in summary_rows) / denom),
        "proto_eval_used_n_mean": float(sum(float(row["mean_selected_n_used"]) for row in summary_rows) / denom),
        "proto_eval_budget_utilization": float(sum(float(row["mean_n_budget_utilization"]) for row in summary_rows) / denom),
        "proto_eval_cap_utilization": float(sum(float(row["mean_n_cap_utilization"]) for row in summary_rows) / denom),
        "proto_eval_reward_system_mean": float(sum(float(row.get("mean_reward_system", 0.0)) for row in summary_rows) / denom),
        "proto_eval_reward_proxy_mean": float(sum(float(row.get("mean_reward_proxy", 0.0)) for row in summary_rows) / denom),
        "proto_eval_reward_system_base_mean": float(sum(float(row.get("mean_reward_system_base", 0.0)) for row in summary_rows) / denom),
        "proto_eval_reward_system_delta_mean": float(sum(float(row.get("mean_reward_system_delta", 0.0)) for row in summary_rows) / denom),
        "proto_eval_reward_system_penalty_mean": float(sum(float(row.get("mean_reward_system_penalty", 0.0)) for row in summary_rows) / denom),
        "proto_eval_backlog_delta_reward": float(sum(float(row.get("mean_backlog_delta_reward", 0.0)) for row in summary_rows) / denom),
        "proto_eval_overdue_delta_reward": float(sum(float(row.get("mean_overdue_delta_reward", 0.0)) for row in summary_rows) / denom),
        "proto_eval_wait_delta_reward": float(sum(float(row.get("mean_wait_delta_reward", 0.0)) for row in summary_rows) / denom),
        "proto_eval_reward_score": 0.0,
        "proto_eval_balanced_score": 0.0,
        "proto_eval_score": 0.0,
        "proto_eval_guidance_disabled": int(bool(disable_online_guidance)),
        "proto_eval_split_role": "validation",
        "proto_eval_score_version": PROTO_SCORE_VERSION,
    }


def main() -> None:
    args = build_argparser().parse_args()
    ROOT = Path(__file__).resolve().parent.parent
    LOG_DIR = ROOT / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    eval_scene_weight_map = _scene_weight_map_from_args(args, "eval")

    set_dir = _resolve(ROOT, str(args.set_dir))
    outcomes = _resolve(ROOT, str(args.outcomes))
    rng = np.random.RandomState(int(args.seed))

    physio_stream: Optional[PhysioNet2012Stream] = None
    prototype_bundle: Optional[PrototypeChainBundle] = None
    prototype_tx_source: Optional[PrototypeTxSource] = None
    data_mode = str(args.data_mode)
    if data_mode == "physionet":
        if (not os.path.isdir(set_dir)) or (not os.path.isfile(outcomes)):
            print("[WARN] data_mode=physionet but set_dir/outcomes invalid -> fallback synthetic.")
            data_mode = "synthetic"
        else:
            physio_stream = PhysioNet2012Stream(set_dir=set_dir, outcomes_path=outcomes, seed=int(args.seed), shuffle=True, cache=True)
            print(f"[DATA] mode=physionet set_dir={set_dir} outcomes={outcomes}")

    if bool(int(args.prototype_finetune)):
        prototype_bundle = _build_prototype_bundle(
            backend_kind=str(args.prototype_chain_backend),
            execution_validator_count=int(args.execution_validator_count),
            max_txpool_capacity=int(args.max_txpool_capacity),
            committee_update_interval=int(args.committee_update_interval),
            seed=int(args.seed),
            rpc_endpoint=str(args.prototype_chain_rpc_endpoint),
            chain_id=str(args.prototype_chain_id),
            rpc_timeout_s=float(args.prototype_chain_rpc_timeout_s),
            rpc_strict=bool(int(args.prototype_chain_rpc_strict)),
            chain_execution_mode=str(args.prototype_chain_execution_mode),
            chain_reset_policy=str(args.prototype_chain_reset_policy),
            chain_run_id=str(args.prototype_chain_run_id),
            rpc_method_snapshot=str(args.prototype_chain_rpc_method_snapshot),
            rpc_method_select=str(args.prototype_chain_rpc_method_select),
            rpc_method_round=str(args.prototype_chain_rpc_method_round),
            rpc_method_ingest=str(args.prototype_chain_rpc_method_ingest),
            rpc_method_reset=str(args.prototype_chain_rpc_method_reset),
            chain_shadow_consensus_rpc=bool(int(args.prototype_chain_shadow_consensus_rpc)),
            local_base_latency_ms=float(args.prototype_local_base_latency_ms),
            local_latency_jitter_ms=float(args.prototype_local_latency_jitter_ms),
            local_node_failure_prob=float(args.prototype_local_node_failure_prob),
            local_confirmation_delay_rounds=int(args.prototype_local_confirmation_delay_rounds),
            local_snapshot_lag_rounds=int(args.prototype_local_snapshot_lag_rounds),
            local_recruitment_window=float(args.prototype_local_recruitment_window),
        )
        train_backend_name = str(args.prototype_chain_backend).strip().lower()
        train_execution_mode = str(args.prototype_chain_execution_mode).strip().lower()
        if train_backend_name in {"real", "rpc", "fisco", "fisco_bcos", "bcos"}:
            if train_execution_mode == "shadow":
                print(
                    "[CHAIN] train backend is real-chain shadow; consensus RPC is bypassed for PPO speed. "
                    "Use final_test_chain_* for true real-chain validation."
                )
            else:
                print(
                    "[WARN] training rollout is connected to a real-chain backend. "
                    "This is expected to be slow; prefer local_multinode/shadow for training and final_test_chain_* for final validation."
                )

    env_cfg = BlockchainEnvConfig(
        max_steps=int(args.steps_per_ep), warmup_rounds=int(args.warmup_rounds),
        m_min=int(args.m_min), m_max=int(args.m_max), n_min=int(args.n_min), n_max=int(args.n_max),
        tx_gen_rate=int(args.tx_gen_rate), max_txpool_capacity=int(args.max_txpool_capacity),
        sec_deadline_range=(int(args.sec_deadline_lo), int(args.sec_deadline_hi)),
        urg_deadline_range=(int(args.urg_deadline_lo), int(args.urg_deadline_hi)),
        nor_deadline_range=(int(args.nor_deadline_lo), int(args.nor_deadline_hi)),
        deadline_compress=float(args.deadline_compress),
        overdue_grace_sec=int(args.overdue_grace_sec),
        overdue_grace_urg=int(args.overdue_grace_urg),
        overdue_grace_nor=int(args.overdue_grace_nor),
        n_goal_cap_arrival_mix=float(args.n_goal_cap_arrival_mix),
        n_goal_cap_overdue_mix=float(args.n_goal_cap_overdue_mix),
        n_goal_cap_slack=float(args.n_goal_cap_slack),
        override_pressure_margin=float(args.override_pressure_margin),
        override_wait_trigger=float(args.override_wait_trigger),
        override_overdue_trigger=float(args.override_overdue_trigger),
        override_pref_gap_relax=float(args.override_pref_gap_relax),
        override_mix_temp=float(args.override_mix_temp),
        override_max_mix=float(args.override_max_mix),
        override_activation_threshold=float(args.override_activation_threshold),
        override_urg_extra_margin=float(args.override_urg_extra_margin),
        override_urg_extra_wait=float(args.override_urg_extra_wait),
        override_urg_extra_overdue=float(args.override_urg_extra_overdue),
        override_urg_mix_scale=float(args.override_urg_mix_scale),
        committee_update_interval=int(args.committee_update_interval),
        execution_validator_count=_bundle_validator_count(prototype_bundle, int(args.execution_validator_count)) if prototype_bundle is not None else int(args.execution_validator_count),
        align_execution_budget=bool(int(args.align_execution_budget)),
        include_execution_hints=bool(int(args.include_execution_hints)),
        selector_guidance_affects_execution=bool(int(args.selector_guidance_affects_execution)),
        reward_selector_scale=float(args.reward_selector_scale),
        reward_config_scale=float(args.reward_config_scale),
        selector_target_delta_scale=float(args.selector_target_delta_scale),
        shared_mn_action=True,
        seed=int(args.seed),
    )
    env = BlockchainEnv(
        cfg=env_cfg,
        data_mode=data_mode,
        physio_stream=physio_stream,
        seed=int(args.seed),
        chain_backend=(prototype_bundle.backend if prototype_bundle is not None else None),
    )
    eval_env_cfg_base = _clone_env_cfg(env_cfg)
    base_reward_select_align_scale = float(getattr(env_cfg, "reward_select_align_scale", 1.0))
    base_reward_pref_align_scale = float(getattr(env_cfg, "reward_pref_align_scale", 1.0))
    base_reward_cfg_consistency_scale = float(getattr(env_cfg, "reward_cfg_consistency_scale", 1.0))
    base_reward_pressure_cfg_scale = float(getattr(env_cfg, "reward_pressure_cfg_scale", 1.0))
    base_reward_semantic_cfg_scale = float(getattr(env_cfg, "reward_semantic_cfg_scale", 1.0))
    base_reward_semantic_order_scale = float(getattr(env_cfg, "reward_semantic_order_scale", 1.0))
    base_reward_pressure_service_scale = float(getattr(env_cfg, "reward_pressure_service_scale", 1.0))
    base_reward_active_diff_scale = float(getattr(env_cfg, "reward_active_diff_scale", 1.0))
    base_reward_system_base_scale = float(getattr(env_cfg, "reward_system_base_scale", 1.0))
    base_reward_system_delta_scale = float(getattr(env_cfg, "reward_system_delta_scale", 1.0))
    base_reward_system_penalty_scale = float(getattr(env_cfg, "reward_system_penalty_scale", 1.0))
    base_selector_online_semantic_coef = float(getattr(env_cfg, "selector_online_semantic_coef", 0.0))
    base_selector_online_semantic_max_mix = float(getattr(env_cfg, "selector_online_semantic_max_mix", 0.0))
    if prototype_bundle is not None:
        prototype_tx_source = PrototypeTxSource(
            data_mode=str(data_mode),
            scene_mode="real",
            tx_gen_rate=int(args.tx_gen_rate),
            seed=int(args.seed),
            sec_deadline_range=(int(args.sec_deadline_lo), int(args.sec_deadline_hi)),
            urg_deadline_range=(int(args.urg_deadline_lo), int(args.urg_deadline_hi)),
            nor_deadline_range=(int(args.nor_deadline_lo), int(args.nor_deadline_hi)),
            deadline_compress=float(args.deadline_compress),
            physio_stream=physio_stream,
        )
    ppo_cfg = PPOConfig(gamma=float(args.gamma), gae_lambda=float(args.gae_lambda), clip_eps=float(args.clip_eps),
                        vf_coef=float(args.vf_coef), ent_coef=float(args.ent_coef), lr=float(args.lr),
                        update_epochs=int(args.update_epochs), batch_size=int(args.batch_size), device="cpu",
                        selector_joint_coef=float(args.selector_joint_coef),
                        selector_target_sec_coef=float(args.selector_target_sec_coef),
                        selector_target_urg_coef=float(args.selector_target_urg_coef),
                        selector_target_nor_coef=float(args.selector_target_nor_coef),
                        selector_hard_sample_boost=float(args.selector_hard_sample_boost),
                        selector_aux_epochs=int(args.selector_aux_epochs),
                        selector_aux_coef=float(args.selector_aux_coef),
                        selector_req_align_coef=float(args.selector_req_align_coef),
                        selector_req_align_sec_weight=float(args.selector_req_align_sec_weight),
                        selector_req_align_urg_weight=float(args.selector_req_align_urg_weight),
                        selector_req_align_nor_weight=float(args.selector_req_align_nor_weight),
                        selector_pref_guard_coef=float(args.selector_pref_guard_coef),
                        selector_target_obey_margin=float(args.selector_target_obey_margin),
                        selector_target_obey_sec_coef=float(args.selector_target_obey_sec_coef),
                        selector_target_obey_urg_coef=float(args.selector_target_obey_urg_coef),
                        selector_target_obey_nor_coef=float(args.selector_target_obey_nor_coef),
                        selector_collapse_coef=float(args.selector_collapse_coef),
                        selector_urg_overselect_coef=float(args.selector_urg_overselect_coef),
                        selector_anchor_cfg_coef=float(args.selector_anchor_cfg_coef),
                        selector_urg_overselect_margin=float(args.selector_urg_overselect_margin),
                        joint_cfg_detach_backbone=bool(int(args.joint_cfg_detach_backbone)),
                        deployable_action_space=bool(env._uses_deployable_action_space()))
    agent = PPOAgent(state_dim=int(env.state_dim), action_dim=int(env.action_dim), cfg=ppo_cfg)
    selector_replay_states: List[np.ndarray] = []
    selector_replay_hard: List[int] = []
    selector_replay_soft: List[np.ndarray] = []
    selector_refresh_target_share_ema = np.full((3,), 1.0 / 3.0, dtype=np.float64)
    selector_refresh_last: Dict[str, float] = {
        "selector_refresh_loss": 0.0,
        "selector_refresh_acc": 0.0,
        "selector_refresh_steps": 0.0,
        "selector_refresh_sec_frac": 0.0,
        "selector_refresh_urg_frac": 0.0,
        "selector_refresh_nor_frac": 0.0,
    }
    selector_refresh_update_count = 0
    model_path = Path(_resolve(ROOT, str(args.model_path)))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_model_path = model_path.with_name(f"{model_path.stem}_best{model_path.suffix}")
    best_match_model_path = model_path.with_name(f"{model_path.stem}_best_match{model_path.suffix}")
    best_macro_model_path = model_path.with_name(f"{model_path.stem}_best_macro{model_path.suffix}")
    best_return_model_path = model_path.with_name(f"{model_path.stem}_best_return{model_path.suffix}")
    best_proto_model_path = model_path.with_name(f"{model_path.stem}_best_proto{model_path.suffix}")
    best_proto_reward_model_path = model_path.with_name(f"{model_path.stem}_best_proto_reward{model_path.suffix}")
    best_proto_balanced_model_path = model_path.with_name(f"{model_path.stem}_best_proto_balanced{model_path.suffix}")
    best_config_model_path = model_path.with_name(f"{model_path.stem}_best_config{model_path.suffix}")
    best_eval_score = float("-inf")
    best_eval_match = float("-inf")
    best_eval_macro = float("-inf")
    best_eval_return = float("-inf")
    best_proto_score = float("-inf")
    best_proto_reward_score = float("-inf")
    best_proto_reward_mean_seen = float("-inf")
    best_proto_balanced_score = float("-inf")
    best_config_score = float("-inf")
    best_proto_system_mean_seen = float("-inf")
    best_proto_min_target_seen = float("-inf")
    best_proto_class_target_seen = np.full((3,), -np.inf, dtype=np.float64)
    best_proto_balance_seen = 0.0
    best_proto_scene_gate_seen = float("inf")
    best_selector_score = float("-inf")
    best_selector_state: Optional[Dict[str, Any]] = None
    best_config_state: Optional[Dict[str, Any]] = None
    config_late_bad_eval_count = 0
    config_late_stabilize_unlocked = False
    config_late_active_mode = "class_guard"
    config_late_eval_remaining = 0
    config_late_hold_active = False
    config_late_hold_until_ep = -1
    config_late_soft_lock = False
    config_late_soft_lock_reason = ""
    selector_restored_for_takeover = False
    last_proto_eval_info: Dict[str, Any] = {}
    takeover_anchor_initialized = False
    takeover_eval_window_remaining = 0
    takeover_cooldown_eval_remaining = 0
    takeover_bad_eval_count = 0
    takeover_eval_count = 0
    stop_training_early = False
    stop_reason = ""
    recent_joint_pref_match: List[float] = []
    recent_joint_pref_clear: List[float] = []
    recent_joint_pref_coverage: List[float] = []
    recent_joint_target_match: List[float] = []
    recent_joint_target_clear: List[float] = []
    recent_joint_target_coverage: List[float] = []
    joint_block_phase = "base"
    joint_block_round = 0
    joint_block_repeat = 0
    joint_block_remaining = 0
    joint_block_gate_target = 0.0
    joint_block_gate_pref = 0.0
    joint_block_gate_clear = 0.0
    joint_selector_boost_remaining = 0
    joint_selector_adaptive_target = 0.0
    joint_selector_adaptive_pref = 0.0
    joint_selector_adaptive_clear = 0.0
    if (not bool(args.no_load)) and model_path.exists():
        try:
            agent.load(
                str(model_path),
                strict=not bool(int(args.allow_partial_load)),
                allow_partial=bool(int(args.allow_partial_load)),
            )
            print(f"[LOAD] model <- {model_path}")
        except Exception as exc:
            print(f"[WARN] failed to load model from {model_path}: {exc}")

    print(f"[ENV] state_dim={env.state_dim} cond_dim={env.cond_dim} action_dim={env.action_dim} device={ppo_cfg.device}")
    csv_target = (
        Path(_resolve(ROOT, str(args.metrics_csv)))
        if str(args.metrics_csv).strip()
        else LOG_DIR / "train_metrics.csv"
    )
    ep_csv_target = (
        Path(_resolve(ROOT, str(args.episode_metrics_csv)))
        if str(args.episode_metrics_csv).strip()
        else LOG_DIR / "train_episode_metrics.csv"
    )
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    ep_csv_target.parent.mkdir(parents=True, exist_ok=True)
    csv_path = _prepare_log_path(csv_target)
    ep_csv_path = _prepare_log_path(ep_csv_target)
    print(f"[LOG] csv -> {csv_path}")
    print(f"[LOG] episode csv -> {ep_csv_path}")

    total_eps = int(args.episodes)
    selector_pretrain_ep = max(0, int(args.selector_pretrain_ep))
    config_pretrain_ep = max(0, int(args.config_pretrain_ep))
    joint_start_ep = selector_pretrain_ep + config_pretrain_ep
    eval_seed = int(args.seed) + 40421
    if bool(int(args.prototype_finetune)):
        base_joint_scene_weights = {
            "balanced": float(args.prototype_joint_scene_balanced_weight),
            "sec_heavy": float(args.prototype_joint_scene_sec_weight),
            "urg_heavy": float(args.prototype_joint_scene_urg_weight),
            "nor_heavy": float(args.prototype_joint_scene_nor_weight),
        }
        real_prob_stage2 = float(args.prototype_real_prob_stage2)
    else:
        base_joint_scene_weights = {
            "balanced": float(args.joint_scene_balanced_weight),
            "sec_heavy": float(args.joint_scene_sec_weight),
            "urg_heavy": float(args.joint_scene_urg_weight),
            "nor_heavy": float(args.joint_scene_nor_weight),
        }
        real_prob_stage2 = float(args.real_prob_stage2)
    joint_scene_weights = dict(base_joint_scene_weights)
    with open(csv_path, "w", newline="", encoding="utf-8") as f, open(ep_csv_path, "w", newline="", encoding="utf-8") as f_ep:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        ep_writer = csv.DictWriter(f_ep, fieldnames=EPISODE_FIELDS)
        ep_writer.writeheader()
        buf = RolloutBuffer()
        ch_to_idx = {"SEC": 0, "URG": 1, "NOR": 2}
        for ep in range(total_eps):
            scene = "real"
            if data_mode == "physionet" and physio_stream is not None:
                scene = _choose_scene(
                    ep,
                    total_eps,
                    float(args.stage1_ratio),
                    float(real_prob_stage2),
                    rng,
                    joint_scene_weights,
                )
                physio_stream.set_scene_mode(scene)
            if prototype_bundle is not None and prototype_tx_source is not None:
                prototype_bundle.reset()
                prototype_tx_source.scene_mode = str(scene)
                if prototype_tx_source.physio_stream is not None:
                    prototype_tx_source.physio_stream.set_scene_mode(str(scene))
                prototype_bundle.ingest(prototype_tx_source.sample_round(round_id=0))
            if ep < selector_pretrain_ep:
                train_phase = "selector_pretrain"
            elif ep < joint_start_ep:
                train_phase = "config_pretrain"
            else:
                train_phase = "joint"
            joint_schedule_phase = "base"
            reward_align_scale = 1.0
            reward_takeover_active = bool(takeover_eval_window_remaining > 0)
            reward_takeover_candidate = False
            reward_takeover_pre_active = False
            reward_takeover_ready = False
            proxy_reward_scale = 1.0
            takeover_lr_scale = 1.0
            takeover_ent_scale = 1.0
            update_reward_system_scale = 1.0
            update_reward_proxy_scale = 1.0
            takeover_update_epochs_override: Optional[int] = None
            takeover_anchor_kl_coef = 0.0
            takeover_anchor_cfg_scale = 0.0
            takeover_freeze_selector = False
            takeover_freeze_backbone = False
            takeover_value_mode = "base"
            reward_system_base_scale = 1.0
            reward_system_delta_scale = 1.0
            reward_system_penalty_scale = 1.0
            takeover_balance_gate = float(args.prototype_takeover_min_balance)
            takeover_scene_gate_gate = float(args.prototype_takeover_max_scene_gate)
            takeover_balance_ok = False
            takeover_scene_gate_ok = False
            takeover_reward_ok = False
            takeover_ready_score = 0
            takeover_selector_gate_ok = False
            takeover_selector_recent_pref = 0.0
            takeover_selector_recent_clear = 0.0
            takeover_selector_recent_cov = 0.0
            takeover_selector_recent_target = 0.0
            takeover_selector_recent_target_clear = 0.0
            takeover_selector_recent_target_cov = 0.0
            takeover_selector_proto_target = 0.0
            takeover_selector_proto_sec = 0.0
            takeover_joint_elapsed = max(0, int(ep - joint_start_ep))
            config_late_stabilize_active = False
            config_late_soft_lock_active = False
            config_late_forced_this_ep = False
            if (
                bool(config_late_hold_active)
                and int(config_late_hold_until_ep) >= 0
                and int(ep) > int(config_late_hold_until_ep)
            ):
                if bool(int(args.config_late_soft_lock_after_hold)) and best_config_state is not None:
                    config_late_soft_lock = True
                    config_late_soft_lock_reason = "hold_finished_with_best_config"
                config_late_hold_active = False
                config_late_hold_until_ep = -1
                config_late_bad_eval_count = 0
                print(
                    f"[CONFIG-LATE] hold window finished ep={ep} "
                    f"soft_lock={int(bool(config_late_soft_lock))} "
                    f"reason={config_late_soft_lock_reason or 'none'}"
                )
            config_late_hold_remaining = (
                max(0, int(config_late_hold_until_ep) - int(ep) + 1)
                if bool(config_late_hold_active) and int(config_late_hold_until_ep) >= 0
                else 0
            )
            if bool(int(args.prototype_finetune)) and train_phase == "joint":
                joint_total = max(1.0, float(max(1, total_eps - joint_start_ep)))
                joint_progress = float(max(0, ep - joint_start_ep)) / joint_total
                late_start = float(np.clip(float(args.prototype_selector_late_start_ratio), 0.0, 0.95))
                reward_align_scale = float(np.clip(float(args.prototype_align_reward_base_scale), 0.0, 1.0))
                if joint_progress > late_start:
                    late_frac = float(np.clip((joint_progress - late_start) / max(1e-6, 1.0 - late_start), 0.0, 1.0))
                    reward_align_scale = float(
                        reward_align_scale
                        + late_frac * (float(args.prototype_align_reward_late_scale) - reward_align_scale)
                    )
                    proxy_reward_scale = float(
                        1.0
                        + late_frac * (float(args.prototype_proxy_reward_late_scale) - 1.0)
                    )
                    update_reward_proxy_scale = float(
                        1.0
                        + late_frac * (float(args.prototype_proxy_reward_late_scale) - 1.0)
                    )
                    update_reward_system_scale = float(
                        1.0
                        + 0.75 * late_frac * max(0.0, float(args.prototype_takeover_system_adv_scale) - 1.0)
                    )
                    reward_system_base_scale = float(
                        1.0
                        + 0.75 * late_frac * (float(args.prototype_takeover_reward_base_scale) - 1.0)
                    )
                    reward_system_delta_scale = float(
                        1.0
                        + 0.75 * late_frac * (float(args.prototype_takeover_reward_delta_scale) - 1.0)
                    )
                    reward_system_penalty_scale = float(
                        1.0
                        + 0.75 * late_frac * (float(args.prototype_takeover_reward_penalty_scale) - 1.0)
                    )
                takeover_enabled = bool(int(args.prototype_takeover_enable))
                if takeover_enabled:
                    raw_takeover_candidate = bool(
                        joint_progress >= float(np.clip(float(args.prototype_reward_takeover_start_ratio), 0.0, 0.98))
                        and takeover_joint_elapsed >= max(0, int(args.prototype_takeover_min_joint_full_ep))
                    )
                    gate_window = max(1, int(args.prototype_takeover_selector_gate_window))
                    if recent_joint_pref_match:
                        takeover_selector_recent_pref = float(np.mean(recent_joint_pref_match[-gate_window:]))
                        takeover_selector_recent_clear = float(np.mean(recent_joint_pref_clear[-gate_window:]))
                        takeover_selector_recent_cov = float(np.mean(recent_joint_pref_coverage[-gate_window:]))
                    if recent_joint_target_match:
                        takeover_selector_recent_target = float(np.mean(recent_joint_target_match[-gate_window:]))
                        takeover_selector_recent_target_clear = float(np.mean(recent_joint_target_clear[-gate_window:]))
                        takeover_selector_recent_target_cov = float(np.mean(recent_joint_target_coverage[-gate_window:]))
                    if last_proto_eval_info:
                        takeover_selector_proto_target = float(
                            last_proto_eval_info.get("proto_eval_match_selector_target_rate", 0.0)
                        )
                        takeover_selector_proto_sec = float(
                            last_proto_eval_info.get("proto_eval_target_sec_match_rate", 0.0)
                        )
                    proto_gate_ok = True
                    if bool(int(args.prototype_takeover_selector_gate_require_proto)):
                        proto_gate_ok = bool(
                            last_proto_eval_info
                            and takeover_selector_proto_target >= float(args.prototype_takeover_selector_gate_min_proto_target)
                            and takeover_selector_proto_sec >= float(args.prototype_takeover_selector_gate_min_proto_sec)
                        )
                    selector_gate_enabled = bool(int(args.prototype_takeover_selector_gate_enable))
                    takeover_selector_gate_ok = bool(
                        (not selector_gate_enabled)
                        or (
                            len(recent_joint_target_match) >= min(gate_window, 4)
                            and takeover_selector_recent_target >= float(args.prototype_takeover_selector_gate_min_target)
                            and takeover_selector_recent_target_clear >= float(args.prototype_takeover_selector_gate_min_target_clear)
                            and takeover_selector_recent_target_cov >= float(args.prototype_takeover_selector_gate_min_coverage)
                            and proto_gate_ok
                        )
                    )
                    reward_takeover_candidate = bool(raw_takeover_candidate and takeover_selector_gate_ok)
                    if reward_takeover_candidate and last_proto_eval_info:
                        last_balance = float(last_proto_eval_info.get("proto_eval_selection_balance", 0.0))
                        last_scene_gate = float(last_proto_eval_info.get("proto_eval_scene_gate_penalty", 1.0))
                        last_reward_signal = float(last_proto_eval_info.get("proto_eval_reward_mean", float("-inf")))
                        observed_balance_gate = max(
                            0.05,
                            0.75 * float(best_proto_balance_seen),
                        )
                        takeover_balance_gate = min(
                            float(args.prototype_takeover_min_balance),
                            observed_balance_gate,
                        )
                        if np.isfinite(float(best_proto_scene_gate_seen)):
                            observed_scene_gate = min(1.20, 1.15 * float(best_proto_scene_gate_seen))
                        else:
                            observed_scene_gate = min(1.20, last_scene_gate + 0.05)
                        takeover_scene_gate_gate = max(
                            float(args.prototype_takeover_max_scene_gate),
                            observed_scene_gate,
                        )
                        reward_floor = float("-inf")
                        if np.isfinite(float(best_proto_reward_mean_seen)):
                            reward_floor = float(best_proto_reward_mean_seen) - max(
                                0.25,
                                2.0 * float(args.prototype_takeover_score_delta),
                            )
                        takeover_balance_ok = bool(last_balance >= float(takeover_balance_gate))
                        takeover_scene_gate_ok = bool(last_scene_gate <= float(takeover_scene_gate_gate))
                        takeover_reward_ok = bool(last_reward_signal >= float(reward_floor))
                        takeover_ready_score = int(takeover_balance_ok) + int(takeover_scene_gate_ok) + int(takeover_reward_ok)
                        reward_takeover_pre_active = bool(
                            takeover_ready_score >= int(max(1, int(args.prototype_pre_takeover_ready_score_min)))
                            and int(takeover_cooldown_eval_remaining) <= 0
                        )
                        reward_takeover_ready = bool(
                            takeover_ready_score >= int(max(1, int(args.prototype_takeover_ready_score_min)))
                        )
                    if reward_takeover_pre_active and (not takeover_anchor_initialized):
                        if (
                            bool(int(args.prototype_restore_best_selector_on_takeover))
                            and best_selector_state is not None
                            and (not selector_restored_for_takeover)
                        ):
                            agent.load_selector_state(best_selector_state)
                            selector_restored_for_takeover = True
                        agent.set_anchor_from_current()
                        agent.activate_takeover_value(reset_from_base=True)
                        takeover_anchor_initialized = True
                    if (
                        (not reward_takeover_active)
                        and reward_takeover_candidate
                        and reward_takeover_ready
                        and int(takeover_cooldown_eval_remaining) <= 0
                    ):
                        if (
                            bool(int(args.prototype_takeover_restore_best_on_start))
                            and best_proto_reward_score > float("-inf")
                            and best_proto_reward_model_path.exists()
                        ):
                            agent.load(str(best_proto_reward_model_path), strict=True, allow_partial=False)
                        if (
                            bool(int(args.prototype_restore_best_selector_on_takeover))
                            and best_selector_state is not None
                            and (not selector_restored_for_takeover)
                        ):
                            agent.load_selector_state(best_selector_state)
                            selector_restored_for_takeover = True
                        agent.set_anchor_from_current()
                        agent.activate_takeover_value(reset_from_base=True)
                        takeover_anchor_initialized = True
                        takeover_bad_eval_count = 0
                        takeover_eval_count = 0
                        takeover_eval_window_remaining = max(1, int(args.prototype_takeover_eval_window))
                        reward_takeover_active = True
                    if reward_takeover_active:
                        reward_takeover_pre_active = False
                        reward_align_scale = 0.0
                        proxy_reward_scale = float(args.prototype_proxy_reward_takeover_scale)
                        takeover_lr_scale = float(args.prototype_takeover_lr_scale)
                        takeover_ent_scale = float(args.prototype_takeover_ent_scale)
                        update_reward_system_scale = float(args.prototype_takeover_system_adv_scale)
                        update_reward_proxy_scale = float(args.prototype_takeover_proxy_adv_scale)
                        takeover_update_epochs_override = int(max(
                            1,
                            round(float(args.update_epochs) * float(args.prototype_takeover_update_epochs_scale)),
                        ))
                        takeover_anchor_kl_coef = float(args.prototype_takeover_anchor_kl_coef)
                        takeover_anchor_cfg_scale = float(args.prototype_takeover_anchor_cfg_scale)
                        takeover_freeze_selector = bool(int(args.prototype_takeover_freeze_selector))
                        takeover_freeze_backbone = bool(int(args.prototype_takeover_freeze_backbone))
                        takeover_value_mode = "takeover"
                        reward_system_base_scale = float(args.prototype_takeover_reward_base_scale)
                        reward_system_delta_scale = float(args.prototype_takeover_reward_delta_scale)
                        reward_system_penalty_scale = float(args.prototype_takeover_reward_penalty_scale)
                    elif reward_takeover_pre_active:
                        reward_align_scale = 0.0
                        proxy_reward_scale = float(args.prototype_pre_takeover_proxy_reward_scale)
                        takeover_lr_scale = float(args.prototype_pre_takeover_lr_scale)
                        takeover_ent_scale = float(args.prototype_pre_takeover_ent_scale)
                        update_reward_system_scale = float(args.prototype_pre_takeover_system_adv_scale)
                        update_reward_proxy_scale = float(args.prototype_pre_takeover_proxy_adv_scale)
                        takeover_update_epochs_override = int(max(
                            1,
                            round(float(args.update_epochs) * float(args.prototype_pre_takeover_update_epochs_scale)),
                        ))
                        takeover_anchor_kl_coef = float(args.prototype_pre_takeover_anchor_kl_coef)
                        takeover_anchor_cfg_scale = float(args.prototype_pre_takeover_anchor_cfg_scale)
                        takeover_freeze_selector = bool(int(args.prototype_pre_takeover_freeze_selector))
                        takeover_freeze_backbone = bool(int(args.prototype_pre_takeover_freeze_backbone))
                        takeover_value_mode = "takeover"
                        reward_system_base_scale = float(args.prototype_pre_takeover_reward_base_scale)
                        reward_system_delta_scale = float(args.prototype_pre_takeover_reward_delta_scale)
                        reward_system_penalty_scale = float(args.prototype_pre_takeover_reward_penalty_scale)
                else:
                    reward_takeover_active = False
                    reward_takeover_candidate = False
                    reward_takeover_pre_active = False
                    reward_takeover_ready = False
                    takeover_eval_window_remaining = 0
                    takeover_cooldown_eval_remaining = 0
                    takeover_bad_eval_count = 0
                    takeover_eval_count = 0
                config_late_soft_lock_active = bool(
                    bool(int(args.config_late_soft_lock_after_success))
                    and bool(config_late_soft_lock)
                    and (not bool(config_late_hold_active))
                    and (not reward_takeover_active)
                    and (not reward_takeover_pre_active)
                    and (not reward_takeover_candidate)
                    and int(takeover_joint_elapsed) >= int(max(0, int(args.config_late_min_joint_ep)))
                )
                config_late_stabilize_active = bool(
                    bool(int(args.config_late_stabilize_enable))
                    and (bool(config_late_stabilize_unlocked) or bool(config_late_soft_lock_active))
                    and (not bool(config_late_hold_active))
                    and (not reward_takeover_active)
                    and (not reward_takeover_pre_active)
                    and (not reward_takeover_candidate)
                    and int(takeover_joint_elapsed) >= int(max(0, int(args.config_late_min_joint_ep)))
                )
                if config_late_stabilize_active:
                    config_late_mode_now = str(config_late_active_mode).lower()
                    if config_late_mode_now == "system_repair":
                        late_lr_scale = float(args.config_late_system_lr_scale)
                        late_ent_scale = float(args.config_late_system_ent_scale)
                        late_update_epochs_scale = float(args.config_late_system_update_epochs_scale)
                        late_anchor_cfg_scale = float(args.config_late_system_anchor_cfg_scale)
                        update_reward_system_scale *= float(max(0.0, float(args.config_late_system_reward_system_scale)))
                        update_reward_proxy_scale *= float(max(0.0, float(args.config_late_system_reward_proxy_scale)))
                    else:
                        late_lr_scale = float(args.config_late_lr_scale)
                        late_ent_scale = float(args.config_late_ent_scale)
                        late_update_epochs_scale = float(args.config_late_update_epochs_scale)
                        late_anchor_cfg_scale = float(args.config_late_anchor_cfg_scale)
                    takeover_lr_scale *= float(np.clip(float(late_lr_scale), 0.0, 1.0))
                    takeover_ent_scale *= float(np.clip(float(late_ent_scale), 0.0, 1.0))
                    stable_epochs = int(max(
                        1,
                        round(float(args.update_epochs) * float(np.clip(float(late_update_epochs_scale), 0.1, 1.0))),
                    ))
                    if takeover_update_epochs_override is None:
                        takeover_update_epochs_override = stable_epochs
                    else:
                        takeover_update_epochs_override = int(min(int(takeover_update_epochs_override), stable_epochs))
                    if best_config_state is not None:
                        agent.set_anchor_from_model_state(best_config_state)
                    elif agent.anchor_net is None:
                        agent.set_anchor_from_current()
                    takeover_anchor_cfg_scale = max(
                        float(takeover_anchor_cfg_scale),
                        float(max(0.0, float(late_anchor_cfg_scale))),
                    )
                    takeover_anchor_kl_coef = max(
                        float(takeover_anchor_kl_coef),
                        float(max(0.0, float(args.config_late_anchor_kl_coef))),
                    )
                if bool(config_late_hold_active) and str(train_phase) == "joint":
                    takeover_lr_scale = 0.0
                    takeover_ent_scale = 0.0
                    takeover_update_epochs_override = 1
                    takeover_freeze_selector = True
                    takeover_freeze_backbone = True
            if (not reward_takeover_candidate) and (not reward_takeover_pre_active) and (not reward_takeover_active):
                selector_restored_for_takeover = False
            if str(takeover_value_mode).lower() == "takeover":
                agent.rollout_value_mode = "takeover"
            else:
                agent.deactivate_takeover_value()
            env.cfg.reward_select_align_scale = float(base_reward_select_align_scale) * float(reward_align_scale)
            env.cfg.reward_pref_align_scale = float(base_reward_pref_align_scale) * float(reward_align_scale)
            env.cfg.reward_cfg_consistency_scale = float(base_reward_cfg_consistency_scale) * float(proxy_reward_scale)
            env.cfg.reward_pressure_cfg_scale = float(base_reward_pressure_cfg_scale) * float(proxy_reward_scale)
            env.cfg.reward_semantic_cfg_scale = float(base_reward_semantic_cfg_scale) * float(proxy_reward_scale)
            env.cfg.reward_semantic_order_scale = float(base_reward_semantic_order_scale) * float(proxy_reward_scale)
            env.cfg.reward_pressure_service_scale = float(base_reward_pressure_service_scale) * float(proxy_reward_scale)
            env.cfg.reward_active_diff_scale = float(base_reward_active_diff_scale) * float(proxy_reward_scale)
            env.cfg.reward_system_base_scale = float(base_reward_system_base_scale) * float(reward_system_base_scale)
            env.cfg.reward_system_delta_scale = float(base_reward_system_delta_scale) * float(reward_system_delta_scale)
            env.cfg.reward_system_penalty_scale = float(base_reward_system_penalty_scale) * float(reward_system_penalty_scale)
            env_cfg.reward_select_align_scale = env.cfg.reward_select_align_scale
            env_cfg.reward_pref_align_scale = env.cfg.reward_pref_align_scale
            env_cfg.reward_cfg_consistency_scale = env.cfg.reward_cfg_consistency_scale
            env_cfg.reward_pressure_cfg_scale = env.cfg.reward_pressure_cfg_scale
            env_cfg.reward_semantic_cfg_scale = env.cfg.reward_semantic_cfg_scale
            env_cfg.reward_semantic_order_scale = env.cfg.reward_semantic_order_scale
            env_cfg.reward_pressure_service_scale = env.cfg.reward_pressure_service_scale
            env_cfg.reward_active_diff_scale = env.cfg.reward_active_diff_scale
            env_cfg.reward_system_base_scale = env.cfg.reward_system_base_scale
            env_cfg.reward_system_delta_scale = env.cfg.reward_system_delta_scale
            env_cfg.reward_system_penalty_scale = env.cfg.reward_system_penalty_scale
            selector_online_guidance_scale = _selector_online_guidance_scale(
                ep,
                total_eps,
                enabled=bool(int(args.selector_online_guidance_decay_enable)),
                start_ratio=float(args.selector_online_guidance_decay_start_ratio),
                end_ratio=float(args.selector_online_guidance_decay_end_ratio),
                final_scale=float(args.selector_online_guidance_final_scale),
            )
            _apply_selector_online_guidance(
                env.cfg,
                base_coef=base_selector_online_semantic_coef,
                base_max_mix=base_selector_online_semantic_max_mix,
                scale=selector_online_guidance_scale,
            )
            _apply_selector_online_guidance(
                env_cfg,
                base_coef=base_selector_online_semantic_coef,
                base_max_mix=base_selector_online_semantic_max_mix,
                scale=selector_online_guidance_scale,
            )
            s, _ = env.reset()
            ep_ret = 0.0
            last_info: Dict[str, Any] = {}
            req_counts = {"SEC": 0, "URG": 0, "NOR": 0}
            sel_counts = {"SEC": 0, "URG": 0, "NOR": 0}
            abg_sum = np.zeros((3,), dtype=np.float64)
            pref_match_sum = 0.0
            pref_clear_match_sum = 0.0
            pref_clear_count = 0.0
            pref_gap_sum = 0.0
            target_match_sum = 0.0
            target_clear_match_sum = 0.0
            target_clear_count = 0.0
            target_gap_sum = 0.0
            target_counts = {"SEC": 0, "URG": 0, "NOR": 0}
            target_match_counts = {"SEC": 0, "URG": 0, "NOR": 0}
            proposal_m_sum = 0.0
            proposal_n_sum = 0.0
            n_used_sum = np.zeros((3,), dtype=np.float64)
            served_sum = np.zeros((3,), dtype=np.float64)
            expired_sum = np.zeros((3,), dtype=np.float64)
            stale_drop_sum = np.zeros((3,), dtype=np.float64)
            overdue_live_sum = np.zeros((3,), dtype=np.float64)
            m_sel_sum = np.zeros((3,), dtype=np.float64)
            n_sel_sum = np.zeros((3,), dtype=np.float64)
            used_sel_sum = np.zeros((3,), dtype=np.float64)
            n_goal_sel_sum = np.zeros((3,), dtype=np.float64)
            sel_pressure_sum = np.zeros((3,), dtype=np.float64)
            teacher_force_sum = 0.0
            ep_rows: List[Dict[str, Any]] = []
            steps = 0
            upd: Optional[Dict[str, float]] = None
            rollout_policy_scope = "full"
            rollout_force_target_selector = False
            if train_phase == "config_pretrain":
                rollout_policy_scope = "cfg"
                rollout_force_target_selector = True
            elif train_phase == "joint":
                if reward_takeover_active:
                    rollout_force_target_selector = bool(int(args.prototype_takeover_force_target_selector))
                    if rollout_force_target_selector and bool(int(args.prototype_takeover_config_policy_only)):
                        rollout_policy_scope = "cfg"
                elif reward_takeover_pre_active:
                    rollout_force_target_selector = bool(int(args.prototype_pre_takeover_force_target_selector))
                    if rollout_force_target_selector and bool(int(args.prototype_pre_takeover_config_policy_only)):
                        rollout_policy_scope = "cfg"
                elif reward_takeover_candidate:
                    rollout_force_target_selector = bool(int(args.prototype_joint_late_force_target_selector))
                    if rollout_force_target_selector and bool(int(args.prototype_joint_late_config_policy_only)):
                        rollout_policy_scope = "cfg"
                elif bool(int(args.joint_block_enable)):
                    joint_elapsed_for_schedule = max(0, int(ep - joint_start_ep))
                    block_start = max(0, int(args.joint_block_start_ep))
                    gate_window = max(1, int(args.joint_block_gate_window))
                    if recent_joint_target_match:
                        joint_block_gate_target = float(np.mean(recent_joint_target_match[-gate_window:]))
                        joint_block_gate_pref = float(np.mean(recent_joint_pref_match[-gate_window:]))
                        joint_block_gate_clear = float(np.mean(recent_joint_target_clear[-gate_window:]))
                    else:
                        joint_block_gate_target = 0.0
                        joint_block_gate_pref = 0.0
                        joint_block_gate_clear = 0.0
                    if joint_elapsed_for_schedule >= block_start:
                        if int(joint_block_remaining) <= 0:
                            selector_block_ep = max(1, int(args.joint_block_selector_ep))
                            config_block_ep = max(1, int(args.joint_block_config_ep))
                            repeat_max = max(0, int(args.joint_block_selector_repeat_max))
                            gate_ready = len(recent_joint_target_match) >= max(2, gate_window // 2)
                            need_selector_block = bool(
                                gate_ready and (
                                    joint_block_gate_target < float(args.joint_block_gate_target)
                                    or joint_block_gate_pref < float(args.joint_block_gate_pref)
                                    or joint_block_gate_clear < float(args.joint_block_gate_clear)
                                )
                            )
                            next_phase = "config_block"
                            next_repeat = 0
                            if str(joint_block_phase) == "selector_block":
                                if need_selector_block and int(joint_block_repeat) < repeat_max:
                                    next_phase = "selector_block"
                                    next_repeat = int(joint_block_repeat) + 1
                                else:
                                    next_phase = "config_block"
                                    next_repeat = 0
                            else:
                                if need_selector_block:
                                    next_phase = "selector_block"
                                    next_repeat = 1
                                else:
                                    next_phase = "config_block"
                                    next_repeat = 0
                            joint_block_phase = str(next_phase)
                            joint_block_repeat = int(next_repeat)
                            joint_block_round += 1
                            joint_block_remaining = int(
                                selector_block_ep if joint_block_phase == "selector_block" else config_block_ep
                            )
                        if str(joint_block_phase) == "selector_block":
                            rollout_policy_scope = "selector"
                            joint_schedule_phase = "selector_block"
                        else:
                            rollout_policy_scope = "cfg"
                            joint_schedule_phase = "config_block"
                        joint_block_remaining = max(0, int(joint_block_remaining) - 1)
                elif bool(int(args.joint_alternating_enable)):
                    joint_elapsed_for_schedule = max(0, int(ep - joint_start_ep))
                    schedule_start = max(0, int(args.joint_selector_maint_start_ep))
                    cfg_cycle_ep = max(0, int(args.joint_cfg_only_cycle_ep))
                    selector_maint_cycle_ep = max(0, int(args.joint_selector_maint_cycle_ep))
                    adaptive_window = max(1, int(args.joint_selector_adaptive_window))
                    if recent_joint_target_match:
                        joint_selector_adaptive_target = float(np.mean(recent_joint_target_match[-adaptive_window:]))
                        joint_selector_adaptive_pref = float(np.mean(recent_joint_pref_match[-adaptive_window:]))
                        joint_selector_adaptive_clear = float(np.mean(recent_joint_target_clear[-adaptive_window:]))
                    else:
                        joint_selector_adaptive_target = 0.0
                        joint_selector_adaptive_pref = 0.0
                        joint_selector_adaptive_clear = 0.0
                    if (
                        bool(int(args.joint_selector_adaptive_enable))
                        and joint_elapsed_for_schedule >= schedule_start
                        and int(joint_selector_boost_remaining) > 0
                    ):
                        rollout_policy_scope = "selector"
                        joint_schedule_phase = "selector_maint_boost"
                        joint_selector_boost_remaining = max(0, int(joint_selector_boost_remaining) - 1)
                    elif joint_elapsed_for_schedule >= schedule_start and (cfg_cycle_ep + selector_maint_cycle_ep) > 0:
                        cycle_total = max(1, cfg_cycle_ep + selector_maint_cycle_ep)
                        cycle_pos = int((joint_elapsed_for_schedule - schedule_start) % cycle_total)
                        if cfg_cycle_ep > 0 and cycle_pos < cfg_cycle_ep:
                            rollout_policy_scope = "cfg"
                            joint_schedule_phase = "cfg_cycle"
                        elif selector_maint_cycle_ep > 0:
                            rollout_policy_scope = "selector"
                            joint_schedule_phase = "selector_maint"
                elif bool(int(args.prototype_joint_cfg_selector_bc_enable)):
                    joint_total = max(1.0, float(max(1, total_eps - joint_start_ep)))
                    joint_progress = float(max(0, ep - joint_start_ep)) / joint_total
                    if joint_progress >= float(np.clip(float(args.prototype_joint_cfg_selector_bc_start_ratio), 0.0, 0.99)):
                        rollout_policy_scope = "cfg_selector_bc"
                        joint_schedule_phase = "base_cfg_selector_bc"
                if config_late_stabilize_active:
                    config_late_mode_now = str(config_late_active_mode).lower()
                    force_prob = (
                        float(args.config_late_system_force_target_prob)
                        if config_late_mode_now == "system_repair"
                        else float(args.config_late_force_target_prob)
                    )
                    force_prob = float(np.clip(force_prob, 0.0, 1.0))
                    config_late_forced_this_ep = bool(rng.rand() < force_prob)
                    if config_late_forced_this_ep:
                        rollout_policy_scope = "cfg"
                        rollout_force_target_selector = True
                    else:
                        # Keep late recovery from becoming a hidden selector override:
                        # free episodes still use PPO's ch,m,n while preserving the lighter late update scales.
                        rollout_policy_scope = "full"
                        rollout_force_target_selector = False
                    if config_late_mode_now == "system_repair":
                        joint_schedule_phase = (
                            "config_late_system_repair"
                            if config_late_forced_this_ep
                            else "config_late_system_repair_free"
                        )
                    else:
                        joint_schedule_phase = (
                            "config_late_stable"
                            if config_late_forced_this_ep
                            else "config_late_stable_free"
                        )
                if bool(config_late_hold_active):
                    rollout_policy_scope = "full"
                    rollout_force_target_selector = False
                    joint_schedule_phase = "config_late_hold"
            if str(rollout_policy_scope).lower() in {"cfg", "config", "config_only", "cfg_only"}:
                # Config-only phases should learn m/n for a known main channel.
                # Letting the selector sample here leaks selector drift into cfg training.
                rollout_force_target_selector = True
            for t in range(int(args.steps_per_ep)):
                selector_forced = 0
                teacher_force_prob = 0.0
                selector_peek = env.peek_selector_targets()
                rollout_scope_l = str(rollout_policy_scope).lower()
                selector_logp_enabled = rollout_scope_l not in {"cfg", "config", "config_only", "cfg_only", "cfg_selector_bc", "cfg_sel_bc"}
                forced_selector = ch_to_idx.get(
                    str(
                        selector_peek.get(
                            "selector_target_ch",
                            selector_peek.get("semantic_target_ch", selector_peek.get("pref_ch", "NOR")),
                        )
                    ),
                    2,
                )
                if train_phase == "selector_pretrain":
                    pretrain_total = max(1.0, float(selector_pretrain_ep))
                    pretrain_progress = float(ep) / pretrain_total
                    pretrain_force_start = float(np.clip(float(args.selector_pretrain_force_start), 0.0, 1.0))
                    pretrain_force_end = float(np.clip(float(args.selector_pretrain_force_end), 0.0, 1.0))
                    teacher_force_prob = float(
                        pretrain_force_start
                        + pretrain_progress * (pretrain_force_end - pretrain_force_start)
                    )
                    if rng.rand() < teacher_force_prob:
                        selector_forced = 1
                        a, logp, v = agent.act_with_selector(s, forced_selector)
                    else:
                        a, logp, v = agent.act(s)
                elif train_phase == "config_pretrain":
                    selector_forced = 1
                    teacher_force_prob = 1.0
                    a, logp, v = agent.act_with_selector(
                        s,
                        forced_selector,
                        include_selector_logp=selector_logp_enabled,
                    )
                else:
                    tf_ep = max(1, int(args.selector_teacher_force_ep))
                    tf_start = max(0.0, float(args.selector_teacher_force_start))
                    tf_floor = max(0.0, float(args.selector_teacher_force_floor))
                    decay_pos = max(0.0, float(ep - joint_start_ep))
                    teacher_force_prob = max(tf_floor, tf_start * max(0.0, 1.0 - (decay_pos / float(tf_ep))))
                    forced_selector_name = str(
                        selector_peek.get(
                            "selector_target_ch",
                            selector_peek.get("semantic_target_ch", selector_peek.get("pref_ch", "NOR")),
                        )
                    )
                    tf_boost_map = {
                        "SEC": float(args.selector_teacher_force_sec_boost),
                        "URG": float(args.selector_teacher_force_urg_boost),
                        "NOR": float(args.selector_teacher_force_nor_boost),
                    }
                    teacher_force_prob = min(1.0, teacher_force_prob * tf_boost_map.get(forced_selector_name, 1.0))
                    if bool(int(args.prototype_finetune)):
                        joint_total = max(1.0, float(max(1, total_eps - joint_start_ep)))
                        joint_progress = float(max(0, ep - joint_start_ep)) / joint_total
                        late_start = float(np.clip(float(args.prototype_selector_late_start_ratio), 0.0, 0.95))
                        if joint_progress > late_start:
                            late_frac = float(np.clip((joint_progress - late_start) / max(1e-6, 1.0 - late_start), 0.0, 1.0))
                            late_scale = float(1.0 + late_frac * (float(args.prototype_teacher_force_late_scale) - 1.0))
                            teacher_force_prob *= late_scale
                    if joint_schedule_phase in {"selector_maint", "selector_maint_boost", "selector_block"}:
                        teacher_force_prob = min(
                            1.0,
                            teacher_force_prob * float(max(1.0, float(args.joint_selector_maint_teacher_force_scale))),
                        )
                    if config_late_stabilize_active and (not bool(config_late_forced_this_ep)):
                        # Late free episodes should primarily train PPO's own selector/config output
                        # instead of looking "free" at the episode level while remaining heavily
                        # teacher-forced at the step level.
                        teacher_force_prob = min(
                            float(np.clip(float(args.config_late_free_teacher_force_cap), 0.0, 1.0)),
                            float(teacher_force_prob),
                        )
                    if reward_takeover_active:
                        teacher_force_prob = 0.0
                    if bool(rollout_force_target_selector):
                        selector_forced = 1
                        teacher_force_prob = 1.0
                        a, logp, v = agent.act_with_selector(
                            s,
                            forced_selector,
                            include_selector_logp=selector_logp_enabled,
                        )
                    elif rng.rand() < teacher_force_prob:
                        selector_forced = 1
                        a, logp, v = agent.act_with_selector(s, forced_selector, include_selector_logp=selector_logp_enabled)
                    else:
                        a, logp, v = agent.act(s, policy_scope=rollout_policy_scope)
                ns, _, r, done, info = env.step(a)
                if prototype_bundle is not None and prototype_tx_source is not None:
                    prototype_bundle.ingest(prototype_tx_source.sample_round(round_id=int(env.round_id)))
                    ns = np.asarray(
                        env.peek_policy_context(now_round=int(env.round_id)).get("state", ns),
                        dtype=np.float32,
                    )
                selector_target = ch_to_idx.get(str(info.get("selector_target_ch", info.get("oracle_ch", "NOR"))), 2)
                selector_prob = np.asarray([
                    float(info.get("selector_target_prob_SEC", info.get("semantic_target_prob_SEC", 1.0 / 3.0))),
                    float(info.get("selector_target_prob_URG", info.get("semantic_target_prob_URG", 1.0 / 3.0))),
                    float(info.get("selector_target_prob_NOR", info.get("semantic_target_prob_NOR", 1.0 / 3.0))),
                ], dtype=np.float32)
                selector_prob = np.clip(selector_prob, 1e-6, None)
                selector_prob = selector_prob / float(np.sum(selector_prob))
                sharp = max(1.0, float(args.selector_target_sharpness))
                selector_prob = np.power(selector_prob, sharp).astype(np.float32)
                selector_prob = selector_prob / float(np.sum(selector_prob))
                selector_replay_collect = (
                    str(train_phase) == "selector_pretrain"
                    or (
                        str(train_phase) == "joint"
                        and str(rollout_policy_scope).lower() in {"full", "selector", "selector_only", "sel", "cfg_selector_bc", "cfg_sel_bc"}
                        and not bool(rollout_force_target_selector)
                    )
                )
                if bool(int(args.selector_refresh_enable)) and bool(selector_replay_collect):
                    selector_replay_states.append(np.asarray(s, dtype=np.float32).copy())
                    selector_replay_hard.append(int(selector_target))
                    selector_replay_soft.append(np.asarray(selector_prob, dtype=np.float32).copy())
                    cap = max(0, int(args.selector_refresh_capacity))
                    if cap > 0 and len(selector_replay_states) > cap:
                        overflow = len(selector_replay_states) - cap
                        del selector_replay_states[:overflow]
                        del selector_replay_hard[:overflow]
                        del selector_replay_soft[:overflow]
                selected_ch = str(info.get("selected_ch", "NOR"))
                if bool(env._uses_deployable_action_space()):
                    m_goal_hat = float(env._encode_execution_committee_level(
                        int(info.get("selected_m_goal_exec", info.get("selected_m_exec", 4)))
                    ))
                    budget_cap = info.get("external_n_budget_cap", "")
                    budget_cap = None if budget_cap in ("", None) else int(budget_cap)
                    n_goal_hat = float(env._encode_execution_budget_level(
                        int(info.get("selected_n_goal", env_cfg.n_min)),
                        budget_cap,
                    ))
                else:
                    m_goal_hat = float(np.clip(
                        (float(info.get("selected_m_goal", env_cfg.m_min)) - float(env_cfg.m_min))
                        / float(max(1, env_cfg.m_max - env_cfg.m_min)),
                        0.0,
                        1.0,
                    ))
                    use_goal_delta_target = (
                        bool(getattr(env_cfg, "shared_mn_action", False))
                        and (
                            (selected_ch == "SEC" and bool(getattr(env_cfg, "sec_goal_delta_action", True)))
                            or (selected_ch == "URG" and bool(getattr(env_cfg, "urg_goal_delta_action", True)))
                            or (selected_ch == "NOR" and bool(getattr(env_cfg, "nor_goal_delta_action", True)))
                        )
                    )
                    if use_goal_delta_target:
                        n_goal_hat = 0.5
                    else:
                        n_goal_hat = float(np.clip(
                            (float(info.get("selected_n_goal", env_cfg.n_min)) - float(env_cfg.n_min))
                            / float(max(1, env_cfg.n_max - env_cfg.n_min)),
                            0.0,
                            1.0,
                        ))
                if not bool(env._uses_deployable_action_space()):
                    n_goal_hat = float(np.clip(
                        n_goal_hat,
                        0.0,
                        1.0,
                    ))
                buf.add(
                    s, a, float(logp), float(r), bool(done), float(v),
                    selector_target=selector_target,
                    selector_soft_target=selector_prob,
                    cfg_target=np.asarray([m_goal_hat, n_goal_hat], dtype=np.float32),
                    req_target=ch_to_idx.get(str(info.get("req", "NOR")), 2),
                    incoming_counts=np.asarray([
                        float(info.get("incoming_gen_SEC", 0.0)),
                        float(info.get("incoming_gen_URG", 0.0)),
                        float(info.get("incoming_gen_NOR", 0.0)),
                    ], dtype=np.float32),
                    reward_system=float(info.get("reward_system", r)),
                    reward_proxy=float(info.get("reward_proxy", 0.0)),
                )
                s = ns
                ep_ret += float(r)
                last_info = dict(info)
                req = str(info.get("req", "NOR"))
                sel = str(info.get("selected_ch", "NOR"))
                if req in req_counts:
                    req_counts[req] += 1
                if sel in sel_counts:
                    sel_counts[sel] += 1
                pref_vec = np.asarray([
                    float(info.get("alpha", 0.0)),
                    float(info.get("beta", 0.0)),
                    float(info.get("gamma", 0.0)),
                ], dtype=np.float64)
                abg_sum += pref_vec
                dom_pref = str(info.get("dominant_pref", req))
                pref_gap = float(info.get("dominant_gap", 0.0))
                if pref_gap <= 0.0:
                    pref_sorted = np.sort(pref_vec)[::-1]
                    pref_gap = float(pref_sorted[0] - pref_sorted[1]) if pref_sorted.size >= 2 else 0.0
                pref_gap_sum += pref_gap
                pref_match = float(dom_pref == sel)
                pref_match_sum += pref_match
                if pref_gap >= 0.08:
                    pref_clear_count += 1.0
                    pref_clear_match_sum += pref_match
                target_ch = str(info.get("selector_target_ch", info.get("oracle_ch", req)))
                target_vec = np.asarray([
                    float(info.get("selector_target_prob_SEC", 1.0 / 3.0)),
                    float(info.get("selector_target_prob_URG", 1.0 / 3.0)),
                    float(info.get("selector_target_prob_NOR", 1.0 / 3.0)),
                ], dtype=np.float64)
                target_vec = np.clip(target_vec, 1e-9, None)
                target_vec = target_vec / float(max(1e-12, np.sum(target_vec)))
                target_sorted = np.sort(target_vec)[::-1]
                target_gap = float(target_sorted[0] - target_sorted[1]) if target_sorted.size >= 2 else 0.0
                target_gap_sum += target_gap
                target_match = float(target_ch == sel)
                target_match_sum += target_match
                if target_gap >= 0.08:
                    target_clear_count += 1.0
                    target_clear_match_sum += target_match
                if target_ch in target_counts:
                    target_counts[target_ch] += 1
                    target_match_counts[target_ch] += int(target_match)
                proposal_m_sum += float(info.get("proposal_m", 0.0))
                proposal_n_sum += float(info.get("proposal_n", 0.0))
                teacher_force_sum += float(selector_forced)
                n_used_sum += np.asarray([float(info.get("n_used_SEC", 0.0)), float(info.get("n_used_URG", 0.0)), float(info.get("n_used_NOR", 0.0))], dtype=np.float64)
                served_sum += np.asarray([float(info.get("served_cnt_SEC", 0.0)), float(info.get("served_cnt_URG", 0.0)), float(info.get("served_cnt_NOR", 0.0))], dtype=np.float64)
                expired_sum += np.asarray([float(info.get("expired_cnt_SEC", 0.0)), float(info.get("expired_cnt_URG", 0.0)), float(info.get("expired_cnt_NOR", 0.0))], dtype=np.float64)
                stale_drop_sum += np.asarray([float(info.get("stale_drop_cnt_SEC", 0.0)), float(info.get("stale_drop_cnt_URG", 0.0)), float(info.get("stale_drop_cnt_NOR", 0.0))], dtype=np.float64)
                overdue_live_sum += np.asarray([float(info.get("overdue_live_cnt_SEC", 0.0)), float(info.get("overdue_live_cnt_URG", 0.0)), float(info.get("overdue_live_cnt_NOR", 0.0))], dtype=np.float64)
                if sel in ("SEC", "URG", "NOR"):
                    sel_idx = {"SEC": 0, "URG": 1, "NOR": 2}[sel]
                    m_sel_sum[sel_idx] += float(info.get("selected_m_exec", info.get("selected_m", 0.0)))
                    n_sel_sum[sel_idx] += float(info.get("selected_n", 0.0))
                    used_sel_sum[sel_idx] += float(info.get("selected_n_used", 0.0))
                    n_goal_sel_sum[sel_idx] += float(info.get("selected_n_goal", 0.0))
                    sel_pressure_sum[sel_idx] += float(info.get("selected_pressure", 0.0))
                steps += 1
                row = {k: info.get(k, "") for k in CSV_FIELDS}
                row.update({
                    "episode": ep,
                    "step": t,
                    "reward": float(r),
                    "episode_return": float(ep_ret),
                    "train_phase": str(train_phase),
                    "selector_forced": int(selector_forced),
                    "teacher_force_prob": float(teacher_force_prob),
                    "rollout_policy_scope": str(rollout_policy_scope),
                    "rollout_force_target_selector": int(bool(rollout_force_target_selector)),
                    "selector_online_guidance_scale": float(selector_online_guidance_scale),
                    "selector_online_semantic_coef_active": float(env.cfg.selector_online_semantic_coef),
                    "selector_online_semantic_max_mix_active": float(env.cfg.selector_online_semantic_max_mix),
                    "takeover_candidate": int(bool(reward_takeover_candidate)),
                    "takeover_pre_active": int(bool(reward_takeover_pre_active)),
                    "takeover_ready": int(bool(reward_takeover_ready)),
                    "takeover_active": int(bool(reward_takeover_active)),
                    "takeover_value_mode": str(takeover_value_mode),
                    "takeover_freeze_selector": int(bool(takeover_freeze_selector)),
                    "takeover_freeze_backbone": int(bool(takeover_freeze_backbone)),
                    "takeover_eval_window_remaining": int(takeover_eval_window_remaining),
                    "takeover_cooldown_eval_remaining": int(takeover_cooldown_eval_remaining),
                    "takeover_balance_gate": float(takeover_balance_gate),
                    "takeover_scene_gate_gate": float(takeover_scene_gate_gate),
                    "takeover_balance_ok": int(bool(takeover_balance_ok)),
                    "takeover_scene_gate_ok": int(bool(takeover_scene_gate_ok)),
                    "takeover_reward_ok": int(bool(takeover_reward_ok)),
                    "takeover_ready_score": int(takeover_ready_score),
                    "takeover_selector_gate_ok": int(bool(takeover_selector_gate_ok)),
                    "takeover_selector_recent_pref": float(takeover_selector_recent_pref),
                    "takeover_selector_recent_clear": float(takeover_selector_recent_clear),
                    "takeover_selector_recent_cov": float(takeover_selector_recent_cov),
                    "takeover_selector_recent_target": float(takeover_selector_recent_target),
                    "takeover_selector_recent_target_clear": float(takeover_selector_recent_target_clear),
                    "takeover_selector_recent_target_cov": float(takeover_selector_recent_target_cov),
                    "takeover_selector_proto_target": float(takeover_selector_proto_target),
                    "takeover_selector_proto_sec": float(takeover_selector_proto_sec),
                    "takeover_joint_elapsed": int(takeover_joint_elapsed),
                    "joint_block_phase": str(joint_block_phase),
                    "joint_block_round": int(joint_block_round),
                    "joint_block_repeat": int(joint_block_repeat),
                    "joint_block_remaining": int(joint_block_remaining),
                    "joint_block_gate_target": float(joint_block_gate_target),
                    "joint_block_gate_pref": float(joint_block_gate_pref),
                    "joint_block_gate_clear": float(joint_block_gate_clear),
                })
                ep_rows.append(row)
                if str(args.round_log) == "compact":
                    print(
                        f"[EP {ep:04d} R {t:02d}] "
                        f"phase={train_phase} "
                        f"tf={int(selector_forced)} "
                        f"reward={float(r):7.3f} "
                        f"ch={str(info.get('selected_ch', 'NOR'))} "
                        f"m={int(info.get('selected_m_exec', info.get('selected_m', 0))):2d} "
                        f"n={int(info.get('selected_n', 0)):3d} "
                        f"used={int(info.get('selected_n_used', 0)):3d} "
                        f"alpha={float(info.get('alpha', 0.0)):.3f} "
                        f"beta={float(info.get('beta', 0.0)):.3f} "
                        f"gamma={float(info.get('gamma', 0.0)):.3f}"
                    )
                if done:
                    break

            selector_bc_coef = 0.0
            pretrain_ep = max(0, int(joint_start_ep))
            warmup_ep = max(1, int(args.selector_warmup_ep))
            if float(args.selector_bc_coef) > 0.0:
                if train_phase == "selector_pretrain":
                    selector_bc_coef = max(float(args.selector_bc_floor), float(args.selector_bc_coef))
                elif train_phase == "config_pretrain":
                    selector_bc_coef = 0.0
                else:
                    if int(args.selector_warmup_ep) > 0:
                        decay_ep = max(0.0, float(ep - pretrain_ep))
                        selector_bc_coef = float(args.selector_bc_coef) * max(0.0, 1.0 - (decay_ep / float(warmup_ep)))
                    else:
                        selector_bc_coef = float(args.selector_bc_coef)
                    bc_floor = float(args.selector_bc_floor)
                    if bool(int(args.prototype_finetune)):
                        joint_total = max(1.0, float(max(1, total_eps - pretrain_ep)))
                        joint_progress = float(max(0, ep - pretrain_ep)) / joint_total
                        late_start = float(np.clip(float(args.prototype_selector_late_start_ratio), 0.0, 0.95))
                        if joint_progress > late_start:
                            late_frac = float(np.clip((joint_progress - late_start) / max(1e-6, 1.0 - late_start), 0.0, 1.0))
                            late_scale = float(1.0 + late_frac * (float(args.prototype_selector_bc_late_scale) - 1.0))
                            selector_bc_coef *= late_scale
                            bc_floor *= late_scale
                    selector_bc_coef = max(bc_floor, selector_bc_coef)
            if reward_takeover_active:
                selector_bc_coef = 0.0
            selector_joint_scale = 1.0
            selector_aux_scale = 1.0
            selector_req_align_scale = 1.0
            selector_pref_guard_scale = 1.0
            selector_urg_overselect_scale = 1.0
            selector_collapse_scale = 1.0
            if train_phase == "joint":
                selector_pref_guard_scale = 1.15
            if bool(int(args.prototype_finetune)) and train_phase == "joint":
                joint_total = max(1.0, float(max(1, total_eps - joint_start_ep)))
                joint_progress = float(max(0, ep - joint_start_ep)) / joint_total
                late_start = float(np.clip(float(args.prototype_selector_late_start_ratio), 0.0, 0.95))
                if joint_progress > late_start:
                    late_frac = float(np.clip((joint_progress - late_start) / max(1e-6, 1.0 - late_start), 0.0, 1.0))
                    selector_joint_scale = float(1.0 + late_frac * (float(args.prototype_selector_joint_late_scale) - 1.0))
                    selector_aux_scale = float(1.0 + late_frac * (float(args.prototype_selector_aux_late_scale) - 1.0))
                    selector_req_align_scale = float(1.0 + late_frac * (float(args.prototype_req_align_late_scale) - 1.0))
            if reward_takeover_active:
                selector_joint_scale = float(args.prototype_takeover_selector_joint_scale)
                selector_aux_scale = float(args.prototype_takeover_selector_aux_scale)
                selector_req_align_scale = float(args.prototype_takeover_selector_req_align_scale)
                selector_pref_guard_scale = float(args.prototype_takeover_selector_pref_guard_scale)
                selector_urg_overselect_scale = float(args.prototype_takeover_selector_urg_scale)
                selector_collapse_scale = float(args.prototype_takeover_selector_collapse_scale)
            elif reward_takeover_pre_active:
                selector_joint_scale = float(args.prototype_pre_takeover_selector_joint_scale)
                selector_aux_scale = float(args.prototype_pre_takeover_selector_aux_scale)
                selector_req_align_scale = float(args.prototype_pre_takeover_selector_req_align_scale)
                selector_pref_guard_scale = float(args.prototype_pre_takeover_selector_pref_guard_scale)
                selector_urg_overselect_scale = float(args.prototype_pre_takeover_selector_urg_scale)
                selector_collapse_scale = float(args.prototype_pre_takeover_selector_collapse_scale)
            if (
                str(train_phase) == "joint"
                and (not reward_takeover_active)
                and (not reward_takeover_pre_active)
                and (not reward_takeover_candidate)
            ):
                if joint_schedule_phase == "base":
                    if bool(int(args.joint_selector_anchor_enable)):
                        if best_selector_state is not None:
                            agent.set_anchor_from_selector_state(best_selector_state)
                        else:
                            agent.set_anchor_from_current()
                        takeover_anchor_kl_coef = float(max(0.0, float(args.joint_selector_anchor_kl_coef)))
                        takeover_anchor_cfg_scale = float(max(0.0, float(args.joint_selector_anchor_cfg_scale)))
                elif joint_schedule_phase in {"cfg_cycle", "config_block"}:
                    update_reward_proxy_scale *= float(np.clip(float(args.joint_cfg_only_proxy_adv_scale), 0.0, 2.0))
                elif joint_schedule_phase in {"selector_maint", "selector_maint_boost", "selector_block"}:
                    selector_bc_coef *= float(max(1.0, float(args.joint_selector_maint_bc_scale)))
                    selector_joint_scale *= float(max(1.0, float(args.joint_selector_maint_joint_scale)))
                    selector_aux_scale *= float(max(1.0, float(args.joint_selector_maint_aux_scale)))
                    selector_req_align_scale *= float(max(1.0, float(args.joint_selector_maint_req_align_scale)))
                    selector_pref_guard_scale *= float(max(1.0, float(args.joint_selector_maint_pref_guard_scale)))
                    update_reward_system_scale *= float(np.clip(float(args.joint_selector_maint_system_adv_scale), 0.0, 2.0))
                    update_reward_proxy_scale *= float(max(0.0, float(args.joint_selector_maint_proxy_adv_scale)))
                    if bool(int(args.joint_selector_anchor_enable)):
                        if best_selector_state is not None:
                            agent.set_anchor_from_selector_state(best_selector_state)
                        else:
                            agent.set_anchor_from_current()
                        takeover_anchor_kl_coef = float(max(0.0, float(args.joint_selector_anchor_kl_coef)))
                        takeover_anchor_cfg_scale = float(max(0.0, float(args.joint_selector_anchor_cfg_scale)))
            current_update_mode = str(train_phase)
            if reward_takeover_active:
                current_update_mode = "takeover"
            elif reward_takeover_pre_active:
                current_update_mode = "takeover_warm"
            elif reward_takeover_candidate:
                current_update_mode = "joint_late"
            elif bool(config_late_hold_active):
                current_update_mode = "config_late_hold"
            elif config_late_stabilize_active:
                current_update_mode = "joint_config_late"
            elif str(train_phase) == "joint" and bool(int(args.joint_block_enable)):
                if str(joint_schedule_phase) == "selector_block":
                    current_update_mode = "selector_block"
                elif str(joint_schedule_phase) == "config_block":
                    current_update_mode = "config_block"
            freeze_selector_update = bool(takeover_freeze_selector)
            freeze_backbone_update = bool(takeover_freeze_backbone)
            selector_grad_scale = 1.0
            if current_update_mode == "joint_late":
                freeze_selector_update = bool(int(args.prototype_joint_late_freeze_selector))
                freeze_backbone_update = bool(int(args.prototype_joint_late_freeze_backbone))
                selector_grad_scale = float(np.clip(float(args.prototype_joint_late_selector_grad_scale), 0.0, 1.0))
            elif current_update_mode == "joint_config_late":
                freeze_selector_update = bool(int(args.config_late_freeze_selector)) and bool(config_late_forced_this_ep)
                selector_grad_scale = (
                    0.0
                    if freeze_selector_update
                    else float(np.clip(float(args.config_late_free_selector_grad_scale), 0.0, 1.0))
                )
            elif current_update_mode == "takeover_warm":
                selector_grad_scale = float(np.clip(float(args.prototype_pre_takeover_selector_grad_scale), 0.0, 1.0))
            elif current_update_mode == "takeover":
                selector_grad_scale = float(np.clip(float(args.prototype_takeover_selector_grad_scale), 0.0, 1.0))
            if (ep + 1) % int(args.update_every_ep) == 0:
                selector_refresh_last = {
                    "selector_refresh_loss": 0.0,
                    "selector_refresh_acc": 0.0,
                    "selector_refresh_steps": 0.0,
                    "selector_refresh_sec_frac": 0.0,
                    "selector_refresh_urg_frac": 0.0,
                    "selector_refresh_nor_frac": 0.0,
                }
                upd = agent.update(
                    buf,
                    selector_bc_coef=selector_bc_coef,
                    update_mode=current_update_mode,
                    selector_joint_scale=selector_joint_scale,
                    selector_aux_scale=selector_aux_scale,
                    selector_req_align_scale=selector_req_align_scale,
                    selector_pref_guard_scale=selector_pref_guard_scale,
                    selector_urg_overselect_scale=selector_urg_overselect_scale,
                    selector_collapse_scale=selector_collapse_scale,
                    selector_anchor_kl_coef=takeover_anchor_kl_coef,
                    selector_anchor_cfg_scale=takeover_anchor_cfg_scale,
                    ent_coef_scale=takeover_ent_scale,
                    lr_scale=takeover_lr_scale,
                    reward_system_scale=update_reward_system_scale,
                    reward_proxy_scale=update_reward_proxy_scale,
                    update_epochs_override=takeover_update_epochs_override,
                    value_mode=takeover_value_mode,
                    freeze_selector=freeze_selector_update,
                    freeze_backbone=freeze_backbone_update,
                    selector_grad_scale=selector_grad_scale,
                    policy_scope=rollout_policy_scope,
                )
                selector_refresh_update_count += 1
                refresh_allowed_modes = {"selector_pretrain", "joint", "selector_block", "config_block", "joint_config_late"}
                if bool(int(args.selector_refresh_allow_hold)):
                    refresh_allowed_modes.add("config_late_hold")
                selector_refresh_stage_allowed = (
                    str(current_update_mode) in refresh_allowed_modes
                    and str(rollout_policy_scope).lower() in {"full", "selector", "selector_only", "sel", "cfg_selector_bc", "cfg_sel_bc"}
                    and not bool(rollout_force_target_selector)
                )
                if bool(int(args.selector_refresh_allow_forced_cfg)):
                    selector_refresh_stage_allowed = True
                if (
                    bool(int(args.selector_refresh_enable))
                    and bool(selector_refresh_stage_allowed)
                    and len(selector_replay_states) >= max(8, int(args.selector_refresh_batch))
                    and (selector_refresh_update_count % max(1, int(args.selector_refresh_every_update)) == 0)
                ):
                    refresh_batch = min(int(args.selector_refresh_batch), len(selector_replay_states))
                    replay_hard = np.asarray(selector_replay_hard, dtype=np.int64)
                    replay_soft = np.stack(selector_replay_soft).astype(np.float32)
                    class_weights = np.asarray([
                        max(0.01, float(args.selector_refresh_sec_sample_weight)),
                        max(0.01, float(args.selector_refresh_urg_sample_weight)),
                        max(0.01, float(args.selector_refresh_nor_sample_weight)),
                    ], dtype=np.float64)
                    safe_hard = np.clip(replay_hard, 0, 2)
                    sample_weights = class_weights[safe_hard]
                    if replay_soft.ndim == 2 and replay_soft.shape[1] >= 2:
                        sorted_soft = np.sort(replay_soft, axis=1)
                        clear_gap = np.clip(sorted_soft[:, -1] - sorted_soft[:, -2], 0.0, 1.0)
                        sample_weights *= (1.0 + max(0.0, float(args.selector_refresh_gap_sample_boost)) * clear_gap)
                    recent_target_share = np.asarray(selector_refresh_target_share_ema, dtype=np.float64)
                    recent_share_sum = float(np.sum(recent_target_share))
                    if np.isfinite(recent_share_sum) and recent_share_sum > 0.0:
                        recent_target_share = recent_target_share / recent_share_sum
                    else:
                        recent_target_share = np.full((3,), 1.0 / 3.0, dtype=np.float64)
                    min_sec_frac = float(np.clip(float(args.selector_refresh_min_sec_frac), 0.0, 0.80))
                    min_nor_frac = float(np.clip(float(args.selector_refresh_min_nor_frac), 0.0, 0.80))
                    max_urg_frac = float(np.clip(float(args.selector_refresh_max_urg_frac), 0.0, 1.0))
                    balance_strength = float(np.clip(float(args.selector_refresh_soft_balance_strength), 0.0, 1.0))
                    balance_weights = np.ones((3,), dtype=np.float64)
                    if recent_target_share[0] < min_sec_frac:
                        sec_deficit = (min_sec_frac - recent_target_share[0]) / float(max(1e-6, min_sec_frac))
                        balance_weights[0] *= (1.0 + balance_strength * sec_deficit)
                    if recent_target_share[2] < min_nor_frac:
                        nor_deficit = (min_nor_frac - recent_target_share[2]) / float(max(1e-6, min_nor_frac))
                        balance_weights[2] *= (1.0 + balance_strength * nor_deficit)
                    if recent_target_share[1] > max_urg_frac:
                        urg_excess = (recent_target_share[1] - max_urg_frac) / float(max(1e-6, 1.0 - max_urg_frac))
                        balance_weights[1] *= max(0.25, 1.0 - balance_strength * urg_excess)
                    sample_weights *= balance_weights[safe_hard]
                    weight_sum = float(np.sum(sample_weights))
                    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
                        sample_probs = None
                    else:
                        sample_probs = sample_weights / weight_sum
                    replace = bool(int(args.selector_refresh_sample_replace)) or len(selector_replay_states) < refresh_batch
                    if bool(int(args.selector_refresh_stratified_enable)):
                        all_indices = np.arange(len(selector_replay_states), dtype=np.int64)
                        chosen_indices: List[int] = []
                        chosen_set = set()

                        def _draw_from_pool(pool: np.ndarray, count: int, *, allow_replace: bool) -> np.ndarray:
                            if int(count) <= 0 or int(pool.size) <= 0:
                                return np.asarray([], dtype=np.int64)
                            pool = np.asarray(pool, dtype=np.int64)
                            probs = None
                            if sample_probs is not None:
                                probs = np.asarray(sample_probs[pool], dtype=np.float64)
                                prob_sum = float(np.sum(probs))
                                probs = probs / prob_sum if np.isfinite(prob_sum) and prob_sum > 0.0 else None
                            draw_replace = bool(allow_replace) or int(pool.size) < int(count)
                            return np.asarray(
                                rng.choice(pool, size=int(count), replace=draw_replace, p=probs),
                                dtype=np.int64,
                            )

                        quota_plan = [
                            (0, int(round(float(refresh_batch) * min_sec_frac))),
                            (2, int(round(float(refresh_batch) * min_nor_frac))),
                        ]
                        for class_idx, quota in quota_plan:
                            if len(chosen_indices) >= refresh_batch:
                                break
                            class_pool = all_indices[safe_hard == int(class_idx)]
                            draw_count = min(max(0, int(quota)), refresh_batch - len(chosen_indices))
                            picked = _draw_from_pool(class_pool, draw_count, allow_replace=replace)
                            chosen_indices.extend(int(x) for x in picked.tolist())
                            if not bool(replace):
                                chosen_set.update(int(x) for x in picked.tolist())

                        remaining = refresh_batch - len(chosen_indices)
                        if remaining > 0:
                            if bool(replace) or not chosen_set:
                                remaining_pool = all_indices
                            else:
                                remaining_pool = np.asarray(
                                    [int(i) for i in all_indices.tolist() if int(i) not in chosen_set],
                                    dtype=np.int64,
                                )
                            picked = _draw_from_pool(remaining_pool, remaining, allow_replace=replace)
                            chosen_indices.extend(int(x) for x in picked.tolist())

                        if len(chosen_indices) < refresh_batch:
                            fallback_count = refresh_batch - len(chosen_indices)
                            picked = _draw_from_pool(all_indices, fallback_count, allow_replace=True)
                            chosen_indices.extend(int(x) for x in picked.tolist())
                        refresh_idx = np.asarray(chosen_indices[:refresh_batch], dtype=np.int64)
                        rng.shuffle(refresh_idx)
                    else:
                        refresh_idx = np.asarray(
                            rng.choice(len(selector_replay_states), size=refresh_batch, replace=replace, p=sample_probs),
                            dtype=np.int64,
                        )
                    refresh_states = np.stack([selector_replay_states[int(i)] for i in refresh_idx]).astype(np.float32)
                    refresh_hard = np.asarray([selector_replay_hard[int(i)] for i in refresh_idx], dtype=np.int64)
                    refresh_soft = np.stack([selector_replay_soft[int(i)] for i in refresh_idx]).astype(np.float32)
                    selector_refresh_last = agent.selector_supervised_update(
                        refresh_states,
                        refresh_hard,
                        refresh_soft,
                        epochs=int(args.selector_refresh_epochs),
                        batch_size=int(args.selector_refresh_batch),
                        lr_scale=float(args.selector_refresh_lr_scale),
                        entropy_coef=float(args.selector_refresh_entropy_coef),
                        update_backbone=bool(int(args.selector_refresh_update_backbone)),
                    )
                    refresh_count = float(max(1, len(refresh_hard)))
                    selector_refresh_last.update({
                        "selector_refresh_sec_frac": float(np.mean(refresh_hard == 0)) if refresh_count > 0 else 0.0,
                        "selector_refresh_urg_frac": float(np.mean(refresh_hard == 1)) if refresh_count > 0 else 0.0,
                        "selector_refresh_nor_frac": float(np.mean(refresh_hard == 2)) if refresh_count > 0 else 0.0,
                    })
                buf.clear()

            eval_info: Dict[str, Any] = {}
            guided_eval_info: Dict[str, Any] = {}
            proto_eval_info: Dict[str, Any] = {}
            if int(args.eval_every_ep) > 0 and (((ep + 1) % int(args.eval_every_ep) == 0) or (ep == total_eps - 1)):
                eval_source_cfg = eval_env_cfg_base if bool(int(args.eval_freeze_reward_scales)) else env_cfg
                eval_info = _run_deterministic_eval(
                    agent=agent,
                    env_cfg=eval_source_cfg,
                    data_mode=data_mode,
                    set_dir=set_dir,
                    outcomes=outcomes,
                    seed=eval_seed,
                    scene_count=int(args.eval_scene_count),
                    scene_weight_map=eval_scene_weight_map,
                    prototype_finetune=bool(int(args.prototype_finetune)),
                    prototype_chain_backend=str(args.prototype_chain_backend),
                    prototype_chain_rpc_endpoint=str(args.prototype_chain_rpc_endpoint),
                    prototype_chain_id=str(args.prototype_chain_id),
                    prototype_chain_rpc_timeout_s=float(args.prototype_chain_rpc_timeout_s),
                    prototype_chain_rpc_strict=bool(int(args.prototype_chain_rpc_strict)),
                    prototype_chain_execution_mode=str(args.prototype_chain_execution_mode),
                    prototype_chain_reset_policy=str(args.prototype_chain_reset_policy),
                    prototype_chain_run_id=str(args.prototype_chain_run_id),
                    prototype_chain_rpc_method_snapshot=str(args.prototype_chain_rpc_method_snapshot),
                    prototype_chain_rpc_method_select=str(args.prototype_chain_rpc_method_select),
                    prototype_chain_rpc_method_round=str(args.prototype_chain_rpc_method_round),
                    prototype_chain_rpc_method_ingest=str(args.prototype_chain_rpc_method_ingest),
                    prototype_chain_rpc_method_reset=str(args.prototype_chain_rpc_method_reset),
                    prototype_chain_shadow_consensus_rpc=bool(int(args.prototype_chain_shadow_consensus_rpc)),
                    prototype_local_base_latency_ms=float(args.prototype_local_base_latency_ms),
                    prototype_local_latency_jitter_ms=float(args.prototype_local_latency_jitter_ms),
                    prototype_local_node_failure_prob=float(args.prototype_local_node_failure_prob),
                    prototype_local_confirmation_delay_rounds=int(args.prototype_local_confirmation_delay_rounds),
                    prototype_local_snapshot_lag_rounds=int(args.prototype_local_snapshot_lag_rounds),
                    prototype_local_recruitment_window=float(args.prototype_local_recruitment_window),
                    disable_online_guidance=bool(int(args.eval_disable_online_guidance)),
                    split_role="validation",
                )
                eval_score = _eval_score(eval_info, args)
                eval_info["eval_score"] = float(eval_score)
                eval_info["eval_weighted_score"] = float(_weighted_eval_score(eval_info, args))
                if bool(int(args.guided_eval_enable)) and bool(int(args.eval_disable_online_guidance)):
                    guided_raw = _run_deterministic_eval(
                        agent=agent,
                        env_cfg=eval_source_cfg,
                        data_mode=data_mode,
                        set_dir=set_dir,
                        outcomes=outcomes,
                        seed=eval_seed,
                        scene_count=int(args.eval_scene_count),
                        scene_weight_map=eval_scene_weight_map,
                        prototype_finetune=bool(int(args.prototype_finetune)),
                        prototype_chain_backend=str(args.prototype_chain_backend),
                        prototype_chain_rpc_endpoint=str(args.prototype_chain_rpc_endpoint),
                        prototype_chain_id=str(args.prototype_chain_id),
                        prototype_chain_rpc_timeout_s=float(args.prototype_chain_rpc_timeout_s),
                        prototype_chain_rpc_strict=bool(int(args.prototype_chain_rpc_strict)),
                        prototype_chain_execution_mode=str(args.prototype_chain_execution_mode),
                        prototype_chain_reset_policy=str(args.prototype_chain_reset_policy),
                        prototype_chain_run_id=str(args.prototype_chain_run_id),
                        prototype_chain_rpc_method_snapshot=str(args.prototype_chain_rpc_method_snapshot),
                        prototype_chain_rpc_method_select=str(args.prototype_chain_rpc_method_select),
                        prototype_chain_rpc_method_round=str(args.prototype_chain_rpc_method_round),
                        prototype_chain_rpc_method_ingest=str(args.prototype_chain_rpc_method_ingest),
                        prototype_chain_rpc_method_reset=str(args.prototype_chain_rpc_method_reset),
                        prototype_chain_shadow_consensus_rpc=bool(int(args.prototype_chain_shadow_consensus_rpc)),
                        prototype_local_base_latency_ms=float(args.prototype_local_base_latency_ms),
                        prototype_local_latency_jitter_ms=float(args.prototype_local_latency_jitter_ms),
                        prototype_local_node_failure_prob=float(args.prototype_local_node_failure_prob),
                        prototype_local_confirmation_delay_rounds=int(args.prototype_local_confirmation_delay_rounds),
                        prototype_local_snapshot_lag_rounds=int(args.prototype_local_snapshot_lag_rounds),
                        prototype_local_recruitment_window=float(args.prototype_local_recruitment_window),
                        disable_online_guidance=False,
                        split_role="validation",
                    )
                    guided_raw["eval_score"] = float(_eval_score(guided_raw, args))
                    guided_raw["eval_weighted_score"] = float(_weighted_eval_score(guided_raw, args))
                    guided_eval_info = _prefix_eval_info(guided_raw, "guided")
                if eval_score > best_eval_score:
                    best_eval_score = float(eval_score)
                    agent.save(str(best_model_path))
                    print(f"[SAVE] best model -> {best_model_path} score={best_eval_score:.4f}")
                eval_match = float(eval_info.get("eval_match_rate", 0.0))
                if eval_match > best_eval_match:
                    best_eval_match = float(eval_match)
                    agent.save(str(best_match_model_path))
                    print(f"[SAVE] best-match model -> {best_match_model_path} match={best_eval_match:.4f}")
                eval_macro = float(eval_info.get("eval_macro_match_rate", 0.0))
                if eval_macro > best_eval_macro:
                    best_eval_macro = float(eval_macro)
                    agent.save(str(best_macro_model_path))
                    print(f"[SAVE] best-macro model -> {best_macro_model_path} macro={best_eval_macro:.4f}")
                eval_return = float(eval_info.get("eval_return", 0.0))
                if eval_return > best_eval_return:
                    best_eval_return = float(eval_return)
                    agent.save(str(best_return_model_path))
                    print(f"[SAVE] best-return model -> {best_return_model_path} return={best_eval_return:.4f}")
            takeover_eval_every_ep = max(1, int(args.prototype_takeover_eval_every_ep))
            proto_eval_due = False
            if bool(int(args.prototype_finetune)) and int(args.prototype_eval_every_ep) > 0:
                proto_eval_due = (((ep + 1) % int(args.prototype_eval_every_ep) == 0) or (ep == total_eps - 1))
                if reward_takeover_active or reward_takeover_candidate or int(takeover_cooldown_eval_remaining) > 0:
                    proto_eval_due = proto_eval_due or (((ep + 1) % takeover_eval_every_ep) == 0)
            if bool(int(args.prototype_finetune)) and proto_eval_due:
                proto_eval_source_cfg = eval_env_cfg_base if bool(int(args.eval_freeze_reward_scales)) else env_cfg
                proto_eval_info = _run_prototype_eval(
                    agent=agent,
                    env_cfg=proto_eval_source_cfg,
                    data_mode=data_mode,
                    set_dir=set_dir,
                    outcomes=outcomes,
                    seed=eval_seed + 901,
                    scene_count=int(args.prototype_eval_scene_count),
                    rounds=int(args.prototype_eval_rounds),
                    prototype_chain_backend=str(args.prototype_chain_backend),
                    prototype_chain_rpc_endpoint=str(args.prototype_chain_rpc_endpoint),
                    prototype_chain_id=str(args.prototype_chain_id),
                    prototype_chain_rpc_timeout_s=float(args.prototype_chain_rpc_timeout_s),
                    prototype_chain_rpc_strict=bool(int(args.prototype_chain_rpc_strict)),
                    prototype_chain_execution_mode=str(args.prototype_chain_execution_mode),
                    prototype_chain_reset_policy=str(args.prototype_chain_reset_policy),
                    prototype_chain_run_id=str(args.prototype_chain_run_id),
                    prototype_chain_rpc_method_snapshot=str(args.prototype_chain_rpc_method_snapshot),
                    prototype_chain_rpc_method_select=str(args.prototype_chain_rpc_method_select),
                    prototype_chain_rpc_method_round=str(args.prototype_chain_rpc_method_round),
                    prototype_chain_rpc_method_ingest=str(args.prototype_chain_rpc_method_ingest),
                    prototype_chain_rpc_method_reset=str(args.prototype_chain_rpc_method_reset),
                    prototype_chain_shadow_consensus_rpc=bool(int(args.prototype_chain_shadow_consensus_rpc)),
                    prototype_local_base_latency_ms=float(args.prototype_local_base_latency_ms),
                    prototype_local_latency_jitter_ms=float(args.prototype_local_latency_jitter_ms),
                    prototype_local_node_failure_prob=float(args.prototype_local_node_failure_prob),
                    prototype_local_confirmation_delay_rounds=int(args.prototype_local_confirmation_delay_rounds),
                    prototype_local_snapshot_lag_rounds=int(args.prototype_local_snapshot_lag_rounds),
                    prototype_local_recruitment_window=float(args.prototype_local_recruitment_window),
                    disable_online_guidance=bool(int(args.eval_disable_online_guidance)),
                )
                proto_eval_info["proto_eval_split_role"] = "validation"
                proto_eval_info["proto_eval_score_version"] = PROTO_SCORE_VERSION
                collapse_penalty = max(0.0, float(proto_eval_info.get("proto_eval_max_selected_share", 0.0)) - 0.55)
                low_target_penalty = float(proto_eval_info.get("proto_eval_low_target_penalty", 0.0))
                req_alignment_gap = float(proto_eval_info.get("proto_eval_req_alignment_gap", 0.0))
                urg_overselect = max(0.0, float(proto_eval_info.get("proto_eval_sel_urg_share", 0.0)) - float(proto_eval_info.get("proto_eval_req_urg_share", 0.0)) - 0.05)
                sec_target_rate = float(proto_eval_info.get("proto_eval_target_sec_match_rate", 0.0))
                urg_target_rate = float(proto_eval_info.get("proto_eval_target_urg_match_rate", 0.0))
                nor_target_rate = float(proto_eval_info.get("proto_eval_target_nor_match_rate", 0.0))
                sec_sel_share = float(proto_eval_info.get("proto_eval_sel_sec_share", 0.0))
                urg_sel_share = float(proto_eval_info.get("proto_eval_sel_urg_share", 0.0))
                nor_sel_share = float(proto_eval_info.get("proto_eval_sel_nor_share", 0.0))
                scene_gate_penalty = float(proto_eval_info.get("proto_eval_scene_gate_penalty", 0.0))
                backlog_delta_reward = float(proto_eval_info.get("proto_eval_backlog_delta_reward", 0.0))
                overdue_delta_reward = float(proto_eval_info.get("proto_eval_overdue_delta_reward", 0.0))
                wait_delta_reward = float(proto_eval_info.get("proto_eval_wait_delta_reward", 0.0))
                reward_mean_proto = float(proto_eval_info.get("proto_eval_reward_mean", 0.0))
                reward_system_mean_proto = float(proto_eval_info.get("proto_eval_reward_system_mean", 0.0))
                reward_proxy_mean_proto = float(proto_eval_info.get("proto_eval_reward_proxy_mean", 0.0))
                commit_rate_proto = float(proto_eval_info.get("proto_eval_commit_rate", 0.0))
                balance_proto = float(proto_eval_info.get("proto_eval_selection_balance", 0.0))
                balanced_gate_penalty = (
                    max(0.0, float(args.prototype_balanced_target_floor) - sec_target_rate)
                    + max(0.0, float(args.prototype_balanced_target_floor) - urg_target_rate)
                    + max(0.0, float(args.prototype_balanced_target_floor) - nor_target_rate)
                    + 0.75 * max(0.0, float(args.prototype_balanced_share_floor) - sec_sel_share)
                    + 0.75 * max(0.0, float(args.prototype_balanced_share_floor) - urg_sel_share)
                    + 0.75 * max(0.0, float(args.prototype_balanced_share_floor) - nor_sel_share)
                )
                reward_balance_shortfall = max(0.0, 0.24 - balance_proto)
                sec_req_share = float(proto_eval_info.get("proto_eval_req_sec_share", 0.0))
                urg_req_share = float(proto_eval_info.get("proto_eval_req_urg_share", 0.0))
                nor_req_share = float(proto_eval_info.get("proto_eval_req_nor_share", 0.0))
                sec_target_rate = float(proto_eval_info.get("proto_eval_target_sec_match_rate", 0.0))
                urg_target_rate = float(proto_eval_info.get("proto_eval_target_urg_match_rate", 0.0))
                nor_target_rate = float(proto_eval_info.get("proto_eval_target_nor_match_rate", 0.0))
                req_alignment_gap = float(proto_eval_info.get("proto_eval_req_alignment_gap", 0.0))
                sec_need_gate = float(np.clip((sec_req_share - 0.10) / 0.20, 0.0, 1.0))
                urg_need_gate = float(np.clip((urg_req_share - 0.10) / 0.20, 0.0, 1.0))
                nor_need_gate = float(np.clip((nor_req_share - 0.12) / 0.25, 0.0, 1.0))
                class_target_floor = float(np.clip(float(args.prototype_class_target_floor), 0.0, 1.0))
                sec_target_floor = float(np.clip(float(args.prototype_sec_target_floor), 0.0, 1.0))
                sec_target_shortfall = max(0.0, sec_target_floor - sec_target_rate)
                sec_target_penalty = float(max(0.0, float(args.prototype_sec_target_weight))) * float(sec_target_shortfall)
                class_target_rates = np.asarray([sec_target_rate, urg_target_rate, nor_target_rate], dtype=np.float64)
                min_target_rate_now = float(np.min(class_target_rates))
                macro_target_rate_now = float(np.mean(class_target_rates))
                structural_underselect_penalty = (
                    sec_need_gate * max(0.0, class_target_floor - sec_target_rate)
                    + urg_need_gate * max(0.0, class_target_floor - urg_target_rate)
                    + nor_need_gate * max(0.0, class_target_floor - nor_target_rate)
                )
                req_gap_penalty = max(0.0, req_alignment_gap - 0.30)
                proto_reward_score = (
                    2.45 * reward_mean_proto
                    + 0.45 * reward_system_mean_proto
                    + 0.55 * reward_proxy_mean_proto
                    + 0.55 * commit_rate_proto
                    + 0.90 * backlog_delta_reward
                    + 1.15 * overdue_delta_reward
                    + 0.75 * wait_delta_reward
                    + 0.30 * float(proto_eval_info.get("proto_eval_budget_utilization", 0.0))
                    + 0.70 * sec_need_gate * sec_target_rate
                    + 0.70 * urg_need_gate * urg_target_rate
                    + 0.70 * nor_need_gate * nor_target_rate
                    - 1.80 * float(collapse_penalty)
                    - 1.30 * float(low_target_penalty)
                    - 1.80 * float(urg_overselect)
                    - 1.80 * float(scene_gate_penalty)
                    - 2.00 * float(reward_balance_shortfall)
                    - 1.40 * float(structural_underselect_penalty)
                    - 2.00 * float(sec_target_penalty)
                    - 0.90 * float(req_gap_penalty)
                )
                proto_balanced_score = (
                    0.80 * reward_mean_proto
                    + 0.25 * reward_system_mean_proto
                    + 0.45 * commit_rate_proto
                    + 10.0 * balance_proto
                    + 8.0 * float(proto_eval_info.get("proto_eval_min_target_match_rate", 0.0))
                    + 5.0 * sec_target_rate
                    + 5.0 * urg_target_rate
                    + 5.0 * nor_target_rate
                    + 4.0 * backlog_delta_reward
                    + 6.0 * overdue_delta_reward
                    + 3.0 * wait_delta_reward
                    + 3.5 * sec_need_gate * sec_target_rate
                    + 3.5 * urg_need_gate * urg_target_rate
                    + 3.5 * nor_need_gate * nor_target_rate
                    - float(args.prototype_best_collapse_penalty_weight) * float(collapse_penalty)
                    - float(args.prototype_best_low_target_penalty_weight) * float(low_target_penalty)
                    - float(args.prototype_best_urg_overselect_weight) * float(urg_overselect)
                    - 1.50 * float(args.prototype_balanced_gate_weight) * float(balanced_gate_penalty)
                    - 18.0 * float(scene_gate_penalty)
                    - 10.0 * float(structural_underselect_penalty)
                    - 3.00 * float(sec_target_penalty)
                    - 6.0 * float(req_gap_penalty)
                )
                proto_eval_info["proto_eval_sec_target_shortfall"] = float(sec_target_shortfall)
                proto_eval_info["proto_eval_reward_score"] = float(proto_reward_score)
                proto_eval_info["proto_eval_balanced_score"] = float(proto_balanced_score)
                proto_eval_info["proto_eval_balanced_gate_penalty"] = float(balanced_gate_penalty)
                proto_eval_info["proto_eval_scene_gate_penalty"] = float(scene_gate_penalty)
                proto_eval_info["proto_eval_score"] = float(proto_balanced_score)
                if reward_takeover_active:
                    takeover_eval_count += 1
                best_proto_balance_seen = max(
                    float(best_proto_balance_seen),
                    float(proto_eval_info.get("proto_eval_selection_balance", 0.0)),
                )
                best_proto_scene_gate_seen = min(
                    float(best_proto_scene_gate_seen),
                    float(scene_gate_penalty),
                )
                reward_score_margin = float(args.prototype_takeover_score_delta)
                prev_best_proto_reward_score = float(best_proto_reward_score)
                prev_best_proto_score = float(best_proto_score)
                prev_best_reward_mean_seen = float(best_proto_reward_mean_seen)
                reward_mean_margin = 0.05
                reward_balance_floor = max(0.12, float(best_proto_balance_seen) - 0.10)
                reward_stability_ok = bool(
                    balance_proto >= reward_balance_floor
                    and urg_overselect <= 0.45
                    and scene_gate_penalty <= 0.70
                    and structural_underselect_penalty <= 0.28
                    and req_alignment_gap <= 0.50
                )
                reward_primary_improved = reward_mean_proto > prev_best_reward_mean_seen
                reward_primary_close = reward_mean_proto >= (prev_best_reward_mean_seen - reward_mean_margin)
                config_anchor_score = float(
                    proto_balanced_score
                    + 12.0 * min_target_rate_now
                    + 4.0 * macro_target_rate_now
                    - 4.0 * structural_underselect_penalty
                    - 1.5 * sec_target_penalty
                )
                config_anchor_ok = bool(
                    scene_gate_penalty <= 0.95
                    and structural_underselect_penalty <= 0.35
                    and req_alignment_gap <= 0.60
                    and min_target_rate_now >= max(0.12, 0.55 * class_target_floor)
                )
                if config_anchor_ok and config_anchor_score > best_config_score:
                    best_config_score = float(config_anchor_score)
                    best_config_state = agent.export_model_state()
                    agent.set_anchor_from_current()
                    takeover_anchor_initialized = True
                    agent.save(str(best_config_model_path))
                    print(f"[SAVE] best-config model -> {best_config_model_path} config_score={best_config_score:.4f}")
                if reward_primary_improved or (
                    reward_primary_close and reward_stability_ok and proto_reward_score > best_proto_reward_score
                ):
                    anchor_refresh = (
                        (not takeover_anchor_initialized)
                        or (proto_reward_score >= (best_proto_reward_score + float(args.prototype_takeover_anchor_refresh_delta)))
                    )
                    best_proto_reward_mean_seen = max(float(best_proto_reward_mean_seen), float(reward_mean_proto))
                    best_proto_reward_score = float(proto_reward_score)
                    takeover_bad_eval_count = 0
                    agent.save(str(best_proto_reward_model_path))
                    if anchor_refresh:
                        agent.set_anchor_from_current()
                        takeover_anchor_initialized = True
                    print(f"[SAVE] best-proto-reward model -> {best_proto_reward_model_path} proto_reward_score={best_proto_reward_score:.4f}")
                config_late_restored_this_eval = False
                if bool(int(args.config_late_stabilize_enable)) and str(train_phase) == "joint":
                    config_late_enabled_now = False
                    config_joint_elapsed_eval = max(0, int(ep - joint_start_ep))
                    reward_floor = float(best_proto_reward_mean_seen) - float(max(0.0, float(args.config_late_reward_margin)))
                    prev_best_system_mean = float(best_proto_system_mean_seen)
                    reward_late_drop = bool(
                        np.isfinite(float(best_proto_reward_mean_seen))
                        and reward_mean_proto < float(reward_floor)
                    )
                    prev_best_min_target = float(best_proto_min_target_seen)
                    prev_best_class_targets = np.asarray(best_proto_class_target_seen, dtype=np.float64)
                    class_drop_margin = float(max(0.0, float(args.prototype_class_target_drop_margin)))
                    class_floor_drop = bool(
                        np.isfinite(prev_best_min_target)
                        and prev_best_min_target >= class_target_floor
                        and min_target_rate_now < class_target_floor
                    )
                    finite_class_best = np.isfinite(prev_best_class_targets)
                    class_regression_drop = bool(np.any(
                        (np.isfinite(prev_best_min_target) and prev_best_min_target >= class_target_floor)
                        & finite_class_best
                        & (prev_best_class_targets >= class_target_floor)
                        & (class_target_rates < (prev_best_class_targets - class_drop_margin))
                    ))
                    min_regression_drop = bool(
                        np.isfinite(prev_best_min_target)
                        and prev_best_min_target >= class_target_floor
                        and min_target_rate_now < (prev_best_min_target - class_drop_margin)
                    )
                    system_late_drop = bool(
                        np.isfinite(prev_best_system_mean)
                        and min_target_rate_now >= class_target_floor
                        and reward_system_mean_proto < (
                            prev_best_system_mean - float(max(0.0, float(args.config_late_system_drop_margin)))
                        )
                    )
                    system_repair_drop = bool(
                        system_late_drop
                        or (
                            reward_late_drop
                            and min_target_rate_now >= class_target_floor
                            and not class_floor_drop
                        )
                    )
                    config_late_drop = bool(
                        reward_late_drop
                        or class_floor_drop
                        or class_regression_drop
                        or min_regression_drop
                        or system_late_drop
                    )
                    class_targets_stable = bool(
                        not class_floor_drop
                        and not class_regression_drop
                        and not min_regression_drop
                    )
                    if (reward_primary_improved or reward_mean_proto >= float(reward_floor)) and class_targets_stable:
                        config_late_bad_eval_count = 0
                    elif config_late_drop and int(config_joint_elapsed_eval) >= int(max(0, int(args.config_late_min_joint_ep))):
                        config_late_bad_eval_count += 1
                    if class_floor_drop or min_target_rate_now < class_target_floor:
                        config_late_active_mode = "class_guard"
                    elif system_repair_drop:
                        config_late_active_mode = "system_repair"
                    elif class_regression_drop or min_regression_drop:
                        config_late_active_mode = "class_guard"
                    if (
                        (not config_late_stabilize_unlocked)
                        and (not bool(config_late_hold_active))
                        and best_config_state is not None
                        and int(config_late_bad_eval_count) >= int(max(1, int(args.config_late_patience)))
                    ):
                        config_late_stabilize_unlocked = True
                        config_late_enabled_now = True
                        config_late_eval_remaining = max(1, int(args.config_late_eval_window))
                        if bool(int(args.config_late_restore_best_on_enable)) and best_config_state is not None:
                            agent.net.load_state_dict(best_config_state, strict=True)
                            agent.set_anchor_from_model_state(best_config_state)
                            config_late_restored_this_eval = True
                        config_late_reasons = []
                        if reward_late_drop:
                            config_late_reasons.append("reward")
                        if class_floor_drop:
                            config_late_reasons.append("class_floor")
                        if class_regression_drop or min_regression_drop:
                            config_late_reasons.append("class_regress")
                        if system_late_drop:
                            config_late_reasons.append("system")
                        print(
                            "[CONFIG-LATE] enabled by proto regression "
                            f"reward_mean={reward_mean_proto:.4f} floor={reward_floor:.4f} "
                            f"system={reward_system_mean_proto:.4f} system_best={prev_best_system_mean:.4f} "
                            f"min_target={min_target_rate_now:.4f} class=({sec_target_rate:.4f},{urg_target_rate:.4f},{nor_target_rate:.4f}) "
                            f"mode={config_late_active_mode} "
                            f"reason={'+'.join(config_late_reasons) if config_late_reasons else 'unknown'} "
                            f"bad_count={int(config_late_bad_eval_count)} "
                            f"eval_window={int(config_late_eval_remaining)} "
                            f"restored_best={int(bool(int(args.config_late_restore_best_on_enable)))}"
                        )
                    elif config_late_stabilize_unlocked and config_late_drop:
                        print(
                            "[CONFIG-LATE] mode update "
                            f"mode={config_late_active_mode} "
                            f"reward_mean={reward_mean_proto:.4f} system={reward_system_mean_proto:.4f} "
                            f"min_target={min_target_rate_now:.4f}"
                        )
                    if config_late_stabilize_unlocked and (not config_late_enabled_now):
                        config_late_eval_remaining = max(0, int(config_late_eval_remaining) - 1)
                        score_late_drop = bool(
                            np.isfinite(prev_best_proto_score)
                            and proto_balanced_score < (
                                prev_best_proto_score - float(max(0.0, float(args.config_late_score_drop_margin)))
                            )
                        )
                        recovery_unhealthy = bool(config_late_drop or score_late_drop)
                        if int(config_late_eval_remaining) <= 0:
                            if recovery_unhealthy and bool(int(args.config_late_hold_after_regress)):
                                if best_config_state is not None:
                                    agent.net.load_state_dict(best_config_state, strict=True)
                                    agent.set_anchor_from_model_state(best_config_state)
                                    config_late_restored_this_eval = True
                                    if bool(int(args.config_late_soft_lock_after_hold)):
                                        config_late_soft_lock = True
                                        config_late_soft_lock_reason = "bounded_recovery_hold_with_best_config"
                                config_late_stabilize_unlocked = False
                                hold_max_ep = int(max(0, int(args.config_late_hold_max_ep)))
                                config_late_hold_active = bool(hold_max_ep > 0)
                                config_late_hold_until_ep = int(ep) + int(hold_max_ep) if bool(config_late_hold_active) else -1
                                config_late_bad_eval_count = 0
                                print(
                                    "[CONFIG-LATE] hold after bounded recovery regression "
                                    f"reward_mean={reward_mean_proto:.4f} floor={reward_floor:.4f} "
                                    f"system={reward_system_mean_proto:.4f} system_best={prev_best_system_mean:.4f} "
                                    f"proto_score={proto_balanced_score:.4f} best_score={prev_best_proto_score:.4f} "
                                    f"min_target={min_target_rate_now:.4f} "
                                    f"score_drop={int(score_late_drop)} config_drop={int(config_late_drop)} "
                                    f"hold_ep={int(hold_max_ep)} "
                                    f"soft_lock={int(bool(config_late_soft_lock))}"
                                )
                            else:
                                config_late_stabilize_unlocked = False
                                config_late_bad_eval_count = 0
                                if (not recovery_unhealthy) and bool(int(args.config_late_soft_lock_after_success)):
                                    config_late_soft_lock = True
                                    config_late_soft_lock_reason = "bounded_recovery_healthy"
                                print(
                                    "[CONFIG-LATE] bounded recovery finished "
                                    f"reward_mean={reward_mean_proto:.4f} system={reward_system_mean_proto:.4f} "
                                    f"proto_score={proto_balanced_score:.4f} min_target={min_target_rate_now:.4f} "
                                    f"healthy={int(not recovery_unhealthy)} "
                                    f"soft_lock={int(bool(config_late_soft_lock))}"
                                )
                best_proto_system_mean_seen = max(float(best_proto_system_mean_seen), float(reward_system_mean_proto))
                best_proto_min_target_seen = max(float(best_proto_min_target_seen), float(min_target_rate_now))
                best_proto_class_target_seen = np.maximum(
                    np.asarray(best_proto_class_target_seen, dtype=np.float64),
                    class_target_rates,
                )
                if (not config_late_restored_this_eval) and proto_balanced_score > best_proto_balanced_score:
                    best_proto_balanced_score = float(proto_balanced_score)
                    agent.save(str(best_proto_balanced_model_path))
                    print(f"[SAVE] best-proto-balanced model -> {best_proto_balanced_model_path} proto_balanced_score={best_proto_balanced_score:.4f}")
                if (not config_late_restored_this_eval) and proto_balanced_score > best_proto_score:
                    best_proto_score = float(proto_balanced_score)
                    agent.save(str(best_proto_model_path))
                    print(f"[SAVE] best-proto model -> {best_proto_model_path} proto_score={best_proto_score:.4f}")
                if reward_takeover_active and np.isfinite(prev_best_proto_reward_score):
                    if proto_reward_score < (prev_best_proto_reward_score - reward_score_margin):
                        takeover_bad_eval_count += 1
                    else:
                        takeover_bad_eval_count = 0
                    min_eval_before_stop = max(1, int(args.prototype_takeover_min_eval_before_stop))
                    if (
                        takeover_eval_count >= min_eval_before_stop
                        and takeover_bad_eval_count >= max(1, int(args.prototype_takeover_patience))
                    ):
                        if bool(int(args.prototype_takeover_restore_on_regress)) and best_proto_reward_model_path.exists():
                            agent.load(str(best_proto_reward_model_path), strict=True, allow_partial=False)
                            agent.set_anchor_from_current()
                            agent.activate_takeover_value(reset_from_base=True)
                            takeover_anchor_initialized = True
                            stop_reason = (
                                f"reward-takeover rollback: proto_reward_score={proto_reward_score:.4f} "
                                f"best={best_proto_reward_score:.4f} bad_count={takeover_bad_eval_count}"
                            )
                            print(f"[ROLLBACK] {stop_reason}")
                            stop_training_early = True
                        takeover_eval_window_remaining = 0
                        takeover_cooldown_eval_remaining = max(1, int(args.prototype_takeover_cooldown_eval_window))
                        takeover_bad_eval_count = 0
                if reward_takeover_active:
                    takeover_eval_window_remaining = max(0, int(takeover_eval_window_remaining) - 1)
                    if int(takeover_eval_window_remaining) <= 0:
                        takeover_cooldown_eval_remaining = max(
                            int(takeover_cooldown_eval_remaining),
                            max(1, int(args.prototype_takeover_cooldown_eval_window)),
                        )
                elif int(takeover_cooldown_eval_remaining) > 0:
                    takeover_cooldown_eval_remaining = max(0, int(takeover_cooldown_eval_remaining) - 1)
                freeze_scene_schedule = bool(int(args.prototype_takeover_freeze_scene_schedule)) and (
                    reward_takeover_active
                    or reward_takeover_candidate
                    or int(takeover_cooldown_eval_remaining) > 0
                )
                if bool(int(args.prototype_scene_adapt_enable)) and (not freeze_scene_schedule):
                    scene_adapt_gain = float(args.prototype_scene_adapt_gain)
                    scene_schedule_ema = float(args.prototype_scene_schedule_ema)
                    if (
                        str(train_phase) == "joint"
                        and bool(int(args.prototype_joint_cfg_selector_bc_enable))
                        and joint_start_ep < total_eps
                    ):
                        joint_total = max(1.0, float(max(1, total_eps - joint_start_ep)))
                        joint_progress = float(max(0, ep - joint_start_ep)) / joint_total
                        if joint_progress >= float(np.clip(float(args.prototype_joint_cfg_selector_bc_start_ratio), 0.0, 0.99)):
                            scene_adapt_gain *= float(np.clip(float(args.prototype_scene_adapt_late_gain_scale), 0.0, 1.0))
                            scene_schedule_ema *= float(np.clip(float(args.prototype_scene_schedule_late_ema_scale), 0.0, 1.0))
                    adapted_weights, adapted_real_prob = _adapt_prototype_scene_schedule(
                        base_joint_scene_weights,
                        proto_eval_info,
                        base_real_prob=float(args.prototype_real_prob_stage2),
                        gain=float(scene_adapt_gain),
                        target_floor=float(args.prototype_scene_target_floor),
                        real_floor=float(args.prototype_scene_real_floor),
                    )
                    ema = float(np.clip(float(scene_schedule_ema), 0.0, 1.0))
                    joint_scene_weights = {
                        scene_name: float(
                            (1.0 - ema) * float(joint_scene_weights.get(scene_name, base_joint_scene_weights.get(scene_name, 1.0)))
                            + ema * float(adapted_weights.get(scene_name, base_joint_scene_weights.get(scene_name, 1.0)))
                        )
                        for scene_name in base_joint_scene_weights.keys()
                    }
                    real_prob_stage2 = float((1.0 - ema) * float(real_prob_stage2) + ema * float(adapted_real_prob))
                last_proto_eval_info = dict(proto_eval_info)

            abg_mean = abg_sum / max(1, steps)
            req_majority = max(req_counts, key=req_counts.get)
            sel_majority = max(sel_counts, key=sel_counts.get)
            proposal_m_mean = proposal_m_sum / max(1, steps)
            proposal_n_mean = proposal_n_sum / max(1, steps)
            teacher_force_mean = teacher_force_sum / max(1, steps)
            reward_mean = ep_ret / max(1, steps)
            pref_match_rate = pref_match_sum / max(1, steps)
            pref_clear_match_rate = pref_clear_match_sum / max(1.0, pref_clear_count)
            pref_clear_coverage = pref_clear_count / max(1, steps)
            pref_gap_mean = pref_gap_sum / max(1, steps)
            target_match_rate = target_match_sum / max(1, steps)
            target_clear_match_rate = target_clear_match_sum / max(1.0, target_clear_count)
            target_clear_coverage = target_clear_count / max(1, steps)
            target_gap_mean = target_gap_sum / max(1, steps)
            target_sec_match_rate = target_match_counts["SEC"] / max(1, target_counts["SEC"])
            target_urg_match_rate = target_match_counts["URG"] / max(1, target_counts["URG"])
            target_nor_match_rate = target_match_counts["NOR"] / max(1, target_counts["NOR"])
            stale_drop_mean = stale_drop_sum / max(1, steps)
            overdue_live_mean = overdue_live_sum / max(1, steps)
            sel_den = np.asarray([max(1, sel_counts["SEC"]), max(1, sel_counts["URG"]), max(1, sel_counts["NOR"])], dtype=np.float64)
            m_sel_mean = m_sel_sum / sel_den
            n_sel_mean = n_sel_sum / sel_den
            used_sel_mean = used_sel_sum / sel_den
            n_goal_sel_mean = n_goal_sel_sum / sel_den
            sel_pressure_mean = sel_pressure_sum / sel_den
            major_idx = {"SEC": 0, "URG": 1, "NOR": 2}[sel_majority]
            upd_loss = "" if upd is None else float(upd.get("loss", 0.0))
            upd_pi = "" if upd is None else float(upd.get("loss_pi", 0.0))
            upd_vf = "" if upd is None else float(upd.get("loss_vf", 0.0))
            upd_ent = "" if upd is None else float(upd.get("entropy", 0.0))
            upd_sel = "" if upd is None else float(upd.get("loss_sel", 0.0))
            upd_sel_aux = "" if upd is None else float(upd.get("loss_sel_aux", 0.0))
            upd_req_align = "" if upd is None else float(upd.get("loss_req_align", 0.0))
            upd_sel_pref_guard = "" if upd is None else float(upd.get("loss_sel_pref_guard", 0.0))
            upd_sel_urg_overselect = "" if upd is None else float(upd.get("loss_sel_urg_overselect", 0.0))
            upd_sel_collapse = "" if upd is None else float(upd.get("loss_sel_collapse", 0.0))
            upd_sel_anchor_kl = "" if upd is None else float(upd.get("loss_sel_anchor_kl", 0.0))
            upd_cfg_anchor = "" if upd is None else float(upd.get("loss_cfg_anchor", 0.0))
            upd_ref_order = "" if upd is None else float(upd.get("loss_ref_order", 0.0))
            upd_ref_anchor = "" if upd is None else float(upd.get("loss_ref_anchor", 0.0))
            upd_cfg_ref = "" if upd is None else float(upd.get("loss_cfg_ref", 0.0))
            upd_cfg_goal = "" if upd is None else float(upd.get("loss_cfg_goal", 0.0))
            upd_bc_coef = "" if upd is None else float(selector_bc_coef)
            upd_mode = str(current_update_mode) if upd is None else str(upd.get("update_mode", current_update_mode))
            upd_policy_scope = str(rollout_policy_scope) if upd is None else str(upd.get("policy_scope", rollout_policy_scope))
            selector_refresh_loss = float(selector_refresh_last.get("selector_refresh_loss", 0.0))
            selector_refresh_acc = float(selector_refresh_last.get("selector_refresh_acc", 0.0))
            selector_refresh_steps = float(selector_refresh_last.get("selector_refresh_steps", 0.0))
            selector_refresh_sec_frac = float(selector_refresh_last.get("selector_refresh_sec_frac", 0.0))
            selector_refresh_urg_frac = float(selector_refresh_last.get("selector_refresh_urg_frac", 0.0))
            selector_refresh_nor_frac = float(selector_refresh_last.get("selector_refresh_nor_frac", 0.0))
            selector_replay_size = int(len(selector_replay_states))
            if (
                str(train_phase) in {"selector_pretrain", "joint"}
                and str(upd_policy_scope).lower() != "cfg"
            ):
                selector_score = (
                    1.75 * float(target_clear_match_rate)
                    + 1.25 * float(target_match_rate)
                    + 0.25 * float(target_clear_coverage)
                    + 0.20 * float(min(target_sec_match_rate, target_urg_match_rate, target_nor_match_rate))
                )
                if selector_score > best_selector_score:
                    best_selector_score = float(selector_score)
                    best_selector_state = agent.export_selector_state()
            if (
                str(train_phase) == "joint"
                and str(current_update_mode) in {
                    "joint",
                    "selector_block",
                    "config_block",
                    "joint_config_late",
                    "config_late_hold",
                }
                and not bool(rollout_force_target_selector)
            ):
                target_total = float(sum(target_counts.values()))
                if target_total > 0.0:
                    episode_target_share = np.asarray(
                        [
                            target_counts["SEC"] / target_total,
                            target_counts["URG"] / target_total,
                            target_counts["NOR"] / target_total,
                        ],
                        dtype=np.float64,
                    )
                    target_ema = float(np.clip(float(args.selector_refresh_target_ema), 0.0, 1.0))
                    selector_refresh_target_share_ema = (
                        (1.0 - target_ema) * selector_refresh_target_share_ema
                        + target_ema * episode_target_share
                    )
                    selector_refresh_target_share_ema = selector_refresh_target_share_ema / float(
                        max(1e-12, np.sum(selector_refresh_target_share_ema))
                    )
                recent_joint_pref_match.append(float(pref_match_rate))
                recent_joint_pref_clear.append(float(pref_clear_match_rate))
                recent_joint_pref_coverage.append(float(pref_clear_coverage))
                recent_joint_target_match.append(float(target_match_rate))
                recent_joint_target_clear.append(float(target_clear_match_rate))
                recent_joint_target_coverage.append(float(target_clear_coverage))
                adaptive_window = max(1, int(args.joint_selector_adaptive_window))
                adaptive_count = min(len(recent_joint_target_match), adaptive_window)
                if adaptive_count > 0:
                    joint_selector_adaptive_target = float(np.mean(recent_joint_target_match[-adaptive_count:]))
                    joint_selector_adaptive_pref = float(np.mean(recent_joint_pref_match[-adaptive_count:]))
                    joint_selector_adaptive_clear = float(np.mean(recent_joint_target_clear[-adaptive_count:]))
                if (
                    bool(int(args.joint_selector_adaptive_enable))
                    and adaptive_count >= max(2, adaptive_window // 2)
                    and str(upd_policy_scope).lower() == "cfg"
                    and str(joint_schedule_phase).lower() == "cfg_cycle"
                    and not bool(rollout_force_target_selector)
                    and not reward_takeover_active
                    and not reward_takeover_pre_active
                    and not reward_takeover_candidate
                ):
                    if (
                        joint_selector_adaptive_target < float(args.joint_selector_adaptive_min_target)
                        or joint_selector_adaptive_pref < float(args.joint_selector_adaptive_min_pref)
                        or joint_selector_adaptive_clear < float(args.joint_selector_adaptive_min_clear)
                    ):
                        joint_selector_boost_remaining = max(
                            int(joint_selector_boost_remaining),
                            max(1, int(args.joint_selector_adaptive_boost_ep)),
                        )
                hist_cap = max(4, int(args.prototype_takeover_selector_gate_window) * 4)
                del recent_joint_pref_match[:-hist_cap]
                del recent_joint_pref_clear[:-hist_cap]
                del recent_joint_pref_coverage[:-hist_cap]
                del recent_joint_target_match[:-hist_cap]
                del recent_joint_target_clear[:-hist_cap]
                del recent_joint_target_coverage[:-hist_cap]
            ep_summary = {
                "episode": int(ep),
                "scene": str(scene),
                "train_phase": str(train_phase),
                "teacher_force_mean": float(teacher_force_mean),
                "episode_return": float(ep_ret),
                "episode_reward_mean": float(reward_mean),
                "req_majority": str(req_majority),
                "sel_majority": str(sel_majority),
                "pref_match_rate": float(pref_match_rate),
                "pref_clear_match_rate": float(pref_clear_match_rate),
                "pref_clear_coverage": float(pref_clear_coverage),
                "pref_gap_mean": float(pref_gap_mean),
                "target_match_rate": float(target_match_rate),
                "target_clear_match_rate": float(target_clear_match_rate),
                "target_clear_coverage": float(target_clear_coverage),
                "target_gap_mean": float(target_gap_mean),
                "target_sec_match_rate": float(target_sec_match_rate),
                "target_urg_match_rate": float(target_urg_match_rate),
                "target_nor_match_rate": float(target_nor_match_rate),
                "selector_online_guidance_scale": float(selector_online_guidance_scale),
                "selector_online_semantic_coef_active": float(env.cfg.selector_online_semantic_coef),
                "selector_online_semantic_max_mix_active": float(env.cfg.selector_online_semantic_max_mix),
                "selector_guidance_affects_execution": int(bool(env.cfg.selector_guidance_affects_execution)),
                "backend_name": last_info.get("backend_name", ""),
                "backend_execution_mode": last_info.get("backend_execution_mode", ""),
                "backend_rpc_method": last_info.get("backend_rpc_method", ""),
                "committee_size": last_info.get("committee_size", ""),
                "committee_requested_size": last_info.get("committee_requested_size", ""),
                "committee_recruited_count": last_info.get("committee_recruited_count", ""),
                "committee_backfill_count": last_info.get("committee_backfill_count", ""),
                "committee_recruiter_leader_id": last_info.get("committee_recruiter_leader_id", ""),
                "committee_recruiter_leader_id_raw": last_info.get("committee_recruiter_leader_id_raw", ""),
                "leader_prev_id": last_info.get("leader_prev_id", ""),
                "leader_next_id": last_info.get("leader_next_id", ""),
                "leader_prev_id_raw": last_info.get("leader_prev_id_raw", ""),
                "leader_next_id_raw": last_info.get("leader_next_id_raw", ""),
                "vrf_output_count": last_info.get("vrf_output_count", ""),
                "vrf_valid_count": last_info.get("vrf_valid_count", ""),
                "fisco_consensus_mode": last_info.get("fisco_consensus_mode", ""),
                "fisco_wrapper_commit_mode": last_info.get("fisco_wrapper_commit_mode", ""),
                "fisco_selected_main_channel": last_info.get("fisco_selected_main_channel", ""),
                "fisco_candidate_node_count": last_info.get("fisco_candidate_node_count", ""),
                "fisco_pending_tx_size": last_info.get("fisco_pending_tx_size", ""),
                "fisco_pbft_view": last_info.get("fisco_pbft_view", ""),
                "fisco_submit_attempted": last_info.get("fisco_submit_attempted", ""),
                "fisco_submit_success": last_info.get("fisco_submit_success", ""),
                "fisco_receipt_status": last_info.get("fisco_receipt_status", ""),
                "proposal_m_mean": float(proposal_m_mean),
                "proposal_n_mean": float(proposal_n_mean),
                "major_exec_ch": str(sel_majority),
                "major_exec_m": float(m_sel_mean[major_idx]),
                "major_exec_n": float(n_sel_mean[major_idx]),
                "major_exec_used": float(used_sel_mean[major_idx]),
                "major_exec_goal": float(n_goal_sel_mean[major_idx]),
                "major_exec_pressure": float(sel_pressure_mean[major_idx]),
                "update_mode": upd_mode,
                "update_policy_scope": upd_policy_scope,
                "joint_schedule_phase": str(joint_schedule_phase),
                "config_late_soft_lock": int(bool(config_late_soft_lock)),
                "config_late_soft_lock_active": int(bool(config_late_soft_lock_active)),
                "joint_selector_boost_remaining": int(joint_selector_boost_remaining),
                "joint_selector_adaptive_target": float(joint_selector_adaptive_target),
                "joint_selector_adaptive_pref": float(joint_selector_adaptive_pref),
                "joint_selector_adaptive_clear": float(joint_selector_adaptive_clear),
                "joint_block_phase": str(joint_block_phase),
                "joint_block_round": int(joint_block_round),
                "joint_block_repeat": int(joint_block_repeat),
                "joint_block_remaining": int(joint_block_remaining),
                "joint_block_gate_target": float(joint_block_gate_target),
                "joint_block_gate_pref": float(joint_block_gate_pref),
                "joint_block_gate_clear": float(joint_block_gate_clear),
                "update_loss": upd_loss,
                "update_loss_pi": upd_pi,
                "update_loss_vf": upd_vf,
                "update_entropy": upd_ent,
                "update_loss_sel": upd_sel,
                "update_loss_sel_aux": upd_sel_aux,
                "update_loss_req_align": upd_req_align,
                "update_loss_sel_pref_guard": upd_sel_pref_guard,
                "update_loss_sel_urg_overselect": upd_sel_urg_overselect,
                "update_loss_sel_collapse": upd_sel_collapse,
                "update_loss_sel_anchor_kl": upd_sel_anchor_kl,
                "update_loss_cfg_anchor": upd_cfg_anchor,
                "update_loss_ref_order": upd_ref_order,
                "update_loss_ref_anchor": upd_ref_anchor,
                "update_loss_cfg_ref": upd_cfg_ref,
                "update_loss_cfg_goal": upd_cfg_goal,
                "update_selector_bc_coef": upd_bc_coef,
                "selector_refresh_loss": float(selector_refresh_loss),
                "selector_refresh_acc": float(selector_refresh_acc),
                "selector_refresh_steps": float(selector_refresh_steps),
                "selector_replay_size": int(selector_replay_size),
                "selector_refresh_sec_frac": float(selector_refresh_sec_frac),
                "selector_refresh_urg_frac": float(selector_refresh_urg_frac),
                "selector_refresh_nor_frac": float(selector_refresh_nor_frac),
                "takeover_candidate": int(bool(reward_takeover_candidate)),
                "takeover_pre_active": int(bool(reward_takeover_pre_active)),
                "takeover_ready": int(bool(reward_takeover_ready)),
                "takeover_active": int(bool(reward_takeover_active)),
                "takeover_value_mode": str(takeover_value_mode),
                "takeover_freeze_selector": int(bool(freeze_selector_update)),
                "takeover_freeze_backbone": int(bool(freeze_backbone_update)),
                "takeover_eval_window_remaining": int(takeover_eval_window_remaining),
                "takeover_cooldown_eval_remaining": int(takeover_cooldown_eval_remaining),
                "takeover_balance_gate": float(takeover_balance_gate),
                "takeover_scene_gate_gate": float(takeover_scene_gate_gate),
                "takeover_balance_ok": int(bool(takeover_balance_ok)),
                "takeover_scene_gate_ok": int(bool(takeover_scene_gate_ok)),
                "takeover_reward_ok": int(bool(takeover_reward_ok)),
                "takeover_ready_score": int(takeover_ready_score),
                "takeover_selector_gate_ok": int(bool(takeover_selector_gate_ok)),
                "takeover_selector_recent_pref": float(takeover_selector_recent_pref),
                "takeover_selector_recent_clear": float(takeover_selector_recent_clear),
                "takeover_selector_recent_cov": float(takeover_selector_recent_cov),
                "takeover_selector_recent_target": float(takeover_selector_recent_target),
                "takeover_selector_recent_target_clear": float(takeover_selector_recent_target_clear),
                "takeover_selector_recent_target_cov": float(takeover_selector_recent_target_cov),
                "takeover_selector_proto_target": float(takeover_selector_proto_target),
                "takeover_selector_proto_sec": float(takeover_selector_proto_sec),
                "takeover_joint_elapsed": int(takeover_joint_elapsed),
                "eval_return": eval_info.get("eval_return", ""),
                "eval_reward_mean": eval_info.get("eval_reward_mean", ""),
                "eval_match_rate": eval_info.get("eval_match_rate", ""),
                "eval_oracle_match_rate": eval_info.get("eval_oracle_match_rate", ""),
                "eval_pref_match_rate": eval_info.get("eval_pref_match_rate", ""),
                "eval_macro_match_rate": eval_info.get("eval_macro_match_rate", ""),
                "eval_target_sec_match_rate": eval_info.get("eval_target_sec_match_rate", ""),
                "eval_target_urg_match_rate": eval_info.get("eval_target_urg_match_rate", ""),
                "eval_target_nor_match_rate": eval_info.get("eval_target_nor_match_rate", ""),
                "eval_score": eval_info.get("eval_score", ""),
                "eval_guidance_disabled": eval_info.get("eval_guidance_disabled", ""),
                "eval_weighted_return": eval_info.get("eval_weighted_return", ""),
                "eval_weighted_match_rate": eval_info.get("eval_weighted_match_rate", ""),
                "eval_weighted_pref_match_rate": eval_info.get("eval_weighted_pref_match_rate", ""),
                "eval_weighted_macro_match_rate": eval_info.get("eval_weighted_macro_match_rate", ""),
                "eval_weighted_overdue_mean": eval_info.get("eval_weighted_overdue_mean", ""),
                "eval_weighted_score": eval_info.get("eval_weighted_score", ""),
                "eval_split_role": eval_info.get("eval_split_role", ""),
                "guided_eval_return": guided_eval_info.get("guided_eval_return", ""),
                "guided_eval_reward_mean": guided_eval_info.get("guided_eval_reward_mean", ""),
                "guided_eval_match_rate": guided_eval_info.get("guided_eval_match_rate", ""),
                "guided_eval_oracle_match_rate": guided_eval_info.get("guided_eval_oracle_match_rate", ""),
                "guided_eval_pref_match_rate": guided_eval_info.get("guided_eval_pref_match_rate", ""),
                "guided_eval_macro_match_rate": guided_eval_info.get("guided_eval_macro_match_rate", ""),
                "guided_eval_target_sec_match_rate": guided_eval_info.get("guided_eval_target_sec_match_rate", ""),
                "guided_eval_target_urg_match_rate": guided_eval_info.get("guided_eval_target_urg_match_rate", ""),
                "guided_eval_target_nor_match_rate": guided_eval_info.get("guided_eval_target_nor_match_rate", ""),
                "guided_eval_score": guided_eval_info.get("guided_eval_score", ""),
                "guided_eval_guidance_disabled": guided_eval_info.get("guided_eval_guidance_disabled", ""),
                "guided_eval_weighted_return": guided_eval_info.get("guided_eval_weighted_return", ""),
                "guided_eval_weighted_match_rate": guided_eval_info.get("guided_eval_weighted_match_rate", ""),
                "guided_eval_weighted_pref_match_rate": guided_eval_info.get("guided_eval_weighted_pref_match_rate", ""),
                "guided_eval_weighted_macro_match_rate": guided_eval_info.get("guided_eval_weighted_macro_match_rate", ""),
                "guided_eval_weighted_overdue_mean": guided_eval_info.get("guided_eval_weighted_overdue_mean", ""),
                "guided_eval_weighted_score": guided_eval_info.get("guided_eval_weighted_score", ""),
                "guided_eval_split_role": guided_eval_info.get("guided_eval_split_role", ""),
                "proto_eval_reward_mean": proto_eval_info.get("proto_eval_reward_mean", ""),
                "proto_eval_commit_rate": proto_eval_info.get("proto_eval_commit_rate", ""),
                "proto_eval_match_req_rate": proto_eval_info.get("proto_eval_match_req_rate", ""),
                "proto_eval_match_selector_target_rate": proto_eval_info.get("proto_eval_match_selector_target_rate", ""),
                "proto_eval_match_oracle_rate": proto_eval_info.get("proto_eval_match_oracle_rate", ""),
                "proto_eval_match_pref_rate": proto_eval_info.get("proto_eval_match_pref_rate", ""),
                "proto_eval_target_sec_match_rate": proto_eval_info.get("proto_eval_target_sec_match_rate", ""),
                "proto_eval_target_urg_match_rate": proto_eval_info.get("proto_eval_target_urg_match_rate", ""),
                "proto_eval_target_nor_match_rate": proto_eval_info.get("proto_eval_target_nor_match_rate", ""),
                "proto_eval_min_target_match_rate": proto_eval_info.get("proto_eval_min_target_match_rate", ""),
                "proto_eval_macro_match_rate": proto_eval_info.get("proto_eval_macro_match_rate", ""),
                "proto_eval_sel_sec_share": proto_eval_info.get("proto_eval_sel_sec_share", ""),
                "proto_eval_sel_urg_share": proto_eval_info.get("proto_eval_sel_urg_share", ""),
                "proto_eval_sel_nor_share": proto_eval_info.get("proto_eval_sel_nor_share", ""),
                "proto_eval_req_sec_share": proto_eval_info.get("proto_eval_req_sec_share", ""),
                "proto_eval_req_urg_share": proto_eval_info.get("proto_eval_req_urg_share", ""),
                "proto_eval_req_nor_share": proto_eval_info.get("proto_eval_req_nor_share", ""),
                "proto_eval_req_alignment_gap": proto_eval_info.get("proto_eval_req_alignment_gap", ""),
                "proto_eval_urg_overselect": proto_eval_info.get("proto_eval_urg_overselect", ""),
                "proto_eval_balanced_gate_penalty": proto_eval_info.get("proto_eval_balanced_gate_penalty", ""),
                "proto_eval_scene_gate_penalty": proto_eval_info.get("proto_eval_scene_gate_penalty", ""),
                "proto_eval_max_selected_share": proto_eval_info.get("proto_eval_max_selected_share", ""),
                "proto_eval_selection_balance": proto_eval_info.get("proto_eval_selection_balance", ""),
                "proto_eval_low_target_penalty": proto_eval_info.get("proto_eval_low_target_penalty", ""),
                "proto_eval_m_exec_mean": proto_eval_info.get("proto_eval_m_exec_mean", ""),
                "proto_eval_n_mean": proto_eval_info.get("proto_eval_n_mean", ""),
                "proto_eval_used_n_mean": proto_eval_info.get("proto_eval_used_n_mean", ""),
                "proto_eval_budget_utilization": proto_eval_info.get("proto_eval_budget_utilization", ""),
                "proto_eval_cap_utilization": proto_eval_info.get("proto_eval_cap_utilization", ""),
                "proto_eval_reward_system_mean": proto_eval_info.get("proto_eval_reward_system_mean", ""),
                "proto_eval_reward_proxy_mean": proto_eval_info.get("proto_eval_reward_proxy_mean", ""),
                "proto_eval_backlog_delta_reward": proto_eval_info.get("proto_eval_backlog_delta_reward", ""),
                "proto_eval_overdue_delta_reward": proto_eval_info.get("proto_eval_overdue_delta_reward", ""),
                "proto_eval_wait_delta_reward": proto_eval_info.get("proto_eval_wait_delta_reward", ""),
                "proto_eval_reward_score": proto_eval_info.get("proto_eval_reward_score", ""),
                "proto_eval_balanced_score": proto_eval_info.get("proto_eval_balanced_score", ""),
                "proto_eval_score": proto_eval_info.get("proto_eval_score", ""),
                "proto_eval_guidance_disabled": proto_eval_info.get("proto_eval_guidance_disabled", ""),
                "proto_eval_split_role": proto_eval_info.get("proto_eval_split_role", ""),
                "proto_eval_score_version": proto_eval_info.get("proto_eval_score_version", ""),
                "eval_sel_sec_share": eval_info.get("eval_sel_sec_share", ""),
                "eval_sel_urg_share": eval_info.get("eval_sel_urg_share", ""),
                "eval_sel_nor_share": eval_info.get("eval_sel_nor_share", ""),
                "guided_eval_sel_sec_share": guided_eval_info.get("guided_eval_sel_sec_share", ""),
                "guided_eval_sel_urg_share": guided_eval_info.get("guided_eval_sel_urg_share", ""),
                "guided_eval_sel_nor_share": guided_eval_info.get("guided_eval_sel_nor_share", ""),
                "eval_m_mean": eval_info.get("eval_m_mean", ""),
                "eval_n_mean": eval_info.get("eval_n_mean", ""),
                "eval_used_mean": eval_info.get("eval_used_mean", ""),
                "eval_goal_mean": eval_info.get("eval_goal_mean", ""),
                "eval_overdue_mean": eval_info.get("eval_overdue_mean", ""),
                "guided_eval_m_mean": guided_eval_info.get("guided_eval_m_mean", ""),
                "guided_eval_n_mean": guided_eval_info.get("guided_eval_n_mean", ""),
                "guided_eval_used_mean": guided_eval_info.get("guided_eval_used_mean", ""),
                "guided_eval_goal_mean": guided_eval_info.get("guided_eval_goal_mean", ""),
                "guided_eval_overdue_mean": guided_eval_info.get("guided_eval_overdue_mean", ""),
            }
            ep_writer.writerow(ep_summary)

            for row in ep_rows:
                row.update({
                    "episode_reward_mean": float(reward_mean),
                    "req_majority_ep": str(req_majority),
                    "sel_majority_ep": str(sel_majority),
                    "target_match_rate_ep": float(target_match_rate),
                    "target_clear_match_rate_ep": float(target_clear_match_rate),
                    "target_clear_coverage_ep": float(target_clear_coverage),
                    "target_gap_mean_ep": float(target_gap_mean),
                    "target_sec_match_rate_ep": float(target_sec_match_rate),
                    "target_urg_match_rate_ep": float(target_urg_match_rate),
                    "target_nor_match_rate_ep": float(target_nor_match_rate),
                    "proposal_m_mean_ep": float(proposal_m_mean),
                    "proposal_n_mean_ep": float(proposal_n_mean),
                    "major_exec_ch": str(sel_majority),
                    "major_exec_m": float(m_sel_mean[major_idx]),
                    "major_exec_n": float(n_sel_mean[major_idx]),
                    "major_exec_used": float(used_sel_mean[major_idx]),
                    "major_exec_goal": float(n_goal_sel_mean[major_idx]),
                    "major_exec_pressure": float(sel_pressure_mean[major_idx]),
                    "update_mode": upd_mode,
                    "update_policy_scope": upd_policy_scope,
                    "joint_schedule_phase": str(joint_schedule_phase),
                    "config_late_soft_lock": int(bool(config_late_soft_lock)),
                    "config_late_soft_lock_active": int(bool(config_late_soft_lock_active)),
                    "joint_selector_boost_remaining": int(joint_selector_boost_remaining),
                    "joint_selector_adaptive_target": float(joint_selector_adaptive_target),
                    "joint_selector_adaptive_pref": float(joint_selector_adaptive_pref),
                    "joint_selector_adaptive_clear": float(joint_selector_adaptive_clear),
                    "joint_block_phase": str(joint_block_phase),
                    "joint_block_round": int(joint_block_round),
                    "joint_block_repeat": int(joint_block_repeat),
                    "joint_block_remaining": int(joint_block_remaining),
                    "joint_block_gate_target": float(joint_block_gate_target),
                    "joint_block_gate_pref": float(joint_block_gate_pref),
                    "joint_block_gate_clear": float(joint_block_gate_clear),
                    "update_loss": upd_loss,
                    "update_loss_pi": upd_pi,
                    "update_loss_vf": upd_vf,
                    "update_entropy": upd_ent,
                    "update_loss_sel": upd_sel,
                    "update_loss_sel_aux": upd_sel_aux,
                    "update_loss_req_align": upd_req_align,
                    "update_loss_sel_urg_overselect": upd_sel_urg_overselect,
                    "update_loss_sel_collapse": upd_sel_collapse,
                    "update_loss_sel_anchor_kl": upd_sel_anchor_kl,
                    "update_loss_cfg_anchor": upd_cfg_anchor,
                    "update_loss_ref_order": upd_ref_order,
                    "update_loss_ref_anchor": upd_ref_anchor,
                    "update_loss_cfg_ref": upd_cfg_ref,
                    "update_loss_cfg_goal": upd_cfg_goal,
                    "update_selector_bc_coef": upd_bc_coef,
                    "selector_refresh_loss": float(selector_refresh_loss),
                    "selector_refresh_acc": float(selector_refresh_acc),
                    "selector_refresh_steps": float(selector_refresh_steps),
                    "selector_replay_size": int(selector_replay_size),
                    "selector_refresh_sec_frac": float(selector_refresh_sec_frac),
                    "selector_refresh_urg_frac": float(selector_refresh_urg_frac),
                    "selector_refresh_nor_frac": float(selector_refresh_nor_frac),
                    "takeover_selector_gate_ok": int(bool(takeover_selector_gate_ok)),
                    "takeover_selector_recent_pref": float(takeover_selector_recent_pref),
                    "takeover_selector_recent_clear": float(takeover_selector_recent_clear),
                    "takeover_selector_recent_cov": float(takeover_selector_recent_cov),
                    "takeover_selector_recent_target": float(takeover_selector_recent_target),
                    "takeover_selector_recent_target_clear": float(takeover_selector_recent_target_clear),
                    "takeover_selector_recent_target_cov": float(takeover_selector_recent_target_cov),
                    "takeover_selector_proto_target": float(takeover_selector_proto_target),
                    "takeover_selector_proto_sec": float(takeover_selector_proto_sec),
                    "takeover_joint_elapsed": int(takeover_joint_elapsed),
                    "eval_return": eval_info.get("eval_return", ""),
                    "eval_reward_mean": eval_info.get("eval_reward_mean", ""),
                    "eval_match_rate": eval_info.get("eval_match_rate", ""),
                    "eval_oracle_match_rate": eval_info.get("eval_oracle_match_rate", ""),
                    "eval_pref_match_rate": eval_info.get("eval_pref_match_rate", ""),
                    "eval_macro_match_rate": eval_info.get("eval_macro_match_rate", ""),
                    "eval_target_sec_match_rate": eval_info.get("eval_target_sec_match_rate", ""),
                    "eval_target_urg_match_rate": eval_info.get("eval_target_urg_match_rate", ""),
                    "eval_target_nor_match_rate": eval_info.get("eval_target_nor_match_rate", ""),
                    "eval_score": eval_info.get("eval_score", ""),
                    "eval_guidance_disabled": eval_info.get("eval_guidance_disabled", ""),
                    "eval_weighted_return": eval_info.get("eval_weighted_return", ""),
                    "eval_weighted_match_rate": eval_info.get("eval_weighted_match_rate", ""),
                    "eval_weighted_pref_match_rate": eval_info.get("eval_weighted_pref_match_rate", ""),
                    "eval_weighted_macro_match_rate": eval_info.get("eval_weighted_macro_match_rate", ""),
                    "eval_weighted_overdue_mean": eval_info.get("eval_weighted_overdue_mean", ""),
                    "eval_weighted_score": eval_info.get("eval_weighted_score", ""),
                    "eval_split_role": eval_info.get("eval_split_role", ""),
                    "guided_eval_return": guided_eval_info.get("guided_eval_return", ""),
                    "guided_eval_reward_mean": guided_eval_info.get("guided_eval_reward_mean", ""),
                    "guided_eval_match_rate": guided_eval_info.get("guided_eval_match_rate", ""),
                    "guided_eval_oracle_match_rate": guided_eval_info.get("guided_eval_oracle_match_rate", ""),
                    "guided_eval_pref_match_rate": guided_eval_info.get("guided_eval_pref_match_rate", ""),
                    "guided_eval_macro_match_rate": guided_eval_info.get("guided_eval_macro_match_rate", ""),
                    "guided_eval_target_sec_match_rate": guided_eval_info.get("guided_eval_target_sec_match_rate", ""),
                    "guided_eval_target_urg_match_rate": guided_eval_info.get("guided_eval_target_urg_match_rate", ""),
                    "guided_eval_target_nor_match_rate": guided_eval_info.get("guided_eval_target_nor_match_rate", ""),
                    "guided_eval_score": guided_eval_info.get("guided_eval_score", ""),
                    "guided_eval_guidance_disabled": guided_eval_info.get("guided_eval_guidance_disabled", ""),
                    "guided_eval_weighted_return": guided_eval_info.get("guided_eval_weighted_return", ""),
                    "guided_eval_weighted_match_rate": guided_eval_info.get("guided_eval_weighted_match_rate", ""),
                    "guided_eval_weighted_pref_match_rate": guided_eval_info.get("guided_eval_weighted_pref_match_rate", ""),
                    "guided_eval_weighted_macro_match_rate": guided_eval_info.get("guided_eval_weighted_macro_match_rate", ""),
                    "guided_eval_weighted_overdue_mean": guided_eval_info.get("guided_eval_weighted_overdue_mean", ""),
                    "guided_eval_weighted_score": guided_eval_info.get("guided_eval_weighted_score", ""),
                    "guided_eval_split_role": guided_eval_info.get("guided_eval_split_role", ""),
                    "proto_eval_reward_mean": proto_eval_info.get("proto_eval_reward_mean", ""),
                    "proto_eval_commit_rate": proto_eval_info.get("proto_eval_commit_rate", ""),
                    "proto_eval_match_req_rate": proto_eval_info.get("proto_eval_match_req_rate", ""),
                    "proto_eval_match_selector_target_rate": proto_eval_info.get("proto_eval_match_selector_target_rate", ""),
                    "proto_eval_match_oracle_rate": proto_eval_info.get("proto_eval_match_oracle_rate", ""),
                    "proto_eval_match_pref_rate": proto_eval_info.get("proto_eval_match_pref_rate", ""),
                    "proto_eval_target_sec_match_rate": proto_eval_info.get("proto_eval_target_sec_match_rate", ""),
                    "proto_eval_target_urg_match_rate": proto_eval_info.get("proto_eval_target_urg_match_rate", ""),
                    "proto_eval_target_nor_match_rate": proto_eval_info.get("proto_eval_target_nor_match_rate", ""),
                    "proto_eval_min_target_match_rate": proto_eval_info.get("proto_eval_min_target_match_rate", ""),
                    "proto_eval_macro_match_rate": proto_eval_info.get("proto_eval_macro_match_rate", ""),
                    "proto_eval_sel_sec_share": proto_eval_info.get("proto_eval_sel_sec_share", ""),
                    "proto_eval_sel_urg_share": proto_eval_info.get("proto_eval_sel_urg_share", ""),
                    "proto_eval_sel_nor_share": proto_eval_info.get("proto_eval_sel_nor_share", ""),
                    "proto_eval_req_sec_share": proto_eval_info.get("proto_eval_req_sec_share", ""),
                    "proto_eval_req_urg_share": proto_eval_info.get("proto_eval_req_urg_share", ""),
                    "proto_eval_req_nor_share": proto_eval_info.get("proto_eval_req_nor_share", ""),
                    "proto_eval_req_alignment_gap": proto_eval_info.get("proto_eval_req_alignment_gap", ""),
                    "proto_eval_urg_overselect": proto_eval_info.get("proto_eval_urg_overselect", ""),
                    "proto_eval_balanced_gate_penalty": proto_eval_info.get("proto_eval_balanced_gate_penalty", ""),
                    "proto_eval_scene_gate_penalty": proto_eval_info.get("proto_eval_scene_gate_penalty", ""),
                    "proto_eval_max_selected_share": proto_eval_info.get("proto_eval_max_selected_share", ""),
                    "proto_eval_selection_balance": proto_eval_info.get("proto_eval_selection_balance", ""),
                    "proto_eval_low_target_penalty": proto_eval_info.get("proto_eval_low_target_penalty", ""),
                    "proto_eval_m_exec_mean": proto_eval_info.get("proto_eval_m_exec_mean", ""),
                    "proto_eval_n_mean": proto_eval_info.get("proto_eval_n_mean", ""),
                    "proto_eval_used_n_mean": proto_eval_info.get("proto_eval_used_n_mean", ""),
                    "proto_eval_budget_utilization": proto_eval_info.get("proto_eval_budget_utilization", ""),
                    "proto_eval_cap_utilization": proto_eval_info.get("proto_eval_cap_utilization", ""),
                    "proto_eval_reward_system_mean": proto_eval_info.get("proto_eval_reward_system_mean", ""),
                    "proto_eval_reward_proxy_mean": proto_eval_info.get("proto_eval_reward_proxy_mean", ""),
                    "proto_eval_reward_score": proto_eval_info.get("proto_eval_reward_score", ""),
                    "proto_eval_balanced_score": proto_eval_info.get("proto_eval_balanced_score", ""),
                    "proto_eval_score": proto_eval_info.get("proto_eval_score", ""),
                    "proto_eval_guidance_disabled": proto_eval_info.get("proto_eval_guidance_disabled", ""),
                    "proto_eval_split_role": proto_eval_info.get("proto_eval_split_role", ""),
                    "proto_eval_score_version": proto_eval_info.get("proto_eval_score_version", ""),
                    "eval_sel_sec_share": eval_info.get("eval_sel_sec_share", ""),
                    "eval_sel_urg_share": eval_info.get("eval_sel_urg_share", ""),
                    "eval_sel_nor_share": eval_info.get("eval_sel_nor_share", ""),
                    "guided_eval_sel_sec_share": guided_eval_info.get("guided_eval_sel_sec_share", ""),
                    "guided_eval_sel_urg_share": guided_eval_info.get("guided_eval_sel_urg_share", ""),
                    "guided_eval_sel_nor_share": guided_eval_info.get("guided_eval_sel_nor_share", ""),
                    "eval_m_mean": eval_info.get("eval_m_mean", ""),
                    "eval_n_mean": eval_info.get("eval_n_mean", ""),
                    "eval_used_mean": eval_info.get("eval_used_mean", ""),
                    "eval_goal_mean": eval_info.get("eval_goal_mean", ""),
                    "eval_overdue_mean": eval_info.get("eval_overdue_mean", ""),
                    "guided_eval_m_mean": guided_eval_info.get("guided_eval_m_mean", ""),
                    "guided_eval_n_mean": guided_eval_info.get("guided_eval_n_mean", ""),
                    "guided_eval_used_mean": guided_eval_info.get("guided_eval_used_mean", ""),
                    "guided_eval_goal_mean": guided_eval_info.get("guided_eval_goal_mean", ""),
                    "guided_eval_overdue_mean": guided_eval_info.get("guided_eval_overdue_mean", ""),
                })
                writer.writerow(row)

            loss_txt = "na" if upd is None else f"{float(upd.get('loss', 0.0)):.4f}"
            pi_txt = "na" if upd is None else f"{float(upd.get('loss_pi', 0.0)):.4f}"
            vf_txt = "na" if upd is None else f"{float(upd.get('loss_vf', 0.0)):.4f}"
            ent_txt = "na" if upd is None else f"{float(upd.get('entropy', 0.0)):.4f}"
            sel_txt = "na" if upd is None else f"{float(upd.get('loss_sel', 0.0)):.4f}"
            sel_aux_txt = "na" if upd is None else f"{float(upd.get('loss_sel_aux', 0.0)):.4f}"
            sel_req_txt = "na" if upd is None else f"{float(upd.get('loss_req_align', 0.0)):.4f}"
            sel_urg_txt = "na" if upd is None else f"{float(upd.get('loss_sel_urg_overselect', 0.0)):.4f}"
            sel_col_txt = "na" if upd is None else f"{float(upd.get('loss_sel_collapse', 0.0)):.4f}"
            sel_anchor_txt = "na" if upd is None else f"{float(upd.get('loss_sel_anchor_kl', 0.0)):.4f}"
            cfg_anchor_txt = "na" if upd is None else f"{float(upd.get('loss_cfg_anchor', 0.0)):.4f}"
            ref_txt = "na" if upd is None else f"{float(upd.get('loss_ref_order', 0.0)):.4f}"
            cfg_ref_txt = "na" if upd is None else f"{float(upd.get('loss_cfg_ref', 0.0)):.4f}"
            cfg_goal_txt = "na" if upd is None else f"{float(upd.get('loss_cfg_goal', 0.0)):.4f}"
            bc_txt = "na" if upd is None else f"{float(selector_bc_coef):.3f}"
            eval_ret_txt = "na" if not eval_info else f"{float(eval_info.get('eval_return', 0.0)):.3f}"
            eval_match_txt = "na" if not eval_info else f"{float(eval_info.get('eval_match_rate', 0.0)):.3f}"
            eval_oracle_match_txt = "na" if not eval_info else f"{float(eval_info.get('eval_oracle_match_rate', 0.0)):.3f}"
            eval_pref_match_txt = "na" if not eval_info else f"{float(eval_info.get('eval_pref_match_rate', 0.0)):.3f}"
            eval_score_txt = "na" if not eval_info else f"{float(eval_info.get('eval_score', 0.0)):.3f}"
            proto_req_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_match_req_rate', 0.0)):.3f}"
            proto_target_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_match_selector_target_rate', 0.0)):.3f}"
            proto_macro_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_macro_match_rate', 0.0)):.3f}"
            proto_sec_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_target_sec_match_rate', 0.0)):.3f}"
            proto_urg_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_target_urg_match_rate', 0.0)):.3f}"
            proto_nor_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_target_nor_match_rate', 0.0)):.3f}"
            proto_min_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_min_target_match_rate', 0.0)):.3f}"
            proto_balance_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_selection_balance', 0.0)):.3f}"
            proto_low_penalty_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_low_target_penalty', 0.0)):.3f}"
            proto_req_gap_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_req_alignment_gap', 0.0)):.3f}"
            proto_urg_over_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_urg_overselect', 0.0)):.3f}"
            proto_gate_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_balanced_gate_penalty', 0.0)):.3f}"
            proto_scene_gate_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_scene_gate_penalty', 0.0)):.3f}"
            proto_budget_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_budget_utilization', 0.0)):.3f}"
            proto_sys_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_reward_system_mean', 0.0)):.3f}"
            proto_proxy_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_reward_proxy_mean', 0.0)):.3f}"
            proto_reward_score_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_reward_score', 0.0)):.3f}"
            proto_balanced_score_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_balanced_score', 0.0)):.3f}"
            proto_score_txt = "na" if not proto_eval_info else f"{float(proto_eval_info.get('proto_eval_score', 0.0)):.3f}"
            refresh_txt = (
                f"refresh(acc={float(selector_refresh_acc):.3f},"
                f"S:{float(selector_refresh_sec_frac):.2f},"
                f"U:{float(selector_refresh_urg_frac):.2f},"
                f"N:{float(selector_refresh_nor_frac):.2f},"
                f"size={int(selector_replay_size)})"
            )
            sched_txt = (
                f"sched(phase={str(joint_schedule_phase)},"
                f"softLock=({int(bool(config_late_soft_lock))},{int(bool(config_late_soft_lock_active))}),"
                f"boost={int(joint_selector_boost_remaining)},"
                f"adapt=({float(joint_selector_adaptive_target):.2f},{float(joint_selector_adaptive_pref):.2f},{float(joint_selector_adaptive_clear):.2f}))"
            )
            block_txt = (
                f"block(phase={str(joint_block_phase)},"
                f"round={int(joint_block_round)},"
                f"repeat={int(joint_block_repeat)},"
                f"remain={int(joint_block_remaining)},"
                f"gate=({float(joint_block_gate_target):.2f},{float(joint_block_gate_pref):.2f},{float(joint_block_gate_clear):.2f}))"
            )
            takeover_txt = (
                f"takeover(c={int(bool(reward_takeover_candidate))},"
                f"p={int(bool(reward_takeover_pre_active))},"
                f"r={int(bool(reward_takeover_ready))},"
                f"a={int(bool(reward_takeover_active))},"
                f"mode={takeover_value_mode},"
                f"fs={int(bool(freeze_selector_update))},"
                f"fb={int(bool(freeze_backbone_update))},"
                f"win={int(takeover_eval_window_remaining)},"
                f"cool={int(takeover_cooldown_eval_remaining)},"
                f"score={int(takeover_ready_score)},"
                f"ok=({int(bool(takeover_balance_ok))},{int(bool(takeover_scene_gate_ok))},{int(bool(takeover_reward_ok))}),"
                f"selGate={int(bool(takeover_selector_gate_ok))},"
                f"prefRecent=({float(takeover_selector_recent_pref):.2f},{float(takeover_selector_recent_clear):.2f},{float(takeover_selector_recent_cov):.2f}),"
                f"targetRecent=({float(takeover_selector_recent_target):.2f},{float(takeover_selector_recent_target_clear):.2f},{float(takeover_selector_recent_target_cov):.2f}),"
                f"protoSel=({float(takeover_selector_proto_target):.2f},{float(takeover_selector_proto_sec):.2f}),"
                f"jointEp={int(takeover_joint_elapsed)},"
                f"gate=({float(takeover_balance_gate):.3f},{float(takeover_scene_gate_gate):.3f}))"
            )
            print(
                f"[EP {ep:04d} SUMMARY] scene={scene:>9s} phase={train_phase} tf_mean={teacher_force_mean:.2f} ret={ep_ret:9.3f} reward_mean={reward_mean:7.3f} "
                f"req_majority={req_majority} sel_majority={sel_majority} "
                f"abg_mean=({abg_mean[0]:.3f},{abg_mean[1]:.3f},{abg_mean[2]:.3f}) "
                f"pref=(all:{pref_match_rate:.2f},clear:{pref_clear_match_rate:.2f},cov:{pref_clear_coverage:.2f},gap:{pref_gap_mean:.3f}) "
                f"target=(all:{target_match_rate:.2f},clear:{target_clear_match_rate:.2f},cov:{target_clear_coverage:.2f},gap:{target_gap_mean:.3f},S:{target_sec_match_rate:.2f},U:{target_urg_match_rate:.2f},N:{target_nor_match_rate:.2f}) "
                f"proposal_m_mean={proposal_m_mean:.1f} proposal_n_mean={proposal_n_mean:.1f} "
                f"major_exec={sel_majority}(m:{m_sel_mean[major_idx]:.1f},n:{n_sel_mean[major_idx]:.1f},used:{used_sel_mean[major_idx]:.1f},goal:{n_goal_sel_mean[major_idx]:.1f},p:{sel_pressure_mean[major_idx]:.2f}) "
                f"overdue_mean=(S:{overdue_live_mean[0]:.1f},U:{overdue_live_mean[1]:.1f},N:{overdue_live_mean[2]:.1f}) "
                f"stale_mean=(S:{stale_drop_mean[0]:.1f},U:{stale_drop_mean[1]:.1f},N:{stale_drop_mean[2]:.1f}) "
                f"loss={loss_txt} pi={pi_txt} vf={vf_txt} ent={ent_txt} sel={sel_txt} selAux={sel_aux_txt} selReq={sel_req_txt} selUrg={sel_urg_txt} selCol={sel_col_txt} selKL={sel_anchor_txt} cfgKL={cfg_anchor_txt} ref={ref_txt} cfgRef={cfg_ref_txt} cfgGoal={cfg_goal_txt} bc={bc_txt} "
                f"eval_ret={eval_ret_txt} eval_match={eval_match_txt} eval_oracle={eval_oracle_match_txt} eval_pref_match={eval_pref_match_txt} eval_score={eval_score_txt} "
                f"proto_req={proto_req_txt} proto_target={proto_target_txt} proto_macro={proto_macro_txt} proto_cls=(S:{proto_sec_txt},U:{proto_urg_txt},N:{proto_nor_txt}) proto_min={proto_min_txt} proto_balance={proto_balance_txt} proto_low_pen={proto_low_penalty_txt} proto_req_gap={proto_req_gap_txt} proto_urg_over={proto_urg_over_txt} proto_gate={proto_gate_txt} proto_scene_gate={proto_scene_gate_txt} proto_budget={proto_budget_txt} proto_sys={proto_sys_txt} proto_proxy={proto_proxy_txt} proto_r_score={proto_reward_score_txt} proto_b_score={proto_balanced_score_txt} proto_score={proto_score_txt} {refresh_txt} {sched_txt} {block_txt} {takeover_txt}"
            )
            if stop_training_early:
                print(f"[STOP] {stop_reason}")
                break

        if bool(int(args.prototype_finetune)) and bool(int(args.prototype_restore_best_proto_reward_on_finish)) and best_proto_reward_score > float("-inf") and best_proto_reward_model_path.exists():
            agent.load(str(best_proto_reward_model_path), strict=True, allow_partial=False)
            print(f"[LOAD] final deployment model <- {best_proto_reward_model_path}")
        if bool(int(args.save_final_model)):
            agent.save(str(model_path))
            print(f"[SAVE] final model -> {model_path}")
        else:
            print(f"[SAVE] final model skipped -> {model_path}")

        if bool(int(args.final_test_enable)):
            final_test_set_dir = _resolve(ROOT, str(args.final_test_set_dir)) if str(args.final_test_set_dir).strip() else ""
            final_test_outcomes = _resolve(ROOT, str(args.final_test_outcomes)) if str(args.final_test_outcomes).strip() else ""
            if not final_test_set_dir or not final_test_outcomes:
                print("[WARN] final test skipped: final_test_set_dir/final_test_outcomes not configured.")
            else:
                final_test_checkpoint = _resolve_final_test_checkpoint(
                    args,
                    current_path=model_path,
                    best_score_path=best_model_path,
                    best_match_path=best_match_model_path,
                    best_macro_path=best_macro_model_path,
                    best_return_path=best_return_model_path,
                    best_proto_path=best_proto_model_path,
                )
                if final_test_checkpoint is None:
                    print(
                        "[WARN] final test skipped: selected checkpoint unavailable "
                        f"selector={str(args.final_test_model_selector)}"
                    )
                else:
                    selected_checkpoint = str(final_test_checkpoint)
                    if str(args.final_test_model_selector) != "current":
                        agent.load(selected_checkpoint, strict=True, allow_partial=False)
                        print(f"[LOAD] final test model <- {selected_checkpoint}")
                    final_test_chain_backend = _inherit_str(args.final_test_chain_backend, args.prototype_chain_backend)
                    final_test_chain_rpc_endpoint = _inherit_str(args.final_test_chain_rpc_endpoint, args.prototype_chain_rpc_endpoint)
                    final_test_chain_id = _inherit_str(args.final_test_chain_id, args.prototype_chain_id)
                    final_test_chain_rpc_timeout_s = _inherit_float(
                        args.final_test_chain_rpc_timeout_s,
                        float(args.prototype_chain_rpc_timeout_s),
                    )
                    final_test_chain_rpc_strict = bool(
                        _inherit_int(args.final_test_chain_rpc_strict, int(args.prototype_chain_rpc_strict))
                    )
                    final_test_chain_execution_mode = _inherit_str(
                        args.final_test_chain_execution_mode,
                        args.prototype_chain_execution_mode,
                    )
                    final_test_chain_reset_policy = _inherit_str(
                        args.final_test_chain_reset_policy,
                        args.prototype_chain_reset_policy,
                    )
                    final_test_chain_run_id = _inherit_str(args.final_test_chain_run_id, args.prototype_chain_run_id)
                    if not final_test_chain_run_id and str(final_test_chain_backend).strip().lower() in {"real", "rpc", "fisco", "fisco_bcos", "bcos"}:
                        final_test_chain_run_id = f"final_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    final_test_chain_shadow_rpc = bool(
                        _inherit_int(
                            args.final_test_chain_shadow_consensus_rpc,
                            int(args.prototype_chain_shadow_consensus_rpc),
                        )
                    )
                    final_test_chain_explicit = (
                        bool(str(args.final_test_chain_backend).strip())
                        or bool(str(args.final_test_chain_rpc_endpoint).strip())
                        or bool(str(args.final_test_chain_id).strip())
                        or bool(str(args.final_test_chain_execution_mode).strip())
                        or bool(str(args.final_test_chain_reset_policy).strip())
                        or bool(str(args.final_test_chain_run_id).strip())
                        or float(args.final_test_chain_rpc_timeout_s) >= 0.0
                        or int(args.final_test_chain_rpc_strict) >= 0
                        or int(args.final_test_chain_shadow_consensus_rpc) >= 0
                    )
                    final_test_uses_chain = bool(int(args.prototype_finetune)) or bool(final_test_chain_explicit)
                    print(
                        "[FINAL-TEST] chain "
                        f"backend={str(final_test_chain_backend)} "
                        f"mode={str(final_test_chain_execution_mode)} "
                        f"endpoint={str(final_test_chain_rpc_endpoint) or 'none'} "
                        f"shadow_rpc={int(final_test_chain_shadow_rpc)}"
                    )
                    final_test_info = _run_deterministic_eval(
                        agent=agent,
                        env_cfg=eval_env_cfg_base if bool(int(args.eval_freeze_reward_scales)) else env_cfg,
                        data_mode=data_mode,
                        set_dir=final_test_set_dir,
                        outcomes=final_test_outcomes,
                        seed=eval_seed + 1701,
                        scene_count=int(args.final_test_scene_count),
                        scene_weight_map=eval_scene_weight_map,
                        prototype_finetune=bool(final_test_uses_chain),
                        prototype_chain_backend=str(final_test_chain_backend),
                        prototype_chain_rpc_endpoint=str(final_test_chain_rpc_endpoint),
                        prototype_chain_id=str(final_test_chain_id),
                        prototype_chain_rpc_timeout_s=float(final_test_chain_rpc_timeout_s),
                        prototype_chain_rpc_strict=bool(final_test_chain_rpc_strict),
                        prototype_chain_execution_mode=str(final_test_chain_execution_mode),
                        prototype_chain_reset_policy=str(final_test_chain_reset_policy),
                        prototype_chain_run_id=str(final_test_chain_run_id),
                        prototype_chain_rpc_method_snapshot=str(args.prototype_chain_rpc_method_snapshot),
                        prototype_chain_rpc_method_select=str(args.prototype_chain_rpc_method_select),
                        prototype_chain_rpc_method_round=str(args.prototype_chain_rpc_method_round),
                        prototype_chain_rpc_method_ingest=str(args.prototype_chain_rpc_method_ingest),
                        prototype_chain_rpc_method_reset=str(args.prototype_chain_rpc_method_reset),
                        prototype_chain_shadow_consensus_rpc=bool(final_test_chain_shadow_rpc),
                        prototype_local_base_latency_ms=float(args.prototype_local_base_latency_ms),
                        prototype_local_latency_jitter_ms=float(args.prototype_local_latency_jitter_ms),
                        prototype_local_node_failure_prob=float(args.prototype_local_node_failure_prob),
                        prototype_local_confirmation_delay_rounds=int(args.prototype_local_confirmation_delay_rounds),
                        prototype_local_snapshot_lag_rounds=int(args.prototype_local_snapshot_lag_rounds),
                        prototype_local_recruitment_window=float(args.prototype_local_recruitment_window),
                        disable_online_guidance=bool(int(args.final_test_disable_online_guidance)),
                        split_role="test",
                        final_test_force_m=int(args.final_test_force_m),
                        final_test_force_n=int(args.final_test_force_n),
                        final_test_resource_penalty_scale=float(args.final_test_resource_penalty_scale),
                        final_test_resource_score_weight=float(args.final_test_resource_score_weight),
                        final_test_channel_mode=str(args.final_test_channel_mode),
                    )
                    final_test_info["eval_score"] = float(_eval_score(final_test_info, args))
                    final_test_info["eval_weighted_score"] = float(_weighted_eval_score(final_test_info, args))
                    final_test_output = (
                        Path(_resolve(ROOT, str(args.final_test_output)))
                        if str(args.final_test_output).strip()
                        else model_path.with_name(f"{model_path.stem}_final_test.json")
                    )
                    final_test_payload = {
                        "split_role": "test",
                        "score_version": PROTO_SCORE_VERSION,
                        "model_selector": str(args.final_test_model_selector),
                        "checkpoint_path": selected_checkpoint,
                        "test_set_dir": str(final_test_set_dir),
                        "test_outcomes": str(final_test_outcomes),
                        "chain": {
                            "backend": str(final_test_chain_backend),
                            "execution_mode": str(final_test_chain_execution_mode),
                            "rpc_endpoint": str(final_test_chain_rpc_endpoint),
                            "chain_id": str(final_test_chain_id),
                            "run_id": str(final_test_chain_run_id),
                            "shadow_consensus_rpc": int(bool(final_test_chain_shadow_rpc)),
                        },
                        "metrics": final_test_info,
                    }
                    final_test_output.write_text(
                        json.dumps(final_test_payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    print(
                        "[FINAL-TEST] "
                        f"selector={str(args.final_test_model_selector)} "
                        f"split=test "
                        f"match={float(final_test_info.get('eval_match_rate', 0.0)):.3f} "
                        f"macro={float(final_test_info.get('eval_macro_match_rate', 0.0)):.3f} "
                        f"weighted_match={float(final_test_info.get('eval_weighted_match_rate', 0.0)):.3f} "
                        f"score={float(final_test_info.get('eval_score', 0.0)):.3f} "
                        f"weighted_score={float(final_test_info.get('eval_weighted_score', 0.0)):.3f} "
                        f"-> {final_test_output}"
                    )


if __name__ == "__main__":
    main()

