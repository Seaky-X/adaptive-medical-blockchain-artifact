# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np

from env.blockchain_env import BlockchainEnv


@dataclass
class ControllerContext:
    round_id: int
    observation: np.ndarray
    req: str
    alpha: float
    beta: float
    gamma: float
    rho: float
    oracle_ch: str
    selector_target_ch: str
    committee_epoch: int
    committee_update_due: bool
    committee_update_interval: int
    raw: Dict[str, Any]


class ControllerCore:
    """Thin wrapper around BlockchainEnv for chain-side policy inference.

    The environment still owns the domain logic. This helper only collects the
    current round context and decodes a policy action into executable
    `selected_ch / m / n` controls for the prototype chain.
    """

    def __init__(self, env: BlockchainEnv):
        self.env = env

    def observe(self, now_round: Optional[int] = None, rho: Optional[float] = None) -> ControllerContext:
        ctx = self.env.peek_policy_context(now_round=now_round, rho=rho)
        selector_dbg = dict(ctx.get("selector_dbg", {}))
        committee = dict(ctx.get("committee", {}))
        return ControllerContext(
            round_id=int(ctx.get("round_id", self.env.round_id)),
            observation=np.asarray(ctx["state"], dtype=np.float32),
            req=str(ctx.get("req", "NOR")),
            alpha=float(ctx.get("alpha", 0.0)),
            beta=float(ctx.get("beta", 0.0)),
            gamma=float(ctx.get("gamma", 0.0)),
            rho=float(ctx.get("rho", 0.0)),
            oracle_ch=str(selector_dbg.get("oracle_ch", "NOR")),
            selector_target_ch=str(selector_dbg.get("selector_target_ch", "NOR")),
            committee_epoch=int(committee.get("committee_epoch", 0)),
            committee_update_due=bool(committee.get("committee_update_due", 0)),
            committee_update_interval=int(committee.get("committee_update_interval", 1)),
            raw=ctx,
        )

    @staticmethod
    def _as_three_float_list(value: Any, fallback: np.ndarray) -> list[float]:
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
            if arr.size >= 3:
                arr = arr[:3]
            else:
                arr = np.concatenate([arr, fallback[: 3 - arr.size]], axis=0)
        except Exception:
            arr = np.asarray(fallback, dtype=np.float64).reshape(-1)[:3]
        arr = np.clip(arr, 1e-9, None)
        total = float(np.sum(arr))
        if total <= 0.0:
            arr = np.asarray([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        else:
            arr = arr / total
        return [float(x) for x in arr.tolist()]

    def decode_action(
        self,
        action: np.ndarray,
        context: ControllerContext,
        policy_meta: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        env = self.env
        raw = context.raw
        a = env._normalize_action(action)
        action_sel_scores = np.asarray([float(a[0]), float(a[1]), float(a[2])], dtype=np.float64)
        action_sel_scores = np.clip(action_sel_scores, 1e-9, None)
        action_sel_scores = action_sel_scores / float(max(1e-12, np.sum(action_sel_scores)))
        sel_scores = {"SEC": float(action_sel_scores[0]), "URG": float(action_sel_scores[1]), "NOR": float(action_sel_scores[2])}
        action_selected_idx = int(np.argmax(action_sel_scores))
        main_ch = str(("SEC", "URG", "NOR")[action_selected_idx])
        meta = dict(policy_meta or {})
        policy_probs = self._as_three_float_list(meta.get("selector_probs"), action_sel_scores)
        policy_logits_raw = meta.get("selector_logits")
        try:
            policy_logits_arr = np.asarray(policy_logits_raw, dtype=np.float64).reshape(-1)
            if policy_logits_arr.size >= 3:
                policy_logits_arr = policy_logits_arr[:3]
            else:
                policy_logits_arr = np.concatenate(
                    [policy_logits_arr, np.zeros((3 - int(policy_logits_arr.size),), dtype=np.float64)],
                    axis=0,
                )
            policy_logits = [float(x) for x in policy_logits_arr.tolist()]
        except Exception:
            policy_logits = [0.0, 0.0, 0.0]
        policy_argmax_idx = int(np.argmax(np.asarray(policy_probs, dtype=np.float64)))
        policy_selected_idx = int(meta.get("policy_selected_idx", policy_argmax_idx))
        policy_selected_idx = int(np.clip(policy_selected_idx, 0, 2))
        policy_selected_ch = str(meta.get("policy_selected_ch", ("SEC", "URG", "NOR")[policy_selected_idx]))
        decision_mode = str(meta.get("selector_decision_mode", "action_only"))

        if not bool(getattr(env.cfg, "shared_mn_action", False)):
            raise NotImplementedError("Prototype-chain controller currently supports shared_mn_action=True only.")

        action_m_level = float(np.clip(a[3], 0.0, 1.0))
        action_n_level = float(np.clip(a[4], 0.0, 1.0))
        deployable_action_space = bool(env._uses_deployable_action_space())
        m_req = dict(raw.get("m_req", {}))
        if deployable_action_space:
            selected_m = int(env._decode_execution_committee_size(action_m_level))
        else:
            selected_m = int(env._decode_int(action_m_level, env.cfg.m_min, env.cfg.m_max))
            if main_ch == "SEC" and bool(env.cfg.hard_enforce_sec):
                selected_m = int(max(selected_m, int(m_req.get("SEC", selected_m))))
            if main_ch == "URG" and bool(env.cfg.hard_enforce_urg):
                selected_m = int(max(selected_m, int(m_req.get("URG", selected_m))))
            if main_ch == "NOR" and bool(env.cfg.hard_enforce_nor):
                selected_m = int(max(selected_m, int(m_req.get("NOR", selected_m))))

        selected_n = int(env._decode_int(action_n_level, env.cfg.n_min, env.cfg.n_max))
        n_goal = dict(raw.get("n_goal", {}))
        if deployable_action_space:
            selected_n, execution_n_budget_cap = env._decode_execution_budget_n(
                action_n_level,
                ch=str(main_ch),
                committee_size=int(selected_m),
                rho=float(context.rho),
            )
        else:
            goal_delta_cfg = None
            if main_ch == "SEC" and bool(getattr(env.cfg, "sec_goal_delta_action", True)):
                goal_delta_cfg = (
                    float(env.cfg.sec_goal_delta_ratio),
                    float(env.cfg.sec_goal_delta_floor),
                    float(env.cfg.sec_goal_delta_max_span),
                )
            elif main_ch == "URG" and bool(getattr(env.cfg, "urg_goal_delta_action", True)):
                goal_delta_cfg = (
                    float(env.cfg.urg_goal_delta_ratio),
                    float(env.cfg.urg_goal_delta_floor),
                    float(env.cfg.urg_goal_delta_max_span),
                )
            elif main_ch == "NOR" and bool(getattr(env.cfg, "nor_goal_delta_action", True)):
                goal_delta_cfg = (
                    float(env.cfg.nor_goal_delta_ratio),
                    float(env.cfg.nor_goal_delta_floor),
                    float(env.cfg.nor_goal_delta_max_span),
                )
            if goal_delta_cfg is not None:
                goal_ratio, goal_floor, goal_max_span = goal_delta_cfg
                goal_center = float(n_goal.get(main_ch, selected_n))
                goal_span = float(min(goal_max_span, max(goal_floor, goal_ratio * max(1.0, goal_center))))
                goal_delta = float(2.0 * action_n_level - 1.0)
                selected_n = int(np.clip(
                    round(goal_center + goal_delta * goal_span),
                    env.cfg.n_min,
                    env.cfg.n_max,
                ))
            execution_n_budget_cap = env._execution_n_budget_cap(str(main_ch), int(selected_m), float(context.rho))
            if execution_n_budget_cap is not None:
                selected_n = int(np.clip(
                    min(int(selected_n), int(execution_n_budget_cap)),
                    env.cfg.n_min,
                    env.cfg.n_max,
                ))
        selected_n_raw = int(selected_n)
        selected_m_exec = int(selected_m) if deployable_action_space else int(env._effective_execution_committee_size(int(selected_m)))
        q0 = dict(raw.get("q0", {}))
        used_n = int(min(selected_n, int(q0.get(main_ch, 0))))
        return {
            "selected_ch": str(main_ch),
            "sel_score_SEC": float(sel_scores["SEC"]),
            "sel_score_URG": float(sel_scores["URG"]),
            "sel_score_NOR": float(sel_scores["NOR"]),
            "action_selected_idx": int(action_selected_idx),
            "action_selected_ch": str(main_ch),
            "policy_selected_idx": int(policy_selected_idx),
            "policy_selected_ch": str(policy_selected_ch),
            "policy_selector_prob_SEC": float(policy_probs[0]),
            "policy_selector_prob_URG": float(policy_probs[1]),
            "policy_selector_prob_NOR": float(policy_probs[2]),
            "policy_selector_logit_SEC": float(policy_logits[0]),
            "policy_selector_logit_URG": float(policy_logits[1]),
            "policy_selector_logit_NOR": float(policy_logits[2]),
            "policy_selector_entropy": float(meta.get("selector_entropy", 0.0) or 0.0),
            "policy_selector_decision_mode": str(decision_mode),
            "policy_forced_selector_idx": "" if meta.get("forced_selector_idx") is None else int(meta.get("forced_selector_idx")),
            "selected_m_raw": int(selected_m),
            "selected_m_exec": int(selected_m_exec),
            "selected_m": int(selected_m),
            "selected_n_raw": int(selected_n_raw),
            "selected_n": int(selected_n),
            "selected_n_used": int(used_n),
            "external_n_budget_cap": int(execution_n_budget_cap) if execution_n_budget_cap is not None else 0,
            "selected_m_goal": int(raw.get("m_goal", {}).get(main_ch, selected_m)),
            "selected_n_goal": int(n_goal.get(main_ch, selected_n)),
            "committee_epoch": int(context.committee_epoch),
            "committee_update_due": int(context.committee_update_due),
            "committee_update_interval": int(context.committee_update_interval),
            "req": str(context.req),
            "oracle_ch": str(context.oracle_ch),
            "selector_target_ch": str(context.selector_target_ch),
            "rho": float(context.rho),
            "action": np.asarray(a, dtype=np.float32),
            "decision_meta": {
                "selected_ch": str(main_ch),
                "action_selected_ch": str(main_ch),
                "policy_selected_ch": str(policy_selected_ch),
                "policy_selector_prob_SEC": float(policy_probs[0]),
                "policy_selector_prob_URG": float(policy_probs[1]),
                "policy_selector_prob_NOR": float(policy_probs[2]),
                "policy_selector_entropy": float(meta.get("selector_entropy", 0.0) or 0.0),
                "policy_selector_decision_mode": str(decision_mode),
                "selector_target_ch": str(context.selector_target_ch),
                "oracle_ch": str(context.oracle_ch),
                "selected_m": int(selected_m),
                "selected_m_exec": int(selected_m_exec),
                "selected_n": int(selected_n),
                "selected_n_used": int(used_n),
            },
        }

