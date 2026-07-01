# -*- coding: utf-8 -*-
"""Healthchain-RL-style baseline policy for final-test comparison.

This baseline is intentionally kept outside the proposed PPO training script.
It approximates the style of prior RL blockchain-management work where channel
selection is heuristic and the adaptive policy controls only block/committee
configuration.  In our comparison it receives global txpool pressure, selected
block demand preferences, and chain-risk hints, then outputs dynamic ``m_t`` and
``n_t`` without using the proposed joint PPO heads for ``ch_t,m_t,n_t``.
"""

from __future__ import annotations

from typing import List

import numpy as np


def apply_healthchain_rl_style_mn_override(
    action: np.ndarray,
    eval_env,
    channels: List[str],
) -> np.ndarray:
    """Apply Healthchain-RL-style dynamic ``m_t,n_t`` to a final-test action.

    The input action's channel logits are treated as already decided by a
    heuristic channel selector, e.g. max-pressure or demand-dominant routing.
    Only the committee-size and block-size dimensions are overwritten.
    """
    a = np.asarray(action, dtype=np.float32).copy()
    if a.shape[0] < 5:
        return a

    ch_idx = int(np.clip(int(np.argmax(a[:3])), 0, max(0, len(channels) - 1)))
    ch = str(channels[ch_idx])
    try:
        ctx = eval_env.peek_policy_context(now_round=int(getattr(eval_env, "round_id", 0)))
    except Exception:
        ctx = {}

    q0 = ctx.get("q0", {}) if isinstance(ctx, dict) else {}
    priorities = ctx.get("priorities", {}) if isinstance(ctx, dict) else {}
    profiles = ctx.get("candidate_profiles", {}) if isinstance(ctx, dict) else {}
    profile = profiles.get(ch, {}) if isinstance(profiles, dict) else {}
    candidate_n = int(max(0, profile.get("candidate_n", 0) or 0))
    alpha = float(profile.get("alpha", 1.0 / 3.0) or 0.0)
    beta = float(profile.get("beta", 1.0 / 3.0) or 0.0)
    gamma = float(profile.get("gamma", 1.0 / 3.0) or 0.0)
    pref_sum = float(max(1e-12, alpha + beta + gamma))
    alpha, beta, gamma = alpha / pref_sum, beta / pref_sum, gamma / pref_sum

    try:
        now_round = int(getattr(eval_env, "round_id", 0))
        qr = eval_env.txpool.queue_risk(
            now_round=now_round,
            max_scan=2000,
            grace_rounds=eval_env._overdue_grace_map(),
        )
    except Exception:
        qr = {}

    q_total = float(max(1.0, sum(float(q0.get(c, 0) or 0.0) for c in channels)))
    q_ch = float(q0.get(ch, 0) or 0.0)
    q_share = float(np.clip(q_ch / q_total, 0.0, 1.0))
    pressure = float(np.clip(float(priorities.get(ch, 0.0) or 0.0), 0.0, 1.25))
    overdue_frac = float(np.clip(float(qr.get(ch, {}).get("overdue_frac", 0.0) or 0.0), 0.0, 1.0))
    stale_frac = float(np.clip(float(qr.get(ch, {}).get("stale_frac", 0.0) or 0.0), 0.0, 1.0))
    try:
        rho = float(eval_env._resolve_effective_rho())
    except Exception:
        rho = float(getattr(eval_env.cfg, "rho", 0.0) or 0.0)
    rho_risk = float(np.clip((rho - 0.08) / 0.30, 0.0, 1.0))

    m_min = int(getattr(eval_env.cfg, "m_min", 4))
    m_max = int(max(m_min, getattr(eval_env.cfg, "m_max", m_min)))
    n_min = int(getattr(eval_env.cfg, "n_min", 0))
    n_max = int(max(n_min, getattr(eval_env.cfg, "n_max", n_min)))
    m_span = float(max(1, m_max - m_min))
    n_span = float(max(1, n_max - n_min))

    # Prior-work style mapping: security/risk increases committee size; urgent
    # traffic suppresses large committees to reduce latency.
    ch_m_bias = {"SEC": 0.14, "URG": -0.18, "NOR": -0.04}.get(ch, 0.0)
    m_score = (
        0.34
        + ch_m_bias
        + 0.38 * alpha
        - 0.22 * beta
        + 0.16 * pressure
        + 0.12 * overdue_frac
        + 0.06 * stale_frac
        + 0.10 * rho_risk
    )
    m_target = int(np.clip(round(m_min + np.clip(m_score, 0.0, 1.0) * m_span), m_min, m_max))

    # Block size responds to backlog and complexity; urgent traffic favors
    # smaller blocks for lower confirmation delay.
    ch_n_bias = {"SEC": 0.02, "URG": -0.10, "NOR": 0.10}.get(ch, 0.0)
    n_score = (
        0.22
        + ch_n_bias
        + 0.34 * q_share
        + 0.24 * pressure
        + 0.16 * overdue_frac
        + 0.08 * stale_frac
        + 0.18 * gamma
        + 0.08 * alpha
        - 0.30 * beta
    )
    semantic_n = int(np.clip(round(n_min + np.clip(n_score, 0.0, 1.0) * n_span), n_min, n_max))
    if q_ch <= 0.0 and candidate_n <= 0:
        n_target = 0
    elif candidate_n > 0:
        n_target = int(round(0.55 * float(candidate_n) + 0.45 * float(semantic_n)))
    else:
        n_target = int(semantic_n if q_ch > 0 else 0)

    # Avoid winning by simply over-allocating empty capacity.
    soft_queue_cap = int(max(0, round(q_ch + 0.35 * q_ch * overdue_frac + 0.25 * float(candidate_n))))
    if soft_queue_cap > 0:
        n_target = int(min(n_target, soft_queue_cap))
    if n_target > 0:
        n_target = int(np.clip(n_target, n_min, n_max))
    else:
        n_target = 0

    try:
        a[3] = float(eval_env._encode_execution_committee_level(int(m_target)))
    except Exception:
        a[3] = float(np.clip((float(m_target) - float(m_min)) / float(max(1, m_max - m_min)), 0.0, 1.0))

    try:
        budget_cap = eval_env._execution_n_budget_cap(str(ch), int(m_target), float(rho))
        if budget_cap is None:
            budget_cap = eval_env._execution_n_budget_cap_from_committee(str(ch), int(m_target), float(rho))
        if budget_cap is not None:
            n_target = int(min(int(n_target), int(max(0, budget_cap))))
        a[4] = float(eval_env._encode_execution_budget_level(int(n_target), budget_cap))
    except Exception:
        a[4] = float(np.clip((float(n_target) - float(n_min)) / float(max(1, n_max - n_min)), 0.0, 1.0))

    return np.clip(a, 0.0, 1.0).astype(np.float32)


