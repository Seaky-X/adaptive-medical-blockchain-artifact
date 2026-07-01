# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Tuple

from .common import CHANNELS, SimConfig, clamp


@dataclass(frozen=True)
class NodeProfile:
    node_id: int
    compute: float
    cost_rate: float
    response_time: float


@dataclass(frozen=True)
class FormulaConfig:
    m: int
    n: int
    objective: float
    latency_term: float
    security_term: float
    cost_term: float


@dataclass(frozen=True)
class FormulaScale:
    latency_scale: float = 1.0
    security_scale: float = 1.0
    cost_scale: float = 1.0
    n_scale: float = 1.0


def formula_scale(mode: str, *, family: str) -> FormulaScale:
    mode = str(mode or "strict").lower()
    if mode == "strict":
        return FormulaScale()
    if mode != "calibrated":
        raise ValueError(f"unsupported formula mode: {mode}")
    # The paper equations are preserved, but the normalized terms are
    # calibrated to our 31-node validation environment. This avoids the
    # security term dominating the stopping condition in the small m range.
    if family == "medge":
        return FormulaScale(latency_scale=5.8, security_scale=0.08, cost_scale=6.2, n_scale=0.58)
    return FormulaScale(latency_scale=2.5, security_scale=0.24, cost_scale=2.8, n_scale=0.82)


def deterministic_node_profiles(cfg: SimConfig) -> List[NodeProfile]:
    """Create deterministic validator profiles used by both paper baselines.

    The original papers assume heterogeneous validator response time,
    computation power, and resource price. Our simulator does not carry real
    node profiles, so we generate a fixed synthetic pool from the validator
    count. This keeps the baseline deterministic and comparable across seeds.
    """

    nodes: List[NodeProfile] = []
    for i in range(int(cfg.validator_count)):
        compute = 0.72 + 0.045 * (i % 7) + 0.11 * ((i * 37) % 11) / 10.0
        cost_rate = 0.68 + 0.035 * (i % 5) + 0.08 * ((i * 19) % 13) / 12.0
        response_time = (1.0 / max(0.2, compute)) + 0.018 * (i % 9)
        nodes.append(NodeProfile(i, float(compute), float(cost_rate), float(response_time)))
    return sorted(nodes, key=lambda n: n.response_time)


def channel_weights(ch: str, *, family: str) -> Tuple[float, float, float]:
    """Return alpha/beta/gamma weights for latency/security/cost.

    MEdge-Chain and MC-DSC both optimize a weighted objective over latency,
    security, and cost. MC-DSC explicitly states that emergency data assigns a
    larger latency weight and high-security data assigns a larger security
    weight. MEdge-Chain uses urgent, high-security, and normal channels with
    the same interpretation.
    """

    if ch == "URG":
        return (0.62, 0.18, 0.20)
    if ch == "SEC":
        return (0.22, 0.58, 0.20)
    if family == "medge":
        return (0.34, 0.25, 0.41)
    return (0.30, 0.25, 0.45)


def _sum_cost_compute(nodes: Iterable[NodeProfile], m: int) -> float:
    selected = list(nodes)[: max(1, int(m))]
    return float(sum(n.cost_rate * n.compute for n in selected))


def medge_terms(
    *,
    nodes: List[NodeProfile],
    m: int,
    n: int,
    alpha: float,
    beta: float,
    gamma: float,
    cfg: SimConfig,
    mode: str = "strict",
) -> Tuple[float, float, float, float]:
    """MEdge-Chain Eq. (12)-(17) style normalized objective.

    Objective: U = alpha * L/Lmax + beta * Smax/S + gamma * C/Cmax.
    L follows the paper's block verification latency components, S increases
    with validator count, and C is the per-block validator computation cost.
    """

    selected = nodes[: max(1, int(m))]
    min_compute = min(n.compute for n in selected)
    sum_cost_compute = _sum_cost_compute(nodes, m)
    tx_size = 1.0
    downlink = 42.0
    uplink = 38.0
    verify_resource = 1.8
    broadcast_coef = 0.34
    feedback_size = 0.7
    scale_q = 2.0
    epsilon = 0.42

    latency = (n * tx_size / downlink) + (verify_resource / min_compute) + (broadcast_coef * n * tx_size / max(1, m)) + (feedback_size / uplink)
    security = epsilon * (max(1, m) ** scale_q)
    cost = sum_cost_compute / max(1, n)

    l_max = (cfg.n_max * tx_size / downlink) + (verify_resource / 0.55) + (broadcast_coef * cfg.n_max * tx_size / max(1, cfg.m_min)) + (feedback_size / uplink)
    s_max = epsilon * (cfg.m_max ** scale_q)
    c_max = _sum_cost_compute(nodes, cfg.m_max) / max(1, cfg.n_min)
    scale = formula_scale(mode, family="medge")
    latency_term = scale.latency_scale * latency / max(1e-9, l_max)
    security_term = scale.security_scale * s_max / max(1e-9, security)
    cost_term = scale.cost_scale * cost / max(1e-9, c_max)
    objective = alpha * latency_term + beta * security_term + gamma * cost_term
    return float(objective), float(latency_term), float(security_term), float(cost_term)


def medge_closed_form_n(*, nodes: List[NodeProfile], m: int, alpha: float, gamma: float, cfg: SimConfig, mode: str = "strict") -> int:
    """MEdge-Chain Eq. (18)-(19) closed-form block size."""

    tx_size = 1.0
    downlink = 42.0
    broadcast_coef = 0.34
    sum_cost_compute = _sum_cost_compute(nodes, m)
    l_max = (cfg.n_max * tx_size / downlink) + (1.8 / 0.55) + (broadcast_coef * cfg.n_max * tx_size / max(1, cfg.m_min)) + (0.7 / 38.0)
    c_max = _sum_cost_compute(nodes, cfg.m_max) / max(1, cfg.n_min)
    latency_slope = (tx_size / downlink) + (broadcast_coef * tx_size / max(1, m))
    numerator = gamma * sum_cost_compute / max(1e-9, c_max)
    denominator = alpha * latency_slope / max(1e-9, l_max)
    n_star = formula_scale(mode, family="medge").n_scale * math.sqrt(max(1e-9, numerator / max(1e-9, denominator)))
    return int(round(clamp(n_star, cfg.n_min, cfg.n_max)))


def mc_dsc_terms(
    *,
    nodes: List[NodeProfile],
    m: int,
    n: int,
    alpha: float,
    beta: float,
    gamma: float,
    cfg: SimConfig,
    mode: str = "strict",
) -> Tuple[float, float, float, float]:
    """MC-DSC Eq. (16)-(19) style normalized objective.

    Objective: P = alpha*l/lmax + beta*smax/s + gamma*c/cmax.
    Eq. (17): l = m/b + n/f + S/p. Eq. (18): s=m/V and
    c=sum(rho_i*x_i)/n. Eq. (19) motivates larger m under attack risk.
    """

    selected = nodes[: max(1, int(m))]
    avg_compute = sum(n.compute for n in selected) / max(1, len(selected))
    sum_cost_compute = _sum_cost_compute(nodes, m)
    bandwidth = 18.0
    confirm_speed = 34.0
    tx_size = 1.0

    latency = (m / bandwidth) + (n / confirm_speed) + (tx_size / max(1e-9, avg_compute))
    security = max(1e-9, m / max(1, cfg.validator_count))
    attack_penalty = 1.0 + float(cfg.malicious_ratio)
    cost = attack_penalty * sum_cost_compute / max(1, n)

    l_max = (cfg.m_max / bandwidth) + (cfg.n_max / confirm_speed) + (tx_size / 0.55)
    s_max = cfg.m_max / max(1, cfg.validator_count)
    c_max = (1.0 + cfg.malicious_ratio) * _sum_cost_compute(nodes, cfg.m_max) / max(1, cfg.n_min)
    scale = formula_scale(mode, family="mc_dsc")
    latency_term = scale.latency_scale * latency / max(1e-9, l_max)
    security_term = scale.security_scale * s_max / max(1e-9, security)
    cost_term = scale.cost_scale * cost / max(1e-9, c_max)
    objective = alpha * latency_term + beta * security_term + gamma * cost_term
    return float(objective), float(latency_term), float(security_term), float(cost_term)


def mc_dsc_closed_form_n(*, nodes: List[NodeProfile], m: int, alpha: float, gamma: float, cfg: SimConfig, mode: str = "strict") -> int:
    """MC-DSC Eq. (20) and Algorithm 2 closed-form block size."""

    confirm_speed = 34.0
    sum_cost_compute = (1.0 + cfg.malicious_ratio) * _sum_cost_compute(nodes, m)
    l_max = (cfg.m_max / 18.0) + (cfg.n_max / confirm_speed) + (1.0 / 0.55)
    c_max = (1.0 + cfg.malicious_ratio) * _sum_cost_compute(nodes, cfg.m_max) / max(1, cfg.n_min)
    latency_slope = 1.0 / confirm_speed
    numerator = gamma * sum_cost_compute / max(1e-9, c_max)
    denominator = alpha * latency_slope / max(1e-9, l_max)
    n_star = formula_scale(mode, family="mc_dsc").n_scale * math.sqrt(max(1e-9, numerator / max(1e-9, denominator)))
    return int(round(clamp(n_star, cfg.n_min, cfg.n_max)))


def iterative_configuration(
    *,
    cfg: SimConfig,
    ch: str,
    family: str,
    closed_form_n: Callable[..., int],
    term_fn: Callable[..., Tuple[float, float, float, float]],
    mode: str = "strict",
) -> FormulaConfig:
    """Algorithm-1/2 style validator search with closed-form block size."""

    nodes = deterministic_node_profiles(cfg)
    alpha, beta, gamma = channel_weights(ch, family=family)
    previous: FormulaConfig | None = None
    best: FormulaConfig | None = None
    for m in range(int(cfg.m_min), int(cfg.m_max) + 1):
        n = int(closed_form_n(nodes=nodes, m=m, alpha=alpha, gamma=gamma, cfg=cfg, mode=mode))
        obj, lat_t, sec_t, cost_t = term_fn(nodes=nodes, m=m, n=n, alpha=alpha, beta=beta, gamma=gamma, cfg=cfg, mode=mode)
        current = FormulaConfig(m=int(m), n=int(n), objective=obj, latency_term=lat_t, security_term=sec_t, cost_term=cost_t)
        if previous is not None:
            security_gain = beta * max(0.0, previous.security_term - current.security_term)
            latency_cost_increase = alpha * max(0.0, current.latency_term - previous.latency_term) + gamma * max(0.0, current.cost_term - previous.cost_term)
            if security_gain < latency_cost_increase:
                best = previous
                break
        previous = current
        best = current
    if best is None:
        best = previous or FormulaConfig(cfg.m_min, cfg.n_min, 0.0, 0.0, 0.0, 0.0)
    return best
