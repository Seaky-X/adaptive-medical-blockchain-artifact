# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple
import math
import random


CHANNELS = ("SEC", "URG", "NOR")


@dataclass
class Tx:
    tx_id: int
    ch: str
    urgency: float
    privacy: float
    complexity: float
    created_round: int
    deadline_round: int


@dataclass
class Action:
    ch: str
    m: int
    n: int


@dataclass
class RoundMetrics:
    reward: float
    match: float
    macro_match: float
    phi: float
    s_score: float
    d_score: float
    e_score: float
    used: int
    m: int
    n: int
    overdue_total: int
    pool_total: int


@dataclass
class SimConfig:
    m_min: int = 4
    m_max: int = 11
    n_min: int = 20
    n_max: int = 220
    validator_count: int = 31
    tx_gen_rate: int = 120
    steps: int = 50
    malicious_ratio: float = 0.18
    sec_deadline: Tuple[int, int] = (14, 24)
    urg_deadline: Tuple[int, int] = (4, 8)
    nor_deadline: Tuple[int, int] = (10, 18)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def jain(values: Iterable[float]) -> float:
    vals = [max(0.0, float(v)) for v in values]
    if not vals:
        return 0.0
    s = sum(vals)
    ss = sum(v * v for v in vals)
    return (s * s) / (len(vals) * ss) if ss > 1e-12 else 0.0


def scenario_probs(scene: str) -> Dict[str, float]:
    scene = str(scene)
    if scene == "balanced":
        return {"SEC": 1 / 3, "URG": 1 / 3, "NOR": 1 / 3}
    if scene == "sec_heavy":
        return {"SEC": 0.62, "URG": 0.16, "NOR": 0.22}
    if scene == "urg_heavy":
        return {"SEC": 0.16, "URG": 0.66, "NOR": 0.18}
    if scene == "nor_heavy":
        return {"SEC": 0.16, "URG": 0.18, "NOR": 0.66}
    return {"SEC": 0.28, "URG": 0.25, "NOR": 0.47}


def sample_channel(rng: random.Random, probs: Dict[str, float]) -> str:
    r = rng.random()
    acc = 0.0
    for ch in CHANNELS:
        acc += probs.get(ch, 0.0)
        if r <= acc:
            return ch
    return "NOR"


def sample_tx(rng: random.Random, tx_id: int, ch: str, round_id: int, cfg: SimConfig) -> Tx:
    if ch == "SEC":
        urgency = rng.uniform(0.20, 0.62)
        privacy = rng.uniform(0.72, 1.00)
        complexity = rng.uniform(0.48, 0.92)
        lo, hi = cfg.sec_deadline
    elif ch == "URG":
        urgency = rng.uniform(0.78, 1.00)
        privacy = rng.uniform(0.18, 0.62)
        complexity = rng.uniform(0.24, 0.72)
        lo, hi = cfg.urg_deadline
    else:
        urgency = rng.uniform(0.20, 0.58)
        privacy = rng.uniform(0.20, 0.58)
        complexity = rng.uniform(0.32, 0.78)
        lo, hi = cfg.nor_deadline
    return Tx(
        tx_id=int(tx_id),
        ch=ch,
        urgency=float(urgency),
        privacy=float(privacy),
        complexity=float(complexity),
        created_round=int(round_id),
        deadline_round=int(round_id + rng.randint(int(lo), int(hi))),
    )


def generate_arrivals(rng: random.Random, round_id: int, cfg: SimConfig, scene: str, next_tx_id: int) -> Tuple[List[Tx], int]:
    probs = scenario_probs(scene)
    # Deterministic-ish rate with light noise, avoids requiring numpy.
    count = max(0, int(round(cfg.tx_gen_rate * rng.uniform(0.78, 1.22))))
    arrivals: List[Tx] = []
    for _ in range(count):
        ch = sample_channel(rng, probs)
        arrivals.append(sample_tx(rng, next_tx_id, ch, round_id, cfg))
        next_tx_id += 1
    return arrivals, next_tx_id


def queue_stats(pools: Dict[str, List[Tx]], round_id: int) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for ch in CHANNELS:
        q = pools[ch]
        if not q:
            out[ch] = {
                "q": 0.0,
                "oldest": 0.0,
                "overdue": 0.0,
                "overdue_frac": 0.0,
                "alpha": 1 / 3,
                "beta": 1 / 3,
                "gamma": 1 / 3,
            }
            continue
        overdue = sum(1 for tx in q if round_id > tx.deadline_round)
        oldest = max(round_id - tx.created_round for tx in q)
        alpha = sum(tx.privacy for tx in q[:200]) / min(len(q), 200)
        beta = sum(tx.urgency for tx in q[:200]) / min(len(q), 200)
        gamma = sum(tx.complexity for tx in q[:200]) / min(len(q), 200)
        s = max(1e-9, alpha + beta + gamma)
        out[ch] = {
            "q": float(len(q)),
            "oldest": float(oldest),
            "overdue": float(overdue),
            "overdue_frac": float(overdue / max(1, len(q))),
            "alpha": float(alpha / s),
            "beta": float(beta / s),
            "gamma": float(gamma / s),
        }
    return out


def target_channel(stats: Dict[str, Dict[str, float]]) -> str:
    scores = {}
    for ch in CHANNELS:
        st = stats[ch]
        semantic = {"SEC": st["alpha"], "URG": st["beta"], "NOR": st["gamma"]}[ch]
        scores[ch] = 0.48 * semantic + 0.32 * min(1.0, st["q"] / 180.0) + 0.20 * st["overdue_frac"]
    return max(CHANNELS, key=lambda ch: scores[ch])


def pop_block(pools: Dict[str, List[Tx]], ch: str, n: int) -> List[Tx]:
    q = pools[ch]
    used = min(max(0, int(n)), len(q))
    block = q[:used]
    del q[:used]
    return block


def utility(ch: str, block: List[Tx], m: int, n: int, cfg: SimConfig) -> Tuple[float, float, float, float]:
    if block:
        alpha = sum(tx.privacy for tx in block) / len(block)
        beta = sum(tx.urgency for tx in block) / len(block)
        gamma = sum(tx.complexity for tx in block) / len(block)
    else:
        alpha = beta = gamma = 1 / 3
    w_sum = max(1e-9, alpha + beta + gamma)
    alpha, beta, gamma = alpha / w_sum, beta / w_sum, gamma / w_sum
    m_norm = (m - cfg.m_min) / max(1, cfg.m_max - cfg.m_min)
    n_norm = n / max(1, cfg.n_max)
    s_score = clamp(0.54 + 0.42 * m_norm - 0.18 * cfg.malicious_ratio, 0.0, 1.0)
    # Higher is better. Larger committees and blocks increase latency.
    delay_pen = 0.18 * m_norm + 0.42 * n_norm + (0.16 if ch == "URG" else 0.06)
    d_score = clamp(1.0 - delay_pen, 0.0, 1.0)
    # Higher is better. Larger committee and unused block capacity cost more.
    e_pen = 0.58 * m_norm + 0.26 * n_norm
    e_score = clamp(1.0 - e_pen, 0.0, 1.0)
    phi = alpha * s_score + beta * d_score + gamma * e_score
    return float(s_score), float(d_score), float(e_score), float(phi)


def round_reward(ch: str, target: str, block: List[Tx], m: int, n: int, cfg: SimConfig, pools: Dict[str, List[Tx]], round_id: int) -> RoundMetrics:
    s_score, d_score, e_score, phi = utility(ch, block, m, n, cfg)
    stats = queue_stats(pools, round_id)
    overdue_total = int(sum(st["overdue"] for st in stats.values()))
    pool_total = int(sum(st["q"] for st in stats.values()))
    match = 1.0 if ch == target else 0.0
    util = len(block) / max(1, n)
    overalloc = max(0.0, 1.0 - util)
    reward = 4.0 * phi + 1.0 * match + 0.015 * len(block) - 0.012 * overdue_total - 0.35 * overalloc
    return RoundMetrics(
        reward=float(reward),
        match=float(match),
        macro_match=float(match),
        phi=float(phi),
        s_score=float(s_score),
        d_score=float(d_score),
        e_score=float(e_score),
        used=int(len(block)),
        m=int(m),
        n=int(n),
        overdue_total=int(overdue_total),
        pool_total=int(pool_total),
    )

