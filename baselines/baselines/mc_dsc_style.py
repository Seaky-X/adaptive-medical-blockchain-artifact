# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List

from .common import CHANNELS, Action, SimConfig, Tx
from .formula_utils import iterative_configuration, mc_dsc_closed_form_n, mc_dsc_terms


class MCDSCStylePolicy:
    """MC-DSC-style dynamic secure resource configuration baseline.

    This version follows MC-DSC's Eq. (16)-(20): minimize a weighted
    latency/security/cost objective, compute block size by the derivative
    condition, and search the consensus-node count using Algorithm 2.
    """

    def __init__(self, formula_mode: str = "strict") -> None:
        self.formula_mode = str(formula_mode or "strict").lower()
        self.name = f"mc_dsc_style_{self.formula_mode}"

    def select_channel(self, pools: Dict[str, List[Tx]], stats: Dict[str, Dict[str, float]], cfg: SimConfig, round_id: int) -> str:
        del pools, cfg, round_id
        scores = {}
        for ch in CHANNELS:
            st = stats[ch]
            security_need = st["alpha"] if ch == "SEC" else 0.45 * st["alpha"]
            urgency_need = st["beta"] if ch == "URG" else 0.35 * st["beta"]
            queue_need = min(1.0, st["q"] / 180.0)
            scores[ch] = 0.38 * security_need + 0.30 * urgency_need + 0.22 * queue_need + 0.10 * st["overdue_frac"]
        return max(CHANNELS, key=lambda c: scores[c])

    def configure(self, ch: str, cfg: SimConfig) -> Action:
        formula_cfg = iterative_configuration(
            cfg=cfg,
            ch=ch,
            family="mc_dsc",
            closed_form_n=mc_dsc_closed_form_n,
            term_fn=mc_dsc_terms,
            mode=self.formula_mode,
        )
        return Action(ch=ch, m=formula_cfg.m, n=formula_cfg.n)

    def select(self, pools: Dict[str, List[Tx]], stats: Dict[str, Dict[str, float]], cfg: SimConfig, round_id: int) -> Action:
        ch = self.select_channel(pools, stats, cfg, round_id)
        return self.configure(ch, cfg)
