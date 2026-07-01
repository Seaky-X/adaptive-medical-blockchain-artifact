# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List

from .common import CHANNELS, Action, SimConfig, Tx
from .formula_utils import iterative_configuration, medge_closed_form_n, medge_terms


class MEdgeChainStylePolicy:
    """MEdge-Chain-style edge-assisted scheduling and BCO baseline.

    This version follows the paper's BCO structure: the channel is selected by
    priority/channel-allocation rules, the block size is computed by the
    closed-form Eq. (18)-(19), and the validator count is found by the
    Algorithm-1 style gain condition.
    """

    def __init__(self, formula_mode: str = "strict") -> None:
        self.formula_mode = str(formula_mode or "strict").lower()
        self.name = f"medge_chain_style_{self.formula_mode}"

    def select_channel(self, pools: Dict[str, List[Tx]], stats: Dict[str, Dict[str, float]], cfg: SimConfig, round_id: int) -> str:
        del pools, cfg, round_id
        scores = {}
        for ch in CHANNELS:
            st = stats[ch]
            if ch == "URG":
                priority = 0.55 * st["beta"] + 0.35 * st["overdue_frac"] + 0.10 * min(1.0, st["oldest"] / 20.0)
            elif ch == "SEC":
                priority = 0.50 * st["alpha"] + 0.30 * min(1.0, st["q"] / 160.0) + 0.20 * st["overdue_frac"]
            else:
                priority = 0.45 * min(1.0, st["q"] / 160.0) + 0.35 * st["gamma"] + 0.20 * st["overdue_frac"]
            scores[ch] = float(priority)
        return max(CHANNELS, key=lambda c: scores[c])

    def configure(self, ch: str, cfg: SimConfig) -> Action:
        formula_cfg = iterative_configuration(
            cfg=cfg,
            ch=ch,
            family="medge",
            closed_form_n=medge_closed_form_n,
            term_fn=medge_terms,
            mode=self.formula_mode,
        )
        return Action(ch=ch, m=formula_cfg.m, n=formula_cfg.n)

    def select(self, pools: Dict[str, List[Tx]], stats: Dict[str, Dict[str, float]], cfg: SimConfig, round_id: int) -> Action:
        ch = self.select_channel(pools, stats, cfg, round_id)
        return self.configure(ch, cfg)
