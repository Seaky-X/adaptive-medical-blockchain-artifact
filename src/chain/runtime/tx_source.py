# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from chain.adapters import PendingTxRecord
from env.physionet2012 import PhysioNet2012Stream


@dataclass
class PrototypeTxSource:
    data_mode: str = "synthetic"
    scene_mode: str = "real"
    tx_gen_rate: int = 120
    seed: int = 0
    sec_deadline_range: Tuple[int, int] = (14, 24)
    urg_deadline_range: Tuple[int, int] = (4, 8)
    nor_deadline_range: Tuple[int, int] = (10, 18)
    deadline_compress: float = 1.0
    q_priv: float = 0.80
    q_urg: float = 0.80
    min_thr: float = 0.55
    physio_stream: Optional[PhysioNet2012Stream] = None

    def __post_init__(self) -> None:
        self.data_mode = str(self.data_mode)
        self.scene_mode = str(self.scene_mode or "real")
        self.tx_gen_rate = int(max(1, self.tx_gen_rate))
        self.rng = np.random.RandomState(int(self.seed))

    @staticmethod
    def _target_mix_for_mode(mode: str) -> Optional[Tuple[float, float, float]]:
        mode = str(mode or "real")
        if mode == "balanced":
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        if mode == "sec_heavy":
            return (0.70, 0.18, 0.12)
        if mode == "urg_heavy":
            return (0.12, 0.70, 0.18)
        if mode == "nor_heavy":
            return (0.12, 0.18, 0.70)
        return None

    def _sample_synthetic_channel(self) -> str:
        mix = self._target_mix_for_mode(self.scene_mode)
        if mix is None:
            u = float(self.rng.rand())
            p = float(self.rng.rand())
            c = float(self.rng.rand())
            if p >= u and p >= c:
                return "SEC"
            if u >= p and u >= c:
                return "URG"
            return "NOR"
        probs = np.asarray(mix, dtype=np.float64)
        probs = probs / max(1e-9, float(probs.sum()))
        return str(self.rng.choice(["SEC", "URG", "NOR"], p=probs))

    def _sample_synthetic_features(self, channel: str) -> Tuple[float, float, float]:
        if str(channel) == "SEC":
            privacy = float(0.72 + 0.28 * self.rng.rand())
            urgency = float(0.05 + 0.45 * self.rng.rand())
            complexity = float(0.10 + 0.55 * self.rng.rand())
            return urgency, privacy, complexity
        if str(channel) == "URG":
            urgency = float(0.72 + 0.28 * self.rng.rand())
            privacy = float(0.05 + 0.45 * self.rng.rand())
            complexity = float(0.10 + 0.55 * self.rng.rand())
            return urgency, privacy, complexity
        complexity = float(0.72 + 0.28 * self.rng.rand())
        urgency = float(0.10 + 0.55 * self.rng.rand())
        privacy = float(0.10 + 0.55 * self.rng.rand())
        return urgency, privacy, complexity

    def sample_round(self, round_id: int) -> List[PendingTxRecord]:
        round_id = int(round_id)
        if self.data_mode == "physionet" and self.physio_stream is not None:
            batch = self.physio_stream.sample_batch(
                batch_size=int(self.tx_gen_rate),
                q_priv=float(self.q_priv),
                q_urg=float(self.q_urg),
                min_thr=float(self.min_thr),
                sec_deadline_range=self.sec_deadline_range,
                urg_deadline_range=self.urg_deadline_range,
                nor_deadline_range=self.nor_deadline_range,
                deadline_compress=float(self.deadline_compress),
            )
            out: List[PendingTxRecord] = []
            for i, d in enumerate(batch):
                out.append(PendingTxRecord(
                    tx_id=int(self.rng.randint(0, 1_000_000_000)),
                    created_round=round_id,
                    deadline_round=int(round_id + int(d.deadline_offset)),
                    ch=str(d.channel),
                    urgency=float(d.urgency),
                    privacy=float(d.privacy),
                    complexity=float(d.complexity),
                    size_bytes=int(200 + 800 * self.rng.rand()),
                    record_id=str(d.record_id),
                    meta={"source_index": int(i)},
                ))
            return out

        out = []
        for i in range(int(self.tx_gen_rate)):
            ch = self._sample_synthetic_channel()
            u, p, c = self._sample_synthetic_features(ch)
            if ch == "SEC":
                dlo, dhi = self.sec_deadline_range
            elif ch == "URG":
                dlo, dhi = self.urg_deadline_range
            else:
                dlo, dhi = self.nor_deadline_range
            deadline_round = int(round_id + int(self.rng.randint(int(dlo), int(dhi) + 1)))
            out.append(PendingTxRecord(
                tx_id=int(self.rng.randint(0, 1_000_000_000)),
                created_round=round_id,
                deadline_round=deadline_round,
                ch=ch,
                urgency=u,
                privacy=p,
                complexity=c,
                size_bytes=int(200 + 800 * self.rng.rand()),
                record_id=f"synthetic-{round_id}-{i}",
            ))
        return out

