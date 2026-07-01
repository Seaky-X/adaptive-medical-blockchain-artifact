# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

from chain.adapters import BlockSelection, CHANNELS, PendingTxRecord, TxPoolSnapshot


@dataclass
class MempoolService:
    pending: Dict[str, List[PendingTxRecord]] = field(default_factory=lambda: {ch: [] for ch in CHANNELS})
    recent_arrivals: Dict[str, List[PendingTxRecord]] = field(default_factory=lambda: {ch: [] for ch in CHANNELS})

    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        for record in records:
            ch = str(record.ch)
            if ch not in self.pending:
                continue
            self.pending[ch].append(record)
            self.recent_arrivals[ch].append(record)

    def consume_selection(self, selection: BlockSelection) -> None:
        if not selection.txs:
            return
        tx_ids = {int(tx.tx_id) for tx in selection.txs}
        channel = str(selection.channel)
        if channel not in self.pending:
            return
        self.pending[channel] = [tx for tx in self.pending[channel] if int(tx.tx_id) not in tx_ids]

    def snapshot(self, *, round_id: int, chain_height: int) -> TxPoolSnapshot:
        snap = TxPoolSnapshot(
            pending={ch: list(self.pending[ch]) for ch in CHANNELS},
            recent_arrivals={ch: list(self.recent_arrivals[ch]) for ch in CHANNELS},
            chain_height=int(chain_height),
            round_id=int(round_id),
        )
        self.recent_arrivals = {ch: [] for ch in CHANNELS}
        return snap

    def reset(self) -> None:
        self.pending = {ch: [] for ch in CHANNELS}
        self.recent_arrivals = {ch: [] for ch in CHANNELS}

