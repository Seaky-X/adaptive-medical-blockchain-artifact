# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from chain.adapters import PendingTxRecord


@dataclass
class BlockProposal:
    round_id: int
    committee_epoch: int
    proposer_id: int
    channel: str
    selected_m: int
    selected_n: int
    txs: List[PendingTxRecord] = field(default_factory=list)
    meta: Dict[str, float] = field(default_factory=dict)


@dataclass
class PbftVote:
    round_id: int
    phase: str
    voter_id: int
    block_hash: str


@dataclass
class CommitCertificate:
    round_id: int
    block_hash: str
    signer_ids: List[int] = field(default_factory=list)


@dataclass
class NodeRoundState:
    node_id: int
    online: bool = True
    malicious: bool = False

