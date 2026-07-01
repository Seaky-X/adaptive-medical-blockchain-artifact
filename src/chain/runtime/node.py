# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from chain.adapters import PendingTxRecord
from chain.runtime.messages import BlockProposal, NodeRoundState
from chain.runtime.pbft_engine import PbftEngine, PbftRoundResult
from chain.runtime.vrf_engine import CommitteePlan, VrfEngine


@dataclass
class PrototypeChainNode:
    node_id: int
    online: bool = True
    is_malicious: bool = False
    vrf_engine: VrfEngine = field(default_factory=VrfEngine)
    pbft_engine: PbftEngine = field(default_factory=PbftEngine)

    def build_proposal(
        self,
        *,
        round_id: int,
        committee_epoch: int,
        channel: str,
        selected_m: int,
        selected_n: int,
        txs: List[PendingTxRecord],
    ) -> BlockProposal:
        return BlockProposal(
            round_id=int(round_id),
            committee_epoch=int(committee_epoch),
            proposer_id=int(self.node_id),
            channel=str(channel),
            selected_m=int(selected_m),
            selected_n=int(selected_n),
            txs=list(txs),
        )

    def run_pbft_round(self, proposal: BlockProposal, plan: CommitteePlan, node_states: Dict[int, NodeRoundState]) -> PbftRoundResult:
        return self.pbft_engine.run_round(proposal, committee_ids=list(plan.committee_ids), node_states=dict(node_states))

