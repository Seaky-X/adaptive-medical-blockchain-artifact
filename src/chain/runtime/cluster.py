# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from chain.runtime.messages import BlockProposal, NodeRoundState
from chain.runtime.node import PrototypeChainNode
from chain.runtime.pbft_engine import PbftRoundResult
from chain.runtime.transport import InMemoryTransport, TransportEvent
from chain.runtime.vrf_engine import CommitteePlan


@dataclass
class ClusterRoundResult:
    pbft: PbftRoundResult
    events: List[TransportEvent] = field(default_factory=list)


class PrototypeCluster:
    """In-process multi-node PBFT+VRF cluster with explicit message logging."""

    def __init__(self, node_count: int) -> None:
        self.node_count = int(max(4, node_count))
        self.nodes = [PrototypeChainNode(node_id=i) for i in range(self.node_count)]
        self.transport = InMemoryTransport()
        self.current_states: Dict[int, NodeRoundState] = {}

    def get_node(self, node_id: int) -> PrototypeChainNode:
        return self.nodes[int(node_id) % len(self.nodes)]

    def _deterministic_order(self, committee_ids: List[int], *, round_id: int, salt: int) -> List[int]:
        return sorted(
            [int(node_id) for node_id in committee_ids],
            key=lambda node_id: int((((round_id + 1) * 1315423911) ^ (salt * 2654435761) ^ (node_id * 97531)) & 0xFFFFFFFF),
        )

    def configure_round(self, *, round_id: int, committee_ids: List[int], malicious_ratio: float) -> Dict[int, NodeRoundState]:
        committee_ids = [int(node_id) for node_id in committee_ids]
        committee_size = int(len(committee_ids))
        malicious_budget = int(max(0, min(committee_size, round(float(max(0.0, malicious_ratio)) * committee_size))))
        offline_budget = int(min(max(0, malicious_budget // 2), max(0, committee_size - 4)))
        malicious_only_budget = int(max(0, malicious_budget - offline_budget))
        offline_ids = set(self._deterministic_order(committee_ids, round_id=int(round_id), salt=17)[:offline_budget])
        remaining = [node_id for node_id in committee_ids if node_id not in offline_ids]
        malicious_ids = set(self._deterministic_order(remaining, round_id=int(round_id), salt=29)[:malicious_only_budget])
        states: Dict[int, NodeRoundState] = {}
        for node in self.nodes:
            state = NodeRoundState(
                node_id=int(node.node_id),
                online=bool(int(node.node_id) in committee_ids and int(node.node_id) not in offline_ids),
                malicious=bool(int(node.node_id) in malicious_ids),
            )
            node.online = bool(state.online)
            node.is_malicious = bool(state.malicious)
            if int(node.node_id) in committee_ids:
                states[int(node.node_id)] = state
        self.current_states = states
        return states

    def active_committee_ids(self, committee_ids: List[int], *, honest_only: bool = False) -> List[int]:
        active: List[int] = []
        for node_id in committee_ids:
            state = self.current_states.get(int(node_id), NodeRoundState(node_id=int(node_id)))
            if not bool(state.online):
                continue
            if bool(honest_only) and bool(state.malicious):
                continue
            active.append(int(node_id))
        return active

    def run_pbft_round(self, *, proposal: BlockProposal, committee_ids: List[int]) -> ClusterRoundResult:
        proposer = self.get_node(int(proposal.proposer_id))
        self.transport.clear()
        receivers = [
            int(node_id)
            for node_id in committee_ids
            if int(node_id) != int(proposal.proposer_id)
            and bool(self.current_states.get(int(node_id), NodeRoundState(node_id=int(node_id))).online)
        ]
        block_hash = f"blk-{proposal.round_id}-{proposal.proposer_id}-{len(proposal.txs)}"
        self.transport.fanout(
            round_id=int(proposal.round_id),
            phase="pre_prepare",
            sender_id=int(proposal.proposer_id),
            receiver_ids=receivers,
            payload_hash=str(block_hash),
        )
        pbft = proposer.run_pbft_round(
            proposal,
            CommitteePlan(
                committee_epoch=int(proposal.committee_epoch),
                committee_ids=[int(node_id) for node_id in committee_ids],
                requested_size=int(len(committee_ids)),
            ),
            node_states=self.current_states,
        )
        for vote in pbft.prepare_votes:
            self.transport.fanout(
                round_id=int(vote.round_id),
                phase="prepare",
                sender_id=int(vote.voter_id),
                receiver_ids=[
                    int(node_id)
                    for node_id in committee_ids
                    if int(node_id) != int(vote.voter_id)
                    and bool(self.current_states.get(int(node_id), NodeRoundState(node_id=int(node_id))).online)
                ],
                payload_hash=str(vote.block_hash),
            )
        for vote in pbft.commit_votes:
            self.transport.fanout(
                round_id=int(vote.round_id),
                phase="commit",
                sender_id=int(vote.voter_id),
                receiver_ids=[
                    int(node_id)
                    for node_id in committee_ids
                    if int(node_id) != int(vote.voter_id)
                    and bool(self.current_states.get(int(node_id), NodeRoundState(node_id=int(node_id))).online)
                ],
                payload_hash=str(vote.block_hash),
            )
        return ClusterRoundResult(pbft=pbft, events=list(self.transport.events))

