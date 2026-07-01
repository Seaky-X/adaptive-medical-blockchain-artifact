# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from chain.runtime.messages import BlockProposal, CommitCertificate, NodeRoundState, PbftVote


@dataclass
class PbftRoundResult:
    commit: bool
    block_hash: str
    prepare_votes: List[PbftVote]
    commit_votes: List[PbftVote]
    certificate: CommitCertificate
    prepare_quorum: int
    commit_quorum: int
    online_voters: int
    honest_voters: int
    malicious_voters: int


class PbftEngine:
    """Minimal in-process PBFT skeleton for the prototype chain."""

    def run_round(
        self,
        proposal: BlockProposal,
        committee_ids: List[int],
        node_states: Dict[int, NodeRoundState],
    ) -> PbftRoundResult:
        block_hash = f"blk-{proposal.round_id}-{proposal.proposer_id}-{len(proposal.txs)}"
        prepare_quorum = int((2 * len(committee_ids)) // 3 + 1)
        committee_states = [node_states.get(int(node_id), NodeRoundState(node_id=int(node_id))) for node_id in committee_ids]
        online_states = [state for state in committee_states if bool(state.online)]
        honest_states = [state for state in online_states if not bool(state.malicious)]
        malicious_states = [state for state in online_states if bool(state.malicious)]
        proposer_state = node_states.get(int(proposal.proposer_id), NodeRoundState(node_id=int(proposal.proposer_id)))
        prepare_votes = [
            PbftVote(round_id=proposal.round_id, phase="prepare", voter_id=int(state.node_id), block_hash=block_hash)
            for state in honest_states
        ]
        commit_allowed = bool(proposer_state.online) and (not bool(proposer_state.malicious)) and len(prepare_votes) >= int(prepare_quorum)
        commit_votes = (
            [
                PbftVote(round_id=proposal.round_id, phase="commit", voter_id=int(state.node_id), block_hash=block_hash)
                for state in honest_states
            ]
            if commit_allowed
            else []
        )
        certificate = CommitCertificate(
            round_id=proposal.round_id,
            block_hash=block_hash,
            signer_ids=[int(vote.voter_id) for vote in commit_votes],
        )
        return PbftRoundResult(
            commit=bool(len(commit_votes) >= int(prepare_quorum)),
            block_hash=str(block_hash),
            prepare_votes=prepare_votes,
            commit_votes=commit_votes,
            certificate=certificate,
            prepare_quorum=int(prepare_quorum),
            commit_quorum=int(prepare_quorum),
            online_voters=int(len(online_states)),
            honest_voters=int(len(honest_states)),
            malicious_voters=int(len(malicious_states)),
        )

