# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from chain.runtime.messages import BlockProposal, CommitCertificate


@dataclass
class LedgerBlock:
    height: int
    round_id: int
    committee_epoch: int
    block_hash: str
    proposer_id: int
    leader_id: int
    channel: str
    selected_m: int
    selected_n: int
    tx_count: int
    tx_ids: List[int] = field(default_factory=list)
    tx_record_ids: List[str] = field(default_factory=list)
    certificate_signers: List[int] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> Dict[str, Any]:
        row = asdict(self)
        row["certificate_signer_count"] = len(self.certificate_signers)
        return row


@dataclass
class PrototypeLedger:
    blocks: List[LedgerBlock] = field(default_factory=list)

    @property
    def height(self) -> int:
        return int(len(self.blocks))

    @property
    def last_block_hash(self) -> str:
        if not self.blocks:
            return ""
        return str(self.blocks[-1].block_hash)

    def append_committed_block(
        self,
        *,
        proposal: BlockProposal,
        certificate: CommitCertificate,
        height: int,
        leader_id: int,
        meta: Dict[str, Any] | None = None,
    ) -> LedgerBlock:
        block = LedgerBlock(
            height=int(height),
            round_id=int(proposal.round_id),
            committee_epoch=int(proposal.committee_epoch),
            block_hash=str(certificate.block_hash),
            proposer_id=int(proposal.proposer_id),
            leader_id=int(leader_id),
            channel=str(proposal.channel),
            selected_m=int(proposal.selected_m),
            selected_n=int(proposal.selected_n),
            tx_count=int(len(proposal.txs)),
            tx_ids=[int(getattr(tx, "tx_id", -1)) for tx in proposal.txs],
            tx_record_ids=[str(getattr(tx, "record_id", "")) for tx in proposal.txs],
            certificate_signers=[int(v) for v in certificate.signer_ids],
            meta=dict(meta or {}),
        )
        self.blocks.append(block)
        return block

    def to_rows(self) -> List[Dict[str, Any]]:
        return [block.to_row() for block in self.blocks]

    def reset(self) -> None:
        self.blocks = []

