from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence


CHANNELS = ("SEC", "URG", "NOR")


@dataclass
class PendingTxRecord:
    tx_id: int
    created_round: int
    deadline_round: int
    ch: str
    urgency: float
    privacy: float
    complexity: float
    size_bytes: int = 512
    record_id: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TxPoolSnapshot:
    pending: Dict[str, Sequence[PendingTxRecord]] = field(default_factory=dict)
    recent_arrivals: Dict[str, Sequence[PendingTxRecord]] = field(default_factory=dict)
    chain_height: Optional[int] = None
    round_id: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def normalized(self) -> "TxPoolSnapshot":
        return TxPoolSnapshot(
            pending={ch: list(self.pending.get(ch, [])) for ch in CHANNELS},
            recent_arrivals={ch: list(self.recent_arrivals.get(ch, [])) for ch in CHANNELS},
            chain_height=self.chain_height,
            round_id=self.round_id,
            meta=dict(self.meta),
        )


@dataclass
class BlockSelection:
    round_id: int
    channel: str
    selected_m: int
    selected_n: int
    used_n: int
    committee_epoch: int = 0
    committee_update_due: bool = False
    committee_update_interval: int = 1
    txs: List[PendingTxRecord] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConsensusRoundRequest:
    round_id: int
    channel: str
    selected_m: int
    selected_n: int
    used_n: int
    committee_epoch: int
    committee_update_due: bool
    committee_update_interval: int
    malicious_ratio: float
    net_bw_mbps: float
    base_net_lat: float
    txs: List[PendingTxRecord] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


def empty_consensus_result() -> Dict[str, float]:
    return {
        "S": 0.0,
        "D": 0.0,
        "E": 0.0,
        "p_secure": 0.0,
        "t_cons": 0.0,
        "e_cons": 0.0,
        "malicious_ratio": 0.0,
        "leader_id": -1.0,
        "leader_is_malicious": 0,
        "p_hat": 0.0,
        "leader_mal": 0,
        "commit": 0,
        "committee_size": 0,
        "committee_requested_size": 0,
        "committee_online_count": 0,
        "committee_honest_count": 0,
        "committee_malicious_count": 0,
        "committee_epoch": 0,
        "committee_updated": 0,
        "committee_update_interval": 1,
        "recruit_ratio": 0.0,
        "backup_fill_used": 0,
        "t_recruit": 0.0,
        "t_build": 0.0,
        "t_pbft": 0.0,
        "t_vrf": 0.0,
        "leader_prev_id": -1.0,
        "leader_next_id": -1.0,
        "vrf_valid_count": 0,
        "malicious_count": 0,
        "pbft_prepare_votes": 0,
        "pbft_commit_votes": 0,
        "pbft_event_count": 0,
        "certificate_signer_count": 0,
        "chain_height": 0,
        "ledger_height": 0,
        "block_hash": "",
    }


class ExternalTxPoolAdapter(ABC):
    @abstractmethod
    def fetch_snapshot(self, round_id: int) -> TxPoolSnapshot:
        """Return the current chain-facing mempool snapshot."""

    def on_block_selected(self, selection: BlockSelection) -> None:
        """Optional hook for shadow mode or live block-builder integration."""


class ExternalConsensusAdapter(ABC):
    @abstractmethod
    def run_round(self, request: ConsensusRoundRequest) -> Mapping[str, Any]:
        """Execute or proxy a real PBFT+VRF round and return telemetry."""


def merge_consensus_result(raw: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    merged: MutableMapping[str, Any] = empty_consensus_result()
    if raw:
        merged.update(dict(raw))
    return {k: float(v) if isinstance(v, bool) else v for k, v in merged.items()}

