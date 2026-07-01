from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from chain.adapters import (
    BlockSelection,
    ConsensusRoundRequest,
    ExternalConsensusAdapter,
    ExternalTxPoolAdapter,
    TxPoolSnapshot,
    empty_consensus_result,
)


@dataclass
class JsonRpcTxPoolAdapter(ExternalTxPoolAdapter):
    """Placeholder adapter for an external tx-pool service."""

    rpc_url: str
    chain_id: str = "pbft-vrf-testnet"

    def fetch_snapshot(self, round_id: int) -> TxPoolSnapshot:
        raise NotImplementedError(
            "JsonRpcTxPoolAdapter is a placeholder. A concrete implementation "
            "should fetch SEC/URG/NOR queue states and pending transaction "
            "metadata from the blockchain or off-chain controller."
        )

    def on_block_selected(self, selection: BlockSelection) -> None:
        # Shadow mode only records the selected block configuration. A live
        # implementation can forward selected transactions to a block builder.
        return None


@dataclass
class PbftVrfConsensusAdapter(ExternalConsensusAdapter):
    """Placeholder adapter for an external PBFT+VRF consensus service."""

    rpc_url: str
    node_id: str

    def run_round(self, request: ConsensusRoundRequest) -> Mapping[str, Any]:
        raise NotImplementedError(
            "PbftVrfConsensusAdapter is a placeholder. A concrete implementation "
            "should execute the selected channel, committee size, and block size, "
            "then return consensus telemetry."
        )


def build_consensus_telemetry(
    *,
    committee_size: int,
    committee_requested_size: Optional[int] = None,
    committee_online_count: Optional[int] = None,
    committee_honest_count: Optional[int] = None,
    committee_malicious_count: Optional[int] = None,
    committee_epoch: int = 0,
    committee_updated: bool = False,
    committee_update_interval: int = 1,
    t_recruit: float,
    t_build: float,
    t_pbft: float,
    t_vrf: float,
    commit: bool,
    leader_prev_id: float = -1.0,
    leader_next_id: float = -1.0,
    p_secure: float = 1.0,
    e_cons: float = 0.0,
    malicious_ratio: float = 0.0,
    backup_fill_used: int = 0,
    recruit_ratio: float = 1.0,
    vrf_valid_count: int = 0,
    malicious_count: int = 0,
    pbft_prepare_votes: int = 0,
    pbft_commit_votes: int = 0,
    pbft_event_count: int = 0,
    certificate_signer_count: int = 0,
    chain_height: int = 0,
    ledger_height: int = 0,
    block_hash: str = "",
) -> Dict[str, float]:
    out = empty_consensus_result()
    t_cons = float(t_recruit + t_build + t_pbft + t_vrf)
    d_score = float(max(0.0, min(1.0, 1.0 / (1.0 + t_cons))))
    e_score = float(max(0.0, min(1.0, 1.0 / (1.0 + float(e_cons)))))
    out.update(
        {
            "S": float(p_secure if commit else 0.25 * p_secure),
            "D": d_score,
            "E": e_score,
            "p_secure": float(p_secure),
            "t_cons": t_cons,
            "e_cons": float(e_cons),
            "malicious_ratio": float(malicious_ratio),
            "p_hat": float(malicious_ratio),
            "commit": int(bool(commit)),
            "committee_size": int(committee_size),
            "committee_requested_size": int(committee_size if committee_requested_size is None else committee_requested_size),
            "committee_online_count": int(committee_size if committee_online_count is None else committee_online_count),
            "committee_honest_count": int(committee_size if committee_honest_count is None else committee_honest_count),
            "committee_malicious_count": int(0 if committee_malicious_count is None else committee_malicious_count),
            "committee_epoch": int(committee_epoch),
            "committee_updated": int(bool(committee_updated)),
            "committee_update_interval": int(max(1, committee_update_interval)),
            "recruit_ratio": float(recruit_ratio),
            "backup_fill_used": int(backup_fill_used),
            "t_recruit": float(t_recruit),
            "t_build": float(t_build),
            "t_pbft": float(t_pbft),
            "t_vrf": float(t_vrf),
            "leader_prev_id": float(leader_prev_id),
            "leader_next_id": float(leader_next_id),
            "vrf_valid_count": int(vrf_valid_count),
            "malicious_count": int(malicious_count),
            "pbft_prepare_votes": int(pbft_prepare_votes),
            "pbft_commit_votes": int(pbft_commit_votes),
            "pbft_event_count": int(pbft_event_count),
            "certificate_signer_count": int(certificate_signer_count),
            "chain_height": int(chain_height),
            "ledger_height": int(ledger_height),
            "block_hash": str(block_hash),
        }
    )
    return out

