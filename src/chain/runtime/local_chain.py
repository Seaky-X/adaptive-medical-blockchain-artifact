# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np

from chain.adapters import BlockSelection, PendingTxRecord, TxPoolSnapshot
from chain.action_mapping import derive_channel_n_budget_caps, map_committee_requested_size
from chain.runtime.cluster import PrototypeCluster
from chain.runtime.ledger import PrototypeLedger
from chain.runtime.mempool_service import MempoolService
from chain.runtime.transport import TransportEvent
from chain.runtime.vrf_engine import CommitteePlan
from chain.stubs import build_consensus_telemetry


@dataclass
class PrototypeChainRuntime:
    node_count: int = 7
    chain_id: str = "pbft-vrf-local"
    mempool: MempoolService = field(default_factory=MempoolService)
    ledger: PrototypeLedger = field(default_factory=PrototypeLedger)
    chain_height: int = 0
    committee_plan: Optional[CommitteePlan] = None
    last_leader_id: int = -1
    last_selection: Optional[BlockSelection] = None
    transport_events: List[TransportEvent] = field(default_factory=list)
    last_committee_online_count: int = 0
    last_committee_honest_count: int = 0
    last_committee_malicious_count: int = 0
    current_seed_hex: str = "genesis"
    last_recruited_ids: List[int] = field(default_factory=list)
    last_backfill_ids: List[int] = field(default_factory=list)
    last_recruitment_window: float = 1.0

    def __post_init__(self) -> None:
        self.node_count = int(max(4, self.node_count))
        self.cluster = PrototypeCluster(node_count=self.node_count)

    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        self.mempool.ingest(records)

    def fetch_snapshot(self, round_id: int) -> TxPoolSnapshot:
        committee_hint = int(self.committee_plan.requested_size) if self.committee_plan is not None else int(min(self.node_count, 4))
        honest_hint = int(self.last_committee_honest_count) if int(self.last_committee_honest_count) > 0 else int(max(3, committee_hint - 1))
        online_hint = int(self.last_committee_online_count) if int(self.last_committee_online_count) > 0 else int(committee_hint)
        malicious_hint = int(self.last_committee_malicious_count) if int(self.last_committee_malicious_count) > 0 else int(max(0, committee_hint - honest_hint))
        caps = derive_channel_n_budget_caps(committee_size=int(committee_hint), honest_count=int(honest_hint))
        malicious_ratio_hint = float(np.clip(float(malicious_hint) / float(max(1, committee_hint)), 0.0, 0.49))
        honest_ratio_hint = float(np.clip(float(honest_hint) / float(max(1, committee_hint)), 0.0, 1.0))
        online_ratio_hint = float(np.clip(float(online_hint) / float(max(1, committee_hint)), 0.0, 1.0))
        snap = self.mempool.snapshot(round_id=int(round_id), chain_height=int(self.chain_height))
        snap.meta.update({
            "prototype_committee_size_hint": int(committee_hint),
            "prototype_committee_online_hint": int(online_hint),
            "prototype_committee_honest_hint": int(honest_hint),
            "prototype_committee_malicious_hint": int(malicious_hint),
            "prototype_committee_online_ratio_hint": float(online_ratio_hint),
            "prototype_committee_honest_ratio_hint": float(honest_ratio_hint),
            "prototype_malicious_ratio_hint": float(malicious_ratio_hint),
            "external_n_budget_cap_SEC": int(caps["SEC"]),
            "external_n_budget_cap_URG": int(caps["URG"]),
            "external_n_budget_cap_NOR": int(caps["NOR"]),
        })
        return snap

    def on_block_selected(self, selection: BlockSelection) -> None:
        self.last_selection = selection
        self.mempool.consume_selection(selection)

    def reset(self) -> None:
        self.mempool.reset()
        self.ledger.reset()
        self.chain_height = 0
        self.committee_plan = None
        self.last_leader_id = -1
        self.last_selection = None
        self.transport_events = []
        self.last_committee_online_count = 0
        self.last_committee_honest_count = 0
        self.last_committee_malicious_count = 0
        self.current_seed_hex = "genesis"
        self.last_recruited_ids = []
        self.last_backfill_ids = []
        self.last_recruitment_window = 1.0
        self.cluster.current_states = {}
        self.cluster.transport.clear()

    def _update_committee(self, *, committee_epoch: int, requested_size: int) -> CommitteePlan:
        requested_size = int(max(4, min(self.node_count, requested_size)))
        recruiter_id = int(self.last_leader_id) if int(self.last_leader_id) >= 0 else int(committee_epoch) % self.node_count
        window = float(np.clip(float(self.last_recruitment_window), 0.01, 1.0))
        all_ids = [int((recruiter_id + 1 + i) % self.node_count) for i in range(self.node_count)]
        response_order = sorted(
            all_ids,
            key=lambda node_id: float((((int(committee_epoch) + 1) * 1103515245 + int(node_id) * 2654435761) & 0xFFFFFFFF)) / float(0xFFFFFFFF),
        )
        recruited_ids = [int(node_id) for node_id in response_order[:requested_size]]
        backfill_ids: List[int] = []
        committee_ids = recruited_ids[:requested_size]
        self.last_recruited_ids = list(recruited_ids)
        self.last_backfill_ids = list(backfill_ids)
        self.committee_plan = CommitteePlan(
            committee_epoch=int(committee_epoch),
            committee_ids=committee_ids,
            requested_size=requested_size,
            recruited_ids=list(recruited_ids),
            backfill_ids=list(backfill_ids),
            delayed_candidate_ids=[],
            recruiter_leader_id=int(recruiter_id),
            recruitment_window=float(window),
        )
        return self.committee_plan

    def ensure_committee(self, *, committee_epoch: int, committee_update_due: bool, requested_size: int) -> CommitteePlan:
        if self.committee_plan is None:
            return self._update_committee(committee_epoch=committee_epoch, requested_size=requested_size)
        if bool(committee_update_due) or int(self.committee_plan.committee_epoch) != int(committee_epoch):
            return self._update_committee(committee_epoch=committee_epoch, requested_size=requested_size)
        return self.committee_plan

    def _map_requested_committee_size(self, selected_m: int, request_meta: Optional[Dict[str, float]] = None) -> int:
        request_meta = dict(request_meta or {})
        if bool(int(request_meta.get("selected_m_is_exec", 0))):
            return int(np.clip(int(selected_m), 4, self.node_count))
        raw_min = int(max(1, request_meta.get("m_min", 3)))
        raw_max = int(max(raw_min, request_meta.get("m_max", max(raw_min, int(selected_m)))))
        return int(map_committee_requested_size(
            int(selected_m),
            raw_m_min=int(raw_min),
            raw_m_max=int(raw_max),
            validator_count=int(self.node_count),
            committee_min=4,
        ))

    def run_round(
        self,
        *,
        round_id: int,
        committee_epoch: int,
        committee_update_due: bool,
        committee_update_interval: int,
        channel: str,
        selected_m: int,
        selected_n: int,
        used_n: int,
        txs: List[PendingTxRecord],
        malicious_ratio: float,
        net_bw_mbps: float,
        base_net_lat: float,
        request_meta: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        request_meta = dict(request_meta or {})
        self.last_recruitment_window = float(np.clip(float(request_meta.get("recruitment_window", 1.0)), 0.01, 1.0))
        effective_committee_size = self._map_requested_committee_size(int(selected_m), request_meta=request_meta)
        plan = self.ensure_committee(
            committee_epoch=int(committee_epoch),
            committee_update_due=bool(committee_update_due),
            requested_size=int(effective_committee_size),
        )
        prev_leader_id = int(self.last_leader_id)
        self.cluster.configure_round(
            round_id=int(round_id),
            committee_ids=list(plan.committee_ids),
            malicious_ratio=float(malicious_ratio),
        )
        online_committee_ids = self.cluster.active_committee_ids(list(plan.committee_ids), honest_only=False)
        leader_pick = self.cluster.get_node(0).vrf_engine.elect_leader(
            list(plan.committee_ids),
            int(round_id),
            eligible_ids=list(online_committee_ids),
            seed_hex=str(self.current_seed_hex),
        )
        proposer = self.cluster.get_node(int(leader_pick.leader_id))
        proposal = proposer.build_proposal(
            round_id=int(round_id),
            committee_epoch=int(plan.committee_epoch),
            channel=str(channel),
            selected_m=int(selected_m),
            selected_n=int(selected_n),
            txs=list(txs),
        )
        cluster_res = self.cluster.run_pbft_round(proposal=proposal, committee_ids=list(plan.committee_ids))
        pbft_res = cluster_res.pbft
        next_leader_pick = self.cluster.get_node(0).vrf_engine.elect_leader(
            list(plan.committee_ids),
            int(round_id) + 1,
            eligible_ids=list(online_committee_ids),
            seed_hex=str(leader_pick.randomness_hex),
        )
        self.last_leader_id = int(leader_pick.leader_id)
        self.current_seed_hex = str(leader_pick.randomness_hex)
        self.transport_events.extend(list(cluster_res.events))
        if pbft_res.commit:
            self.chain_height += 1
            decision_meta = {
                str(k): v
                for k, v in request_meta.items()
                if str(k).startswith(("policy_", "selector_", "env_", "selected_", "oracle_"))
            }
            self.ledger.append_committed_block(
                proposal=proposal,
                certificate=pbft_res.certificate,
                height=int(self.chain_height),
                leader_id=int(leader_pick.leader_id),
                meta={
                    "committee_size": len(plan.committee_ids),
                    "committee_epoch": int(plan.committee_epoch),
                    "committee_updated": bool(committee_update_due),
                    "decision_meta": decision_meta,
                },
            )
        committee_online_count = int(pbft_res.online_voters)
        committee_honest_count = int(pbft_res.honest_voters)
        committee_malicious_count = int(pbft_res.malicious_voters)
        self.last_committee_online_count = int(committee_online_count)
        self.last_committee_honest_count = int(committee_honest_count)
        self.last_committee_malicious_count = int(committee_malicious_count)
        t_recruit = (0.15 * float(plan.recruitment_window)) if bool(committee_update_due) else 0.0
        block_bytes = float(max(1, used_n)) * 1024.0
        t_build = float(block_bytes * 8.0 / max(1e-6, float(net_bw_mbps) * 1e6))
        msg_factor = float(max(1.0, len(plan.committee_ids) * len(plan.committee_ids)))
        t_pbft = float(base_net_lat * (3.0 + 0.006 * msg_factor))
        t_vrf = 0.02 if bool(committee_update_due) else 0.0
        telemetry = build_consensus_telemetry(
            committee_size=len(plan.committee_ids),
            committee_requested_size=int(plan.requested_size),
            committee_online_count=int(committee_online_count),
            committee_honest_count=int(committee_honest_count),
            committee_malicious_count=int(committee_malicious_count),
            committee_epoch=int(plan.committee_epoch),
            committee_updated=bool(committee_update_due),
            committee_update_interval=int(max(1, committee_update_interval)),
            t_recruit=float(t_recruit),
            t_build=float(t_build),
            t_pbft=float(t_pbft),
            t_vrf=float(t_vrf),
            commit=bool(pbft_res.commit),
            leader_prev_id=float(prev_leader_id),
            leader_next_id=float(next_leader_pick.leader_id),
            p_secure=float(max(0.0, 1.0 - malicious_ratio)),
            e_cons=float(0.02 * len(plan.committee_ids) + 0.002 * max(0, used_n) + 0.0005 * msg_factor),
            malicious_ratio=float(malicious_ratio),
            backup_fill_used=0,
            recruit_ratio=float(len(plan.committee_ids) / max(1, int(plan.requested_size))),
            vrf_valid_count=int(leader_pick.valid_count),
            malicious_count=int(round(float(malicious_ratio) * len(plan.committee_ids))),
            pbft_prepare_votes=len(pbft_res.prepare_votes),
            pbft_commit_votes=len(pbft_res.commit_votes),
            pbft_event_count=len(cluster_res.events),
            certificate_signer_count=len(pbft_res.certificate.signer_ids),
            chain_height=int(self.chain_height),
            ledger_height=int(self.ledger.height),
            block_hash=str(pbft_res.block_hash if pbft_res.commit else ""),
        )
        telemetry.update({
            "leader_id": int(leader_pick.leader_id),
            "leader_next_id": float(next_leader_pick.leader_id),
            "vrf_valid_count": int(leader_pick.valid_count),
            "vrf_seed_hex": str(leader_pick.seed_hex),
            "vrf_randomness_hex": str(leader_pick.randomness_hex),
            "vrf_output_count": int(len(leader_pick.outputs)),
            "committee_recruiter_leader_id": int(plan.recruiter_leader_id),
            "committee_recruited_count": int(len(plan.recruited_ids)),
            "committee_backfill_count": int(len(plan.backfill_ids)),
            "committee_delayed_candidate_count": int(len(plan.delayed_candidate_ids)),
            "committee_recruitment_window": float(plan.recruitment_window),
        })
        return telemetry

