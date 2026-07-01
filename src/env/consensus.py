# -*- coding: utf-8 -*-
"""
Leader-based consortium consensus simulator with explicit recruitment,
backup fill, PBFT-style commit, and VRF-based next-leader election.

The goal is not to reproduce a production protocol byte-for-byte, but to make
Algorithm-3-like stages explicit and stateful:
1) committee recruitment within a window 螖T (first-come-first-served)
2) backup fill from last round's delayed candidates
3) leader builds a block and the committee runs PBFT-style commit
4) VRF determines the next-round leader and refreshes the randomness seed
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import math
import numpy as np

from env.vrf import VRFKeypair, vrf_prove, vrf_verify


@dataclass
class Node:
    node_id: int
    keypair: VRFKeypair
    is_malicious: bool
    bandwidth_mbps: float
    compute: float
    reputation: float
    online: bool = True


def _binom_tail_prob(m: int, p: float, k_min: int) -> float:
    p = float(np.clip(p, 1e-9, 1.0 - 1e-9))
    s = 0.0
    for k in range(k_min, m + 1):
        s += math.comb(m, k) * (p ** k) * ((1.0 - p) ** (m - k))
    return float(np.clip(s, 0.0, 1.0))


class ConsensusModule:
    def __init__(self,
                 total_nodes: int = 50,
                 base_malicious_ratio: float = 0.20,
                 offline_prob: float = 0.05,
                 recruit_window: float = 0.25,
                 backup_window: float = 0.25,
                 committee_update_interval: int = 1,
                 seed: int = 0):
        self.total_nodes = int(total_nodes)
        self.base_malicious_ratio = float(base_malicious_ratio)
        self.offline_prob = float(np.clip(offline_prob, 0.0, 0.5))
        self.recruit_window = float(max(1e-3, recruit_window))
        self.backup_window = float(max(1e-3, backup_window))
        self.committee_update_interval = int(max(1, committee_update_interval))
        self.rng = np.random.RandomState(int(seed))
        self.seed_bytes = f"seed:{int(seed)}".encode("utf-8")

        self.nodes: List[Node] = []
        for i in range(self.total_nodes):
            kp = VRFKeypair.generate()
            self.nodes.append(Node(
                node_id=int(i),
                keypair=kp,
                is_malicious=False,
                bandwidth_mbps=float(self.rng.uniform(10.0, 100.0)),
                compute=float(self.rng.uniform(0.5, 2.0)),
                reputation=float(self.rng.uniform(0.5, 1.0)),
            ))

        self.prev_leader_id: Optional[int] = None
        self.prev_delayed_candidates: List[int] = []
        self.last_committee_ids: List[int] = []
        self.committee_epoch: int = -1
        self.cached_committee_ids: List[int] = []
        self.cached_malicious_ratio: float = float(self.base_malicious_ratio)
        self.cached_requested_m: int = 0

    def sample_dynamic_malicious_ratio(self) -> float:
        jitter = float(self.rng.normal(loc=0.0, scale=0.04))
        return float(np.clip(self.base_malicious_ratio + jitter, 0.0, 0.49))

    def _sample_active_nodes(self) -> List[Node]:
        active = []
        for nd in self.nodes:
            nd.online = bool(self.rng.rand() >= self.offline_prob)
            if nd.online:
                active.append(nd)
        if len(active) < 4:
            active = self.nodes[: min(4, len(self.nodes))]
            for nd in active:
                nd.online = True
        return active

    def _mark_malicious(self, nodes: List[Node], malicious_ratio: float) -> None:
        for nd in nodes:
            nd.is_malicious = False
        k = int(np.clip(round(len(nodes) * float(np.clip(malicious_ratio, 0.0, 0.49))), 0, len(nodes)))
        if k <= 0:
            return
        idx = self.rng.choice(len(nodes), size=k, replace=False)
        for i in idx:
            nodes[int(i)].is_malicious = True

    def _response_time(self, nd: Node, base_net_lat: float) -> float:
        # smaller is better, combines propagation + compute + small jitter - reputation bonus
        return float(
            max(1e-4,
                0.4 * float(base_net_lat)
                + 0.15 / float(max(1e-3, nd.compute))
                + 6.0 / float(max(1e-3, nd.bandwidth_mbps))
                + float(self.rng.uniform(0.0, 0.08))
                - 0.03 * float(nd.reputation))
        )

    def _recruit_committee(self,
                           active: List[Node],
                           m: int,
                           base_net_lat: float) -> Tuple[List[Node], List[int], float, bool, float]:
        # first-come-first-served within recruit window; delayed responders stored as backup
        arrivals = [(self._response_time(nd, base_net_lat), nd) for nd in active]
        arrivals.sort(key=lambda x: x[0])

        committee: List[Node] = []
        delayed_ids: List[int] = []
        backup_fill_used = False
        t_recruit = 0.0

        for rt, nd in arrivals:
            if rt <= self.recruit_window and len(committee) < m:
                committee.append(nd)
                t_recruit = max(t_recruit, float(rt))
            else:
                delayed_ids.append(int(nd.node_id))

        if len(committee) < m and self.prev_delayed_candidates:
            backup_fill_used = True
            existing = {nd.node_id for nd in committee}
            for cid in self.prev_delayed_candidates:
                if len(committee) >= m:
                    break
                if cid in existing:
                    continue
                nd = self.nodes[int(cid)]
                if not nd.online:
                    continue
                committee.append(nd)
                existing.add(nd.node_id)
            t_recruit += self.backup_window

        self.prev_delayed_candidates = delayed_ids
        return committee, delayed_ids, float(t_recruit), bool(backup_fill_used), float(len(committee) / max(1, m))

    def _vrf_leader(self, committee: List[Node], round_id: int) -> Tuple[Node, int]:
        msg = b"epoch:" + str(int(round_id)).encode("utf-8") + b"|" + self.seed_bytes
        best_nd = committee[0]
        best_y = None
        valid_count = 0
        for nd in committee:
            y, pi = vrf_prove(nd.keypair.sk, msg)
            ok, y2 = vrf_verify(nd.keypair.pk, msg, pi)
            if not ok:
                continue
            valid_count += 1
            if best_y is None or y2 < best_y:
                best_y = y2
                best_nd = nd
        # refresh shared seed
        self.seed_bytes = (best_y if best_y is not None else msg[:32])
        return best_nd, int(valid_count)

    def _committee_update_due(self, round_id: int) -> bool:
        return (not self.cached_committee_ids) or (int(round_id) % int(self.committee_update_interval) == 0)

    def consensus_round(self,
                        m: int,
                        n: int,
                        net_bw_mbps: float,
                        base_net_lat: float,
                        round_id: int = 0,
                        malicious_ratio: Optional[float] = None) -> Dict[str, float]:
        m = int(max(4, m))
        n = int(max(0, n))
        bw = float(max(1e-6, net_bw_mbps))
        lat0 = float(max(1e-6, base_net_lat))
        round_id = int(round_id)
        committee_epoch = int(round_id // int(self.committee_update_interval))
        committee_updated = bool(self._committee_update_due(round_id))

        if malicious_ratio is None:
            malicious_ratio = self.sample_dynamic_malicious_ratio()
        malicious_ratio = float(np.clip(malicious_ratio, 0.0, 0.49))
        leader_prev = self.nodes[int(self.prev_leader_id)] if self.prev_leader_id is not None else None
        t_recruit = 0.0
        backup_fill_used = False
        recruit_ratio = 1.0
        delayed_ids: List[int] = []

        if committee_updated:
            active = self._sample_active_nodes()
            self._mark_malicious(active, malicious_ratio)
            committee, delayed_ids, t_recruit, backup_fill_used, recruit_ratio = self._recruit_committee(active, m, lat0)
            if len(committee) < 4:
                arrivals = [(self._response_time(nd, lat0), nd) for nd in active]
                arrivals.sort(key=lambda x: x[0])
                committee = [nd for _, nd in arrivals[: min(max(4, m), len(arrivals))]]
            self.cached_committee_ids = [int(nd.node_id) for nd in committee]
            self.cached_malicious_ratio = float(malicious_ratio)
            self.cached_requested_m = int(m)
            self.committee_epoch = int(committee_epoch)
        else:
            committee = [self.nodes[int(cid)] for cid in self.cached_committee_ids]
            malicious_ratio = float(self.cached_malicious_ratio)
            for nd in self.nodes:
                nd.online = False
            for nd in committee:
                nd.online = True
            recruit_ratio = float(len(committee) / max(1, self.cached_requested_m or m))

        m_eff = int(len(committee))
        self.last_committee_ids = [int(nd.node_id) for nd in committee]

        if leader_prev is not None and leader_prev.online and any(nd.node_id == leader_prev.node_id for nd in committee):
            leader_cur = leader_prev
            vrf_valid_count = 0
        else:
            leader_cur, vrf_valid_count = self._vrf_leader(committee, round_id=round_id)

        malicious_cnt = int(sum(1 for nd in committee if nd.is_malicious))
        honest_cnt = int(m_eff - malicious_cnt)
        f = int((m_eff - 1) // 3)
        commit_success = bool(malicious_cnt <= f)

        # explicit stage times
        block_bytes = float(max(1, n)) * 1024.0
        t_build = float(block_bytes * 8.0 / (bw * 1e6) + 0.002 * max(1, n) / float(max(1e-3, leader_cur.compute)))
        # PBFT phases scale with committee size and network condition
        msg_factor = float(max(1.0, m_eff * m_eff))
        t_pre_prepare = float(lat0 + block_bytes * 8.0 / (bw * 1e6))
        t_prepare = float(lat0 * (1.0 + 0.006 * msg_factor))
        t_commit = float(lat0 * (1.0 + 0.006 * msg_factor))
        t_pbft = float(t_pre_prepare + t_prepare + t_commit)
        t_vrf = float(0.003 * m_eff + 0.02 * (vrf_valid_count > 0))
        t_cons = float(t_recruit + t_build + t_pbft + t_vrf)

        # energy / cost proxy
        e_cons = float(0.02 * m_eff + 0.002 * n + 0.0005 * msg_factor)

        p_honest = float(np.clip(1.0 - malicious_ratio, 1e-9, 1.0 - 1e-9))
        k_honest_min = int(math.floor(2.0 * m_eff / 3.0) + 1)
        p_secure = _binom_tail_prob(m=m_eff, p=p_honest, k_min=k_honest_min)
        p_secure = float(np.clip(p_secure, 0.0, 1.0))
        S = float(p_secure if commit_success else 0.25 * p_secure)
        D = float(np.clip(1.0 / (1.0 + t_cons), 0.0, 1.0))
        E = float(np.clip(1.0 / (1.0 + e_cons), 0.0, 1.0))

        leader_next, vrf_valid_count2 = self._vrf_leader(committee, round_id=round_id + 1)
        self.prev_leader_id = int(leader_next.node_id)

        return {
            "S": float(S),
            "D": float(D),
            "E": float(E),
            "p_secure": float(S),
            "t_cons": float(t_cons),
            "e_cons": float(e_cons),
            "malicious_ratio": float(malicious_ratio),
            "leader_id": float(leader_cur.node_id),
            "leader_is_malicious": int(bool(leader_cur.is_malicious)),
            "p_hat": float(malicious_ratio),
            "leader_mal": int(bool(leader_cur.is_malicious)),
            # explicit protocol-stage telemetry
            "commit": int(commit_success),
            "committee_size": int(m_eff),
            "committee_requested_size": int(self.cached_requested_m or m),
            "committee_epoch": int(committee_epoch),
            "committee_updated": int(bool(committee_updated)),
            "committee_update_interval": int(self.committee_update_interval),
            "recruit_ratio": float(recruit_ratio),
            "backup_fill_used": int(bool(backup_fill_used)),
            "t_recruit": float(t_recruit),
            "t_build": float(t_build),
            "t_pbft": float(t_pbft),
            "t_vrf": float(t_vrf),
            "leader_prev_id": -1.0 if leader_prev is None else float(leader_prev.node_id),
            "leader_next_id": float(leader_next.node_id),
            "vrf_valid_count": int(vrf_valid_count + vrf_valid_count2),
            "malicious_count": int(malicious_cnt),
            "honest_count": int(honest_cnt),
        }

