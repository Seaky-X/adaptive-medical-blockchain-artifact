# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class VrfOutput:
    node_id: int
    value_hex: str
    proof_hex: str
    valid: bool = True


@dataclass
class VrfElectionResult:
    leader_id: int
    valid_count: int
    randomness_hex: str
    seed_hex: str = ""
    outputs: List[VrfOutput] = field(default_factory=list)


@dataclass
class CommitteePlan:
    committee_epoch: int
    committee_ids: List[int] = field(default_factory=list)
    requested_size: int = 0
    recruited_ids: List[int] = field(default_factory=list)
    backfill_ids: List[int] = field(default_factory=list)
    delayed_candidate_ids: List[int] = field(default_factory=list)
    recruiter_leader_id: int = -1
    recruitment_window: float = 0.0


class VrfEngine:
    """Prototype VRF placeholder for the local PBFT+VRF chain."""

    @staticmethod
    def _node_secret(node_id: int) -> str:
        # Deterministic stand-in for a per-node private key in the local prototype.
        return f"local-node-secret-{int(node_id)}"

    @staticmethod
    def _public_key(node_id: int) -> str:
        return hashlib.sha256(f"local-node-secret-{int(node_id)}".encode("utf-8")).hexdigest()

    def compute_output(self, *, node_id: int, round_id: int, seed_hex: str) -> VrfOutput:
        msg = f"{seed_hex}|{int(round_id)}|{int(node_id)}"
        secret = self._node_secret(int(node_id))
        value_hex = hashlib.sha256(f"{secret}|{msg}".encode("utf-8")).hexdigest()
        proof_hex = hashlib.sha256(f"{self._public_key(int(node_id))}|{value_hex}|{msg}".encode("utf-8")).hexdigest()
        return VrfOutput(node_id=int(node_id), value_hex=str(value_hex), proof_hex=str(proof_hex), valid=True)

    def verify_output(self, output: VrfOutput, *, round_id: int, seed_hex: str) -> bool:
        expected = self.compute_output(node_id=int(output.node_id), round_id=int(round_id), seed_hex=str(seed_hex))
        return bool(str(expected.value_hex) == str(output.value_hex) and str(expected.proof_hex) == str(output.proof_hex))

    @staticmethod
    def next_seed(*, seed_hex: str, leader_output_hex: str, round_id: int) -> str:
        return hashlib.sha256(f"{seed_hex}|{leader_output_hex}|{int(round_id)}".encode("utf-8")).hexdigest()

    def elect_leader(
        self,
        committee_ids: List[int],
        round_id: int,
        eligible_ids: Optional[List[int]] = None,
        seed_hex: str = "",
        choose: str = "min",
    ) -> VrfElectionResult:
        if not committee_ids:
            raise ValueError("committee_ids must not be empty")
        usable_ids = [int(node_id) for node_id in (eligible_ids or committee_ids)]
        if not usable_ids:
            usable_ids = [int(node_id) for node_id in committee_ids]
        seed = str(seed_hex or hashlib.sha256(f"genesis|{int(round_id)}".encode("utf-8")).hexdigest())
        outputs = [
            self.compute_output(node_id=int(node_id), round_id=int(round_id), seed_hex=seed)
            for node_id in usable_ids
        ]
        valid_outputs = [
            out for out in outputs
            if self.verify_output(out, round_id=int(round_id), seed_hex=seed)
        ]
        if not valid_outputs:
            valid_outputs = outputs
        reverse = str(choose).lower() == "max"
        winner = sorted(valid_outputs, key=lambda out: str(out.value_hex), reverse=bool(reverse))[0]
        leader_id = int(winner.node_id)
        randomness_hex = self.next_seed(seed_hex=seed, leader_output_hex=str(winner.value_hex), round_id=int(round_id))
        return VrfElectionResult(
            leader_id=leader_id,
            valid_count=int(len(valid_outputs)),
            randomness_hex=str(randomness_hex),
            seed_hex=str(seed),
            outputs=list(valid_outputs),
        )

