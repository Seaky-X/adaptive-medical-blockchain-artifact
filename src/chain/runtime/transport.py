# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class TransportEvent:
    round_id: int
    phase: str
    sender_id: int
    receiver_id: int
    payload_hash: str


class InMemoryTransport:
    """Tiny transport log used by the local PBFT+VRF prototype cluster."""

    def __init__(self) -> None:
        self.events: List[TransportEvent] = []

    def clear(self) -> None:
        self.events.clear()

    def unicast(self, *, round_id: int, phase: str, sender_id: int, receiver_id: int, payload_hash: str) -> None:
        self.events.append(
            TransportEvent(
                round_id=int(round_id),
                phase=str(phase),
                sender_id=int(sender_id),
                receiver_id=int(receiver_id),
                payload_hash=str(payload_hash),
            )
        )

    def fanout(self, *, round_id: int, phase: str, sender_id: int, receiver_ids: List[int], payload_hash: str) -> None:
        for receiver_id in receiver_ids:
            self.unicast(
                round_id=int(round_id),
                phase=str(phase),
                sender_id=int(sender_id),
                receiver_id=int(receiver_id),
                payload_hash=str(payload_hash),
            )

