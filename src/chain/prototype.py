# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .adapters import PendingTxRecord
from .backends import ChainBackend, ChainBackendBundle, LocalMultiNodeBackend
from .runtime.local_chain import PrototypeChainRuntime


@dataclass
class PrototypeChainBundle:
    runtime: Optional[PrototypeChainRuntime] = None
    backend: Optional[ChainBackend] = None

    def __post_init__(self) -> None:
        if self.backend is None:
            runtime = self.runtime if self.runtime is not None else PrototypeChainRuntime()
            self.backend = LocalMultiNodeBackend(runtime=runtime)
        self._bundle = ChainBackendBundle(self.backend)
        self.txpool_adapter = self._bundle.txpool_adapter
        self.consensus_adapter = self._bundle.consensus_adapter
        self.runtime = getattr(self.backend, "runtime", self.runtime)
        self.backend_name = str(getattr(self.backend, "name", "backend"))

    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        self._bundle.ingest(records)

    def reset(self) -> None:
        self._bundle.reset()

