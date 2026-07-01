# -*- coding: utf-8 -*-
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import json
import time
import urllib.error
import urllib.request

import numpy as np

from chain.action_mapping import derive_channel_n_budget_caps, map_committee_requested_size
from chain.adapters import (
    BlockSelection,
    ConsensusRoundRequest,
    ExternalConsensusAdapter,
    ExternalTxPoolAdapter,
    PendingTxRecord,
    TxPoolSnapshot,
    merge_consensus_result,
)
from chain.runtime.local_chain import PrototypeChainRuntime
from env.consensus import ConsensusModule
from env.txpool import Tx, TxPool, TxPoolConfig


CHANNELS = ("SEC", "URG", "NOR")


class ChainBackend(ABC):
    """Unified chain-facing backend interface for execution integration."""

    name: str = "backend"
    supports_async: bool = False

    @abstractmethod
    def reset(self) -> None:
        """Reset backend state for a new episode/run."""

    @abstractmethod
    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        """Ingest newly arrived transactions from the chain-off policy loop."""

    @abstractmethod
    def fetch_snapshot(self, round_id: int) -> TxPoolSnapshot:
        """Return the chain-facing mempool snapshot for the current control round."""

    @abstractmethod
    def on_block_selected(self, selection: BlockSelection) -> None:
        """Observe the block chosen by the policy before consensus execution."""

    @abstractmethod
    def run_round(self, request: ConsensusRoundRequest) -> Mapping[str, Any]:
        """Execute or proxy a consensus round and return telemetry."""


def _record_to_tx(record: PendingTxRecord, fallback_ch: Optional[str] = None) -> Tx:
    ch = str(record.ch or fallback_ch or "NOR")
    return Tx(
        tx_id=int(record.tx_id),
        created_round=int(record.created_round),
        deadline_round=int(record.deadline_round),
        ch=ch,
        urgency=float(record.urgency),
        privacy=float(record.privacy),
        complexity=float(record.complexity),
        size_bytes=int(max(1, record.size_bytes)),
        record_id=str(getattr(record, "record_id", "")),
    )


def _tx_to_record(tx: Tx) -> PendingTxRecord:
    return PendingTxRecord(
        tx_id=int(tx.tx_id),
        created_round=int(tx.created_round),
        deadline_round=int(tx.deadline_round),
        ch=str(tx.ch),
        urgency=float(tx.urgency),
        privacy=float(tx.privacy),
        complexity=float(tx.complexity),
        size_bytes=int(tx.size_bytes),
        record_id=str(getattr(tx, "record_id", "")),
    )


@dataclass
class ChainBackendTxPoolAdapter(ExternalTxPoolAdapter):
    backend: ChainBackend

    def fetch_snapshot(self, round_id: int) -> TxPoolSnapshot:
        return self.backend.fetch_snapshot(round_id=int(round_id))

    def on_block_selected(self, selection: BlockSelection) -> None:
        self.backend.on_block_selected(selection)

    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        self.backend.ingest(records)


@dataclass
class ChainBackendConsensusAdapter(ExternalConsensusAdapter):
    backend: ChainBackend

    def run_round(self, request: ConsensusRoundRequest) -> Mapping[str, Any]:
        return self.backend.run_round(request)


@dataclass
class ChainBackendBundle:
    backend: ChainBackend

    def __post_init__(self) -> None:
        self.txpool_adapter = ChainBackendTxPoolAdapter(backend=self.backend)
        self.consensus_adapter = ChainBackendConsensusAdapter(backend=self.backend)

    def reset(self) -> None:
        self.backend.reset()

    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        self.backend.ingest(records)


@dataclass
class SimulationChainBackend(ChainBackend):
    """Synchronous simulated backend with explicit txpool and consensus state."""

    max_capacity: int = 10000
    total_nodes: int = 11
    base_malicious_ratio: float = 0.20
    offline_prob: float = 0.05
    recruit_window: float = 0.25
    backup_window: float = 0.25
    committee_update_interval: int = 10
    seed: int = 0
    name: str = "sim"
    supports_async: bool = False
    txpool: TxPool = field(init=False)
    consensus: ConsensusModule = field(init=False)
    chain_height: int = field(default=0, init=False)
    recent_arrivals: Dict[str, Sequence[PendingTxRecord]] = field(init=False)

    def __post_init__(self) -> None:
        self.txpool = TxPool(cfg=TxPoolConfig(max_capacity=int(self.max_capacity)), seed=int(self.seed))
        self.consensus = ConsensusModule(
            total_nodes=int(max(4, self.total_nodes)),
            base_malicious_ratio=float(self.base_malicious_ratio),
            offline_prob=float(self.offline_prob),
            recruit_window=float(self.recruit_window),
            backup_window=float(self.backup_window),
            committee_update_interval=int(max(1, self.committee_update_interval)),
            seed=int(self.seed),
        )
        self.recent_arrivals = {ch: [] for ch in CHANNELS}

    def reset(self) -> None:
        self.txpool.reset()
        self.chain_height = 0
        self.consensus = ConsensusModule(
            total_nodes=int(max(4, self.total_nodes)),
            base_malicious_ratio=float(self.base_malicious_ratio),
            offline_prob=float(self.offline_prob),
            recruit_window=float(self.recruit_window),
            backup_window=float(self.backup_window),
            committee_update_interval=int(max(1, self.committee_update_interval)),
            seed=int(self.seed),
        )
        self.recent_arrivals = {ch: [] for ch in CHANNELS}

    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        recs = list(records)
        if not recs:
            return
        self.txpool.add_many([_record_to_tx(rec) for rec in recs])
        grouped: Dict[str, list[PendingTxRecord]] = {ch: list(self.recent_arrivals.get(ch, [])) for ch in CHANNELS}
        for rec in recs:
            ch = str(getattr(rec, "ch", "NOR"))
            if ch not in grouped:
                grouped[ch] = []
            grouped[ch].append(rec)
        self.recent_arrivals = grouped

    def _committee_hints(self) -> Dict[str, float]:
        committee_hint = int(self.consensus.cached_requested_m) if int(self.consensus.cached_requested_m) > 0 else int(min(max(4, self.total_nodes), 4))
        malicious_ratio = float(np.clip(float(self.consensus.cached_malicious_ratio), 0.0, 0.49))
        malicious_hint = int(round(float(committee_hint) * malicious_ratio))
        honest_hint = int(np.clip(committee_hint - malicious_hint, 1, committee_hint))
        caps = derive_channel_n_budget_caps(committee_size=int(committee_hint), honest_count=int(honest_hint))
        return {
            "prototype_committee_size_hint": int(committee_hint),
            "prototype_committee_online_hint": int(committee_hint),
            "prototype_committee_honest_hint": int(honest_hint),
            "prototype_committee_malicious_hint": int(malicious_hint),
            "prototype_committee_online_ratio_hint": 1.0,
            "prototype_committee_honest_ratio_hint": float(honest_hint) / float(max(1, committee_hint)),
            "prototype_malicious_ratio_hint": float(malicious_ratio),
            "external_n_budget_cap_SEC": int(caps["SEC"]),
            "external_n_budget_cap_URG": int(caps["URG"]),
            "external_n_budget_cap_NOR": int(caps["NOR"]),
        }

    def fetch_snapshot(self, round_id: int) -> TxPoolSnapshot:
        round_id = int(round_id)
        pending = {
            ch: [_tx_to_record(tx) for tx in list(self.txpool.qs.get(ch, []))]
            for ch in CHANNELS
        }
        recent = {
            ch: [rec for rec in self.recent_arrivals.get(ch, []) if int(rec.created_round) == round_id]
            for ch in CHANNELS
        }
        self.recent_arrivals = {
            ch: [rec for rec in self.recent_arrivals.get(ch, []) if int(rec.created_round) >= round_id]
            for ch in CHANNELS
        }
        return TxPoolSnapshot(
            pending=pending,
            recent_arrivals=recent,
            chain_height=int(self.chain_height),
            round_id=int(round_id),
            meta={
                "backend_name": str(self.name),
                "backend_async": int(self.supports_async),
                **self._committee_hints(),
            },
        )

    def on_block_selected(self, selection: BlockSelection) -> None:
        tx_ids = {int(rec.tx_id) for rec in list(selection.txs)}
        if not tx_ids:
            return
        ch = str(selection.channel)
        keep = [tx for tx in self.txpool.qs.get(ch, []) if int(tx.tx_id) not in tx_ids]
        self.txpool.qs[ch] = keep

    def _effective_committee_size(self, request: ConsensusRoundRequest) -> int:
        meta = dict(request.meta or {})
        if bool(int(meta.get("selected_m_is_exec", 0))):
            return int(np.clip(int(request.selected_m), 4, int(max(4, self.total_nodes))))
        raw_min = int(max(1, meta.get("m_min", 3)))
        raw_max = int(max(raw_min, meta.get("m_max", max(raw_min, int(request.selected_m)))))
        return int(map_committee_requested_size(
            int(request.selected_m),
            raw_m_min=int(raw_min),
            raw_m_max=int(raw_max),
            validator_count=int(max(4, self.total_nodes)),
            committee_min=4,
        ))

    def run_round(self, request: ConsensusRoundRequest) -> Mapping[str, Any]:
        effective_m = self._effective_committee_size(request)
        raw = self.consensus.consensus_round(
            m=int(effective_m),
            n=int(max(0, request.used_n)),
            net_bw_mbps=float(request.net_bw_mbps),
            base_net_lat=float(request.base_net_lat),
            round_id=int(request.round_id),
            malicious_ratio=float(request.malicious_ratio),
        )
        merged = merge_consensus_result(raw)
        if int(merged.get("commit", 0)) > 0:
            self.chain_height += 1
        merged["chain_height"] = int(self.chain_height)
        merged["ledger_height"] = int(self.chain_height)
        merged["backend_name"] = str(self.name)
        return merged


@dataclass
class LocalMultiNodeBackendConfig:
    """Execution noise knobs for the in-process multi-node backend."""

    base_latency_ms: float = 0.0
    latency_jitter_ms: float = 0.0
    node_failure_prob: float = 0.0
    confirmation_delay_rounds: int = 0
    snapshot_lag_rounds: int = 0
    recruitment_window: float = 1.0
    seed: int = 0


@dataclass
class LocalMultiNodeBackend(ChainBackend):
    runtime: PrototypeChainRuntime = field(default_factory=PrototypeChainRuntime)
    config: LocalMultiNodeBackendConfig = field(default_factory=LocalMultiNodeBackendConfig)
    name: str = "local_multinode"
    supports_async: bool = True
    finalized_chain_height: int = field(default=0, init=False)
    pending_confirmations: List[Tuple[int, int]] = field(default_factory=list, init=False)
    rng: np.random.RandomState = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = np.random.RandomState(int(self.config.seed))

    def reset(self) -> None:
        self.runtime.reset()
        self.finalized_chain_height = 0
        self.pending_confirmations = []
        self.rng = np.random.RandomState(int(self.config.seed))

    def _flush_confirmations(self, round_id: int) -> None:
        if not self.pending_confirmations:
            return
        keep: List[Tuple[int, int]] = []
        for due_round, height in self.pending_confirmations:
            if int(due_round) <= int(round_id):
                self.finalized_chain_height = max(int(self.finalized_chain_height), int(height))
            else:
                keep.append((int(due_round), int(height)))
        self.pending_confirmations = keep

    def _latency_seconds(self) -> float:
        base_ms = float(max(0.0, self.config.base_latency_ms))
        jitter_ms = float(max(0.0, self.config.latency_jitter_ms))
        if jitter_ms > 0.0:
            base_ms += float(self.rng.normal(loc=0.0, scale=jitter_ms))
        return float(max(0.0, base_ms) / 1000.0)

    def _effective_malicious_ratio(self, base_ratio: float) -> float:
        # The local cluster models failed nodes through its online/malicious state budget.
        return float(np.clip(float(base_ratio) + float(max(0.0, self.config.node_failure_prob)), 0.0, 0.49))

    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        self.runtime.ingest(records)

    def fetch_snapshot(self, round_id: int) -> TxPoolSnapshot:
        self._flush_confirmations(round_id=int(round_id))
        lag_rounds = int(max(0, self.config.snapshot_lag_rounds))
        snapshot_round = int(max(0, int(round_id) - lag_rounds))
        snapshot = self.runtime.fetch_snapshot(round_id=int(snapshot_round)).normalized()
        snapshot.meta = {
            **dict(snapshot.meta or {}),
            "backend_name": str(self.name),
            "backend_async": int(self.supports_async),
            "backend_snapshot_lag_rounds": int(lag_rounds),
            "backend_confirmation_delay_rounds": int(max(0, self.config.confirmation_delay_rounds)),
            "backend_pending_confirmations": int(len(self.pending_confirmations)),
            "backend_finalized_chain_height": int(self.finalized_chain_height),
            "backend_base_latency_ms": float(max(0.0, self.config.base_latency_ms)),
            "backend_latency_jitter_ms": float(max(0.0, self.config.latency_jitter_ms)),
            "backend_node_failure_prob": float(max(0.0, self.config.node_failure_prob)),
            "backend_recruitment_window": float(np.clip(float(self.config.recruitment_window), 0.01, 1.0)),
        }
        return snapshot

    def on_block_selected(self, selection: BlockSelection) -> None:
        self.runtime.on_block_selected(selection)

    def run_round(self, request: ConsensusRoundRequest) -> Mapping[str, Any]:
        self._flush_confirmations(round_id=int(request.round_id))
        extra_latency = self._latency_seconds()
        effective_malicious_ratio = self._effective_malicious_ratio(float(request.malicious_ratio))
        raw = self.runtime.run_round(
            round_id=int(request.round_id),
            committee_epoch=int(request.committee_epoch),
            committee_update_due=bool(request.committee_update_due),
            committee_update_interval=int(request.committee_update_interval),
            channel=str(request.channel),
            selected_m=int(request.selected_m),
            selected_n=int(request.selected_n),
            used_n=int(request.used_n),
            txs=list(request.txs),
            malicious_ratio=float(effective_malicious_ratio),
            net_bw_mbps=float(request.net_bw_mbps),
            base_net_lat=float(request.base_net_lat) + float(extra_latency),
            request_meta={
                **dict(request.meta or {}),
                "recruitment_window": float(np.clip(float(self.config.recruitment_window), 0.01, 1.0)),
            },
        )
        merged = merge_consensus_result(raw)
        delay_rounds = int(max(0, self.config.confirmation_delay_rounds))
        if int(merged.get("commit", 0)) > 0:
            committed_height = int(merged.get("chain_height", getattr(self.runtime, "chain_height", 0)))
            if delay_rounds > 0:
                due_round = int(request.round_id) + int(delay_rounds)
                self.pending_confirmations.append((int(due_round), int(committed_height)))
            else:
                self.finalized_chain_height = max(int(self.finalized_chain_height), int(committed_height))
        self._flush_confirmations(round_id=int(request.round_id))
        merged["backend_name"] = str(self.name)
        merged["backend_async"] = int(self.supports_async)
        merged["backend_extra_latency_s"] = float(extra_latency)
        merged["backend_base_latency_ms"] = float(max(0.0, self.config.base_latency_ms))
        merged["backend_latency_jitter_ms"] = float(max(0.0, self.config.latency_jitter_ms))
        merged["backend_node_failure_prob"] = float(max(0.0, self.config.node_failure_prob))
        merged["backend_recruitment_window"] = float(np.clip(float(self.config.recruitment_window), 0.01, 1.0))
        merged["backend_effective_malicious_ratio"] = float(effective_malicious_ratio)
        merged["backend_confirmation_delay_rounds"] = int(delay_rounds)
        merged["backend_pending_confirmations"] = int(len(self.pending_confirmations))
        merged["backend_finalized_chain_height"] = int(self.finalized_chain_height)
        return merged


@dataclass
class RealChainBackend(ChainBackend):
    rpc_endpoint: str = ""
    chain_id: str = "real_chain"
    name: str = "real_chain"
    supports_async: bool = True
    validator_count: int = 11
    dry_run: bool = False
    strict_rpc: bool = False
    rpc_timeout_s: float = 5.0
    execution_mode: str = "train"
    reset_policy: str = "session"
    run_id: str = ""
    method_snapshot: str = "rl_getTxPoolSnapshot"
    method_select: str = "rl_onBlockSelected"
    method_round: str = "rl_runConsensusRound"
    method_ingest: str = "rl_ingestTxs"
    method_reset: str = "rl_reset"
    shadow_consensus_rpc: bool = False
    last_selection_payload: Dict[str, Any] = field(default_factory=dict, init=False)
    last_consensus_payload: Dict[str, Any] = field(default_factory=dict, init=False)
    last_rpc_error: str = field(default="", init=False)
    last_rpc_warning: str = field(default="", init=False)
    rpc_request_seq: int = field(default=0, init=False)
    reset_count: int = field(default=0, init=False)
    session_id: str = field(default="", init=False)
    local_reward_height: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        mode = str(self.execution_mode or "train").strip().lower()
        if mode not in {"shadow", "execute", "train"}:
            mode = "train"
        self.execution_mode = mode
        policy = str(self.reset_policy or "session").strip().lower()
        if policy not in {"session", "hard", "none"}:
            policy = "session"
        self.reset_policy = policy
        if not str(self.run_id or "").strip():
            self.run_id = f"{self.chain_id}-{int(time.time())}"

    def _context_payload(self) -> Dict[str, Any]:
        reward_source = "real_chain" if str(self.execution_mode) == "train" else "local_shadow"
        return {
            "chain_id": str(self.chain_id),
            "backend_name": str(self.name),
            "execution_mode": str(self.execution_mode),
            "reward_source": str(reward_source),
            "reset_policy": str(self.reset_policy),
            "run_id": str(self.run_id),
            "session_id": str(self.session_id),
        }

    def reset(self) -> None:
        self.last_selection_payload = {}
        self.last_consensus_payload = {}
        self.last_rpc_error = ""
        self.last_rpc_warning = ""
        self.reset_count += 1
        self.session_id = f"{self.run_id}:session:{int(self.reset_count):06d}"
        if str(self.reset_policy) == "hard":
            self.local_reward_height = 0
        if (not bool(self.dry_run)) and str(self.reset_policy) != "none":
            self._safe_rpc_call(
                str(self.method_reset),
                {
                    **self._context_payload(),
                    "reset_index": int(self.reset_count),
                },
            )
        return None

    def ingest(self, records: Iterable[PendingTxRecord]) -> None:
        records = list(records)
        if not records:
            return None
        payload = {
            **self._context_payload(),
            "records": [self._tx_payload(tx) for tx in records],
        }
        if bool(self.dry_run):
            return None
        self._safe_rpc_call(str(self.method_ingest), payload)
        return None

    def fetch_snapshot(self, round_id: int) -> TxPoolSnapshot:
        if bool(self.dry_run):
            return TxPoolSnapshot(
                pending={ch: [] for ch in CHANNELS},
                recent_arrivals={ch: [] for ch in CHANNELS},
                chain_height=0,
                round_id=int(round_id),
                meta={
                    "backend_name": str(self.name),
                    "backend_async": int(self.supports_async),
                    "backend_execution_mode": str(self.execution_mode),
                    "backend_reward_source": "real_chain" if str(self.execution_mode) == "train" else "local_shadow",
                    "backend_reset_policy": str(self.reset_policy),
                    "backend_run_id": str(self.run_id),
                    "backend_session_id": str(self.session_id),
                    "real_chain_dry_run": 1,
                },
            )
        result = self._safe_rpc_call(
            str(self.method_snapshot),
            {
                **self._context_payload(),
                "round_id": int(round_id),
            },
        )
        return self._snapshot_from_rpc(result, round_id=int(round_id))

    def _safe_rpc_call(self, method: str, params: Mapping[str, Any]) -> Any:
        try:
            result = self._rpc_call(method=method, params=params)
            self.last_rpc_error = ""
            return result
        except Exception as exc:
            self.last_rpc_error = f"{type(exc).__name__}: {exc}"
            if bool(self.strict_rpc):
                raise
            return {
                "ok": False,
                "error": str(self.last_rpc_error),
                "backend_name": str(self.name),
                "chain_id": str(self.chain_id),
            }

    def _rpc_call(self, *, method: str, params: Mapping[str, Any]) -> Any:
        endpoint = str(self.rpc_endpoint or "").strip()
        if not endpoint:
            raise RuntimeError("RealChainBackend rpc_endpoint is empty.")
        self.rpc_request_seq += 1
        body = {
            "jsonrpc": "2.0",
            "id": int(self.rpc_request_seq),
            "method": str(method),
            "params": dict(params),
        }
        raw = json.dumps(body, ensure_ascii=True).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=float(max(0.1, self.rpc_timeout_s))) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"JSON-RPC HTTP {exc.code}: {detail}") from exc
        elapsed = float(time.perf_counter() - started)
        decoded = json.loads(payload.decode("utf-8"))
        if isinstance(decoded, Mapping) and decoded.get("error") is not None:
            raise RuntimeError(f"JSON-RPC error from {method}: {decoded.get('error')}")
        if isinstance(decoded, Mapping) and "result" in decoded:
            result = decoded.get("result")
        else:
            result = decoded
        if isinstance(result, Mapping):
            result = dict(result)
            result.setdefault("backend_rpc_elapsed_s", elapsed)
            result.setdefault("backend_rpc_method", str(method))
        return result

    @staticmethod
    def _record_from_rpc(raw: Mapping[str, Any], fallback_ch: str, fallback_idx: int, round_id: int) -> PendingTxRecord:
        meta = raw.get("meta", {})
        if not isinstance(meta, Mapping):
            meta = {"raw_meta": meta}
        ch = str(raw.get("ch", raw.get("channel", fallback_ch))).upper()
        if ch not in CHANNELS:
            ch = str(fallback_ch)
        return PendingTxRecord(
            tx_id=int(raw.get("tx_id", raw.get("id", fallback_idx))),
            record_id=str(raw.get("record_id", raw.get("hash", raw.get("tx_hash", "")))),
            ch=ch,
            created_round=int(raw.get("created_round", raw.get("arrival_round", round_id))),
            deadline_round=int(raw.get("deadline_round", raw.get("deadline", round_id + 1))),
            urgency=float(raw.get("urgency", raw.get("u", 0.0))),
            privacy=float(raw.get("privacy", raw.get("p", 0.0))),
            complexity=float(raw.get("complexity", raw.get("c", 0.0))),
            size_bytes=int(max(1, int(raw.get("size_bytes", raw.get("size", 512))))),
            meta=dict(meta),
        )

    def _snapshot_from_rpc(self, result: Any, *, round_id: int) -> TxPoolSnapshot:
        if isinstance(result, Mapping) and isinstance(result.get("snapshot"), Mapping):
            result = result.get("snapshot")
        if not isinstance(result, Mapping) or result.get("ok") is False:
            rpc_error = ""
            if isinstance(result, Mapping):
                rpc_error = str(result.get("error", ""))
            return TxPoolSnapshot(
                pending={ch: [] for ch in CHANNELS},
                recent_arrivals={ch: [] for ch in CHANNELS},
                chain_height=0,
                round_id=int(round_id),
                meta={
                    "backend_name": str(self.name),
                    "backend_async": int(self.supports_async),
                    "backend_execution_mode": str(self.execution_mode),
                    "backend_reward_source": "real_chain" if str(self.execution_mode) == "train" else "local_shadow",
                    "backend_reset_policy": str(self.reset_policy),
                    "backend_run_id": str(self.run_id),
                    "backend_session_id": str(self.session_id),
                    "backend_rpc_error": str(self.last_rpc_error or rpc_error),
                    "external_chain_live": 0,
                },
            )
        pending_raw = result.get("pending", result.get("txpool", {}))
        recent_raw = result.get("recent_arrivals", result.get("recent", {}))
        pending: Dict[str, List[PendingTxRecord]] = {ch: [] for ch in CHANNELS}
        recent: Dict[str, List[PendingTxRecord]] = {ch: [] for ch in CHANNELS}
        if isinstance(pending_raw, Mapping):
            for ch in CHANNELS:
                rows = pending_raw.get(ch, pending_raw.get(ch.lower(), []))
                if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray)):
                    pending[ch] = [
                        self._record_from_rpc(row, fallback_ch=ch, fallback_idx=i, round_id=int(round_id))
                        for i, row in enumerate(rows)
                        if isinstance(row, Mapping)
                    ]
        if isinstance(recent_raw, Mapping):
            for ch in CHANNELS:
                rows = recent_raw.get(ch, recent_raw.get(ch.lower(), []))
                if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray)):
                    recent[ch] = [
                        self._record_from_rpc(row, fallback_ch=ch, fallback_idx=i, round_id=int(round_id))
                        for i, row in enumerate(rows)
                        if isinstance(row, Mapping)
                    ]
        meta = result.get("meta", {})
        if not isinstance(meta, Mapping):
            meta = {"raw_meta": meta}
        meta = dict(meta)
        # Promote live-chain observation fields from the bridge response into
        # snapshot meta so the environment can use them as next-state feedback.
        promote_keys = (
            "fisco_probe_mode",
            "fisco_block_number",
            "fisco_block_limit",
            "fisco_pending_tx_size",
            "fisco_pbft_view",
            "fisco_consensus_status",
            "fisco_submit_mode",
            "fisco_signer_hook_configured",
        )
        for key in promote_keys:
            if key in result:
                meta[key] = result.get(key)
        for src_key, dst_key in (
            ("fisco_sealer_list", "external_sealer_count"),
            ("fisco_group_peers", "external_peer_count"),
        ):
            value = result.get(src_key, [])
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                meta[dst_key] = int(len(value))
        candidate_count = int(max(
            0,
            int(meta.get("fisco_candidate_node_count", 0) or 0),
            int(meta.get("external_sealer_count", 0) or 0),
            int(meta.get("external_peer_count", 0) or 0),
        ))
        if candidate_count > 0:
            meta["external_candidate_node_count"] = int(candidate_count)
            meta.setdefault("prototype_committee_size_hint", int(candidate_count))
            meta.setdefault("prototype_committee_online_hint", int(candidate_count))
        meta["external_chain_live"] = int(str(meta.get("fisco_probe_mode", "")).lower() == "live")
        if "fisco_block_number" in meta:
            meta["external_chain_height"] = int(meta.get("fisco_block_number", 0) or 0)
        if "fisco_pending_tx_size" in meta:
            meta["external_chain_pending_tx_size"] = int(meta.get("fisco_pending_tx_size", 0) or 0)
        if "fisco_pbft_view" in meta:
            meta["external_chain_pbft_view"] = int(meta.get("fisco_pbft_view", 0) or 0)
        meta.update({
            "backend_name": str(self.name),
            "backend_async": int(self.supports_async),
            "backend_execution_mode": str(self.execution_mode),
            "backend_reward_source": "real_chain" if str(self.execution_mode) == "train" else "local_shadow",
                    "backend_reset_policy": str(self.reset_policy),
                    "backend_run_id": str(self.run_id),
                    "backend_session_id": str(self.session_id),
                    "backend_rpc_error": str(self.last_rpc_error),
                    "backend_rpc_warning": str(self.last_rpc_warning),
                    "backend_rpc_method": str(result.get("backend_rpc_method", self.method_snapshot)),
                    "backend_rpc_elapsed_s": float(result.get("backend_rpc_elapsed_s", 0.0)),
                })
        return TxPoolSnapshot(
            pending=pending,
            recent_arrivals=recent,
            chain_height=int(result.get("chain_height", result.get("ledger_height", 0))),
            round_id=int(result.get("round_id", round_id)),
            meta=meta,
        ).normalized()

    @staticmethod
    def _tx_payload(record: PendingTxRecord) -> Dict[str, Any]:
        return {
            "tx_id": int(record.tx_id),
            "record_id": str(record.record_id),
            "channel": str(record.ch),
            "created_round": int(record.created_round),
            "deadline_round": int(record.deadline_round),
            "urgency": float(record.urgency),
            "privacy": float(record.privacy),
            "complexity": float(record.complexity),
            "size_bytes": int(record.size_bytes),
            "meta": dict(record.meta or {}),
        }

    def build_selection_payload(self, selection: BlockSelection) -> Dict[str, Any]:
        return {
            **self._context_payload(),
            "round_id": int(selection.round_id),
            "channel": str(selection.channel),
            "selected_m": int(selection.selected_m),
            "selected_n": int(selection.selected_n),
            "used_n": int(selection.used_n),
            "committee_epoch": int(selection.committee_epoch),
            "committee_update_due": bool(selection.committee_update_due),
            "committee_update_interval": int(selection.committee_update_interval),
            "txs": [self._tx_payload(tx) for tx in list(selection.txs)],
            "decision_meta": dict(selection.meta or {}),
        }

    def on_block_selected(self, selection: BlockSelection) -> None:
        self.last_selection_payload = self.build_selection_payload(selection)
        if bool(self.dry_run):
            return None
        self._safe_rpc_call(str(self.method_select), self.last_selection_payload)
        return None

    def build_consensus_payload(self, request: ConsensusRoundRequest) -> Dict[str, Any]:
        return {
            **self._context_payload(),
            "round_id": int(request.round_id),
            "channel": str(request.channel),
            "selected_m": int(request.selected_m),
            "selected_n": int(request.selected_n),
            "used_n": int(request.used_n),
            "committee_epoch": int(request.committee_epoch),
            "committee_update_due": bool(request.committee_update_due),
            "committee_update_interval": int(request.committee_update_interval),
            "malicious_ratio": float(request.malicious_ratio),
            "net_bw_mbps": float(request.net_bw_mbps),
            "base_net_lat": float(request.base_net_lat),
            "txs": [self._tx_payload(tx) for tx in list(request.txs)],
            "decision_meta": dict(request.meta or {}),
        }

    def _effective_committee_size(self, request: ConsensusRoundRequest) -> int:
        meta = dict(request.meta or {})
        if bool(int(meta.get("selected_m_is_exec", 0))):
            return int(max(1, request.selected_m))
        raw_min = int(max(1, meta.get("m_min", 3)))
        raw_max = int(max(raw_min, meta.get("m_max", max(raw_min, int(request.selected_m)))))
        return int(map_committee_requested_size(
            int(request.selected_m),
            raw_m_min=int(raw_min),
            raw_m_max=int(raw_max),
            validator_count=int(max(4, self.validator_count)),
            committee_min=4,
        ))

    def _local_reward_telemetry(self, request: ConsensusRoundRequest) -> Dict[str, Any]:
        effective_m = int(max(1, self._effective_committee_size(request)))
        used_n = int(max(0, request.used_n))
        tx_size_bytes = sum(int(max(1, tx.size_bytes)) for tx in list(request.txs))
        malicious_ratio = float(np.clip(float(request.malicious_ratio), 0.0, 0.49))
        net_bw_mbps = float(max(1e-6, request.net_bw_mbps))
        t_build = 0.001 * float(max(1, used_n))
        t_pbft = 0.002 * float(effective_m * effective_m) + float(tx_size_bytes) * 8.0 / (net_bw_mbps * 1_000_000.0)
        t_vrf = 0.0005 * float(effective_m)
        t_cons = float(request.base_net_lat) + float(t_build) + float(t_pbft) + float(t_vrf)
        e_cons = 0.015 * float(effective_m) + 0.00005 * float(used_n)
        commit = int(effective_m >= 4)
        if commit:
            self.local_reward_height += 1
        honest_count = int(np.clip(round(float(effective_m) * (1.0 - malicious_ratio)), 1, effective_m))
        malicious_count = int(max(0, effective_m - honest_count))
        p_secure = float(np.clip(1.0 - malicious_ratio, 0.05, 1.0))
        return {
            "commit": int(commit),
            "S": float(p_secure if commit else 0.25 * p_secure),
            "D": float(1.0 / (1.0 + t_cons)),
            "E": float(1.0 / (1.0 + e_cons)),
            "p_secure": float(p_secure),
            "t_cons": float(t_cons),
            "e_cons": float(e_cons),
            "malicious_ratio": float(malicious_ratio),
            "p_hat": float(malicious_ratio),
            "committee_requested_size": int(effective_m),
            "committee_size": int(effective_m),
            "committee_online_count": int(effective_m),
            "committee_honest_count": int(honest_count),
            "committee_malicious_count": int(malicious_count),
            "committee_epoch": int(request.committee_epoch),
            "committee_updated": int(bool(request.committee_update_due)),
            "committee_update_interval": int(request.committee_update_interval),
            "recruit_ratio": 1.0,
            "backup_fill_used": 0,
            "t_recruit": 0.0,
            "t_build": float(t_build),
            "t_pbft": float(t_pbft),
            "t_vrf": float(t_vrf),
            "leader_prev_id": -1.0,
            "leader_next_id": int((int(self.local_reward_height) + effective_m) % max(1, effective_m)),
            "vrf_valid_count": int(effective_m),
            "malicious_count": int(malicious_count),
            "pbft_prepare_votes": int(effective_m),
            "pbft_commit_votes": int(effective_m),
            "pbft_event_count": int(2 * effective_m),
            "certificate_signer_count": int(effective_m),
            "chain_height": int(self.local_reward_height),
            "ledger_height": int(self.local_reward_height),
            "block_hash": f"local-reward-{self.local_reward_height:08d}",
        }

    @staticmethod
    def _observed_chain_fields(raw: Any, telemetry: Any) -> Dict[str, Any]:
        observed: Dict[str, Any] = {}
        if isinstance(telemetry, Mapping):
            source = dict(telemetry)
        elif isinstance(raw, Mapping):
            source = dict(raw)
        else:
            source = {}
        explicit_keys = (
            "backend_observed_commit",
            "backend_observed_chain_height",
            "backend_observed_ledger_height",
            "backend_observed_block_hash",
            "backend_observed_S",
            "backend_observed_D",
            "backend_observed_E",
            "backend_observed_t_cons",
            "backend_observed_e_cons",
        )
        for key in explicit_keys:
            if key in source:
                observed[key] = source.get(key)
        key_map = {
            "commit": "backend_observed_commit",
            "chain_height": "backend_observed_chain_height",
            "ledger_height": "backend_observed_ledger_height",
            "block_hash": "backend_observed_block_hash",
            "S": "backend_observed_S",
            "D": "backend_observed_D",
            "E": "backend_observed_E",
            "t_cons": "backend_observed_t_cons",
            "e_cons": "backend_observed_e_cons",
        }
        for src_key, dst_key in key_map.items():
            if src_key in source and dst_key not in observed:
                observed[dst_key] = source.get(src_key)
        return observed

    def run_round(self, request: ConsensusRoundRequest) -> Mapping[str, Any]:
        self.last_consensus_payload = self.build_consensus_payload(request)
        mode = str(self.execution_mode).lower()
        if bool(self.dry_run):
            return {
                "backend_name": str(self.name),
                "backend_async": int(self.supports_async),
                "backend_execution_mode": str(self.execution_mode),
                "backend_reward_source": "real_chain" if str(self.execution_mode) == "train" else "local_shadow",
                "backend_reset_policy": str(self.reset_policy),
                "backend_run_id": str(self.run_id),
                "backend_session_id": str(self.session_id),
                "real_chain_dry_run": 1,
                "commit": 0,
                "committee_requested_size": int(request.selected_m),
                "committee_size": int(request.selected_m),
                "chain_height": 0,
                "ledger_height": 0,
            }
        shadow_bypassed = int(mode == "shadow" and not bool(self.shadow_consensus_rpc))
        if shadow_bypassed:
            # Shadow mode is for adapter plumbing checks. Avoid calling a stale/real
            # consensus endpoint that might commit despite execution_mode=shadow.
            raw = {
                "ok": True,
                "backend_rpc_elapsed_s": 0.0,
                "backend_rpc_method": "local_shadow_consensus",
                "backend_rpc_shadow_bypassed": 1,
            }
            self.last_rpc_warning = "shadow_consensus_rpc_bypassed"
        else:
            raw = self._safe_rpc_call(str(self.method_round), self.last_consensus_payload)
            self.last_rpc_warning = ""
        telemetry = raw
        if isinstance(raw, Mapping):
            if isinstance(raw.get("telemetry"), Mapping):
                telemetry = raw.get("telemetry")
            elif isinstance(raw.get("consensus_result"), Mapping):
                telemetry = raw.get("consensus_result")
        observed_fields = self._observed_chain_fields(raw, telemetry)
        if mode in {"shadow", "execute"}:
            merged = merge_consensus_result(self._local_reward_telemetry(request))
        else:
            merged = merge_consensus_result(telemetry if isinstance(telemetry, Mapping) else {})
        if isinstance(telemetry, Mapping):
            for key, value in dict(telemetry).items():
                merged.setdefault(str(key), value)
        if isinstance(raw, Mapping):
            for key, value in dict(raw).items():
                if str(key) in {"telemetry", "consensus_result"}:
                    continue
                merged.setdefault(str(key), value)
        if mode == "shadow" and int(observed_fields.get("backend_observed_commit", 0)) > 0:
            self.last_rpc_warning = "shadow_consensus_rpc_committed"
        merged["backend_name"] = str(self.name)
        merged["backend_async"] = int(self.supports_async)
        merged["backend_execution_mode"] = str(self.execution_mode)
        merged["backend_reward_source"] = "real_chain" if mode == "train" else "local_shadow"
        merged["backend_reset_policy"] = str(self.reset_policy)
        merged["backend_run_id"] = str(self.run_id)
        merged["backend_session_id"] = str(self.session_id)
        merged["backend_rpc_error"] = str(self.last_rpc_error)
        merged["backend_rpc_warning"] = str(self.last_rpc_warning)
        merged["backend_rpc_shadow_bypassed"] = int(shadow_bypassed)
        merged.update(observed_fields)
        if isinstance(raw, Mapping):
            merged["backend_rpc_elapsed_s"] = float(raw.get("backend_rpc_elapsed_s", 0.0))
            merged["backend_rpc_method"] = str(raw.get("backend_rpc_method", self.method_round))
        if int(merged.get("committee_requested_size", 0)) <= 0:
            merged["committee_requested_size"] = int(request.selected_m)
        if int(merged.get("committee_size", 0)) <= 0:
            merged["committee_size"] = int(request.selected_m)
        if float(merged.get("malicious_ratio", 0.0)) <= 0.0:
            merged["malicious_ratio"] = float(request.malicious_ratio)
        merged.setdefault("backend_effective_malicious_ratio", float(request.malicious_ratio))
        return merged


@dataclass
class FiscoBcosBackend(RealChainBackend):
    chain_id: str = "fisco_bcos"
    name: str = "fisco_bcos"

    def __post_init__(self) -> None:
        super().__post_init__()
        if str(self.execution_mode).lower() == "shadow":
            # FISCO/PBFT calls are several seconds each. Shadow training should
            # validate adapter plumbing, not put live consensus in the PPO loop.
            self.shadow_consensus_rpc = False


def build_chain_backend(kind: str, **kwargs: Any) -> ChainBackend:
    mode = str(kind or "local_multinode").strip().lower()
    if mode in {"sim", "simulation"}:
        return SimulationChainBackend(
            max_capacity=int(kwargs.get("max_capacity", 10000)),
            total_nodes=int(kwargs.get("node_count", kwargs.get("total_nodes", 11))),
            committee_update_interval=int(kwargs.get("committee_update_interval", 10)),
            base_malicious_ratio=float(kwargs.get("base_malicious_ratio", 0.20)),
            offline_prob=float(kwargs.get("offline_prob", 0.05)),
            recruit_window=float(kwargs.get("recruit_window", 0.25)),
            backup_window=float(kwargs.get("backup_window", 0.25)),
            seed=int(kwargs.get("seed", 0)),
        )
    if mode in {"local", "local_multinode", "prototype"}:
        runtime = kwargs.get("runtime")
        if runtime is None:
            runtime = PrototypeChainRuntime(node_count=int(kwargs.get("node_count", 7)))
        config = LocalMultiNodeBackendConfig(
            base_latency_ms=float(kwargs.get("base_latency_ms", 0.0)),
            latency_jitter_ms=float(kwargs.get("latency_jitter_ms", 0.0)),
            node_failure_prob=float(kwargs.get("node_failure_prob", 0.0)),
            confirmation_delay_rounds=int(kwargs.get("confirmation_delay_rounds", 0)),
            snapshot_lag_rounds=int(kwargs.get("snapshot_lag_rounds", 0)),
            recruitment_window=float(kwargs.get("recruitment_window", 1.0)),
            seed=int(kwargs.get("seed", 0)),
        )
        return LocalMultiNodeBackend(runtime=runtime, config=config)
    if mode in {"real", "real_chain", "real_stub"}:
        return RealChainBackend(
            rpc_endpoint=str(kwargs.get("rpc_endpoint", "")),
            chain_id=str(kwargs.get("chain_id", "real_chain")),
            validator_count=int(kwargs.get("node_count", kwargs.get("validator_count", 11))),
            dry_run=bool(kwargs.get("dry_run", mode == "real_stub")),
            strict_rpc=bool(kwargs.get("strict_rpc", False)),
            rpc_timeout_s=float(kwargs.get("rpc_timeout_s", 5.0)),
            execution_mode=str(kwargs.get("execution_mode", "train")),
            reset_policy=str(kwargs.get("reset_policy", "session")),
            run_id=str(kwargs.get("run_id", "")),
            method_snapshot=str(kwargs.get("method_snapshot", "rl_getTxPoolSnapshot")),
            method_select=str(kwargs.get("method_select", "rl_onBlockSelected")),
            method_round=str(kwargs.get("method_round", "rl_runConsensusRound")),
            method_ingest=str(kwargs.get("method_ingest", "rl_ingestTxs")),
            method_reset=str(kwargs.get("method_reset", "rl_reset")),
            shadow_consensus_rpc=bool(kwargs.get("shadow_consensus_rpc", False)),
        )
    if mode in {"fisco", "fisco_bcos", "bcos"}:
        return FiscoBcosBackend(
            rpc_endpoint=str(kwargs.get("rpc_endpoint", "")),
            chain_id=str(kwargs.get("chain_id", "fisco_bcos")),
            validator_count=int(kwargs.get("node_count", kwargs.get("validator_count", 11))),
            dry_run=bool(kwargs.get("dry_run", False)),
            strict_rpc=bool(kwargs.get("strict_rpc", False)),
            rpc_timeout_s=float(kwargs.get("rpc_timeout_s", 5.0)),
            execution_mode=str(kwargs.get("execution_mode", "train")),
            reset_policy=str(kwargs.get("reset_policy", "session")),
            run_id=str(kwargs.get("run_id", "")),
            method_snapshot=str(kwargs.get("method_snapshot", "rl_getTxPoolSnapshot")),
            method_select=str(kwargs.get("method_select", "rl_onBlockSelected")),
            method_round=str(kwargs.get("method_round", "rl_runConsensusRound")),
            method_ingest=str(kwargs.get("method_ingest", "rl_ingestTxs")),
            method_reset=str(kwargs.get("method_reset", "rl_reset")),
            shadow_consensus_rpc=bool(kwargs.get("shadow_consensus_rpc", False)),
        )
    raise ValueError(f"Unsupported chain backend kind: {kind}")

