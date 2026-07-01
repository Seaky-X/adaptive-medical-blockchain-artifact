# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


CHANNELS = ("SEC", "URG", "NOR")
RPC_PROTOCOL_VERSION = 2


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return int(value)
    text = str(value or "").strip()
    if not text:
        return int(default)
    try:
        if text.startswith(("0x", "0X")):
            return int(text, 16)
        return int(text)
    except Exception:
        return int(default)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FiscoBcosJsonRpcClient:
    def __init__(self, endpoint: str, group_id: str = "group0", timeout_s: float = 5.0) -> None:
        self.endpoint = str(endpoint).strip()
        self.group_id = str(group_id).strip() or "group0"
        self.group_rpc_id = self._coerce_group_rpc_id(self.group_id)
        self.timeout_s = float(max(0.1, timeout_s))
        self.request_id = 0

    @staticmethod
    def _coerce_group_rpc_id(group_id: str) -> Any:
        text = str(group_id or "").strip()
        if text.lower().startswith("0x"):
            try:
                return int(text, 16)
            except Exception:
                return text
        if text.lstrip("+-").isdigit():
            return int(text)
        return text

    def _call(self, method: str, params: Optional[Sequence[Any]] = None) -> Any:
        if not self.endpoint:
            return None
        self.request_id += 1
        body = {
            "jsonrpc": "2.0",
            "method": str(method),
            "params": list(params or []),
            "id": int(self.request_id),
        }
        raw = json.dumps(body, ensure_ascii=True).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"FISCO RPC HTTP {exc.code}: {detail}") from exc
        if isinstance(payload, Mapping) and payload.get("error") is not None:
            raise RuntimeError(f"FISCO RPC error: {payload.get('error')}")
        if isinstance(payload, Mapping):
            return payload.get("result")
        return payload

    def get_block_number(self) -> int:
        result = self._call("getBlockNumber", [self.group_rpc_id])
        return _as_int(result, default=0)

    def get_sealer_list(self) -> List[str]:
        result = self._call("getSealerList", [self.group_rpc_id])
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes, bytearray)):
            rows: List[str] = []
            for item in result:
                if isinstance(item, Mapping):
                    node_id = item.get("nodeID", item.get("nodeId", item.get("id", "")))
                    if str(node_id).strip():
                        rows.append(str(node_id))
                elif str(item).strip():
                    rows.append(str(item))
            return rows
        return []

    def get_group_peers(self) -> List[str]:
        result = self._call("getGroupPeers", [self.group_rpc_id])
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes, bytearray)):
            return [str(item) for item in result]
        return []

    def get_pending_tx_size(self) -> int:
        result = self._call("getPendingTxSize", [self.group_rpc_id])
        return _as_int(result, default=0)

    def get_pbft_view(self) -> int:
        result = self._call("getPbftView", [self.group_rpc_id])
        return _as_int(result, default=0)

    def get_block_limit(self) -> int:
        try:
            result = self._call("getBlockLimit", [])
        except RuntimeError as exc:
            # Some FISCO-BCOS v2 JSON-RPC nodes do not expose getBlockLimit.
            # Treat it as optional telemetry instead of marking the live probe as failed.
            if "METHOD_NOT_FOUND" in str(exc) or "method being requested is not available" in str(exc):
                return 0
            raise
        return _as_int(result, default=0)

    def get_consensus_status(self) -> Dict[str, Any]:
        result = self._call("getConsensusStatus", [self.group_rpc_id])
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except Exception:
                return {"raw": result}
        if isinstance(result, Mapping):
            return dict(result)
        return {}

    def send_transaction(self, signed_transaction_data: str, with_proof: bool = True) -> Dict[str, Any]:
        result = self._call("sendTransaction", [self.group_rpc_id, "", str(signed_transaction_data), bool(with_proof)])
        if isinstance(result, Mapping):
            return dict(result)
        return {"raw": result}

    def get_transaction_receipt(self, tx_hash: str, with_proof: bool = True) -> Dict[str, Any]:
        result = self._call("getTransactionReceipt", [self.group_rpc_id, "", str(tx_hash), bool(with_proof)])
        if isinstance(result, Mapping):
            return dict(result)
        return {"raw": result}

    def probe(self) -> Dict[str, Any]:
        observed: Dict[str, Any] = {
            "fisco_group_id": self.group_id,
            "fisco_rpc_endpoint": self.endpoint,
        }
        if not self.endpoint:
            observed["fisco_probe_mode"] = "offline"
            return observed
        try:
            observed["fisco_block_number"] = self.get_block_number()
        except Exception as exc:
            observed["fisco_probe_error"] = f"getBlockNumber: {exc}"
            observed["fisco_probe_mode"] = "offline"
            return observed
        try:
            observed["fisco_sealer_list"] = self.get_sealer_list()
        except Exception as exc:
            observed["fisco_sealer_error"] = str(exc)
        try:
            observed["fisco_group_peers"] = self.get_group_peers()
        except Exception as exc:
            observed["fisco_group_peers_error"] = str(exc)
        try:
            observed["fisco_pending_tx_size"] = self.get_pending_tx_size()
        except Exception as exc:
            observed["fisco_pending_error"] = str(exc)
        try:
            observed["fisco_block_limit"] = self.get_block_limit()
        except Exception as exc:
            observed["fisco_block_limit_error"] = str(exc)
        try:
            observed["fisco_pbft_view"] = self.get_pbft_view()
        except Exception as exc:
            observed["fisco_view_error"] = str(exc)
        try:
            status = self.get_consensus_status()
            if status:
                observed["fisco_consensus_status"] = status
        except Exception as exc:
            observed["fisco_consensus_status_error"] = str(exc)
        observed["fisco_probe_mode"] = "live"
        return observed


class FiscoBcosBridgeState:
    def __init__(
        self,
        *,
        chain_id: str,
        group_id: str,
        fisco_rpc_endpoint: str,
        timeout_s: float,
        submit_mode: str = "observe_only",
        receipt_poll_attempts: int = 4,
        receipt_poll_interval_s: float = 0.25,
        signer_hook_endpoint: str = "",
        signer_hook_timeout_s: float = 5.0,
        vrf_seed_mode: str = "prev_leader_hash",
        committee_agent_endpoints: str = "",
        committee_agent_timeout_s: float = 1.5,
        committee_agent_fallback_to_sim: bool = False,
        disable_vrf: bool = False,
    ) -> None:
        self.chain_id = str(chain_id)
        self.group_id = str(group_id)
        self.pending: Dict[str, List[Dict[str, Any]]] = {ch: [] for ch in CHANNELS}
        self.recent: Dict[str, List[Dict[str, Any]]] = {ch: [] for ch in CHANNELS}
        self.last_selection: Dict[str, Any] = {}
        self.chain_height = 0
        self.run_id = ""
        self.session_id = ""
        self.reset_count = 0
        self.last_seed = "bootstrap-seed"
        self.last_leader_id = ""
        self.last_committee: List[str] = []
        self.vrf_seed_mode = str(vrf_seed_mode)
        self.disable_vrf = bool(disable_vrf)
        self.submit_mode = str(submit_mode).strip().lower() or "observe_only"
        if self.submit_mode not in {"observe_only", "contract_submit"}:
            self.submit_mode = "observe_only"
        self.receipt_poll_attempts = int(max(1, receipt_poll_attempts))
        self.receipt_poll_interval_s = float(max(0.0, receipt_poll_interval_s))
        self.signer_hook_endpoint = str(signer_hook_endpoint).strip()
        self.signer_hook_timeout_s = float(max(0.1, signer_hook_timeout_s))
        self.committee_agent_specs = self._parse_agent_endpoints(committee_agent_endpoints)
        self.committee_agent_timeout_s = float(max(0.05, committee_agent_timeout_s))
        self.committee_agent_fallback_to_sim = bool(committee_agent_fallback_to_sim)
        self.client = FiscoBcosJsonRpcClient(
            endpoint=str(fisco_rpc_endpoint),
            group_id=str(group_id),
            timeout_s=float(timeout_s),
        )

    @staticmethod
    def _parse_agent_endpoints(raw: str) -> List[Tuple[str, str]]:
        specs: List[Tuple[str, str]] = []
        text = str(raw or "").strip()
        if not text:
            return specs
        normalized = text.replace("\r", "\n").replace(";", "\n").replace(",", "\n")
        for item in normalized.splitlines():
            item = str(item).strip()
            if not item:
                continue
            if "=" in item and not item.lower().startswith(("http://", "https://")):
                node_id, endpoint = item.split("=", 1)
                node_id = str(node_id).strip()
                endpoint = str(endpoint).strip()
            else:
                node_id = ""
                endpoint = item
            if endpoint:
                specs.append((node_id, endpoint.rstrip("/")))
        return specs

    def _agent_endpoint_map(self, nodes: Sequence[str]) -> Dict[str, str]:
        if not self.committee_agent_specs:
            return {}
        exact = {
            str(node_id): str(endpoint)
            for node_id, endpoint in self.committee_agent_specs
            if str(node_id).strip()
        }
        sequential = [
            str(endpoint)
            for node_id, endpoint in self.committee_agent_specs
            if not str(node_id).strip()
        ]
        mapped: Dict[str, str] = {}
        for idx, node in enumerate(list(nodes)):
            node_id = str(node)
            if node_id in exact:
                mapped[node_id] = exact[node_id]
            elif idx < len(sequential):
                mapped[node_id] = sequential[idx]
        return mapped

    def _context_response(self) -> Dict[str, Any]:
        observed = self.client.probe()
        self.chain_height = int(observed.get("fisco_block_number", self.chain_height))
        return {
            "chain_id": self.chain_id,
            "group_id": self.group_id,
            "chain_height": int(self.chain_height),
            "rpc_protocol_version": RPC_PROTOCOL_VERSION,
            "supports_shadow_execution": 1,
            "fisco_submit_mode": str(self.submit_mode),
            "fisco_signer_hook_configured": int(bool(self.signer_hook_endpoint)),
            "dynamic_bft_agent_configured": int(bool(self.committee_agent_specs)),
            "dynamic_bft_agent_count": int(len(self.committee_agent_specs)),
            "run_id": self.run_id,
            "session_id": self.session_id,
            **observed,
        }

    def reset(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = dict(params or {})
        self.reset_count += 1
        self.run_id = str(params.get("run_id", self.run_id or f"{self.chain_id}-bridge"))
        self.session_id = str(params.get("session_id", f"{self.run_id}:session:{self.reset_count:06d}"))
        self.pending = {ch: [] for ch in CHANNELS}
        self.recent = {ch: [] for ch in CHANNELS}
        self.last_selection = {}
        self.last_seed = "bootstrap-seed"
        self.last_leader_id = ""
        self.last_committee = []
        response = {
            "ok": True,
            "reset_policy": str(params.get("reset_policy", "session")),
            **self._context_response(),
        }
        return response

    def ingest(self, params: Dict[str, Any]) -> Dict[str, Any]:
        rows = list(params.get("records", []))
        self.recent = {ch: [] for ch in CHANNELS}
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                continue
            ch = str(row.get("channel", row.get("ch", "NOR"))).upper()
            if ch not in CHANNELS:
                ch = "NOR"
            tx = dict(row)
            tx.setdefault("tx_id", len(self.pending[ch]) + idx)
            tx["channel"] = ch
            tx.setdefault("meta", {})
            self.pending[ch].append(tx)
            self.recent[ch].append(tx)
        return {
            "ok": True,
            "ingested": len(rows),
            "pending_counts": {ch: len(self.pending[ch]) for ch in CHANNELS},
            **self._context_response(),
        }

    def snapshot(self, params: Dict[str, Any]) -> Dict[str, Any]:
        context = self._context_response()
        return {
            "ok": True,
            "round_id": int(params.get("round_id", 0)),
            "pending": self.pending,
            "recent_arrivals": self.recent,
            "meta": {
                "bridge_name": "fisco_bcos_rl_bridge",
                "pending_counts": {ch: len(self.pending[ch]) for ch in CHANNELS},
                "vrf_seed_mode": self.vrf_seed_mode,
                "fisco_submit_mode": str(self.submit_mode),
                "fisco_signer_hook_configured": int(bool(self.signer_hook_endpoint)),
                "fisco_probe_mode": str(context.get("fisco_probe_mode", "")),
                "fisco_block_number": int(context.get("fisco_block_number", self.chain_height)),
                "fisco_block_limit": int(context.get("fisco_block_limit", 0)),
                "fisco_pending_tx_size": int(context.get("fisco_pending_tx_size", 0)),
                "fisco_pbft_view": int(context.get("fisco_pbft_view", 0)),
            },
            **context,
        }

    def on_block_selected(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self.last_selection = dict(params)
        ch = str(params.get("channel", "NOR")).upper()
        txs = list(params.get("txs", []))
        selected_ids = {str(tx.get("tx_id", tx.get("record_id", ""))) for tx in txs if isinstance(tx, Mapping)}
        if ch in CHANNELS and selected_ids:
            self.pending[ch] = [
                tx for tx in self.pending[ch]
                if str(tx.get("tx_id", tx.get("record_id", ""))) not in selected_ids
            ]
        return {
            "ok": True,
            "selected": len(txs),
            "pending_counts": {ch_name: len(self.pending[ch_name]) for ch_name in CHANNELS},
            **self._context_response(),
        }

    def _candidate_nodes(self, observed: Mapping[str, Any]) -> List[str]:
        sealers = [str(x) for x in list(observed.get("fisco_sealer_list", []))]
        peers = [str(x) for x in list(observed.get("fisco_group_peers", []))]
        nodes = sealers[:] if sealers else peers[:]
        if not nodes:
            nodes = [f"fisco-node-{idx:02d}" for idx in range(1, 12)]
        extras = [node for node in peers if node not in nodes]
        nodes.extend(extras)
        return nodes

    @staticmethod
    def _hash_unit(*parts: Any, offset: int = 0) -> float:
        digest = _sha256_hex("|".join(str(part) for part in parts))
        start = max(0, int(offset)) * 12
        chunk = digest[start:start + 12] or digest[:12]
        return float(int(chunk, 16)) / float(0xFFFFFFFFFFFF)

    @staticmethod
    def _bytes32_hash(value: Any) -> str:
        return "0x" + _sha256_hex(str(value))

    def _tx_root(self, txs: Sequence[Any]) -> str:
        leaves: List[str] = []
        for idx, tx in enumerate(txs):
            if isinstance(tx, Mapping):
                canonical = json.dumps(dict(tx), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            else:
                canonical = str(tx)
            leaves.append(_sha256_hex(f"{idx}|{canonical}"))
        return self._bytes32_hash("|".join(leaves) if leaves else "empty-tx-root")

    def _committee_root(self, committee: Sequence[str]) -> str:
        canonical = "|".join(str(node) for node in committee)
        return self._bytes32_hash(canonical if canonical else "empty-committee-root")

    def _certificate_hash(
        self,
        *,
        payload_hash: str,
        committee_root: str,
        prepare_root: str,
        commit_root: str,
        prepare_votes: int,
        commit_votes: int,
        leader_next: str,
    ) -> str:
        return self._bytes32_hash(
            f"{payload_hash}|{committee_root}|prepare_root={prepare_root}|commit_root={commit_root}|"
            f"prepare={int(prepare_votes)}|commit={int(commit_votes)}|leader={leader_next}"
        )

    def _node_response_delay(self, *, node_id: str, round_id: int, channel: str, base_net_lat: float) -> float:
        # Deterministic pseudo-latency: node traits are stable, while jitter changes per round/channel.
        compute_score = 0.45 + 0.55 * self._hash_unit(node_id, "compute")
        bandwidth_score = 0.45 + 0.55 * self._hash_unit(node_id, "bandwidth")
        reputation_score = 0.60 + 0.40 * self._hash_unit(node_id, "reputation")
        jitter = self._hash_unit(node_id, round_id, channel, "jitter")
        return float(max(0.0, base_net_lat)) + (
            0.002
            + 0.007 * (1.0 - bandwidth_score)
            + 0.005 * (1.0 - compute_score)
            + 0.003 * (1.0 - reputation_score)
            + 0.010 * jitter
        )

    def _recruit_committee(
        self,
        nodes: Sequence[str],
        selected_m: int,
        round_id: int,
        channel: str,
        base_net_lat: float,
    ) -> Dict[str, Any]:
        committee_target = max(1, int(selected_m))
        rows: List[Dict[str, Any]] = []
        for node in list(nodes):
            delay = self._node_response_delay(
                node_id=str(node),
                round_id=int(round_id),
                channel=str(channel),
                base_net_lat=float(base_net_lat),
            )
            rows.append(
                {
                    "node_id": str(node),
                    "response_delay_s": float(delay),
                    "response_valid": 1,
                }
            )
        rows.sort(key=lambda item: (float(item["response_delay_s"]), str(item["node_id"])))
        committee_rows = rows[:committee_target]
        for idx, row in enumerate(rows):
            row["response_rank"] = int(idx + 1)
            row["committee_selected"] = int(idx < len(committee_rows))
        committee = [str(row["node_id"]) for row in committee_rows]
        selected_delays = [float(row["response_delay_s"]) for row in committee_rows]
        deadline = float(max(selected_delays)) if selected_delays else 0.0
        mean_delay = float(sum(selected_delays) / len(selected_delays)) if selected_delays else 0.0
        if selected_delays:
            ordered_delays = sorted(selected_delays)
            p95_idx = int(0.95 * float(max(0, len(ordered_delays) - 1)))
            p95_delay = float(ordered_delays[p95_idx])
        else:
            p95_delay = 0.0
        insufficient = int(len(committee) < committee_target)
        return {
            "committee": committee,
            "committee_target": committee_target,
            "backup_fill_used": 0,
            "recruit_ratio": float(len(committee)) / float(max(1, committee_target)),
            "committee_insufficient": insufficient,
            "response_rows": rows,
            "response_deadline_s": deadline,
            "response_mean_s": mean_delay,
            "response_p95_s": p95_delay,
        }

    def _post_agent_vote(
        self,
        *,
        endpoint: str,
        payload: Mapping[str, Any],
        timeout_s: float,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        node_id = str(payload.get("node_id", ""))
        phase = str(payload.get("phase", "prepare"))
        raw = json.dumps(dict(payload), ensure_ascii=True).encode("utf-8")
        req = urllib.request.Request(
            str(endpoint),
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                response = json.loads(resp.read().decode("utf-8"))
            if not isinstance(response, Mapping):
                response = {}
            elapsed = float(time.perf_counter() - started)
            response_node = str(response.get("node_id", node_id))
            vote_valid = int(bool(response.get("vote_valid", response.get("ok", True))))
            signature = str(response.get("signature", response.get("vote_signature", "")))
            return {
                "node_id": response_node,
                "endpoint": str(endpoint),
                "phase": phase,
                "response_delay_s": elapsed,
                "response_valid": int(vote_valid and bool(signature)),
                "vote_valid": int(vote_valid),
                "signature": signature,
                "agent_reported_delay_s": float(response.get("agent_delay_s", 0.0) or 0.0),
                "agent_error": str(response.get("error", "")),
            }
        except Exception as exc:
            return {
                "node_id": node_id,
                "endpoint": str(endpoint),
                "phase": phase,
                "response_delay_s": float(time.perf_counter() - started),
                "response_valid": 0,
                "vote_valid": 0,
                "signature": "",
                "agent_reported_delay_s": 0.0,
                "agent_error": f"{type(exc).__name__}: {exc}",
            }

    @staticmethod
    def _vrf_endpoint(endpoint: str) -> str:
        return str(endpoint).rstrip("/") + "/vrf"

    @staticmethod
    def _verify_agent_vrf(
        *,
        row: Mapping[str, Any],
        vrf_seed: str,
        round_id: int,
        channel: str,
        node_id: str,
        committee_root: str,
    ) -> int:
        public_key = str(row.get("vrf_public_key", "")).strip()
        proof = str(row.get("vrf_proof", "")).strip()
        output = str(row.get("vrf_output", "")).strip()
        if not public_key or not proof or not output:
            return 0
        message_hash = "0x" + _sha256_hex(
            "|".join(["vrf-message", str(vrf_seed), str(round_id), str(channel), str(node_id), str(committee_root)])
        )
        expected_proof = "0x" + _sha256_hex("|".join([public_key, message_hash, "proof"]))
        expected_output = "0x" + _sha256_hex("|".join([expected_proof, public_key, "output"]))
        return int(
            str(row.get("vrf_message_hash", "")).strip() == message_hash
            and proof == expected_proof
            and output == expected_output
            and int(row.get("vrf_valid", 0) or 0)
        )

    def _post_agent_vrf(
        self,
        *,
        endpoint: str,
        payload: Mapping[str, Any],
        timeout_s: float,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        node_id = str(payload.get("node_id", ""))
        raw = json.dumps(dict(payload), ensure_ascii=True).encode("utf-8")
        req = urllib.request.Request(
            self._vrf_endpoint(str(endpoint)),
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                response = json.loads(resp.read().decode("utf-8"))
            if not isinstance(response, Mapping):
                response = {}
            elapsed = float(time.perf_counter() - started)
            response_node = str(response.get("node_id", node_id))
            vrf_valid = self._verify_agent_vrf(
                row=response,
                vrf_seed=str(payload.get("vrf_seed", "")),
                round_id=int(payload.get("round_id", 0) or 0),
                channel=str(payload.get("channel", "")),
                node_id=response_node,
                committee_root=str(payload.get("committee_root", "")),
            )
            return {
                "node_id": response_node,
                "endpoint": str(endpoint),
                "response_delay_s": elapsed,
                "vrf_valid": int(vrf_valid),
                "vrf_output": str(response.get("vrf_output", "")),
                "vrf_proof": str(response.get("vrf_proof", "")),
                "vrf_public_key": str(response.get("vrf_public_key", "")),
                "vrf_message_hash": str(response.get("vrf_message_hash", "")),
                "agent_reported_delay_s": float(response.get("agent_delay_s", 0.0) or 0.0),
                "agent_error": str(response.get("error", "")),
            }
        except Exception as exc:
            return {
                "node_id": node_id,
                "endpoint": str(endpoint),
                "response_delay_s": float(time.perf_counter() - started),
                "vrf_valid": 0,
                "vrf_output": "",
                "vrf_proof": "",
                "vrf_public_key": "",
                "vrf_message_hash": "",
                "agent_reported_delay_s": 0.0,
                "agent_error": f"{type(exc).__name__}: {exc}",
            }

    def _broadcast_agent_votes(
        self,
        *,
        node_endpoint_map: Mapping[str, str],
        nodes: Sequence[str],
        phase: str,
        round_id: int,
        channel: str,
        selected_m: int,
        selected_n: int,
        used_n: int,
        tx_root: str,
        candidate_block_hash: str,
        committee_root: str = "",
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        target_nodes = [str(node) for node in list(nodes) if str(node) in node_endpoint_map]
        if not target_nodes:
            return rows
        timeout_s = float(self.committee_agent_timeout_s)
        max_workers = int(min(64, max(1, len(target_nodes))))
        futures: List[Any] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for node_id in target_nodes:
                payload = {
                    "chain_id": self.chain_id,
                    "group_id": self.group_id,
                    "round_id": int(round_id),
                    "phase": str(phase),
                    "channel": str(channel),
                    "node_id": str(node_id),
                    "selected_m": int(selected_m),
                    "selected_n": int(selected_n),
                    "used_n": int(used_n),
                    "tx_root": str(tx_root),
                    "candidate_block_hash": str(candidate_block_hash),
                    "committee_root": str(committee_root),
                }
                futures.append(
                    pool.submit(
                        self._post_agent_vote,
                        endpoint=str(node_endpoint_map[node_id]),
                        payload=payload,
                        timeout_s=timeout_s,
                    )
                )
            for fut in concurrent.futures.as_completed(futures):
                rows.append(dict(fut.result()))
        rows.sort(key=lambda item: (float(item.get("response_delay_s", 0.0)), str(item.get("node_id", ""))))
        for idx, row in enumerate(rows):
            row["response_rank"] = int(idx + 1)
        return rows

    def _recruit_committee_with_agents(
        self,
        nodes: Sequence[str],
        selected_m: int,
        round_id: int,
        channel: str,
        selected_n: int,
        used_n: int,
        tx_root: str,
        candidate_block_hash: str,
    ) -> Optional[Dict[str, Any]]:
        node_endpoint_map = self._agent_endpoint_map(nodes)
        if not node_endpoint_map:
            return None
        committee_target = max(1, int(selected_m))
        rows = self._broadcast_agent_votes(
            node_endpoint_map=node_endpoint_map,
            nodes=list(nodes),
            phase="prepare",
            round_id=int(round_id),
            channel=str(channel),
            selected_m=int(selected_m),
            selected_n=int(selected_n),
            used_n=int(used_n),
            tx_root=str(tx_root),
            candidate_block_hash=str(candidate_block_hash),
        )
        valid_rows = [row for row in rows if int(row.get("response_valid", 0))]
        committee_rows = valid_rows[:committee_target]
        selected_ids = {str(row.get("node_id", "")) for row in committee_rows}
        for row in rows:
            row["committee_selected"] = int(str(row.get("node_id", "")) in selected_ids)
        committee = [str(row.get("node_id", "")) for row in committee_rows]
        selected_delays = [float(row.get("response_delay_s", 0.0)) for row in committee_rows]
        deadline = float(max(selected_delays)) if selected_delays else 0.0
        mean_delay = float(sum(selected_delays) / len(selected_delays)) if selected_delays else 0.0
        if selected_delays:
            ordered_delays = sorted(selected_delays)
            p95_idx = int(0.95 * float(max(0, len(ordered_delays) - 1)))
            p95_delay = float(ordered_delays[p95_idx])
        else:
            p95_delay = 0.0
        insufficient = int(len(committee) < committee_target)
        return {
            "committee": committee,
            "committee_target": committee_target,
            "backup_fill_used": 0,
            "recruit_ratio": float(len(committee)) / float(max(1, committee_target)),
            "committee_insufficient": insufficient,
            "response_rows": rows,
            "prepare_rows": committee_rows,
            "response_deadline_s": deadline,
            "response_mean_s": mean_delay,
            "response_p95_s": p95_delay,
            "agent_mode": 1,
            "agent_endpoint_count": int(len(node_endpoint_map)),
            "agent_response_count": int(len(rows)),
            "agent_valid_response_count": int(len(valid_rows)),
            "node_endpoint_map": dict(node_endpoint_map),
        }

    def _vote_root(self, rows: Sequence[Mapping[str, Any]], phase: str) -> str:
        leaves: List[str] = []
        for idx, row in enumerate(list(rows)):
            leaves.append(
                _sha256_hex(
                    "|".join(
                        [
                            str(phase),
                            str(idx),
                            str(row.get("node_id", "")),
                            str(row.get("signature", "")),
                            str(row.get("response_delay_s", "")),
                        ]
                    )
                )
            )
        return self._bytes32_hash("|".join(leaves) if leaves else f"empty-{phase}-root")

    def _collect_agent_vrf_outputs(
        self,
        *,
        node_endpoint_map: Mapping[str, str],
        committee: Sequence[str],
        round_id: int,
        channel: str,
        vrf_seed: str,
        committee_root: str,
    ) -> List[Dict[str, Any]]:
        target_nodes = [str(node) for node in list(committee) if str(node) in node_endpoint_map]
        if not target_nodes:
            return []
        rows: List[Dict[str, Any]] = []
        timeout_s = float(self.committee_agent_timeout_s)
        max_workers = int(min(64, max(1, len(target_nodes))))
        futures: List[Any] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for node_id in target_nodes:
                payload = {
                    "chain_id": self.chain_id,
                    "group_id": self.group_id,
                    "round_id": int(round_id),
                    "channel": str(channel),
                    "node_id": str(node_id),
                    "vrf_seed": str(vrf_seed),
                    "committee_root": str(committee_root),
                }
                futures.append(
                    pool.submit(
                        self._post_agent_vrf,
                        endpoint=str(node_endpoint_map[node_id]),
                        payload=payload,
                        timeout_s=timeout_s,
                    )
                )
            for fut in concurrent.futures.as_completed(futures):
                rows.append(dict(fut.result()))
        rows.sort(
            key=lambda item: (
                0 if int(item.get("vrf_valid", 0) or 0) else 1,
                str(item.get("vrf_output", "")),
                float(item.get("response_delay_s", 0.0)),
                str(item.get("node_id", "")),
            )
        )
        for idx, row in enumerate(rows):
            row["vrf_rank"] = int(idx + 1)
        return rows

    def _vrf_root(self, rows: Sequence[Mapping[str, Any]]) -> str:
        leaves: List[str] = []
        for idx, row in enumerate(list(rows)):
            leaves.append(
                _sha256_hex(
                    "|".join(
                        [
                            "vrf",
                            str(idx),
                            str(row.get("node_id", "")),
                            str(row.get("vrf_public_key", "")),
                            str(row.get("vrf_output", "")),
                            str(row.get("vrf_proof", "")),
                            str(row.get("vrf_valid", "")),
                        ]
                    )
                )
            )
        return self._bytes32_hash("|".join(leaves) if leaves else "empty-vrf-root")

    def _vrf_outputs(self, committee: Sequence[str], round_id: int, channel: str) -> List[Dict[str, Any]]:
        outputs: List[Dict[str, Any]] = []
        seed = self.last_seed or "bootstrap-seed"
        for node_id in committee:
            payload = f"{seed}|{round_id}|{channel}|{node_id}"
            proof = _sha256_hex(payload)
            outputs.append(
                {
                    "node_id": str(node_id),
                    "vrf_output": str(proof),
                    "vrf_proof": str(proof),
                    "vrf_public_key": "",
                    "vrf_message_hash": "",
                    "vrf_valid": 1,
                    "vrf_source": "bridge_sim",
                }
            )
        outputs.sort(key=lambda item: str(item["vrf_output"]))
        return outputs

    @staticmethod
    def _extract_signed_transaction(params: Mapping[str, Any]) -> str:
        decision_meta = params.get("decision_meta", {})
        if not isinstance(decision_meta, Mapping):
            decision_meta = {}
        candidates = [
            decision_meta.get("signed_transaction_data"),
            decision_meta.get("signed_tx"),
            decision_meta.get("fisco_signed_transaction"),
            decision_meta.get("fisco_signed_tx"),
            params.get("signed_transaction_data"),
            params.get("signed_tx"),
        ]
        for item in candidates:
            text = str(item or "").strip()
            if text:
                return text
        return ""

    def _submit_signed_transaction(self, signed_tx: str) -> Dict[str, Any]:
        submit_result = self.client.send_transaction(str(signed_tx), with_proof=True)
        tx_hash = str(
            submit_result.get("transactionHash")
            or submit_result.get("hash")
            or submit_result.get("txHash")
            or ""
        )
        receipt = submit_result.get("transactionReceipt")
        if not isinstance(receipt, Mapping):
            receipt = {}
        if tx_hash:
            for _ in range(int(self.receipt_poll_attempts)):
                if receipt and str(receipt.get("transactionHash", receipt.get("hash", ""))).strip():
                    break
                polled = self.client.get_transaction_receipt(tx_hash, with_proof=True)
                if isinstance(polled, Mapping) and polled:
                    receipt = dict(polled)
                    break
                if float(self.receipt_poll_interval_s) > 0.0:
                    time.sleep(float(self.receipt_poll_interval_s))
        status_value = receipt.get("status", "")
        status_int = _as_int(status_value, default=-1)
        commit = int(status_int == 0)
        block_number = _as_int(receipt.get("blockNumber", self.chain_height), default=int(self.chain_height))
        block_hash = str(receipt.get("hash", receipt.get("transactionHash", tx_hash)))
        message = str(receipt.get("message", ""))
        self.chain_height = max(int(self.chain_height), int(block_number))
        return {
            "submit_attempted": 1,
            "submit_success": int(commit),
            "submitted_tx_hash": str(tx_hash),
            "receipt_status": int(status_int),
            "receipt_block_number": int(block_number),
            "receipt_block_hash": str(block_hash),
            "submit_warning": str(message),
        }

    def _submit_info_from_hook_response(self, response: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(response, Mapping):
            return None
        direct_keys = {
            "direct_submit",
            "submit_attempted",
            "submit_success",
            "submitted_tx_hash",
            "receipt_status",
            "receipt_block_number",
            "receipt_block_hash",
            "submit_warning",
        }
        if not any(key in response for key in direct_keys):
            return None
        attempted = _as_int(response.get("submit_attempted", response.get("direct_submit", 1)), default=1)
        success = _as_int(response.get("submit_success", 0), default=0)
        receipt_status = _as_int(response.get("receipt_status", 0 if success else -1), default=-1)
        receipt_block_number = _as_int(
            response.get("receipt_block_number", self.chain_height),
            default=int(self.chain_height),
        )
        self.chain_height = max(int(self.chain_height), int(receipt_block_number))
        return {
            "submit_attempted": int(attempted),
            "submit_success": int(success),
            "submitted_tx_hash": str(response.get("submitted_tx_hash", "")),
            "receipt_status": int(receipt_status),
            "receipt_block_number": int(receipt_block_number),
            "receipt_block_hash": str(response.get("receipt_block_hash", "")),
            "submit_warning": str(response.get("submit_warning", response.get("warning", ""))),
        }

    def _request_signed_transaction(
        self,
        *,
        params: Mapping[str, Any],
        committee: Sequence[str],
        leader_next: str,
        observed: Mapping[str, Any],
        round_artifacts: Mapping[str, Any],
    ) -> Dict[str, Any]:
        endpoint = str(self.signer_hook_endpoint or "").strip()
        if not endpoint:
            return {"signed_transaction_data": "", "warning": ""}
        round_summary = {
            "payload_version": 1,
            "intent": "rl_round_commit",
            "chain_id": self.chain_id,
            "group_id": self.group_id,
            "round_id": int(params.get("round_id", 0)),
            "channel": str(params.get("channel", "NOR")),
            "selected_m": int(params.get("selected_m", 0)),
            "selected_n": int(params.get("selected_n", 0)),
            "used_n": int(params.get("used_n", 0)),
            "tx_count": int(len(list(params.get("txs", [])))),
            "committee_size": int(len(committee)),
            "leader_next_id": str(leader_next),
        }
        for key in (
            "tx_root",
            "committee_root",
            "prepare_root",
            "commit_root",
            "candidate_block_hash",
            "certificate_hash",
            "candidate_node_count",
            "agent_mode",
            "prepare_votes",
            "commit_votes",
            "vrf_root",
            "vrf_valid_count",
            "response_deadline_s",
        ):
            if key in round_artifacts:
                round_summary[key] = round_artifacts[key]
        payload_hash = str(round_artifacts.get("payload_hash", "")).strip()
        if not payload_hash:
            canonical_payload = json.dumps(round_summary, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            payload_hash = "0x" + hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        payload = {
            "chain_id": self.chain_id,
            "group_id": self.group_id,
            "round_id": int(params.get("round_id", 0)),
            "channel": str(params.get("channel", "NOR")),
            "selected_m": int(params.get("selected_m", 0)),
            "selected_n": int(params.get("selected_n", 0)),
            "used_n": int(params.get("used_n", 0)),
            "committee": list(committee),
            "leader_next_id": str(leader_next),
            "txs": list(params.get("txs", [])),
            "decision_meta": dict(params.get("decision_meta", {})) if isinstance(params.get("decision_meta", {}), Mapping) else {},
            "fisco_block_limit": int(observed.get("fisco_block_limit", 0)),
            "fisco_block_number": int(observed.get("fisco_block_number", self.chain_height)),
            "contract_intent": {
                **round_summary,
                "payload_hash": str(payload_hash),
                "recommended_method": (
                    "recordRoundV2(bytes32,uint256,string,uint256,uint256,uint256,bytes32,bytes32,bytes32,uint256)+recordAgentEvidence(uint256,bytes32,bytes32,bytes32,bytes32,uint256,uint256,uint256)"
                    if int(round_summary.get("agent_mode", 0))
                    else "recordRoundV2(bytes32,uint256,string,uint256,uint256,uint256,bytes32,bytes32,bytes32,uint256)"
                ),
            },
        }
        raw = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.signer_hook_timeout_s) as resp:
                response = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return {"signed_transaction_data": "", "warning": f"signer_hook_error: {type(exc).__name__}: {exc}"}
        if not isinstance(response, Mapping):
            return {"signed_transaction_data": "", "warning": "signer_hook_invalid_response"}
        signed = str(
            response.get("signed_transaction_data")
            or response.get("signed_tx")
            or response.get("fisco_signed_transaction")
            or ""
        ).strip()
        warning = str(response.get("warning", ""))
        result: Dict[str, Any] = {"signed_transaction_data": signed, "warning": warning}
        for key in (
            "direct_submit",
            "submit_attempted",
            "submit_success",
            "submitted_tx_hash",
            "receipt_status",
            "receipt_block_number",
            "receipt_block_hash",
            "submit_warning",
        ):
            if key in response:
                result[key] = response[key]
        return result

    def run_round(self, params: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        round_id = int(params.get("round_id", 0))
        channel = str(params.get("channel", "NOR")).upper()
        selected_m = max(1, int(params.get("selected_m", 1)))
        used_n = max(0, int(params.get("used_n", 0)))
        malicious_ratio = float(params.get("malicious_ratio", 0.0))
        base_net_lat = float(params.get("base_net_lat", 0.0))
        net_bw_mbps = max(1e-6, float(params.get("net_bw_mbps", 100.0)))
        txs = list(params.get("txs", []))
        execution_mode = str(params.get("execution_mode", params.get("mode", "train"))).lower()
        observed = self.client.probe()
        self.chain_height = int(observed.get("fisco_block_number", self.chain_height))
        nodes = self._candidate_nodes(observed)
        tx_root = self._tx_root(txs)
        candidate_block_hash = self._bytes32_hash(
            json.dumps(
                {
                    "round_id": int(round_id),
                    "channel": str(channel),
                    "selected_n": int(params.get("selected_n", 0)),
                    "used_n": int(used_n),
                    "tx_root": str(tx_root),
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            )
        )
        recruitment = self._recruit_committee_with_agents(
            nodes=nodes,
            selected_m=selected_m,
            round_id=round_id,
            channel=channel,
            selected_n=int(params.get("selected_n", 0)),
            used_n=int(used_n),
            tx_root=str(tx_root),
            candidate_block_hash=str(candidate_block_hash),
        )
        if recruitment is None:
            recruitment = self._recruit_committee(
                nodes=nodes,
                selected_m=selected_m,
                round_id=round_id,
                channel=channel,
                base_net_lat=base_net_lat,
            )
        elif int(recruitment.get("committee_insufficient", 0)) and bool(self.committee_agent_fallback_to_sim):
            fallback = self._recruit_committee(
                nodes=nodes,
                selected_m=selected_m,
                round_id=round_id,
                channel=channel,
                base_net_lat=base_net_lat,
            )
            fallback["agent_mode"] = 0
            fallback["agent_fallback_used"] = 1
            recruitment = fallback
        agent_mode = int(recruitment.get("agent_mode", 0))
        committee = list(recruitment["committee"])
        committee_root = self._committee_root(committee)
        input_seed = str(self.last_seed or "bootstrap-seed")
        if self.disable_vrf:
            vrf_rows = []
            vrf_source = "disabled"
        elif agent_mode:
            vrf_rows = self._collect_agent_vrf_outputs(
                node_endpoint_map=dict(recruitment.get("node_endpoint_map", {})),
                committee=committee,
                round_id=int(round_id),
                channel=str(channel),
                vrf_seed=str(input_seed),
                committee_root=str(committee_root),
            )
            vrf_source = "agent"
        else:
            vrf_rows = self._vrf_outputs(committee=committee, round_id=round_id, channel=channel)
            vrf_source = "bridge_sim"
        vrf_valid_rows = [row for row in vrf_rows if int(row.get("vrf_valid", 0) or 0)]
        if self.disable_vrf:
            leader_next = str(committee[int(round_id) % int(max(1, len(committee)))]) if committee else ""
        else:
            leader_next = str(vrf_valid_rows[0]["node_id"]) if vrf_valid_rows else ""
        vrf_root = self._vrf_root(vrf_rows)
        if self.disable_vrf:
            vrf_root = self._bytes32_hash(f"vrf-disabled|{round_id}|{channel}|{leader_next}")
        self.last_committee = committee
        self.last_seed = _sha256_hex(f"{leader_next}|{round_id}|{channel}|{len(txs)}|{vrf_root}")
        prev_leader = self.last_leader_id
        self.last_leader_id = str(leader_next)

        if agent_mode:
            commit_rows_all = self._broadcast_agent_votes(
                node_endpoint_map=dict(recruitment.get("node_endpoint_map", {})),
                nodes=committee,
                phase="commit",
                round_id=int(round_id),
                channel=str(channel),
                selected_m=int(selected_m),
                selected_n=int(params.get("selected_n", 0)),
                used_n=int(used_n),
                tx_root=str(tx_root),
                candidate_block_hash=str(candidate_block_hash),
                committee_root=str(committee_root),
            )
            commit_rows = [row for row in commit_rows_all if int(row.get("response_valid", 0))]
            prepare_rows = [
                row for row in list(recruitment.get("prepare_rows", []))
                if int(row.get("response_valid", 0))
            ]
        else:
            prepare_rows = [
                {
                    "node_id": str(node),
                    "phase": "prepare",
                    "response_delay_s": float(recruitment.get("response_deadline_s", 0.0)),
                    "response_valid": 1,
                    "signature": _sha256_hex(f"sim|prepare|{round_id}|{channel}|{node}|{candidate_block_hash}"),
                }
                for node in committee
            ]
            commit_rows_all = [
                {
                    "node_id": str(node),
                    "phase": "commit",
                    "response_delay_s": float(recruitment.get("response_deadline_s", 0.0)),
                    "response_valid": 1,
                    "signature": _sha256_hex(f"sim|commit|{round_id}|{channel}|{node}|{candidate_block_hash}"),
                }
                for node in committee
            ]
            commit_rows = list(commit_rows_all)
        prepare_votes = int(len(prepare_rows))
        commit_votes = int(len(commit_rows))
        prepare_root = self._vote_root(prepare_rows, "prepare")
        commit_root = self._vote_root(commit_rows, "commit")
        commit_delays = [float(row.get("response_delay_s", 0.0)) for row in commit_rows_all]
        t_commit_agent = float(max(commit_delays)) if commit_delays else 0.0

        size_bytes = sum(int(tx.get("size_bytes", 512)) for tx in txs if isinstance(tx, Mapping))
        t_build = 0.001 * max(1, used_n)
        t_pbft = 0.002 * max(1, len(committee)) * max(1, len(committee))
        t_pbft += size_bytes * 8.0 / (net_bw_mbps * 1_000_000.0)
        t_vrf = 0.0005 * max(1, len(committee))
        t_recruit = float(recruitment.get("response_deadline_s", 0.0))
        t_cons = base_net_lat + t_build + t_pbft + t_vrf + t_recruit + (t_commit_agent if agent_mode else 0.0)
        e_cons = 0.015 * max(1, len(committee)) + 0.00005 * max(0, used_n)
        payload_basis = {
            "payload_version": 3 if agent_mode else 2,
            "round_id": int(round_id),
            "channel": str(channel),
            "selected_m": int(selected_m),
            "selected_n": int(params.get("selected_n", 0)),
            "used_n": int(used_n),
            "tx_root": str(tx_root),
            "committee_root": str(committee_root),
            "prepare_root": str(prepare_root),
            "commit_root": str(commit_root),
            "candidate_block_hash": str(candidate_block_hash),
            "candidate_node_count": int(len(nodes)),
            "agent_mode": int(agent_mode),
            "prepare_votes": int(prepare_votes),
            "commit_votes": int(commit_votes),
            "leader_next_id": str(leader_next),
            "vrf_root": str(vrf_root),
            "vrf_valid_count": int(len(vrf_valid_rows)),
        }
        payload_hash = "0x" + _sha256_hex(json.dumps(payload_basis, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
        certificate_hash = self._certificate_hash(
            payload_hash=payload_hash,
            committee_root=committee_root,
            prepare_root=prepare_root,
            commit_root=commit_root,
            prepare_votes=prepare_votes,
            commit_votes=commit_votes,
            leader_next=str(leader_next),
        )
        round_artifacts = {
            **payload_basis,
            "payload_hash": str(payload_hash),
            "certificate_hash": str(certificate_hash),
            "response_deadline_s": float(recruitment.get("response_deadline_s", 0.0)),
        }
        wrapper_commit_mode = "observe_only"
        submit_info = {
            "submit_attempted": 0,
            "submit_success": 0,
            "submitted_tx_hash": "",
            "receipt_status": -1,
            "receipt_block_number": int(self.chain_height),
            "receipt_block_hash": "",
            "submit_warning": "",
        }
        if execution_mode == "train" and self.submit_mode == "contract_submit":
            wrapper_commit_mode = "contract_submit"
            signed_tx = self._extract_signed_transaction(params)
            direct_submitted = False
            if not signed_tx:
                signer_result = self._request_signed_transaction(
                    params=params,
                    committee=committee,
                    leader_next=str(leader_next),
                    observed=observed,
                    round_artifacts=round_artifacts,
                )
                signed_tx = str(signer_result.get("signed_transaction_data", "")).strip()
                if str(signer_result.get("warning", "")).strip():
                    submit_info["submit_warning"] = str(signer_result.get("warning", ""))
                direct_submit_info = self._submit_info_from_hook_response(signer_result)
                if direct_submit_info is not None:
                    submit_info = direct_submit_info
                    direct_submitted = True
            if signed_tx:
                try:
                    submit_info = self._submit_signed_transaction(signed_tx)
                except Exception as exc:
                    submit_info["submit_attempted"] = 1
                    submit_info["submit_warning"] = f"{type(exc).__name__}: {exc}"
            elif not direct_submitted and not str(submit_info["submit_warning"]).strip():
                submit_info["submit_warning"] = "missing_signed_transaction_data"
        if execution_mode == "shadow":
            wrapper_commit_mode = "shadow_observe"
            logical_commit = 0
        else:
            logical_commit = (
                int(submit_info["submit_success"])
                if wrapper_commit_mode == "contract_submit"
                else int(len(committee) >= 4 and used_n >= 0)
            )
        if int(recruitment.get("committee_insufficient", 0)):
            logical_commit = 0
        if agent_mode and int(commit_votes) < int(len(committee)):
            logical_commit = 0
        if agent_mode and not str(leader_next).strip():
            logical_commit = 0
        p_secure = max(0.05, min(1.0, 1.0 - malicious_ratio))
        modeled_t_cons = float(t_cons)
        modeled_e_cons = float(e_cons)
        modeled_S = float(p_secure if logical_commit else 0.25 * p_secure)
        modeled_D = float(1.0 / (1.0 + modeled_t_cons))
        modeled_E = float(1.0 / (1.0 + modeled_e_cons))

        round_elapsed_s = float(time.perf_counter() - started)
        committee_size = int(max(1, len(committee)))
        candidate_count = int(max(committee_size, len(nodes)))
        decision_meta = params.get("decision_meta", {})
        if not isinstance(decision_meta, Mapping):
            decision_meta = {}
        m_min = _as_int(decision_meta.get("m_min", 4), default=4)
        m_max = _as_int(decision_meta.get("m_max", max(m_min, selected_m)), default=max(m_min, selected_m))
        m_range = float(max(1, int(m_max) - int(m_min)))
        m_scale = float(max(0.0, min(1.0, (float(committee_size) - float(m_min)) / m_range)))
        prepare_ratio = float(max(0.0, min(1.0, float(prepare_votes) / float(committee_size))))
        commit_ratio = float(max(0.0, min(1.0, float(commit_votes) / float(committee_size))))
        vrf_ratio = float(max(0.0, min(1.0, float(len(vrf_valid_rows)) / float(committee_size))))
        submit_success = int(submit_info.get("submit_success", 0) or 0)
        submit_ratio = float(submit_success if wrapper_commit_mode == "contract_submit" else logical_commit)
        quorum_f = int(max(0, (committee_size - 1) // 3))
        quorum_need = int(min(committee_size, 2 * quorum_f + 1))
        quorum_margin = float(max(0.0, min(1.0, (float(commit_votes) - float(quorum_need) + 1.0) / float(committee_size))))
        observed_commit = int(bool(logical_commit))
        observed_S = float(0.0)
        if observed_commit:
            observed_S = float(max(0.0, min(1.0,
                0.28 * prepare_ratio
                + 0.28 * commit_ratio
                + 0.18 * vrf_ratio
                + 0.14 * m_scale
                + 0.07 * quorum_margin
                + 0.05 * submit_ratio
            )))
        observed_t_cons = float(max(round_elapsed_s, t_recruit + t_commit_agent))
        observed_D = float(1.0 / (1.0 + observed_t_cons))
        message_count = int(max(0, len(prepare_rows) + len(commit_rows_all) + len(vrf_rows)))
        payload_kb = float(max(0.0, float(size_bytes) / 1024.0))
        observed_e_cons = float(
            0.006 * float(message_count)
            + 0.0015 * payload_kb
            + 0.00005 * float(max(0, used_n))
            + 0.010 * float(submit_info.get("submit_attempted", 0) or 0)
            + 0.015 * observed_t_cons
        )
        observed_E = float(1.0 / (1.0 + observed_e_cons))
        telemetry = {
            "commit": int(logical_commit),
            "S": float(modeled_S),
            "D": float(modeled_D),
            "E": float(modeled_E),
            "modeled_S": float(modeled_S),
            "modeled_D": float(modeled_D),
            "modeled_E": float(modeled_E),
            "modeled_t_cons": float(modeled_t_cons),
            "modeled_e_cons": float(modeled_e_cons),
            "backend_observed_S": float(observed_S),
            "backend_observed_D": float(observed_D),
            "backend_observed_E": float(observed_E),
            "backend_observed_t_cons": float(observed_t_cons),
            "backend_observed_e_cons": float(observed_e_cons),
            "backend_observed_utility_source": "agent_fisco_measured" if agent_mode else "fisco_wrapper_measured",
            "backend_observed_message_count": int(message_count),
            "backend_observed_payload_kb": float(payload_kb),
            "backend_observed_quorum_need": int(quorum_need),
            "backend_observed_quorum_margin": float(quorum_margin),
            "p_secure": float(p_secure),
            "t_cons": float(t_cons),
            "e_cons": float(e_cons),
            "malicious_ratio": float(malicious_ratio),
            "p_hat": float(malicious_ratio),
            "committee_requested_size": int(selected_m),
            "committee_size": int(len(committee)),
            "committee_online_count": int(len(committee)),
            "committee_honest_count": int(round(len(committee) * (1.0 - malicious_ratio))),
            "committee_malicious_count": int(round(len(committee) * malicious_ratio)),
            "committee_epoch": int(params.get("committee_epoch", 0)),
            "committee_updated": int(bool(params.get("committee_update_due", False))),
            "committee_update_interval": int(params.get("committee_update_interval", 1)),
            "recruit_ratio": float(recruitment["recruit_ratio"]),
            "backup_fill_used": int(recruitment["backup_fill_used"]),
            "committee_insufficient": int(recruitment.get("committee_insufficient", 0)),
            "committee_response_deadline_s": float(recruitment.get("response_deadline_s", 0.0)),
            "committee_response_mean_s": float(recruitment.get("response_mean_s", 0.0)),
            "committee_response_p95_s": float(recruitment.get("response_p95_s", 0.0)),
            "t_recruit": float(t_recruit),
            "t_build": float(t_build),
            "t_pbft": float(t_pbft),
            "t_vrf": float(t_vrf),
            "committee_recruiter_leader_id": str(prev_leader),
            "committee_recruited_count": int(len(committee)),
            "committee_backfill_count": int(recruitment["backup_fill_used"]),
            "committee_delayed_candidate_count": int(max(0, len(nodes) - len(committee))),
            "committee_recruitment_window": float(recruitment.get("response_deadline_s", 0.0)),
            "committee_response_rows": list(recruitment.get("response_rows", [])),
            "dynamic_bft_agent_mode": int(agent_mode),
            "dynamic_bft_agent_endpoint_count": int(recruitment.get("agent_endpoint_count", 0)),
            "dynamic_bft_agent_response_count": int(recruitment.get("agent_response_count", len(recruitment.get("response_rows", [])))),
            "dynamic_bft_agent_valid_response_count": int(recruitment.get("agent_valid_response_count", len(committee))),
            "dynamic_bft_prepare_root": str(prepare_root),
            "dynamic_bft_commit_root": str(commit_root),
            "dynamic_bft_candidate_block_hash": str(candidate_block_hash),
            "dynamic_bft_commit_response_count": int(len(commit_rows_all)),
            "dynamic_bft_commit_valid_count": int(len(commit_rows)),
            "dynamic_bft_commit_deadline_s": float(t_commit_agent),
            "dynamic_bft_vrf_root": str(vrf_root),
            "dynamic_bft_vrf_source": str(vrf_source),
            "dynamic_bft_vrf_disabled": int(bool(self.disable_vrf)),
            "dynamic_bft_vrf_agent_response_count": int(len(vrf_rows) if agent_mode else 0),
            "dynamic_bft_vrf_agent_valid_count": int(len(vrf_valid_rows) if agent_mode else 0),
            "leader_prev_id": str(prev_leader),
            "leader_next_id": str(leader_next),
            "vrf_valid_count": int(sum(int(row.get("vrf_valid", 0) or 0) for row in vrf_rows)),
            "vrf_seed_hex": str(input_seed),
            "vrf_randomness_hex": str(vrf_valid_rows[0]["vrf_output"]) if vrf_valid_rows else "",
            "vrf_output_count": int(len(vrf_rows)),
            "malicious_count": int(round(len(committee) * malicious_ratio)),
            "pbft_prepare_votes": int(prepare_votes),
            "pbft_commit_votes": int(commit_votes),
            "pbft_event_count": int(2 * len(committee)),
            "certificate_signer_count": int(len(committee)),
            "fisco_payload_hash": str(payload_hash),
            "fisco_tx_root": str(tx_root),
            "fisco_committee_root": str(committee_root),
            "fisco_certificate_hash": str(certificate_hash),
            "fisco_vrf_root": str(vrf_root),
            "fisco_round_evidence_version": int(3 if agent_mode else 2),
            "chain_height": int(self.chain_height),
            "ledger_height": int(self.chain_height),
            "block_hash": f"fisco-wrapper-{self.chain_height:08d}-{round_id:06d}",
            "backend_rpc_elapsed_s": float(round_elapsed_s),
            "backend_rpc_method": "rl_runConsensusRound",
            "backend_execution_mode": str(execution_mode),
            "backend_reward_source": "real_chain" if execution_mode == "train" else "local_shadow",
            "backend_observed_commit": int(logical_commit),
            "backend_observed_chain_height": int(self.chain_height),
            "backend_observed_ledger_height": int(self.chain_height),
            "backend_observed_block_hash": str(submit_info["receipt_block_hash"]),
            "fisco_group_id": self.group_id,
            "fisco_consensus_mode": "app_dynamic_bft" if agent_mode else "pbft-wrapper",
            "fisco_wrapper_commit_mode": str(wrapper_commit_mode),
            "fisco_selected_main_channel": channel,
            "fisco_candidate_node_count": int(len(nodes)),
            "fisco_probe_mode": str(observed.get("fisco_probe_mode", "")),
            "fisco_block_number": int(observed.get("fisco_block_number", self.chain_height)),
            "fisco_block_limit": int(observed.get("fisco_block_limit", 0)),
            "fisco_pending_tx_size": int(observed.get("fisco_pending_tx_size", 0)),
            "fisco_pbft_view": int(observed.get("fisco_pbft_view", 0)),
            "fisco_submit_mode": str(self.submit_mode),
            "fisco_signer_hook_configured": int(bool(self.signer_hook_endpoint)),
            "fisco_vrf_seed": str(self.last_seed),
            "fisco_vrf_rows": vrf_rows,
            "fisco_submit_attempted": int(submit_info["submit_attempted"]),
            "fisco_submit_success": int(submit_info["submit_success"]),
            "fisco_submitted_tx_hash": str(submit_info["submitted_tx_hash"]),
            "fisco_receipt_status": int(submit_info["receipt_status"]),
            "fisco_receipt_block_number": int(submit_info["receipt_block_number"]),
            "fisco_submit_warning": str(submit_info["submit_warning"]),
        }
        if isinstance(observed.get("fisco_consensus_status"), Mapping):
            telemetry["fisco_consensus_status"] = observed["fisco_consensus_status"]
        context = {
            "chain_id": self.chain_id,
            "group_id": self.group_id,
            "chain_height": int(self.chain_height),
            "rpc_protocol_version": RPC_PROTOCOL_VERSION,
            "supports_shadow_execution": 1,
            "run_id": self.run_id,
            "session_id": self.session_id,
            **observed,
        }
        result = {
            "ok": True,
            "telemetry": telemetry,
            **context,
        }
        return result


def make_handler(state: FiscoBcosBridgeState):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            context = state._context_response()
            body = json.dumps(
                {
                    "ok": True,
                    "service": "fisco-bcos-rl-bridge",
                    "rpc_protocol_version": RPC_PROTOCOL_VERSION,
                    "chain_id": state.chain_id,
                    "group_id": state.group_id,
                    "submit_mode": str(state.submit_mode),
                    "signer_hook_configured": int(bool(state.signer_hook_endpoint)),
                    **context,
                    "methods": [
                        "rl_getTxPoolSnapshot",
                        "rl_onBlockSelected",
                        "rl_runConsensusRound",
                        "rl_ingestTxs",
                        "rl_reset",
                    ],
                },
                ensure_ascii=True,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            started = time.perf_counter()
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                method = str(req.get("method", ""))
                params = req.get("params", {})
                if not isinstance(params, dict):
                    params = {}
                if method == "rl_reset":
                    result = state.reset(params)
                elif method == "rl_ingestTxs":
                    result = state.ingest(params)
                elif method == "rl_getTxPoolSnapshot":
                    result = state.snapshot(params)
                elif method == "rl_onBlockSelected":
                    result = state.on_block_selected(params)
                elif method == "rl_runConsensusRound":
                    result = state.run_round(params)
                else:
                    raise ValueError(f"unsupported method: {method}")
                if isinstance(result, dict):
                    result.setdefault("backend_rpc_elapsed_s", float(time.perf_counter() - started))
                body = json.dumps({"jsonrpc": "2.0", "id": req.get("id"), "result": result}, ensure_ascii=True).encode("utf-8")
                self.send_response(200)
            except Exception as exc:
                body = json.dumps(
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32000, "message": str(exc)}},
                    ensure_ascii=True,
                ).encode("utf-8")
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            print("[FISCO-BRIDGE]", fmt % args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Wrap FISCO BCOS into RL bridge RPCs.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28545)
    parser.add_argument("--chain_id", type=str, default="fisco_bcos")
    parser.add_argument("--group_id", type=str, default="group0")
    parser.add_argument("--fisco_rpc_endpoint", type=str, default="")
    parser.add_argument("--fisco_rpc_timeout_s", type=float, default=5.0)
    parser.add_argument("--submit_mode", type=str, default="observe_only", choices=["observe_only", "contract_submit"])
    parser.add_argument("--receipt_poll_attempts", type=int, default=4)
    parser.add_argument("--receipt_poll_interval_s", type=float, default=0.25)
    parser.add_argument("--signer_hook_endpoint", type=str, default="")
    parser.add_argument("--signer_hook_timeout_s", type=float, default=5.0)
    parser.add_argument("--vrf_seed_mode", type=str, default="prev_leader_hash")
    parser.add_argument("--committee_agent_endpoints", type=str, default="")
    parser.add_argument("--committee_agent_timeout_s", type=float, default=1.5)
    parser.add_argument("--committee_agent_fallback_to_sim", type=int, default=0)
    parser.add_argument("--disable_vrf", type=int, default=0)
    args = parser.parse_args()

    state = FiscoBcosBridgeState(
        chain_id=str(args.chain_id),
        group_id=str(args.group_id),
        fisco_rpc_endpoint=str(args.fisco_rpc_endpoint),
        timeout_s=float(args.fisco_rpc_timeout_s),
        submit_mode=str(args.submit_mode),
        receipt_poll_attempts=int(args.receipt_poll_attempts),
        receipt_poll_interval_s=float(args.receipt_poll_interval_s),
        signer_hook_endpoint=str(args.signer_hook_endpoint),
        signer_hook_timeout_s=float(args.signer_hook_timeout_s),
        vrf_seed_mode=str(args.vrf_seed_mode),
        committee_agent_endpoints=str(args.committee_agent_endpoints),
        committee_agent_timeout_s=float(args.committee_agent_timeout_s),
        committee_agent_fallback_to_sim=bool(int(args.committee_agent_fallback_to_sim)),
        disable_vrf=bool(int(args.disable_vrf)),
    )
    server = ThreadingHTTPServer((str(args.host), int(args.port)), make_handler(state))
    print(
        f"[FISCO-BRIDGE] listening on http://{args.host}:{args.port}/ "
        f"chain_id={args.chain_id} group_id={args.group_id}"
    )
    if str(args.fisco_rpc_endpoint).strip():
        print(f"[FISCO-BRIDGE] upstream FISCO RPC: {args.fisco_rpc_endpoint}")
    else:
        print("[FISCO-BRIDGE] upstream FISCO RPC not configured; running in observe-offline mode.")
    print(f"[FISCO-BRIDGE] submit_mode={state.submit_mode} signer_hook={state.signer_hook_endpoint or 'none'}")
    print(
        "[FISCO-BRIDGE] dynamic_bft_agents="
        f"{len(state.committee_agent_specs)} timeout_s={state.committee_agent_timeout_s} "
        f"fallback_to_sim={int(state.committee_agent_fallback_to_sim)}"
    )
    print("[FISCO-BRIDGE] Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[FISCO-BRIDGE] stopped.")


if __name__ == "__main__":
    main()

