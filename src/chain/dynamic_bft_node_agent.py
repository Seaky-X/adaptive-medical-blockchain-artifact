# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Mapping


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DynamicBftNodeState:
    def __init__(
        self,
        *,
        node_name: str,
        secret: str,
        base_delay_ms: float,
        jitter_ms: float,
        invalid_prob: float,
        failure_prob: float,
        seed: int,
    ) -> None:
        self.node_name = str(node_name or "dynamic-bft-node")
        self.secret = str(secret or f"{self.node_name}-secret")
        self.base_delay_ms = float(max(0.0, base_delay_ms))
        self.jitter_ms = float(max(0.0, jitter_ms))
        self.invalid_prob = float(min(1.0, max(0.0, invalid_prob)))
        self.failure_prob = float(min(1.0, max(0.0, failure_prob)))
        self.rng = random.Random(int(seed))
        self.request_count = 0
        self.public_key = "0x" + _sha256_hex(f"{self.secret}|public")

    def _delay_s(self, request: Mapping[str, Any]) -> float:
        node_id = str(request.get("node_id", self.node_name))
        round_id = str(request.get("round_id", 0))
        phase = str(request.get("phase", "prepare"))
        channel = str(request.get("channel", "NOR"))
        stable = int(_sha256_hex(f"{self.node_name}|{node_id}|{round_id}|{phase}|{channel}")[:12], 16)
        stable_unit = float(stable) / float(0xFFFFFFFFFFFF)
        jitter = self.rng.random()
        ms = self.base_delay_ms + self.jitter_ms * (0.65 * stable_unit + 0.35 * jitter)
        return float(max(0.0, ms) / 1000.0)

    def vote(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        self.request_count += 1
        node_id = str(request.get("node_id", self.node_name))
        phase = str(request.get("phase", "prepare"))
        round_id = int(request.get("round_id", 0) or 0)
        delay_s = self._delay_s(request)
        if delay_s > 0.0:
            time.sleep(delay_s)
        failed = self.rng.random() < self.failure_prob
        invalid = self.rng.random() < self.invalid_prob
        vote_valid = int(not failed and not invalid)
        sign_basis = "|".join(
            [
                self.secret,
                str(request.get("chain_id", "")),
                str(request.get("group_id", "")),
                str(round_id),
                str(phase),
                str(request.get("channel", "")),
                str(node_id),
                str(request.get("candidate_block_hash", "")),
                str(request.get("committee_root", "")),
            ]
        )
        signature = "0x" + _sha256_hex(sign_basis) if vote_valid else ""
        return {
            "ok": bool(not failed),
            "node_agent": self.node_name,
            "node_id": node_id,
            "round_id": int(round_id),
            "phase": phase,
            "vote_valid": int(vote_valid),
            "signature": signature,
            "agent_delay_s": float(delay_s),
            "request_count": int(self.request_count),
            "error": "simulated_failure" if failed else ("simulated_invalid_vote" if invalid else ""),
        }

    def vrf(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        self.request_count += 1
        node_id = str(request.get("node_id", self.node_name))
        round_id = int(request.get("round_id", 0) or 0)
        channel = str(request.get("channel", "NOR"))
        vrf_seed = str(request.get("vrf_seed", request.get("seed", "bootstrap-seed")))
        committee_root = str(request.get("committee_root", ""))
        delay_s = self._delay_s({**dict(request), "phase": "vrf"})
        if delay_s > 0.0:
            time.sleep(delay_s)
        failed = self.rng.random() < self.failure_prob
        invalid = self.rng.random() < self.invalid_prob
        message_hash = "0x" + _sha256_hex(
            "|".join(["vrf-message", vrf_seed, str(round_id), channel, node_id, committee_root])
        )
        proof = "0x" + _sha256_hex("|".join([self.public_key, message_hash, "proof"]))
        output = "0x" + _sha256_hex("|".join([proof, self.public_key, "output"]))
        vrf_valid = int(not failed and not invalid)
        if not vrf_valid:
            proof = "0x" + ("0" * 64)
            output = "0x" + ("f" * 64)
        return {
            "ok": bool(not failed),
            "node_agent": self.node_name,
            "node_id": node_id,
            "round_id": int(round_id),
            "channel": channel,
            "vrf_seed": vrf_seed,
            "vrf_public_key": self.public_key,
            "vrf_message_hash": message_hash,
            "vrf_proof": proof,
            "vrf_output": output,
            "vrf_valid": int(vrf_valid),
            "agent_delay_s": float(delay_s),
            "request_count": int(self.request_count),
            "error": "simulated_failure" if failed else ("simulated_invalid_vrf" if invalid else ""),
        }


def make_handler(state: DynamicBftNodeState):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "ok": True,
                    "service": "dynamic-bft-node-agent",
                    "node_agent": state.node_name,
                    "vrf_public_key": state.public_key,
                    "request_count": int(state.request_count),
                },
                ensure_ascii=True,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(request, Mapping):
                    request = {}
                if str(self.path).rstrip("/") == "/vrf":
                    response = state.vrf(request)
                else:
                    response = state.vote(request)
                body = json.dumps(response, ensure_ascii=True).encode("utf-8")
                self.send_response(200)
            except Exception as exc:
                body = json.dumps(
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                    ensure_ascii=True,
                ).encode("utf-8")
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            print("[DYN-BFT-AGENT]", fmt % args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic BFT node-agent used by the RL/FISCO bridge.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--node_name", type=str, default="")
    parser.add_argument("--secret", type=str, default="")
    parser.add_argument("--base_delay_ms", type=float, default=4.0)
    parser.add_argument("--jitter_ms", type=float, default=15.0)
    parser.add_argument("--invalid_prob", type=float, default=0.0)
    parser.add_argument("--failure_prob", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    node_name = str(args.node_name or f"agent-{int(args.port)}")
    state = DynamicBftNodeState(
        node_name=node_name,
        secret=str(args.secret or f"{node_name}-secret"),
        base_delay_ms=float(args.base_delay_ms),
        jitter_ms=float(args.jitter_ms),
        invalid_prob=float(args.invalid_prob),
        failure_prob=float(args.failure_prob),
        seed=int(args.seed),
    )
    server = ThreadingHTTPServer((str(args.host), int(args.port)), make_handler(state))
    print(
        f"[DYN-BFT-AGENT] listening on http://{args.host}:{args.port}/ "
        f"node={node_name} base_delay_ms={args.base_delay_ms} jitter_ms={args.jitter_ms}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[DYN-BFT-AGENT] stopped.")


if __name__ == "__main__":
    main()

