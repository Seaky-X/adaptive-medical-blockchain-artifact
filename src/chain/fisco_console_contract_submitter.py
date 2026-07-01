# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from typing import Any, Dict, Mapping


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value or "").strip()
    if not text:
        return int(default)
    try:
        if text.lower().startswith("0x"):
            return int(text, 16)
        return int(text)
    except Exception:
        return int(default)


def _read_payload() -> Dict[str, Any]:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    data = json.loads(raw)
    if isinstance(data, Mapping):
        return dict(data)
    return {"raw": data}


def _normalize_bytes32(value: Any, fallback_text: str) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"0x[0-9a-fA-F]{64}", text):
        return text
    digest = hashlib.sha256(str(fallback_text).encode("utf-8")).hexdigest()
    return "0x" + digest


def _safe_channel(value: Any) -> str:
    text = str(value or "NOR").upper()
    text = re.sub(r"[^A-Z0-9_]", "", text)
    return text or "NOR"


def _parse_console_output(stdout: str) -> Dict[str, Any]:
    tx_hashes = re.findall(r"transaction hash:\s*(0x[0-9a-fA-F]+)", stdout)
    tx_hash = tx_hashes[-1] if tx_hashes else ""
    raw_tx_hashes = re.findall(r"transaction hash:\s*([^\r\n]+)", stdout)

    status_values = re.findall(r"transaction status:\s*(0x[0-9a-fA-F]+|\d+)", stdout)
    raw_status_values = re.findall(r"transaction status:\s*([^\r\n]+)", stdout)
    receipt_statuses = [_as_int(value, default=-1) for value in status_values]
    receipt_status = receipt_statuses[-1] if receipt_statuses else -1
    all_transactions_ok = bool(receipt_statuses) and all(status == 0 for status in receipt_statuses)

    block_number = 0
    prompt_values = re.findall(r">\.\.\.\.([0-9]+|0x[0-9a-fA-F]+)\s*(?:\r?\n|$)", stdout)
    if prompt_values:
        block_number = _as_int(prompt_values[-1], default=0)

    warning = ""
    if "Compile error" in stdout:
        warning = "console_compile_error"
    elif raw_tx_hashes and not tx_hashes:
        warning = f"console_invalid_transaction_hash:{raw_tx_hashes[-1].strip()}"
    elif raw_status_values and not receipt_statuses:
        warning = f"console_non_numeric_transaction_status:{raw_status_values[-1].strip()}"
    elif "transaction status:" not in stdout:
        warning = "console_missing_transaction_status"

    return {
        "direct_submit": 1,
        "submit_attempted": 1,
        "submit_success": int(all_transactions_ok),
        "submitted_tx_hash": tx_hash,
        "receipt_status": int(receipt_status),
        "receipt_block_number": int(block_number),
        "receipt_block_hash": "",
        "submit_warning": warning,
        "meta": {
            "submitter": "fisco_console_contract_submitter",
            "submitted_tx_count": len(tx_hashes),
            "receipt_statuses": receipt_statuses,
            "raw_transaction_hashes": raw_tx_hashes[-3:],
            "raw_transaction_statuses": raw_status_values[-3:],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit RL round records through FISCO console.")
    parser.add_argument("--console_dir", type=str, default="<WSL_HOME>/fisco31/nodes/10.9.9.139/console")
    parser.add_argument("--contract_address", type=str, required=True)
    parser.add_argument("--contract_name", type=str, default="RLConsensusRecorder")
    parser.add_argument("--group_id", type=str, default="1")
    parser.add_argument("--java_home", type=str, default="<WSL_HOME>/java8")
    parser.add_argument("--use_wsl", type=int, default=1)
    parser.add_argument("--timeout_s", type=float, default=90.0)
    parser.add_argument("--record_method", type=str, default="v2", choices=["v1", "v2", "v3"])
    args = parser.parse_args()

    payload = _read_payload()
    intent = payload.get("contract_intent", {})
    if not isinstance(intent, Mapping):
        intent = {}

    round_id = _as_int(intent.get("round_id", payload.get("round_id", 0)), default=0)
    channel = _safe_channel(intent.get("channel", payload.get("channel", "NOR")))
    selected_m = _as_int(intent.get("selected_m", payload.get("selected_m", 0)), default=0)
    selected_n = _as_int(intent.get("selected_n", payload.get("selected_n", 0)), default=0)
    used_n = _as_int(intent.get("used_n", payload.get("used_n", 0)), default=0)
    payload_hash = _normalize_bytes32(
        intent.get("payload_hash", payload.get("payload_hash", "")),
        json.dumps(intent or payload, sort_keys=True, ensure_ascii=True),
    )
    tx_root = _normalize_bytes32(
        intent.get("tx_root", payload.get("tx_root", "")),
        json.dumps(payload.get("txs", []), sort_keys=True, ensure_ascii=True),
    )
    committee_root = _normalize_bytes32(
        intent.get("committee_root", payload.get("committee_root", "")),
        json.dumps(payload.get("committee", []), sort_keys=True, ensure_ascii=True),
    )
    certificate_hash = _normalize_bytes32(
        intent.get("certificate_hash", payload.get("certificate_hash", "")),
        json.dumps(intent or payload, sort_keys=True, ensure_ascii=True),
    )
    prepare_root = _normalize_bytes32(
        intent.get("prepare_root", payload.get("prepare_root", "")),
        json.dumps(intent or payload, sort_keys=True, ensure_ascii=True) + "|prepare",
    )
    commit_root = _normalize_bytes32(
        intent.get("commit_root", payload.get("commit_root", "")),
        json.dumps(intent or payload, sort_keys=True, ensure_ascii=True) + "|commit",
    )
    candidate_block_hash = _normalize_bytes32(
        intent.get("candidate_block_hash", payload.get("candidate_block_hash", "")),
        json.dumps(intent or payload, sort_keys=True, ensure_ascii=True) + "|candidate",
    )
    vrf_root = _normalize_bytes32(
        intent.get("vrf_root", payload.get("vrf_root", "")),
        json.dumps(intent or payload, sort_keys=True, ensure_ascii=True) + "|vrf",
    )
    candidate_node_count = _as_int(
        intent.get("candidate_node_count", payload.get("candidate_node_count", 0)),
        default=0,
    )
    prepare_votes = _as_int(intent.get("prepare_votes", payload.get("prepare_votes", 0)), default=0)
    commit_votes = _as_int(intent.get("commit_votes", payload.get("commit_votes", 0)), default=0)
    vrf_valid_count = _as_int(intent.get("vrf_valid_count", payload.get("vrf_valid_count", 0)), default=0)

    if str(args.record_method).lower() == "v1":
        console_cmd = (
            f"call {args.contract_name} {args.contract_address} recordRound "
            f"{payload_hash} {round_id} {channel} {selected_m} {selected_n} {used_n}\n"
            "getBlockNumber\n"
            "quit\n"
        )
    elif str(args.record_method).lower() == "v2":
        console_cmd = (
            f"call {args.contract_name} {args.contract_address} recordRoundV2 "
            f"{payload_hash} {round_id} {channel} {selected_m} {selected_n} {used_n} "
            f"{tx_root} {committee_root} {certificate_hash} {candidate_node_count}\n"
            "getBlockNumber\n"
            "quit\n"
        )
    else:
        console_cmd = (
            f"call {args.contract_name} {args.contract_address} recordRoundV2 "
            f"{payload_hash} {round_id} {channel} {selected_m} {selected_n} {used_n} "
            f"{tx_root} {committee_root} {certificate_hash} {candidate_node_count}\n"
            f"call {args.contract_name} {args.contract_address} recordAgentEvidence "
            f"{round_id} {prepare_root} {commit_root} {candidate_block_hash} {vrf_root} "
            f"{prepare_votes} {commit_votes} {vrf_valid_count}\n"
            "getBlockNumber\n"
            "quit\n"
        )
    bash_script = (
        "set -e; "
        f"export JAVA_HOME={shlex.quote(args.java_home)}; "
        f"export PATH={shlex.quote(args.java_home)}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; "
        f"cd {shlex.quote(args.console_dir)}; "
        f"printf {shlex.quote(console_cmd)} | bash start.sh {shlex.quote(str(args.group_id))}"
    )
    if int(args.use_wsl):
        cmd = ["wsl.exe", "-e", "bash", "-lc", bash_script]
    else:
        cmd = ["bash", "-lc", bash_script]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(args.timeout_s),
        )
    except subprocess.TimeoutExpired as exc:
        stdout_tail = str(exc.stdout or "")[-2000:]
        stderr_tail = str(exc.stderr or "")[-2000:]
        print(
            json.dumps(
                {
                    "direct_submit": 1,
                    "submit_attempted": 1,
                    "submit_success": 0,
                    "receipt_status": -1,
                    "receipt_block_number": 0,
                    "submitted_tx_hash": "",
                    "receipt_block_hash": "",
                    "submit_warning": f"TimeoutExpired: command timed out after {float(args.timeout_s):.1f}s",
                    "meta": {
                        "stdout_tail": stdout_tail,
                        "stderr_tail": stderr_tail,
                    },
                },
                ensure_ascii=True,
            )
        )
        return
    except Exception as exc:
        print(
            json.dumps(
                {
                    "direct_submit": 1,
                    "submit_attempted": 1,
                    "submit_success": 0,
                    "receipt_status": -1,
                    "receipt_block_number": 0,
                    "submitted_tx_hash": "",
                    "receipt_block_hash": "",
                    "submit_warning": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=True,
            )
        )
        return

    result = _parse_console_output(proc.stdout)
    if proc.returncode != 0:
        stderr = str(proc.stderr or "").strip()
        stdout_tail = str(proc.stdout or "").strip()[-800:]
        result["submit_success"] = 0
        result["submit_warning"] = f"console_exit_{proc.returncode}: {stderr or stdout_tail}"[:1200]
    if os.environ.get("FISCO_CONSOLE_SUBMITTER_DEBUG") or not int(result.get("submit_success", 0)):
        result.setdefault("meta", {})["stdout_tail"] = proc.stdout[-2000:]
        result.setdefault("meta", {})["stderr_tail"] = proc.stderr[-2000:]
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()

