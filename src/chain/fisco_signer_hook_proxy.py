# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Mapping


def _read_request(handler: BaseHTTPRequestHandler) -> Dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    raw = handler.rfile.read(length).decode("utf-8") if length > 0 else "{}"
    data = json.loads(raw)
    if isinstance(data, Mapping):
        return dict(data)
    return {"raw": data}


def _parse_signer_stdout(text: str) -> Dict[str, Any]:
    text = str(text or "").strip()
    if not text:
        return {"signed_transaction_data": "", "warning": "empty_signer_stdout"}
    try:
        parsed = json.loads(text)
    except Exception:
        return {"signed_transaction_data": text, "warning": ""}
    if not isinstance(parsed, Mapping):
        return {"signed_transaction_data": "", "warning": "signer_stdout_not_mapping"}
    signed = str(
        parsed.get("signed_transaction_data")
        or parsed.get("signed_tx")
        or parsed.get("fisco_signed_transaction")
        or ""
    ).strip()
    response = {
        "signed_transaction_data": signed,
        "warning": str(parsed.get("warning", "")),
        "meta": dict(parsed.get("meta", {})) if isinstance(parsed.get("meta", {}), Mapping) else {},
    }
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
        if key in parsed:
            response[key] = parsed[key]
    return response


def make_handler(*, static_signed_tx: str, signer_command: str, command_timeout_s: float):
    static_signed_tx = str(static_signed_tx or "").strip()
    signer_command = str(signer_command or "").strip()
    command_timeout_s = float(max(0.1, command_timeout_s))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "ok": True,
                    "service": "fisco-signer-hook-proxy",
                    "static_signed_tx_configured": int(bool(static_signed_tx)),
                    "signer_command_configured": int(bool(signer_command)),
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
                payload = _read_request(self)
                if int(payload.get("health_check", 0) or 0):
                    response = {
                        "signed_transaction_data": "",
                        "warning": "health_check_only",
                        "meta": {
                            "static_signed_tx_configured": int(bool(static_signed_tx)),
                            "signer_command_configured": int(bool(signer_command)),
                        },
                    }
                elif static_signed_tx:
                    response = {"signed_transaction_data": static_signed_tx, "warning": ""}
                elif signer_command:
                    proc = subprocess.run(
                        signer_command,
                        input=json.dumps(payload, ensure_ascii=True),
                        capture_output=True,
                        text=True,
                        shell=True,
                        timeout=command_timeout_s,
                    )
                    response = _parse_signer_stdout(proc.stdout)
                    if proc.returncode != 0:
                        stderr = str(proc.stderr or "").strip()
                        response["warning"] = f"signer_command_exit_{proc.returncode}: {stderr}"
                else:
                    response = {
                        "signed_transaction_data": "",
                        "warning": "no_static_signed_tx_or_signer_command_configured",
                    }
                body = json.dumps(response, ensure_ascii=True).encode("utf-8")
                self.send_response(200)
            except Exception as exc:
                body = json.dumps(
                    {
                        "signed_transaction_data": "",
                        "warning": f"{type(exc).__name__}: {exc}",
                    },
                    ensure_ascii=True,
                ).encode("utf-8")
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            print("[SIGNER-HOOK]", fmt % args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="HTTP signer-hook proxy for FISCO contract-submit mode.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28546)
    parser.add_argument("--static_signed_tx", type=str, default="")
    parser.add_argument("--signer_command", type=str, default="")
    parser.add_argument("--command_timeout_s", type=float, default=10.0)
    args = parser.parse_args()

    server = ThreadingHTTPServer(
        (str(args.host), int(args.port)),
        make_handler(
            static_signed_tx=str(args.static_signed_tx),
            signer_command=str(args.signer_command),
            command_timeout_s=float(args.command_timeout_s),
        ),
    )
    print(f"[SIGNER-HOOK] listening on http://{args.host}:{int(args.port)}/")
    if str(args.static_signed_tx).strip():
        print("[SIGNER-HOOK] using static signed transaction data")
    elif str(args.signer_command).strip():
        print(f"[SIGNER-HOOK] signer command: {args.signer_command}")
    else:
        print("[SIGNER-HOOK] no signer configured; POST will return a warning")
    print("[SIGNER-HOOK] Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

