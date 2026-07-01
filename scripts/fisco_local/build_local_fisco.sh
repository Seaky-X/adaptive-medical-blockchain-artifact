#!/usr/bin/env bash
set -euo pipefail

NODE_COUNT="${1:-4}"
if ! [[ "${NODE_COUNT}" =~ ^[0-9]+$ ]]; then
  echo "Usage: bash build_local_fisco.sh <node_count>"
  exit 2
fi

if (( NODE_COUNT < 4 )); then
  echo "FISCO/PBFT smoke tests should use at least 4 nodes."
  exit 2
fi

if (( NODE_COUNT > 11 )); then
  echo "This local helper is intentionally capped at 11 nodes for a 32GB workstation."
  echo "Use a server or multi-machine setup for larger real-chain experiments."
  exit 2
fi

WORKDIR="${HOME}/fisco_local_${NODE_COUNT}"
BUILD_CHAIN_URL="https://github.com/FISCO-BCOS/FISCO-BCOS/releases/download/v2.11.0/build_chain.sh"

echo "[FISCO] preparing ${NODE_COUNT}-node local chain at ${WORKDIR}"
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

if ! command -v curl >/dev/null 2>&1; then
  echo "[FISCO] installing curl/openssl/lsof/net-tools with apt"
  sudo apt update
  sudo apt install -y curl openssl lsof net-tools
fi

if [[ ! -f build_chain.sh ]]; then
  echo "[FISCO] downloading build_chain.sh"
  curl -LO "${BUILD_CHAIN_URL}"
  chmod u+x build_chain.sh
fi

if [[ -d nodes ]]; then
  ts="$(date +%Y%m%d_%H%M%S)"
  echo "[FISCO] backing up existing nodes -> nodes_${ts}.bak"
  mv nodes "nodes_${ts}.bak"
fi

echo "[FISCO] building ${NODE_COUNT} nodes"
bash build_chain.sh -l "127.0.0.1:${NODE_COUNT}" -p 30300,20200,8545 -o nodes

cat <<EOF

[FISCO] build complete.

Start:
  cd ${WORKDIR}/nodes/127.0.0.1
  bash start_all.sh

Stop:
  cd ${WORKDIR}/nodes/127.0.0.1
  bash stop_all.sh

Check:
  ps -ef | grep fisco-bcos | grep -v grep | wc -l

RPC endpoint for bridge:
  http://127.0.0.1:8545/

EOF
