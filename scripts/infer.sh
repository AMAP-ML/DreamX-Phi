#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_PORT="${MASTER_PORT:-29500}"

for name in NPROC_PER_NODE NNODES; do
    value="${!name}"
    if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$name must be a positive integer" >&2
        exit 2
    fi
done
if ! [[ "$NODE_RANK" =~ ^[0-9]+$ ]] || (( NODE_RANK >= NNODES )); then
    echo "NODE_RANK must be in [0, NNODES)" >&2
    exit 2
fi

export PYTHONUNBUFFERED=1
if (( NNODES == 1 && NPROC_PER_NODE == 1 )); then
    # Avoid inheriting identity from an unrelated outer job launcher.
    exec env -u LOCAL_RANK -u RANK -u WORLD_SIZE "$PYTHON_BIN" "$SCRIPT_DIR/../infer.py" "$@"
fi

launch=(--nproc_per_node="$NPROC_PER_NODE" --max_restarts=0)
if (( NNODES == 1 )); then
    # Explicit loopback avoids automatic hostname / IPv6 resolution failures.
    launch+=(--nnodes=1 --master_addr=127.0.0.1 --master_port="$MASTER_PORT")
else
    : "${MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node address for multi-node inference}"
    launch+=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
fi
exec "$PYTHON_BIN" -m torch.distributed.run "${launch[@]}" "$SCRIPT_DIR/../infer.py" "$@"
