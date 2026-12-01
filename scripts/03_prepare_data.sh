#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Build the RL dataset DATA_TAG from the filled Lightning blend.
#
#   bash scripts/run_on_node.sh scripts/03_prepare_data.sh               # DATA_TAG=smoke
#   DATA_TAG=small bash scripts/run_on_node.sh scripts/03_prepare_data.sh
#
# configs/data/<DATA_TAG>.json says which Gym agents (environments) to take
# rows from, how many, and which filters apply (tools/prepare_rl_data.py).
# Output, written to a .partial dir and renamed so training never sees half a
# dataset:
#
#   RL_DATA_DIR/train.jsonl        rows as published (minus stale _ng_* indices)
#   RL_DATA_DIR/validation.jsonl   held out per agent, disjoint from train
#   RL_DATA_DIR/manifest.json      counts, filters, source, and the Gym
#                                  config_paths 04_train.sh loads
#
# Two passes over the 3.9 GB blend, stdlib Python only: about a minute.
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
require_compute_node

[[ -f "${RL_FILLED_JSONL}" ]] || { echo "ERROR: ${RL_FILLED_JSONL} missing (run scripts/02_fetch_data.sh)" >&2; exit 1; }
[[ -f "${RL_DATA_BLEND}" ]]   || { echo "ERROR: ${RL_DATA_BLEND} missing (configs/data/<DATA_TAG>.json)" >&2; exit 1; }

echo "[03] DATA_TAG=${DATA_TAG}"
echo "[03]   blend  : ${RL_DATA_BLEND}"
echo "[03]   source : ${RL_FILLED_JSONL}"
echo "[03]   output : ${RL_DATA_DIR}"
mkdir -p "$(dirname "${RL_DATA_DIR}")"
step "build ${DATA_TAG}" python3 -I "${PROJECT_ROOT}/tools/prepare_rl_data.py" build \
  --input "${RL_FILLED_JSONL}" --config "${RL_DATA_BLEND}" --out-dir "${RL_DATA_DIR}"
