#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Download the Lightning RLVR blend and restore its placeholder rows.
#
#   bash scripts/run_on_node.sh scripts/02_fetch_data.sh
#
# 1. `hf download nvidia/Nemotron-RL-Lightning-Training-Blend` -> RL_RAW_DIR
#    (rlvr.jsonl 3.9 GB, fill_placeholders.py, README.md)
# 2. fill_placeholders.py (shipped with the blend) pulls DAPO-Math-17k and
#    Skywork-OR1-RL-Data from the hub and restores the masked math rows
#    -> RL_FILLED_JSONL (= RL_RAW_DIR/filled/rlvr.jsonl)
#
# Both steps are skipped when their output exists (FORCE=1 redoes them).
# The downloaded script is run isolated (python -I, its own uv env), from a
# path argument, never from inside the download directory.
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
require_compute_node

HF_BIN="${HF_BIN:-$(command -v hf || echo "${HOME}/.local/bin/hf")}"
UV_BIN="${UV_BIN:-$(command -v uv || echo "${HOME}/.local/bin/uv")}"
export HF_HOME="${HF_HOME:-${WORK_ROOT}/hf/cache}"
export HF_HUB_DISABLE_TELEMETRY=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH_ROOT}/uv-cache}"
# PyPI from the compute nodes is occasionally slow; uv's 30 s default timed out once.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"

RAW_JSONL="${RL_RAW_DIR}/rlvr.jsonl"

# --- 1. Download ------------------------------------------------------------
if [[ -f "${RAW_JSONL}" && "${FORCE:-0}" != "1" ]]; then
  echo "[02] ${RAW_JSONL} present ($(hsize "${RAW_JSONL}")), skipping download"
elif [[ -f "${RL_FILLED_JSONL}" && "${FORCE:-0}" != "1" ]]; then
  # Only the filled blend is needed (e.g. copied to an air-gapped cluster).
  echo "[02] ${RL_FILLED_JSONL} present, raw blend not needed: skipping download"
else
  require_online "downloads ${RL_BLEND_HF_ID} from Hugging Face"
  mkdir -p "${RL_RAW_DIR}"
  step "download ${RL_BLEND_HF_ID}" "${HF_BIN}" download "${RL_BLEND_HF_ID}" \
    --repo-type dataset --local-dir "${RL_RAW_DIR}"
fi

# --- 2. Fill placeholders ---------------------------------------------------
if [[ -f "${RL_FILLED_JSONL}" && "${FORCE:-0}" != "1" ]]; then
  echo "[02] ${RL_FILLED_JSONL} present, skipping placeholder fill"
else
  require_online "fill_placeholders.py pulls DAPO-Math-17k / Skywork-OR1 from Hugging Face"
  out_dir="$(dirname "${RL_FILLED_JSONL}")"
  tmp_dir="${out_dir}.partial"
  rm -rf "${tmp_dir}"; mkdir -p "${tmp_dir}"
  # The script globs *.jsonl in --input-dir; give it a directory holding only
  # the blend (a symlink), not the download dir with its .cache/.
  in_dir="$(mktemp -d "${SCRATCH_ROOT}/rl-fill-in.XXXXXX")"
  ln -s "${RAW_JSONL}" "${in_dir}/rlvr.jsonl"
  step "fill placeholders" "${UV_BIN}" run --no-project --python 3.12 --with 'datasets>=2.19.0' \
    python -I "${RL_RAW_DIR}/fill_placeholders.py" --input-dir "${in_dir}" --output-dir "${tmp_dir}"
  rm -rf "${in_dir}"
  rm -rf "${out_dir}"; mv "${tmp_dir}" "${out_dir}"
fi

# --- 3. What is in it -------------------------------------------------------
# Rows per Gym agent: what configs/data/*.json can select from.
python3 -I "${PROJECT_ROOT}/tools/prepare_rl_data.py" stats \
  --input "${RL_FILLED_JSONL}" --output "${RL_RAW_DIR}/filled/agent_stats.json"
echo "[02] done: ${RL_FILLED_JSONL} ($(hsize "${RL_FILLED_JSONL}"))"
