#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Download the policy model (Hugging Face format) to POLICY_MODEL_DIR.
#
#   bash scripts/run_on_node.sh scripts/01_fetch_model.sh
#   POLICY_HF_ID=Qwen/Qwen3-4B bash scripts/run_on_node.sh scripts/01_fetch_model.sh
#
# Default: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (~63 GB, 14
# safetensors shards + the remote-code-free NemotronH config). Any HF causal LM
# works the same way; point POLICY_HF_ID (and later POLICY_MODEL_DIR) at it.
#
# Uses the `hf` CLI from the host (~/.local/bin/hf). Resumable: re-running
# only fetches what is missing. Gated models need `hf auth login` first.
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
require_compute_node

if [[ "${AIRGAP}" == "1" ]]; then
  # Offline: the model was copied in (scripts/airgap_pack.sh); only check it.
  [[ -f "${POLICY_MODEL_DIR}/config.json" ]] || require_online "downloads ${POLICY_HF_ID} from Hugging Face"
  echo "[01] AIRGAP=1: not downloading; checking ${POLICY_MODEL_DIR}"
else
  HF_BIN="${HF_BIN:-$(command -v hf || echo "${HOME}/.local/bin/hf")}"
  [[ -x "${HF_BIN}" ]] || { echo "ERROR: hf CLI not found (pip install -U huggingface_hub, or set HF_BIN)" >&2; exit 1; }

  # Keep the hub's own cache off the home filesystem.
  export HF_HOME="${HF_HOME:-${WORK_ROOT}/hf/cache}"
  export HF_HUB_DISABLE_TELEMETRY=1

  mkdir -p "${POLICY_MODEL_DIR}"
  echo "[01] ${POLICY_HF_ID} -> ${POLICY_MODEL_DIR}"
  step "download" "${HF_BIN}" download "${POLICY_HF_ID}" \
    --repo-type model \
    --local-dir "${POLICY_MODEL_DIR}" \
    --max-workers "${HF_MAX_WORKERS:-16}"
fi

# Sanity: every shard named in the index is present and non-empty.
python3 -I - "${POLICY_MODEL_DIR}" <<'PY'
import json, os, sys
d = sys.argv[1]
idx = os.path.join(d, "model.safetensors.index.json")
if os.path.exists(idx):
    shards = sorted(set(json.load(open(idx))["weight_map"].values()))
    missing = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
    if missing:
        sys.exit(f"[01] ERROR: missing shards: {missing}")
    print(f"[01] {len(shards)} shards present")
cfg = json.load(open(os.path.join(d, "config.json")))
print(f"[01] architectures={cfg.get('architectures')} model_type={cfg.get('model_type')}")
for k in ("num_hidden_layers", "hidden_size", "n_routed_experts", "num_experts_per_tok",
          "num_nextn_predict_layers", "max_position_embeddings", "vocab_size"):
    if k in cfg:
        print(f"[01]   {k}={cfg[k]}")
PY
echo "[01] done: ${POLICY_MODEL_DIR} ($(hsize "${POLICY_MODEL_DIR}"))"
