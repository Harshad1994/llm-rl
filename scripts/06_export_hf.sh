#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Export a GRPO checkpoint (Megatron) to a Hugging Face model directory.
#
#   RUN_NAME=lightning35-grpo-small bash scripts/run_on_node.sh scripts/06_export_hf.sh          # latest step
#   RUN_NAME=... STEP=20 MEM=320G bash scripts/run_on_node.sh scripts/06_export_hf.sh
#
# NeMo-RL's own converter (examples/converters/convert_megatron_to_hf.py) on
# CPU, in the training image, with the Megatron worker's venv. It takes the
# architecture and tokenizer from the checkpoint's config.yaml (the model the
# run started from), so config, tokenizer and chat template match the input
# model. Output: $RL_ROOT/hf-exports/<RUN_NAME>/step_<N>/ (+ export_info.json).
# A 30B model needs ~250 GB of host memory: ask for MEM=320G.
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
source "${PROJECT_ROOT}/scripts/container.sh"
require_compute_node

if [[ -z "${STEP:-}" ]]; then
  STEP="$(ls -1d "${CKPT_DIR}"/step_* 2>/dev/null | sed 's/.*step_//' | sort -n | tail -1)"
  [[ -n "${STEP}" ]] || { echo "ERROR: no checkpoints in ${CKPT_DIR}" >&2; exit 1; }
fi
SRC="${CKPT_DIR}/step_${STEP}"
[[ -f "${SRC}/config.yaml" ]] || { echo "ERROR: ${SRC}/config.yaml missing" >&2; exit 1; }
# Megatron weights: policy/weights/iter_XXXXXXX (or the directory itself).
WEIGHTS="$(ls -1d "${SRC}"/policy/weights/iter_* 2>/dev/null | sort | tail -1)"
WEIGHTS="${WEIGHTS:-${SRC}/policy/weights}"
OUT="${HF_EXPORT_DIR:-${RL_ROOT}/hf-exports/${RUN_NAME}/step_${STEP}}"
if [[ -f "${OUT}/config.json" && "${FORCE:-0}" != "1" ]]; then
  echo "[06] ${OUT} exists. FORCE=1 to redo."; exit 0
fi
mkdir -p "$(dirname "${OUT}")"
rm -rf "${OUT}.partial"

echo "[06] ${WEIGHTS}"
echo "[06]   -> ${OUT}"
step "convert" in_container "
set -euo pipefail
cd ${NRL_CODE_ROOT}
PY=\$(ls -1d /opt/ray_venvs/*megatron_policy_worker*/bin/python 2>/dev/null | head -1)
[[ -x \"\${PY}\" ]] || { echo 'Megatron worker venv not found under /opt/ray_venvs' >&2; ls /opt/ray_venvs >&2; exit 1; }
PYTHONPATH=${NRL_CODE_ROOT} \"\${PY}\" examples/converters/convert_megatron_to_hf.py \
  --config ${SRC}/config.yaml \
  --megatron-ckpt-path ${WEIGHTS} \
  --hf-ckpt-path ${OUT}.partial
"
mv "${OUT}.partial" "${OUT}"
python3 -I - "${OUT}/export_info.json" "${SRC}" "${WEIGHTS}" <<'PY'
import json, sys, time
json.dump({"source_checkpoint": sys.argv[2], "megatron_weights": sys.argv[3],
           "exported": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(sys.argv[1], "w"), indent=2)
PY
echo "[06] done: ${OUT} ($(hsize "${OUT}"))"
