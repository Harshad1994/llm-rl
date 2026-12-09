#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Air-gapped side: check that the bundle from airgap_pack.sh arrived intact
# and that this cluster has what the jobs need, before the first training job.
#
#   bash scripts/run_on_node.sh scripts/airgap_check.sh              # checksums + node checks
#   QUICK=1 bash scripts/run_on_node.sh scripts/airgap_check.sh      # sizes instead of checksums
#   GPUS=8 bash scripts/run_on_node.sh scripts/airgap_check.sh       # also look at the GPUs/driver
#
# Checks, each reported OK / FAIL / WARN:
#   1. every file of the bundle is under WORK_ROOT with its size and SHA-256
#   2. env.sh resolves to those files (image with baked Gym venvs, model, blend,
#      DATA_TAG subsets), and AIRGAP=1 is set
#   3. Slurm partition, pyxis (srun --container-image), enroot, SCRATCH_ROOT
#   4. with GPUS>0: GPUs visible, driver version (the image is CUDA 13 and was
#      tested with driver 580)
# Exit status 1 if anything FAILed.
# ---------------------------------------------------------------------------
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
require_compute_node

BUNDLE_DIR="${BUNDLE_DIR:-${RL_ROOT}/airgap-bundle}"
fails=0 warns=0
ok()   { echo "  OK    $*"; }
fail() { echo "  FAIL  $*"; fails=$(( fails + 1 )); }
warn() { echo "  WARN  $*"; warns=$(( warns + 1 )); }

echo "[check] WORK_ROOT=${WORK_ROOT}  bundle=${BUNDLE_DIR}  ($(hostname -s))"

# --- 1. Files ----------------------------------------------------------------------
echo "1. bundle files"
if [[ ! -f "${BUNDLE_DIR}/SHA256SUMS" || ! -f "${BUNDLE_DIR}/SIZES" ]]; then
  fail "${BUNDLE_DIR}/SHA256SUMS or SIZES missing: was the bundle copied under this WORK_ROOT?"
else
  [[ -f "${BUNDLE_DIR}/bundle_info.txt" ]] && sed -n '1,4p' "${BUNDLE_DIR}/bundle_info.txt" | sed 's/^/        /'
  cd "${WORK_ROOT}"
  bad_size="$(while read -r size path; do
      [[ -f "${path}" ]] || { echo "missing ${path}"; continue; }
      [[ "$(stat -c %s "${path}")" == "${size}" ]] || echo "size ${path}"
    done < "${BUNDLE_DIR}/SIZES")"
  n="$(wc -l < "${BUNDLE_DIR}/SIZES")"
  if [[ -n "${bad_size}" ]]; then
    fail "$(echo "${bad_size}" | wc -l) of ${n} files missing or with the wrong size:"; echo "${bad_size}" | head -20 | sed 's/^/        /'
  else
    ok "${n} files present, sizes match ($(numfmt --to=iec --suffix=B "$(awk '{ s += $1 } END { printf "%.0f", s }' "${BUNDLE_DIR}/SIZES")"))"
  fi
  if [[ "${QUICK:-0}" == "1" ]]; then
    warn "QUICK=1: checksums not verified"
  elif [[ -z "${bad_size}" ]]; then
    t0=${SECONDS}
    # One sha256sum per file, in parallel (paths have no whitespace: airgap_pack.sh refuses them).
    bad_sum="$(xargs -P "${CHECK_JOBS:-16}" -L 1 sh -c 'printf "%s  %s\n" "$0" "$1" | sha256sum -c --quiet - 2>/dev/null || echo "$1"' \
               < "${BUNDLE_DIR}/SHA256SUMS")"
    if [[ -n "${bad_sum}" ]]; then
      fail "checksum mismatch:"; echo "${bad_sum}" | head -20 | sed 's/^/        /'
    else
      ok "all SHA-256 checksums match ($(( SECONDS - t0 )) s)"
    fi
  fi
fi

# --- 2. What env.sh points at --------------------------------------------------------
echo "2. env.sh -> files"
if [[ "${AIRGAP}" == "1" ]]; then ok "AIRGAP=1"; else warn "AIRGAP is not 1: set it in env.local.sh, or jobs will try the internet (and wait out timeouts)"; fi
[[ -f "${ENV_LOCAL}" ]] && ok "site file ${ENV_LOCAL}" || warn "no ${ENV_LOCAL} (cp env.local.example.sh env.local.sh)"
if [[ -f "${CONTAINER_SQSH}" && "${CONTAINER_SQSH}" == "${NEMO_RL_BAKED_SQSH}" ]]; then
  ok "image ${CONTAINER_SQSH} (baked Gym venvs)"
else
  fail "image: CONTAINER_SQSH=${CONTAINER_SQSH} is not the baked ${NEMO_RL_BAKED_SQSH}, or is missing"
fi
if [[ -f "${POLICY_MODEL_DIR}/config.json" ]]; then
  missing="$(python3 -I - "${POLICY_MODEL_DIR}" <<'PY'
import json, os, sys
d = sys.argv[1]
idx = os.path.join(d, "model.safetensors.index.json")
need = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else []
need += [f for f in ("tokenizer_config.json",) if not os.path.exists(os.path.join(d, f))]
print(" ".join(f for f in need if not os.path.isfile(os.path.join(d, f))))
PY
)"
  [[ -z "${missing}" ]] && ok "model ${POLICY_MODEL_DIR}" || fail "model ${POLICY_MODEL_DIR} lacks: ${missing}"
else
  fail "model: ${POLICY_MODEL_DIR}/config.json missing"
fi
[[ -f "${RL_FILLED_JSONL}" ]] && ok "RL blend ${RL_FILLED_JSONL}" || warn "RL blend ${RL_FILLED_JSONL} missing (only needed to build new DATA_TAGs)"
tags=""
for m in "${RL_ROOT}"/data/*/manifest.json; do
  [[ -f "${m}" ]] || continue
  d="$(dirname "${m}")"
  if [[ -f "${d}/train.jsonl" && -f "${d}/validation.jsonl" ]]; then tags+=" $(basename "${d}")"; else fail "DATA_TAG $(basename "${d}"): train/validation.jsonl missing"; fi
done
[[ -n "${tags}" ]] && ok "DATA_TAGs:${tags}" || warn "no DATA_TAG subsets yet (DATA_TAG=... bash scripts/run_on_node.sh scripts/03_prepare_data.sh)"

# --- 3. This cluster ------------------------------------------------------------------
echo "3. cluster"
if ! slurm_err="$(sinfo -h -o %P 2>&1 >/dev/null)" || [[ -n "${slurm_err}" ]]; then
  fail "Slurm commands fail here (sinfo: ${slurm_err:-no output}); is SLURM_CONF / the slurm module set?"
fi
if [[ -z "${SLURM_PARTITION}" ]]; then
  ok "partition: cluster default"
elif sinfo -h -p "${SLURM_PARTITION}" -o '%P' 2>/dev/null | grep -q .; then
  ok "partition ${SLURM_PARTITION}: $(sinfo -h -p "${SLURM_PARTITION}" -o '%D nodes, %G' | head -1)"
else
  fail "partition '${SLURM_PARTITION}' not found (sinfo -s lists them; set SLURM_PARTITION/SLURM_REQ in env.local.sh)"
fi
srun --help 2>/dev/null | grep -q -- '--container-image' && ok "pyxis (srun --container-image)" || fail "srun has no --container-image: pyxis is not installed"
command -v enroot >/dev/null && ok "enroot $(enroot version 2>/dev/null)" || fail "enroot not found on $(hostname -s)"
if mkdir -p "${SCRATCH_ROOT}" 2>/dev/null && [[ -w "${SCRATCH_ROOT}" ]]; then
  ok "SCRATCH_ROOT ${SCRATCH_ROOT} ($(df -h --output=avail "${SCRATCH_ROOT}" | tail -1 | tr -d ' ') free)"
else
  fail "SCRATCH_ROOT ${SCRATCH_ROOT} not writable on $(hostname -s) (node-local disk; set it in env.local.sh)"
fi
if [[ -n "${NODELIST}" ]]; then
  scontrol show hostnames "${NODELIST}" >/dev/null 2>&1 && ok "NODELIST ${NODELIST}" || fail "NODELIST '${NODELIST}' does not parse"
fi

# --- 4. GPUs (only when the step was given some) -------------------------------------
if [[ "${GPUS:-0}" -gt 0 ]] 2>/dev/null; then
  echo "4. GPUs"
  if gpus="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)" && [[ -n "${gpus}" ]]; then
    ok "$(echo "${gpus}" | wc -l) x $(echo "${gpus}" | head -1)"
    drv="$(echo "${gpus}" | head -1 | awk -F', ' '{ print $3 }')"
    (( ${drv%%.*} >= 580 )) || warn "driver ${drv}: the image (CUDA 13) was tested with 580; older drivers rely on CUDA forward compatibility"
  else
    fail "nvidia-smi shows no GPUs"
  fi
fi

echo
if (( fails > 0 )); then echo "[check] ${fails} FAIL, ${warns} WARN"; exit 1; fi
echo "[check] all OK (${warns} WARN). Next: DATA_TAG=... bash scripts/04_train.sh"
