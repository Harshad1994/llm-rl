#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# nemo-rl image + prebuilt NeMo Gym server venvs -> NEMO_RL_BAKED_SQSH.
#
#   bash scripts/run_on_node.sh scripts/00b_bake_gym_venvs.sh
#   GYM_BAKE=all FORCE=1 bash scripts/run_on_node.sh scripts/00b_bake_gym_venvs.sh   # + judge/sandbox envs
#
# Every Gym environment (code_gen, mcqa, ...) runs in its own uv venv. The
# release image ships none of them (its NEMO_GYM_PREFETCH_CONFIGS build arg
# is empty), so without this every job spends minutes building them from
# PyPI/GitHub on every node. This does once what NeMo-RL's Dockerfile does
# when NEMO_GYM_PREFETCH_CONFIGS is set -- same command, same uv settings --
# for every self-contained environment this project can select
# (tools/prepare_rl_data.py AGENTS with no judge/sandbox needs), then
# re-squashes the container. An environment added later that is not baked
# still works: its venv is built at job start.
#
#   1. enroot create the base image on node-local disk (writable copy)
#   2. examples/nemo_gym/prefetch_venvs.py <generated config>  (CPU, ~10-20 min)
#   3. enroot export -> .sqsh on node-local disk -> copy to the PFS
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
require_compute_node

if [[ -f "${NEMO_RL_BAKED_SQSH}" && "${FORCE:-0}" != "1" ]]; then
  echo "[00b] ${NEMO_RL_BAKED_SQSH} exists ($(hsize "${NEMO_RL_BAKED_SQSH}")). FORCE=1 to rebuild."
  exit 0
fi
require_online "builds the Gym venvs from PyPI/GitHub"
[[ -f "${NEMO_RL_SQSH}" ]] || { echo "ERROR: ${NEMO_RL_SQSH} missing (scripts/00_build_containers.sh)" >&2; exit 1; }

WORK="${SCRATCH_ROOT}/gym-bake"
mkdir -p "${WORK}" "${ENROOT_TEMP_PATH}"
export TMPDIR="${ENROOT_TEMP_PATH}"

# --- The config prefetch_venvs.py reads: env.nemo_gym.config_paths only. -------
# GYM_BAKE=local (default): every self-contained environment; GYM_BAKE=all: also
# the judge/sandbox ones, so a cluster that cannot build venvs (AIRGAP) has them
# ready once their judge models are served there.
GYM_BAKE="${GYM_BAKE:-local}"
[[ "${GYM_BAKE}" == local || "${GYM_BAKE}" == all ]] || { echo "ERROR: GYM_BAKE must be local or all" >&2; exit 1; }
python3 -I - "${WORK}/prefetch_config.yaml" "${PROJECT_ROOT}/tools" "${GYM_BAKE}" <<'PY'
import sys
sys.path.insert(0, sys.argv[2])
from prepare_rl_data import AGENTS, POLICY_MODEL_CONFIG
paths = [POLICY_MODEL_CONFIG]
for a in AGENTS.values():
    if (sys.argv[3] == "all" or not a["needs"]) and a["config"] not in paths:
        paths.append(a["config"])
with open(sys.argv[1], "w") as f:
    f.write("env:\n  nemo_gym:\n    config_paths:\n")
    for p in paths:
        f.write(f"      - {p}\n")
print(f"[00b] {len(paths)} Gym configs to prefetch")
PY
cat "${WORK}/prefetch_config.yaml"

# --- 1. writable copy of the base image ------------------------------------------
NAME="nemo-rl-gym-bake-${SLURM_JOB_ID:-$$}"
enroot remove --force "${NAME}" >/dev/null 2>&1 || true
step "enroot create" enroot create --name "${NAME}" "${NEMO_RL_SQSH}"
cleanup() { enroot remove --force "${NAME}" >/dev/null 2>&1 || true; }
trap cleanup EXIT

# --- 2. build the venvs (the Dockerfile's NEMO_GYM_PREFETCH_CONFIGS step) ---------
# Gym pins vllm; the Dockerfile overrides it with vLLM's prebuilt CUDA wheel so
# Gym venvs share NeMo-RL's torch/CUDA stack. Same here.
GYM_CUDA="${NEMO_GYM_CUDA:-cu130}"
GYM_VLLM="${NEMO_GYM_VLLM_VERSION:-0.25.1}"
step "prefetch Gym venvs" enroot start --root --rw \
  --rc "${PROJECT_ROOT}/scripts/quiet.rc" \
  -m "${WORK}:${WORK}:none:x-create=dir,bind,rw" \
  -m "/dev/shm:/dev/shm:none:bind" \
  -e "WORK=${WORK}" -e "GYM_CUDA=${GYM_CUDA}" -e "GYM_VLLM=${GYM_VLLM}" \
  -e "RAY_USAGE_STATS_ENABLED=0" -e "DO_NOT_TRACK=1" -e "PYTHONUNBUFFERED=1" \
  -- "${NAME}" bash -c '
set -euxo pipefail
cd /opt/nemo-rl
echo "NEMO_GYM_VENV_DIR=${NEMO_GYM_VENV_DIR:-unset} NEMO_RL_VENV_DIR=${NEMO_RL_VENV_DIR:-unset}"
override="${WORK}/gym-vllm-override.txt"
printf "vllm @ https://github.com/vllm-project/vllm/releases/download/v%s/vllm-%s-cp38-abi3-manylinux_2_28_x86_64.whl\n" "${GYM_VLLM}" "${GYM_VLLM}" > "${override}"
UV_TORCH_BACKEND="${GYM_CUDA}" UV_OVERRIDE="${override}" UV_LINK_MODE=symlink \
  uv run python examples/nemo_gym/prefetch_venvs.py "${WORK}/prefetch_config.yaml" 2>&1 | tee "${WORK}/prefetch.log"
# prefetch_venvs.py exits non-zero (pipefail stops us) when any config failed.
ray stop --force >/dev/null 2>&1 || true
rm -rf /tmp/ray
ls -la "${NEMO_GYM_VENV_DIR:-/opt/gym_venvs}" | head -50
du -sh "${NEMO_GYM_VENV_DIR:-/opt/gym_venvs}" 2>/dev/null || true
'

# --- 3. re-squash and publish -----------------------------------------------------
LOCAL_SQSH="${SCRATCH_ROOT}/images/$(basename "${NEMO_RL_BAKED_SQSH}")"
mkdir -p "$(dirname "${LOCAL_SQSH}")"
rm -f "${LOCAL_SQSH}"
step "enroot export" enroot export --output "${LOCAL_SQSH}" "${NAME}"
step "copy to PFS" cp "${LOCAL_SQSH}" "${NEMO_RL_BAKED_SQSH}.partial"
mv "${NEMO_RL_BAKED_SQSH}.partial" "${NEMO_RL_BAKED_SQSH}"
rm -f "${LOCAL_SQSH}"
{
  echo "base=${NEMO_RL_SQSH}"
  echo "baked=$(date -Is)"
  echo "gym_bake=${GYM_BAKE}"
  echo "gym_configs=$(grep -c '^      - ' "${WORK}/prefetch_config.yaml")"
} > "${NEMO_RL_BAKED_SQSH}.info"
echo "[00b] done: ${NEMO_RL_BAKED_SQSH} ($(hsize "${NEMO_RL_BAKED_SQSH}"))"
