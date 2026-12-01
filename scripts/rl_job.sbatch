#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Batch script for scripts/04_train.sh -- do not sbatch it directly.
#
# Runs inside the allocation (1..N nodes): checks every node, then hands over
# to NeMo-RL's own Ray launcher (scripts/ray.sub, vendored from v0.8.0), which
# starts a Ray head + workers in pyxis containers and runs COMMAND (the GRPO
# driver) on the head. Everything it needs arrives through the environment
# 04_train.sh exported (sbatch --export=ALL): CONTAINER, MOUNTS, COMMAND,
# SETUP_COMMAND, BASE_LOG_DIR, GPUS_PER_NODE, EXTRA_SRUN_ARGS, caches.
#
# Running ray.sub with `bash` inside the allocation is what `sbatch ray.sub`
# does; its #SBATCH lines are simply not used (04 passes the real ones).
# ---------------------------------------------------------------------------
set -euo pipefail

: "${PROJECT_ROOT:?PROJECT_ROOT not set: submit through scripts/04_train.sh}"
: "${CONTAINER:?CONTAINER not set: submit through scripts/04_train.sh}"

echo "[job] ${SLURM_JOB_ID} on ${SLURM_JOB_NUM_NODES} node(s): ${SLURM_JOB_NODELIST}"
echo "[job] image ${CONTAINER}"

on_each_node() { srun --ntasks-per-node=1 --ntasks="${SLURM_JOB_NUM_NODES}" --overlap "$@"; }

# --- 1. Node-local scratch for compile caches must exist before pyxis mounts it.
on_each_node mkdir -p "${NODE_CACHE_DIR}/vllm" "${NODE_CACHE_DIR}/triton" "${NODE_CACHE_DIR}/inductor"

# --- 2. Every node shows GPUS_PER_NODE GPUs to this job. ------------------------
short="$(on_each_node --gres="gpu:${GPUS_PER_NODE}" bash -c \
  'n=$(nvidia-smi -L 2>/dev/null | wc -l); (( n < '"${GPUS_PER_NODE}"' )) && echo "$(hostname -s) sees ${n} GPU(s)"; true')"
if [[ -n "${short}" ]]; then
  echo "ERROR: expected ${GPUS_PER_NODE} GPUs per node:" >&2; echo "${short}" >&2; exit 3
fi

# --- 3. ...and none of them is busy outside Slurm (a stray vLLM server leaves a
#        node "idle" in sinfo and makes a 30B job die of OOM minutes in). -------
if [[ "${IGNORE_BUSY_GPUS:-0}" != "1" ]]; then
  busy="$(on_each_node --gres="gpu:${GPUS_PER_NODE}" bash -c '
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
      awk -F", *" -v h="$(hostname -s)" "\$2 > 4096 { printf \"%s gpu%s %s MiB\n\", h, \$1, \$2 }"')"
  if [[ -n "${busy}" ]]; then
    echo "ERROR: GPU memory already in use outside this job:" >&2; echo "${busy}" >&2
    echo "Free them, or resubmit with IGNORE_BUSY_GPUS=1." >&2; exit 3
  fi
fi

# --- 4. Ray cluster + driver. ---------------------------------------------------
exec bash "${PROJECT_ROOT}/scripts/ray.sub"
