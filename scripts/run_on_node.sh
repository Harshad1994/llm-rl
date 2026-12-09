#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Run one of this project's scripts on a compute node instead of the login
# node.
#
#   bash scripts/run_on_node.sh scripts/00_build_containers.sh
#   GPUS=8 bash scripts/run_on_node.sh scripts/99_validate.sh
#   BATCH=1 bash scripts/run_on_node.sh scripts/02_fetch_data.sh     # detached
#
# Knobs (environment):
#   GPUS     GPUs to request (default 0: CPU-only steps)
#   CPUS     CPUs to request (default 32)
#   MEM      host memory (default 128G). Without --mem this cluster hands a
#            job the whole node's memory, so CPU steps always ask for some.
#   TIME     wall time (default 04:00:00)
#   BATCH=1  submit with sbatch and return; log in $RL_ROOT/logs/slurm/
#   NODELIST pin a node (e.g. NODELIST=exp-blr-dgxh200-02); default from env.sh
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"

[[ $# -ge 1 ]] || { sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 1; }
SCRIPT="$1"; shift
[[ "${SCRIPT}" == /* ]] || SCRIPT="${PROJECT_ROOT}/${SCRIPT}"
[[ -f "${SCRIPT}" ]] || { echo "ERROR: ${SCRIPT} not found" >&2; exit 1; }

GPUS="${GPUS:-0}"
CPUS="${CPUS:-32}"
MEM="${MEM:-128G}"
TIME="${TIME:-04:00:00}"
NAME="rl-$(basename "${SCRIPT}" | sed 's/\.[a-z]*$//')"

mapfile -t args < <(slurm_site_args)
args+=(-N1 -n1 -c "${CPUS}" --mem="${MEM}" --time="${TIME}" --job-name="${NAME}")
if (( GPUS > 0 )); then args+=(--gres="gpu:${GPUS}"); fi
if [[ -n "${NODELIST:-}" ]]; then
  # One-node steps: if NODELIST names several nodes (for multi-node training),
  # use the first.
  mapfile -t listed < <(scontrol show hostnames "${NODELIST}")
  (( ${#listed[@]} > 1 )) && echo "[run_on_node] NODELIST has ${#listed[@]} nodes; this one-node step goes to ${listed[0]}" >&2
  args+=(-w "${listed[0]}")
fi

cd "${PROJECT_ROOT}"
if [[ "${BATCH:-0}" == "1" ]]; then
  mkdir -p "${RL_ROOT}/logs/slurm"
  # --export=ALL carries every override set on this command line into the job.
  sbatch "${args[@]}" --export=ALL --output="${RL_ROOT}/logs/slurm/%x_%j.out" \
    --wrap="bash $(printf '%q ' "${SCRIPT}" "$@")"
  echo "log: ${RL_ROOT}/logs/slurm/${NAME}_<jobid>.out"
else
  exec srun "${args[@]}" --export=ALL bash "${SCRIPT}" "$@"
fi
