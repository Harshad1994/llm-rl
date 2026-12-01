#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Follow a training job submitted by scripts/04_train.sh (login node is fine).
#
#   bash scripts/watch.sh <jobid>          # state + the GRPO driver log, followed
#   RUN_NAME=... bash scripts/watch.sh     # the latest job of that run
#   LINES=200 bash scripts/watch.sh <jobid>
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

jobid="${1:-}"
if [[ -z "${jobid}" ]]; then
  jobid="$(ls -1t "${RUN_DIR}/slurm/" 2>/dev/null | sed -n 's/^\([0-9]\+\)\.out$/\1/p' | head -1)"
  [[ -n "${jobid}" ]] || { echo "no jobs under ${RUN_DIR}/slurm (set RUN_NAME, or pass a job id)" >&2; exit 1; }
fi
# The run directory is the job's working directory.
dir="$(scontrol show job "${jobid}" 2>/dev/null | sed -n 's/.*WorkDir=\([^ ]*\).*/\1/p')"
dir="${dir:-$(sacct -j "${jobid}" -X -n -o WorkDir%300 2>/dev/null | awk 'NF{print $1; exit}')}"
dir="${dir:-${RUN_DIR}}"
logs="${dir}/slurm/${jobid}-logs"

sacct -j "${jobid}" -X -o JobID,JobName%40,State,Elapsed,NodeList -n 2>/dev/null || true
echo "batch : ${dir}/slurm/${jobid}.out"
echo "driver: ${logs}/ray-driver.log"
echo "---"
for _ in $(seq 120); do
  [[ -f "${logs}/ray-driver.log" ]] && break
  state="$(sacct -j "${jobid}" -X -n -o State 2>/dev/null | awk '{print $1}')"
  case "${state}" in PENDING|RUNNING|"") ;; *) echo "job ${state}; batch log:"; tail -n 40 "${dir}/slurm/${jobid}.out"; exit 1 ;; esac
  sleep 10
done
exec tail -n "${LINES:-60}" -F "${logs}/ray-driver.log"
