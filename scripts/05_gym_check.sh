#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Check the Gym environments a DATA_TAG uses, in the standalone NeMo Gym image
# (no NeMo-RL, no GPU, no policy model): each resources server's own test
# suite, run by Gym's CLI in the server's own venv.
#
#   DATA_TAG=small bash scripts/run_on_node.sh scripts/05_gym_check.sh
#   SERVERS="code_gen mcqa" bash scripts/run_on_node.sh scripts/05_gym_check.sh
#
# Useful after bumping NEMO_GYM_VERSION, or before adding an environment to a
# data config: a failure here is an environment problem, not a training one.
# Builds the venvs inside a throw-away writable copy of the image.
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
source "${PROJECT_ROOT}/scripts/container.sh"
require_compute_node
require_online "each environment's test venv is built from PyPI"

if [[ -z "${SERVERS:-}" ]]; then
  [[ -f "${RL_DATA_DIR}/manifest.json" ]] || { echo "ERROR: ${RL_DATA_DIR}/manifest.json missing" >&2; exit 1; }
  # resources_servers/<name>/configs/x.yaml -> <name>
  SERVERS="$(python3 -I -c '
import json, sys
seen = []
for p in json.load(open(sys.argv[1]))["gym_config_paths"]:
    parts = p.split("/")
    if parts[0] == "resources_servers" and parts[1] not in seen:
        seen.append(parts[1])
print(" ".join(seen))' "${RL_DATA_DIR}/manifest.json")"
fi
echo "[05] image   : ${NEMO_GYM_SQSH}"
echo "[05] servers : ${SERVERS}"

export IMAGE="${NEMO_GYM_SQSH}" IMAGE_NAME="nemo-gym-check-${SLURM_JOB_ID:-$$}" CONTAINER_RW=1
trap 'enroot remove --force "${IMAGE_NAME}" >/dev/null 2>&1 || true' EXIT
export UV_HTTP_TIMEOUT=300

in_container "
set -uo pipefail
cd /opt/nemo-gym
echo \"[05] gym \$(python -c 'import importlib.metadata as m; print(m.version(\"nemo-gym\"))' 2>/dev/null || echo '?')\"
fail=0
for s in ${SERVERS}; do
  echo \"===== \${s}\"
  if gym env test --resources-server \"\${s}\" > /tmp/gym-test-\${s}.log 2>&1; then
    echo \"[05] PASS \${s} (\$(grep -Eo '[0-9]+ passed' /tmp/gym-test-\${s}.log | tail -1))\"
  else
    echo \"[05] FAIL \${s}\"; tail -n 40 /tmp/gym-test-\${s}.log; fail=1
  fi
done
exit \${fail}
"
