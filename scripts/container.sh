#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# enroot plumbing for running something inside an image on the node you are
# on (data checks, the venv bake, an interactive shell). Training does not use
# this: it goes through Slurm + pyxis (scripts/04_train.sh -> ray.sub).
#
#   source scripts/container.sh
#   in_container "python -c 'import nemo_rl; print(nemo_rl.__file__)'"
#   IMAGE=${NEMO_GYM_SQSH} in_container "ng_help"
#
# Same conventions as the SFT project's scripts/container.sh: every host
# directory is mounted at its own path, the image's banner entrypoint is
# replaced (scripts/quiet.rc), and the container is unpacked once per node
# into ENROOT_DATA_PATH (node-local) and re-created when the .sqsh changes.
# ---------------------------------------------------------------------------
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

_enroot_name_for() { basename "$1" .sqsh | tr -c 'A-Za-z0-9_\n-' '_'; }
_sqsh_stamp() { stat -c '%s %Y' "$1"; }

# ensure_container <sqsh> <name>: unpack once per node; replace a stale copy.
ensure_container() {
  local sqsh="$1" name="$2"
  local stamp="${SCRATCH_ROOT}/enroot-stamps/${name}"
  if enroot list 2>/dev/null | awk '{print $1}' | grep -qx "${name}"; then
    if [[ -f "${stamp}" && "$(cat "${stamp}")" == "$(_sqsh_stamp "${sqsh}")" ]]; then
      return 0
    fi
    echo "[container] ${sqsh} changed since ${name} was unpacked; re-creating"
    enroot remove --force "${name}" >/dev/null
  fi
  [[ -f "${sqsh}" ]] || { echo "ERROR: ${sqsh} not found (scripts/00_build_containers.sh)" >&2; return 1; }
  echo "[container] unpacking ${sqsh} -> ${name} (once per node, a few minutes)"
  enroot create --name "${name}" "${sqsh}" || return 1
  mkdir -p "$(dirname "${stamp}")" && _sqsh_stamp "${sqsh}" > "${stamp}"
}

container_mounts() {
  local m=(
    "${WORK_ROOT}:${WORK_ROOT}:none:x-create=dir,bind,rw"
    "${PROJECT_ROOT}:${PROJECT_ROOT}:none:x-create=dir,bind,ro"
    "/dev/shm:/dev/shm:none:bind"
  )
  if [[ -d "${SCRATCH_ROOT}" ]]; then
    m+=("${SCRATCH_ROOT}:${SCRATCH_ROOT}:none:x-create=dir,bind,rw")
  fi
  local d
  for d in "${POLICY_MODEL_DIR:-}" "${RL_RAW_DIR:-}" "${RL_DATA_DIR:-}"; do
    if [[ -n "${d}" && -d "${d}" && "${d}/" != "${WORK_ROOT}/"* && "${d}/" != "${PROJECT_ROOT}/"* \
          && "${d}/" != "${SCRATCH_ROOT}/"* ]]; then
      m+=("${d}:${d}:none:x-create=dir,bind,ro")
    fi
  done
  m+=("${EXTRA_MOUNTS_ENROOT[@]+"${EXTRA_MOUNTS_ENROOT[@]}"}")
  printf -- '-m\n%s\n' "${m[@]}"
}

container_env() {
  local e=(
    "NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-all}"
    "NVIDIA_DRIVER_CAPABILITIES=compute,utility"
    "PYTHONUNBUFFERED=1" "TOKENIZERS_PARALLELISM=false"
    "HF_HOME=${RL_CACHE_DIR}/hf" "HF_HUB_DISABLE_TELEMETRY=1"
    "VLLM_NO_USAGE_STATS=1" "DO_NOT_TRACK=1" "RAY_USAGE_STATS_ENABLED=0"
  )
  if [[ "${AIRGAP:-0}" == "1" ]]; then
    e+=("HF_HUB_OFFLINE=1" "TRANSFORMERS_OFFLINE=1" "HF_DATASETS_OFFLINE=1" "UV_OFFLINE=1")
  fi
  local v
  for v in PROJECT_ROOT WORK_ROOT RL_ROOT SCRATCH_ROOT DATA_TAG RUN_NAME POLICY_MODEL_DIR \
           RL_DATA_DIR RL_FILLED_JSONL NRL_CODE_ROOT NRL_GYM_ROOT "${EXTRA_ENV[@]:-}"; do
    [[ -n "${v}" && -n "${!v:-}" ]] && e+=("${v}=${!v}")
  done
  printf -- '-e\n%s\n' "${e[@]}"
}

# in_container "<command line>"   -- IMAGE (default CONTAINER_SQSH) selects the image;
# CONTAINER_RW=1 makes the root filesystem writable (the bake needs it).
in_container() {
  local sqsh="${IMAGE:-${CONTAINER_SQSH}}"
  local name="${IMAGE_NAME:-$(_enroot_name_for "${sqsh}")}"
  ensure_container "${sqsh}" "${name}" || return 1
  local mounts env_args rc_args=() rw_args=()
  mapfile -t mounts < <(container_mounts)
  mapfile -t env_args < <(container_env)
  [[ "${CONTAINER_VERBOSE:-0}" == "1" ]] || rc_args=(--rc "${PROJECT_ROOT}/scripts/quiet.rc")
  [[ "${CONTAINER_RW:-0}" == "1" ]] && rw_args=(--rw)
  enroot start --root "${rw_args[@]}" "${rc_args[@]}" "${mounts[@]}" "${env_args[@]}" \
    -- "${name}" bash -c "$*"
}

export -f ensure_container container_mounts container_env in_container _enroot_name_for _sqsh_stamp
