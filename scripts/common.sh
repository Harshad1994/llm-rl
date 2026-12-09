#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Helpers shared by the numbered scripts. Source after env.sh.
# ---------------------------------------------------------------------------

# Heavy steps (image import, downloads, data prep, venv bake) must not run on
# the login node. Inside a Slurm allocation SLURM_JOB_ID is set; anywhere else
# refuse and print the one-liner that runs the same step on a compute node.
require_compute_node() {
  if [[ -n "${SLURM_JOB_ID:-}" || "${ALLOW_LOGIN_NODE:-0}" == "1" ]]; then
    return 0
  fi
  local script; script="$(realpath --relative-to="${PROJECT_ROOT}" "${BASH_SOURCE[1]}" 2>/dev/null || echo "${BASH_SOURCE[1]}")"
  echo "ERROR: ${script} does heavy work and is not run on the login node ($(hostname -s))." >&2
  echo "       Run it on a compute node:" >&2
  echo "         bash scripts/run_on_node.sh ${script}            # attached, output here" >&2
  echo "         BATCH=1 bash scripts/run_on_node.sh ${script}    # sbatch, log under \$RL_ROOT/logs/slurm" >&2
  exit 2
}

# Steps that download (images, venvs, model, data) cannot run with AIRGAP=1.
# Refuse at once with what to do, instead of hanging on network timeouts.
#   require_online "<what this step would download>"
require_online() {
  [[ "${AIRGAP:-0}" == "1" ]] || return 0
  local script; script="$(basename "${BASH_SOURCE[1]}")"
  echo "ERROR: ${script} needs the internet ($1), and AIRGAP=1 is set." >&2
  echo "       Run it on a connected cluster and copy the result over (scripts/airgap_pack.sh;" >&2
  echo "       README \"Air-gapped clusters\"). Expected here: under WORK_ROOT=${WORK_ROOT}." >&2
  exit 2
}

# Optional Slurm flags: partition/account/QoS only when set (a cluster may not
# use them), plus SLURM_EXTRA_ARGS (word-split on purpose). Prints one per line.
slurm_site_args() {
  [[ -n "${SLURM_PARTITION:-}" ]] && echo "--partition=${SLURM_PARTITION}"
  [[ -n "${SLURM_ACCOUNT:-}" ]] && echo "--account=${SLURM_ACCOUNT}"
  [[ -n "${SLURM_QOS:-}" ]] && echo "--qos=${SLURM_QOS}"
  local a
  # shellcheck disable=SC2086
  for a in ${SLURM_EXTRA_ARGS:-}; do echo "${a}"; done
  return 0
}

# Write enroot's nvcr.io credentials to a private, throw-away config dir on
# node-local disk and point ENROOT_CONFIG_PATH at it, so ~/.config/enroot is
# never touched and the key never appears in argv, env or a log. The caller
# removes it with cleanup_enroot_creds (also wired to EXIT).
setup_enroot_creds() {
  if [[ ! -s "${NGC_CREDS_FILE}" ]]; then
    echo "[creds] ${NGC_CREDS_FILE} missing; pulling anonymously (public images only)"
    return 0
  fi
  local dir
  dir="$(mktemp -d "${SCRATCH_ROOT}/.enroot-config.XXXXXX")"
  chmod 700 "${dir}"
  # The file holds the bare nvapi- key; strip a trailing newline if any.
  local key; key="$(tr -d '\n\r ' < "${NGC_CREDS_FILE}")"
  ( umask 077
    printf 'machine nvcr.io login $oauthtoken password %s\nmachine authn.nvidia.com login $oauthtoken password %s\n' \
      "${key}" "${key}" > "${dir}/.credentials" )
  unset key
  export ENROOT_CONFIG_PATH="${dir}"
  _ENROOT_CREDS_DIR="${dir}"
  trap cleanup_enroot_creds EXIT
  trap 'cleanup_enroot_creds; exit 143' INT TERM
}
cleanup_enroot_creds() {
  if [[ -n "${_ENROOT_CREDS_DIR:-}" && -d "${_ENROOT_CREDS_DIR}" ]]; then
    rm -rf "${_ENROOT_CREDS_DIR}"
  fi
}

# Human-readable size of a path.
hsize() { du -sh "$1" 2>/dev/null | cut -f1; }

# Run a command with a heading and elapsed time.
step() {
  local name="$1"; shift
  local t0=${SECONDS}
  echo "[$(date +%H:%M:%S)] >>> ${name}"
  "$@"
  echo "[$(date +%H:%M:%S)] <<< ${name} ($(( SECONDS - t0 ))s)"
}
