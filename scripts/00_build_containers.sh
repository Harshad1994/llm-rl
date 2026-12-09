#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Pull the NeMo-RL and NeMo-Gym images from nvcr.io and squash them into .sqsh
# files on the shared filesystem, for enroot (interactive) and pyxis (Slurm).
#
#   bash scripts/run_on_node.sh scripts/00_build_containers.sh
#   WHICH=rl  bash scripts/run_on_node.sh scripts/00_build_containers.sh
#   NEMO_RL_VERSION=v0.9.0 NEMO_GYM_VERSION=v0.8.0 bash scripts/run_on_node.sh scripts/00_build_containers.sh
#
#   WHICH=rl|gym|all (default all)
#
# Images (env.sh):
#   nvcr.io/nvidia/nemo-rl:${NEMO_RL_VERSION}   -> ${NEMO_RL_SQSH}    training (Ray, Megatron, vLLM, Gym submodule)
#   nvcr.io/nvidia/nemo-gym:${NEMO_GYM_VERSION} -> ${NEMO_GYM_SQSH}   standalone Gym (env tests, rollout collection)
#
# The import runs on node-local NVMe (layer extraction + mksquashfs on Lustre is
# painfully slow) and only the finished .sqsh is copied to the PFS. The NGC key
# comes from NGC_CREDS_FILE via a throw-away enroot config dir (scripts/common.sh);
# ~/.config/enroot is left alone.
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
require_compute_node

WHICH="${WHICH:-all}"

mkdir -p "${ENROOT_TEMP_PATH}" "${SCRATCH_ROOT}/images" "${CONTAINER_DIR}"
export ENROOT_TEMP_PATH TMPDIR="${ENROOT_TEMP_PATH}"
# Layer cache on node-local disk as well (the cluster default is /cm/shared).
export ENROOT_CACHE_PATH="${ENROOT_CACHE_PATH_OVERRIDE:-${SCRATCH_ROOT}/enroot-cache}"
export ENROOT_MAX_CONNECTIONS="${ENROOT_MAX_CONNECTIONS:-16}"
# enroot.conf here caps each layer transfer at 1200 s (curl --max-time). nemo-rl
# v0.8.0 has 20.8 GB and 13.1 GB layers and nvcr.io serves ~10-15 MB/s per
# connection, so those layers time out and restart from zero forever. Allow 2 h.
export ENROOT_TRANSFER_TIMEOUT="${ENROOT_TRANSFER_TIMEOUT_OVERRIDE:-7200}"
mkdir -p "${ENROOT_CACHE_PATH}"
[[ "${AIRGAP}" == "1" ]] || setup_enroot_creds

# import <nvcr.io/org/name:tag> <destination .sqsh>
import_image() {
  local image="$1" dest="$2"
  if [[ -f "${dest}" ]]; then
    echo "[00] ${dest} already exists ($(hsize "${dest}")). Delete it to re-pull."
    return 0
  fi
  require_online "pulls ${image} from nvcr.io"
  # Enroot writes the registry separator as '#'.
  local uri="docker://${image/\//#}"
  local local_sqsh="${SCRATCH_ROOT}/images/$(basename "${dest}")"
  echo "[00] importing ${uri}"
  echo "[00]   staging to ${local_sqsh}"
  rm -f "${local_sqsh}"
  time enroot import -o "${local_sqsh}" "${uri}"
  echo "[00] copying to ${dest}"
  cp "${local_sqsh}" "${dest}.partial"
  mv "${dest}.partial" "${dest}"
  rm -f "${local_sqsh}"
  # Provenance next to the image: what was pulled and when.
  {
    echo "image=${image}"
    echo "imported=$(date -Is)"
    echo "host=$(hostname -s)"
    echo "bytes=$(stat -c %s "${dest}")"
  } > "${dest}.info"
  echo "[00] done: ${dest} ($(hsize "${dest}"))"
}

case "${WHICH}" in
  rl)  import_image "${NEMO_RL_IMAGE}"  "${NEMO_RL_SQSH}" ;;
  gym) import_image "${NEMO_GYM_IMAGE}" "${NEMO_GYM_SQSH}" ;;
  all) import_image "${NEMO_RL_IMAGE}"  "${NEMO_RL_SQSH}"
       import_image "${NEMO_GYM_IMAGE}" "${NEMO_GYM_SQSH}" ;;
  *)   echo "ERROR: WHICH must be rl, gym or all (got '${WHICH}')" >&2; exit 1 ;;
esac

ls -la "${CONTAINER_DIR}"
