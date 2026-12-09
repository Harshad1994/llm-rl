#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Connected side: list, checksum and describe everything an air-gapped cluster
# needs, so it is copied over once and checked on arrival (airgap_check.sh).
#
#   bash scripts/run_on_node.sh scripts/airgap_pack.sh
#   EXTRA_PACK="hf/models/my-sft-hf" bash scripts/run_on_node.sh scripts/airgap_pack.sh
#
# Writes BUNDLE_DIR (default $RL_ROOT/airgap-bundle/):
#   files.txt        every path to copy, relative to WORK_ROOT (rsync/tar input)
#   SHA256SUMS       their checksums, relative to WORK_ROOT
#   SIZES            their sizes in bytes (quick check on arrival)
#   code.tar.gz      this repo without credentials, env.local.sh or git metadata
#   bundle_info.txt  what is in it, where it came from, what to do next
#
# Nothing is copied here; the files stay where they are and move with
#   rsync -a --files-from=<BUNDLE_DIR>/files.txt $WORK_ROOT/ <destination>/
# or onto transfer media with tar -T (README "Air-gapped clusters").
#
# Included: the image with baked Gym venvs (what training runs in), the policy
# model, the filled RL blend (03_prepare_data.sh builds new subsets offline;
# its agent_stats.json is left out: 02_fetch_data.sh rewrites it on either side)
# and every built DATA_TAG subset, plus EXTRA_PACK (paths under WORK_ROOT,
# e.g. another model). Left out: the plain nemo-rl / nemo-gym images (only
# for re-baking and 05_gym_check, which need the internet anyway), caches,
# runs and checkpoints.
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"
require_compute_node

die() { echo "ERROR: $*" >&2; exit 1; }
BUNDLE_DIR="${BUNDLE_DIR:-${RL_ROOT}/airgap-bundle}"
under_work_root() { [[ "$1/" == "${WORK_ROOT}/"* ]]; }
under_work_root "${BUNDLE_DIR}" || die "BUNDLE_DIR=${BUNDLE_DIR} must be under WORK_ROOT=${WORK_ROOT}"

# --- What goes ----------------------------------------------------------------
[[ -f "${NEMO_RL_BAKED_SQSH}" ]] || die "${NEMO_RL_BAKED_SQSH} missing (00_build_containers.sh, then 00b_bake_gym_venvs.sh): offline jobs cannot build Gym venvs"
[[ -f "${POLICY_MODEL_DIR}/config.json" ]] || die "${POLICY_MODEL_DIR} is not an HF model dir (01_fetch_model.sh)"
[[ -f "${RL_FILLED_JSONL}" ]] || die "${RL_FILLED_JSONL} missing (02_fetch_data.sh)"
items=(
  "${NEMO_RL_BAKED_SQSH}"
  "${POLICY_MODEL_DIR}"
  "${RL_FILLED_JSONL}"
  "${RL_ROOT}/data"
)
[[ -f "${NEMO_RL_BAKED_SQSH}.info" ]] && items+=("${NEMO_RL_BAKED_SQSH}.info")
for p in ${EXTRA_PACK:-}; do
  [[ "${p}" == /* ]] || p="${WORK_ROOT}/${p}"
  [[ -e "${p}" ]] || die "EXTRA_PACK: ${p} not found"
  items+=("${p}")
done
for p in "${items[@]}"; do
  under_work_root "${p}" || die "${p} is outside WORK_ROOT=${WORK_ROOT}; move it under WORK_ROOT (paths are kept relative to it)"
done

mkdir -p "${BUNDLE_DIR}"
tmp="$(mktemp -d "${BUNDLE_DIR}/.pack.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

# Regular files only, relative to WORK_ROOT. Skipped: the hub's download
# metadata (.cache/), half-written files (*.partial) and lock files.
for p in "${items[@]}"; do
  find "${p}" \( -name .cache -o -name '*.partial' \) -prune -o -type f ! -name '*.lock' -print
done | sed "s|^${WORK_ROOT}/||" | sort -u > "${tmp}/data_files.txt"
if grep -q '[[:space:]]' "${tmp}/data_files.txt"; then
  grep '[[:space:]]' "${tmp}/data_files.txt" | head >&2
  die "paths with whitespace are not supported (above)"
fi

# --- Code: the repo without secrets -------------------------------------------------
echo "[pack] code -> ${BUNDLE_DIR}/code.tar.gz"
tar -C "$(dirname "${PROJECT_ROOT}")" -czf "${tmp}/code.tar.gz" \
  --exclude='.git' --exclude='*_creds' --exclude='.env' --exclude='.env.*' --exclude='.netrc' \
  --exclude='env.local.sh' --exclude='.claude' --exclude='.cursor' --exclude='__pycache__' \
  "$(basename "${PROJECT_ROOT}")"
if tar -tzf "${tmp}/code.tar.gz" | grep -E '(_creds|/\.netrc|/\.env(\..*)?|/env\.local\.sh)$'; then
  die "credentials or site files ended up in code.tar.gz (listed above); not writing the bundle"
fi

# --- Checksums and sizes (parallel; the image alone is ~80 GB) ----------------------
n_files="$(wc -l < "${tmp}/data_files.txt")"
echo "[pack] checksumming ${n_files} files with ${PACK_JOBS:-16} jobs"
cd "${WORK_ROOT}"
t0=${SECONDS}
tr '\n' '\0' < "${tmp}/data_files.txt" | xargs -0 -P "${PACK_JOBS:-16}" -n 1 sha256sum > "${tmp}/sums"
tr '\n' '\0' < "${tmp}/data_files.txt" | xargs -0 stat -c '%s %n' > "${tmp}/sizes"
echo "[pack]   done in $(( SECONDS - t0 )) s"

bundle_rel="${BUNDLE_DIR#"${WORK_ROOT}/"}"
( cd "${tmp}" && sha256sum code.tar.gz | sed "s|code.tar.gz|${bundle_rel}/code.tar.gz|" ) >> "${tmp}/sums"
stat -c '%s' "${tmp}/code.tar.gz" | sed "s|\$| ${bundle_rel}/code.tar.gz|" >> "${tmp}/sizes"
sort -k2 "${tmp}/sums" > "${tmp}/SHA256SUMS"
sort -k2 "${tmp}/sizes" > "${tmp}/SIZES"
{ cat "${tmp}/data_files.txt"
  for f in files.txt SHA256SUMS SIZES code.tar.gz bundle_info.txt; do echo "${bundle_rel}/${f}"; done
} > "${tmp}/files.txt"
total_bytes="$(awk '{ s += $1 } END { printf "%.0f", s }' "${tmp}/sizes")"
total_h="$(numfmt --to=iec --suffix=B "${total_bytes}")"

# --- What it is -------------------------------------------------------------------
data_tags="$(for m in "${RL_ROOT}"/data/*/manifest.json; do
  [[ -f "${m}" ]] || continue
  python3 -I -c 'import json,os,sys; p=sys.argv[1]; m=json.load(open(p)); print("  %s: train %s, validation %s" % (os.path.basename(os.path.dirname(p)), m["rows"]["train"], m["rows"]["validation"]))' "${m}"
done)"
git_rev="$(git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || echo none)"
git_dirty="$(git -C "${PROJECT_ROOT}" status --porcelain 2>/dev/null | wc -l)"
{
  echo "Air-gap bundle for ${PROJECT_ROOT##*/} (GRPO + NeMo Gym)"
  echo "created     : $(date -Is) on $(hostname -s)"
  echo "source root : ${WORK_ROOT}   (every path below is relative to it)"
  echo "code        : git ${git_rev}$( (( git_dirty > 0 )) && echo " + ${git_dirty} uncommitted change(s)")"
  echo "image       : ${NEMO_RL_BAKED_SQSH#"${WORK_ROOT}/"}"
  [[ -f "${NEMO_RL_BAKED_SQSH}.info" ]] && sed 's/^/              /' "${NEMO_RL_BAKED_SQSH}.info"
  echo "model       : ${POLICY_MODEL_DIR#"${WORK_ROOT}/"}   (${POLICY_HF_ID})"
  echo "RL blend    : ${RL_FILLED_JSONL#"${WORK_ROOT}/"}"
  echo "DATA_TAGs   :"; echo "${data_tags}"
  [[ -n "${EXTRA_PACK:-}" ]] && echo "extra       : ${EXTRA_PACK}"
  echo "files       : ${n_files} + bundle files, ${total_h}"
  echo
  echo "On the air-gapped cluster (README \"Air-gapped clusters\"):"
  echo "  1. copy files.txt's paths under the new WORK_ROOT, keeping them relative"
  echo "  2. tar -xzf <WORK_ROOT>/${bundle_rel}/code.tar.gz -C <code dir>"
  echo "  3. cp env.local.example.sh env.local.sh; set AIRGAP=1, WORK_ROOT, SCRATCH_ROOT, Slurm"
  echo "  4. bash scripts/run_on_node.sh scripts/airgap_check.sh"
} > "${tmp}/bundle_info.txt"

for f in files.txt SHA256SUMS SIZES code.tar.gz bundle_info.txt; do mv -f "${tmp}/${f}" "${BUNDLE_DIR}/${f}"; done
cat "${BUNDLE_DIR}/bundle_info.txt"
echo
echo "[pack] bundle: ${BUNDLE_DIR}  (${total_h} to move)"
echo "  to a mounted destination (keeps the layout):"
echo "    rsync -a --files-from=${BUNDLE_DIR}/files.txt ${WORK_ROOT}/ <dest WORK_ROOT>/"
echo "  to transfer media, in 500 GB pieces:"
echo "    tar -C ${WORK_ROOT} -cf - -T ${BUNDLE_DIR}/files.txt | split -b 500G - <media>/rl-bundle.tar."
echo "    (other side: cat rl-bundle.tar.* | tar -C <WORK_ROOT> -xf -)"
