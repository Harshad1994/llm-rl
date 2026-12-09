#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Submit a GRPO + NeMo Gym run on 1..N nodes. Runs on the login node (it only
# checks files and calls sbatch); the job itself runs on the compute nodes.
#
#   DATA_TAG=smoke CONFIG_FILE=configs/rl/lightning35_smoke.yaml bash scripts/04_train.sh
#   DATA_TAG=small bash scripts/04_train.sh                       # configs/rl/lightning35_1n8g.yaml
#   DATA_TAG=small NNODES=2 bash scripts/04_train.sh grpo.num_prompts_per_step=64
#   NODELIST=exp-blr-dgxh200-03 DATA_TAG=small bash scripts/04_train.sh   # pin the node (or set it in env.sh)
#   RUN_NAME=lr2e-6 bash scripts/04_train.sh policy.megatron_cfg.optimizer.lr=2e-6
#   POLICY_MODEL_DIR=/sadata/.../my-sft-hf RUN_NAME=from-my-sft bash scripts/04_train.sh
#
# Extra arguments are NeMo-RL (Hydra) overrides, applied last. `++key=value`
# adds a key the config does not have.
#
# Switches:
#   DRY_RUN=1       print the sbatch line and the driver command, submit nothing
#   INTERACTIVE=1   bring the Ray cluster up with no driver and keep it alive;
#                   attach with the <jobid>-attach.sh that appears in RUN_DIR
#   IGNORE_BUSY_GPUS=1   skip the "GPU memory in use outside Slurm" check
#   AIRGAP=1        the cluster has no internet (usually set in env.local.sh):
#                   the job runs offline; see env.sh and README "Air-gapped clusters"
#   AIRGAP_REHEARSAL=1   with AIRGAP=1 on a *connected* cluster: the job's
#                   containers get no DNS, so the run shows whether it needs the internet
#
# Layout of a run (RUN_DIR = $RL_ROOT/runs/$RUN_NAME):
#   run_info.json          what the run was started from (refuses a mismatch on resume)
#   checkpoints/step_N/    NeMo-RL checkpoints; resubmitting the same command resumes
#   logs/exp_NNN/          NeMo-RL logs, tensorboard, Gym rollouts, per attempt
#   slurm/<jobid>-logs/    ray.sub: ray-driver.log (training output), ray-head/worker logs
#   slurm/<jobid>.out      the batch script itself
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
source "${PROJECT_ROOT}/scripts/common.sh"

die() { echo "ERROR: $*" >&2; exit 1; }

# --- Inputs exist -------------------------------------------------------------
[[ -f "${CONTAINER_SQSH}" ]] || die "${CONTAINER_SQSH} not found (scripts/00_build_containers.sh, then 00b_bake_gym_venvs.sh)"
[[ -f "${POLICY_MODEL_DIR}/config.json" ]] || die "${POLICY_MODEL_DIR} is not an HF model dir (scripts/01_fetch_model.sh)"
[[ -f "${RL_DATA_DIR}/manifest.json" ]] || die "${RL_DATA_DIR}/manifest.json missing (DATA_TAG=${DATA_TAG} bash scripts/run_on_node.sh scripts/03_prepare_data.sh)"
[[ -f "${CONFIG_FILE}" ]] || die "${CONFIG_FILE} not found"
if [[ "${CONTAINER_SQSH}" != "${NEMO_RL_BAKED_SQSH}" ]]; then
  [[ "${AIRGAP}" != "1" ]] || die "AIRGAP=1 needs the image with baked Gym venvs (${NEMO_RL_BAKED_SQSH}); ${CONTAINER_SQSH} would build them from PyPI at job start"
  echo "[04] NOTE: using ${CONTAINER_SQSH} without baked Gym venvs; each job builds them at startup (needs PyPI, adds minutes)."
fi

# --- Data: paths and the Gym environments the data needs ------------------------
# Hydra list syntax: [a,b,c]. The data files sit next to the manifest; the
# absolute paths recorded in it are those of the machine that built it, which
# differ once the data is copied to another cluster (another WORK_ROOT).
mapfile -t _m < <(python3 -I - "${RL_DATA_DIR}/manifest.json" <<'PY'
import json, os, sys
m = json.load(open(sys.argv[1]))
d = os.path.dirname(os.path.abspath(sys.argv[1]))
print(os.path.join(d, os.path.basename(m["train"]))); print(os.path.join(d, os.path.basename(m["validation"])))
print("[" + ",".join(m["gym_config_paths"]) + "]")
print(m["rows"]["train"]); print(m["rows"]["validation"])
PY
)
TRAIN_PATH="${_m[0]}"; VAL_PATH="${_m[1]}"; GYM_CONFIG_PATHS="${_m[2]}"
N_TRAIN="${_m[3]}"; N_VAL="${_m[4]}"

# --- Run directory and its record -----------------------------------------------
# A run is tied to its data and starting model: resuming with different ones
# would silently mix them. RL_ADOPT_RUN=1 accepts a mismatch deliberately.
# DRY_RUN only checks; it creates and records nothing.
[[ "${DRY_RUN:-0}" == "1" ]] || mkdir -p "${RUN_DIR}/slurm" "${RUN_LOG_DIR}" "${CKPT_DIR}"
RUN_INFO="${RUN_DIR}/run_info.json"
python3 -I - "${RUN_INFO}" "${RL_ADOPT_RUN:-0}" "${DRY_RUN:-0}" <<PY
import json, os, sys, time
path, adopt, dry = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
want = {"data_manifest": "${RL_DATA_DIR}/manifest.json", "train": "${TRAIN_PATH}",
        "policy_model": "${POLICY_MODEL_DIR}", "config": "${CONFIG_FILE}"}
if os.path.exists(path):
    have = json.load(open(path))
    diff = {k: (have.get(k), v) for k, v in want.items() if k != "config" and have.get(k) != v}
    if diff and not adopt:
        sys.exit("ERROR: RUN_NAME=${RUN_NAME} was started with different inputs:\n"
                 + "\n".join(f"  {k}: run has {a!r}, now {b!r}" for k, (a, b) in diff.items())
                 + "\nPick another RUN_NAME, or RL_ADOPT_RUN=1 to continue it anyway.")
    if have.get("config") != want["config"]:
        print(f"[04] NOTE: config changed since the run started: {have.get('config')} -> {want['config']}")
elif not dry:
    json.dump({**want, "data_tag": "${DATA_TAG}", "container": "${CONTAINER_SQSH}",
               "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(path, "w"), indent=2)
PY

# --- Weights & Biases -------------------------------------------------------------
# The key is read from the creds file inside the container at run time, so it
# never lands in the job environment, the driver script or a log.
WANDB_ENABLED=False
WANDB_KEY_LINE=":"
WANDB_NOTE=""
if [[ -n "${WANDB_PROJECT}" ]]; then
  if [[ "${AIRGAP}" == "1" ]]; then
    # No W&B server is reachable. Offline mode needs no key: the run is written
    # under logs/exp_NNN/wandb/ for a later `wandb sync` from a connected machine.
    if [[ "${WANDB_MODE:-}" == "offline" ]]; then
      WANDB_ENABLED=True; WANDB_NOTE=" (offline: logged locally, no key)"
      export WANDB_MODE
    else
      WANDB_NOTE=" (AIRGAP=1; WANDB_MODE=offline logs it locally)"
    fi
  elif [[ -s "${WANDB_CREDS_FILE}" ]]; then
    WANDB_ENABLED=True
    WANDB_KEY_LINE="export WANDB_API_KEY=\"\$(head -n1 '${WANDB_CREDS_FILE}' | tr -d '[:space:]')\""
  else
    echo "[04] WARNING: WANDB_PROJECT=${WANDB_PROJECT} but ${WANDB_CREDS_FILE} is missing; W&B off"
  fi
fi

# --- Container mounts (host paths at the same path inside) ------------------------
NODE_CACHE_DIR="${NODE_CACHE_DIR:-${SCRATCH_ROOT}/rl-cache}"
MOUNTS="${WORK_ROOT}:${WORK_ROOT},${PROJECT_ROOT}:${PROJECT_ROOT}:ro,${NODE_CACHE_DIR}:${NODE_CACHE_DIR}"
for d in "${POLICY_MODEL_DIR}" "${RL_DATA_DIR}"; do
  case "${d}/" in "${WORK_ROOT}/"*) ;; *) MOUNTS+=",${d}:${d}:ro" ;; esac
done
MOUNTS+="${EXTRA_MOUNTS:+,${EXTRA_MOUNTS}}"

# --- Environment for every container (ray.sub's srun passes it through) -----------
export CONTAINER="${CONTAINER_SQSH}"
export MOUNTS NODE_CACHE_DIR GPUS_PER_NODE
export BASE_LOG_DIR="${RUN_DIR}/slurm"
# enroot.conf here sets ENROOT_ROOTFS_WRITABLE=no; Ray, uv and Gym write under /opt.
export EXTRA_SRUN_ARGS="${EXTRA_SRUN_ARGS:---container-writable}"
# Shared (Lustre): HF cache and the one-off HF -> Megatron conversion of the model,
# which every node of a multi-node job reads.
export HF_HOME="${RL_CACHE_DIR}/hf"
export NRL_MEGATRON_CHECKPOINT_DIR="${RL_CACHE_DIR}/megatron"
# Node-local (NVMe): JIT/compile caches. Concurrent writers on Lustre cause
# stale-handle errors; on /raid they persist across jobs on the same node.
export VLLM_CACHE_ROOT="${NODE_CACHE_DIR}/vllm"
export TRITON_CACHE_DIR="${NODE_CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${NODE_CACHE_DIR}/inductor"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 RAY_USAGE_STATS_ENABLED=0
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# Inter-node HCAs (env.sh); empty lets NCCL choose.
if [[ -n "${NCCL_IB_HCA:-}" ]]; then export NCCL_IB_HCA; else unset NCCL_IB_HCA; fi
# Gym's instruction_following verifier needs nltk's punkt_tab. The image ships
# it in /root/nltk_data, which nltk does not search for a non-root user (pyxis
# runs as you, with an empty $HOME): without this every job downloads it again,
# and an offline job cannot.
export NLTK_DATA="${NLTK_DATA:-/root/nltk_data}"
if [[ "${AIRGAP}" == "1" ]]; then
  # Nothing in the job may try the network: a local miss then fails at once
  # with a clear error instead of waiting out connection timeouts.
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_OFFLINE=1
fi
# AIRGAP_REHEARSAL=1 (on a connected cluster): rl_job.sbatch takes DNS away
# from the job's containers, so any internet access fails as it would offline.
export AIRGAP_REHEARSAL="${AIRGAP_REHEARSAL:-0}"
[[ "${DRY_RUN:-0}" == "1" ]] || mkdir -p "${HF_HOME}" "${NRL_MEGATRON_CHECKPOINT_DIR}"

# Before Ray starts, on every node: apply NeMo-RL's vLLM patches once (the
# Lightning launcher does the same, so concurrent workers don't race on it).
export SETUP_COMMAND='
NRL_VLLM_PY=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker/bin/python
if [[ -x "$NRL_VLLM_PY" ]]; then
  PYTHONPATH=/opt/nemo-rl "$NRL_VLLM_PY" -c "import sys; from nemo_rl.models.generation.vllm.patches import _apply_vllm_patches; _apply_vllm_patches(sys.executable); print(\"[setup] vLLM patches applied\")" \
    || echo "[setup] WARNING: vLLM patch pre-apply failed; workers will retry" >&2
fi
'

# --- Driver command (runs on the head node, inside the container) -------------------
q() { printf '%q ' "$@"; }
GYM_ARGS=()
if [[ "${CONTAINER_SQSH}" == "${NEMO_RL_BAKED_SQSH}" ]]; then
  # Start the Gym servers from the baked venvs as they are. By default Gym
  # re-runs `uv venv` + `uv pip install` in every venv at every start, which
  # resolves against PyPI: slow online, a failure offline. A venv that is not
  # baked is still built.
  GYM_ARGS+=("++env.nemo_gym.skip_venv_if_present=true")
fi
TRAIN_ARGS=(
  --config "${CONFIG_FILE}"
  "policy.model_name=${POLICY_MODEL_DIR}"
  "cluster.num_nodes=${NNODES}"
  "cluster.gpus_per_node=${GPUS_PER_NODE}"
  "data.train.data_path=${TRAIN_PATH}"
  "data.validation.data_path=${VAL_PATH}"
  "env.nemo_gym.config_paths=${GYM_CONFIG_PATHS}"
  "++env.nemo_gym.nemo_gym_log_dir=${RUN_LOG_DIR}/nemo_gym"
  "checkpointing.checkpoint_dir=${CKPT_DIR}"
  "logger.log_dir=${RUN_LOG_DIR}"
  "logger.wandb_enabled=${WANDB_ENABLED}"
  "logger.wandb.project=${WANDB_PROJECT:-lightning35-rl}"
  "++logger.wandb.entity=${WANDB_ENTITY}"
  "logger.wandb.name=${RUN_NAME}"
  "${GYM_ARGS[@]}"
  "$@"
)
COMMAND="set -euo pipefail
cd ${NRL_CODE_ROOT}
${WANDB_KEY_LINE}
echo \"[driver] \$(date -Is) \$(hostname -s): NeMo-RL \$(git -C ${NRL_CODE_ROOT} rev-parse --short HEAD 2>/dev/null || echo ${NEMO_RL_VERSION})\"
uv run ./examples/nemo_gym/run_grpo_nemo_gym.py $(q "${TRAIN_ARGS[@]}")"
if [[ "${INTERACTIVE:-0}" == "1" ]]; then
  # Keep the command for the attached shell, but give ray.sub none.
  [[ "${DRY_RUN:-0}" == "1" ]] || printf '%s\n' "${COMMAND}" > "${RUN_DIR}/driver_command.sh"
  COMMAND=""
fi
export COMMAND

mapfile -t SBATCH_ARGS < <(slurm_site_args)
SBATCH_ARGS+=(
  --nodes="${NNODES}" --exclusive --gres="gpu:${GPUS_PER_NODE}"
  --time="${WALLTIME}" --job-name="rl-${RUN_NAME}"
  --dependency=singleton
  --output="${RUN_DIR}/slurm/%j.out" --export=ALL
)
if [[ -n "${NODELIST}" ]]; then
  n_listed="$(scontrol show hostnames "${NODELIST}" | wc -l)" \
    || { echo "[04] ERROR: cannot parse NODELIST='${NODELIST}'" >&2; exit 1; }
  if (( n_listed > NNODES )); then
    echo "[04] ERROR: NODELIST names ${n_listed} nodes but NNODES=${NNODES}; Slurm allocates every listed node." >&2
    echo "     Set NNODES=${n_listed}, or list fewer nodes." >&2
    exit 1
  fi
  SBATCH_ARGS+=(--nodelist="${NODELIST}")
fi

cat <<INFO
==============================================================
 run         : ${RUN_NAME}   (${RUN_DIR})
 config      : ${CONFIG_FILE}
 model       : ${POLICY_MODEL_DIR}
 data        : ${RL_DATA_DIR}  (train ${N_TRAIN}, validation ${N_VAL})
 gym envs    : ${GYM_CONFIG_PATHS}
 image       : ${CONTAINER_SQSH}
 nodes       : ${NNODES} x ${GPUS_PER_NODE} GPU  (${SLURM_PARTITION:-default partition}, ${WALLTIME}${NODELIST:+, on ${NODELIST}})
 air-gapped  : $([[ "${AIRGAP}" == "1" ]] && echo "yes (HF, uv, W&B offline)" || echo no)$([[ "${AIRGAP_REHEARSAL}" == "1" ]] && echo ", rehearsal: no DNS in containers")
 wandb       : ${WANDB_ENABLED} ${WANDB_ENABLED:+(${WANDB_ENTITY}/${WANDB_PROJECT})}${WANDB_NOTE}
 overrides   : ${*:-<none>}
==============================================================
INFO

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "--- sbatch"; echo "sbatch $(q "${SBATCH_ARGS[@]}") ${PROJECT_ROOT}/scripts/rl_job.sbatch"
  echo "--- MOUNTS"; echo "${MOUNTS}"
  echo "--- driver command"; echo "${COMMAND:-<interactive: see ${RUN_DIR}/driver_command.sh>}"
  exit 0
fi

# ray.sub uses the submit directory as container workdir and writes the attach
# helper there: submit from the run directory (on the shared FS, mounted).
cd "${RUN_DIR}"
jobid="$(sbatch --parsable "${SBATCH_ARGS[@]}" "${PROJECT_ROOT}/scripts/rl_job.sbatch")"
echo "[04] submitted job ${jobid}"
echo "     batch log : ${RUN_DIR}/slurm/${jobid}.out"
echo "     training  : ${RUN_DIR}/slurm/${jobid}-logs/ray-driver.log"
if [[ "${INTERACTIVE:-0}" == "1" ]]; then
  echo "     attach    : bash ${RUN_DIR}/${jobid}-attach.sh   (once the cluster is up), then: bash ${RUN_DIR}/driver_command.sh"
fi
echo "     follow    : bash scripts/watch.sh ${jobid}"
