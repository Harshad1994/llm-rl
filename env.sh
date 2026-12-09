#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Single source of truth for every path and knob used by this project.
#
# Source it, don't execute it:   source env.sh
#
# Every value can be overridden from the caller's environment, e.g.
#   DATA_TAG=small RUN_NAME=try1 NNODES=2 bash scripts/04_train.sh
#
# Same layout and conventions as the SFT project's env.sh
# (~/llm-modeling/sft-custom-llm/env.sh): PROJECT_ROOT / WORK_ROOT /
# SCRATCH_ROOT, two names (DATA_TAG, RUN_NAME) that every derived path hangs
# off, CONTAINER_* for the image, WANDB_* for logging. RL-only values are
# named RL_* / NEMO_RL_* / NEMO_GYM_* / POLICY_*.
# ---------------------------------------------------------------------------

# --- Where the code lives (this repo). Small files, fine on any filesystem. --
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# --- Where everything persistent lives. Must be the parallel filesystem so
#     that every node of a multi-node job sees the same bytes. Shared with the
#     SFT project: containers/ and hf/ are common, RL outputs go under rl/. ----
WORK_ROOT="${WORK_ROOT:-/sadata/hkunjir/llm-training-data}"
RL_ROOT="${RL_ROOT:-${WORK_ROOT}/rl}"

# --- Node-local NVMe. Fast scratch, NOT shared between nodes, may be wiped. --
SCRATCH_ROOT="${SCRATCH_ROOT:-/raid/${USER:-$(id -un)}}"

# --- Slurm. The partition/account/QoS you were given. ------------------------
# Allocations here are named req-NNN, with partition = account = req-NNN and
# QoS qos-req-NNN; when a new one is issued, change SLURM_REQ (or export it).
# req-709 (1 node, exp-blr-dgxh200-02) ran the 2026-11 tests; req-733 has
# 2 nodes (exp-blr-dgxh200-[02-03]). `sacctmgr show assoc user=$USER` lists yours.
SLURM_REQ="${SLURM_REQ:-req-733}"
SLURM_PARTITION="${SLURM_PARTITION:-${SLURM_REQ}}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-${SLURM_REQ}}"
SLURM_QOS="${SLURM_QOS:-qos-${SLURM_REQ}}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NNODES="${NNODES:-1}"
# Pin jobs to specific nodes (Slurm --nodelist): one node, a comma list or a
# range, e.g. exp-blr-dgxh200-03 or exp-blr-dgxh200-[02-03]. Empty = any node
# of the partition. Used by 04_train.sh (sbatch) and run_on_node.sh (srun);
# list at most NNODES nodes (fewer is fine: Slurm adds the rest).
NODELIST="${NODELIST:-exp-blr-dgxh200-03}"
WALLTIME="${WALLTIME:-04:00:00}"

# ---------------------------------------------------------------------------
# The two names everything else hangs off.
#
#   DATA_TAG  names an RL dataset built by scripts/03_prepare_data.sh from
#             configs/data/<DATA_TAG>.json (which Gym agents, how many rows).
#   RUN_NAME  names a training run (checkpoints, logs, Ray logs, W&B run).
# ---------------------------------------------------------------------------
DATA_TAG="${DATA_TAG:-smoke}"

# RUN_NAME follows a changed DATA_TAG unless it was chosen explicitly (same
# rule as the SFT env.sh).
if [[ "${_ENV_SH_DATA_TAG-unset}" != "${DATA_TAG}" \
      && "${RUN_NAME:-}" == "lightning35-grpo-${_ENV_SH_DATA_TAG-}" ]]; then
  unset RUN_NAME
fi
RUN_NAME="${RUN_NAME:-lightning35-grpo-${DATA_TAG}}"

# Stale-derivation guard: exported derived paths survive into child shells, so
# drop the ones still equal to what the *previous* name derived (an explicitly
# chosen path is kept). See the SFT env.sh for the long version.
if [[ "${_ENV_SH_DATA_TAG-unset}" != "${DATA_TAG}" ]]; then
  if [[ "${RL_DATA_DIR:-}" == "${RL_ROOT}/data/${_ENV_SH_DATA_TAG-}" ]]; then unset RL_DATA_DIR; fi
  if [[ "${RL_DATA_BLEND:-}" == "${PROJECT_ROOT}/configs/data/${_ENV_SH_DATA_TAG-}.json" ]]; then unset RL_DATA_BLEND; fi
fi
if [[ "${_ENV_SH_RUN_NAME-unset}" != "${RUN_NAME}" ]]; then
  if [[ "${RUN_DIR:-}" == "${RL_ROOT}/runs/${_ENV_SH_RUN_NAME-}" ]]; then unset RUN_DIR CKPT_DIR RUN_LOG_DIR; fi
fi

# --- Containers --------------------------------------------------------------
# NeMo-RL v0.8.0 pins its Gym submodule to exactly the Gym v0.7.0 tag, so the
# two images below are a matched pair. Bump both together.
NEMO_RL_VERSION="${NEMO_RL_VERSION:-v0.8.0}"
NEMO_GYM_VERSION="${NEMO_GYM_VERSION:-v0.7.0}"
NEMO_RL_IMAGE="${NEMO_RL_IMAGE:-nvcr.io/nvidia/nemo-rl:${NEMO_RL_VERSION}}"
NEMO_GYM_IMAGE="${NEMO_GYM_IMAGE:-nvcr.io/nvidia/nemo-gym:${NEMO_GYM_VERSION}}"
CONTAINER_DIR="${CONTAINER_DIR:-${WORK_ROOT}/containers}"
# As pulled (scripts/00_build_containers.sh) ...
NEMO_RL_SQSH="${NEMO_RL_SQSH:-${CONTAINER_DIR}/nemo-rl_${NEMO_RL_VERSION}.sqsh}"
NEMO_GYM_SQSH="${NEMO_GYM_SQSH:-${CONTAINER_DIR}/nemo-gym_${NEMO_GYM_VERSION}.sqsh}"
# ... and nemo-rl plus prebuilt Gym server venvs (scripts/00b_bake_gym_venvs.sh).
# Without it every job builds the Gym venvs at startup (minutes, needs PyPI).
NEMO_RL_BAKED_SQSH="${NEMO_RL_BAKED_SQSH:-${CONTAINER_DIR}/nemo-rl_${NEMO_RL_VERSION}-gymvenvs.sqsh}"
# The image training runs in: the baked one once it exists.
if [[ -z "${CONTAINER_SQSH:-}" ]]; then
  if [[ -f "${NEMO_RL_BAKED_SQSH}" ]]; then CONTAINER_SQSH="${NEMO_RL_BAKED_SQSH}"; else CONTAINER_SQSH="${NEMO_RL_SQSH}"; fi
fi
# Unpacked enroot container name for the interactive path (scripts/container.sh).
ENROOT_NAME="${ENROOT_NAME:-$(basename "${CONTAINER_SQSH}" .sqsh | tr -c 'A-Za-z0-9_\n-' '_')}"
# Where NeMo-RL lives inside the image.
NRL_CODE_ROOT="${NRL_CODE_ROOT:-/opt/nemo-rl}"
NRL_GYM_ROOT="${NRL_GYM_ROOT:-${NRL_CODE_ROOT}/3rdparty/Gym-workspace/Gym}"

# --- Policy model ------------------------------------------------------------
# What GRPO starts from. The recipe starts from the Lightning *SFT* checkpoint,
# which is not public; the public instruct model is used until you have one.
# Any HF-format checkpoint works here (a Megatron SFT export, another model):
#   POLICY_MODEL_DIR=/sadata/.../my-sft-hf bash scripts/04_train.sh
POLICY_HF_ID="${POLICY_HF_ID:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16}"
POLICY_MODEL_DIR="${POLICY_MODEL_DIR:-${WORK_ROOT}/hf/models/$(basename "${POLICY_HF_ID}")}"

# --- RL data -----------------------------------------------------------------
# The public Lightning RLVR blend (92,684 rows, 3.9 GB of NeMo Gym records;
# DAPO/Skywork math rows are placeholders restored by its fill_placeholders.py).
RL_BLEND_HF_ID="${RL_BLEND_HF_ID:-nvidia/Nemotron-RL-Lightning-Training-Blend}"
RL_RAW_DIR="${RL_RAW_DIR:-${WORK_ROOT}/hf/datasets/${RL_BLEND_HF_ID}}"
# rlvr.jsonl with the placeholders filled in (scripts/02_fetch_data.sh).
RL_FILLED_JSONL="${RL_FILLED_JSONL:-${RL_RAW_DIR}/filled/rlvr.jsonl}"
# The subset recipe for DATA_TAG and where its train/validation JSONL land.
RL_DATA_BLEND="${RL_DATA_BLEND:-${PROJECT_ROOT}/configs/data/${DATA_TAG}.json}"
[[ "${RL_DATA_BLEND}" == /* ]] || RL_DATA_BLEND="${PROJECT_ROOT}/${RL_DATA_BLEND}"
RL_DATA_DIR="${RL_DATA_DIR:-${RL_ROOT}/data/${DATA_TAG}}"

# --- Training ----------------------------------------------------------------
# NeMo-RL GRPO config. Relative paths are relative to this repo.
CONFIG_FILE="${CONFIG_FILE:-configs/rl/lightning35_1n8g.yaml}"
[[ "${CONFIG_FILE}" == /* ]] || CONFIG_FILE="${PROJECT_ROOT}/${CONFIG_FILE}"
RUN_DIR="${RUN_DIR:-${RL_ROOT}/runs/${RUN_NAME}}"
CKPT_DIR="${CKPT_DIR:-${RUN_DIR}/checkpoints}"
RUN_LOG_DIR="${RUN_LOG_DIR:-${RUN_DIR}/logs}"
# Persistent caches shared by every run: HF hub cache for anything a job still
# fetches, and the vLLM / Triton / Inductor compile caches (cold start of a
# 30B MoE with torch.compile is several minutes).
RL_CACHE_DIR="${RL_CACHE_DIR:-${RL_ROOT}/cache}"

# Weights & Biases: off unless WANDB_PROJECT is non-empty. The key is read from
# WANDB_CREDS_FILE (bare key, chmod 600, git-ignored) inside the container at
# run time; it never goes on a command line, into a script file or a log.
WANDB_PROJECT="${WANDB_PROJECT-lightning35-rl}"
WANDB_ENTITY="${WANDB_ENTITY:-harshadkunjir-nvidia}"
WANDB_CREDS_FILE="${WANDB_CREDS_FILE:-${PROJECT_ROOT}/.wandb_creds}"
# NGC API key for pulling from nvcr.io (bare nvapi-... key, chmod 600).
NGC_CREDS_FILE="${NGC_CREDS_FILE:-${PROJECT_ROOT}/.ngc_creds}"

# --- Enroot scratch ----------------------------------------------------------
# `enroot import` of a ~40 GB image needs large temporary space: node-local NVMe.
ENROOT_TEMP_PATH="${ENROOT_TEMP_PATH:-${SCRATCH_ROOT}/enroot-tmp}"

# Remember what the derived paths were computed from, for the guard above.
_ENV_SH_DATA_TAG="${DATA_TAG}"
_ENV_SH_RUN_NAME="${RUN_NAME}"

export PROJECT_ROOT WORK_ROOT RL_ROOT SCRATCH_ROOT
export SLURM_PARTITION SLURM_ACCOUNT SLURM_QOS GPUS_PER_NODE NNODES WALLTIME
export DATA_TAG RUN_NAME
export NEMO_RL_VERSION NEMO_GYM_VERSION NEMO_RL_IMAGE NEMO_GYM_IMAGE CONTAINER_DIR
export NEMO_RL_SQSH NEMO_GYM_SQSH NEMO_RL_BAKED_SQSH CONTAINER_SQSH ENROOT_NAME
export NRL_CODE_ROOT NRL_GYM_ROOT
export POLICY_HF_ID POLICY_MODEL_DIR
export RL_BLEND_HF_ID RL_RAW_DIR RL_FILLED_JSONL RL_DATA_BLEND RL_DATA_DIR
export CONFIG_FILE RUN_DIR CKPT_DIR RUN_LOG_DIR RL_CACHE_DIR
export WANDB_PROJECT WANDB_ENTITY WANDB_CREDS_FILE NGC_CREDS_FILE
export ENROOT_TEMP_PATH
export _ENV_SH_DATA_TAG _ENV_SH_RUN_NAME
