# ---------------------------------------------------------------------------
# Site overrides for env.sh. Copy to env.local.sh (git-ignored) on the cluster
# they describe:
#
#   cp env.local.example.sh env.local.sh && $EDITOR env.local.sh
#
# env.sh reads env.local.sh before its own defaults, so anything set here
# becomes the default for every script. Keep the VAR="${VAR:-value}" form:
# inline overrides (VAR=... bash scripts/...) then still win. Below: an
# air-gapped cluster; change the values to that cluster's.
# ---------------------------------------------------------------------------

# No internet: train offline, refuse the download steps (env.sh: AIRGAP).
AIRGAP="${AIRGAP:-1}"

# Shared parallel filesystem holding the bundle (images, model, data) and every
# run; must be visible at the same path on every node.
WORK_ROOT="${WORK_ROOT:-/lustre/projects/rl/llm-training-data}"
# Node-local NVMe (compile caches, enroot scratch). Must exist on every node.
SCRATCH_ROOT="${SCRATCH_ROOT:-/raid/${USER:-$(id -un)}}"

# Slurm. Set a value to "" to leave that flag off (e.g. no QoS on this cluster).
SLURM_PARTITION="${SLURM_PARTITION-gpu}"
SLURM_ACCOUNT="${SLURM_ACCOUNT-}"
SLURM_QOS="${SLURM_QOS-}"
# Anything else sbatch/srun need here, space-separated:
# SLURM_EXTRA_ARGS="${SLURM_EXTRA_ARGS:---reservation=rl}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NNODES="${NNODES:-2}"
# Pin nodes (Slurm --nodelist), e.g. "gpu-[01-02]"; empty = any.
NODELIST="${NODELIST:-}"

# W&B cannot be reached. Uncomment to log runs locally for a later `wandb sync`
# from a connected machine; TensorBoard is written in any case.
# export WANDB_MODE="${WANDB_MODE:-offline}"

# InfiniBand HCAs NCCL uses between nodes. env.sh's default names the connected
# cluster's ports; "" lets NCCL pick every active one. If the nodes differ in
# active ports (NCCL: "mixed local CollNet device counts"), list the compute
# HCAs: ls /sys/class/infiniband; cat /sys/class/infiniband/*/ports/1/{state,rate}
NCCL_IB_HCA="${NCCL_IB_HCA-}"
# NCCL_IB_HCA="${NCCL_IB_HCA-=mlx5_0,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_9,mlx5_10,mlx5_11}"
# Other interconnect settings reach every container (sbatch --export=ALL), e.g.:
# export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-ib0}"
