# GRPO post-training of Nemotron 3.5 Lightning with NeMo-RL + NeMo Gym

RL environment for **Nemotron 3.5 Lightning (30B-A3B, hybrid Mamba-Transformer MoE)** following the
[Nemotron Lightning 3.5 RL recipe](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/nemotron/lightning35/rl.md):
synchronous GRPO in **NeMo-RL** with verifiable rewards from **NeMo Gym** environments,
Megatron training backend, colocated vLLM rollouts. It runs on the H200 nodes of this Slurm cluster through
**enroot/squashfs + pyxis**, on one node now and on N nodes by changing `NNODES`. It is not tied to Lightning:
any Hugging Face causal LM that NeMo-RL's Megatron backend supports runs the same way (see [Other models](#other-models)).

It follows the conventions of the SFT project (`~/llm-modeling/sft-custom-llm`): one `env.sh` holding every path
and knob, numbered scripts, `DATA_TAG` / `RUN_NAME` driving all derived paths, images as `.sqsh` on `/sadata`,
nothing heavy on the login node.

It also runs on an **air-gapped cluster** with the same scripts: only steps 0–2 download anything; they run once
on a connected cluster, the results are copied over, and training runs fully offline there (`AIRGAP=1`). See
[Air-gapped clusters](#air-gapped-clusters).

---

## What you end up with

| Step | Script | Where | Internet | Time | Output |
|---|---|---|---|---|---|
| 0. Images | `scripts/00_build_containers.sh` | compute node, CPU | yes | ~30–40 min once | `nemo-rl_v0.8.0.sqsh`, `nemo-gym_v0.7.0.sqsh` |
| 0b. Gym venvs | `scripts/00b_bake_gym_venvs.sh` | compute node, CPU | yes | ~20–30 min once | `nemo-rl_v0.8.0-gymvenvs.sqsh` (what training runs in) |
| 1. Model | `scripts/01_fetch_model.sh` | compute node | yes | ~10 min | HF model, 62 GB |
| 2. Data | `scripts/02_fetch_data.sh` | compute node | yes | ~5 min | Lightning RLVR blend, placeholders restored (3.7 GB) |
| 3. Subset | `scripts/03_prepare_data.sh` | compute node, CPU | no | ~15 s | `rl/data/<DATA_TAG>/{train,validation}.jsonl`, `manifest.json` |
| 4. Train | `scripts/04_train.sh` | **login node** (submits) | no | — | GRPO run on 1..N nodes via `ray.sub` |
| 5. Gym check | `scripts/05_gym_check.sh` | compute node, CPU | yes | minutes | each environment's own tests, in the `nemo-gym` image |
| 6. Export | `scripts/06_export_hf.sh` | compute node | no | minutes | RL checkpoint → HF model |
| Air gap | `scripts/airgap_pack.sh`, `airgap_check.sh` | compute node, CPU | no | minutes | transfer bundle; its check on arrival ([Air-gapped clusters](#air-gapped-clusters)) |

Every heavy step refuses to run on the login node and prints the command that runs it on a compute node:

```bash
bash scripts/run_on_node.sh scripts/00_build_containers.sh          # attached (srun)
BATCH=1 bash scripts/run_on_node.sh scripts/00_build_containers.sh  # detached (sbatch), log in rl/logs/slurm/
GPUS=8 bash scripts/run_on_node.sh scripts/06_export_hf.sh
```

---

## Quickstart

```bash
cd /userhome/home/hkunjir/llm-modeling/llm-rl

# once (all done on this cluster already)
BATCH=1 bash scripts/run_on_node.sh scripts/00_build_containers.sh
BATCH=1 bash scripts/run_on_node.sh scripts/01_fetch_model.sh
BATCH=1 bash scripts/run_on_node.sh scripts/02_fetch_data.sh
bash scripts/run_on_node.sh scripts/00b_bake_gym_venvs.sh
DATA_TAG=smoke bash scripts/run_on_node.sh scripts/03_prepare_data.sh
DATA_TAG=small bash scripts/run_on_node.sh scripts/03_prepare_data.sh

# smoke test: 3 GRPO steps, 5 environments, one node (from the login node; it submits)
DATA_TAG=smoke CONFIG_FILE=configs/rl/lightning35_smoke.yaml bash scripts/04_train.sh
bash scripts/watch.sh <jobid>

# first real run: 11 environments, 2,816 prompts, one node
DATA_TAG=small bash scripts/04_train.sh
python3 tools/tb_scalars.py /sadata/hkunjir/llm-training-data/rl/runs/lightning35-grpo-small envs
```

Every value in `env.sh` can be overridden inline, and extra arguments to `04_train.sh` are NeMo-RL overrides:

```bash
DATA_TAG=small RUN_NAME=lr2e-6 bash scripts/04_train.sh policy.megatron_cfg.optimizer.lr=2e-6
DATA_TAG=small NNODES=2 bash scripts/04_train.sh grpo.num_prompts_per_step=64
DRY_RUN=1 DATA_TAG=small bash scripts/04_train.sh        # print sbatch + driver command only
```

---

## Versions

| | Used here | Recipe document | Why |
|---|---|---|---|
| NeMo-RL image | `nvcr.io/nvidia/nemo-rl:v0.8.0` | `nemo-rl:v0.4.0.nemotron_3_5_lightning` | latest release (Nov 2026); the recipe's tag was never published to nvcr.io |
| NeMo Gym image | `nvcr.io/nvidia/nemo-gym:v0.7.0` | — | latest release |
| Gym inside NeMo-RL | submodule at Gym `v0.7.0` (commit 1f8afc71) | — | NeMo-RL v0.8.0 pins exactly the Gym v0.7.0 tag, so the two images are a matched pair |
| Policy | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | Lightning SFT checkpoint | the SFT checkpoint is not public; see below |
| RL blend | `nvidia/Nemotron-RL-Lightning-Training-Blend` | `nvidia/Nemotron-3.5-Lightning-RL-Training-Blend` | the recipe's name does not exist on the Hub; this is the public blend the NeMo-RL Lightning guide uses |

Bump both images together (`NEMO_RL_VERSION`, `NEMO_GYM_VERSION` in `env.sh`): check which Gym tag the new
NeMo-RL pins (`git ls-tree <tag> 3rdparty/Gym-workspace/Gym`), re-run 00 and 00b, and diff
`configs/rl/base/` against the new release's `examples/nemo_gym/grpo_nanov3.yaml`.

**Starting checkpoint.** The recipe starts RL from the Lightning SFT checkpoint, which NVIDIA has not released.
The public `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` is the *finished* model (SFT + RL), so GRPO on it
exercises the whole pipeline but continues training an already-RL'd model. Point `POLICY_MODEL_DIR` at any
HF-format checkpoint to start from your own SFT instead (e.g. an export of an SFT run, see
[Other models](#other-models)).

---

## Storage layout

| | Path | Role |
|---|---|---|
| **PFS** (`/sadata`) | `$WORK_ROOT` = `/sadata/hkunjir/llm-training-data` | shared with the SFT project: images, HF models, datasets |
| | `$RL_ROOT` = `$WORK_ROOT/rl` | everything this project produces |
| **Node-local NVMe** | `$SCRATCH_ROOT` = `/raid/hkunjir` | image staging, compile caches (vLLM/Triton/Inductor), enroot copies |
| **Code** | `$PROJECT_ROOT` = this repo | mounted read-only into every container |

```
/sadata/hkunjir/llm-training-data/                       <- $WORK_ROOT
├── containers/
│   ├── nemo-rl_v0.8.0.sqsh (+ .info)                    00: as pulled
│   ├── nemo-rl_v0.8.0-gymvenvs.sqsh (+ .info)           00b: + prebuilt Gym venvs  <- $CONTAINER_SQSH
│   └── nemo-gym_v0.7.0.sqsh (+ .info)                   00: standalone Gym
├── hf/
│   ├── models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/               $POLICY_MODEL_DIR
│   └── datasets/nvidia/Nemotron-RL-Lightning-Training-Blend/            $RL_RAW_DIR
│       ├── rlvr.jsonl, fill_placeholders.py, README.md                  as published
│       └── filled/rlvr.jsonl, agent_stats.json                          $RL_FILLED_JSONL
└── rl/                                                  <- $RL_ROOT
    ├── data/<DATA_TAG>/{train,validation}.jsonl, manifest.json          $RL_DATA_DIR
    ├── runs/<RUN_NAME>/                                                 $RUN_DIR
    │   ├── run_info.json            what the run started from
    │   ├── checkpoints/step_N/      $CKPT_DIR
    │   ├── logs/exp_NNN/            NeMo-RL logs, tensorboard, Gym rollouts (per attempt)
    │   └── slurm/<jobid>.out, <jobid>-logs/ray-driver.log, ray-head.log, ...
    ├── cache/hf, cache/megatron     HF cache; the one-off HF -> Megatron conversion of the policy
    └── logs/slurm/                  logs of run_on_node.sh BATCH=1 jobs
```

---

## Step 0 — Images

`00_build_containers.sh` pulls both images with `enroot import` on node-local NVMe and copies the `.sqsh` to
`/sadata`. The NGC key is read from `.ngc_creds` into a throw-away enroot config directory, so
`~/.config/enroot` is never touched and the key never appears on a command line or in a log.

`00b_bake_gym_venvs.sh` adds the NeMo Gym server venvs to the NeMo-RL image. Every Gym environment runs in
its own uv venv; the release image ships none (its `NEMO_GYM_PREFETCH_CONFIGS` build arg is empty), so
without this each job would spend minutes building them from PyPI/GitHub on every node. It runs exactly the
command NeMo-RL's Dockerfile runs for `NEMO_GYM_PREFETCH_CONFIGS` (`examples/nemo_gym/prefetch_venvs.py`, same
uv settings) for every self-contained environment this project knows, then re-squashes the container with
`enroot export`. `env.sh` picks the baked image automatically once it exists. An environment added later still
works without re-baking; its venv is just built at job start.

---

## Step 1 — Model

`01_fetch_model.sh` downloads `POLICY_HF_ID` with the `hf` CLI into `$WORK_ROOT/hf/models/<name>` and checks
every shard listed in the index is present. Lightning: 52 layers (Mamba-2, attention, MoE), hidden 2688, 128
routed experts (top-6), one MTP layer, 131k vocab, 262k context.

The first training job converts the HF weights to a Megatron checkpoint under `rl/cache/megatron` (shared, so
every node of a multi-node job reads the same one) and reuses it afterwards.

---

## Step 2 — The RL blend

`02_fetch_data.sh` downloads `nvidia/Nemotron-RL-Lightning-Training-Blend` (92,684 NeMo Gym records, ordered
easy → hard by profiled pass rate) and runs the blend's own `fill_placeholders.py` (isolated: `python -I`, its
own uv env), which restores the 2,746 math rows that only point into `BytedTsinghua-SIA/DAPO-Math-17k` and
`Skywork/Skywork-OR1-RL-Data`. It ends by printing rows per Gym agent (`filled/agent_stats.json`).

Every row names its environment in `agent_ref.name`. What each one needs decides where it can run:

| Environments | Rows | Reward from | Runs on |
|---|---:|---|---|
| `math_with_judge` (judge off), `code_gen`, `mcqa`, `instruction_following`, `structured_outputs_v3`, `calendar`, tool use ×3 (`single_step…`, `swe_pivot…`, `toolcall_schema…`), `citation_format`, `freeform_formatting` | 69,907 (75%) | local verifiers: math-verify, unit tests, schema checks, argument comparison | any node, here |
| `genrm_simple_agent` (+`_reasoning_off`) | 11,070 | GenRM judge (`Nemotron-3-Ultra-550B-A55B-GenRM`, 8×TP8 in the reference run) | needs judge nodes |
| `abstention`, `multichallenge` | 8,304 | LLM judge (`Qwen3-235B-A22B` in the reference run) | needs judge nodes |
| `jailbreak_*` | 3,403 | safety judge (`Nemotron-Content-Safety-Reasoning-4B`) | needs a judge GPU |

The recipe document's six environments are all self-contained; of them, `workplace_assistant` has no rows in
the public blend and the blend's structured-output rows use `structured_outputs_v3` rather than
`structured_outputs_json`. `tools/prepare_rl_data.py` knows every agent and refuses one whose judge or sandbox
is not available (list it under `"allow_needs"` once it is served).

---

## Step 3 — Subsets (`DATA_TAG`)

`configs/data/<DATA_TAG>.json` picks agents, rows per agent, a validation hold-out and filters;
`03_prepare_data.sh` writes `train.jsonl` / `validation.jsonl` (rows as published minus the stale
`_ng_task_index`/`_ng_rollout_index`, agents interleaved, seeded) and
a `manifest.json` with the counts and the exact Gym `config_paths` those agents need. Training loads only
those environments.

| `DATA_TAG` | Agents | Train / val | Filters |
|---|---|---:|---|
| `smoke` | the recipe's 5 present in the blend | 160 / 20 | prompt ≤ 2k tokens, profiled pass rate in [0.1, 0.9] |
| `small` | all 11 self-contained | 2,816 / 176 | prompt ≤ 8k tokens, pass rate in [0.05, 0.95] |

The pass-rate filter drops prompts the profiling model always or never solved: under GRPO they give every
rollout the same reward, hence zero advantage. Add a file for a bigger subset (`"agents": {"…": "all"}` takes
every eligible row).

---

## Step 4 — Training

```bash
DATA_TAG=smoke CONFIG_FILE=configs/rl/lightning35_smoke.yaml bash scripts/04_train.sh
DATA_TAG=small bash scripts/04_train.sh
```

`04_train.sh` runs on the login node: it checks the inputs, records the run (`run_info.json`), and submits
`scripts/rl_job.sbatch`, which checks every node (8 GPUs visible, none busy outside Slurm) and hands over to
**NeMo-RL's own `ray.sub`** (vendored from v0.8.0). `ray.sub` starts a Ray head and workers in pyxis
containers on all allocated nodes and runs the GRPO driver
(`/opt/nemo-rl/examples/nemo_gym/run_grpo_nemo_gym.py`) on the head. The same path serves 1 and N nodes.

### Configs

`configs/rl/` (layered with NeMo-RL's `defaults:` inheritance, later wins):

1. `base/grpo_nanov3.nemo-rl-v0.8.0.yaml` — NeMo-RL v0.8.0's Nano3 GRPO + Gym config, vendored unchanged. The
   Nemotron Lightning recipe is derived from it (same structure, same environment list).
2. `lightning35_1n8g.yaml` — the Lightning recipe's values on one 8×H200 node (the default `CONFIG_FILE`).
3. `lightning35_1n8g_32k.yaml` — the same at 32k tokens with context parallel 2: the recommended
   single-node config (math and code rollouts mostly do not fit in 16k; see Status).
4. `lightning35_smoke.yaml` — 3 steps, 8×8 rollouts, 8k tokens, weights-only save.
5. `lightning35_recipe_32n.yaml` — the recipe at its published scale (32 nodes).
6. Launcher overrides (model, data, Gym environments, output dirs, `NNODES`, W&B), then yours.

What stays the recipe's and what is resized for one node:

| | Recipe (32 × 8 GPU) | `lightning35_1n8g` (1 × 8 H200) | `_32k` |
|---|---|---|---|
| Algorithm | GRPO, sync, leave-one-out baseline, reward normalisation, no overlong filtering | same | same |
| Loss | clip 0.2 / 0.28, on-policy KL approx., IS correction, TIS (5, min 0.2), token-level, KL penalty 0 | same | same |
| Optimizer | Adam lr 4e-6 constant, 10 warm-up steps from 4e-7, wd 0, β 0.9/0.999, clip 1.0 | same | same |
| MoE / MTP | router frozen, aux-loss-free, fp32 router; MTP head trained (depth 5, ×0.3, detached) | same | same |
| Prompts × generations | 512 × 16 = 8,192 per step | 32 × 16 = 512 | same |
| Max sequence | 73,728 | 16,384 | 32,768 |
| Megatron TP / CP / EP / PP | 4 / 4 / 16 / 1, SP | 2 / 1 / 8 / 1, SP | 2 / 2 / 8 / 1, SP |
| vLLM | TP 4, 0.5 memory, colocated | TP 4, 0.5 memory, colocated | same |
| Validation | every 5 steps | every 10 steps and at the end | same |
| Checkpoints | every 10 steps, keep all | every 10 steps, keep best 3 (368 GB each with optimizer state) | same |

### Multi-node

```bash
DATA_TAG=small NNODES=2 bash scripts/04_train.sh grpo.num_prompts_per_step=64
```

`NNODES` sets the allocation and `cluster.num_nodes`. Megatron keeps TP2/EP8 inside a node and data parallelism
grows across nodes; vLLM gets more replicas. Scale `grpo.num_prompts_per_step` with the node count
(`train_global_batch_size` follows). For long rollouts (the recipe's 73k tokens) switch to
`lightning35_recipe_32n.yaml`'s parallelism (TP4, CP4, EP16). The node check, shared Megatron conversion and
node-local compile caches are already multi-node safe. Between nodes NCCL uses the HCAs in `NCCL_IB_HCA`
(`env.sh`: this cluster's eight 400G compute HCAs; empty lets NCCL pick, see Known issues).

**Choosing nodes.** `NODELIST` (in `env.sh`, or inline) pins jobs to nodes with Slurm's `--nodelist`; empty
means any node of the partition:

```bash
NODELIST=exp-blr-dgxh200-03 DATA_TAG=small bash scripts/04_train.sh            # this node
NODELIST='exp-blr-dgxh200-[02-03]' NNODES=2 DATA_TAG=small bash scripts/04_train.sh   # these two
```

`04_train.sh` refuses a list longer than `NNODES` (Slurm would allocate every listed node); a shorter list
is fine, and Slurm adds the rest. `run_on_node.sh` uses the first listed node for its one-node steps. A node
that has not run this image before spends ~2 min unpacking it, and its vLLM/Triton compile caches (on
`/raid`) start cold.

To add judge-based environments later (GenRM, the LLM judges), serve the judge models on extra nodes and
point the environments at them, as NeMo-RL's `examples/nemo_gym/nemotron-3.5-lightning/lightning35_launch.sh`
does for the 86-node reference run; then list the agents' needs under `"allow_needs"` in the data config.

### Resume, W&B, interactive

- **Resume.** Resubmitting the same command continues from the latest checkpoint in `CKPT_DIR`. A run is tied
  to its data and starting model; a mismatch is refused (`RL_ADOPT_RUN=1` to override).
- **Time-boxed jobs.** With `WALLTIME=HH:MM:SS`, also pass
  `'checkpointing.checkpoint_must_save_by="00:HH:MM:SS"'` about 25–30 min shorter (setup ~4 min, final
  save ~3 min, plus one step of margin): the run saves and exits cleanly, and the next submission resumes.
  A full checkpoint of this model is 368 GB; `keep_top_k: 3` keeps ~1.1 TB per run.
- **W&B** is on when `WANDB_PROJECT` is set (default `lightning35-rl`, entity `harshadkunjir-nvidia`;
  `WANDB_PROJECT=` turns it off). The key is read from `.wandb_creds` *inside the container* at run time, so
  it is never in the job environment, the driver script or a log. TensorBoard is always written under
  `logs/exp_NNN/`.
- **Metrics in the terminal.** `tools/tb_scalars.py` reads those TensorBoard files with the standard library
  only (login node is fine, it is instant):
  ```bash
  python3 tools/tb_scalars.py $RUN_DIR            # per step: reward, KL error, gen. length, truncation, val accuracy
  python3 tools/tb_scalars.py $RUN_DIR envs       # mean reward per Gym environment per step (train + validation)
  python3 tools/tb_scalars.py $RUN_DIR -m 'mtp_1_acceptance|grad_norm'   # any tags; `tags` lists them all
  ```
  With the 1-node config, `logs/exp_NNN/train_data_step*.jsonl` also holds every rollout (environment,
  reward, real length in `input_lengths`, `token_ids` padded to the max length; the text field is empty).
  Which metrics to watch and what healthy values look like: [docs/rl_metrics.md](docs/rl_metrics.md).
- **Interactive.** `INTERACTIVE=1 bash scripts/04_train.sh` starts the Ray cluster with no driver;
  `bash $RUN_DIR/<jobid>-attach.sh` opens a shell in the head container, where
  `bash $RUN_DIR/driver_command.sh` starts training by hand.

---

## Other models

Nothing in the pipeline is Lightning-specific except `configs/rl/lightning35_*.yaml`:

```bash
POLICY_HF_ID=Qwen/Qwen3-30B-A3B-Instruct-2507 bash scripts/run_on_node.sh scripts/01_fetch_model.sh
POLICY_MODEL_DIR=$WORK_ROOT/hf/models/Qwen3-30B-A3B-Instruct-2507 RUN_NAME=qwen3-30b-small DATA_TAG=small \
  CONFIG_FILE=configs/rl/<your-config>.yaml bash scripts/04_train.sh
```

A new model's config typically starts from `base/grpo_nanov3.nemo-rl-v0.8.0.yaml` (or another NeMo-RL
recipe under `/opt/nemo-rl/examples/configs/recipes/llm/`) and sets parallelism, the MoE block (drop
`mtp_*` for models without MTP), the vLLM reasoning/tool parsers matching its chat template, and sequence
length. Your own SFT checkpoint is just another HF directory in `POLICY_MODEL_DIR`.

---

## Air-gapped clusters

For a cluster with no internet (e.g. the RBI cluster). Only steps 0–2 (images, Gym venvs, model, blend) download
anything: they run once on a connected cluster (this one), the results are copied over, and everything else runs
there with the same scripts, on 1..N nodes. What the air-gapped cluster needs: Slurm with pyxis + enroot, a
parallel filesystem seen by every node, node-local scratch, `python3` (the tools use only the standard library),
an NVIDIA driver that runs the CUDA 13 image (tested with 580.178), and 8 GPUs per node with H200-class memory
(141 GB) for the configs as they are.

### 1. Connected side: prepare, rehearse, pack

```bash
# steps 0-3 as in the Quickstart: images, baked Gym venvs, model, blend, DATA_TAG subsets
# rehearsal (optional, recommended after any change): a real run whose containers have no DNS
AIRGAP=1 AIRGAP_REHEARSAL=1 NNODES=1 DATA_TAG=smoke CONFIG_FILE=configs/rl/lightning35_smoke.yaml \
  RUN_NAME=airgap-rehearsal bash scripts/04_train.sh
# the bundle: file list, checksums, code tarball (no files are copied)
bash scripts/run_on_node.sh scripts/airgap_pack.sh
```

`airgap_pack.sh` writes `$RL_ROOT/airgap-bundle/`: `files.txt` (every path to move, relative to `WORK_ROOT`),
`SHA256SUMS`, `SIZES`, `bundle_info.txt` and `code.tar.gz` (this repo without `.ngc_creds`, `.wandb_creds`,
`env.local.sh` or git metadata; the script refuses to finish if any of them slipped in). It contains:

| | Path under `WORK_ROOT` | Size |
|---|---|---:|
| training image with baked Gym venvs | `containers/nemo-rl_v0.8.0-gymvenvs.sqsh` | 84.5 GB |
| policy model | `hf/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/` | 65.9 GB |
| filled RL blend (to build new subsets offline) | `hf/datasets/.../filled/rlvr.jsonl` | 3.9 GB |
| built subsets | `rl/data/*/` | 0.2 GB |
| the bundle files, code | `rl/airgap-bundle/` | < 1 MB |
| **total** | 40 files | **~155 GB (144 GiB)** |

Checksumming takes ~1 min on a compute node (16 parallel `sha256sum`). Another model or your own SFT export
goes along with `EXTRA_PACK="hf/models/<dir>"`. Not included: the plain `nemo-rl`/`nemo-gym` images (only for
re-baking and `05_gym_check.sh`, which need the internet anyway), caches, runs, checkpoints.

### 2. Transfer

Keep the paths relative to `WORK_ROOT`; the root itself may differ on the other side:

```bash
rsync -a --files-from=$RL_ROOT/airgap-bundle/files.txt $WORK_ROOT/ <dest WORK_ROOT>/     # mounted destination
tar -C $WORK_ROOT -cf - -T $RL_ROOT/airgap-bundle/files.txt | split -b 500G - <media>/rl-bundle.tar.   # media
cat rl-bundle.tar.* | tar -C <WORK_ROOT> -xf -                                            # ...and back
```

Do not copy the repository directory itself: it holds the NGC and W&B keys. `code.tar.gz` is the clean copy.

### 3. Air-gapped side: unpack, configure, check, train

```bash
tar -xzf <WORK_ROOT>/rl/airgap-bundle/code.tar.gz -C <code dir> && cd <code dir>/llm-rl
cp env.local.example.sh env.local.sh      # AIRGAP=1, WORK_ROOT, SCRATCH_ROOT, Slurm partition/account/QoS, nodes
bash scripts/run_on_node.sh scripts/airgap_check.sh          # checksums, env.sh -> files, partition, pyxis, scratch
GPUS=8 QUICK=1 bash scripts/run_on_node.sh scripts/airgap_check.sh   # + GPUs and driver (sizes only)
DATA_TAG=small CONFIG_FILE=configs/rl/lightning35_1n8g_32k.yaml NNODES=2 bash scripts/04_train.sh grpo.num_prompts_per_step=64
```

`env.local.sh` (git-ignored, read by `env.sh` before its defaults) holds everything site-specific, so the
scripts and configs stay as they are. Partition, account and QoS can be set to `""` to leave the flag off;
`SLURM_EXTRA_ARGS` adds anything else the site needs (`--reservation=...`). `NCCL_IB_HCA` names the HCAs NCCL
uses between nodes: the template leaves it empty (NCCL picks); list the compute HCAs if the nodes differ in
active ports. Other `NCCL_*` settings exported there reach every container. New subsets are built there as
usual (`03_prepare_data.sh` reads the copied blend). The first job on each node unpacks the image (~2 min) and
the first job overall converts the model to Megatron format once (`rl/cache/megatron`).

### What `AIRGAP=1` changes

| A job would otherwise reach | Handled by |
|---|---|
| **PyPI**: Gym re-runs `uv venv` + `uv pip install` in every server venv at each start, baked or not | `++env.nemo_gym.skip_venv_if_present=true` with the baked image (also on connected runs: faster start); `UV_OFFLINE=1`; `AIRGAP=1` refuses an image without baked venvs |
| **nltk.org**: `instruction_following` downloads `punkt_tab` at each start — the image's copy in `/root/nltk_data` is not on nltk's path for the non-root pyxis user, whose `$HOME` is empty | `NLTK_DATA=/root/nltk_data` (also on connected runs) |
| **Hugging Face hub**: lookups around the local model and tokenizer | `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE` |
| **W&B** | off; `WANDB_MODE=offline` logs the run under `logs/exp_NNN/wandb/` for a later `wandb sync`. TensorBoard and `tools/tb_scalars.py` work as always |
| FlashInfer kernel downloads | none needed: the image ships `flashinfer-cubin` and `flashinfer-jit-cache` |
| Download steps 00, 00b, 01, 02, 05 | refuse with what to do instead (01 only checks the copied model) |

Environments whose venvs are not in the image cannot be added offline: bake them on the connected side and move
the image again. `GYM_BAKE=all FORCE=1 bash scripts/run_on_node.sh scripts/00b_bake_gym_venvs.sh` also bakes
the judge- and sandbox-based environments (their judge models must then be served on the air-gapped cluster too).
`AIRGAP_REHEARSAL=1` is how to prove a change still needs nothing from outside: `rl_job.sbatch` mounts a
`resolv.conf` with no usable name server and a `hosts` file with only the allocated nodes into every container,
so cluster traffic works and any internet lookup fails. Both rehearsals (1 node, and 2 nodes run from the
bundle exactly as above) passed: see [Status](#status).

---

## Known issues (all handled here)

Found while bringing this up on req-709 and req-733 (multi-node, air-gap rehearsals); listed because the
symptoms point nowhere near the cause.

| Symptom | Cause | Where it is handled |
|---|---|---|
| `enroot import` of `nemo-rl:v0.8.0` never finishes; two layers restart forever | `enroot.conf` caps a layer transfer at 1200 s; the image has 20.8 GB and 13.1 GB layers and nvcr.io gives ~10–15 MB/s per connection | `00_build_containers.sh` sets `ENROOT_TRANSFER_TIMEOUT=7200` |
| Ray/uv/Gym fail writing under `/opt` or `$HOME` in the job | `enroot.conf` sets `ENROOT_ROOTFS_WRITABLE=no`, so pyxis containers are read-only | `ray.sub` gets `--container-writable` through its one local change (`EXTRA_SRUN_ARGS`) |
| vLLM: `Failed to load module 'nano_v3_reasoning_parser' … No such file` | the plugin path in NeMo-RL's configs is relative and resolved against the Ray worker's cwd, which under `ray.sub` is the submit dir (the run dir), not `/opt/nemo-rl` | absolute path in `lightning35_1n8g.yaml` |
| `ValueError: Expected one _ng_task_index per prompt group` after the first rollouts | the public blend's rows still carry `_ng_task_index`/`_ng_rollout_index` from NVIDIA's profiling; Gym reserves both and synchronous GRPO groups by them (the upstream run is async, whose collector overwrites them) | `prepare_rl_data.py` drops them |
| Every job builds Gym venvs for minutes | the release image ships none | `00b_bake_gym_venvs.sh` |
| Gym servers still run `uv venv` + `uv pip install` (a PyPI resolve) in the baked venvs at every start; offline this fails | Gym's `skip_venv_if_present` defaults to false | `04_train.sh` sets `++env.nemo_gym.skip_venv_if_present=true` with the baked image |
| First 2-node job dies at Megatron init: `ncclSystemError … Detected mixed local CollNet device counts across ranks (min 9, max 10)` | NCCL takes every active IB port; next to the eight 400G compute HCAs each node has 200G storage ports, and one of those (`mlx5_7`) is down on one node, so the nodes disagree | `NCCL_IB_HCA` in `env.sh` = the eight compute HCAs (`=mlx5_0,3,4,5,6,9,10,11`) |
| `instruction_following` silently downloads nltk `punkt_tab` at every start; offline it cannot | the image has it in `/root/nltk_data`, but pyxis runs as you with an empty `$HOME`, and nltk only searches `/root/nltk_data` for root | `04_train.sh` exports `NLTK_DATA=/root/nltk_data` |
| `[ERROR] 'loss' is part of …OutputWithPast.__init__'s signature, but not documented` (many) at worker start | transformers docstring checks in the Megatron worker venv | harmless, ignore |
| `Error in GPU monitoring collection loop` / `Error during policy shutdown: sys.meta_path is None` at the very end | interpreter shutdown ordering | harmless, the job exits 0 |

---

## Status

Tested 2026-11-29/30 on req-709 (exp-blr-dgxh200-02, 8× H200; that allocation has since been replaced
by req-733, 2 nodes, which `env.sh` now uses):

- Images pulled (`nemo-rl_v0.8.0.sqsh` 77 GB, `nemo-gym_v0.7.0.sqsh` 25 GB; squashfs is uncompressed on
  this cluster) and baked (`nemo-rl_v0.8.0-gymvenvs.sqsh`, +2.5 GB of Gym venvs, 6.5 min).
- Model and blend downloaded; 2,746 placeholder rows restored; `smoke` and `small` built.
- **Smoke run (job 9015): 3/3 GRPO steps, validation, checkpoint, exit 0 in 15.5 min** — 8 prompts × 8
  rollouts on 5 environments, 8k tokens:

  | step | avg reward | gen. KL error | mean gen. length | step time |
  |---:|---:|---:|---:|---:|
  | 1 | 0.500 | 0.0044 | 5,271 | 239 s (incl. first-step compile) |
  | 2 | 0.297 | 0.0030 | 5,251 | 139 s |
  | 3 | 0.328 | 0.0034 | 6,366 | 236 s (incl. 35 s save) |

  Validation at step 3 (20 prompts): 0.35 — instruction_following 3/4, code_gen 2/4, mcqa 1/4,
  structured_outputs 1/4, math 0/4 (long reasoning against the 8k cap). Generation-vs-training KL error
  stays at ~0.003–0.004, i.e. vLLM and Megatron agree on the policy (refit and the MTP/MoE settings are
  consistent). Throughput: generation ~1,000 tokens/s/GPU, training ~3,100–3,500 tokens/s/GPU. The
  weights-only checkpoint (62 GB) and the one-off HF → Megatron conversion (62 GB, `rl/cache/megatron`) are in place.
  W&B: `harshadkunjir-nvidia/lightning35-rl`.
- Start-up: Ray head 22 s once the image is unpacked on the node (~2 min the first time), Gym's 16
  servers ready in under a minute from the baked venvs.

- **First real run (job 9046, 2026-11-30): `small` × `lightning35_1n8g`, 2 h wall-clock, 13 GRPO steps,
  exit 0 in 1 h 35 min** — 32 prompts × 16 rollouts on 11 environments, 16k tokens, launched as
  ```bash
  DATA_TAG=small WALLTIME=02:00:00 bash scripts/04_train.sh \
      'checkpointing.checkpoint_must_save_by="00:01:30:00"' grpo.val_at_start=true
  ```
  `checkpoint_must_save_by` (DD:HH:MM:SS, counted from the start of the training loop, i.e. after the
  ~3.5 min setup) makes NeMo-RL save and stop once the next step would cross it, so a time-boxed job ends
  with a checkpoint instead of being killed. It stopped after step 13 as planned.

  | | |
  |---|---|
  | validation (176 prompts × 4) | 0.571 at step 0 → 0.575 at step 10 (flat: 10 steps at lr 4e-6 on an already-RL'd model) |
  | train reward per step | 0.41–0.62, no trend yet (each environment gets only 1–7 prompts per step) |
  | gen. KL error / grad norm | 0.003–0.006 / 0.11–0.20 throughout — stable |
  | step time | 290–430 s; 724 s with validation + checkpoint |
  | throughput (per GPU) | generation ~3,100 tokens/s, training ~6,500 tokens/s |
  | MTP head acceptance (depth 1) | 80–85 % |
  | checkpoints | `step_10`, `step_13`: 368 GB each (weights + optimizer); save is async, 45–150 s blocking |
  | logs | 4.7 GB, mostly `train_data_step*.jsonl` (~380 MB/step) |

  `python3 tools/tb_scalars.py <run dir> envs` gives the per-environment tables.
  **At 16k tokens, math and code_gen give no training signal:** 100 % of math and 88–100 % of code_gen
  rollouts hit the length cap mid-reasoning and score 0 (validation 0.05–0.16), while the other nine
  environments finish well inside it (tool-use answers are 0.1–1.6k tokens). The recipe runs 73,728 tokens.
  → fixed by the 32k config below.
- **32k test (job 9051, 2026-11-30): `small` × `lightning35_1n8g_32k` (CP=2), 6 GRPO steps, exit 0 in
  1 h 11 min**, same seed and data order as job 9046, so steps 1–6 saw the same prompts:
  ```bash
  DATA_TAG=small CONFIG_FILE=configs/rl/lightning35_1n8g_32k.yaml RUN_NAME=lightning35-grpo-small-32k \
  WALLTIME=01:30:00 bash scripts/04_train.sh grpo.max_num_steps=6 grpo.val_at_start=true \
      grpo.val_at_end=false 'checkpointing.checkpoint_must_save_by="00:01:10:00"'
  ```

  | steps 1–6, same prompts | 16k, CP1 (9046) | 32k, CP2 (9051) |
  |---|---:|---:|
  | validation at step 0 | 0.571 | **0.619** |
  | train reward (mean) | 0.490 | **0.577** |
  | rollouts cut off at the cap | 25 % | 14 % |
  | math: reward / cut off | 0.03 / 80 % | **0.15** / 64 % |
  | code_gen: reward / cut off | 0.07 / 89 % | **0.28** / 65 % |
  | calendar: reward / cut off | 0.48 / 38 % | 0.71 / 6 % |
  | instruction_following: reward / cut off | 0.72 / 21 % | 0.90 / 1 % |
  | code_gen validation | 0.08 | 0.30 |
  | step time | ~330 s | ~525 s (generation 309 s, training 135 s) |
  | peak GPU memory | 125–131 GiB | **109–112 GiB** |
  | gen. KL error / grad norm | 0.004–0.006 / 0.12–0.20 | 0.004–0.005 / 0.09–0.13 |

  32k with CP=2 uses *less* memory per GPU than 16k with CP=1, and every environment now has
  rollouts that finish. Math and code still run out at 32k in ~65 % of rollouts (their p90 is at the
  cap), so they would gain further from 64k+ (CP=4, or the second node). Per-environment rows come
  from `tools/rollout_stats.py <run dir> --steps 1-6` (reads the rollout dumps — run it on a node).
  Checkpoint `step_6` (368 GB) is in `rl/runs/lightning35-grpo-small-32k`; resubmitting the command
  without `grpo.max_num_steps`/`val_*` continues it.

- **Air-gap rehearsals (2026-12-09)**: smoke runs whose containers had no DNS (`AIRGAP_REHEARSAL=1`) and
  empty HF / Megatron caches, so every internet access and every one-off conversion had to work offline:

  | | 1 node (job 9575) | 2 nodes, from the bundle (job 9584) |
  |---|---|---|
  | set-up | this repo, `AIRGAP=1 WANDB_MODE=offline` | as on the air-gapped cluster: bundle under another `WORK_ROOT` (hardlinked), `code.tar.gz` unpacked, `env.local.sh`, a clean shell |
  | result | 3/3 steps, validation, checkpoint, exit 0 in 20 min | 3/3 steps, validation, checkpoint, exit 0 in 15 min |
  | validation (20 prompts) | 0.40 | 0.45 |
  | step time | 306 / 160 / 270 s | 294 / 88 / 157 s |
  | network attempts in any log | none | none |

  Every environment scored (instruction_following 0.75–1.0 with `punkt_tab` from the image), the Gym servers
  started from the baked venvs without touching uv, the HF → Megatron conversion ran offline, and W&B offline
  mode wrote its run under `logs/exp_001/wandb/`. On the copy, `airgap_check.sh` verified 40 files / 144 GiB
  in 58 s; 00, 00b, 02 (download part) and 05 refused; `03_prepare_data.sh` rebuilt `smoke` byte for byte.
  The first 2-node attempt (job 9579) is where the NCCL HCA mismatch in Known issues showed up; with
  `NCCL_IB_HCA` set, the 2-node smoke also counts as the first multi-node run.

Not run yet: a multi-node run beyond the 2-node smoke, `05_gym_check.sh`, `06_export_hf.sh`.

---

## Repository layout

```
env.sh                               every path and knob
env.local.example.sh                 template for env.local.sh: one cluster's overrides (air-gapped: AIRGAP=1, paths, Slurm)
configs/
  rl/base/grpo_nanov3.nemo-rl-v0.8.0.yaml   NeMo-RL v0.8.0's Nano3 GRPO+Gym config (vendored)
  rl/lightning35_1n8g.yaml           the recipe on one 8xH200 node, 16k tokens (default)
  rl/lightning35_1n8g_32k.yaml       same at 32k tokens with context parallel 2 (recommended on 1 node)
  rl/lightning35_smoke.yaml          3-step smoke test
  rl/lightning35_recipe_32n.yaml     the recipe at 32 nodes
  data/{smoke,small}.json            DATA_TAG subsets of the blend
scripts/
  run_on_node.sh                     run any step on a compute node (srun, or sbatch with BATCH=1)
  common.sh                          login-node guard, throw-away enroot credentials
  container.sh, quiet.rc             enroot wrapper for one-node steps (bake, check, export, shell)
  00_build_containers.sh             nvcr.io -> nemo-rl / nemo-gym .sqsh
  00b_bake_gym_venvs.sh              nemo-rl .sqsh + prebuilt Gym venvs
  01_fetch_model.sh                  HF policy model
  02_fetch_data.sh                   Lightning RLVR blend + fill_placeholders.py
  03_prepare_data.sh                 DATA_TAG subset + manifest
  04_train.sh                        submit a GRPO run (login node)
  rl_job.sbatch                      batch script: per-node checks, then ray.sub
  ray.sub                            NeMo-RL v0.8.0's Ray-on-Slurm launcher (+ EXTRA_SRUN_ARGS hook)
  05_gym_check.sh                    Gym environments' own tests in the nemo-gym image
  06_export_hf.sh                    RL checkpoint -> HF
  watch.sh                           follow a training job
  airgap_pack.sh                     connected side: file list, checksums, code tarball for the air-gapped cluster
  airgap_check.sh                    air-gapped side: bundle intact, env.sh resolves, Slurm/pyxis/enroot/scratch/GPUs
tools/
  prepare_rl_data.py                 blend stats; subset build; agent -> Gym config map
  tb_scalars.py                      run metrics (overall, per environment) from TensorBoard logs
  rollout_stats.py                   per-environment reward / cut-off rate / length from rollout dumps
docs/
  rl_metrics.md                      which metrics say a run is learning, stable and fast
```

## References

- [Nemotron Lightning 3.5 RL recipe](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/nemotron/lightning35/rl.md) ·
  [recipe config](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/lightning35/stage2_rl/config/default.yaml)
- [NeMo-RL Lightning guide](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/models/nemotron/nemotron-3.5-lightning.md) ·
  [GRPO](https://docs.nvidia.com/nemo/rl/latest/guides/grpo.html) · [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym)
- [RL blend](https://huggingface.co/datasets/nvidia/Nemotron-RL-Lightning-Training-Blend) ·
  [model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)
