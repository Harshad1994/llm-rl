# Reading a GRPO run: which metrics matter

RL has no single "loss goes down" number. Judge a run on three questions, each with its own metrics:

1. **Is the model getting better?** Validation reward per environment, over many steps.
2. **Is training getting a usable learning signal?** The share of prompt groups with mixed rewards, truncation,
   entropy, and how closely vLLM and Megatron agree.
3. **Is it fast enough?** Step time broken into phases, and tokens per second per GPU.

Metric names below are the TensorBoard / W&B tags NeMo-RL v0.8.0 logs. Print them from the terminal with:

```bash
python3 -I tools/tb_scalars.py $RUN_DIR                 # one row per step: reward, KL error, length, truncation, val accuracy
python3 -I tools/tb_scalars.py $RUN_DIR envs            # mean reward per environment per step (train + validation)
python3 -I tools/tb_scalars.py $RUN_DIR -m 'REGEX'      # any tags; `tags` lists them all
python3 -I tools/rollout_stats.py $RUN_DIR --steps 1-6  # per environment: reward, share > 0, cut-off rate, length (on a node)
```

The example numbers come from `lightning35-grpo-small-32k` (job 9051: `small` data, `lightning35_1n8g_32k.yaml`,
one node, 6 steps).

---

## 1. Is the model getting better?

### Primary: validation reward per environment

- **`validation/<agent>/reward/mean`**: average score per environment on the 16 held-out prompts per environment
  (`validation.jsonl`).
- **`validation/accuracy`**: the same averaged over all environments (0.619 before training in job 9051).
- **`validation/pass_k`**: share of prompts where at least one of the k attempts succeeded.

Rely on validation more than on training reward:

- It uses the same fixed prompts every time, so a change between evaluations reflects the model, not which
  prompts happened to be drawn.
- It is what `checkpointing.metric_name: "val:total_reward/mean"` uses to choose which checkpoints to keep.

**What to look for:** a rise over many evaluations, in most environments, with no environment falling clearly.
Training that boosts tool use while math drops is a trade-off between tasks, not overall progress.

**Small changes are noise.** Validation is 16 prompts per environment with `val_num_generations_per_prompt: 4`.
The 4 attempts at one prompt are strongly correlated, so there are effectively about 16 independent measurements
per environment: for a score near 0.5 the uncertainty is roughly ±0.1–0.12. A change of 0.05 in one environment
is probably noise. For decisions that matter, raise `validation_per_agent` in the data config (32–64), or compare
across several evaluations.

### Secondary: training reward

- **`train/reward`** (also `train/total_reward/mean`): average reward over all rollouts in the step.
- **`train/<agent>/reward/mean`**: the same per environment.

Much noisier than validation, because each step draws new prompts. At 32 prompts per step over 11 environments,
each environment gets about 3 prompts per step: in job 9051 `toolcall_schema` went 0.000 → 0.625 → 0.234.
Look at the trend over 20 or more steps (W&B smoothing).

The published blend is sorted easy → hard, but `prepare_rl_data.py` shuffles rows, so a training-reward trend
here reflects learning rather than prompts getting harder over time.

### Environment-specific checks, to catch reward hacking

The model can raise reward without getting better at the task: longer answers, exploiting a format check,
skipping its reasoning.

- **`train/code_gen_simple_agent/reasoning_format_violation_rate`**: code-gen answers that break the `<think>`
  format. Should stay low and not rise.
- **`train/instruction_following_simple_agent/follow_all_instructions`**: strict instruction following (every
  rule satisfied, not partial credit).
- **`train/math_with_judge_simple_agent/library_reward`**: the `math-verify` score (equal to the reward while the
  LLM judge is off).
- **Generation length** (`train/mean_gen_tokens_per_sample`, `validation/avg_length`): if reward rises only
  because answers get longer, check whether accuracy actually went up.

The real check is reading answers. The 1-node configs (`should_log_nemo_gym_responses: false`) write every
rollout to `logs/exp_NNN/train_data_step*.jsonl`; `tools/rollout_stats.py` summarises them per environment.
Decode a few `token_ids` with the tokenizer now and then (the text field is empty for Gym rollouts).

---

## 2. Is training getting a usable learning signal?

These say whether the run can learn at all, before reward has had time to move.

### Mixed-reward groups

- **`train/baseline_reward/pct_mixed`**: % of prompt groups (all generations of one prompt) with a mix of right
  and wrong answers.
- **`train/baseline_reward/pct_0`**: % of groups where every answer failed.
- **`train/baseline_reward/pct_1`**: % of groups where every answer succeeded.

GRPO only learns from mixed groups: when every answer in a group gets the same reward, every advantage is 0 and
the prompt contributes nothing. Job 9051:

| step | pct_0 | pct_1 | pct_mixed |
|---|---|---|---|
| 1 | 12.9 | 31.8 | 55.3 |
| 4 | 12.5 | 22.3 | 65.2 |
| 6 | 15.6 | 22.7 | 61.7 |

So about 40% of each step's rollouts teach nothing.

- `pct_1` rising: prompts have become too easy. Tighten the upper end of `pass_rate_range` or use harder data.
- `pct_0` high: prompts too hard, or answers being cut off (next section).
- As the model improves, `pct_1` grows and `pct_mixed` shrinks. That is when to refresh the data.

### Truncation and natural endings

- **`train/truncation_rate`**: share of answers that hit `max_total_sequence_length`. They score 0, and with
  `overlong_filtering: false` they still count in the loss.
- **`train/natural_termination_rate`**: the opposite, answers that finished on their own.
- **`train/gen_tokens_per_sample/*`**, **`train/max_gen_tokens_per_turn/p95`**: answer length.

Job 9051 at 32k: 12.5–15% truncation, average answers 7–10k tokens. Better than 16k (where 100% of math answers
were cut off), still high. Math (reward 0.00–0.39) and code gen (0.13–0.50) are the likely sources;
`rollout_stats.py` confirms per environment. There, longer sequences (the recipe uses 73,728) or dropping long
prompts help more than any learning-rate change.

Watch length over time too: steady growth with flat accuracy usually means the model is learning to ramble, and
truncation will rise.

### Entropy

**`train/approx_entropy`**: how varied the model's token choices are (0.35–0.55 in job 9051).

- **Falling steadily toward 0:** the model is collapsing onto the same answers. Groups become all-0 or all-1,
  `pct_mixed` drops, learning stalls. The most common long-run failure in GRPO.
- **Rising sharply:** the model is becoming erratic, often followed by gibberish and falling reward.

A slow decline is normal; a sudden fall or spike needs a look.

### Advantages and samples used

- **`train/advantages/*`**: centred near 0 (normalised, leave-one-out baseline).
- **`train/num_valid_samples`**, **`train/global_valid_seqs`**: sequences that went into the loss.
- **`train/num_mask_sample_filtered`**, **`train/num_masked_seqs_by_logprob_error`**: sequences dropped. A sudden
  rise means data is being silently discarded.

---

## 3. Is the optimisation stable?

GRPO trains on answers vLLM generated, but computes the update with Megatron. These check that the two still
agree and that updates stay within the clipping limits.

| Metric | What it measures | Healthy | Job 9051 |
|---|---|---|---|
| `train/gen_kl_error`, `train/js_divergence_error` | How much vLLM's token probabilities differ from Megatron's for the same weights | small and flat, ~0.01 or less | 0.004–0.005 |
| `train/token_mult_prob_error`, `train/*_seq_mult_prob_error` | The same per token / sequence (1 = perfect) | close to 1, no spikes | — |
| `train/is_oob_ratio` | Share of tokens whose importance ratio fell outside the truncated-IS limits (0.2–5) | close to 0 | 0.000–0.001 |
| `train/probs_ratio`, `train/probs_ratio_clamped*` | How far the policy moved within a step; how often the 0.2 / 0.28 clip triggered | ratio ~1, clipping rare | — |
| `train/grad_norm` | Gradient size before clipping at 1.0 | stable, no spikes | 0.09–0.13 |
| `train/lr` | Learning rate | 4e-6 after warm-up | — |
| `train/mtp/*` | MTP head loss and acceptance rate (the recipe keeps training it) | steady; vLLM's speculative decoding depends on it | — |

A rise in `gen_kl_error` usually comes before instability. Common causes: a weight-sync bug after a config
change, precision differing between vLLM and Megatron, MoE routing differing between the two. If it goes up,
stop and investigate before trusting the reward numbers.

**`train/loss` is not a progress metric in RL.** It depends on the advantages, which are relative to each group
and average to zero; it can go up or down while the model improves. Use it only to spot NaNs or sudden jumps.
`train/kl_penalty` is 0 because the config sets the KL coefficient to 0.

---

## 4. Throughput

### Step time by phase

`timing/train/total_step_time` and its parts, job 9051 steps 2–5:

| Phase (`timing/train/...`) | Time | Share |
|---|---|---|
| `generation` (vLLM rollouts + Gym grading) | 291–318 s | ~57% |
| `policy_training` (Megatron forward + backward) | 113–143 s | ~25% |
| `policy_and_reference_logprobs` | 35–43 s | ~8% |
| `prepare_for_generation/total` (weight copy into vLLM, wake-up) | 9–59 s | 2–11% |
| `reward_calculation` | ~3 s | <1% |
| total | ~525 s | |

Step 6 took 760 s because it included validation and a checkpoint save.

Generation dominates, as usual for synchronous colocated RL. Compare `train/timing/rollout/run_rollouts` with
`train/vllm/generation_tokens` to see how much of it is waiting for the longest answer. If most rollouts finish
early and a few long ones hold the step, more GPUs will not help much; asynchronous or non-colocated training
fixes that.

### Speed

| Metric | Meaning | Job 9051 |
|---|---|---|
| `performance/generation_tokens_per_sec_per_gpu` | vLLM output speed | ~2,100–2,600 |
| `performance/policy_training_tokens_per_sec_per_gpu` | Megatron training speed | ~5,500 (after step 1) |
| `performance/samples_per_sec` | Rollouts per second, end to end | ~0.97 |
| `performance/tokens_per_sec_per_gpu` | Overall; the number to compare between configurations | ~1,350 |
| `timing/train/valid_tokens_per_sec_per_gpu` | The same, counting only tokens used in the loss | — |

### Generation health

- **`train/vllm/generations_failed`** vs **`generations_ok`**: failures should be 0. They usually point to Gym /
  HTTP timeouts or the model running out of space.
- **`train/vllm/spec_acceptance_rate`**, **`spec_acceptance_length`**: how often the MTP head's guesses are
  accepted. Higher means faster generation; a drop means the MTP head is falling behind the main model.

### Hardware

- **`ray/node.N.gpu.M.util`**, **`mem_gb`**: per-GPU utilisation and memory. In colocated mode memory alternates
  between the vLLM and training phases. Peaks near 140 GB mean the run is close to OOM (the 16k config peaked at
  125–131 GB). Long low-utilisation stretches during generation mean GPUs are waiting on the longest answers.
- **`timing/setup/*`**: one-time start-up cost (~280 s). It matters for short jobs, and is why long wall times pay
  off.

When comparing runs, compare **useful work per GPU-hour**, not raw speed. Twice the tokens/s with `pct_mixed`
falling from 60% to 30% learns less per hour. A rough estimate of useful work:
tokens/s × (1 − truncation) × pct_mixed.

---

## Job 9051 in short

- **Stability:** healthy. KL error 0.004, almost no out-of-bounds tokens, small gradient norm.
- **Learning signal:** moderate. ~60% of groups mixed, but 12–15% truncation and math / code gen rarely succeed.
  Sequence length is the main limit.
- **Progress:** too early to tell. Six steps and one validation (0.619) give no trend; 30–50 steps with validation
  every 10 are needed to see a direction.
- **Throughput:** ~525 s per step, 57% generation, ~1,350 tokens/s per GPU. The baseline for 2-node and
  non-colocated runs.

## Routine

1. **First 1–3 steps:** `gen_kl_error`, `is_oob_ratio`, `vllm/generations_failed`, `truncation_rate`. If these look
   wrong, stop the run.
2. **Every few steps:** `baseline_reward/pct_mixed`, `approx_entropy`, `grad_norm`, answer length.
3. **At each validation:** per-environment validation reward against earlier evaluations, keeping the ±0.1
   uncertainty in mind.
4. **Occasionally:** `rollout_stats.py`, and read some actual answers.
5. **Comparing configurations:** step-time breakdown and tokens/s per GPU on the same data, checking that
   `pct_mixed` and truncation did not get worse.
