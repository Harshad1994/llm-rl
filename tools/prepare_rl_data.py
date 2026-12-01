#!/usr/bin/env python3
"""Select an RL training subset from a NeMo Gym JSONL blend.

Stdlib only, so it runs on any host Python (``python3 -I``) or in a container.

    stats    rows per Gym agent in a blend (what a data config can pick from)
    build    a DATA_TAG: per-agent sample -> train.jsonl / validation.jsonl +
             manifest.json (counts, filters, and the Gym config_paths the
             training job must load for exactly these agents)

The blend (nvidia/Nemotron-RL-Lightning-Training-Blend) is one JSONL of NeMo
Gym records. Each row names its environment in ``agent_ref.name``; the row is
passed to Gym as is, except for the framework-stamped ``_ng_task_index`` /
``_ng_rollout_index`` left over from NVIDIA's profiling, which are dropped
(see FRAMEWORK_STAMPED_KEYS). Rows still carrying ``_hf_question_placeholder`` (fill_placeholders.py
not run) are refused.

Data config (configs/data/<DATA_TAG>.json)::

    {
      "description": "...",
      "seed": 42,
      "validation_per_agent": 8,        # held out per agent, never in train
      "max_input_tokens": 4096,         # drop rows with longer prompts (null = keep all)
      "pass_rate_range": [0.05, 0.95],  # keep rows whose profiled pass rate is inside (null = all);
      "keep_missing_pass_rate": true,   #   rows without a profiled pass rate are kept
      "agents": {                       # agent_ref.name -> rows for train (int, or "all")
        "math_with_judge_simple_agent": 64,
        ...
      }
    }
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import shutil
import sys
import time

# ---------------------------------------------------------------------------
# Gym (v0.7.0, pinned by NeMo-RL v0.8.0) config that defines each agent, and
# what the agent needs besides the policy model. "needs" is empty for agents
# whose reward is computed locally (verifier code, unit tests, schema checks);
# those are the ones a single node can train on without extra servers.
# ---------------------------------------------------------------------------
RS = "resources_servers"
AGENTS: dict[str, dict] = {
    # --- self-contained: local verifiers -----------------------------------
    "math_with_judge_simple_agent": {"config": f"{RS}/math_with_judge/configs/math_with_judge.yaml", "needs": []},  # judge off in our configs
    "code_gen_simple_agent": {"config": f"{RS}/code_gen/configs/code_gen.yaml", "needs": []},
    "mcqa_simple_agent": {"config": f"{RS}/mcqa/configs/mcqa.yaml", "needs": []},
    "instruction_following_simple_agent": {"config": f"{RS}/instruction_following/configs/instruction_following.yaml", "needs": []},
    "structured_outputs_v3_simple_agent": {"config": f"{RS}/structured_outputs/configs/structured_outputs_v3.yaml", "needs": []},
    "structured_outputs_simple_agent": {"config": f"{RS}/structured_outputs/configs/structured_outputs_json.yaml", "needs": []},
    "calendar_simple_agent": {"config": f"{RS}/calendar/configs/calendar.yaml", "needs": []},
    "citation_format_simple_agent": {"config": f"{RS}/format_verification/configs/citation_format.yaml", "needs": []},
    "freeform_formatting_simple_agent": {"config": f"{RS}/format_verification/configs/freeform_formatting.yaml", "needs": []},
    "workplace_assistant_simple_agent": {"config": f"{RS}/workplace_assistant/configs/workplace_assistant.yaml", "needs": []},
    "reasoning_gym_simple_agent": {"config": f"{RS}/reasoning_gym/configs/reasoning_gym.yaml", "needs": []},
    "lc_equivalence_rule_simple_agent": {"config": f"{RS}/equivalence_rule/configs/lc.yaml", "needs": []},
    "nvarc_inductive_simple_agent": {"config": f"{RS}/nvarc/configs/inductive.yaml", "needs": []},
    "nvarc_transductive_simple_agent": {"config": f"{RS}/nvarc/configs/transductive.yaml", "needs": []},
    "ether0_simple_agent": {"config": f"{RS}/ether0/configs/ether0.yaml", "needs": []},
    "indirect_prompt_injection_simple_agent": {"config": f"{RS}/indirect_prompt_injection/configs/indirect_prompt_injection.yaml", "needs": []},
    "terminus_judge_string_only_simple_agent": {"config": f"{RS}/terminus_judge/configs/terminus_judge_string_only.yaml", "needs": []},
    # tool use: the tool_simulation_agent replays expert trajectories, no judge
    "single_step_tool_use_with_argument_comparison_agent": {"config": f"{RS}/single_step_tool_use_with_argument_comparison/configs/single_step_tool_use_with_argument_comparison.yaml", "needs": []},
    "swe_pivot_single_step_tool_use_with_argument_comparison_agent": {"config": f"{RS}/single_step_tool_use_with_argument_comparison/configs/swe_pivot_single_step_tool_use_with_argument_comparison.yaml", "needs": []},
    "search_pivot_single_step_tool_use_with_argument_comparison_agent": {"config": f"{RS}/single_step_tool_use_with_argument_comparison/configs/search_pivot_single_step_tool_use_with_argument_comparison.yaml", "needs": []},
    "toolcall_schema_single_step_tool_use_with_argument_comparison_agent": {"config": f"{RS}/single_step_tool_use_with_argument_comparison/configs/toolcall_schema_single_step_tool_use_with_argument_comparison.yaml", "needs": []},
    "droid_pivot_single_step_tool_use_with_argument_comparison_agent": {"config": f"{RS}/single_step_tool_use_with_argument_comparison/configs/droid_pivot_single_step_tool_use_with_argument_comparison.yaml", "needs": []},
    # --- need an LLM judge (served separately on multi-node) ----------------
    "genrm_simple_agent": {"config": f"{RS}/genrm_compare/configs/genrm_compare.yaml", "needs": ["judge:genrm_model"]},
    "genrm_simple_agent_reasoning_off": {"config": f"{RS}/genrm_compare/configs/genrm_compare.yaml", "needs": ["judge:genrm_model"]},
    "abstention_simple_agent": {"config": f"{RS}/abstention/configs/abstention.yaml", "needs": ["judge:nl2bash_judge_model"]},
    "multichallenge_simple_agent": {"config": f"{RS}/multichallenge/configs/multichallenge.yaml", "needs": ["judge:nl2bash_judge_model"]},
    "inverse_if_simple_agent": {"config": f"{RS}/inverse_if/configs/inverse_if.yaml", "needs": ["judge:nl2bash_judge_model"]},
    "equivalence_llm_judge_simple_agent": {"config": f"{RS}/equivalence_llm_judge/configs/equivalence_llm_judge.yaml", "needs": ["judge:nl2bash_judge_model"]},
    "lc_judge_simple_agent": {"config": f"{RS}/equivalence_llm_judge/configs/lc_judge.yaml", "needs": ["judge:nl2bash_judge_model"]},
    "jailbreak_detection_simple_agent": {"config": f"{RS}/jailbreak_detection/configs/jailbreak_detection_nemotron_combined_reward_tp8.yaml", "needs": ["judge:safety_judge_model"]},
    "jailbreak_refusal_with_explanation": {"config": f"{RS}/jailbreak_detection/configs/jailbreak_detection_nemotron_combined_reward_tp8.yaml", "needs": ["judge:safety_judge_model"]},
    "jailbreak_hard_refusal_no_redirection": {"config": f"{RS}/jailbreak_detection/configs/jailbreak_detection_nemotron_combined_reward_tp8.yaml", "needs": ["judge:safety_judge_model"]},
    "jailbreak_hard_refusal_with_helplines": {"config": f"{RS}/jailbreak_detection/configs/jailbreak_detection_nemotron_combined_reward_tp8.yaml", "needs": ["judge:safety_judge_model"]},
    "jailbreak_engagement_with_disclaimer": {"config": f"{RS}/jailbreak_detection/configs/jailbreak_detection_nemotron_combined_reward_tp8.yaml", "needs": ["judge:safety_judge_model"]},
    # --- need a code-execution sandbox (NeMo Skills sandbox container) ------
    "ns_tools_simple_agent": {"config": f"{RS}/ns_tools/configs/ns_tools.yaml", "needs": ["sandbox"]},
    "math_formal_lean_refinement_agent": {"config": f"{RS}/math_formal_lean/configs/math_formal_lean_multi_turn.yaml", "needs": ["sandbox"]},
}
# Always first in env.nemo_gym.config_paths: the policy model as Gym sees it.
POLICY_MODEL_CONFIG = "responses_api_models/vllm_model/configs/vllm_model_for_training.yaml"
PLACEHOLDER_KEY = "_hf_question_placeholder"
# Framework-owned row keys (Gym's nemo_gym.task_data.RESERVED_ROW_KEYS) that the
# framework stamps on every rollout. The public blend still carries the values
# from NVIDIA's pass-rate profiling; left in, synchronous GRPO groups rollouts
# by them and fails ("Expected one _ng_task_index per prompt group"). Dropped.
FRAMEWORK_STAMPED_KEYS = ("_ng_task_index", "_ng_rollout_index")


def agent_of(row: dict) -> str:
    ref = row.get("agent_ref") or {}
    return ref.get("name", "<none>") if isinstance(ref, dict) else str(ref)


def approx_input_tokens(row: dict) -> float:
    """Prompt length in tokens: the blend's profiled value when present, else
    ~3.5 characters per token over the serialized input messages/tools."""
    v = row.get("input_tokens/max")
    if isinstance(v, (int, float)):
        return float(v)
    rcp = row.get("responses_create_params") or {}
    n = len(json.dumps(rcp.get("input", ""), ensure_ascii=False)) + len(json.dumps(rcp.get("tools", []), ensure_ascii=False))
    return n / 3.5


def scan(path: str):
    """One pass over the blend: (agent, byte offset, row) per line."""
    with open(path, "rb") as f:
        off = 0
        for line in f:
            if line.strip():
                yield off, json.loads(line)
            off += len(line)


# ---------------------------------------------------------------------------
def cmd_stats(args) -> int:
    t0 = time.time()
    per = collections.defaultdict(lambda: {"rows": 0, "placeholders": 0, "with_pass_rate": 0, "pass_rate_sum": 0.0, "in_tok_sum": 0.0})
    for _, row in scan(args.input):
        s = per[agent_of(row)]
        s["rows"] += 1
        s["placeholders"] += PLACEHOLDER_KEY in row
        if isinstance(row.get("pass_rate"), (int, float)):
            s["with_pass_rate"] += 1
            s["pass_rate_sum"] += row["pass_rate"]
        s["in_tok_sum"] += approx_input_tokens(row)
    total = sum(s["rows"] for s in per.values())
    out = {"input": args.input, "total_rows": total, "agents": {}}
    print(f"{'agent':72s} {'rows':>7s} {'pass':>5s} {'in_tok':>7s}  needs")
    for a, s in sorted(per.items(), key=lambda kv: -kv[1]["rows"]):
        info = AGENTS.get(a)
        needs = ",".join(info["needs"]) if info else "UNKNOWN (not in tools/prepare_rl_data.py AGENTS)"
        pr = s["pass_rate_sum"] / s["with_pass_rate"] if s["with_pass_rate"] else float("nan")
        it = s["in_tok_sum"] / s["rows"]
        print(f"{a:72s} {s['rows']:7d} {pr:5.2f} {it:7.0f}  {needs or '-'}")
        out["agents"][a] = {"rows": s["rows"], "placeholders_left": s["placeholders"], "mean_pass_rate": None if pr != pr else round(pr, 4),
                            "mean_input_tokens": round(it, 1), "needs": info["needs"] if info else None,
                            "gym_config": info["config"] if info else None}
    print(f"{'total':72s} {total:7d}   ({time.time() - t0:.0f}s)")
    left = sum(s["placeholders"] for s in per.values())
    if left:
        print(f"WARNING: {left} rows still carry {PLACEHOLDER_KEY} (run fill_placeholders.py)", file=sys.stderr)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.output}")
    return 0


# ---------------------------------------------------------------------------
def cmd_build(args) -> int:
    t0 = time.time()
    with open(args.config) as f:
        cfg = json.load(f)
    seed = int(cfg.get("seed", 42))
    n_val = int(cfg.get("validation_per_agent", 8))
    max_in = cfg.get("max_input_tokens")
    pr_range = cfg.get("pass_rate_range")
    keep_missing_pr = bool(cfg.get("keep_missing_pass_rate", True))
    wanted: dict = cfg["agents"]
    allow_needs = set(cfg.get("allow_needs", []))  # e.g. ["judge:genrm_model"] once a judge is served

    # Refuse agents we can't serve before reading 4 GB.
    for a in wanted:
        if a not in AGENTS:
            sys.exit(f"ERROR: agent '{a}' unknown; add it (and its Gym config) to AGENTS in {__file__}")
        missing = set(AGENTS[a]["needs"]) - allow_needs
        if missing:
            sys.exit(f"ERROR: agent '{a}' needs {sorted(missing)}; serve it and list it under \"allow_needs\", or drop the agent")

    # Pass 1: offsets of eligible rows per agent.
    eligible: dict[str, list[int]] = {a: [] for a in wanted}
    dropped = collections.Counter()
    for off, row in scan(args.input):
        a = agent_of(row)
        if a not in eligible:
            continue
        if PLACEHOLDER_KEY in row:
            sys.exit(f"ERROR: {args.input} still has {PLACEHOLDER_KEY} rows; use the filled blend (scripts/02_fetch_data.sh)")
        if max_in is not None and approx_input_tokens(row) > max_in:
            dropped[(a, "too_long")] += 1
            continue
        pr = row.get("pass_rate")
        if pr_range is not None:
            if isinstance(pr, (int, float)):
                if not (pr_range[0] <= pr <= pr_range[1]):
                    dropped[(a, "pass_rate")] += 1
                    continue
            elif not keep_missing_pr:
                dropped[(a, "no_pass_rate")] += 1
                continue
        eligible[a].append(off)

    # Sample: validation first (fixed per seed), then train from the rest.
    rng = random.Random(seed)
    picks: dict[str, dict[str, list[int]]] = {}
    for a, offs in eligible.items():
        offs = offs[:]
        rng.shuffle(offs)
        want = wanted[a]
        val = offs[:n_val]
        rest = offs[n_val:]
        train = rest if want == "all" else rest[: int(want)]
        if want != "all" and len(train) < int(want):
            print(f"WARNING: {a}: asked for {want} train rows, only {len(train)} eligible after filters", file=sys.stderr)
        picks[a] = {"train": train, "validation": val}

    # Pass 2: write. Rows are interleaved across agents (seeded), so every
    # GRPO step sees a mix of environments rather than one agent at a time.
    tmp = args.out_dir.rstrip("/") + ".partial"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    counts = {}
    with open(args.input, "rb") as src:
        for split in ("train", "validation"):
            order = [(a, off) for a, p in picks.items() for off in p[split]]
            rng.shuffle(order)
            with open(os.path.join(tmp, f"{split}.jsonl"), "w") as out:
                for _, off in order:
                    src.seek(off)
                    row = json.loads(src.readline())
                    for k in FRAMEWORK_STAMPED_KEYS:
                        row.pop(k, None)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split] = collections.Counter(a for a, _ in order)

    configs = [POLICY_MODEL_CONFIG]
    for a in wanted:
        c = AGENTS[a]["config"]
        if c not in configs:
            configs.append(c)
    manifest = {
        "data_tag": os.path.basename(args.out_dir.rstrip("/")),
        "source": os.path.abspath(args.input),
        "data_config": os.path.abspath(args.config),
        "data_config_sha256": hashlib.sha256(open(args.config, "rb").read()).hexdigest(),
        "seed": seed,
        "dropped_keys": list(FRAMEWORK_STAMPED_KEYS),
        "filters": {"max_input_tokens": max_in, "pass_rate_range": pr_range, "keep_missing_pass_rate": keep_missing_pr},
        "train": os.path.join(os.path.abspath(args.out_dir), "train.jsonl"),
        "validation": os.path.join(os.path.abspath(args.out_dir), "validation.jsonl"),
        "rows": {s: sum(c.values()) for s, c in counts.items()},
        "per_agent": {a: {"eligible": len(eligible[a]), "train": counts["train"][a], "validation": counts["validation"][a],
                          "dropped_too_long": dropped[(a, "too_long")], "dropped_pass_rate": dropped[(a, "pass_rate")] + dropped[(a, "no_pass_rate")]}
                      for a in wanted},
        "gym_config_paths": configs,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    # Swap in by rename: training never sees half a dataset.
    out = args.out_dir.rstrip("/")
    prev = out + ".prev"
    if os.path.isdir(prev):
        shutil.rmtree(prev)
    if os.path.isdir(out):
        os.replace(out, prev)
    os.replace(tmp, out)
    if os.path.isdir(prev):
        shutil.rmtree(prev)

    print(f"{'agent':72s} {'eligible':>8s} {'train':>6s} {'val':>4s}")
    for a, s in manifest["per_agent"].items():
        print(f"{a:72s} {s['eligible']:8d} {s['train']:6d} {s['validation']:4d}")
    print(f"train={manifest['rows']['train']} validation={manifest['rows']['validation']} -> {args.out_dir} ({time.time() - t0:.0f}s)")
    print("gym config_paths:")
    for c in configs:
        print(f"  - {c}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats", help="rows per agent")
    s.add_argument("--input", required=True)
    s.add_argument("--output")
    b = sub.add_parser("build", help="build a DATA_TAG subset")
    b.add_argument("--input", required=True)
    b.add_argument("--config", required=True)
    b.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    return {"stats": cmd_stats, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
