#!/usr/bin/env python3
"""Per-environment rollout statistics from NeMo-RL's train_data_step*.jsonl.

Written by runs whose config has env.should_log_nemo_gym_responses: false (the
1-node configs). Each row is one rollout; the token arrays make rows ~0.75 MB
at 16k, so this parses only the small fields and counts the loss mask in
place, but it still reads every byte: run it on a compute node for more than a
few steps.

  python3 -I tools/rollout_stats.py <run dir | logs dir> [--steps 1-6] [--cap N]

Per environment: rollouts, mean reward, share with reward > 0, share that hit
the sequence cap (prompt + response = max_total_sequence_length, i.e. cut off
mid-generation), mean and p90 generated tokens. --cap defaults to the run's
policy.max_total_sequence_length (from the checkpoint/run config), else the
longest sequence seen.
"""
import argparse
import glob
import json
import os
import re
import sys

LEAD = re.compile(rb'^\{"agent_ref": (\[.*?\]), "content": .*?"rewards": (\[[^\]]*\]), "input_lengths": (\[[^\]]*\])')


def short_env(name):
    name = name.replace("single_step_tool_use_with_argument_comparison", "tool_use")
    for suffix in ("_simple_agent", "_agent"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def parse_steps(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def find_cap(run_dir):
    for pat in ("checkpoints/*/config.yaml", "logs/exp_*/config.yaml", "run_info.json"):
        for f in sorted(glob.glob(os.path.join(run_dir, pat))):
            m = re.search(r"max_total_sequence_length\"?:\s*(\d+)", open(f, errors="replace").read())
            if m:
                return int(m.group(1))
    return None


def rows(path):
    with open(path, "rb") as f:
        for line in f:
            m = LEAD.match(line)
            if m:
                ref = json.loads(m.group(1))[0]
                env = ref["name"] if isinstance(ref, dict) else str(ref)
                reward = json.loads(m.group(2))[0]
                length = json.loads(m.group(3))[0]
            else:  # unexpected key order: fall back to a full parse
                r = json.loads(line)
                ref = r["agent_ref"][0]
                env = ref["name"] if isinstance(ref, dict) else str(ref)
                reward, length = r["rewards"][0], r["input_lengths"][0]
            i = line.find(b'"token_loss_mask": [[')
            j = line.find(b"]", i) if i >= 0 else -1
            gen = line.count(b"1", i + 21, j) if i >= 0 else 0
            yield env, float(reward), int(length), gen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--steps", help="e.g. 1-6 or 1,3,5 (default: all)")
    ap.add_argument("--cap", type=int)
    a = ap.parse_args()
    run_dir = a.path[:-5] if a.path.rstrip("/").endswith("/logs") else a.path
    logs = os.path.join(run_dir, "logs") if os.path.isdir(os.path.join(run_dir, "logs")) else a.path
    want = parse_steps(a.steps)
    files = {}
    for f in glob.glob(os.path.join(logs, "exp_*", "train_data_step*.jsonl")):
        step = int(re.search(r"train_data_step(\d+)\.jsonl$", f).group(1))
        if want is None or step in want:
            files[step] = f  # a resumed run's later exp_NNN wins
    if not files:
        sys.exit(f"no train_data_step*.jsonl under {logs}")
    cap = a.cap or find_cap(run_dir)
    stats = {}
    for step in sorted(files):
        for env, reward, length, gen in rows(files[step]):
            stats.setdefault(env, []).append((reward, length, gen))
    if cap is None:
        cap = max(l for v in stats.values() for _, l, _ in v)
    steps = sorted(files)
    print(f"steps {steps[0]}-{steps[-1]} ({len(steps)} files), cap {cap} tokens")
    header = ["env", "rollouts", "reward", "reward>0", "hit_cap", "gen_mean", "gen_p90"]
    body = []
    for env in sorted(stats, key=short_env):
        v = stats[env]
        n = len(v)
        gens = sorted(g for _, _, g in v)
        body.append([
            short_env(env), n,
            f"{sum(r for r, _, _ in v) / n:.3f}",
            f"{sum(r > 0 for r, _, _ in v) / n:.2f}",
            f"{sum(l >= cap - 8 for _, l, _ in v) / n:.2f}",
            f"{sum(gens) / n:.0f}",
            f"{gens[min(n - 1, int(n * 0.9))]}",
        ])
    allv = [x for v in stats.values() for x in v]
    n = len(allv)
    body.append(["ALL", n, f"{sum(r for r, _, _ in allv) / n:.3f}", f"{sum(r > 0 for r, _, _ in allv) / n:.2f}",
                 f"{sum(l >= cap - 8 for _, l, _ in allv) / n:.2f}", f"{sum(g for _, _, g in allv) / n:.0f}", ""])
    w = [max(len(str(r[i])) for r in [header] + body) for i in range(len(header))]
    fmt = lambda r: "  ".join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(r))
    print(fmt(header))
    print("  ".join("-" * x for x in w))
    for r in body:
        print(fmt(r))


if __name__ == "__main__":
    main()
