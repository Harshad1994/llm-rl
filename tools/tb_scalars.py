#!/usr/bin/env python3
"""Print a NeMo-RL run's TensorBoard scalars as plain tables.

Standard library only (reads the TFRecord/protobuf event files directly), so
it runs on the login node without tensorboard or the container:

  python3 -I tools/tb_scalars.py <run dir | logs dir | event file> [view] [options]

views
  summary (default)  one row per step: reward, generation-vs-training KL error,
                     generation length, truncation, step time, validation accuracy
  envs               mean reward per Gym environment: one row per environment,
                     one column per step, for train and validation
  tags               every scalar tag with its number of points
options
  -m REGEX           one row per step, one column per tag matching REGEX
  --last N           only the last N steps (default: all)

Given a run dir, every logs/exp_NNN/ is read, so a resumed run shows as one
history (for a step logged twice, the later write wins).
"""
import argparse
import os
import re
import struct
import sys

SUMMARY = [
    ("reward", "train/reward"),
    ("kl_err", "train/gen_kl_error"),
    ("gen_len", "train/mean_gen_tokens_per_sample"),
    ("trunc", "train/truncation_rate"),
    ("grad_norm", "train/grad_norm"),
    ("step_s", "timing/train/total_step_time"),
    ("val_acc", "validation/accuracy"),
    ("val_len", "validation/avg_length"),
    ("val_trunc", "validation/truncation_rate"),
]
ENV_TAG = re.compile(r"^(train|validation)/(.+_agent)/reward/mean$")


def _varint(buf, i):
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _fields(buf):
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, i = _varint(buf, i)
        elif wire == 1:
            val, i = buf[i:i + 8], i + 8
        elif wire == 2:
            ln, i = _varint(buf, i)
            val, i = buf[i:i + ln], i + ln
        elif wire == 5:
            val, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield num, wire, val


def _records(path):
    """TFRecord framing: u64 length, u32 crc, payload, u32 crc."""
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (n,) = struct.unpack("<Q", head[:8])
            data = f.read(n)
            if len(data) < n or len(f.read(4)) < 4:
                return  # last record still being written
            yield data


def read_scalars(path):
    """{tag: {step: (wall_time, value)}} from one event file."""
    out = {}
    for rec in _records(path):
        wall, step, summary = 0.0, 0, None
        for num, wire, val in _fields(rec):
            if num == 1 and wire == 1:
                (wall,) = struct.unpack("<d", val)
            elif num == 2 and wire == 0:
                step = val
            elif num == 5 and wire == 2:
                summary = val
        if summary is None:
            continue
        for num, wire, value in _fields(summary):
            if num != 1 or wire != 2:
                continue
            tag, simple = None, None
            for vnum, vwire, v in _fields(value):
                if vnum == 1 and vwire == 2:
                    tag = v.decode("utf-8", "replace")
                elif vnum == 2 and vwire == 5:
                    (simple,) = struct.unpack("<f", v)
            if tag is not None and simple is not None:
                prev = out.setdefault(tag, {}).get(step)
                if prev is None or wall >= prev[0]:
                    out[tag][step] = (wall, simple)
    return out


def load(path):
    if os.path.isfile(path):
        files = [path]
    else:
        files = sorted(
            os.path.join(d, f)
            for d, _, names in os.walk(path)
            for f in names
            if f.startswith("events.out.tfevents")
        )
    if not files:
        sys.exit(f"no events.out.tfevents* under {path}")
    merged = {}
    for f in files:
        for tag, points in read_scalars(f).items():
            dst = merged.setdefault(tag, {})
            for step, (wall, v) in points.items():
                if step not in dst or wall >= dst[step][0]:
                    dst[step] = (wall, v)
    return {t: {s: wv[1] for s, wv in p.items()} for t, p in merged.items()}


def fmt(v):
    if v is None:
        return "-"
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3f}"


def table(header, rows):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: "  ".join(
        str(c).ljust(w) if i == 0 else str(c).rjust(w)
        for i, (c, w) in enumerate(zip(r, widths))
    )
    print(line(header))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(line(r))


def by_step(data, cols, last):
    steps = sorted({s for _, tag in cols for s in data.get(tag, {})})
    if last:
        steps = steps[-last:]
    if not steps:
        sys.exit("no matching scalars yet")
    table(["step"] + [c for c, _ in cols],
          [[s] + [fmt(data.get(tag, {}).get(s)) for _, tag in cols] for s in steps])


def short_env(name):
    name = name.replace("single_step_tool_use_with_argument_comparison", "tool_use")
    for suffix in ("_simple_agent", "_agent"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def envs(data, last):
    for split in ("train", "validation"):
        series = {}
        for tag, points in data.items():
            m = ENV_TAG.match(tag)
            if m and m.group(1) == split:
                series[short_env(m.group(2))] = points
        if not series:
            continue
        steps = sorted({s for p in series.values() for s in p})
        if last:
            steps = steps[-last:]
        print(f"\n{split}: mean reward per environment (columns = step)")
        table(["env"] + [str(s) for s in steps],
              [[e] + [fmt(series[e].get(s)) for s in steps] for e in sorted(series)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("view", nargs="?", default="summary", choices=["summary", "envs", "tags"])
    ap.add_argument("-m", "--match")
    ap.add_argument("--last", type=int, default=0)
    a = ap.parse_args()
    path = a.path
    if os.path.isdir(os.path.join(path, "logs")):
        path = os.path.join(path, "logs")  # given a run dir
    data = load(path)
    if a.match:
        rx = re.compile(a.match)
        by_step(data, [(t, t) for t in sorted(data) if rx.search(t)], a.last)
    elif a.view == "tags":
        for t in sorted(data):
            print(f"{len(data[t]):5d}  {t}")
    elif a.view == "envs":
        envs(data, a.last)
    else:
        by_step(data, SUMMARY, a.last)


if __name__ == "__main__":
    main()
