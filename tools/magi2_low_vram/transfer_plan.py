"""Simulate per-expert transfers from a six-step Phase 1.5/1.6 MAGI-2 route log."""

import argparse
from collections import Counter
import json
import math
import shutil
import tempfile
from pathlib import Path

from routes import analyze

# Per-expert byte strides in config.cpp qtip_head(), excluding the two shared LUTs.
STRIDES = {f"{proj}.{name}": size
           for proj, rows, cols in (("W_gate_up", 4096, 512), ("W_down", 512, 2048))
           for name, size in (("weight", rows * cols // 4), ("weight_s_channel", rows * 4),
                              ("weight_s_rel", rows * cols // 64))}
LUT = 2 * 1024 * 2 * 4
EXPERT = sum(STRIDES.values())
FULL = 256 * EXPERT + LUT


def runs(indices, stride, overhead_bytes):
    """Merge a gap when transferring the extra bytes costs at most one launch."""
    if not indices:
        return
    start = prev = indices[0]
    for i in indices[1:]:
        if (i - prev - 1) * stride > overhead_bytes:
            yield start, prev + 1
            start = i
        prev = i
    yield start, prev + 1


def plan_head(missing, overhead_bytes):
    # Each tuple is a half-open byte interval relative to a tensor's head slice.
    spans = [(name, lo * stride, hi * stride) for name, stride in STRIDES.items()
             for lo, hi in runs(missing, stride, overhead_bytes)]
    size = sum(end - begin for _, begin, end in spans) + LUT
    # Model a contiguous staged full head using one copy, or separate ranges + two LUT copies.
    if size + (len(spans) + 2) * overhead_bytes >= FULL + overhead_bytes:
        return FULL, 1, None
    return size, len(spans) + 2, spans


def simulate(lines, gbps, launch_us, slots, detail=None):
    if not math.isfinite(gbps) or gbps <= 0 or not math.isfinite(launch_us) or launch_us < 0 or not 0 <= slots <= 256:
        raise ValueError("check bandwidth, launch latency and per-head cache size")
    cost = gbps * 1000 * launch_us
    cache = {}
    stats = Counter()

    def visit(step, layer, head, heads, experts, keys):
        if (heads, experts) != (16, 256):
            raise ValueError("expected MAGI-2 QTIP dimensions")
        active = [e for _, _, e in keys]
        saved = cache.get((layer, head), set())
        missing = [e for e in active if e not in saved]
        size, copies, spans = plan_head(missing, cost)
        stats.update(full_bytes=FULL, planned_bytes=size, active=len(active), hits=len(active) - len(missing),
                     full_heads=int(spans is None), heads=1, copies=copies)
        if detail:
            detail(dict(step=step, layer=layer, head=head, full=spans is None, ranges=spans,
                        cached=sorted(saved.intersection(active))))
        # Retain previously resident active experts first. Break ties by expert ID.
        if slots:
            cache[layer, head] = set((sorted(saved.intersection(active)) + missing)[:slots])

    analyze(lines, [], visit=visit)
    stats["cache_bytes"] = slots * 36 * 16 * EXPERT
    stats["byte_saving_fraction"] = 1 - stats["planned_bytes"] / stats["full_bytes"]
    stats["model_full_s"] = stats["full_bytes"] / (gbps * 1e9) + launch_us * stats["heads"] / 1e6
    stats["model_planned_s"] = stats["planned_bytes"] / (gbps * 1e9) + launch_us * stats["copies"] / 1e6
    return dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--gbps", type=float, required=True, help="effective decimal GB/s")
    parser.add_argument("--launch-us", type=float, required=True)
    parser.add_argument("--slots", type=int, default=0, help="persistent experts per layer and head")
    parser.add_argument("--ranges", type=Path, help="write optional per-head JSONL copy plan")
    args = parser.parse_args()
    with args.log.open(encoding="utf8", errors="replace") as f:
        if args.ranges:
            with tempfile.TemporaryFile(mode="w+", encoding="utf8") as tmp:
                summary = simulate(f, args.gbps, args.launch_us, args.slots,
                                   lambda row: print(json.dumps(row), file=tmp))
                tmp.seek(0)
                with args.ranges.open("x", encoding="utf8") as out:
                    shutil.copyfileobj(tmp, out)
        else:
            summary = simulate(f, args.gbps, args.launch_us, args.slots)
    print(json.dumps(summary, indent=2))
