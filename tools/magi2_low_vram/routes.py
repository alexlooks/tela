"""Replay one MAGI-2 six-step Euler profile. Count distinct experts, not tokens."""

import argparse
from collections import OrderedDict
import json
import re

ROUTE = re.compile(r"eval=(\d+) step=(\d+) layer=(\d+) heads=(\d+) experts=(\d+) masks=([\da-fA-F]+)(?=\s|$)")


def analyze(lines, slots, layers=range(2, 38), steps=6, visit=None):
    if any(n < 0 for n in slots):
        raise ValueError("negative cache capacity")
    caches = {n: OrderedDict() for n in slots}
    hits = dict.fromkeys(caches, 0)
    previous = {}
    stats = {layer: dict(active=0, possible=0, repeated=0, after_first=0) for layer in layers}
    expected = iter((step, layer) for step in range(1, steps + 1) for layer in layers)
    layout = None
    for line in lines:
        if "masks=" not in line or "eval=" not in line:
            continue
        match = ROUTE.search(line)
        if not match:
            raise ValueError("malformed route log")
        forward, step, layer, heads, experts = map(int, match.groups()[:5])
        if forward != step or next(expected, None) != (step, layer):
            raise ValueError("expected ordered, complete layers, one evaluation per step")
        layout = layout or (heads, experts)
        words = (experts + 31) // 32
        bits = match[6]
        if layout != (heads, experts) or min(layout) < 1 or len(bits) != heads * words * 8:
            raise ValueError("invalid route dimensions or truncated mask")
        for head in range(heads):
            start = head * words * 8
            mask = sum(int(bits[i:i + 8], 16) << (4 * (i - start))
                       for i in range(start, start + words * 8, 8))
            if not mask or mask >> experts:
                raise ValueError("empty or out-of-range mask")
            keys = [(layer, head, e) for e in range(experts) if mask & (1 << e)]
            if visit:
                visit(step, layer, head, heads, experts, keys)
            s = stats[layer]
            s["active"] += len(keys)
            s["possible"] += experts
            if step > 1:
                s["after_first"] += len(keys)
                s["repeated"] += bin(mask & previous[layer, head]).count("1")
            previous[layer, head] = mask
            for n, cache in caches.items():
                if not n:
                    continue
                # All requests within a head see the same cache snapshot.
                hits[n] += sum(k in cache for k in keys)
                for key in keys:
                    cache[key] = None
                    cache.move_to_end(key)
                    if len(cache) > n:
                        cache.popitem(last=False)
    if next(expected, None):
        raise ValueError("missing route records")
    totals = {k: sum(s[k] for s in stats.values()) for k in stats[layers[0]]}
    for s in [totals, *stats.values()]:
        s["coverage"] = s["active"] / s["possible"]
        s["reuse"] = s["repeated"] / max(1, s["after_first"])
    return dict(total=totals, layers=stats, lru_hit_rate={n: h / totals["active"] for n, h in hits.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--slots", nargs="+", type=int, default=[0, 256, 1024, 4096, 8192])
    args = parser.parse_args()
    with open(args.log, encoding="utf8", errors="replace") as stream:
        print(json.dumps(analyze(stream, args.slots), indent=2))
