"""Run matched MAGI-2 DMD2 renders and summarize optional Nsight Systems traces."""

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import sys
import time

if __package__ is None:  # embedded Python (_pth) does not add the script dir
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from routes import analyze

CASES = {"6-off": (6, "off"), "4-off": (4, "off"), "6-tea": (6, "tea"),
         "6-taylor": (6, "taylor"), "4-reuse": (4, "reuse")}
SWEEP = {"6-dense": [], "6-select": ["--qtip-selective", "on"], "6-routes": ["--moe-profile", "on"]}
for percent in (50, 30, 20, 10):
    SWEEP[f"6-spark{percent}"] = ["--spark-topk", str(percent / 100),
                                  "--spark-warmup", "0.33" if percent >= 30 else "0.17"]
BLOCKS = {f"6-block{b}": b for b in ("auto", "32", "64", "128", "256")}
BLOCKS["6-select64"] = "64"
for name, block in BLOCKS.items():
    SWEEP[name] = ["--qtip-block", block]
SWEEP["6-select64"] += ["--qtip-selective", "on"]
SPEED = {"6-fused": ["--qtip-fused", "on"], "6-direct": ["--qtip-direct", "on"]}
for depth in ("auto", "0", "1", "2", "3"):
    SPEED["6-prefetch" + depth] = ["--qtip-prefetch", depth]
SWEEP.update(SPEED)
CASES.update(dict.fromkeys(SWEEP, (6, "off")))
OWNED = {"--seed", "--steps", "--lora", "--knots", "--resume", "--stop-after-step",
         "--output", "-o", "--decode", "--denoise", "--step-cache", "--reuse",
         "--reuse-blocks", "--reuse-schedule", "--resume-step", "--ref-cache", "--step-cache-thresh", "--step-cache-alpha"}


def render_args(base, case, seed, lora, video):
    if not base or base[0] != "render" or seed <= 0:
        raise ValueError("expected render arguments and a positive seed")
    for arg in base:
        if arg.split("=", 1)[0] in OWNED:
            raise ValueError(f"remove conflicting option from base render: {arg}")
    steps, cache = CASES[case]
    extra = []
    if case in SWEEP:
        if any(a.startswith(("--spark", "--qtip-", "--moe-profile")) for a in base):
            raise ValueError("remove Spark and route flags for controlled sweeps")
        extra = ["--spark", "on" if "spark" in case else "off", *SWEEP[case]]
    return [*base, *extra, "--seed", str(seed), "--steps", str(steps), "--lora", f"{lora}:1.0",
            "--step-cache", cache, "-o", str(video)]


def metrics(log, case):
    lines = [line for line in log.splitlines() if "[tela:perf]" in line and " dit=" in line]
    if not lines:
        raise ValueError("missing Tela render timings")
    fields = dict(re.findall(r"(\w+)=([^\s]+)", lines[-1]))
    steps, cache = CASES[case]
    if fields.get("magi2_steps") != str(steps) or fields.get("magi2_loras") != "1":
        raise ValueError("verify phase-1 binary, schedule and LoRA count")
    result = {k + "_s": float(fields[k].removesuffix("s")) for k in ("enc", "dit", "vae", "total")}
    result.update(qtip=fields["magi2_qtip"] == "1", peak_vram=fields.get("peak_vram"),
                  tiers=fields.get("tiers"))
    if cache in ("tea", "taylor"):
        result["cache_enabled"] = f"action=enabled mode={cache} steps={steps}" in log
        events = re.findall(r"mode=" + cache + r" action=(compute|skip|forecast)\b", log)
        result["cache_hits"] = sum(e != "compute" for e in events) if result["cache_enabled"] else None
    if case in SWEEP:
        active, total = map(int, fields["magi2_spark"].split("/"))
        if not 0 <= active <= total or total != steps or (active and "spark" not in case):
            raise ValueError("expected one forward per step and requested attention mode")
        if fields["qtip_selective"] != str(int(case.startswith("6-select"))):
            raise ValueError("unexpected selective unpack state")
        if case not in BLOCKS and fields.get("qtip_block", "0") != "0":
            raise ValueError("unexpected QTIP block mode in baseline")
        direct, fused = case == "6-direct", case == "6-fused"
        depth = case.removeprefix("6-prefetch") if case.startswith("6-prefetch") else "-1"
        if (fields.get("qtip_direct", "0") != str(int(direct)) or
                fields.get("qtip_fused", "0") != str(int(fused)) or
                fields.get("qtip_prefetch", "-1") != ("-2" if depth == "auto" else depth)):
            raise ValueError("QTIP path differs from requested experiment")
        if case in SPEED and (not result["qtip"] or "qtip_slots" not in fields):
            raise ValueError("expected Phase 1.7 QTIP telemetry")
        if "qtip_slots" in fields:
            result.update(direct=direct, fused=fused, ring_slots=int(fields["qtip_slots"]))
        if case in BLOCKS:
            block = fields.get("qtip_block")
            if (not result["qtip"] or block not in {"32", "64", "128", "256"} or
                    BLOCKS[case] not in {"auto", block}):
                raise ValueError("unconfirmed QTIP block mode")
            chunk, rows = int(fields["qtip_chunk"]), int(fields["qtip_rows"])
            if min(chunk, rows) < 1:
                raise ValueError("invalid QTIP workload")
            result.update(block=int(block), chunk=chunk, rows=rows,
                          max_token_chunks=(rows + chunk - 1) // chunk)
        if case == "6-routes":
            result["routes"] = analyze(log.splitlines(), [])["total"]
        result.update(spark_forwards=active, selective=case.startswith("6-select"))
    return result


def trace_metrics(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        size, ns = db.execute("""
            SELECT sum(bytes), sum(end-start) FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=1 AND end>=start
        """).fetchone()
        if ns is None:
            raise ValueError("trace contains no CUDA HtoD events")
        stats = {"h2d_bytes": size, "h2d_sum_s": ns / 1e9}
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "NVTX_EVENTS" in tables:
            for name, duration in db.execute("""
                SELECT text, sum(end-start) FROM NVTX_EVENTS
                WHERE text IN ('tela.io.direct','tela.io.cached','tela.io.mapped') AND end>=start
                GROUP BY text
            """):
                stats[name + "_sum_s"] = duration / 1e9
        if {"CUPTI_ACTIVITY_KIND_KERNEL", "StringIds"} <= tables:
            value = db.execute("""
                SELECT sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON s.id=k.demangledName
                WHERE s.value LIKE '%qtip%unpack_rows%'
            """).fetchone()[0]
            if value is not None:
                stats["qtip_unpack_sum_s"] = value / 1e9
        return stats
    finally:
        db.close()


@contextmanager
def monitor_gpu(device, path):
    if device is None:
        yield
        return
    query = ("timestamp,temperature.gpu,clocks.sm,utilization.gpu,"
             "clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown")
    status = {"complete": False}
    with path.open("xb") as stream:
        proc = subprocess.Popen(["nvidia-smi", "-i", device, "--query-gpu=" + query,
                                 "--format=csv,noheader,nounits", "-l", "1"], stdout=stream)
        try:
            yield status
        finally:
            if proc.poll() is None:
                status["complete"] = True
                proc.terminate()
            proc.wait()


def gpu_summary(lines):
    temps, clocks, slow = [], [], []
    valid = True
    for row in csv.reader(lines, skipinitialspace=True):
        if len(row) != 6:
            valid = False
            continue
        try:
            temperature, clock, util = map(int, row[1:4])
        except ValueError:
            valid = False
            continue
        temps.append(temperature)
        if util >= 50:
            clocks.append(clock)
        states = [v.strip().lower() for v in row[4:]]
        if any(state not in ("active", "not active") for state in states):
            valid = False
        slow.append("active" in states)
    return dict(peak_c=max(temps, default=None), busy_sm_mhz=statistics.median(clocks) if clocks else None,
                thermal_samples=sum(slow) if slow and valid else None, samples=len(temps))


def run_case(args, base, case, repeat):
    prefix = args.out / f"{case}-{repeat}"
    video = prefix.with_suffix(".mp4")
    cmd = [args.tela, *render_args(base, case, args.seed, args.dmd2, video)]
    if args.trace:
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "-o", str(prefix), *cmd]
    print(subprocess.list2cmdline(cmd), flush=True)
    if args.dry_run:
        return
    log = prefix.with_suffix(".log")
    gpu = getattr(args, "monitor_gpu", None)
    telemetry = prefix.with_suffix(".csv")
    with log.open("xb") as stream, monitor_gpu(gpu, telemetry) as status:
        start = time.monotonic()
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        elapsed = time.monotonic() - start
    if not video.is_file() or not video.stat().st_size:
        raise ValueError(f"missing video: {video}")
    row = metrics(log.read_text(encoding="utf-8", errors="replace"), case)
    if gpu is not None:
        row.update(gpu_summary(telemetry.read_text(encoding="utf8", errors="replace").splitlines()))
        if not status["complete"] or row["samples"] < elapsed * .9:
            row["thermal_samples"] = None
        if row["thermal_samples"] is None:
            print("WARNING: thermal status unavailable. Check nvidia-smi support and CSV file.")
        elif row["thermal_samples"]:
            print("WARNING: thermal slowdown observed, excluding case from ranking")
    if case in ("6-tea", "6-taylor") and not row["cache_enabled"]:
        print("WARNING: no active cache confirmed. Check sampler, windows and log verbosity.")
    row.update(case=case, repeat=repeat, seed=args.seed, wall_s=elapsed, profiled=args.trace)
    if args.trace:
        db = prefix.with_suffix(".sqlite")
        subprocess.run(["nsys", "export", "--type=sqlite", "-o", str(db),
                        str(prefix.with_suffix(".nsys-rep"))], check=True)
        row.update(trace_metrics(db))
    print(json.dumps(row), flush=True)
    with (args.out / "results.jsonl").open("a", encoding="utf-8") as results:
        print(json.dumps(row), file=results)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tela", default="tela")
    parser.add_argument("--dmd2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES)[:4])
    parser.add_argument("--monitor-gpu", metavar="ID", help="sample nvidia-smi for the selected physical GPU")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("base", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    base = args.base[1:] if args.base[:1] == ["--"] else args.base
    if args.repeat < 1 or len(set(args.cases)) != len(args.cases):
        parser.error("repeat must be positive and cases unique")
    for case in args.cases:
        render_args(base, case, args.seed, args.dmd2, "check.mp4")
    if not args.dry_run:
        if not args.dmd2.is_file():
            parser.error("missing DMD2 weights")
        args.out.mkdir(parents=True, exist_ok=False)
    times = {case: [] for case in args.cases}
    walls = {case: [] for case in args.cases}
    for i in range(args.repeat):
        for case in (args.cases if i % 2 == 0 else reversed(args.cases)):
            row = run_case(args, base, case, i + 1)
            if row and case in SWEEP and case != "6-routes" and not args.trace:
                if args.monitor_gpu is not None and row["thermal_samples"] != 0:
                    continue
                if "spark" in case and not row["spark_forwards"]:
                    print(f"WARNING: {case} inactive, excluded from ranking")
                else:
                    times[case].append(row["dit_s"])
                    walls[case].append(row["wall_s"])
    ranking = sorted((statistics.median(v), k) for k, v in times.items() if len(v) == args.repeat)
    if ranking:
        end_to_end = sorted((statistics.median(v), k) for k, v in walls.items() if len(v) == args.repeat)
        print(json.dumps({"median_wall_seconds": end_to_end, "median_dit_seconds": ranking}))


if __name__ == "__main__":
    main()
