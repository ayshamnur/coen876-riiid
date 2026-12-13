"""Mandatory scalability experiment.

Runs the Spark pipeline on 25%, 50% and 100% of the students (sampled by student so
each student's history stays whole), optionally with different numbers of CPU cores,
and records for each run: execution time per stage, records per second, and peak
memory of the whole job (Python driver + Spark JVM).

    # data-size experiment, all cores
    python -m benchmarks.run_scalability --sizes 25,50,100 --cores 4
    # core-count experiment on the full data
    python -m benchmarks.run_scalability --sizes 100 --cores 1,2,4
    # then draw the charts for the report
    python -m benchmarks.plot_scalability

Results are appended to outputs/scalability.csv.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import psutil

from common import config


def tree_rss(proc):
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def run_one(args, pct, cores):
    cmd = [sys.executable, "-m", "benchmarks.bench_job", "--source", args.source,
           "--user-pct", str(pct), "--cores", str(cores),
           "--questions-source", args.questions_source]
    if args.path:
        cmd += ["--path", args.path]
    if args.driver_memory:
        cmd += ["--driver-memory", args.driver_memory]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         cwd=config.ROOT, env=os.environ.copy())
    ps, peak, done = psutil.Process(p.pid), [0], threading.Event()

    def poll():
        while not done.is_set():
            peak[0] = max(peak[0], tree_rss(ps))
            time.sleep(0.25)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    out, _ = p.communicate()
    done.set()
    th.join()
    line = next((ln for ln in out.splitlines() if ln.startswith("RESULT ")), None)
    if p.returncode != 0 or line is None:
        raise RuntimeError(f"benchmark run failed (pct={pct}, cores={cores}):\n{out[-2000:]}")
    res = json.loads(line[7:])
    res["wall_seconds"] = time.time() - t0
    res["peak_mem_mb"] = peak[0] / 1e6
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="25,50,100", help="percent of students, comma-separated")
    ap.add_argument("--cores", default=str(os.cpu_count()), help="core counts, comma-separated")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--source", choices=["csv", "parquet", "mongo"], default="csv")
    ap.add_argument("--path", default=None, help="raw CSV/Parquet (default: TRAIN_CSV)")
    ap.add_argument("--questions-source", choices=["csv", "mongo"], default="csv")
    ap.add_argument("--driver-memory", default=None)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    if a.source == "csv" and not a.path:
        a.path = str(config.TRAIN_CSV)

    out = config.OUTPUT_DIR / "scalability.csv"
    fields = ["run_at", "label", "source", "user_pct", "cores", "repeat", "stage", "rows",
              "seconds", "rows_per_sec", "peak_mem_mb"]
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for cores in [int(c) for c in a.cores.split(",")]:
            for pct in [float(s) for s in a.sizes.split(",")]:
                for rep in range(a.repeats):
                    r = run_one(a, pct, cores)
                    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    total = sum(r["stages"].values())
                    for stage, secs in list(r["stages"].items()) + [("total", total)]:
                        w.writerow({"run_at": stamp, "label": a.label, "source": a.source,
                                    "user_pct": pct, "cores": cores, "repeat": rep, "stage": stage,
                                    "rows": r["rows"], "seconds": round(secs, 2),
                                    "rows_per_sec": round(r["rows"] / secs, 1) if secs else 0,
                                    "peak_mem_mb": round(r["peak_mem_mb"], 1)})
                    f.flush()
                    print(f"{pct:>5.0f}% students, {cores} cores: {r['rows']:,} rows, "
                          f"total {total:,.1f}s ({r['rows'] / total:,.0f} rows/s), "
                          f"peak memory {r['peak_mem_mb']:,.0f} MB  stages="
                          + ", ".join(f"{k} {v:.1f}s" for k, v in r["stages"].items()), flush=True)


if __name__ == "__main__":
    main()
