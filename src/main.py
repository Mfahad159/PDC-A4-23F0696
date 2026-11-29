"""Q3 - Monte-Carlo estimation of pi: serial vs parallel benchmark.

Run everything end-to-end:   python src/main.py
Quick smoke test:            python src/main.py --quick

Serial   : vectorised NumPy, chunked (fastest single-threaded version = T_S)
Parallel : multiprocessing.Pool, n/p samples per worker, independent RNG streams.
           Pool start-up and result collection are INSIDE the timed region,
           so the measured T_P includes real parallel overhead.
"""
import argparse
import csv
import multiprocessing as mp
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RAW_CSV = RESULTS / "raw_timings.csv"

SEED = 2024
CHUNK = 1_000_000                 # samples per vectorised batch (keeps memory small)
SIZES = [10**6, 10**7, 10**8]
PROCS = [1, 2, 4, 8]
RUNS = 5
SERIAL = "pi_serial"
PARALLEL = "pi_parallel"


def count_inside(samples, seed):
    """Count random points (x, y) in [0,1)^2 that fall inside the quarter circle."""
    rng = np.random.default_rng(seed)
    inside = 0
    remaining = samples
    while remaining > 0:
        m = min(CHUNK, remaining)
        x = rng.random(m)
        y = rng.random(m)
        x *= x                    # in-place ops avoid extra temporary arrays
        y *= y
        x += y
        inside += int(np.count_nonzero(x <= 1.0))
        remaining -= m
    return inside


def serial_pi(n):
    """Serial estimate of pi using n samples."""
    return 4.0 * count_inside(n, np.random.SeedSequence(SEED)) / n


def parallel_pi(n, p):
    """Parallel estimate of pi: n samples split over p worker processes."""
    base, rem = divmod(n, p)
    counts = [base + (1 if i < rem else 0) for i in range(p)]
    seeds = np.random.SeedSequence(SEED).spawn(p)       # independent streams per worker
    ctx = mp.get_context("fork")                         # Linux; same behaviour on every Python version
    with ctx.Pool(processes=p) as pool:
        inside = pool.starmap(count_inside, zip(counts, seeds))
    return 4.0 * sum(inside) / n


def timed(fn, *args):
    t0 = time.perf_counter()
    est = fn(*args)
    return time.perf_counter() - t0, est


def benchmark(sizes, runs):
    rows = []
    serial_pi(100_000)            # warm-up (imports, caches) - not recorded
    for n in sizes:
        for run in range(1, runs + 1):
            t, est = timed(serial_pi, n)
            rows.append((SERIAL, n, 1, run, t))
            print(f"[serial  ] n={n:>11,}  p=1  run {run}/{runs}  {t:8.4f}s  pi~{est:.5f}", flush=True)
        for p in PROCS:
            for run in range(1, runs + 1):
                t, est = timed(parallel_pi, n, p)
                rows.append((PARALLEL, n, p, run, t))
                print(f"[parallel] n={n:>11,}  p={p}  run {run}/{runs}  {t:8.4f}s  pi~{est:.5f}", flush=True)
    return rows


def save_csv(rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RAW_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        for workload, n, p, run, t in rows:
            w.writerow([workload, n, p, run, f"{t:.6f}"])
    print(f"\nSaved {len(rows)} measurements -> {RAW_CSV}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny sizes, 2 runs (smoke test only)")
    args = ap.parse_args()
    sizes = [10**5, 10**6] if args.quick else SIZES
    runs = 2 if args.quick else RUNS

    print(f"Logical CPUs available: {mp.cpu_count()}")
    rows = benchmark(sizes, runs)
    save_csv(rows)

    # Metrics + plots (separate modules, run in the same command)
    import metrics
    import plot
    metrics.run()
    plot.run()


if __name__ == "__main__":
    main()
