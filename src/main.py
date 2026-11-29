"""Q3 Part A - serial vs parallel Monte-Carlo pi."""

import sys
import time
import csv
import statistics
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


CHUNK = 1_000_000                       # samples generated per NumPy batch
SIZES = [10**6, 10**7, 10**8]           # problem sizes required by the assignment
PROCS = [1, 2, 4, 8]                    # process counts required by the assignment
REPEATS = 5                             # runs per (n, p); the median is used later
RAW_CSV = ROOT / "results" / "raw_timings.csv"


def count_inside(task):
    """Count random points (x, y) in the unit square that fall inside the quarter circle."""
    n, seed = task
    rng = np.random.default_rng(seed)
    inside, done = 0, 0
    while done < n:
        m = min(CHUNK, n - done)
        x = rng.random(m)
        y = rng.random(m)
        inside += int(np.count_nonzero(x * x + y * y <= 1.0))
        done += m
    return inside


def serial_pi(n, seed=12345):
    """Serial baseline (T_S): vectorised NumPy, single process, no pool overhead."""
    return 4.0 * count_inside((n, seed)) / n


def parallel_pi(pool, n, p, seed=12345):
    """Parallel version: split n samples over p workers, each with an independent RNG stream."""
    base, rem = divmod(n, p)
    seeds = np.random.SeedSequence(seed).spawn(p)       # independent seeds -> no correlated streams
    tasks = [(base + (1 if i < rem else 0), seeds[i]) for i in range(p)]
    return 4.0 * sum(pool.map(count_inside, tasks)) / n


def timed(fn, *args):
    t0 = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - t0, result


def run_experiments(sizes, procs, repeats, out_csv):
    """Time serial and parallel runs for every (n, p) and save all raw measurements."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        for n in sizes:
            s_times = []
            for run in range(1, repeats + 1):
                t, est = timed(serial_pi, n)
                s_times.append(t)
                w.writerow(["pi_serial", n, 1, run, f"{t:.6f}"])
            print(f"[n={n:>11,}] serial   median={statistics.median(s_times):.3f}s  pi~{est:.5f}", flush=True)
            for p in procs:
                # The pool is created once per p and warmed up OUTSIDE the timed region,
                # so we measure compute + scatter/gather cost, not process start-up.
                with Pool(p) as pool:
                    parallel_pi(pool, 10_000, p)
                    times = []
                    for run in range(1, repeats + 1):
                        t, est = timed(parallel_pi, pool, n, p)
                        times.append(t)
                        w.writerow(["pi_parallel", n, p, run, f"{t:.6f}"])
                f.flush()
                print(f"[n={n:>11,}] p={p}      median={statistics.median(times):.3f}s  pi~{est:.5f}", flush=True)
    print(f"\nSaved raw timings -> {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny problem sizes for a fast smoke test")
    args = ap.parse_args()
    sizes = [10**4, 10**5, 10**6] if args.quick else SIZES
    repeats = 3 if args.quick else REPEATS

    run_experiments(sizes, PROCS, repeats, RAW_CSV)

    import metrics, plot                 # Part B and Part C, run automatically
    metrics.main()
    plot.main()

if __name__ == "__main__":      # required for multiprocessing on Windows/macOS
    main()