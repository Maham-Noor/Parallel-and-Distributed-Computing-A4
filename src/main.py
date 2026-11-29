"""Q3 Part A - serial vs parallel Monte-Carlo pi."""

import sys
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

CHUNK = 1_000_000                       # samples generated per NumPy batch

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


if __name__ == "__main__":
    with Pool(2) as pool:
        print(parallel_pi(pool, 10**6, 2))