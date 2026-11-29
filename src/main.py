"""Q3 Part A - serial vs parallel Monte-Carlo pi."""

import sys
import time
from pathlib import Path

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


if __name__ == "__main__":
    t0 = time.perf_counter()
    print(serial_pi(10**6), time.perf_counter() - t0)