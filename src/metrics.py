"""Q3 Part B - metrics engine. Reads results/raw_timings.csv, writes results/metrics.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "raw_timings.csv"
METRICS_CSV = ROOT / "results" / "metrics.csv"


# ---- the five metric functions --------------------------------------------------------
def speedup(t_s, t_p):
    """S = T_S / T_P"""
    return t_s / t_p


def efficiency(s, p):
    """E = S / p"""
    return s / p


def cost(p, t_p):
    """C = p * T_P"""
    return p * t_p

def total_overhead(p, t_p, t_s):
    """T_o = p * T_P - T_S"""
    return p * t_p - t_s


def serial_fraction(s, p):
    """Karp-Flatt / Amdahl serial fraction f = (1/S - 1/p) / (1 - 1/p). Undefined for p = 1."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 1, (1 / s - 1 / p) / (1 - 1 / p), np.nan)
