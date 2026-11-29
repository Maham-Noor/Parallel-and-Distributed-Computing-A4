"""Q3 Part B - metrics engine. Reads results/raw_timings.csv, writes results/metrics.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "raw_timings.csv"
METRICS_CSV = ROOT / "results" / "metrics.csv"


def speedup(t_s, t_p):
    """S = T_S / T_P"""
    return t_s / t_p


def efficiency(s, p):
    """E = S / p"""
    return s / p


def cost(p, t_p):
    """C = p * T_P"""
    return p * t_p