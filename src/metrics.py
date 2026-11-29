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

# ---------------------------------------------------------------------------------------
def compute_metrics(raw):
    med = raw.groupby(["workload", "n", "p"], as_index=False)["time_sec"].median()
    t_serial = med[med.workload == "pi_serial"].set_index("n")["time_sec"]
    par = med[med.workload == "pi_parallel"].copy()
    par["T_S"] = par["n"].map(t_serial)
    par["T_P"] = par["time_sec"]
    par["speedup"] = speedup(par["T_S"], par["T_P"])
    par["efficiency"] = efficiency(par["speedup"], par["p"])
    par["cost"] = cost(par["p"], par["T_P"])
    par["overhead"] = total_overhead(par["p"], par["T_P"], par["T_S"])
    par["serial_fraction"] = serial_fraction(par["speedup"].values, par["p"].values)
    cols = ["n", "p", "T_S", "T_P", "speedup", "efficiency", "cost", "overhead", "serial_fraction"]
    return par[cols].sort_values(["n", "p"]).reset_index(drop=True)


def isoefficiency_report(m, target=0.6):
    """Bonus: problem size needed to keep E >= target for each p.
    Uses the smallest measured n that reaches the target; otherwise extrapolates assuming
    overhead stays roughly fixed while T_S grows linearly with n (E = 1 / (1 + T_o/T_S))."""
    lines = [f"\nBonus - problem size needed to keep E >= {target} as p doubles:"]
    for p in sorted(m.p.unique()):
        if p == 1:
            continue
        sub = m[m.p == p].sort_values("n")
        ok = sub[sub.efficiency >= target]
        if len(ok):
            lines.append(f"  p={p}: reached at n = {int(ok.n.iloc[0]):,} (measured)")
        else:
            last = sub.iloc[-1]
            if last.overhead <= 0:
                est = last.n
            else:
                need_ratio = (1 / target) - 1                   # T_o / T_S must be <= this
                est = last.n * (last.overhead / last.T_S) / need_ratio
            lines.append(f"  p={p}: not reached up to n = {int(last.n):,}; estimated n ~ {est:,.0f} (extrapolated)")
    return "\n".join(lines)


def main():
    raw = pd.read_csv(RAW_CSV)
    m = compute_metrics(raw)
    m.to_csv(METRICS_CSV, index=False)
    print("\n" + "=" * 100)
    print("PERFORMANCE METRICS (median of repeated runs)")
    print("=" * 100)
    print(m.to_string(index=False, formatters={
        "n": "{:,}".format, "T_S": "{:.4f}".format, "T_P": "{:.4f}".format,
        "speedup": "{:.3f}".format, "efficiency": "{:.3f}".format,
        "cost": "{:.4f}".format, "overhead": "{:.4f}".format,
        "serial_fraction": lambda v: "   n/a" if pd.isna(v) else f"{v:.4f}"}))
    print(isoefficiency_report(m, target=0.6))
    print(f"\nSaved metrics -> {METRICS_CSV}")


if __name__ == "__main__":
    main()