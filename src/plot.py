"""Q3 Part C - automated plots. Reads results/metrics.csv and writes PNGs to figures/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS_CSV = ROOT / "results" / "metrics.csv"
FIG_DIR = ROOT / "figures"

def _lines(ax, m, col, title, ylabel, logy=False):
    for n, g in m.groupby("n"):
        ax.plot(g.p, g[col], marker="o", label=f"n = {int(n):,}")
    ax.set_title(title)
    ax.set_xlabel("Number of processes, p (count)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(m.p.unique()))
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)


def plot_time(ax, m):
    _lines(ax, m, "T_P", "Execution time vs. number of processes", "Parallel time T_P (seconds, log scale)", logy=True)
    ax.legend()

def plot_speedup(ax, m):
    _lines(ax, m, "speedup", "Speedup vs. number of processes", "Speedup S = T_S / T_P (dimensionless)")
    ps = sorted(m.p.unique())
    ax.plot(ps, ps, "k--", label="Ideal linear speedup (S = p)")
    ax.legend()

def plot_eff(ax, m):
    _lines(ax, m, "efficiency", "Efficiency vs. number of processes", "Efficiency E = S / p (dimensionless)")
    ax.axhline(1.0, color="gray", ls=":", label="Ideal (E = 1)")
    ax.legend()


def plot_overhead(ax, m):
    _lines(ax, m, "overhead", "Total overhead vs. number of processes", "Total overhead T_o = p*T_P - T_S (seconds)")
    ax.axhline(0, color="gray", ls=":", label="No overhead")
    ax.legend()


PLOTS = [("time_vs_p.png", plot_time), ("speedup_vs_p.png", plot_speedup),
         ("efficiency_vs_p.png", plot_eff), ("overhead_vs_p.png", plot_overhead)]


def main():
    m = pd.read_csv(METRICS_CSV)
    FIG_DIR.mkdir(exist_ok=True)
    for name, fn in PLOTS:
        fig, ax = plt.subplots(figsize=(7, 5))
        fn(ax, m)
        fig.tight_layout()
        fig.savefig(FIG_DIR / name, dpi=150)
        plt.close(fig)
        
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))    # one dashboard with all four
    for ax, (_, fn) in zip(axes.ravel(), PLOTS):
        fn(ax, m)
    fig.suptitle("Monte-Carlo pi - parallel performance dashboard", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dashboard.png", dpi=150)
    plt.close(fig)

    print(f"Saved figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()