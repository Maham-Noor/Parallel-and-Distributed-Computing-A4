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


def main():
    m = pd.read_csv(METRICS_CSV)
    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_time(ax, m)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "time_vs_p.png", dpi=150)
    plt.close(fig)
    print(f"Saved figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()