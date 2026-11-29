"""Reads results/metrics.csv and saves all plots to figures/."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no display needed (VM / headless)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "results" / "metrics.csv"
FIG_DIR = ROOT / "figures"

# (file name, column, title, y-label, ideal line, log-y)
PLOTS = [
    ("01_time_vs_p.png", "T_P", "Execution time vs. number of processes",
     "Execution time T_P (seconds)", None, True),
    ("02_speedup_vs_p.png", "speedup", "Speedup vs. number of processes",
     "Speedup S = T_S / T_P (dimensionless)", "speedup", False),
    ("03_efficiency_vs_p.png", "efficiency", "Efficiency vs. number of processes",
     "Efficiency E = S / p (dimensionless)", "efficiency", False),
    ("04_overhead_vs_p.png", "overhead", "Total overhead vs. number of processes",
     "Total overhead T_o = p*T_P - T_S (seconds)", None, False),
]


def n_label(n):
    k = int(round(np.log10(n)))
    return f"n = $10^{{{k}}}$" if 10**k == n else f"n = {n:,}"


def draw(ax, df, col, title, ylabel, ideal, logy):
    for n, g in df.groupby("n"):
        g = g.sort_values("p")
        ax.plot(g["p"], g[col], marker="o", label=n_label(n))
    ps = sorted(df["p"].unique())
    if ideal == "speedup":
        ax.plot(ps, ps, "k--", label="Ideal linear speedup (S = p)")
    elif ideal == "efficiency":
        ax.axhline(1.0, color="k", linestyle="--", label="Ideal efficiency (E = 1)")
    if logy:
        ax.set_yscale("log")
    ax.set_xticks(ps)
    ax.set_title(title)
    ax.set_xlabel("Number of processes p")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()


def run():
    if not METRICS.exists():
        sys.exit(f"{METRICS} not found - run src/metrics.py first")
    df = pd.read_csv(METRICS)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    for fname, col, title, ylabel, ideal, logy in PLOTS:
        fig, ax = plt.subplots(figsize=(7, 5))
        draw(ax, df, col, title, ylabel, ideal, logy)
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (fname, col, title, ylabel, ideal, logy) in zip(axes.ravel(), PLOTS):
        draw(ax, df, col, title, ylabel, ideal, logy)
    fig.suptitle("Parallel Monte-Carlo pi: performance dashboard", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_dashboard.png", dpi=150)
    plt.close(fig)
    print(f"Saved 5 figures -> {FIG_DIR}")


if __name__ == "__main__":
    run()
