"""Metrics engine: reads results/raw_timings.csv, writes results/metrics.csv.

For every (n, p):  S = T_S/T_P,  E = S/p,  C = p*T_P,  T_o = p*T_P - T_S,
                   f = (1/S - 1/p) / (1 - 1/p)   (experimentally determined serial fraction)
T_S = median serial time for that n, T_P = median parallel time for that (n, p).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_timings.csv"
OUT = ROOT / "results" / "metrics.csv"
TARGET_E = 0.6


def speedup(ts, tp):
    return ts / tp


def efficiency(s, p):
    return s / p


def cost(p, tp):
    return p * tp


def total_overhead(p, tp, ts):
    return p * tp - ts


def serial_fraction(s, p):
    if p == 1:                    # formula divides by (1 - 1/p) = 0, undefined for p = 1
        return float("nan")
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


def compute(raw):
    med = raw.groupby(["workload", "n", "p"])["time_sec"].median().reset_index()
    ts_by_n = med[med["workload"] == "pi_serial"].set_index("n")["time_sec"]
    par = med[med["workload"] == "pi_parallel"].sort_values(["n", "p"])

    rows = []
    for _, r in par.iterrows():
        n, p, tp = int(r["n"]), int(r["p"]), float(r["time_sec"])
        ts = float(ts_by_n[n])
        s = speedup(ts, tp)
        rows.append({
            "n": n, "p": p, "T_S": ts, "T_P": tp,
            "speedup": s,
            "efficiency": efficiency(s, p),
            "cost": cost(p, tp),
            "overhead": total_overhead(p, tp, ts),
            "serial_fraction": serial_fraction(s, p),
        })
    return pd.DataFrame(rows)


def print_table(df):
    dash = lambda v: "-" if pd.isna(v) else f"{v:.4f}"
    fmt = {
        "n": "{:,}".format, "p": "{:d}".format,
        "T_S": "{:.4f}".format, "T_P": "{:.4f}".format,
        "speedup": "{:.3f}".format, "efficiency": "{:.3f}".format,
        "cost": "{:.4f}".format, "overhead": "{:.4f}".format,
        "serial_fraction": dash,
    }
    print("\n=== Performance metrics (median of runs; times in seconds) ===")
    print(df.to_string(index=False, formatters=fmt))


def isoefficiency(df):
    """Bonus: model T_o ~ a + b*T_S per p (least squares over the measured n),
    then E = 1/(1 + b + a/T_S) >= 0.6  =>  T_S >= a / (1/0.6 - 1 - b)."""
    print(f"\n=== Bonus: problem size needed to keep E >= {TARGET_E} as p doubles ===")
    big = df["n"].max()
    rate = float(df[df["n"] == big]["T_S"].iloc[0]) / big        # serial seconds per sample
    limit = 1.0 / TARGET_E - 1.0
    for p in sorted(df["p"].unique()):
        if p == 1:
            continue
        d = df[df["p"] == p].sort_values("n")
        if len(d) < 2:
            continue
        b, a = np.polyfit(d["T_S"], d["overhead"], 1)
        if b >= limit:
            print(f"  p={p:>2}: not reachable - overhead grows with the work (T_o ~ {b:.2f}*T_S), "
                  f"E levels off near {1 / (1 + b):.2f} (hardware limit, e.g. more processes than cores)")
        elif a <= 0:
            print(f"  p={p:>2}: E >= {TARGET_E} already holds at the smallest n measured")
        else:
            n_need = (a / (limit - b)) / rate
            print(f"  p={p:>2}: n >= ~{n_need:,.0f} samples   (T_o ~ {a:.3f}s fixed + {b:.2f}*T_S)")


def run():
    if not RAW.exists():
        sys.exit(f"{RAW} not found - run src/main.py first")
    raw = pd.read_csv(RAW)
    df = compute(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print_table(df)
    isoefficiency(df)
    print(f"\nSaved metrics -> {OUT}")
    return df


if __name__ == "__main__":
    run()
