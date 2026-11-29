# PDC-A4-23F0696: Parallel Monte-Carlo pi Performance Analyzer

Serial vs parallel Monte-Carlo estimation of pi, with automatic speedup / efficiency / cost / overhead / serial-fraction analysis and plots.

**Chosen workload:** Option 3 - Monte-Carlo estimation of pi with n samples.
**Problem sizes:** n = 10^6, 10^7, 10^8. **Processes:** p = 1, 2, 4, 8. **Repeats:** 5 runs each, median reported.

## Machine specs

| Item | Value |
| --- | --- |
| CPU model | AMD Ryzen 7 7735HS with Radeon Graphics (host) |
| Cores / threads | 4 vCPUs allocated to the VM (1 thread per core as seen by the guest) |
| RAM | 7.2 GiB (VM) |
| OS | Ubuntu 26.04.1 LTS (VMware virtual machine) |
| Python | Python 3.14.4 |

## Install and run

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python src/main.py

This runs the benchmark, writes `results/raw_timings.csv`, computes `results/metrics.csv`, prints the table and saves all plots to `figures/`.

## Method

- **Serial (T_S):** vectorised NumPy, processed in 1M-sample chunks.
- **Parallel (T_P):** `multiprocessing.Pool` with p workers, each doing n/p samples with an independent RNG stream (`SeedSequence.spawn`). Pool start-up and result collection are included in the timing.
- Each configuration is run 5 times and the median is used.

## Results

Times in seconds (median of 5 runs).

              n p    T_S    T_P speedup efficiency   cost overhead serial_fraction
      1,000,000 1 0.0092 0.0162   0.568      0.568 0.0162   0.0070             NaN
      1,000,000 2 0.0092 0.0165   0.561      0.280 0.0329   0.0237          2.5673
      1,000,000 4 0.0092 0.0181   0.510      0.128 0.0723   0.0631          2.2802
      1,000,000 8 0.0092 0.0222   0.416      0.052 0.1776   0.1684          2.6069
     10,000,000 1 0.0647 0.0990   0.653      0.653 0.0990   0.0343             NaN
     10,000,000 2 0.0647 0.0621   1.041      0.521 0.1242   0.0596          0.9211
     10,000,000 4 0.0647 0.0600   1.078      0.269 0.2400   0.1753          0.9040
     10,000,000 8 0.0647 0.0658   0.982      0.123 0.5266   0.4619          1.0206
    100,000,000 1 0.5761 0.5863   0.983      0.983 0.5863   0.0101             NaN
    100,000,000 2 0.5761 0.3790   1.520      0.760 0.7581   0.1819          0.3158
    100,000,000 4 0.5761 0.2776   2.075      0.519 1.1105   0.5343          0.3091
    100,000,000 8 0.5761 0.3229   1.784      0.223 2.5831   2.0069          0.4976

Problem size needed to keep E >= 0.6 as p doubles (bonus):

    p= 2: n >= ~13,487,867 samples   (T_o ~ 0.031s fixed + 0.26*T_S)
    p= 4: not reachable - overhead grows with the work (T_o ~ 0.78*T_S), E levels off near 0.56
    p= 8: not reachable - overhead grows with the work (T_o ~ 3.15*T_S), E levels off near 0.24

## Figures

![Execution time](figures/01_time_vs_p.png)
![Speedup](figures/02_speedup_vs_p.png)
![Efficiency](figures/03_efficiency_vs_p.png)
![Overhead](figures/04_overhead_vs_p.png)
![Dashboard](figures/05_dashboard.png)

## Analysis

With n = 10^8 the parallel version reaches its best speedup of about 2.08 at p = 4 (efficiency 0.52), and it drops to 1.78 at p = 8 (efficiency 0.22). For n = 10^6 and 10^7 the parallel code is basically no faster than the serial one: speedup stays at or below 1.08 for every p, so those problems are too small to pay back the parallel overhead.

The overhead has a few sources. Every run creates a fresh process pool, which costs several milliseconds even at p = 1 (T_P is about 7 ms above T_S at n = 10^6), and this fixed cost dominates when the serial run itself only takes 9 ms. Workers also receive their arguments and send back their counts through inter-process communication, and the slowest worker decides when the run finishes (load imbalance). On top of that, the VM has only 4 vCPUs, so p = 8 is oversubscribed: 8 processes compete for 4 CPUs and the OS spends time on context switching. That is why T_P gets worse from p = 4 to p = 8 and the total overhead T_o jumps from 0.53 s to 2.01 s at n = 10^8.

Efficiency falls as p grows for every n, but it rises with problem size. At p = 4 it goes from 0.13 (n = 10^6) to 0.27 (10^7) to 0.52 (10^8), because the fixed overhead is spread over more useful work. This is the isoefficiency idea: to keep efficiency up while p grows, n has to grow too. The bonus estimate says p = 2 needs about 1.3 x 10^7 samples to hold E >= 0.6, while for p = 4 and p = 8 the fit levels off below 0.6 on this machine (only 3 data points, so this is a rough estimate).

The serial fraction at n = 10^8 is about 0.31 for p = 2 and p = 4, so by Amdahl's law the speedup is capped near 1/f, roughly 3.2. In other words the program behaves as if about 70% of it is parallel. This f is experimentally determined, so it lumps all overheads together and not only truly serial code. The jump to 0.50 at p = 8 shows the cost of oversubscription. The scalability limit here comes from overhead and the 4 available vCPUs, not from the algorithm, since Monte-Carlo sampling itself is embarrassingly parallel.
