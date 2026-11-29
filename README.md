# PDC-A4: Parallel Performance Analyzer

**Course:** Parallel & Distributed Computing - Assignment 4 (Message-Passing Paradigm)
**Chosen workload:** Option 3 - Monte-Carlo estimation of pi with `n` samples.

## Description
A serial NumPy implementation (T_S) is compared with a parallel version using Python
`multiprocessing.Pool` with p = 1, 2, 4, 8 workers on n = 10^6, 10^7, 10^8 samples. Each
configuration is run 5 times and the **median** is used. Metrics (speedup, efficiency, cost,
total overhead, serial fraction) are computed and plotted automatically.

## Machine specs
- CPU model: Intel(R) Core(TM) i5-8350U CPU @ 1.70GHz
- Cores / threads: 4 cores / 8 threads
- RAM: 16 GB
- OS: Microsoft Windows 11 Pro
- Python version: Python 3.14.6

## Install and run
```bash
pip install -r requirements.txt
python src/main.py          # runs experiments -> metrics -> plots (one command)
```
Use `python src/main.py --quick` for a fast smoke test.

## Project layout
```
src/main.py      experiments (serial + parallel, timing, CSV)
src/metrics.py   speedup, efficiency, cost, overhead, serial fraction
src/plot.py      figures
results/         raw_timings.csv, metrics.csv
figures/         generated plots
```

## Results
```
====================================================================================================
PERFORMANCE METRICS (median of repeated runs)
====================================================================================================
          n  p    T_S    T_P speedup efficiency   cost overhead serial_fraction
  1,000,000  1 0.0232 0.0323   0.720      0.720 0.0323   0.0090             NaN
  1,000,000  2 0.0232 0.0218   1.064      0.532 0.0437   0.0204          0.8801
  1,000,000  4 0.0232 0.0129   1.797      0.449 0.0517   0.0285          0.4088
  1,000,000  8 0.0232 0.0175   1.328      0.166 0.1400   0.1167          0.7179
 10,000,000  1 0.2028 0.2006   1.011      1.011 0.2006  -0.0022             NaN
 10,000,000  2 0.2028 0.1435   1.413      0.706 0.2871   0.0843          0.4159
 10,000,000  4 0.2028 0.1216   1.668      0.417 0.4862   0.2835          0.4661
 10,000,000  8 0.2028 0.1033   1.962      0.245 0.8266   0.6238          0.4395
100,000,000  1 2.0270 1.9590   1.035      1.035 1.9590  -0.0679             NaN
100,000,000  2 2.0270 1.4281   1.419      0.710 2.8561   0.8292          0.4091
100,000,000  4 2.0270 1.1239   1.804      0.451 4.4955   2.4686          0.4060
100,000,000  8 2.0270 1.1595   1.748      0.219 9.2763   7.2493          0.5109

Bonus - problem size needed to keep E >= 0.6 as p doubles:
  p=2: reached at n = 10,000,000 (measured)
  p=4: not reached up to n = 100,000,000; estimated n ~ 182,679,020 (extrapolated)
  p=8: not reached up to n = 100,000,000; estimated n ~ 536,465,896 (extrapolated)

```

## Figures
![Execution time](figures/time_vs_p.png)
![Speedup](figures/speedup_vs_p.png)
![Efficiency](figures/efficiency_vs_p.png)
![Total overhead](figures/overhead_vs_p.png)
![Dashboard](figures/dashboard.png)

## Analysis

**Setup.** Experiments ran on an Intel Core i5-8350U (4 cores / 8 threads, 15 W
laptop CPU) with 16 GB RAM. T_S is a single-process NumPy implementation; the
parallel version uses a persistent multiprocessing pool, so process start-up is
excluded and only compute plus task dispatch/collection is measured. This is a
strong-scaling experiment: n is fixed while p grows.

**Speedup and parallel fraction.** Speedup is far below the ideal line. The best
values are 1.96 (n = 10^7, p = 8) and 1.80 (n = 10^8, p = 4), and the curves flatten
after p = 4. The Karp-Flatt serial fraction is about 0.41 for n = 10^7 and 10^8 at
p = 2 and p = 4. By Amdahl's law, f = 0.41 limits speedup to 1/f ~ 2.4, which matches
the observed plateau of roughly 1.8-2.0. Monte-Carlo sampling is embarrassingly
parallel (each worker returns a single integer), so this f is not truly serial code.
It measures everything that fails to scale. At n = 10^8 it rises from 0.41 (p = 4)
to 0.51 (p = 8), which indicates overhead that grows with p rather than a fixed
serial portion.

**Overhead sources.** At n = 10^8 total overhead is 0.83 s, 2.47 s and 7.25 s for
p = 2, 4, 8, and cost rises from 1.96 s to 9.28 s while the useful work is only
about 2.03 s. Overhead at fixed p grows roughly in proportion to n (p = 8: 0.62 s at
n = 10^7 vs 7.25 s at n = 10^8), so it is not a fixed start-up or communication
cost. It is contention inside the computation. Each worker streams arrays of 10^6
doubles through memory, so the kernel is likely limited by shared memory bandwidth
and cache, and a 15 W laptop CPU also lowers its clock speed when many cores are
busy. At p = 8 two logical threads share each physical core, and hyper-threading
gave no gain (T_P = 1.124 s at p = 4 vs 1.160 s at p = 8). For n = 10^6, fixed
costs (task dispatch, pickling, scheduling) matter: the run takes only ~23 ms, the
p = 1 pool run is slower than serial (S = 0.72), and p = 8 is slower than p = 4.

**Efficiency and scalability.** Efficiency falls from ~0.71 at p = 2 to ~0.45 at
p = 4 and 0.17-0.25 at p = 8. Only p = 2 with n >= 10^7 reaches E >= 0.6. Values
slightly above 1 at p = 1 (and the small negative overhead) are measurement noise,
not real superlinear speedup. The efficiency curves for n = 10^7 and n = 10^8 almost
coincide (0.417 vs 0.451 at p = 4; 0.245 vs 0.219 at p = 8), so enlarging the
problem does not restore efficiency. Good isoefficiency needs overhead to grow
slower than work, and here it grows about as fast. The extrapolated sizes in the
bonus output (~183 M for p = 4, ~536 M for p = 8) assume a fixed overhead and are
therefore optimistic. The practical scalability limit on this machine is about 2x.
Possible improvements are smaller cache-friendly batches to reduce memory traffic,
or a compiled kernel.
