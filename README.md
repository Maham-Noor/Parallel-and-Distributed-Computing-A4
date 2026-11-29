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
- Cores / threads: 4
- RAM: 16,131 MB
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