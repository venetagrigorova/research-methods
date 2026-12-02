# PCA vs t-SNE vs UMAP benchmark

## Setup (once)

**Mac / Linux:**

```bash
cd "<this folder>"
bash setup_env.sh
```

This creates a Python 3.13 environment in `~/.venvs/dr-benchmark`, installs the exact package versions from `requirements.txt`, registers a Jupyter kernel called **"Python 3.13 (dr-benchmark)"**, and caches MNIST so the notebook runs offline afterwards.

**Windows (PowerShell):**

```powershell
py -3.13 -m venv $HOME\.venvs\dr-benchmark
& $HOME\.venvs\dr-benchmark\Scripts\python -m pip install -r requirements.txt
& $HOME\.venvs\dr-benchmark\Scripts\python -m ipykernel install --user --name dr-benchmark --display-name "Python 3.13 (dr-benchmark)"
```

**Intel Macs:** `numba==0.68.1` has no Intel-Mac build, so `requirements.txt` won't install there. Run the benchmark on an Apple Silicon Mac, Windows or Linux instead. Pinning older versions would change the results.

## Run

```bash
~/.venvs/dr-benchmark/bin/jupyter lab dr_benchmark.ipynb
```

Select the **"Python 3.13 (dr-benchmark)"** kernel. Set `QUICK = True` for the demo (~1–2 min) or `QUICK = False` for the full benchmark (~30 min).

Metrics: runtime, trustworthiness (k = 10), 5-NN accuracy in 2D. Outputs:

| | full mode | quick mode |
|---|---|---|
| one row per run | `results_full.csv` | `results_quick.csv` |
| median / IQR per method | `results_full_summary.csv` | `results_quick_summary.csv` |
| Friedman tests | `stats.csv` | `stats_quick.csv` |
| plots (PNG) | `figures_full/` | `figures_quick/` |

Quick mode never overwrites the full results. Its Friedman tests are flagged as unreliable: with only 2 repeats and 3 methods, p can't go below 0.135.

## Repeatability notes

- All package versions are pinned. The notebook also writes the versions it actually ran with into every row of the results CSV, so a result can always be traced back to its environment.
- Seeds are fixed (`BASE_SEED = 42`). Quality metrics and embeddings should come out identical on the same machine. Across different CPUs they can differ in the last decimals because of floating-point differences.
- Runtimes depend on the machine. Compare methods within one machine, and report which laptop the numbers came from (CPU model, RAM). Close other apps and keep the laptop plugged in during the full run.
