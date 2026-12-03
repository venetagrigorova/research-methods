# Fast or Faithful? Benchmarking PCA, t-SNE and UMAP

## What we are testing

Many datasets describe each item with hundreds of numbers. A handwritten digit image of
28 × 28 pixels, for example, is 784 numbers. People can't look at 784 dimensions, so
**dimensionality reduction** methods turn every item into one dot on a flat 2D map.
A good map puts similar items close together.

We compare three widely used methods that do this:

- **PCA**: fast and simple (linear).
- **t-SNE**: known for very clean maps, but slow.
- **UMAP**: a newer method that aims for t-SNE's quality at a lower cost.

We measure three things:

1. **Runtime**: how long a method takes (seconds).
2. **Trustworthiness**: are neighbours on the map really similar in the original data? (0 to 1)
3. **5-NN accuracy**: can you guess an image's digit from its 5 closest dots on the map? (%)

We use two datasets of handwritten digits: the small scikit-learn **digits** dataset
(1,797 images, works offline) and random samples of 1,000 to 10,000 images from **MNIST**,
to see how the methods scale. Every setting is repeated 10 times, and a Friedman test
checks whether the differences are real or just chance.

![One example of each digit from the two datasets](figures_full/dataset_examples.png)

*One example of each digit. Top: scikit-learn digits (8 × 8 pixels). Bottom: MNIST (28 × 28 pixels).*

## Results at a glance

**What the maps look like.** Each dot is one image, coloured by its digit. PCA mixes the
digits together; t-SNE and UMAP form ten clear groups.

![2D maps of the digits dataset made by PCA, t-SNE and UMAP](figures_full/embeddings_digits.png)

**All three criteria at 10,000 MNIST images.** UMAP comes close to t-SNE's quality while
being about 5× faster. PCA is almost instant but keeps far fewer true neighbours.

![Runtime, trustworthiness and 5-NN accuracy at 10,000 images](figures_full/overview_n10000.png)

**How runtime grows with more data** (log scale: each grid line is 10× the one below).
With 10× more images, UMAP takes about 9× longer and t-SNE about 19× longer.

![Runtime per dataset and size](figures_full/runtime_s.png)

## What's in this folder

| File | What it is |
|---|---|
| `dr_benchmark.ipynb` | The benchmark notebook |
| `requirements.txt`, `setup_env.sh` | Exact package versions and a setup script |
| `results_full.csv` | Raw results of the full benchmark, one row per run |
| `results_full_summary.csv` | Median and spread per method and dataset size |
| `stats.csv` | Friedman test results |
| `figures_full/` | Plots as PNG files |
| `paper/` | The paper (LaTeX) |

`results_full.csv` also contains peak memory and a distance correlation, which we
measured but did not use in the paper (see its limitations section).

## How to run it

### 1. Set up (once)

You need **Python 3.13**. On a Mac, install it with `brew install python@3.13` if needed.

**Mac / Linux**, in a terminal in this folder:

```bash
bash setup_env.sh
```

**Windows** (PowerShell, in this folder):

```powershell
py -3.13 -m venv $HOME\.venvs\dr-benchmark
& $HOME\.venvs\dr-benchmark\Scripts\python -m pip install -r requirements.txt
& $HOME\.venvs\dr-benchmark\Scripts\python -m ipykernel install --user --name dr-benchmark --display-name "Python 3.13 (dr-benchmark)"
```

This installs the exact package versions we used and downloads MNIST once, so the
notebook works offline afterwards. (It doesn't work on older Intel Macs; use another laptop.)

### 2. Open the notebook

```bash
~/.venvs/dr-benchmark/bin/jupyter lab dr_benchmark.ipynb
```

Choose the kernel **"Python 3.13 (dr-benchmark)"**, then run all cells.

### 3. Choose what to run

Two settings at the top of the notebook control this:

| Goal | `QUICK` | `REUSE_RESULTS` | Time |
|---|---|---|---|
| **Live demo** (really runs, small data, 2 repeats) | `True` | `False` | ~2 min |
| **Show our saved results** and remake plots and stats | `False` | `True` | ~15 s |
| **Run the full benchmark again** (10 repeats, up to 10,000 images) | `False` | `False` | ~30–40 min |

Quick mode saves to separate files (`results_quick.csv`, `figures_quick/`), so it never
overwrites the full results.

## Good to know

- Runtimes depend on the laptop. Our results come from a MacBook Pro (Apple M4, 16 GB RAM).
  For a full run, close other apps and keep the laptop plugged in.
- Seeds are fixed, so the quality numbers come out the same on the same machine.
