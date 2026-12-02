"""Figures for the paper, drawn at LNCS text width (12.2 cm) so that labels stay readable in print.

Same plots as in dr_benchmark.ipynb, re-drawn smaller with larger relative fonts.
Usage (from the paper/ folder, in the dr-benchmark environment):
    python paper_figures.py ../results_full.csv
Writes vector PDFs to images/.
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "../results_full.csv"
OUT = "images"
os.makedirs(OUT, exist_ok=True)

METHODS = ["PCA", "t-SNE", "UMAP"]
COLORS = {"PCA": "#257de0", "t-SNE": "#f47230", "UMAP": "#00b894"}   # same as the notebook
W = 4.8   # LNCS text width in inches

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

res = pd.read_csv(RESULTS)
groups = list(res.groupby(["dataset", "n"], sort=False).groups.keys())
labels = [f"digits\n{n:,}" if d == "digits" else f"MNIST\n{n:,}" for d, n in groups]
n_rep = res["repeat"].nunique()
offsets = {m: (i - 1) * 0.24 for i, m in enumerate(METHODS)}


def dot_iqr(ax, metric, log=False):
    """Every repeat as a faint dot; median as a large marker with an IQR bar."""
    rng = np.random.default_rng(0)
    for method in METHODS:
        for gi, (d, n) in enumerate(groups):
            v = res.query("dataset == @d and n == @n and method == @method")[metric].to_numpy()
            x = gi + offsets[method]
            ax.scatter(x + rng.uniform(-0.04, 0.04, len(v)), v, s=4, color=COLORS[method], alpha=0.35, lw=0)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.errorbar(x, med, yerr=[[med - q1], [q3 - med]], fmt="o", ms=4, color=COLORS[method],
                        mec="white", mew=0.6, elinewidth=1.2, capsize=0, label=method if gi == 0 else None)
    ax.set_xticks(range(len(groups)), labels)
    ax.grid(axis="x", visible=False)
    if log:
        ax.set_yscale("log")


# --- Fig: runtime ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W, 1.6))
dot_iqr(ax, "runtime_s", log=True)
ax.set_ylabel("Runtime (seconds, log scale)")
ax.set_xlabel("Dataset and number of images")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), title="Method", title_fontsize=7)
fig.savefig(f"{OUT}/runtime.pdf")
plt.close(fig)

# --- Fig: trustworthiness and kNN accuracy side by side ---------------------------
fig, axes = plt.subplots(1, 2, figsize=(W, 1.85))
dot_iqr(axes[0], "trustworthiness")
axes[0].set_title("(a) Trustworthiness (k = 10)", loc="left")
axes[0].set_ylabel("Score (0 to 1, higher is better)")
dot_iqr(axes[1], "knn5_acc")
axes[1].set_title("(b) 5-NN accuracy in the 2D map", loc="left")
axes[1].set_ylabel("Accuracy (higher is better)")
axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
for ax in axes:
    ax.set_xticks(range(len(groups)), [lab.replace("MNIST\n", "").replace(",000", "k") for lab in labels])
    ax.set_xlabel("Dataset (MNIST unless marked)")
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{OUT}/quality.pdf")
plt.close(fig)

# --- Fig: overview bars at the largest MNIST size ----------------------------------
n_big = res.loc[res.dataset == "mnist", "n"].max()
big = res[(res.dataset == "mnist") & (res.n == n_big)].groupby("method")[
    ["runtime_s", "trustworthiness", "knn5_acc"]].median().loc[METHODS]
panels = [
    ("runtime_s", "Time to compute", "seconds, lower is better", lambda v: f"{v:.2f} s" if v < 1 else f"{v:.1f} s"),
    ("trustworthiness", "Neighbours kept", "trustworthiness, 0 to 1", lambda v: f"{v:.2f}"),
    ("knn5_acc", "Digits told apart", "5-NN accuracy", lambda v: f"{v:.0%}"),
]
fig, axes = plt.subplots(1, 3, figsize=(W, 1.25), sharey=True)
ypos = np.arange(3)[::-1]          # PCA on top
for ax, (metric, title, sub, fmt) in zip(axes, panels):
    vals = big[metric].to_numpy()
    ax.barh(ypos, vals, height=0.62, color=[COLORS[m] for m in METHODS], edgecolor="white", linewidth=1)
    top = vals.max() if metric == "runtime_s" else 1.0
    ax.set_xlim(0, top * 1.38)
    for yy, v in zip(ypos, vals):
        ax.text(v + top * 0.03, yy, fmt(v), ha="left", va="center", fontsize=7, weight="bold", color="#191919")
    ax.set_yticks(ypos, METHODS)
    ax.set_title(f"{title}\n", loc="left", weight="bold")
    ax.text(0, 1.06, sub, transform=ax.transAxes, fontsize=6.5, color="#666666")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    if metric == "knn5_acc":
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xticks([0, 0.5, 1.0])
    elif metric == "trustworthiness":
        ax.set_xticks([0, 0.5, 1.0])
fig.tight_layout(w_pad=1.0)
fig.savefig(f"{OUT}/overview.pdf")
plt.close(fig)

# --- Fig: digits embeddings (recomputed with the benchmark's first seed) ----------
import inspect
import umap
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

threadpool_limits(1)
warnings.filterwarnings("ignore")
digits = load_digits()
X, y = digits.data / 16.0, digits.target
seed = int(res["seed"].min())
extra = ({"compatibility_layout": True} if "compatibility_layout" in inspect.signature(umap.UMAP).parameters else {})
emb = {
    "PCA": PCA(n_components=2, random_state=seed).fit_transform(X),
    "t-SNE": TSNE(n_components=2, perplexity=30, random_state=seed, n_jobs=1).fit_transform(X),
    "UMAP": umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=seed, n_jobs=1,
                      **extra).fit_transform(X),
}
fig, axes = plt.subplots(1, 3, figsize=(W, 1.42))
cmap = plt.get_cmap("tab10")
for ax, m in zip(axes, METHODS):
    e = emb[m]
    ax.scatter(e[:, 0], e[:, 1], c=y, cmap=cmap, vmin=-0.5, vmax=9.5, s=1.2, lw=0, rasterized=True)
    for d in range(10):
        cx, cy = np.median(e[y == d], axis=0)
        ax.text(cx, cy, str(d), fontsize=6.5, weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=cmap(d), lw=0.8, alpha=0.9))
    ax.set_title(m)
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
fig.tight_layout(w_pad=0.6)
fig.savefig(f"{OUT}/embeddings_digits.pdf", dpi=300)
plt.close(fig)
print("figures written to", OUT)
