"""Plot paired P3C results from the archived summaries."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("experiments/p3c")
strata = json.loads((root / "strata.json").read_text())
shd = json.loads((root / "shd.json").read_text())
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#83919d",
        "axes.labelcolor": "#243747",
        "xtick.color": "#243747",
        "ytick.color": "#243747",
        "text.color": "#243747",
    }
)
fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.16), layout="constrained")
colors = ("#156383", "#aa4c14")
keys = ("batch_variance", "predictive_kl")
for j, (label, key) in enumerate(
    (("Pooled", "within_seed_pooled"), ("Within regime", "within_seed_within_cell_rank"))
):
    rows = [strata[key][proxy] for proxy in keys]
    mid = np.array([r["mean"] for r in rows])
    lo, hi = np.array([r["interval95"] for r in rows]).T
    left.errorbar(
        mid,
        np.arange(2) + (j - 0.5) * 0.20,
        xerr=[mid - lo, hi - mid],
        color=colors[j],
        fmt=("o", "s")[j],
        capsize=2.5,
        label=label,
    )
left.set(
    yticks=[0, 1],
    yticklabels=["Score variance", "Predictive KL"],
    xlabel="Spearman correlation with absolute loss change",
)
left.set_title("(a) Proxy rankings across eight seeds", loc="left", pad=25, weight="bold")
left.set_ylim(1.8, -0.4)
for j, (label, key) in enumerate(
    (("Exact", "exact_random_minus_variance"), ("GeneralUPM", "upm_random_minus_variance"))
):
    row = shd["contrasts"][key]
    mid = row["mean"]
    lo, hi = row["interval"]
    right.scatter(
        row["means"],
        np.arange(4) + (j - 0.5) * 0.20,
        color=colors[j],
        marker=("o", "s")[j],
        s=19,
        label=label,
    )
    right.errorbar(
        mid,
        4 + (j - 0.5) * 0.23,
        xerr=[[mid - lo], [hi - mid]],
        color=colors[j],
        fmt=("o", "s")[j],
        capsize=2.5,
    )
right.set(
    yticks=range(5),
    yticklabels=["Speaker 2", "Speaker 3", "Speaker 6", "Speaker 7", "Mean"],
    xlabel="Random minus variance schedule loss (nats)",
)
right.set_title("(b) Matched SHD purchases", loc="left", pad=25, weight="bold")
right.set_ylim(4.65, -0.6)
for ax in (left, right):
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncols=2,
        frameon=False,
        fontsize=7.5,
        borderaxespad=0,
        columnspacing=1.1,
    )
    ax.set_axisbelow(True)
    ax.axvline(0, color="#748594", linestyle="--", linewidth=0.75, zorder=1)
    ax.grid(axis="x", color="#e3e9ee", linewidth=0.65)
fig.savefig("paper/figures/p3c/robustness_and_shd.pdf", metadata={"CreationDate": None})
