"""Render P2A figures from the frozen validation summary."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SETTINGS = (
    ("P1A/scalar/randomized", "P1A random"),
    ("P1B/nonmirrored/randomized", "P1B nonmirror random"),
    ("P1B/nonmirrored/partial", "P1B nonmirror partial"),
    ("P1B/mirrored/randomized", "P1B mirror random"),
    ("P1B/mirrored/partial", "P1B mirror partial"),
)
BLUE, GOLD = "#126282", "#AF5909"


def save(fig, output, name):
    for extension in ("svg", "pdf"):
        metadata = {"Date": None} if extension == "svg" else {"CreationDate": None}
        path = output / f"{name}.{extension}"
        fig.savefig(path, metadata=metadata)
        if extension == "svg":
            path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))
    plt.close(fig)


def online_figure(summary, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.75), layout="constrained")
    for i, (key, label) in enumerate(SETTINGS):
        row = summary[key]
        mean, low, high = row["online_gap_interval"]
        left.errorbar(mean, i, xerr=[[mean - low], [high - mean]], fmt="o", color=BLUE, capsize=3)
        all_groups = row["strata"]["all"]
        right.scatter(all_groups["correct"], i, color=GOLD, marker="D", s=25)
        left.set_yticks(range(len(SETTINGS)), [label for _, label in SETTINGS])
    left.axvline(0, color="0.55", linewidth=0.7)
    left.axvline(0.02, color="0.55", linewidth=0.7, linestyle="--")
    left.set(xlabel="Online loss gap (nats/decision)", title="(a) Anonymous minus tagged")
    right.axvline(0.5, color="0.55", linewidth=0.7, linestyle="--")
    right.set(xlabel="Origin MAP accuracy", title="(b) Anonymous assignment", xlim=(0.47, 1.02))
    right.set_yticks(range(len(SETTINGS)), [])
    for axis in (left, right):
        axis.set_ylim(len(SETTINGS) - 0.5, -0.5)
        axis.grid(axis="x", alpha=0.18)
    save(fig, output, "p2a_online")


def fork_figure(summary, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.75), layout="constrained")
    for i, (key, label) in enumerate(SETTINGS):
        row = summary[key]
        horizons = row["strata"]["all"]
        offsets = [i - 0.16, i, i + 0.16]
        for h, marker, position in zip(("1", "8", "32"), ("o", "^", "D"), offsets, strict=True):
            left.scatter(
                horizons[h]["signed"],
                position,
                marker=marker,
                color=BLUE,
                s=23,
                label=("1 decision" if h == "1" else f"{h} decisions") if i == 0 else None,
            )
        for field, marker, color, shift, name in (
            ("entropy_loss32", "o", GOLD, -0.1, "Origin entropy"),
            ("vg_loss32", "D", BLUE, 0.1, "Score variance"),
        ):
            values = [s[field] for s in row["seed_rows"] if s[field] is not None]
            if values:
                right.scatter(
                    sum(values) / len(values),
                    i + shift,
                    color=color,
                    marker=marker,
                    s=23,
                    label=name if i == 0 else None,
                )
        left.set_yticks(range(len(SETTINGS)), [label for _, label in SETTINGS])
    left.set(xlabel="Isolated loss gap (nats/decision)", title="(a) Signed one-update effects")
    right.set(xlabel="Mean within-seed Pearson r", title="(b) Absolute 32-decision effects")
    right.set_yticks(range(len(SETTINGS)), [])
    for axis in (left, right):
        axis.axvline(0, color="0.55", linewidth=0.7)
        axis.set_ylim(len(SETTINGS) + 0.55, -0.55)
        axis.grid(axis="x", alpha=0.18)
        axis.legend(loc="lower right", frameon=False, fontsize=7)
    save(fig, output, "p2a_forks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "pivot-p2a",
            "pdf.fonttype": 42,
        }
    )
    summary = json.loads(args.summary.read_text())
    online_figure(summary, args.output)
    fork_figure(summary, args.output)


if __name__ == "__main__":
    main()
