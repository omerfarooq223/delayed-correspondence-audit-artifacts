"""Compute the frozen P2A descriptive summaries from validation JSONL."""

import argparse
import json
from collections import defaultdict
from math import sqrt
from statistics import StatisticsError, correlation, fmean, stdev


def corr(rows, x, y):
    try:
        return correlation([r[x] for r in rows], [r[y] for r in rows])
    except StatisticsError:
        return None


def interval(values):
    center = fmean(values)
    width = 1.96 * stdev(values) / sqrt(len(values))
    return [center, center - width, center + width]


def measures(groups):
    output = {
        key: fmean(r[key] for r in groups)
        for key in (
            "correct",
            "true_mass",
            "entropy",
            "vg",
            "parameter_disagreement_sq",
        )
    }
    output["count"] = len(groups)
    output["zero_separation"] = sum(r["score_separation_sq"] == 0 for r in groups)
    for h in ("1", "8", "32"):
        rows = [r["horizons"][h] for r in groups if h in r["horizons"]]
        if rows:
            output[h] = {
                key: fmean(r[key] for r in rows)
                for key in (
                    "signed",
                    "absolute",
                    "mean_absolute",
                )
            }
            output[h]["count"] = len(rows)
    return output


def stratify(groups):
    strata = defaultdict(list)
    for row in groups:
        keys = (
            "same_label" if row["same_labels"] else "mixed_label",
            "same_feature" if row["same_features"] else "different_feature",
            "crossing" if row["crossing"] else "noncrossing",
            "low_entropy" if row["entropy"] < 0.8 else "high_entropy",
            "zero_vg" if row["vg"] == 0 else "low_vg" if row["vg"] < 0.01 else "high_vg",
        )
        for key in ("all", *keys, "/".join(keys)):
            strata[key].append(row)
    return {key: measures(rows) for key, rows in sorted(strata.items())}


def summarize(rows):
    groups = [group for row in rows for group in row["groups"]]
    seed_rows = []
    for row in rows:
        tagged, anon = (row["online"][method] for method in ("tagged", "anonymous"))
        relevant = [
            dict(g, loss32=g["horizons"]["32"]["absolute"], signed32=g["horizons"]["32"]["signed"])
            for g in row["groups"]
            if g["score_separation_sq"] > 0 and "32" in g["horizons"]
        ]
        seed_rows.append(
            {
                "seed": row["seed"],
                "online_difference": anon["loss"] - tagged["loss"],
                "origin_accuracy": fmean(g["correct"] for g in row["groups"]),
                **{
                    f"{x}_{y}": corr(relevant, x, y)
                    for x, y in (
                        ("entropy", "vg"),
                        ("entropy", "parameter_disagreement_sq"),
                        ("vg", "parameter_disagreement_sq"),
                        ("entropy", "loss32"),
                        ("vg", "loss32"),
                        ("entropy", "signed32"),
                        ("vg", "signed32"),
                    )
                },
            }
        )
    loss_diffs = [row["online_difference"] for row in seed_rows]
    improvements = [
        r["vg_loss32"] - r["entropy_loss32"]
        for r in seed_rows
        if r["vg_loss32"] is not None and r["entropy_loss32"] is not None
    ]
    cancellation = [
        g["horizons"]["32"]
        for g in groups
        if g["score_separation_sq"] > 0
        and "32" in g["horizons"]
        and g["horizons"]["32"]["mean_absolute"] > 0
    ]
    output = {
        "online": {
            method: {
                k: fmean(r["online"][method][k] for r in rows)
                for k in ("loss", "hard", "spike", "early", "late")
            }
            for method in ("tagged", "anonymous")
        },
        "online_gap_interval": interval(loss_diffs),
        "n_online_gap_ge_002": sum(x >= 0.02 for x in loss_diffs),
        "seed_rows": seed_rows,
        "strata": stratify(groups),
        "cancellation_count": len(cancellation),
        "cancellation_fraction": fmean(
            r["absolute"] <= 0.5 * r["mean_absolute"] for r in cancellation
        )
        if cancellation
        else None,
        "mean_correlation_improvement": fmean(improvements) if improvements else None,
        "n_correlation_improved": sum(v > 0 for v in improvements),
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results")
    args = parser.parse_args()
    settings = defaultdict(list)
    with open(args.results) as source:
        for line in source:
            row = json.loads(line)
            key = "/".join(row[k] for k in ("dataset", "regime", "schedule"))
            settings[key].append(row)
    print(json.dumps({key: summarize(rows) for key, rows in settings.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
