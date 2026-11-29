"""Audit and summarize P3L independent trajectories without reopening spike arrays."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("experiments/p3l")
PAIRS = (
    ("upm_random", "upm_mixed_random"),
    ("upm_mixed_random", "upm_variance"),
    ("frozen", "tagged"),
    ("exact_anonymous", "upm_anonymous"),
    ("exact_mixed_random", "upm_mixed_random"),
)


def summarize():
    tuning = json.loads((ROOT / "tuning.json").read_text())
    rows = json.loads((ROOT / "evaluation.json").read_text())["rows"]
    for row in rows:
        assert np.isclose(np.mean(row["losses"]), row["loss"], rtol=0, atol=1e-12)
        target_count = (
            0
            if "anonymous" in row["method"] or row["method"] == "frozen"
            else (8 if row["method"] == "tagged" else 2)
        )
        assert all(len(set(s)) == len(s) == target_count for s in row["schedule"])
        assert row["tags"] == target_count * row["updates"]
        assert len(row["losses"]) == len(row["targets"]) == row["scored"]
    datasets = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        selected = [r for r in rows if r["dataset"] == dataset]
        datasets[dataset] = {}
        groups = sorted({r["group"] for r in selected})
        for comparison in ("common", "tuned"):
            lookup = {}
            details = {}
            for method in ("frozen", *tuning["selected_rates"]):
                rate = (
                    0.01
                    if method == "frozen"
                    else (
                        tuning["common_rate"]
                        if comparison == "common"
                        else tuning["selected_rates"][method]
                    )
                )
                subset = [r for r in selected if r["method"] == method and r["rate"] == rate]
                means = {
                    g: float(np.mean([r["loss"] for r in subset if r["group"] == g]))
                    for g in groups
                }
                accuracies = {
                    g: float(np.mean([r["accuracy"] for r in subset if r["group"] == g]))
                    for g in groups
                }
                lookup[method] = means
                details[method] = {
                    "rate": rate,
                    "group_means": means,
                    "mean": float(np.mean(list(means.values()))),
                    "accuracy": float(np.mean(list(accuracies.values()))),
                    "tags": sum(r["tags"] for r in subset),
                    "scored_predictions": sum(r["scored"] for r in subset),
                    "selection_seconds": sum(r["selection_seconds"] for r in subset),
                    "training_seconds": sum(r["training_seconds"] for r in subset),
                }
            contrasts = {}
            for a, b in PAIRS:
                values = {g: lookup[a][g] - lookup[b][g] for g in groups}
                array = np.array(list(values.values()))
                mean = float(array.mean())
                threshold = 0.02 if a == "frozen" else 0.01
                directions = 6 if len(groups) == 8 else len(groups)
                result = {
                    "group_gains": values,
                    "mean": mean,
                    "positive_groups": int((array > 0).sum()),
                    "screen": bool(mean >= threshold and (array > 0).sum() >= directions),
                }
                if len(groups) == 8:
                    half = float(2.364624251 * array.std(ddof=1) / np.sqrt(8))
                    result["interval95"] = [mean - half, mean + half]
                contrasts[f"{a}_minus_{b}"] = result
            datasets[dataset][comparison] = {"methods": details, "contrasts": contrasts}
    return {"datasets": datasets, "trajectory_count": len(rows), "all_budget_checks_passed": True}


if __name__ == "__main__":
    with (ROOT / "summary.json").open("x") as out:
        json.dump(summarize(), out, indent=2, allow_nan=False)
        out.write("\n")
