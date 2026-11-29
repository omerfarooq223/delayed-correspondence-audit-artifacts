"""Recompute P3 paired losses from archived predictions without loading SHD."""

import gzip
import json
from pathlib import Path

import numpy as np

PAIRS = [
    ("exact_random", "exact_variance"),
    ("exact_entropy", "exact_variance"),
    ("exact_predictive_kl", "exact_variance"),
    ("easy_random", "exact_variance"),
    ("upm_random", "exact_variance"),
    ("pm_random", "exact_variance"),
    ("upm_random", "exact_random"),
    ("upm_random", "upm"),
    ("frozen", "tagged"),
]


def main():
    with gzip.open("experiments/p3/results/results.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    by_run = {}
    for row in rows:
        probabilities = np.array(row["prediction_probabilities"])[32:]
        targets = np.array(row["targets"])[32:]
        loss = -np.log(np.where(targets == 1, probabilities, 1 - probabilities)).mean()
        np.testing.assert_allclose(loss, row["loss"], rtol=0, atol=1e-13)
        key = row["speaker"], row["seed"]
        methods = by_run.setdefault(key, {})
        assert row["method"] not in methods
        if methods:
            ref = next(iter(methods.values()))
            for field in ("record_ids", "targets", "n_predictions"):
                assert ref[field] == row[field]
            assert [u["window"] for u in ref["updates"]] == [u["window"] for u in row["updates"]]
        assert all(u["window"] < row["n_predictions"] // 16 - 1 for u in row["updates"])
        assert row["tags"] == sum(len(u["selected"]) for u in row["updates"])
        for update in row["updates"]:
            selected = update["selected"]
            count = 8 if row["method"] == "tagged" else 2 if "_" in row["method"] else 0
            assert len(set(selected)) == len(selected) == count
            assert all(0 <= i < 8 for i in selected)
        methods[row["method"]] = row
    assert len(rows) == 408 and len(by_run) == 24
    for methods in by_run.values():
        assert len(methods) == 17
        for method in ("upm_random", "easy_random", "pm_random"):
            assert [u["selected"] for u in methods[method]["updates"]] == [
                u["selected"] for u in methods["exact_random"]["updates"]
            ]
        for method in ("random", "entropy", "variance", "predictive_kl"):
            a, b = methods[f"exact_{method}"], methods[f"exact_{method}_common_rate"]
            assert a["prediction_probabilities"] == b["prediction_probabilities"]
    report = {}
    speakers = sorted({speaker for speaker, _ in by_run})
    seeds = sorted({seed for _, seed in by_run})
    for a, b in PAIRS:
        values = np.array(
            [[by_run[s, r][a]["loss"] - by_run[s, r][b]["loss"] for r in seeds] for s in speakers]
        )
        means = values.mean(axis=1)
        half = 3.182446305 * means.std(ddof=1) / 2
        report[f"{a} - {b}"] = {
            "speaker_seed_matrix": values.tolist(),
            "speaker_means": means.tolist(),
            "seed_means_descriptive": values.mean(axis=0).tolist(),
            "positive_runs": int((values > 0).sum()),
            "mean": float(means.mean()),
            "interval95": [float(means.mean() - half), float(means.mean() + half)],
        }
    result = {"speakers": speakers, "seeds": seeds, "contrasts": report}
    Path("experiments/p3b/archive_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
