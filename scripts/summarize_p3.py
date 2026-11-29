"""Recompute P3 metrics from archived predictions; no dataset/model execution."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def interval(values):
    v = np.array(values)
    mean = float(v.mean())
    if len(v) < 2:
        return {"mean": mean, "interval95": None, "n_groups": len(v)}
    # P3's four speaker-group descriptive t interval; two-group forks are descriptive only.
    critical = {2: 12.706, 4: 3.182}[len(v)]
    half = critical * float(v.std(ddof=1)) / np.sqrt(len(v))
    return {"mean": mean, "interval95": [mean - half, mean + half], "n_groups": len(v)}


def summarize(rows):
    speakers = sorted({r["speaker"] for r in rows})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    groups = {}
    for m in methods:
        groups[m] = {}
        for s in speakers:
            a = [r for r in rows if r["method"] == m and r["speaker"] == s]
            groups[m][str(s)] = {
                key: float(np.mean([r[key] for r in a]))
                for key in ["loss", "full_loss", "accuracy", "brier"]
            }
    for r in rows:
        p, y = np.array(r["prediction_probabilities"]), np.array(r["targets"])
        recomputed = -(y * np.log(p) + (1 - y) * np.log1p(-p))
        np.testing.assert_allclose(recomputed[32:].mean(), r["loss"], atol=1e-13)
        np.testing.assert_allclose(recomputed.mean(), r["full_loss"], atol=1e-13)
        assert len(set(r["record_ids"])) == r["n_predictions"]
        assert r["tags"] == sum(len(u["selected"]) for u in r["updates"])
        assert all(u["window"] < r["n_predictions"] // 16 - 1 for u in r["updates"])
    result = {"methods": {}, "contrasts_vs_variance": {}, "group_metrics": groups}
    for m in methods:
        a = [r for r in rows if r["method"] == m]
        result["methods"][m] = interval([groups[m][str(s)]["loss"] for s in speakers])
        result["methods"][m].update(
            {
                "lr": sorted({r["lr"] for r in a}),
                "accuracy": float(np.mean([groups[m][str(s)]["accuracy"] for s in speakers])),
                "total_tags": sum(r["tags"] for r in a),
                "selection_seconds_per_update": float(
                    sum(r["selection_seconds"] for r in a) / sum(len(r["updates"]) for r in a)
                ),
                "update_seconds_total": float(sum(r["update_seconds"] for r in a)),
            }
        )
    comparators = [
        "exact_random",
        "exact_entropy",
        "exact_predictive_kl",
        "easy_random",
        "upm_random",
        "pm_random",
    ]
    policy_pass = True
    if "exact_variance" in methods:
        for m in comparators + [
            "exact_random_common_rate",
            "exact_entropy_common_rate",
            "exact_predictive_kl_common_rate",
        ]:
            variance = (
                "exact_variance_common_rate" if m.endswith("_common_rate") else "exact_variance"
            )
            values = [
                groups[m][str(s)]["loss"] - groups[variance][str(s)]["loss"] for s in speakers
            ]
            contrast = interval(values)
            contrast.update(
                {
                    "speaker_values": values,
                    "positive_groups": sum(v > 0 for v in values),
                    "threshold": 0.01,
                }
            )
            contrast["passes"] = contrast["mean"] >= 0.01 and contrast["positive_groups"] >= 3
            policy_pass &= contrast["passes"]
            result["contrasts_vs_variance"][m] = contrast
    else:
        policy_pass = False
    result["policy_gate_passed"] = policy_pass
    fork_groups = {}
    for s in speakers:
        seed_metrics = []
        for r in rows:
            if r["method"] == "exact" and r["speaker"] == s and r["forks"]:
                seed_metrics.append(
                    {
                        key: float(np.mean([f[key] for f in r["forks"]]))
                        for key in ["frozen16_anon_minus_tag", "continued32_anon_minus_tag"]
                    }
                )
        if seed_metrics:
            fork_groups[str(s)] = {
                key: float(np.mean([a[key] for a in seed_metrics])) for key in seed_metrics[0]
            }
    result["forks"] = {
        "count": sum(len(r["forks"]) for r in rows),
        "mixed_count": sum(f["mixed"] for r in rows for f in r["forks"]),
        "speaker_means": fork_groups,
        "note": "Only speakers with full 32-decision future horizons; do not impute absent groups.",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.results.suffix == ".gz" else open
    with opener(args.results, "rt") as f:
        rows = [json.loads(line) for line in f]
    print(json.dumps(summarize(rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
