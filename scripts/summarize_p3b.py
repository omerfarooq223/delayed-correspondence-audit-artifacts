"""Summarize the frozen P3B estimands with seed-level uncertainty."""

import itertools
import json
from pathlib import Path

import numpy as np

PROXIES = ("entropy", "batch_variance", "predictive_kl", "update_gap_sq")


def rank(values):
    values = np.asarray(values)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def rho(x, y):
    rx, ry = rank(x), rank(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def summary(values):
    defined = np.asarray([v for v in values if v is not None])
    n = len(defined)
    avg = float(defined.mean()) if n else None
    half = 2.364624252 * defined.std(ddof=1) / np.sqrt(n) if n == 8 else None
    return {
        "seed_values": list(values),
        "mean": avg,
        "positive_seeds": int((defined > 0).sum()),
        "undefined_seeds": 8 - n,
        "interval95": [avg - half, avg + half] if half is not None else None,
    }


def gate(stat, minimum):
    return stat["undefined_seeds"] == 0 and stat["mean"] >= minimum and stat["positive_seeds"] >= 6


def main():
    path = Path("experiments/p3b")
    rows = [json.loads(line) for line in (path / "factorial.jsonl").read_text().splitlines()]
    names = ("seed", "state", "law", "radius", "axis", "clock", "size")
    expected = itertools.product(
        range(31201, 31209),
        range(4),
        ("equal", "mixed"),
        (0, 0.5, 2),
        (0, 1),
        (0, 0.5, 1),
        (2, 4),
    )
    assert len(rows) == 2304
    assert {tuple(r[n] for n in names) for r in rows} == set(expected)
    groups = {seed: [r for r in rows if r["seed"] == seed] for seed in range(31201, 31209)}
    out = {"radius": {}, "proxy": {}}
    for axis in (0, 1):
        values = []
        for group in groups.values():
            base = [
                r
                for r in group
                if r["law"] == "mixed" and r["size"] == 2 and r["clock"] == 0 and r["axis"] == axis
            ]
            values.append(
                float(
                    np.mean([abs(r["frozen"]) for r in base if r["radius"] == 2])
                    - np.mean([abs(r["frozen"]) for r in base if r["radius"] == 0.5])
                )
            )
        result = summary(values)
        result["passes"] = gate(result, 0.002)
        out["radius"][str(axis)] = result
    out["radius_joint_pass"] = all(x["passes"] for x in out["radius"].values())
    target = [
        r
        for r in rows
        if r["law"] == "mixed"
        and r["size"] == 2
        and r["clock"] == 0
        and r["axis"] == 0
        and r["radius"] == 2
    ]
    for metric in ("frozen", "continued", "expected_continued"):
        result = summary(
            [float(np.mean([r[metric] for r in target if r["seed"] == s])) for s in groups]
        )
        if metric == "continued":
            result["passes"] = gate(result, 0.002)
        out[f"target_{metric}"] = result
    out["target_benefit_count"] = sum(r["continued"] >= 0.002 for r in target)
    out["target_harm_count"] = sum(r["continued"] <= -0.002 for r in target)
    active = [r for r in rows if r["law"] == "mixed" and r["radius"] > 0 and r["clock"] < 1]
    for direction in ("absolute", "signed"):
        results = {}
        for p in PROXIES:
            values = []
            for s in groups:
                subset = [r for r in active if r["seed"] == s]
                y = [r["continued"] for r in subset]
                values.append(
                    rho([r[p] for r in subset], np.abs(y) if direction == "absolute" else y)
                )
            result = summary(values)
            result["passes"] = gate(result, 0.30)
            results[p] = result
        a = results["batch_variance"]["seed_values"]
        b = results["entropy"]["seed_values"]
        gain = summary(
            [x - y if x is not None and y is not None else None for x, y in zip(a, b, strict=True)]
        )
        gain["passes"] = gate(gain, 0.10)
        results["variance_minus_entropy"] = gain
        out["proxy"][direction] = results
    uncertain_equiv = [
        r for r in rows if (r["law"] == "equal" or r["radius"] == 0) and r["clock"] < 1
    ]
    assert all(r["entropy"] > 0 and r["update_gap_sq"] < 1e-24 for r in uncertain_equiv)
    assert all(
        r["update_gap_sq"] < 1e-24 and abs(r["continued"]) < 1e-12 for r in rows if r["clock"] == 1
    )
    assert min(r["continuation_step_min"] for r in rows) > 1e-12
    out["uncertain_equivalent_rows"] = len(uncertain_equiv)
    out["active_rows"] = len(active)
    out["active_small_with_gap"] = sum(
        abs(r["continued"]) < 0.002 and r["update_gap_sq"] > 1e-24 for r in active
    )
    out["active_nonzero_gap"] = sum(r["update_gap_sq"] > 1e-24 for r in active)
    out["max_continuation_change_in_signed_gap"] = max(
        abs(r["continued"] - r["frozen"]) for r in rows
    )
    out["cells"] = []
    for law, r, axis, clock, size in itertools.product(
        ("equal", "mixed"), (0, 0.5, 2), (0, 1), (0, 0.5, 1), (2, 4)
    ):
        key = (law, r, axis, clock, size)
        selected = [row for row in rows if tuple(row[n] for n in names[2:]) == key]
        fields = (
            "accuracy",
            "entropy",
            "label_entropy",
            "variance",
            "batch_variance",
            "diameter",
            "update_gap_sq",
            "frozen",
            "continued",
            "expected_continued",
            "pointwise_abs_continued",
            "tagged_frozen_loss",
            "anonymous_frozen_loss",
            "no_update_loss",
        )
        stats = {f: float(np.mean([row[f] for row in selected])) for f in fields}
        stats["frozen_abs"] = float(np.mean([abs(row["frozen"]) for row in selected]))
        stats["continued_abs"] = float(np.mean([abs(row["continued"]) for row in selected]))
        stats["llp_frozen_losses"] = {
            m: float(np.mean([row["llp_frozen_losses"][m] for row in selected]))
            for m in ("easy", "pm", "upm")
        }
        out["cells"].append(dict(zip(names[2:], key, strict=True)) | stats)
    (path / "factorial_summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
