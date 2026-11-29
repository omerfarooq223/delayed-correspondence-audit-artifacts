import json
from pathlib import Path

import numpy as np

checks = []


def record(name, actual, expected, tolerance=5.1e-6):
    actual = float(actual)
    assert abs(actual - expected) < tolerance, (name, actual, expected)
    checks.append({"claim": name, "recomputed": actual, "reported": expected})


def group(rows):
    result = {}
    for method in sorted({r["method"] for r in rows}):
        selected = [r for r in rows if r["method"] == method]
        speakers = sorted({r["speaker"] for r in selected})
        result[method] = {
            s: float(np.mean([r["loss"] for r in selected if r["speaker"] == s])) for s in speakers
        }
    return result


for f in [
    "experiments/p3f/evaluation.json",
    "experiments/p3g/results.json",
    "experiments/p3h/results.json",
    "experiments/p3j/results.json",
]:
    rows = json.loads(Path(f).read_text())["rows"]
    for r in rows:
        if "losses" in r:
            assert abs(np.mean(r["losses"]) - r["loss"]) < 1e-12
    print(f, len(rows), "loss rows checked")
f = json.loads(Path("experiments/p3f/evaluation.json").read_text())
means = group(f["rows"])
for method, expected in [
    ("frozen", 0.68864),
    ("tagged", 0.69366),
    ("upm_random", 0.71947),
    ("upm_variance", 0.62291),
    ("upm_transplant", 0.62284),
]:
    record("recurrent validation " + method, np.mean(list(means[method].values())), expected)
g = json.loads(Path("experiments/p3g/results.json").read_text())
gm = group([r for r in g["rows"] if r["speaker"] in [8, 9]])
record("mixed validation", np.mean(list(gm["upm_mixed_random"].values())), 0.63159)
h = json.loads(Path("experiments/p3h/results.json").read_text())
hm = group(h["rows"])
for method, expected in [("random", 0.50934), ("mixed_random", 0.40630), ("variance", 0.40297)]:
    record("holdout " + method, np.mean(list(hm[method].values())), expected)
for key, expected in [
    ("random_minus_mixed_random", 0.10303),
    ("mixed_random_minus_variance", 0.00333),
]:
    # The archived contrasts already average paired orders within speakers.
    a, b = key.split("_minus_")
    record(key, np.mean([hm[a][s] - hm[b][s] for s in hm[a]]), expected)
p2 = json.loads(Path("outputs/pivot_p2a/summary.json").read_text())["P1A/scalar/randomized"]
record("P2A entropy correlation", np.mean([r["entropy_loss32"] for r in p2["seed_rows"]]), 0.22531)
record("P2A variance correlation", np.mean([r["vg_loss32"] for r in p2["seed_rows"]]), 0.22559)
p2c = json.loads(Path("outputs/pivot_p2c/summary.json").read_text())
record("P2C continuation", np.mean(p2c["far_random_mixed_continuation"]), 0.001065, 5.1e-7)
Path("docs/p3d_claim_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
print(len(checks), "derived claims verified")
