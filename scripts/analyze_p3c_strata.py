"""Report stratified P3B associations from the archived factorial."""

import itertools
import json
from pathlib import Path

import numpy as np
from summarize_p3b import PROXIES, rank, rho, summary

rows = [
    json.loads(line) for line in Path("experiments/p3b/factorial.jsonl").read_text().splitlines()
]
assert len(rows) == 2304
keys = ("law", "radius", "axis", "clock", "size")
strata = {}
for key in itertools.product(("equal", "mixed"), (0, 0.5, 2), (0, 1), (0, 0.5, 1), (2, 4)):
    group = [r for r in rows if tuple(r[k] for k in keys) == key]
    assert len(group) == 32
    strata[key] = group
active = {k: g for k, g in strata.items() if k[0] == "mixed" and k[1] > 0 and k[3] < 1}
result = {"within_seed_within_cell_rank": {}, "within_seed_pooled": {}, "cells": []}
for key, group in strata.items():
    corrs = {}
    for proxy in PROXIES:
        if key not in active:
            corrs[proxy] = None  # Structural equivalence, ignore rounding noise.
            continue
        means = [
            [np.mean([f(r) for r in group if r["seed"] == seed]) for seed in range(31201, 31209)]
            for f in (lambda r, proxy=proxy: r[proxy], lambda r: abs(r["continued"]))
        ]
        corrs[proxy] = rho(*means)
    result["cells"].append(dict(zip(keys, key, strict=True)) | {"rho": corrs})
for proxy in PROXIES:
    adjusted, pooled = [], []
    for seed in range(31201, 31209):
        a, b, x, y = [], [], [], []
        for group in active.values():
            subset = [r for r in group if r["seed"] == seed]
            scores = [r[proxy] for r in subset]
            target = [abs(r["continued"]) for r in subset]
            for dest, v in ((a, scores), (b, target)):
                rv = rank(v)
                dest.extend(rv - rv.mean())
            x.extend(scores)
            y.extend(target)
        adjusted.append(float(np.corrcoef(a, b)[0, 1]))
        pooled.append(rho(x, y))
    result["within_seed_within_cell_rank"][proxy] = summary(adjusted)
    result["within_seed_pooled"][proxy] = summary(pooled)
archived = json.loads(Path("experiments/p3b/factorial_summary.json").read_text())
for proxy in PROXIES:
    np.testing.assert_allclose(
        result["within_seed_pooled"][proxy]["seed_values"],
        archived["proxy"]["absolute"][proxy]["seed_values"],
        atol=1e-14,
        rtol=0,
    )
print(json.dumps(result, indent=2, allow_nan=False))
