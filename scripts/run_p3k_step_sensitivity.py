"""Frozen sensitivity to the initial assignment step on fresh synthetic streams."""

import hashlib
import json
from pathlib import Path

import numpy as np
from run_p3b_factorial import STEP, complete, continuation_score, loss, sigmoid, teacher
from run_p3d_horizon import summarize

ROOT = Path("experiments/p3k")
STEPS = (0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4)


def run(seed):
    warm, future, teaching = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]
    wx, wy, _ = teacher(warm, 64)
    fx, fy, fp = teacher(future, 144)
    w = np.zeros(3)
    for start in range(0, 64, 16):
        w += STEP * complete(wx[start : start + 16], wy[start : start + 16], w)
    centers = teaching.normal(size=(4, 2))
    x = np.ones((8, 2, 3))
    x[:, :, 1:] = np.repeat(centers, 2, axis=0)[:, None, :]
    x[:, :, 1] += [-2, 2]
    draws = teaching.random(8)
    counts = np.tile([0, 1], (8, 1))
    ga = continuation_score(x.reshape(-1, 3), counts, w)
    scored_x, scored_p = fx[16:], fp[16:]
    probabilities = sigmoid(scored_x @ w)
    gradient = scored_x.T @ (probabilities - scored_p) / len(scored_x)
    curvature = probabilities * (1 - probabilities)
    hessian = scored_x.T @ (curvature[:, None] * scored_x) / len(scored_x)
    rows = []
    for law, probability in (("uniform", 0.5), ("aligned", float(sigmoid(-6)))):
        first = (draws < probability).astype(int)
        y = np.stack((first, 1 - first), axis=1)
        gt = complete(x.reshape(-1, 3), y.ravel(), w)
        coefficient = float(np.square(ga - gt).sum())
        linear = float(gradient @ (ga - gt))
        quadratic = float((ga @ hessian @ ga - gt @ hessian @ gt) / 2)
        for step in STEPS:
            wa = w + step * ga
            wt = w + step * gt
            distance = float(np.square(wa - wt).sum())
            if step:
                assert abs(distance / step**2 - coefficient) < 1e-12
            frozen = float(np.mean(loss(scored_x, scored_p, wa) - loss(scored_x, scored_p, wt)))
            row = {
                "seed": seed,
                "law": law,
                "step": step,
                "distance_sq": distance,
                "distance_coefficient": coefficient,
                "linear": linear,
                "quadratic": quadratic,
                "frozen_expected128": frozen,
                "taylor_residual": frozen - step * linear - step**2 * quadratic,
            }
            expected, observed = [], []
            for start in range(16, 144, 16):
                sl = slice(start, start + 16)
                expected.extend(loss(fx[sl], fp[sl], wa) - loss(fx[sl], fp[sl], wt))
                observed.extend(loss(fx[sl], fy[sl], wa) - loss(fx[sl], fy[sl], wt))
                if start < 128:
                    pending = slice(start - 16, start)
                    wa += STEP * continuation_score(fx[pending], fy[pending], wa)
                    wt += STEP * continuation_score(fx[pending], fy[pending], wt)
            for name, values in (("expected", expected), ("observed", observed)):
                row[f"continued_{name}_early"] = float(np.mean(values[:32]))
                row[f"continued_{name}_late"] = float(np.mean(values[-32:]))
            assert all(np.isfinite(v) for v in row.values() if isinstance(v, (float, int)))
            if step == 0:
                assert abs(frozen) < 1e-12
                assert max(abs(v) for v in expected + observed) < 1e-12
            rows.append(row)
    return rows


def main():
    for path, digest in json.loads((ROOT / "freeze.json").read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    rows = [row for seed in range(33101, 33133) for row in run(seed)]
    summaries = []
    for law in ("uniform", "aligned"):
        for step in STEPS:
            cell = [r for r in rows if r["law"] == law and r["step"] == step]
            metrics = {
                k: summarize([r[k] for r in cell])
                for k in cell[0]
                if k not in ("law", "seed", "step")
            }
            metrics["mean_absolute_taylor_residual"] = float(
                np.mean([abs(r["taylor_residual"]) for r in cell])
            )
            summaries.append({"law": law, "step": step, "metrics": metrics})
    print(json.dumps({"rows": rows, "summaries": summaries}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
