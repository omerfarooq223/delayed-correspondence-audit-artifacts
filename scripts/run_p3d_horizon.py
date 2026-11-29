"""Fresh-seed check of teaching-law reversal under continued anonymous learning."""

import hashlib
import json
from pathlib import Path

import numpy as np
from run_p3b_factorial import STEP, complete, continuation_score, loss, sigmoid, teacher

ROOT = Path("experiments/p3d")
SEEDS = range(32101, 32133)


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
    uniform = teaching.random(8)
    # Both labels are visible as counts to the anonymous learner.
    counts = np.tile([0, 1], (8, 1))
    wa0 = w + STEP * continuation_score(x.reshape(-1, 3), counts, w)
    row = {"seed": seed}
    for law, prob in (("uniform", 0.5), ("aligned", float(sigmoid(-6)))):
        first = (uniform < prob).astype(int)
        y = np.stack((first, 1 - first), axis=1)
        wa = wa0.copy()
        wt = w + STEP * complete(x.reshape(-1, 3), y.ravel(), w)
        gaps, expectations = [], []
        for start in range(16, 144, 16):
            sl = slice(start, start + 16)
            gaps.extend(loss(fx[sl], fy[sl], wa) - loss(fx[sl], fy[sl], wt))
            expectations.extend(loss(fx[sl], fp[sl], wa) - loss(fx[sl], fp[sl], wt))
            if start < 128:
                pending = slice(start - 16, start)
                wa += STEP * continuation_score(fx[pending], fy[pending], wa)
                wt += STEP * continuation_score(fx[pending], fy[pending], wt)
        row[law] = {
            "early": float(np.mean(gaps[:32])),
            "late": float(np.mean(gaps[-32:])),
            "expected_early": float(np.mean(expectations[:32])),
            "expected_late": float(np.mean(expectations[-32:])),
        }
    return row


def summarize(values):
    values = np.asarray(values)
    mean = float(values.mean())
    half = float(2.039513446 * values.std(ddof=1) / np.sqrt(len(values)))
    return {
        "mean": mean,
        "interval95": [mean - half, mean + half],
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
    }


if __name__ == "__main__":
    for path, digest in json.loads((ROOT / "freeze.json").read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    rows = [run(seed) for seed in SEEDS]
    summaries = {}
    for metric in rows[0]["uniform"]:
        u = np.array([r["uniform"][metric] for r in rows])
        a = np.array([r["aligned"][metric] for r in rows])
        summaries[metric] = {
            "uniform": summarize(u),
            "aligned": summarize(a),
            "aligned_minus_uniform": summarize(a - u),
        }
    print(json.dumps({"rows": rows, "summaries": summaries}, indent=2, allow_nan=False))
