"""Execute the frozen P3B Study A development grid."""

import hashlib
import itertools
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

from contextsurvival_snn.evaluation.pivot_p3 import sigmoid

STEP = 0.2
SEEDS = range(31201, 31209)
SIZES = (2, 4)
PERMS = {k: np.array(list(itertools.permutations(range(k)))) for k in SIZES}
GRID = list(itertools.product(("equal", "mixed"), (0, 0.5, 2), (0, 1), (0, 0.5, 1), SIZES))


def teacher(rng, n):
    x = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
    p = sigmoid(0.2 + 1.5 * x[:, 1])
    return x, (rng.random(n) < p).astype(float), p


def complete(x, y, w):
    return np.mean((y - sigmoid(x @ w))[..., None] * x, axis=-2)


def entropy(p):
    positive = p[p > 0]
    return -float(positive @ np.log(positive))


def marginal(x, messages, w, clock, strength, truth=None, probe=None):
    k = len(x)
    permutations = PERMS[k]
    candidates = messages[permutations]
    logits = x @ w
    prior = np.full(len(permutations), (1 - strength) / len(permutations))
    prior[np.all(permutations == clock, axis=1)] += strength
    log_weights = np.full(len(prior), -np.inf)
    valid = prior > 0
    log_weights[valid] = np.log(prior[valid]) + candidates[valid] @ logits
    q = np.exp(log_weights - np.max(log_weights))
    q /= q.sum()
    np.testing.assert_allclose(q.sum(), 1, atol=1e-12, rtol=0)
    scores = ((candidates - sigmoid(logits)) @ x) / k
    mean = q @ scores
    if truth is None:
        return mean
    centered = scores - mean
    support = np.unique(candidates, axis=0, return_inverse=True)[1]
    label_probs = np.bincount(support, weights=q)
    best = np.isclose(q, q.max(), atol=1e-14, rtol=0)
    physical_correct = (best @ np.all(permutations == truth, axis=1)) / best.sum()
    # Public predictive KL evaluated around the pre-intervention weight.
    logits0 = probe @ w
    logits1 = logits0 + (STEP / (16 / k)) * (centered @ probe.T)
    kl = sigmoid(logits1) * (logits1 - logits0)
    kl += np.logaddexp(0, logits0) - np.logaddexp(0, logits1)
    return mean, {
        "accuracy": float(physical_correct),
        "entropy": entropy(q) / math.log(len(q)),
        "label_entropy": entropy(label_probs),
        "variance": float(q @ np.sum(centered**2, axis=1)),
        "diameter": float(np.linalg.norm(scores[:, None] - scores, axis=-1).max()),
        "predictive_kl": float(q @ kl.mean(axis=1)),
    }


def continuation_score(x, y, w):
    return np.mean(
        [
            marginal(a, b, w, PERMS[2][0], 0)
            for a, b in zip(x.reshape(-1, 2, 3), y.reshape(-1, 2), strict=True)
        ],
        axis=0,
    )


def loss(x, y, w):
    z = x @ w
    return np.logaddexp(0, z) - y * z


def llp(x, y, w):
    k = x.shape[1]
    p = sigmoid(x @ w)
    alpha = y.mean(axis=1)
    prior = alpha.mean()
    easy = complete(x, (k * (alpha - prior) + prior)[:, None], w).mean(axis=0)
    p_mean = p.mean(axis=1)
    pm = ((alpha - p_mean) / (p_mean * (1 - p_mean)))[:, None]
    pm = (pm * ((p * (1 - p))[..., None] * x).mean(axis=1)).mean(axis=0)
    base = complete(x, prior, w)
    means = x.mean(axis=1)
    other = (means.sum(axis=0) - means) / (len(x) - 1)
    upm = (base + (alpha - prior)[:, None] * k * (means - other)).mean(axis=0)
    return {"easy": easy, "pm": pm, "upm": upm}


def run_seed(seed):
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    warm_rng, future_rng, center_rng, label_rng, assign_rng, clock_rng = rngs
    wx, wy, _ = teacher(warm_rng, 64)
    fx, fy, fp = teacher(future_rng, 128)
    # Uniform message order is immaterial to exact marginalization at strength zero.
    pending_y = fy[:16].reshape(-1, 2).copy()
    swap = clock_rng.random(8) < 0.5
    pending_y[swap] = pending_y[swap, ::-1]
    w = np.zeros(3)
    for state in range(4):
        sl = slice(16 * state, 16 * (state + 1))
        w = w + STEP * complete(wx[sl], wy[sl], w)
        centers = center_rng.normal(size=(4, 2))
        bits = label_rng.integers(0, 2, size=(4, 2))
        labels = assign_rng.random((4, 4))
        ranks = clock_rng.random((2, 4, 4))
        channel = clock_rng.random((4, 2))
        start = 16 + 16 * state
        xx, yy, pp = fx[start : start + 32], fy[start : start + 32], fp[start : start + 32]
        for law, radius, axis, strength, k in GRID:
            x_all, y_all, stats, estimated = [], [], [], []
            coords = np.arange(1 - k, k, 2) / math.sqrt((k * k - 1) / 3)
            for b in range(4):
                for g, offset in enumerate(range(0, 4, k)):
                    s = slice(offset, offset + k)
                    x = np.column_stack((np.ones(k), np.tile(centers[b], (k, 1))))
                    x[:, axis + 1] += radius * coords
                    y = np.full(k, bits[b, g], dtype=float)
                    if law == "mixed":
                        y = (np.argsort(np.argsort(labels[b, s])) < k // 2).astype(float)
                    # truth maps each feature member to its physical message index.
                    truth = np.argsort(ranks[0, b, s])
                    clock = truth if channel[b, g] < strength else np.argsort(ranks[1, b, s])
                    messages = y[np.argsort(truth)]
                    mean, metrics = marginal(x, messages, w, clock, strength, truth, wx[: sl.stop])
                    x_all.append(x)
                    y_all.append(y)
                    stats.append(metrics)
                    estimated.append(mean)
            x, y = np.array(x_all), np.array(y_all)
            flat_x, flat_y = x.reshape(-1, 3), y.ravel()
            tagged = complete(flat_x, flat_y, w)
            np.testing.assert_allclose(
                tagged, complete(flat_x[::-1], flat_y[::-1], w), atol=1e-12, rtol=0
            )
            wa = w + STEP * np.mean(estimated, axis=0)
            wt = w + STEP * tagged
            if radius == 0 or law == "equal" or strength == 1:
                np.testing.assert_allclose(wa, wt, atol=1e-12, rtol=0)
            da = STEP * continuation_score(fx[:16], pending_y, wa)
            dt = STEP * continuation_score(fx[:16], pending_y, wt)
            assert np.linalg.norm(da) > 1e-12 and np.linalg.norm(dt) > 1e-12
            frozen = loss(xx, yy, wa) - loss(xx, yy, wt)
            continued = np.r_[
                frozen[:16], loss(xx[16:], yy[16:], wa + da) - loss(xx[16:], yy[16:], wt + dt)
            ]
            expected = np.r_[
                loss(xx[:16], pp[:16], wa) - loss(xx[:16], pp[:16], wt),
                loss(xx[16:], pp[16:], wa + da) - loss(xx[16:], pp[16:], wt + dt),
            ]
            baselines = (
                llp(x, y, w) if strength < 1 else dict.fromkeys(("easy", "pm", "upm"), tagged)
            )
            summaries = {m: float(np.mean([d[m] for d in stats])) for m in stats[0]}
            summaries["batch_variance"] = summaries["variance"] * STEP**2 / len(stats)
            yield {
                "seed": seed,
                "state": state,
                "law": law,
                "radius": radius,
                "axis": axis,
                "clock": strength,
                "size": k,
                **summaries,
                "update_gap_sq": float(np.sum((wa - wt) ** 2)),
                "frozen": float(frozen.mean()),
                "continued": float(continued.mean()),
                "expected_continued": float(expected.mean()),
                "pointwise_abs_continued": float(np.abs(continued).mean()),
                "continuation_step_min": float(min(np.linalg.norm(da), np.linalg.norm(dt))),
                "tagged_frozen_loss": float(loss(xx, yy, wt).mean()),
                "anonymous_frozen_loss": float(loss(xx, yy, wa).mean()),
                "no_update_loss": float(loss(xx, yy, w).mean()),
                "llp_frozen_losses": {
                    name: float(loss(xx, yy, w + STEP * g).mean()) for name, g in baselines.items()
                },
            }


def main():
    freeze = json.loads(Path("experiments/p3b/freeze.json").read_text())
    for name, digest in freeze["sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    started = time.monotonic()
    destination = Path(sys.argv[1])
    with destination.open("x") as out:
        for seed in SEEDS:
            for row in run_seed(seed):
                assert time.monotonic() - started < 600
                out.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    assert peak_bytes < 2_000_000_000
    print(f"2304 rows in {time.monotonic() - started:.2f}s, peak RSS {peak_bytes} bytes")


if __name__ == "__main__":
    main()
