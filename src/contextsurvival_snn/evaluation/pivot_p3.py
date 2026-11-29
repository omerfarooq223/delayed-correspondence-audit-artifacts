"""P3-1 bounded CPU SHD pilot. No legacy generators or held-out input access."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

METHODS = (
    "frozen",
    "tagged",
    "exact",
    "easy",
    "upm",
    "pm",
    "exact_random",
    "exact_entropy",
    "exact_variance",
    "exact_predictive_kl",
    "easy_random",
    "upm_random",
    "pm_random",
)


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -np.asarray(z)))


def losses(x, y, w):
    z = x @ w
    return np.logaddexp(0, z) - y * z


@dataclass(frozen=True)
class PublicBatch:
    """Only delivered features and message values; no private origins."""

    x: np.ndarray  # (8, 2, d)
    messages: np.ndarray  # (8, 2)
    prior: np.ndarray  # (8,): P(first message belongs to member zero)


def posterior(batch, w):
    x, m = batch.x, batch.messages
    z = x @ w
    a = np.sum(m * z - np.logaddexp(0, z), axis=1)
    b = np.sum(m[:, ::-1] * z - np.logaddexp(0, z), axis=1)
    prior = batch.prior
    q = np.empty(len(prior))
    certain = (prior == 0) | (prior == 1)
    q[certain] = prior[certain]
    s = ~certain
    q[s] = sigmoid(a[s] - b[s] + np.log(prior[s]) - np.log1p(-prior[s]))
    return q


def candidate_scores(batch, w):
    x, m = batch.x, batch.messages
    p = sigmoid(x @ w)
    g0 = np.mean((m - p)[..., None] * x, axis=1)
    g1 = np.mean((m[:, ::-1] - p)[..., None] * x, axis=1)
    return g0, g1


def scores(batch, w, estimator):
    """Per-bag ascent scores. UPM Eq. 2 uses leave-one-bag-out expectations."""
    x, m = batch.x, batch.messages
    p = sigmoid(x @ w)
    alpha = m.mean(axis=1)
    marginal = float(alpha.mean())
    if estimator == "exact":
        g0, g1 = candidate_scores(batch, w)
        q = posterior(batch, w)
        return q[:, None] * g0 + (1 - q[:, None]) * g1
    if estimator == "easy":
        target = 2 * (alpha - marginal) + marginal
        return np.mean((target[:, None] - p)[..., None] * x, axis=1)
    if estimator == "pm":
        mean_p = np.clip(p.mean(axis=1), 1e-12, 1 - 1e-12)
        factor = (alpha - mean_p) / (mean_p * (1 - mean_p))
        return factor[:, None] * np.mean((p * (1 - p))[..., None] * x, axis=1)
    if estimator == "upm":
        # For logistic loss f1=softplus(z), f2=-z. Keep expectation gradients.
        base = np.mean((marginal - p)[..., None] * x, axis=1)
        mean_x = x.mean(axis=1)
        other_base = (base.sum(axis=0) - base) / (len(x) - 1)
        other_x = (mean_x.sum(axis=0) - mean_x) / (len(x) - 1)
        return other_base + (alpha - marginal)[:, None] * 2 * (mean_x - other_x)
    raise ValueError(estimator)


def selector_scores(batch, w, rule, lr, probe):
    q = posterior(batch, w)
    g0, g1 = candidate_scores(batch, w)
    if rule == "entropy":
        safe = np.clip(q, 1e-15, 1 - 1e-15)
        return -(q * np.log2(safe) + (1 - q) * np.log2(1 - safe))
    if rule == "variance":
        return q * (1 - q) * np.sum((g0 - g1) ** 2, axis=1)
    if rule == "predictive_kl":
        gs = q[:, None] * g0 + (1 - q[:, None]) * g1
        wa = (1 - 1e-4) * w + lr * gs.mean(axis=0)
        za = probe @ wa
        log_pa, log_na = -np.logaddexp(0, -za), -np.logaddexp(0, za)
        values = []
        for j in range(len(q)):
            value = 0.0
            for mass, gj in ((q[j], g0[j]), (1 - q[j], g1[j])):
                z = probe @ (wa + lr * (gj - gs[j]) / len(q))
                p = sigmoid(z)
                kl = p * (-np.logaddexp(0, -z) - log_pa)
                kl += (1 - p) * (-np.logaddexp(0, z) - log_na)
                value += mass * float(kl.mean())
            values.append(max(0.0, value))
        return np.array(values)
    raise ValueError(rule)


def select(batch, w, rule, lr, probe, priority):
    if rule == "random":
        return np.argsort(priority)[:2]
    values = selector_scores(batch, w, rule, lr, probe)
    return np.lexsort((priority, -values))[:2]


def update(batch, w, method, lr, probe, priority, disclose):
    """disclose is called only after public selection, only for paid groups."""
    if method == "frozen":
        return w.copy(), [], 0.0
    start = time.perf_counter()
    estimator, _, rule = method.partition("_")
    if estimator == "tagged":
        selected = np.arange(len(batch.x))
        estimator = "exact"
    elif rule:
        selected = select(batch, w, rule, lr, probe, priority)
    else:
        selected = np.array([], dtype=int)
    selection_seconds = time.perf_counter() - start
    gs = scores(batch, w, estimator)
    if len(selected):
        # Private labels are attached only to purchased candidate groups.
        tagged_y = disclose(selected)
        p = sigmoid(batch.x[selected] @ w)
        gs[selected] = np.mean((tagged_y - p)[..., None] * batch.x[selected], axis=1)
    result = (1 - 1e-4) * w + lr * gs.mean(axis=0)
    if not np.all(np.isfinite(result)):
        raise RuntimeError("nonfinite update")
    return result, selected.tolist(), selection_seconds


def spiking_feature(times, units, cfg):
    dt, duration = cfg["dt_seconds"], cfg["duration_seconds"]
    keep = (times >= 0) & (times < duration)
    steps = round(duration / dt)
    counts = np.zeros((steps, cfg["pooled_channels"]))
    ti = np.floor(times[keep] / dt).astype(int)
    ui = units[keep].astype(int) // (cfg["input_channels"] // cfg["pooled_channels"])
    np.add.at(counts, (ti, ui), 1)
    v = np.zeros(counts.shape[1])
    spikes = np.zeros_like(counts)
    for t in range(steps):
        v = cfg["leak"] * v + counts[t] / cfg["input_divisor"]
        spikes[t] = v >= cfg["threshold"]
        v -= spikes[t] * cfg["threshold"]
    f = spikes.reshape(cfg["temporal_bins"], -1, len(v)).mean(axis=1).ravel()
    norm = np.linalg.norm(f)
    if norm:
        f *= cfg["feature_l2"] / norm
    return np.append(f, 1.0)


def authorized_data(path, cfg):
    import h5py  # Only the SHD runner needs the optional data dependency.

    groups, accesses = {}, []
    with h5py.File(path, "r") as f:
        speakers = f["extra/speaker"][:]  # metadata only, including reserved groups
        ids = sorted(np.unique(speakers).tolist())
        if len(ids) < 8:
            raise RuntimeError("insufficient speaker groups")
        for position in range(6):
            speaker = ids[position]
            indices = np.flatnonzero(speakers == speaker)
            allowed = []
            for i in indices:
                label = int(f["labels"][int(i)])
                accesses.append(int(i))
                if label in cfg["classes"]:
                    allowed.append((int(i), label))
            features = [
                spiking_feature(f["spikes/times"][i], f["spikes/units"][i], cfg["lif"])
                for i, _ in allowed
            ]
            if not features:
                raise RuntimeError("no authorized class recordings")
            groups[str(speaker)] = (
                np.array(features),
                np.array([y for _, y in allowed]),
                np.array([i for i, _ in allowed]),
            )
        manifest = {
            "speakers_sorted": ids,
            "tuning_speakers": ids[:2],
            "pilot_speakers": ids[2:6],
            "reserved_speakers": ids[6:],
            "label_read_indices": accesses,
            "spike_read_indices": [int(i) for g in groups.values() for i in g[2]],
            "n_by_speaker": {k: len(v[1]) for k, v in groups.items()},
            "file_sha256": file_hash(path),
        }
    for speaker in ids[2:6]:
        if len(groups[str(speaker)][1]) < cfg["minimum_examples_per_pilot_speaker"]:
            raise RuntimeError("insufficient pilot class recordings")
    return groups, manifest


def make_stream(data, seed):
    x, y, ids = data
    order = np.random.default_rng(seed).permutation(len(y))
    n = len(y) // 16 * 16
    order = order[:n]
    xx, yy = x[order].reshape(-1, 16, x.shape[1]), y[order].reshape(-1, 8, 2)
    rng = np.random.default_rng(seed + 100000)
    swapped = rng.integers(0, 2, size=yy.shape[:2]).astype(bool)
    messages = yy.copy()
    messages[swapped] = messages[swapped, ::-1]
    public = [
        PublicBatch(a.reshape(8, 2, -1), m, np.full(8, 0.5))
        for a, m in zip(xx, messages, strict=True)
    ]
    priorities = np.random.default_rng(seed + 200000).random(yy.shape[:2])
    return xx, yy, ids[order], public, priorities, len(y) - n


def fork_metrics(w, public, yy, xx, t, lr):
    """One evaluator-only tag; then frozen 16 and continued 32 future predictions."""
    if t + 2 >= len(xx):
        return None
    b = t - 1
    gs = scores(public[b], w, "exact")
    wa = (1 - 1e-4) * w + lr * gs.mean(axis=0)
    j = t % 8
    gs[j] = np.mean((yy[b, j] - sigmoid(public[b].x[j] @ w))[:, None] * public[b].x[j], axis=0)
    wt = (1 - 1e-4) * w + lr * gs.mean(axis=0)
    frozen = float(
        (losses(xx[t + 1], yy[t + 1].ravel(), wa) - losses(xx[t + 1], yy[t + 1].ravel(), wt)).mean()
    )
    gap = float(np.sum((wa - wt) ** 2))
    continued = []
    for future in (t + 1, t + 2):
        target = yy[future].ravel()
        continued.extend((losses(xx[future], target, wa) - losses(xx[future], target, wt)).tolist())
        # At this future window's end, the preceding window's messages arrive.
        arrived = public[future - 1]
        wa = (1 - 1e-4) * wa + lr * scores(arrived, wa, "exact").mean(axis=0)
        wt = (1 - 1e-4) * wt + lr * scores(arrived, wt, "exact").mean(axis=0)
    return {
        "window": t,
        "pair": j,
        "parameter_gap_squared": gap,
        "frozen16_anon_minus_tag": frozen,
        "continued32_anon_minus_tag": float(np.mean(continued)),
        "mixed": bool(yy[b, j, 0] != yy[b, j, 1]),
    }


def run(data, seed, method, lr, with_forks=False, structured=False):
    xx, yy, ids, public, priority, tail = make_stream(data, seed)
    if structured:
        # Perfect public clock reveals actual first origin, with same messages/slots.
        public = [
            PublicBatch(b.x, b.messages, np.where(np.all(b.messages == y, axis=1), 1.0, 0.0))
            for b, y in zip(public, yy, strict=True)
        ]
        # Equal labels imply the same score for either origin, so a point prior is harmless.
    w = np.zeros(xx.shape[-1])
    loss, predictions, targets, forks, updates = [], [], [], [], []
    tags, select_seconds, update_seconds = 0, 0.0, 0.0
    for t in range(len(xx)):
        z = xx[t] @ w  # All predictions precede delivery and evaluator target scoring.
        p = sigmoid(z)
        target = yy[t].ravel()
        predictions.extend(p.tolist())
        targets.extend(target.tolist())
        loss.extend((np.logaddexp(0, z) - target * z).tolist())
        if 1 <= t < len(xx) - 1:
            if with_forks:
                fork = fork_metrics(w, public, yy, xx, t, lr)
                if fork is not None:
                    forks.append(fork)
            start = time.perf_counter()
            old = w.copy()
            w, selected, seconds = update(
                public[t - 1],
                w,
                method,
                lr,
                xx[t],
                priority[t - 1],
                lambda selected, b=t - 1: yy[b, selected].copy(),
            )
            update_seconds += time.perf_counter() - start
            select_seconds += seconds
            tags += len(selected)
            updates.append(
                {
                    "window": t,
                    "selected": selected,
                    "parameter_change": float(np.linalg.norm(w - old)),
                }
            )
    if len(loss) <= 32:
        raise RuntimeError("no primary future predictions")
    probabilities, truth = np.array(predictions)[32:], np.array(targets)[32:]
    result = {
        "seed": seed,
        "method": method,
        "lr": lr,
        "loss": float(np.mean(loss[32:])),
        "full_loss": float(np.mean(loss)),
        "accuracy": float(np.mean((probabilities >= 0.5) == truth)),
        "brier": float(np.mean((probabilities - truth) ** 2)),
        "n_predictions": len(loss),
        "excluded_tail": tail,
        "tags": tags,
        "updates": updates,
        "selection_seconds": select_seconds,
        "update_seconds": update_seconds,
        "prediction_probabilities": predictions,
        "targets": targets,
        "record_ids": ids.tolist(),
        "forks": forks,
        "final_weight_norm": float(np.linalg.norm(w)),
    }
    if not np.isfinite(result["loss"]):
        raise RuntimeError("nonfinite loss")
    expected = (len(xx) - 2) * (8 if method == "tagged" else 2 if "_" in method else 0)
    if tags != expected:
        raise RuntimeError("budget violation")
    return result


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check_freeze(root):
    manifest = json.loads((root / "experiments/p3/freeze_manifest.json").read_text())
    for path, expected in manifest["sha256"].items():
        if file_hash(root / path) != expected:
            raise RuntimeError(f"freeze mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    check_freeze(root)
    amendment = json.loads((root / "experiments/p3/amendment_freeze.json").read_text())
    for path, expected in amendment["sha256"].items():
        if file_hash(root / path) != expected:
            raise RuntimeError(f"amendment freeze mismatch: {path}")
    cfg = json.loads((root / "experiments/p3/protocol_v1a.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)  # never replace an earlier run
    start = time.perf_counter()
    groups, access = authorized_data(args.data, cfg)
    (args.output / "data_access.json").write_text(json.dumps(access, indent=2) + "\n")
    rows, tuning, chosen = [], [], {}

    def bounded_run(speaker, seed, method, lr, **kwargs):
        if time.perf_counter() - start > cfg["compute_limit_seconds"]:
            raise RuntimeError("P3 compute limit reached")
        row = run(groups[str(speaker)], seed, method, lr, **kwargs)
        row["speaker"] = speaker
        return row

    def tune(method):
        candidates = []
        for lr in cfg["lr_grid"]:
            values = [
                bounded_run(speaker, seed, method, lr)["full_loss"]
                for speaker in access["tuning_speakers"]
                for seed in cfg["tuning_seeds"]
            ]
            tuning.append({"method": method, "lr": lr, "full_loss": float(np.mean(values))})
            candidates.append((float(np.mean(values)), lr))
        chosen[method] = min(candidates)[1]

    chosen["frozen"] = 0.0
    tune("tagged")
    for speaker in access["pilot_speakers"]:
        for seed in cfg["pilot_seeds"]:
            for method in ("frozen", "tagged"):
                rows.append(bounded_run(speaker, seed, method, chosen[method]))
    gate = []
    for speaker in access["pilot_speakers"]:
        group = [r for r in rows if r["speaker"] == speaker]
        delta = np.mean([r["loss"] for r in group if r["method"] == "frozen"])
        delta -= np.mean([r["loss"] for r in group if r["method"] == "tagged"])
        gate.append(float(delta))
    passed = np.mean(gate) >= cfg["task_gate_nats"] and sum(v > 0 for v in gate) >= 3
    passed = bool(
        passed and all(r["final_weight_norm"] > 0 for r in rows if r["method"] == "tagged")
    )
    controls = []
    if passed:
        for method in METHODS[2:]:
            tune(method)
        for speaker in access["pilot_speakers"]:
            for seed in cfg["pilot_seeds"]:
                for method in METHODS[2:]:
                    row = bounded_run(
                        speaker, seed, method, chosen[method], with_forks=method == "exact"
                    )
                    rows.append(row)
                tagged = next(
                    r
                    for r in rows
                    if r["speaker"] == speaker and r["seed"] == seed and r["method"] == "tagged"
                )
                clock = bounded_run(speaker, seed, "exact", chosen["tagged"], structured=True)
                difference = np.max(
                    np.abs(
                        np.array(clock["prediction_probabilities"])
                        - tagged["prediction_probabilities"]
                    )
                )
                if difference > 1e-12:
                    raise RuntimeError("structured clock control failed")
                controls.append(
                    {"speaker": speaker, "seed": seed, "structured_max_gap": float(difference)}
                )
                for method in (
                    "exact_random",
                    "exact_entropy",
                    "exact_variance",
                    "exact_predictive_kl",
                ):
                    row = bounded_run(speaker, seed, method, chosen["exact"])
                    row["method"] += "_common_rate"
                    rows.append(row)
    (args.output / "tuning.json").write_text(
        json.dumps({"rows": tuning, "selected": chosen}, indent=2) + "\n"
    )
    with (args.output / "results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "task_gate_passed": passed,
        "task_group_contrasts": gate,
        "task_mean_contrast": float(np.mean(gate)),
        "controls": controls,
        "runtime_seconds": time.perf_counter() - start,
        "protocol_sha256": file_hash(root / "experiments/p3/protocol_v1a.json"),
        "source_sha256": file_hash(Path(__file__)),
        "device": "CPU",
        "rows": len(rows),
    }
    (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
