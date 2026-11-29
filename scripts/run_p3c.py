"""Run the bounded P3C matched replay and teaching-law intervention."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import run_p3b_factorial as a

from contextsurvival_snn.evaluation import pivot_p3 as p3

ROOT = Path("experiments/p3c")


def interval(values):
    values = np.asarray(values)
    critical = {4: 3.182446305, 8: 2.364624252}[len(values)]
    mean = values.mean()
    half = critical * values.std(ddof=1) / np.sqrt(len(values))
    return {
        "means": values.tolist(),
        "mean": float(mean),
        "interval": [float(mean - half), float(mean + half)],
    }


def shd():
    import h5py

    cfg = json.loads(Path("experiments/p3/protocol_v1a.json").read_text())
    provenance = json.loads(Path("experiments/p3/data_provenance.json").read_text())
    dataset = Path("data/p3/shd_train.h5")
    assert p3.file_hash(dataset) == provenance["extracted_sha256"]
    with gzip.open("experiments/p3/results/results.jsonl.gz", "rt") as f:
        old = {(r["speaker"], r["seed"], r["method"]): r for r in map(json.loads, f)}
    speakers = (2, 3, 6, 7)
    seeds = cfg["pilot_seeds"]
    rows = []
    with h5py.File(dataset, "r") as h5:
        for speaker in speakers:
            ids = sorted(
                {i for seed in seeds for i in old[speaker, seed, "exact_random"]["record_ids"]}
            )
            assert all(int(h5["extra/speaker"][i]) == speaker for i in ids)
            features = {
                i: p3.spiking_feature(h5["spikes/times"][i], h5["spikes/units"][i], cfg["lif"])
                for i in ids
            }
            for seed in seeds:
                base = old[speaker, seed, "exact_random"]
                x = np.array([features[i] for i in base["record_ids"]]).reshape(-1, 16, 281)
                y = np.array(base["targets"]).reshape(-1, 8, 2)
                rng = np.random.default_rng(seed + 100000)
                swapped = rng.integers(0, 2, size=y.shape[:2]).astype(bool)
                messages = y.copy()
                messages[swapped] = messages[swapped, ::-1]
                for policy in ("random", "variance"):
                    schedule = old[speaker, seed, f"exact_{policy}"]
                    assert schedule["record_ids"] == base["record_ids"]
                    assert schedule["targets"] == base["targets"]
                    for learner in ("exact", "upm"):
                        w = np.zeros(x.shape[-1])
                        logits = []
                        for t, features_t in enumerate(x):
                            logits.extend(features_t @ w)
                            if 1 <= t < len(x) - 1:
                                delivery = schedule["updates"][t - 1]
                                assert delivery["window"] == t
                                selected = delivery["selected"]
                                assert len(set(selected)) == 2 and all(0 <= i < 8 for i in selected)
                                j = t - 1
                                batch = p3.PublicBatch(
                                    x[j].reshape(8, 2, -1), messages[j], np.full(8, 0.5)
                                )
                                gs = p3.scores(batch, w, learner)
                                chosen = batch.x[selected]
                                gs[selected] = np.mean(
                                    (y[j, selected] - p3.sigmoid(chosen @ w))[..., None] * chosen,
                                    axis=1,
                                )
                                w = (1 - 0.0001) * w + gs.mean(axis=0)
                        z = np.array(logits)
                        probs = p3.sigmoid(z)
                        loss = float(np.mean((np.logaddexp(0, z) - y.ravel() * z)[32:]))
                        if (speaker, seed, f"{learner}_{policy}") in old:
                            expected = old[speaker, seed, f"{learner}_{policy}"]
                            np.testing.assert_allclose(
                                probs, expected["prediction_probabilities"], atol=1e-12, rtol=0
                            )
                        rows.append(
                            {
                                "speaker": speaker,
                                "seed": seed,
                                "learner": learner,
                                "policy": policy,
                                "loss": loss,
                                "n": len(z) - 32,
                                "tags": schedule["tags"],
                                "probabilities": probs.tolist(),
                            }
                        )
    means = {}
    for learner in ("exact", "upm"):
        for policy in ("random", "variance"):
            means[f"{learner}_{policy}"] = np.array(
                [
                    np.mean(
                        [
                            r["loss"]
                            for r in rows
                            if r["speaker"] == s
                            and r["learner"] == learner
                            and r["policy"] == policy
                        ]
                    )
                    for s in speakers
                ]
            )
    er, ev, ur, uv = (
        means[key] for key in ("exact_random", "exact_variance", "upm_random", "upm_variance")
    )
    contrasts = {
        "exact_random_minus_variance": er - ev,
        "upm_random_minus_variance": ur - uv,
        "exact_minus_upm_random": er - ur,
        "exact_minus_upm_variance": ev - uv,
        "schedule_interaction_exact_minus_upm": (er - ev) - (ur - uv),
    }
    return {
        "rows": rows,
        "speakers": speakers,
        "means": {k: interval(v) for k, v in means.items()},
        "contrasts": {k: interval(v) for k, v in contrasts.items()},
    }


def teaching():
    old = {}
    for line in Path("experiments/p3b/factorial.jsonl").read_text().splitlines():
        r = json.loads(line)
        if (r["law"], r["radius"], r["axis"], r["clock"], r["size"]) == ("mixed", 2, 0, 0, 2):
            old[r["seed"], r["state"]] = r
    rows = []
    for seed in a.SEEDS:
        wr, fr, cr, lr, ar, kr = [
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)
        ]
        wx, wy, _ = a.teacher(wr, 64)
        fx, fy, fp = a.teacher(fr, 128)
        pending = fy[:16].reshape(-1, 2).copy()
        swap = kr.random(8) < 0.5
        pending[swap] = pending[swap, ::-1]
        w = np.zeros(3)
        for state in range(4):
            sl = slice(state * 16, (state + 1) * 16)
            w += a.STEP * a.complete(wx[sl], wy[sl], w)
            centers = cr.normal(size=(4, 2))
            lr.integers(0, 2, size=(4, 2))
            rankings = ar.random((4, 4)).reshape(8, 2)
            perms = np.argsort(kr.random((2, 4, 4)).reshape(2, 8, 2), axis=-1)
            kr.random((4, 2))
            x = np.ones((8, 2, 3))
            x[:, :, 1:] = np.repeat(centers, 2, axis=0)[:, None, :]
            x[:, :, 1] += np.array([-2, 2])
            delta = rankings[:, 0] - rankings[:, 1]
            uniform = np.where(delta < 0, 0.5 * (1 + delta) ** 2, 1 - 0.5 * (1 - delta) ** 2)
            thresholds = {"uniform": 0.5, "aligned": p3.sigmoid(1.5 * (x[:, 0, 1] - x[:, 1, 1]))}
            start = 16 + 16 * state
            xx, yy, pp = fx[start : start + 32], fy[start : start + 32], fp[start : start + 32]
            for law, threshold in thresholds.items():
                positive = (uniform < threshold).astype(float)
                y = np.column_stack((positive, 1 - positive))
                scores = []
                for i in range(8):
                    message = y[i, np.argsort(perms[0, i])]
                    scores.append(a.marginal(x[i], message, w, perms[1, i], 0))
                wa = w + a.STEP * np.mean(scores, axis=0)
                wt = w + a.STEP * a.complete(x.reshape(-1, 3), y.ravel(), w)
                da = a.STEP * a.continuation_score(fx[:16], pending, wa)
                dt = a.STEP * a.continuation_score(fx[:16], pending, wt)
                frozen = a.loss(xx, yy, wa) - a.loss(xx, yy, wt)
                continued = np.r_[
                    frozen[:16],
                    a.loss(xx[16:], yy[16:], wa + da) - a.loss(xx[16:], yy[16:], wt + dt),
                ]
                expected = np.r_[
                    a.loss(xx[:16], pp[:16], wa) - a.loss(xx[:16], pp[:16], wt),
                    a.loss(xx[16:], pp[16:], wa + da) - a.loss(xx[16:], pp[16:], wt + dt),
                ]
                row = {
                    "seed": seed,
                    "state": state,
                    "law": law,
                    "frozen": float(frozen.mean()),
                    "continued": float(continued.mean()),
                    "expected": float(expected.mean()),
                    "anonymous_continued": float(
                        np.r_[
                            a.loss(xx[:16], yy[:16], wa), a.loss(xx[16:], yy[16:], wa + da)
                        ].mean()
                    ),
                }
                if law == "uniform":
                    np.testing.assert_allclose(
                        row["continued"], old[seed, state]["continued"], atol=1e-12, rtol=0
                    )
                rows.append(row)
    summaries = {}
    for metric in ("frozen", "continued", "expected"):
        means = {
            law: np.array(
                [
                    np.mean([r[metric] for r in rows if r["law"] == law and r["seed"] == s])
                    for s in a.SEEDS
                ]
            )
            for law in ("uniform", "aligned")
        }
        summaries[metric] = {law: interval(v) for law, v in means.items()}
        summaries[metric]["change"] = interval(means["aligned"] - means["uniform"])
    return {"rows": rows, "summaries": summaries}


if __name__ == "__main__":
    for name, digest in json.loads((ROOT / "freeze.json").read_text()).items():
        assert p3.file_hash(name) == digest, name
    run = {"shd": shd, "teaching": teaching}[sys.argv[1]]
    with Path(sys.argv[2]).open("x") as out:
        json.dump(run(), out, indent=2, allow_nan=False)
        out.write("\n")
