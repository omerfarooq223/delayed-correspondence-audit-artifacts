"""Check original-floor sensitivity and adaptive selection on SHD development."""

import gzip
import json
from pathlib import Path

import h5py
import numpy as np
from run_p3c import interval

from contextsurvival_snn.evaluation import pivot_p3 as p3

root = Path("experiments/p3e")
for path, digest in json.loads((root / "freeze.json").read_text()).items():
    assert p3.file_hash(path) == digest, path

cfg = json.loads(Path("experiments/p3/protocol_v1a.json").read_text())
provenance = json.loads(Path("experiments/p3/data_provenance.json").read_text())
dataset = Path("data/p3/shd_train.h5")
assert p3.file_hash(dataset) == provenance["extracted_sha256"]
with gzip.open("experiments/p3/results/results.jsonl.gz", "rt") as f:
    old = {(r["speaker"], r["seed"], r["method"]): r for r in map(json.loads, f)}
crossed = json.loads(Path("experiments/p3c/shd.json").read_text())
transplant = {
    (r["speaker"], r["seed"]): r["loss"]
    for r in crossed["rows"]
    if r["learner"] == "upm" and r["policy"] == "variance"
}
speakers = crossed["speakers"]
assert speakers == [2, 3, 6, 7]
rows = []
with h5py.File(dataset, "r") as f:
    for speaker in speakers:
        ids = sorted(
            {
                i
                for seed in cfg["pilot_seeds"]
                for i in old[speaker, seed, "upm_random"]["record_ids"]
            }
        )
        assert all(int(f["extra/speaker"][i]) == speaker for i in ids)
        feats = {
            i: p3.spiking_feature(f["spikes/times"][i], f["spikes/units"][i], cfg["lif"])
            for i in ids
        }
        for seed in cfg["pilot_seeds"]:
            ref = old[speaker, seed, "upm_random"]
            x = np.array([feats[i] for i in ref["record_ids"]]).reshape(-1, 16, 281)
            y = np.array(ref["targets"]).reshape(-1, 8, 2)
            swap = np.random.default_rng(seed + 100000).integers(0, 2, y.shape[:2]).astype(bool)
            m = y.copy()
            m[swap] = m[swap, ::-1]
            priority = np.random.default_rng(seed + 200000).random(y.shape[:2])
            schedules = {}
            losses = {}
            for rule in ("random", "variance"):
                w = np.zeros(281)
                logits = []
                schedules[rule] = []
                for t, probe in enumerate(x):
                    logits.extend(probe @ w)
                    if 1 <= t < len(x) - 1:
                        j = t - 1
                        batch = p3.PublicBatch(x[j].reshape(8, 2, 281), m[j], np.full(8, 0.5))
                        w, selected, _ = p3.update(
                            batch,
                            w,
                            f"upm_{rule}",
                            1.0,
                            probe,
                            priority[j],
                            lambda selected, targets=y[j]: targets[selected].copy(),
                        )
                        assert len(set(selected)) == 2
                        schedules[rule].append(selected)
                z = np.array(logits)
                losses[rule] = float(np.mean((np.logaddexp(0, z) - y.ravel() * z)[32:]))
                if rule == "random":
                    np.testing.assert_allclose(
                        p3.sigmoid(z), ref["prediction_probabilities"], atol=1e-12, rtol=0
                    )
                    assert schedules[rule] == [u["selected"] for u in ref["updates"]]
            prior = old[speaker, seed, "exact_variance"]
            overlap = sum(
                len(set(a) & set(b["selected"]))
                for a, b in zip(schedules["variance"], prior["updates"], strict=True)
            )
            rows.append(
                {
                    "speaker": speaker,
                    "seed": seed,
                    "losses": losses,
                    "schedules": schedules,
                    "random_minus_adaptive": losses["random"] - losses["variance"],
                    "transplant_minus_adaptive": transplant[speaker, seed] - losses["variance"],
                    "overlap_tags": overlap,
                    "total_tags": prior["tags"],
                }
            )
summary = {}
for key in ("random_minus_adaptive", "transplant_minus_adaptive"):
    summary[key] = interval(
        [np.mean([r[key] for r in rows if r["speaker"] == s]) for s in speakers]
    )
summary["adaptive_loss"] = interval(
    [np.mean([r["losses"]["variance"] for r in rows if r["speaker"] == s]) for s in speakers]
)
sensitivity = {}
for key, row in crossed["contrasts"].items():
    vals = [row["means"][speakers.index(s)] for s in (2, 7)]
    sensitivity[key] = {
        "speaker_values": vals,
        "mean": float(np.mean(vals)),
        "all_four": row["mean"],
    }
print(
    json.dumps(
        {
            "adaptive": summary,
            "sensitivity": sensitivity,
            "rows": rows,
            "overlap": sum(r["overlap_tags"] for r in rows),
            "total_tags": sum(r["total_tags"] for r in rows),
        },
        indent=2,
        allow_nan=False,
    )
)
