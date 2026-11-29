"""Warm-start recurrent SNN and test a fixed replay/clipping learning screen."""

import copy
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from run_p3f_snn import Model, digest, stream
from run_p3l_stability import verify_freeze

ROOT = Path("experiments/p3m")
SEEDS = (35101, 35102, 35103)
RATES = (0.005, 0.02, 0.08, 0.32)


def load(spec):
    records, labels = [], []
    with h5py.File(f"data/p3m/{spec['dataset']}.h5", "r") as source:
        for i in spec["records"]:
            times, units = source["spikes/times"][i], source["spikes/units"][i]
            valid = (times >= 0) & (times < 1)
            counts = np.zeros((40, 70), dtype=np.float32)
            np.add.at(
                counts, (np.minimum((times[valid] * 40).astype(int), 39), units[valid] // 10), 1
            )
            records.append(np.log1p(counts) / 3)
            labels.append(float(source["labels"][i]))
    return torch.tensor(np.stack(records)), torch.tensor(labels)


def pretrain(x, y, seed):
    model = Model(seed + 300000)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    generator = np.random.default_rng(seed + 400000)
    losses = []
    for _ in range(8):
        order = generator.permutation(len(y))
        epoch = []
        for start in range(0, len(y), 32):
            batch = order[start : start + 32]
            objective = F.binary_cross_entropy_with_logits(model(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            epoch.append(float(objective.detach()))
        losses.append(float(np.mean(epoch)))
    return model, losses


def trajectory(initial, data, rate, frozen=False):
    x, y, _, _ = data
    model = copy.deepcopy(initial)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=rate, weight_decay=0.0001)
    losses = []
    updates = 0
    norms = []
    for t, features in enumerate(x):
        with torch.no_grad():
            losses.extend(
                F.binary_cross_entropy_with_logits(
                    model(features), y[t].flatten(), reduction="none"
                ).tolist()
            )
        if frozen or t == 0 or t == len(x) - 1:
            continue
        j = t - 1
        start = max(0, j - 3)
        logits = model(x[start : j + 1].reshape(-1, 40, 70))
        objective = F.binary_cross_entropy_with_logits(logits, y[start : j + 1].flatten())
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        norms.append(float(norm))
        optimizer.step()
        updates += 1
    values = np.array(losses[32:])
    assert len(values) > 0 and np.isfinite(values).all()
    changes = {k: float((p.detach() - before[k]).norm()) for k, p in model.named_parameters()}
    return {
        "method": "frozen" if frozen else "tagged",
        "rate": rate,
        "loss": float(values.mean()),
        "accuracy": float((values < np.log(2)).mean()),
        "losses": values.tolist(),
        "updates": updates,
        "gradient_norms": norms,
        "parameter_change": changes,
    }


def run():
    verify_freeze(ROOT / "screen_freeze.json")
    provenance = json.loads((ROOT / "data_provenance.json").read_text())
    for name, entry in provenance.items():
        assert digest(f"data/p3m/{name}.h5") == entry["extracted_sha256"]
    inventory = json.loads((ROOT / "inventory.json").read_text())
    source_x, source_y = load(inventory["source"])
    cached = {
        (partition, group): load(spec)
        for partition in ("development", "validation")
        for group, spec in inventory["groups"][partition].items()
    }
    rows, pretraining = [], []
    for seed in SEEDS:
        initial, source_losses = pretrain(source_x, source_y, seed)
        pretraining.append({"seed": seed, "epoch_losses": source_losses})
        for (partition, group), (x, y) in cached.items():
            data = stream(x, y, seed)
            rows.append(
                {
                    "partition": partition,
                    "group": group,
                    "seed": seed,
                    **trajectory(initial, data, RATES[0], frozen=True),
                }
            )
            for rate in RATES:
                rows.append(
                    {
                        "partition": partition,
                        "group": group,
                        "seed": seed,
                        **trajectory(initial, data, rate),
                    }
                )
        print(f"completed screen seed {seed}", flush=True)
    summaries = {}
    for partition in ("development", "validation"):
        cells = []
        for method, rates in (("frozen", (RATES[0],)), ("tagged", RATES)):
            for rate in rates:
                selected = [
                    r
                    for r in rows
                    if r["partition"] == partition and r["method"] == method and r["rate"] == rate
                ]
                groups = {
                    group: float(np.mean([r["loss"] for r in selected if r["group"] == group]))
                    for group in inventory["groups"][partition]
                }
                cells.append(
                    {
                        "method": method,
                        "rate": rate,
                        "groups": groups,
                        "mean": float(np.mean(list(groups.values()))),
                        "accuracy": float(np.mean([r["accuracy"] for r in selected])),
                    }
                )
        summaries[partition] = cells
    frozen = next(r for r in summaries["validation"] if r["method"] == "frozen")
    tagged = min(
        (r for r in summaries["validation"] if r["method"] == "tagged"),
        key=lambda r: (r["mean"], r["rate"]),
    )
    gains = {g: frozen["groups"][g] - tagged["groups"][g] for g in frozen["groups"]}
    changes = [
        r["parameter_change"][k]
        for r in rows
        if r["partition"] == "validation"
        and r["method"] == "tagged"
        and r["rate"] == tagged["rate"]
        for k in ("inputs", "recurrent")
    ]
    passes = (
        np.mean(list(gains.values())) >= 0.02
        and sum(v > 0 for v in gains.values()) >= 3
        and min(changes) > 1e-6
        and tagged["accuracy"] >= 0.60
    )
    return {
        "rows": rows,
        "pretraining": pretraining,
        "summaries": summaries,
        "selected_rate": tagged["rate"],
        "validation_gains": gains,
        "passes": bool(passes),
        "heldout_model_outcomes_computed": False,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with (ROOT / "stability.json").open("x") as out:
        json.dump(run(), out, indent=2, allow_nan=False)
        out.write("\n")
