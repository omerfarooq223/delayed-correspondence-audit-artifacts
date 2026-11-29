"""Equal-allowance rate selection and frozen independent speech-spike replay."""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from run_p3f_snn import Model, bag_loss, choose, digest, read, stream
from run_p3g_mixed_control import mixed_schedule

ROOT = Path("experiments/p3l")
ARMS = (
    "tagged",
    "exact_anonymous",
    "exact_mixed_random",
    "upm_anonymous",
    "upm_random",
    "upm_mixed_random",
    "upm_variance",
)
RATES = (0.01, 0.05, 0.25, 1.0)
SEEDS = (34101, 34102, 34103)


def trajectory(data, seed, method, rate):
    x, y, messages, priority = data
    model = Model(seed + 300000)
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    opt = torch.optim.SGD(model.parameters(), lr=rate, weight_decay=0.0001)
    losses, labels, schedule = [], [], []
    selection_seconds = training_seconds = 0.0
    updates = 0
    mixed = mixed_schedule(messages, priority)
    for t, features in enumerate(x):
        with torch.no_grad():
            logits = model(features)
            losses.extend(
                F.binary_cross_entropy_with_logits(
                    logits, y[t].flatten(), reduction="none"
                ).tolist()
            )
            labels.extend(y[t].flatten().tolist())
        if method == "frozen" or t == 0 or t == len(x) - 1:
            continue
        started = time.process_time()
        j = t - 1
        z = model(x[j]).reshape(8, 2)
        if method == "tagged":
            selected = list(range(8))
            objective = F.binary_cross_entropy_with_logits(z, y[j])
        else:
            estimator, rule = method.split("_", 1)
            selection_start = time.process_time()
            if rule == "anonymous":
                selected = []
            elif rule == "mixed_random":
                selected = mixed[j]
            elif rule == "random":
                selected = np.argsort(priority[j])[:2].tolist()
            elif rule == "variance":
                selected = choose(z, messages[j], model, priority[j])
            else:
                raise ValueError(rule)
            selection_seconds += time.process_time() - selection_start
            expected = 0 if rule == "anonymous" else 2
            assert len(set(selected)) == len(selected) == expected
            terms = bag_loss(z, messages[j], estimator)
            if selected:
                supervised = F.binary_cross_entropy_with_logits(
                    z[selected], y[j, selected], reduction="none"
                ).mean(1)
                terms = terms.clone()
                terms[selected] = supervised
            objective = terms.mean()
        schedule.append(selected)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        updates += 1
        training_seconds += time.process_time() - started
    assert np.isfinite(losses).all()
    scored = np.asarray(losses[32:])
    changes = {k: float((v.detach() - initial[k]).norm()) for k, v in model.named_parameters()}
    assert np.isfinite(list(changes.values())).all()
    return {
        "method": method,
        "rate": rate,
        "loss": float(scored.mean()),
        "losses": scored.tolist(),
        "targets": labels[32:],
        "accuracy": float((scored < np.log(2)).mean()),
        "scored": len(scored),
        "schedule": schedule,
        "updates": updates,
        "parameter_change": changes,
        "tags": sum(map(len, schedule)),
        "mixed_tags": sum(
            int((messages[j, indices, 0] != messages[j, indices, 1]).sum())
            for j, indices in enumerate(schedule)
        ),
        "selection_seconds": selection_seconds,
        "training_seconds": training_seconds,
    }


def verify_freeze(path):
    freeze = json.loads(path.read_text())
    for source, expected in freeze["sha256"].items():
        assert digest(source) == expected, source


def summarize(rows):
    groups = sorted({r["group"] for r in rows})
    cells = sorted({(r["method"], r["rate"]) for r in rows})
    summaries = []
    for method, rate in cells:
        selected = [r for r in rows if r["method"] == method and r["rate"] == rate]
        means = {
            str(g): float(np.mean([r["loss"] for r in selected if r["group"] == g])) for g in groups
        }
        summaries.append(
            {
                "method": method,
                "rate": rate,
                "group": means,
                "mean": float(np.mean(list(means.values()))),
            }
        )
    return summaries


def tuning():
    verify_freeze(ROOT / "design_freeze.json")
    rows = []
    for speaker, x, y in read((2, 3, 6, 7, 8, 9)):
        for seed in SEEDS:
            data = stream(x, y, seed)
            for method in ("frozen", *ARMS):
                for rate in (0.01,) if method == "frozen" else RATES:
                    result = trajectory(data, seed, method, rate)
                    rows.append({"group": speaker, "inventory": len(y), "seed": seed, **result})
        print(f"completed tuning speaker {speaker}", flush=True)
    dev = summarize([r for r in rows if r["group"] in (2, 3, 6, 7)])
    val = summarize([r for r in rows if r["group"] in (8, 9)])
    selected = {}
    for arm in ARMS:
        candidates = [r for r in val if r["method"] == arm]
        best = min(r["mean"] for r in candidates)
        selected[arm] = min(r["rate"] for r in candidates if r["mean"] <= best + 1e-12)
    common = selected["tagged"]
    baseline = next(r for r in val if r["method"] == "frozen")
    tagged = next(r for r in val if r["method"] == "tagged" and r["rate"] == common)
    gains = {s: baseline["group"][s] - tagged["group"][s] for s in baseline["group"]}
    changes = [
        r["parameter_change"][k]
        for r in rows
        if r["group"] in (8, 9) and r["method"] == "tagged" and r["rate"] == common
        for k in ("inputs", "recurrent")
    ]
    stable = (
        np.mean(list(gains.values())) >= 0.02 and min(gains.values()) > 0 and min(changes) > 1e-6
    )
    return {
        "rows": rows,
        "development": dev,
        "validation": val,
        "selected_rates": selected,
        "common_rate": common,
        "validation_tagged_gains": gains,
        "stable_validation": bool(stable),
    }


def load_group(dataset, records):
    path = Path(f"data/p3l/{dataset}.h5")
    provenance = json.loads((ROOT / "data_provenance.json").read_text())
    assert digest(path) == provenance[dataset]["extracted_sha256"]
    arrays, targets = [], []
    with h5py.File(path, "r") as source:
        for i in records:
            label = int(source["labels"][i])
            targets.append(label)
            times = source["spikes/times"][i]
            units = source["spikes/units"][i]
            valid = (times >= 0) & (times < 1)
            counts = np.zeros((40, 70), dtype=np.float32)
            np.add.at(
                counts, (np.minimum((times[valid] * 40).astype(int), 39), units[valid] // 10), 1
            )
            arrays.append(np.log1p(counts) / 3)
    classes = sorted(set(targets))
    assert len(classes) == 2
    return torch.tensor(np.stack(arrays)), torch.tensor(
        [int(v == classes[1]) for v in targets], dtype=torch.float32
    )


def evaluation():
    verify_freeze(ROOT / "evaluation_freeze.json")
    selection = json.loads((ROOT / "tuning.json").read_text())
    assert selection["stable_validation"], "stability screen failed"
    inventory = json.loads((ROOT / "inventory.json").read_text())
    rows = []
    for dataset, groups in inventory["groups"].items():
        for group, spec in groups.items():
            x, y = load_group(dataset, spec["records"])
            for seed in SEEDS:
                data = stream(x, y, seed)
                for method in ("frozen", *ARMS):
                    rates = (
                        (0.01,)
                        if method == "frozen"
                        else sorted({selection["common_rate"], selection["selected_rates"][method]})
                    )
                    for rate in rates:
                        row = trajectory(data, seed, method, rate)
                        rows.append(
                            {
                                "dataset": dataset,
                                "group": group,
                                "seed": seed,
                                "inventory": len(y),
                                **row,
                            }
                        )
            print(f"completed evaluation {dataset} group {group}", flush=True)
    return {"rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("tuning", "evaluation"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    result = {"tuning": tuning, "evaluation": evaluation}[args.phase]()
    assert time.monotonic() - started < 7200, "model execution exceeded two-hour limit"
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
