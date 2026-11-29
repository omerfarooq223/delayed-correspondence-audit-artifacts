"""Paired SNN replays verify query savings without changing training targets."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from run_p3f_snn import bag_loss, stream
from run_p3l_stability import load_group, verify_freeze
from run_p3m_stability import load, pretrain

from contextsurvival_snn.evaluation.provenance_queries import resolve_pair_targets

ROOT = Path("experiments/p3n")
SEEDS = (35101, 35102, 35103)
ARMS = ("full", "exact_random", "upm_random")


def parameter_digest(model):
    value = hashlib.sha256()
    for name, parameter in model.named_parameters():
        value.update(name.encode())
        value.update(parameter.detach().contiguous().numpy().tobytes())
    return value.hexdigest()


def memory_loss(model, memory, arm):
    logits = model(torch.cat([r["features"] for r in memory])).reshape(len(memory), 8, 2)
    if arm == "full":
        targets = torch.stack([r["targets"] for r in memory])
        return F.binary_cross_entropy_with_logits(logits, targets)
    estimator = arm.split("_")[0]
    objectives = []
    for z, row in zip(logits, memory, strict=True):
        messages, proposed = row["messages"], row["proposed"]
        aggregate = bag_loss(z, messages, estimator)
        equal = messages[:, 0] == messages[:, 1]
        public = F.binary_cross_entropy_with_logits(z, messages, reduction="none").mean(1)
        terms = torch.where(equal, public, aggregate).clone()
        terms[proposed] = F.binary_cross_entropy_with_logits(
            z[proposed], row["targets"], reduction="none"
        ).mean(1)
        objectives.append(terms)
    return torch.stack(objectives).mean()


def trajectory(initial, data, arm, cancel):
    x, y, messages, priority = data
    model = copy.deepcopy(initial)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02, weight_decay=0.0001)
    losses, logits, updates, memory = [], [], [], []
    provider_calls = []
    for t, features in enumerate(x):
        with torch.no_grad():
            z = model(features)
            logits.extend(z.tolist())
            losses.extend(
                F.binary_cross_entropy_with_logits(z, y[t].flatten(), reduction="none").tolist()
            )
        if t == 0 or t == len(x) - 1:
            continue
        j = t - 1
        proposed = list(range(8)) if arm == "full" else np.argsort(priority[j])[:2].tolist()

        def query(index, window=j):
            provider_calls.append((window, index))
            return y[window, index]

        targets, paid = resolve_pair_targets(messages[j], proposed, query, cancel_redundant=cancel)
        expected = [i for i in proposed if not cancel or messages[j, i, 0] != messages[j, i, 1]]
        assert paid == expected
        memory.append(
            {"features": x[j], "messages": messages[j], "proposed": proposed, "targets": targets}
        )
        memory = memory[-4:]
        objective = memory_loss(model, memory, arm)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        updates.append(
            {
                "proposed": proposed,
                "paid": paid,
                "resolved_targets": targets.tolist(),
                "parameter_sha256": parameter_digest(model),
            }
        )
    assert updates and np.isfinite(losses).all()
    assert len(provider_calls) == sum(len(u["paid"]) for u in updates)
    return {
        "arm": arm,
        "cancel_redundant": cancel,
        "loss": float(np.mean(losses[32:])),
        "accuracy": float((np.array(losses[32:]) < np.log(2)).mean()),
        "logits": logits[32:],
        "losses": losses[32:],
        "updates": updates,
        "provider_calls": len(provider_calls),
        "proposals": sum(len(u["proposed"]) for u in updates),
    }


def run():
    verify_freeze(ROOT / "freeze.json")
    new = json.loads(Path("experiments/p3m/inventory.json").read_text())
    old = json.loads(Path("experiments/p3l/inventory.json").read_text())
    source_x, source_y = load(new["source"])
    groups = {("ssc_validation", g): load(spec) for g, spec in new["groups"]["validation"].items()}
    for dataset, mapping in old["groups"].items():
        for group, spec in mapping.items():
            groups[dataset, group] = load_group(dataset, spec["records"])
    rows = []
    for seed in SEEDS:
        initial, _ = pretrain(source_x, source_y, seed)
        for (dataset, group), (x, y) in groups.items():
            data = stream(x, y, seed)
            for arm in ARMS:
                baseline = trajectory(initial, data, arm, False)
                cancelled = trajectory(initial, data, arm, True)
                assert baseline["losses"] == cancelled["losses"]
                assert baseline["logits"] == cancelled["logits"]
                assert baseline["proposals"] == cancelled["proposals"]
                for first, second in zip(baseline["updates"], cancelled["updates"], strict=True):
                    for field in ("proposed", "resolved_targets", "parameter_sha256"):
                        assert first[field] == second[field], field
                assert cancelled["provider_calls"] <= baseline["provider_calls"]
                for row in (baseline, cancelled):
                    rows.append({"dataset": dataset, "group": group, "seed": seed, **row})
        print(f"completed paired query audit seed {seed}", flush=True)
    summaries = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        summaries[dataset] = {}
        for arm in ARMS:
            selected = [r for r in rows if r["dataset"] == dataset and r["arm"] == arm]
            reference = [r for r in selected if not r["cancel_redundant"]]
            cancelled = [r for r in selected if r["cancel_redundant"]]
            paid_before = sum(r["provider_calls"] for r in reference)
            paid_after = sum(r["provider_calls"] for r in cancelled)
            means = [
                np.mean([r["loss"] for r in reference if r["group"] == group])
                for group in sorted({r["group"] for r in reference})
            ]
            summaries[dataset][arm] = {
                "query_reference": paid_before,
                "query_cancelled": paid_after,
                "saved_fraction": 1 - paid_after / paid_before,
                "mean_loss": float(np.mean(means)),
                "paired_loss_difference": 0.0,
                "maximum_logit_difference": 0.0,
                "identity_failures": 0,
            }
    return {
        "rows": rows,
        "summaries": summaries,
        "trajectories": len(rows),
        "sealed_p3m_groups_evaluated": False,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with (ROOT / "results.json").open("x") as out:
        json.dump(run(), out, indent=2, allow_nan=False)
        out.write("\n")
