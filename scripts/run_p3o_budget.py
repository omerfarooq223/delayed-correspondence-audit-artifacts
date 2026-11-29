"""Calibrate a paid-origin cap, then test predictive utility on sealed speakers."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from run_p3f_snn import stream
from run_p3l_stability import verify_freeze
from run_p3m_stability import RATES, SEEDS, load, pretrain
from run_p3n_query_cost import memory_loss

from contextsurvival_snn.evaluation.provenance_queries import resolve_pair_targets

ROOT = Path("experiments/p3o")
ARMS = ("full", "exact_0", "exact_1", "exact_2", "exact_entropy", "exact_variance", "upm_1")


def proposals(model, features, messages, priorities, arm):
    if arm == "full":
        return list(range(8))
    mixed = torch.nonzero(messages[:, 0] != messages[:, 1], as_tuple=True)[0].tolist()
    if arm in ("exact_0", "exact_1", "exact_2", "upm_1"):
        count = int(arm[-1])
        return sorted(mixed, key=lambda i: priorities[i])[:count]
    logits = model(features).reshape(8, 2)
    delta = (messages[:, 0] - messages[:, 1]) * (logits[:, 0] - logits[:, 1])
    q = delta.detach().sigmoid()
    values = np.zeros(8)
    for i in mixed:
        if arm == "exact_entropy":
            p = float(q[i].clamp(1e-7, 1 - 1e-7))
            values[i] = -p * np.log(p) - (1 - p) * np.log(1 - p)
        elif arm == "exact_variance":
            gradients = torch.autograd.grad(
                delta[i] / 2, tuple(model.parameters()), retain_graph=True
            )
            values[i] = float(q[i] * (1 - q[i]) * sum(g.square().sum() for g in gradients))
        else:
            raise ValueError(arm)
    return sorted(mixed, key=lambda i: (-values[i], priorities[i]))[:1]


def trajectory(initial, data, arm, rate):
    x, y, messages, priority = data
    model = copy.deepcopy(initial)
    initial_parameters = {k: v.detach().clone() for k, v in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=rate, weight_decay=0.0001)
    losses, labels, purchases, memory = [], [], [], []
    provider_calls = []
    for t, features in enumerate(x):
        with torch.no_grad():
            losses.extend(
                F.binary_cross_entropy_with_logits(
                    model(features), y[t].flatten(), reduction="none"
                ).tolist()
            )
            labels.extend(y[t].flatten().tolist())
        if arm == "frozen" or t == 0 or t == len(x) - 1:
            continue
        j = t - 1
        proposed = proposals(model, x[j], messages[j], priority[j], arm)

        def query(index, window=j):
            provider_calls.append((window, index))
            return y[window, index]

        targets, paid = resolve_pair_targets(messages[j], proposed, query, cancel_redundant=True)
        assert all(messages[j, i, 0] != messages[j, i, 1] for i in paid)
        expected = (
            len(paid)
            if arm == "full"
            else (int(arm[-1]) if arm in ("exact_0", "exact_1", "exact_2", "upm_1") else 1)
        )
        assert len(paid) <= expected and (arm == "full" or paid == proposed)
        memory.append(
            {"features": x[j], "messages": messages[j], "proposed": proposed, "targets": targets}
        )
        memory = memory[-4:]
        objective = memory_loss(model, memory, arm)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        purchases.append(paid)
    scored = np.asarray(losses[32:])
    assert len(scored) and np.isfinite(scored).all()
    changes = {
        k: float((v.detach() - initial_parameters[k]).norm()) for k, v in model.named_parameters()
    }
    if arm != "frozen":
        assert changes["inputs"] > 1e-6 and changes["recurrent"] > 1e-6
    assert len(provider_calls) == sum(map(len, purchases))
    return {
        "arm": arm,
        "rate": rate,
        "loss": float(scored.mean()),
        "accuracy": float((scored < np.log(2)).mean()),
        "losses": scored.tolist(),
        "targets": labels[32:],
        "purchases": purchases,
        "query_count": len(provider_calls),
        "updates": len(purchases),
        "parameter_change": changes,
    }


def describe(values, calibration=False):
    array = np.asarray(values)
    count = len(array)
    assert count == (4 if calibration else 8)
    se = float(array.std(ddof=1) / np.sqrt(count))
    mean = float(array.mean())
    one = 2.353363435 if calibration else 1.894578605
    two = 3.182446305 if calibration else 2.364624251
    return {
        "mean": mean,
        "upper95_one_sided": mean + one * se,
        "interval95": [mean - two * se, mean + two * se],
        "positive_groups": int((array > 0).sum()),
        "group_values": array.tolist(),
    }


def cell(rows, arm, rate):
    selected = [r for r in rows if r["arm"] == arm and r["rate"] == rate]
    groups = sorted({r["group"] for r in rows})
    assert len(selected) == len(groups) * 3
    losses = [float(np.mean([r["loss"] for r in selected if r["group"] == g])) for g in groups]
    accuracies = [
        float(np.mean([r["accuracy"] for r in selected if r["group"] == g])) for g in groups
    ]
    return {
        "losses": losses,
        "mean_loss": float(np.mean(losses)),
        "accuracy": float(np.mean(accuracies)),
        "queries": sum(r["query_count"] for r in selected),
    }


def compare(rows, policy, rates, common, calibration):
    result = {}
    for version in ("common", "tuned"):
        selected_rate = common if version == "common" else rates[policy]
        reference = cell(rows, "full", common)
        frozen = cell(rows, "frozen", RATES[0])
        candidate = cell(rows, policy, selected_rate)
        excess = describe(np.subtract(candidate["losses"], reference["losses"]), calibration)
        improvement = describe(np.subtract(frozen["losses"], candidate["losses"]), calibration)
        result[version] = {
            "candidate": candidate,
            "reference": reference,
            "frozen": frozen,
            "excess_loss": excess,
            "improvement": improvement,
        }
    return result


def calibration():
    verify_freeze(ROOT / "design_freeze.json")
    inventory = json.loads(Path("experiments/p3m/inventory.json").read_text())
    source_x, source_y = load(inventory["source"])
    groups = {g: load(spec) for g, spec in inventory["groups"]["validation"].items()}
    rows = []
    for seed in SEEDS:
        initial, _ = pretrain(source_x, source_y, seed)
        for group, (x, y) in groups.items():
            data = stream(x, y, seed)
            rows.append(
                {"group": group, "seed": seed, **trajectory(initial, data, "frozen", RATES[0])}
            )
            for arm in ARMS:
                for rate in RATES:
                    rows.append(
                        {"group": group, "seed": seed, **trajectory(initial, data, arm, rate)}
                    )
        print(f"completed budget calibration seed {seed}", flush=True)
    rates = {}
    for arm in ARMS:
        candidates = [(cell(rows, arm, rate)["mean_loss"], rate) for rate in RATES]
        best = min(value for value, _ in candidates)
        rates[arm] = min(rate for value, rate in candidates if value <= best + 1e-12)
    common = rates["full"]
    screens = {}
    for policy in ("exact_0", "exact_1", "exact_2"):
        comparisons = compare(rows, policy, rates, common, True)
        passes = all(
            r["improvement"]["mean"] >= 0.01
            and r["improvement"]["positive_groups"] >= 3
            and r["candidate"]["accuracy"] >= 0.70
            and r["excess_loss"]["upper95_one_sided"] < 0.01
            for r in comparisons.values()
        )
        screens[policy] = {"comparisons": comparisons, "passes": passes}
    selected = next((policy for policy, value in screens.items() if value["passes"]), None)
    return {
        "rows": rows,
        "selected_rates": rates,
        "common_rate": common,
        "screens": screens,
        "selected_policy": selected,
    }


def evaluation():
    verify_freeze(ROOT / "evaluation_freeze.json")
    choices = json.loads((ROOT / "calibration.json").read_text())
    assert choices["selected_policy"] is not None
    inventory = json.loads(Path("experiments/p3m/inventory.json").read_text())
    source_x, source_y = load(inventory["source"])
    groups = {g: load(spec) for g, spec in inventory["groups"]["heldout"].items()}
    rows = []
    for seed in SEEDS:
        initial, _ = pretrain(source_x, source_y, seed)
        for group, (x, y) in groups.items():
            data = stream(x, y, seed)
            rows.append(
                {"group": group, "seed": seed, **trajectory(initial, data, "frozen", RATES[0])}
            )
            for arm in ARMS:
                for rate in sorted({choices["common_rate"], choices["selected_rates"][arm]}):
                    rows.append(
                        {"group": group, "seed": seed, **trajectory(initial, data, arm, rate)}
                    )
        print(f"completed sealed budget evaluation seed {seed}", flush=True)
    primary = compare(
        rows, choices["selected_policy"], choices["selected_rates"], choices["common_rate"], False
    )
    for record in primary.values():
        reference_queries = record["reference"]["queries"]
        saving = 1 - record["candidate"]["queries"] / reference_queries
        improvement, excess = record["improvement"], record["excess_loss"]
        record["saved_fraction_vs_efficient_full"] = saving
        record["passes"] = bool(
            excess["upper95_one_sided"] < 0.01
            and improvement["mean"] >= 0.01
            and improvement["positive_groups"] >= 6
            and improvement["interval95"][0] > 0
            and record["candidate"]["accuracy"] >= 0.70
            and saving >= 0.50
        )
    tables = {}
    for version in ("common", "tuned"):
        tables[version] = {
            arm: cell(
                rows,
                arm,
                choices["common_rate"] if version == "common" else choices["selected_rates"][arm],
            )
            for arm in ARMS
        }
        tables[version]["frozen"] = cell(rows, "frozen", RATES[0])
    return {
        "rows": rows,
        "selected_policy": choices["selected_policy"],
        "primary": primary,
        "all_primary_conditions_pass": all(r["passes"] for r in primary.values()),
        "tables": tables,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("calibration", "evaluation"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = calibration() if args.phase == "calibration" else evaluation()
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
