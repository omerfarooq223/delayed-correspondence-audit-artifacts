"""CPU recurrent-LIF feasibility and speaker-disjoint disclosure replay."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path("experiments/p3f")
SEEDS = range(31101, 31107)
DEV = (2, 3, 6, 7)
EVAL = (8, 9)
RATES = (0.25, 1.0, 4.0)
DATA = Path("data/p3/shd_train.h5")
METHODS = ("frozen", "tagged", "exact_variance", "upm_random", "upm_variance", "upm_transplant")


class Model(nn.Module):
    def __init__(self, seed):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.inputs = nn.Parameter(0.6 * torch.eye(70) + 0.01 * torch.randn(70, 70, generator=gen))
        self.recurrent = nn.Parameter(0.01 * torch.randn(70, 70, generator=gen))
        self.readout = nn.Parameter(0.02 * torch.randn(280, generator=gen))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        drive = x @ self.inputs
        v = torch.zeros_like(drive[:, 0])
        spike = torch.zeros_like(v)
        quarter, features = [], []
        for t in range(40):
            v = 0.65 * v + drive[:, t] + spike @ self.recurrent
            margin = v - 0.6
            hard = (margin >= 0).to(v.dtype)
            soft = margin / (1.0 + 5.0 * margin.abs())
            spike = hard + (soft - soft.detach())
            v = v - 0.6 * hard
            quarter.append(spike)
            if len(quarter) == 10:
                features.append(torch.stack(quarter).mean(0))
                quarter.clear()
        f = torch.cat(features, dim=1)
        f = f * (8**0.5 / f.norm(dim=1, keepdim=True).clamp_min(1.0))
        return f @ self.readout + self.bias


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(speakers):
    expected = json.loads(Path("experiments/p3/data_provenance.json").read_text())
    assert digest(DATA) == expected["extracted_sha256"]
    with h5py.File(DATA, "r") as f:
        ids = f["extra/speaker"][:]
        for speaker in speakers:
            records, targets = [], []
            for i in np.flatnonzero(ids == speaker):
                y = int(f["labels"][int(i)])
                if y not in (0, 1):
                    continue
                t = f["spikes/times"][int(i)]
                u = f["spikes/units"][int(i)]
                valid = (0 <= t) & (t < 1)
                a = np.zeros((40, 70), dtype=np.float32)
                np.add.at(a, (np.minimum((t[valid] * 40).astype(int), 39), u[valid] // 10), 1)
                records.append(np.log1p(a) / 3)
                targets.append(y)
            if len(targets) < 48:
                raise RuntimeError(f"speaker {speaker} has fewer than three complete windows")
            yield (
                speaker,
                torch.tensor(np.stack(records)),
                torch.tensor(targets, dtype=torch.float32),
            )


def stream(x, y, seed):
    indices = np.random.default_rng(seed).permutation(len(y))[: len(y) // 16 * 16]
    xx = x[indices].reshape(-1, 16, 40, 70)
    yy = y[indices].reshape(-1, 8, 2)
    swapped = np.random.default_rng(seed + 100000).integers(0, 2, yy.shape[:2]).astype(bool)
    messages = yy.clone()
    messages[swapped] = yy[swapped].flip(1)
    priority = np.random.default_rng(seed + 200000).random(yy.shape[:2])
    return xx, yy, messages, priority


def bag_loss(z, messages, estimator):
    if estimator == "exact":
        a = (F.softplus(z) - messages * z).sum(dim=1)
        b = (F.softplus(z) - messages.flip(1) * z).sum(dim=1)
        return -(torch.logaddexp(-a, -b) - np.log(2)) / 2
    alpha = messages.mean(1)
    prior = alpha.mean()
    base = (F.softplus(z) - prior * z).mean(1)
    mean_z = z.mean(1)
    other_base = (base.sum() - base) / 7
    other_z = (mean_z.sum() - mean_z) / 7
    return other_base - 2 * (alpha - prior) * (mean_z - other_z)


def choose(z, messages, model, priority):
    delta = (messages[:, 0] - messages[:, 1]) * (z[:, 0] - z[:, 1])
    q = delta.detach().sigmoid()
    values = np.zeros(8)
    for i in torch.nonzero(messages[:, 0] != messages[:, 1], as_tuple=True)[0].tolist():
        grads = torch.autograd.grad(delta[i] / 2, tuple(model.parameters()), retain_graph=True)
        values[i] = float(q[i] * (1 - q[i]) * sum(g.square().sum() for g in grads))
    return np.lexsort((priority, -values))[:2].tolist()


def trajectory(data, seed, method, rate, source=None):
    x, y, messages, priority = data
    model = Model(seed + 300000)
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    opt = torch.optim.SGD(model.parameters(), lr=rate, weight_decay=0.0001)
    losses, schedule = [], []
    for t, features in enumerate(x):
        with torch.no_grad():
            logits = model(features)
            losses.extend(
                F.binary_cross_entropy_with_logits(
                    logits, y[t].flatten(), reduction="none"
                ).tolist()
            )
        if method == "frozen" or t == 0 or t == len(x) - 1:
            continue
        j = t - 1
        z = model(x[j]).reshape(8, 2)
        if method == "tagged":
            objective = F.binary_cross_entropy_with_logits(z, y[j])
        else:
            estimator, rule = method.split("_", 1)
            if rule == "variance":
                selected = choose(z, messages[j], model, priority[j])
            elif rule == "random":
                selected = np.argsort(priority[j])[:2].tolist()
            else:
                selected = source[j]
            assert len(set(selected)) == 2 and all(0 <= k < 8 for k in selected)
            schedule.append(selected)
            tagged_loss = F.binary_cross_entropy_with_logits(
                z[selected], y[j, selected], reduction="none"
            ).mean(1)
            other = [i for i in range(8) if i not in selected]
            objective = (bag_loss(z, messages[j], estimator)[other].sum() + tagged_loss.sum()) / 8
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    assert np.isfinite(losses).all()
    changes = {k: float((v.detach() - initial[k]).norm()) for k, v in model.named_parameters()}
    assert np.isfinite(list(changes.values())).all()
    return {
        "method": method,
        "loss": float(np.mean(losses[32:])),
        "scored": len(losses) - 32,
        "losses": losses[32:],
        "schedule": schedule,
        "parameter_change": changes,
    }


def development():
    rows = []
    for speaker, x, y in read(DEV):
        for seed in SEEDS:
            data = stream(x, y, seed)
            frozen = trajectory(data, seed, "frozen", RATES[0])
            for rate in RATES:
                tagged = trajectory(data, seed, "tagged", rate)
                rows.append(
                    {
                        "speaker": speaker,
                        "inventory": len(y),
                        "seed": seed,
                        "rate": rate,
                        "frozen": frozen,
                        "tagged": tagged,
                    }
                )
    summaries = []
    for rate in RATES:
        rr = [r for r in rows if r["rate"] == rate]
        values = [
            float(
                np.mean(
                    [r["frozen"]["loss"] - r["tagged"]["loss"] for r in rr if r["speaker"] == s]
                )
            )
            for s in DEV
        ]
        mean = float(np.mean(values))
        changes = min(
            min(r["tagged"]["parameter_change"][k] for k in ("inputs", "recurrent")) for r in rr
        )
        summaries.append(
            {
                "rate": rate,
                "speaker_gains": values,
                "mean": mean,
                "min_backbone_change": changes,
                "passes": mean >= 0.02 and sum(v > 0 for v in values) >= 3 and changes > 1e-6,
            }
        )
    eligible = [r for r in summaries if r["passes"]]
    choice = max(eligible, key=lambda r: r["mean"])["rate"] if eligible else None
    return {"rows": rows, "summaries": summaries, "chosen_rate": choice}


def evaluation():
    freeze = json.loads((ROOT / "evaluation_freeze.json").read_text())
    for path, expected in freeze["sha256"].items():
        assert digest(path) == expected, path
    rate = json.loads((ROOT / "development.json").read_text())["chosen_rate"]
    assert rate is not None and rate == freeze["rate"]
    rows = []
    for speaker, x, y in read(EVAL):
        for seed in SEEDS:
            data = stream(x, y, seed)
            source = None
            for method in METHODS:
                row = trajectory(data, seed, method, rate, source)
                if method == "exact_variance":
                    source = row["schedule"]
                rows.append({"speaker": speaker, "inventory": len(y), "seed": seed, **row})
    contrasts = {}
    for first, second in (
        ("upm_random", "upm_variance"),
        ("upm_random", "upm_transplant"),
        ("upm_transplant", "upm_variance"),
        ("frozen", "tagged"),
    ):
        result = {}
        for speaker in EVAL:
            lookup = {(r["seed"], r["method"]): r["loss"] for r in rows if r["speaker"] == speaker}
            diffs = [lookup[seed, first] - lookup[seed, second] for seed in SEEDS]
            result[str(speaker)] = {
                "mean": float(np.mean(diffs)),
                "order_range": [min(diffs), max(diffs)],
            }
        mean = float(np.mean([r["mean"] for r in result.values()]))
        contrasts[f"{first}_minus_{second}"] = {
            "speaker": result,
            "mean": mean,
            "meets_policy_screen": mean >= 0.01 and all(v["mean"] > 0 for v in result.values()),
        }
    return {"rows": rows, "contrasts": contrasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("development", "evaluation"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with args.output.open("x") as out:
        result = {"development": development, "evaluation": evaluation}[args.phase]()
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
