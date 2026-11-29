"""Validation-only evaluation of uncertainty over delayed label assignments."""

import argparse
import json
from math import isclose, log2
from statistics import fmean

from contextsurvival_snn.evaluation.pivot_p0 import Delivery, TaggedDelivery, _stream
from contextsurvival_snn.evaluation.pivot_p1a import STEP, BlockNeuron, softplus
from contextsurvival_snn.evaluation.pivot_p1b import (
    EPOCH,
    PERIOD,
    REGIMES,
    SCHEDULES,
    Decision,
    InputSpike,
    Learner,
    _fixture,
    assignment_update,
    dot,
)

VALIDATION = {"P1A": range(27101, 27121), "P1B": range(27501, 27521)}
HORIZONS = (1, 8, 32)


def require_validation(dataset, seed):
    if type(seed) is not int or seed not in VALIDATION.get(dataset, ()):
        raise ValueError("P2A requires the matching validation seed")


def disagreement(features, labels, q):
    delta = tuple((labels[0] - labels[1]) * (a - b) / 2 for a, b in zip(*features, strict=True))
    norm_sq = dot(delta, delta)
    return norm_sq, q * (1 - q) * norm_sq


def fork(weight, features, labels, prior, true_zero, step, retention):
    _, mean, q = assignment_update(weight, features, labels, prior, payload=True)
    _, oracle, _ = assignment_update(weight, features, labels, float(true_zero), payload=True)
    if features[0] == features[1]:
        q = prior
        mean = oracle
    tag = tuple(retention * w + step * g for w, g in zip(weight, oracle, strict=True))
    anon = tuple(retention * w + step * g for w, g in zip(weight, mean, strict=True))
    separation, vg = disagreement(features, labels, q)
    squared = sum((a - b) ** 2 for a, b in zip(tag, anon, strict=True))
    return (
        tag,
        anon,
        {
            "same_features": features[0] == features[1],
            "same_labels": labels[0] == labels[1],
            "q": q,
            "correct": (q >= 0.5) == true_zero,
            "true_mass": q if true_zero else 1 - q,
            "entropy": -sum(v * log2(v) for v in (q, 1 - q) if v > 0),
            "score_separation_sq": separation,
            "vg": vg,
            "parameter_disagreement_sq": squared,
        },
    )


def loss(logit, target):
    return softplus((1 - 2 * target) * logit)


def score_fork(tag, anon, future):
    differences = []
    for features, target in future:
        tag_logit, anon_logit = dot(tag, features), dot(anon, features)
        differences.append(loss(anon_logit, target) - loss(tag_logit, target))
    return {
        str(h): {
            "signed": fmean(differences[:h]),
            "absolute": abs(fmean(differences[:h])),
            "mean_absolute": fmean(abs(d) for d in differences[:h]),
        }
        for h in HORIZONS
        if len(differences) >= h
    }


class Audit:
    def __init__(self):
        self.future = []
        self.predictions = []
        self.forks = []

    def record_prediction(self, time, features, target, tagged, anonymous):
        self.future.append((features, target))
        self.predictions.append(
            {
                "time": time,
                "loss": [loss(result[0], target) for result in (tagged, anonymous)],
                "hard": [(result[1] >= 0.5) != target for result in (tagged, anonymous)],
                "spike": [result[2] != target for result in (tagged, anonymous)],
            }
        )

    def record_fork(self, time, start, weight, features, labels, prior, true_zero, step, retention):
        tag, anon, row = fork(weight, features, labels, prior, true_zero, step, retention)
        self.forks.append((len(self.future), tag, anon, dict(row, start=start, time=time)))
        return anon

    def finish(self, switches):
        online = {}
        for i, method in enumerate(("tagged", "anonymous")):
            windows = [
                [p["loss"][i] for p in self.predictions if p["time"] >= switch][:64]
                for switch in switches
            ]
            online[method] = {
                "loss": fmean(p["loss"][i] for p in self.predictions),
                "hard": sum(p["hard"][i] for p in self.predictions),
                "spike": sum(p["spike"][i] for p in self.predictions),
                "early": fmean(v for window in windows for v in window[:32]),
                "late": fmean(v for window in windows for v in window[32:]),
            }
        rows = []
        for index, tag, anon, row in self.forks:
            rows.append(
                dict(
                    row,
                    crossing=any(row["start"] < switch <= row["time"] for switch in switches),
                    horizons=score_fork(tag, anon, self.future[index : index + max(HORIZONS)]),
                )
            )
        return online, rows


def audit_p1a(seed, schedule, audit):
    tagged = BlockNeuron("tagged", schedule)
    anon = BlockNeuron("timing" if schedule == "structured" else "bag", schedule)
    for block in _stream(seed, schedule):
        start = block.inputs[0][-1].time_us
        for spikes, draw, target in zip(block.inputs, block.draws, block.labels, strict=True):
            tag_prediction = tagged.predict(spikes, draw)
            anon_prediction = anon.predict(spikes, draw)
            time, x = anon.features[-1]
            audit.record_prediction(time, (x,), target, tag_prediction, anon_prediction)
        first, second = block.deliveries
        origin_times = tuple(t for t, _ in anon.features)
        tagged.learn(TaggedDelivery(first, origin_times[block.first_origin]))
        anon.learn(first)
        prior = float(first.time_us % 100_000 == 60_000) if schedule == "structured" else 0.5
        expected = audit.record_fork(
            second.time_us,
            start,
            (anon.weight,),
            tuple((x,) for _, x in anon.features),
            (first.label, second.label),
            prior,
            block.first_origin == 0,
            STEP,
            1.0,
        )
        tagged.learn(TaggedDelivery(second, origin_times[1 - block.first_origin]))
        anon.learn(second)
        assert isclose(anon.weight, expected[0], abs_tol=1e-12)
    return (12_800_000, 25_600_000, 38_400_000)


def audit_p1b(seed, regime, schedule, audit):
    replay = _fixture(seed, regime, schedule)
    tagged = Learner("tagged_track", schedule)
    anon = Learner("combined_track", schedule)
    first_origins = {}
    reliability = {"structured": 1.0, "partial": 0.75, "randomized": 0.5}[schedule]
    for event in replay.events:
        if type(event) is InputSpike:
            tagged.spike(event)
            anon.spike(event)
        elif type(event) is Decision:
            tag_prediction = tagged.predict(event.time_us, event.draw)
            anon_prediction = anon.predict(event.time_us, event.draw)
            group = (event.time_us - EPOCH) // PERIOD
            audit.record_prediction(
                event.time_us,
                anon.pending[group].features[-1],
                event.target,
                tag_prediction,
                anon_prediction,
            )
        else:
            public = event.public
            assert type(public) is Delivery
            group = (public.time_us - EPOCH - 80_000) // PERIOD
            start = EPOCH + group * PERIOD
            pending = anon.pending[group]
            expected = None
            if pending.first is None:
                first_origins[group] = event.origin_us
            else:
                first = pending.first
                prior = (
                    reliability if (first.time_us - EPOCH) % PERIOD == 5_000 else 1 - reliability
                )
                expected = audit.record_fork(
                    public.time_us,
                    start,
                    anon.weights,
                    tuple(pending.features),
                    (first.label, public.label),
                    prior,
                    first_origins.pop(group) == start,
                    0.6,
                    0.985,
                )
            tagged.learn(event)
            anon.learn(public)
            if expected is not None:
                assert all(
                    isclose(a, b, abs_tol=1e-12)
                    for a, b in zip(anon.weights, expected, strict=True)
                )
    return replay.switches


def run(dataset, seed, regime, schedule):
    require_validation(dataset, seed)
    audit = Audit()
    if dataset == "P1A" and regime == "scalar" and schedule in ("structured", "randomized"):
        switches = audit_p1a(seed, schedule, audit)
    elif dataset == "P1B" and regime in REGIMES and schedule in SCHEDULES:
        switches = audit_p1b(seed, regime, schedule, audit)
    else:
        raise ValueError("unknown P2A validation setting")
    online, groups = audit.finish(switches)
    return dict(
        dataset=dataset, seed=seed, regime=regime, schedule=schedule, online=online, groups=groups
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for dataset, seeds in VALIDATION.items():
        settings = (
            (("scalar", "structured"), ("scalar", "randomized"))
            if dataset == "P1A"
            else tuple((regime, schedule) for regime in REGIMES for schedule in SCHEDULES)
        )
        for regime, schedule in settings:
            for seed in seeds:
                print(json.dumps(run(dataset, seed, regime, schedule), sort_keys=True))


if __name__ == "__main__":
    main()
