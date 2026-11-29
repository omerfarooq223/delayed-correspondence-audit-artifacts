"""Development-only grouping-by-clock factorial on the P1B spike neuron."""

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from math import isclose, log2, sqrt
from random import Random
from statistics import fmean, stdev

from contextsurvival_snn.evaluation.pivot_p0 import Delivery, TaggedDelivery
from contextsurvival_snn.evaluation.pivot_p1a import softplus
from contextsurvival_snn.evaluation.pivot_p1b import (
    EPOCH,
    PERIOD,
    Decision,
    InputSpike,
    Learner,
    assignment_update,
    dot,
    feature,
    probability,
    teacher_weights,
)
from contextsurvival_snn.evaluation.pivot_p2a import disagreement

DEVELOPMENT = tuple(range(27801, 27809))
GROUPS = 128
BLOCK_US = 4 * PERIOD
CLOCKS = {"random": 0.5, "partial": 0.75, "structured": 1.0}
PAIRS = {
    "identical": ((0, 1), (2, 3), (4, 5), (6, 7)),
    "near": ((0, 2), (1, 3), (4, 6), (5, 7)),
    "far": ((0, 4), (1, 5), (2, 6), (3, 7)),
}
AGES = ((2000, 3000), (2000, 5000), (10000, 3000), (10000, 5000))
FORK_BLOCKS = tuple(range(8, 113, 8))
HORIZONS = (1, 8, 32)
STEP, RETENTION = 0.60, 0.985


@dataclass(frozen=True, slots=True)
class Membership:
    candidates: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class PairScore:
    features: tuple
    labels: tuple[int, int]
    q: float
    direction: tuple


def fixture(seed, grouping, clock):
    if type(seed) is not int or seed not in DEVELOPMENT:
        raise ValueError("P2C accepts only fresh development seeds")
    pairs, reliability = PAIRS[grouping], CLOCKS[clock]
    order, targets, spikes, bits, swaps = (Random(10 * seed + k) for k in range(5))
    for block in range(GROUPS):
        start = EPOCH + BLOCK_US * block
        identities = list(range(8))
        order.shuffle(identities)
        decisions = {}
        teacher = teacher_weights("nonmirrored", block // 32)
        for slot, identity in enumerate(identities):
            time = start + 20_000 * slot
            ages = AGES[identity // 2]
            yield from sorted(
                (InputSpike(time - age, ch) for ch, age in enumerate(ages)),
                key=lambda item: (item.time_us, item.channel),
            )
            y = int(targets.random() < probability(dot(teacher, feature(ages))))
            decision = Decision(time, y, spikes.random())
            decisions[identity] = decision
            yield decision
        members = tuple(
            tuple(sorted((decisions[a], decisions[b]), key=lambda d: d.time_us)) for a, b in pairs
        )
        yield Membership(tuple(tuple(d.time_us for d in pair) for pair in members))
        for i, candidates in enumerate(members):
            bit = bits.randrange(2)
            first = bit if swaps.random() < reliability else 1 - bit
            times = (start + 141_000 + 2000 * i + 250 * bit, start + 142_000 + 2000 * i)
            for time, slot in zip(times, (first, 1 - first), strict=True):
                decision = candidates[slot]
                yield TaggedDelivery(Delivery(time, decision.target), decision.time_us)


class BatchLearner(Learner):
    """P1B spike dynamics with a public batch membership and delivery adapter."""

    def __init__(self, clock, *, tagged=False):
        super().__init__("tagged_track" if tagged else "combined_track", clock)
        self.tagged = tagged
        self.reliability = CLOCKS[clock]
        self.members = None
        self.messages = []

    def register(self, message):
        if type(message) is not Membership or self.members is not None:
            raise ValueError("invalid membership event")
        start = self.next_decision - BLOCK_US
        issued = tuple(range(start, self.next_decision, 20_000))
        if (
            len(message.candidates) != 4
            or any(len(pair) != 2 or pair[0] >= pair[1] for pair in message.candidates)
            or tuple(sorted(t for pair in message.candidates for t in pair)) != issued
            or len(self.pending) != 4
            or any(len(pending.features) != 2 for pending in self.pending.values())
        ):
            raise ValueError("membership requires eight distinct completed predictions")
        self.members = message.candidates

    def features_at(self, time):
        group, offset = divmod(time - EPOCH, PERIOD)
        return self.pending[group].features[offset // 20_000]

    def receive(self, message):
        expected = TaggedDelivery if self.tagged else Delivery
        if type(message) is not expected:
            raise TypeError("invalid feedback information contract")
        if self.members is None:
            raise ValueError("feedback requires completed public membership")
        public = message.public if self.tagged else message
        pair, slot = divmod(len(self.messages), 2)
        start = self.next_decision - BLOCK_US
        offset = public.time_us - start - 2000 * pair
        if offset not in ((141_000, 141_250) if slot == 0 else (142_000,)):
            raise ValueError("feedback outside its scheduled slot")
        if self.tagged and (
            message.origin_us not in self.members[pair]
            or (slot == 1 and message.origin_us == self.messages[-1].origin_us)
        ):
            raise ValueError("tag outside candidate pair or duplicate")
        self.advance(public.time_us)
        self.messages.append(message)
        if len(self.messages) < 8:
            return None

        scores = []
        for i, candidates in enumerate(self.members):
            first, second = self.messages[2 * i : 2 * i + 2]
            if self.tagged:
                prior = float(first.origin_us == candidates[0])
                first, second = first.public, second.public
            else:
                bit_zero = (first.time_us - start - 2000 * i) == 141_000
                prior = self.reliability if bit_zero else 1 - self.reliability
            features = tuple(self.features_at(time) for time in candidates)
            labels = first.label, second.label
            _, direction, q = assignment_update(self.weights, features, labels, prior, payload=True)
            if features[0] == features[1]:
                # Exact equivalent assignments are insensitive to order or q.
                q = prior
                direction = tuple(
                    (fmean(labels) - probability(dot(self.weights, features[0]))) * x
                    for x in features[0]
                )
            scores.append(PairScore(features, labels, q, direction))
        self.weights = tuple(
            RETENTION * w + STEP * fmean(scores_at_coordinate)
            for w, scores_at_coordinate in zip(
                self.weights, zip(*(score.direction for score in scores), strict=True), strict=True
            )
        )
        self.pending.clear()
        self.messages.clear()
        self.members = None
        return tuple(scores)


def dispatch(learner, event):
    if type(event) is InputSpike:
        learner.spike(event)
    elif type(event) is Decision:
        return learner.predict(event.time_us, event.draw)
    elif type(event) is Membership:
        learner.register(event)
    else:
        return learner.receive(event if learner.tagged else event.public)
    return None


def nll(logit, target):
    return softplus((1 - 2 * target) * logit)


def evaluate_fork(base, alternative_weights, events, *, continuing):
    marginal, oracle = deepcopy(base), deepcopy(base)
    oracle.weights = alternative_weights
    losses = []
    for event in events:
        if not continuing and type(event) in (TaggedDelivery, Membership):
            continue
        a, b = dispatch(marginal, event), dispatch(oracle, event)
        if type(event) is Decision:
            losses.append((nll(a[0], event.target), nll(b[0], event.target)))
            if len(losses) == max(HORIZONS):
                break
    return {
        str(h): {
            "anonymous": fmean(a for a, _ in losses[:h]),
            "oracle": fmean(b for _, b in losses[:h]),
            "gap": fmean(a - b for a, b in losses[:h]),
        }
        for h in HORIZONS
    }


def paired_fork(base, pre_weight, score, origin_zero, events):
    _, oracle_direction, _ = assignment_update(
        pre_weight, score.features, score.labels, float(origin_zero), payload=True
    )
    separation, _ = disagreement(score.features, score.labels, score.q)
    adjustment = (
        tuple(STEP * (a - b) / 4 for a, b in zip(oracle_direction, score.direction, strict=True))
        if separation
        else (0.0, 0.0, 0.0)
    )
    weights = tuple(w + d for w, d in zip(base.weights, adjustment, strict=True))
    return {
        "mixed": score.labels[0] != score.labels[1],
        "score_distance": sqrt(separation),
        "parameter_gap_sq": dot(adjustment, adjustment),
        "frozen": evaluate_fork(base, weights, events, continuing=False),
        "continued": evaluate_fork(base, weights, events, continuing=True),
    }


def origin_summary(rows):
    return {
        "pairs": len(rows),
        **{
            key: fmean(row[key] for row in rows)
            for key in ("accuracy", "entropy", "true_mass", "score_distance")
        },
    }


def run(seed, grouping, clock):
    events = tuple(fixture(seed, grouping, clock))
    tagged, anon = BatchLearner(clock, tagged=True), BatchLearner(clock)
    losses, origins, forks, tags = [], [], [], []
    hard, spikes = [0, 0], [0, 0]
    block = 0
    for i, event in enumerate(events):
        pre = anon.weights
        a, b = dispatch(tagged, event), dispatch(anon, event)
        if type(event) is Decision:
            losses.append(tuple(nll(row[0], event.target) for row in (a, b)))
            for j, (_, p, spike) in enumerate((a, b)):
                hard[j] += (p >= 0.5) != event.target
                spikes[j] += spike != event.target
        elif type(event) is Membership:
            members = event.candidates
        elif type(event) is TaggedDelivery:
            tags.append(event.origin_us)
            if b is None:
                continue
            for j, score in enumerate(b):
                q = score.q
                correct = tags[2 * j] == members[j][0]
                separation, _ = disagreement(score.features, score.labels, q)
                origins.append(
                    {
                        "mixed": score.labels[0] != score.labels[1],
                        "accuracy": (q >= 0.5) == correct,
                        "entropy": -sum(p * log2(p) for p in (q, 1 - q) if p > 0),
                        "true_mass": q if correct else 1 - q,
                        "score_distance": sqrt(separation),
                    }
                )
            if block in FORK_BLOCKS:
                j = (block // 8) % 4
                forks.append(
                    dict(
                        block=block,
                        **paired_fork(
                            anon, pre, b[j], tags[2 * j] == members[j][0], events[i + 1 :]
                        ),
                    )
                )
            tags.clear()
            block += 1
            if grouping == "identical" or clock == "structured":
                assert all(
                    isclose(x, y, rel_tol=0, abs_tol=1e-12)
                    for x, y in zip(tagged.weights, anon.weights, strict=True)
                )
    switches = (256, 512, 768)
    return {
        "seed": seed,
        "grouping": grouping,
        "clock": clock,
        "loss": tuple(fmean(v) for v in zip(*losses, strict=True)),
        "tagged_losses": [a for a, _ in losses],
        "hard": hard,
        "spikes": spikes,
        "switch_first": [
            fmean(losses[s + j][i] for s in switches for j in range(32)) for i in range(2)
        ],
        "switch_next": [
            fmean(losses[s + j][i] for s in switches for j in range(32, 64)) for i in range(2)
        ],
        "origins": {
            name: origin_summary(rows)
            for name, rows in (
                ("all", origins),
                ("mixed", [r for r in origins if r["mixed"]]),
                ("equal", [r for r in origins if not r["mixed"]]),
            )
            if rows
        },
        "forks": forks,
    }


def interval(values):
    mean = fmean(values)
    half_width = 1.96 * stdev(values) / sqrt(len(values))
    return (mean, mean - half_width, mean + half_width)


def summarize(rows):
    by_key = {(r["seed"], r["grouping"], r["clock"]): r for r in rows}
    cells = {}
    for grouping in PAIRS:
        for clock in CLOCKS:
            cases = [by_key[seed, grouping, clock] for seed in DEVELOPMENT]
            gaps = [r["loss"][1] - r["loss"][0] for r in cases]
            cells[f"{grouping}/{clock}"] = {
                "gaps": gaps,
                "interval": interval(gaps),
                "mixed_forks": sum(f["mixed"] for r in cases for f in r["forks"]),
                "forks": {
                    subset: {
                        mode: {
                            str(h): {
                                "signed": fmean(vals),
                                "absolute": fmean(map(abs, vals)),
                            }
                            for h in HORIZONS
                            if (
                                vals := [
                                    f[mode][str(h)]["gap"]
                                    for r in cases
                                    for f in r["forks"]
                                    if f["mixed"] or subset == "all"
                                ]
                            )
                        }
                        for mode in ("frozen", "continued")
                    }
                    for subset in ("all", "mixed")
                },
            }
    interaction, continuation, jointly_mixed = [], [], []
    for i, seed in enumerate(DEVELOPMENT):
        interaction.append(
            cells["far/random"]["gaps"][i]
            - cells["far/structured"]["gaps"][i]
            - cells["near/random"]["gaps"][i]
            + cells["near/structured"]["gaps"][i]
        )
        far = by_key[seed, "far", "random"]["forks"]
        near = by_key[seed, "near", "random"]["forks"]
        subset = [f["continued"]["32"]["gap"] for f in far if f["mixed"]]
        continuation.append(fmean(subset) if subset else None)
        differences = [
            a["continued"]["32"]["gap"] - b["continued"]["32"]["gap"]
            for a, b in zip(far, near, strict=True)
            if a["mixed"] and b["mixed"]
        ]
        jointly_mixed.append(
            {"count": len(differences), "mean": fmean(differences) if differences else None}
        )
    return {
        "cells": cells,
        "interaction": interaction,
        "interaction_interval": interval(interaction),
        "far_random_mixed_continuation": continuation,
        "jointly_mixed_random": jointly_mixed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    rows = []
    for seed in DEVELOPMENT:
        reference = None
        for grouping in PAIRS:
            for clock in CLOCKS:
                row = run(seed, grouping, clock)
                tagged = row.pop("tagged_losses")
                if reference is None:
                    reference = tagged
                assert all(
                    isclose(a, b, rel_tol=0, abs_tol=1e-12)
                    for a, b in zip(reference, tagged, strict=True)
                )
                rows.append(row)
                if not args.summary:
                    print(json.dumps(row, sort_keys=True))
    if args.summary:
        print(json.dumps(summarize(rows), sort_keys=True))


if __name__ == "__main__":
    main()
