"""Development-only event replay for the feedback provenance intervention."""

import argparse
import json
from dataclasses import dataclass
from math import exp, log1p, log2
from random import Random
from statistics import fmean
from time import process_time_ns

from contextsurvival_snn.data.events import (
    LONG_PATTERN_US,
    SHORT_PATTERN_US,
    SpikeEvent,
    SpikeKind,
    validate_time_us,
)

DEVELOPMENT = tuple(range(27001, 27009))
BLOCK_US = 100_000
BLOCKS = 512
METHODS = ("frozen", "recency", "equal", "timing", "tagged")
SCHEDULES = ("structured", "randomized")


@dataclass(frozen=True, slots=True)
class Delivery:
    time_us: int
    label: int


@dataclass(frozen=True, slots=True)
class TaggedDelivery:
    public: Delivery
    origin_us: int


@dataclass(frozen=True, slots=True)
class Block:
    """Evaluator-only record. Learners receive one projected event at a time."""

    inputs: tuple[tuple[SpikeEvent, SpikeEvent], ...]
    labels: tuple[int, int]
    deliveries: tuple[Delivery, Delivery]
    first_origin: int
    draws: tuple[float, float]


def stream(seed, schedule):
    if type(seed) is not int or seed not in DEVELOPMENT or schedule not in SCHEDULES:
        raise ValueError("P0 only accepts the frozen development seeds and schedules")
    yield from _stream(seed, schedule)


def _stream(seed, schedule):
    inputs, flips, timing, permutation, output = (Random(10 * seed + k) for k in range(5))
    for block in range(BLOCKS):
        start = block * BLOCK_US
        features = (inputs.randrange(2), inputs.randrange(2))
        spikes = tuple(
            (
                SpikeEvent(start + offset - gap, SpikeKind.PRE),
                SpikeEvent(start + offset, SpikeKind.PRE),
            )
            for offset, gap in zip(
                (10_000, 40_000),
                (SHORT_PATTERN_US if bit else LONG_PATTERN_US for bit in features),
                strict=True,
            )
        )
        reverse = (block // 128) % 2
        labels = tuple(bit ^ reverse ^ (flips.random() < 0.10) for bit in features)
        timing_bit = timing.randrange(2)
        random_origin = permutation.randrange(2)
        origin = timing_bit if schedule == "structured" else random_origin
        yield Block(
            spikes,
            labels,
            (
                Delivery(start + 60_000 + 1000 * timing_bit, labels[origin]),
                Delivery(start + 80_000, labels[1 - origin]),
            ),
            origin,
            (output.random(), output.random()),
        )


def sigmoid(logit):
    return 1 / (1 + exp(-logit))


class Neuron:
    def __init__(self, method, schedule):
        self.method = method
        self.structured = schedule == "structured"
        self.weight = 0.0
        self.features = []
        self.first_origin = None

    def predict(self, spikes, draw):
        first, last = spikes
        if first.kind is not SpikeKind.PRE or last.kind is not SpikeKind.PRE:
            raise ValueError("prediction requires presynaptic input")
        gap = last.time_us - first.time_us
        if gap not in (SHORT_PATTERN_US, LONG_PATTERN_US):
            raise ValueError("invalid input interval")
        if last.time_us % BLOCK_US == 10_000:
            self.features.clear()
            self.first_origin = None
        feature = 1 if gap == SHORT_PATTERN_US else -1
        self.features.append((last.time_us, feature))
        logit = self.weight * feature
        probability = sigmoid(logit)
        return logit, probability, int(draw < probability)

    def learn(self, message):
        if self.method == "tagged" and type(message) is TaggedDelivery:
            delivery = message.public
            origin = next(i for i, (t, _) in enumerate(self.features) if t == message.origin_us)
        elif self.method != "tagged" and type(message) is Delivery:
            delivery = message
            origin = None
        else:
            raise TypeError("message violates the learner's information contract")
        validate_time_us(delivery.time_us)
        if len(self.features) != 2 or any(t >= delivery.time_us for t, _ in self.features):
            raise ValueError("delivery must follow both predictions")
        if self.method == "frozen":
            return None
        if self.method == "recency":
            origin = 1
        if self.method == "timing" and self.structured:
            offset = delivery.time_us % BLOCK_US
            if offset in (60_000, 61_000):
                self.first_origin = (offset - 60_000) // 1000
                origin = self.first_origin
            elif offset == 80_000 and self.first_origin is not None:
                origin = 1 - self.first_origin
            else:
                raise ValueError("structured delivery has invalid timing")
        weights = (0.5, 0.5) if origin is None else (1 - origin, origin)
        self.weight += 0.15 * sum(
            q * (delivery.label - sigmoid(self.weight * x)) * x
            for q, (_, x) in zip(weights, self.features, strict=True)
        )
        return weights

    def state_scalars(self):
        # Method and schedule are fixed configuration, not evolving state.
        return 1 + 2 * len(self.features) + int(self.first_origin is not None)


def run(seed, schedule, method, *, timed=False):
    neuron = Neuron(method, schedule)
    losses, correct, entropy, same_correct, same_entropy = [], [], [], [], []
    hard_errors = spike_errors = changed = updates = nonzero_updates = peak_state = 0
    predict_ns = delivery_ns = 0
    for block in stream(seed, schedule):
        same_feature = all(
            pair[1].time_us - pair[0].time_us
            == block.inputs[0][1].time_us - block.inputs[0][0].time_us
            for pair in block.inputs
        )
        for spikes, target, draw in zip(block.inputs, block.labels, block.draws, strict=True):
            before = process_time_ns() if timed else 0
            logit, p, spike = neuron.predict(spikes, draw)
            predict_ns += process_time_ns() - before if timed else 0
            losses.append(log1p(exp((1 - 2 * target) * logit)))
            hard_errors += (p >= 0.5) != target
            spike_errors += spike != target
            changed += p != 0.5
            peak_state = max(peak_state, neuron.state_scalars())
        for slot, public in enumerate(block.deliveries):
            true_origin = block.first_origin ^ slot
            message = (
                TaggedDelivery(public, block.inputs[true_origin][1].time_us)
                if method == "tagged"
                else public
            )
            weight = neuron.weight
            before = process_time_ns() if timed else 0
            q = neuron.learn(message)
            delivery_ns += process_time_ns() - before if timed else 0
            peak_state = max(peak_state, neuron.state_scalars())
            if q is None:
                continue
            updates += 1
            nonzero_updates += neuron.weight != weight
            correct.append(int(q[1] > q[0]) == true_origin)
            entropy.append(-sum(value * log2(value) for value in q if value))
            if same_feature:
                same_correct.append(correct[-1])
                same_entropy.append(entropy[-1])
    switches = (256, 512, 768)
    row = {
        "seed": seed,
        "schedule": schedule,
        "method": method,
        "log_loss": fmean(losses),
        "hard_errors": hard_errors,
        "spike_errors": spike_errors,
        "excess_vs_frozen": sum(loss - log1p(1) for loss in losses),
        "switch_first_32": fmean(loss for s in switches for loss in losses[s : s + 32]),
        "switch_next_32": fmean(loss for s in switches for loss in losses[s + 32 : s + 64]),
        "final_weight": neuron.weight,
        "changed_predictions": changed,
        "updates": updates,
        "nonzero_updates": nonzero_updates,
        "peak_state_scalars": peak_state,
    }
    if correct:
        row.update(
            accuracy=fmean(correct),
            ambiguity=fmean(value > 0 for value in entropy),
            entropy=fmean(entropy),
            same_count=len(same_correct),
            same_accuracy=fmean(same_correct) if same_correct else None,
            same_ambiguity=fmean(value > 0 for value in same_entropy) if same_entropy else None,
        )
    if timed:
        row.update(
            predict_cpu_us=predict_ns / (1000 * len(losses)),
            delivery_cpu_us=delivery_ns / (1000 * len(losses)),
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timed", action="store_true")
    args = parser.parse_args()
    for seed in DEVELOPMENT:
        for schedule in SCHEDULES:
            for method in METHODS:
                print(json.dumps(run(seed, schedule, method, timed=args.timed), sort_keys=True))


if __name__ == "__main__":
    main()
