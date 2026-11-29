"""Matched block-end comparison for delayed feedback provenance."""

import argparse
import json
from math import copysign, exp, log1p
from statistics import fmean
from time import process_time_ns

from contextsurvival_snn.data.events import validate_time_us
from contextsurvival_snn.evaluation.pivot_p0 import (
    BLOCK_US,
    DEVELOPMENT,
    SCHEDULES,
    Delivery,
    Neuron,
    TaggedDelivery,
    sigmoid,
    stream,
)

METHODS = ("tagged", "timing", "bag", "equal", "recency", "frozen")
STRATA = ("same_equal", "same_different", "opposite_equal", "opposite_different")
STEP = 0.30


def softplus(value):
    return max(value, 0.0) + log1p(exp(-abs(value)))


def assignment_score(xs, labels, probabilities):
    """Derivative of the summed assigned Bernoulli log likelihood."""
    return sum(x * (y - p) for x, y, p in zip(xs, labels, probabilities, strict=True))


def equal_credit_direction(xs, label, probabilities):
    return assignment_score(xs, (label, label), probabilities) / 2


def bag_loss_gradient(weight, xs, labels):
    """Return per-example count NLL, its derivative, and the MAP first origin."""
    logits = tuple(weight * x for x in xs)
    probabilities = tuple(exp(-softplus(-logit)) for logit in logits)
    assignments = (labels,) if labels[0] == labels[1] else (labels, labels[::-1])
    log_probs = [
        -sum(softplus((1 - 2 * y) * logit) for y, logit in zip(assignment, logits, strict=True))
        for assignment in assignments
    ]
    peak = max(log_probs)
    relative = [exp(value - peak) for value in log_probs]
    norm = sum(relative)
    gradient = -sum(
        mass * assignment_score(xs, assignment, probabilities)
        for mass, assignment in zip(relative, assignments, strict=True)
    ) / (2 * norm)
    return -(peak + log1p(norm - 1)) / 2, gradient, log_probs.index(peak)


class BlockNeuron(Neuron):
    def __init__(self, method, schedule):
        super().__init__(method, schedule)
        self.first_message = None

    def predict(self, spikes, draw):
        expected = (10_000, 40_000)
        if len(self.features) == 2 or spikes[-1].time_us % BLOCK_US != expected[len(self.features)]:
            raise ValueError("prediction outside the next open decision slot")
        if self.features and spikes[-1].time_us // BLOCK_US != self.features[0][0] // BLOCK_US:
            raise ValueError("predictions must share a block")
        return super().predict(spikes, draw)

    def learn(self, message):
        if self.method == "tagged" and type(message) is TaggedDelivery:
            public = message.public
            origin_times = tuple(t for t, _ in self.features)
            if message.origin_us not in origin_times:
                raise ValueError("tag must refer to a buffered origin")
        elif self.method != "tagged" and type(message) is Delivery:
            public = message
        else:
            raise TypeError("message violates the learner's information contract")
        validate_time_us(public.time_us)
        offset = public.time_us % BLOCK_US
        if (
            len(self.features) != 2
            or public.time_us // BLOCK_US != self.features[1][0] // BLOCK_US
            or public.time_us <= self.features[1][0]
            or offset not in ((60_000, 61_000) if self.first_message is None else (80_000,))
            or public.label not in (0, 1)
        ):
            raise ValueError("delivery outside the next open teaching slot")
        if self.first_message is None:
            self.first_message = message
            return None

        first = self.first_message
        if self.method == "tagged":
            if first.origin_us == message.origin_us:
                raise ValueError("tagged deliveries must cover both predictions")
            labels = (first.public.label, public.label)
            first_origin = origin_times.index(first.origin_us)
        else:
            labels = (first.label, public.label)
            first_origin = (first.time_us % BLOCK_US - 60_000) // 1000

        xs = tuple(x for _, x in self.features)
        direction, guesses = self.block_credit(xs, labels, first_origin)
        self.weight += STEP * direction
        self.first_message = None
        self.features.clear()
        return guesses

    def block_credit(self, xs, labels, first_origin):
        if self.method == "frozen":
            return 0.0, ()
        if self.method == "bag":
            _, derivative, first = bag_loss_gradient(self.weight, xs, labels)
            return -derivative, (first, 1 - first)
        probabilities = tuple(sigmoid(self.weight * x) for x in xs)
        if self.method == "tagged" or (self.method == "timing" and self.structured):
            assigned = labels if first_origin == 0 else labels[::-1]
            return assignment_score(xs, assigned, probabilities) / 2, (
                first_origin,
                1 - first_origin,
            )
        if self.method == "recency":
            return (fmean(labels) - probabilities[1]) * xs[1], (1, 1)
        return fmean(equal_credit_direction(xs, label, probabilities) for label in labels), (0, 0)

    def state_scalars(self):
        if self.first_message is None:
            return super().state_scalars()
        return super().state_scalars() + (3 if self.method == "tagged" else 2)


def summarize_blocks(records):
    if not records:
        return {"blocks": 0}
    losses, changes, directions, guesses = zip(*records, strict=True)
    accuracy = [correct for block in guesses for correct in block]
    return {
        "blocks": len(records),
        "log_loss": fmean(losses),
        "mean_abs_step": fmean(abs(delta) for delta in changes),
        "nonzero_rate": fmean(delta != 0 for delta in changes),
        "mean_direction": fmean(directions),
        "origin_accuracy": fmean(accuracy) if accuracy else None,
    }


def run(seed, schedule, method, *, timed=False):
    neuron = BlockNeuron(method, schedule)
    records = {stratum: [] for stratum in STRATA}
    losses = []
    hard_errors = spike_errors = peak_state = 0
    predict_ns = buffer_ns = update_ns = 0
    for index, block in enumerate(stream(seed, schedule)):
        pair_losses = []
        for spikes, target, draw in zip(block.inputs, block.labels, block.draws, strict=True):
            before = process_time_ns() if timed else 0
            logit, p, spike = neuron.predict(spikes, draw)
            predict_ns += process_time_ns() - before if timed else 0
            pair_losses.append(softplus((1 - 2 * target) * logit))
            hard_errors += (p >= 0.5) != target
            spike_errors += spike != target
        losses.extend(pair_losses)
        same = neuron.features[0][1] == neuron.features[1][1]
        stratum = ("same" if same else "opposite") + (
            "_equal" if block.labels[0] == block.labels[1] else "_different"
        )
        weight = neuron.weight
        for slot, public in enumerate(block.deliveries):
            true_origin = block.first_origin ^ slot
            message = (
                TaggedDelivery(public, block.inputs[true_origin][1].time_us)
                if method == "tagged"
                else public
            )
            before = process_time_ns() if timed else 0
            guesses = neuron.learn(message)
            if timed:
                elapsed = process_time_ns() - before
                if slot == 0:
                    buffer_ns += elapsed
                else:
                    update_ns += elapsed
            peak_state = max(peak_state, neuron.state_scalars())
        delta = neuron.weight - weight
        rule_sign = (-1) ** (index // 128)
        direction = int(copysign(1, delta)) * rule_sign if delta else 0
        correct = tuple(
            origin == (block.first_origin ^ slot) for slot, origin in enumerate(guesses)
        )
        records[stratum].append((fmean(pair_losses), delta, direction, correct))

    switches = (256, 512, 768)
    row = {
        "seed": seed,
        "schedule": schedule,
        "method": method,
        "log_loss": fmean(losses),
        "hard_errors": hard_errors,
        "spike_errors": spike_errors,
        "switch_first_32": fmean(loss for s in switches for loss in losses[s : s + 32]),
        "switch_next_32": fmean(loss for s in switches for loss in losses[s + 32 : s + 64]),
        "peak_state_scalars": peak_state,
        "strata": {key: summarize_blocks(rows) for key, rows in records.items()},
    }
    for marginal in ("same", "opposite", "equal", "different", "all"):
        selected = [
            row
            for key, rows in records.items()
            if marginal in (*key.split("_"), "all")
            for row in rows
        ]
        row["strata"][marginal] = summarize_blocks(selected)
    if timed:
        row.update(
            predict_cpu_us=predict_ns / (1000 * len(losses)),
            buffer_cpu_us=buffer_ns / (500 * len(losses)),
            update_cpu_us=update_ns / (500 * len(losses)),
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
