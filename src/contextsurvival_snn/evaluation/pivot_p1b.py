"""Development-only chronological replay with overlapping delayed supervision."""

import argparse
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import exp, log, log1p, log2
from random import Random
from statistics import fmean
from time import process_time_ns

from contextsurvival_snn.data.events import validate_time_us
from contextsurvival_snn.evaluation.pivot_p0 import Delivery, TaggedDelivery
from contextsurvival_snn.evaluation.pivot_p1a import softplus

DEVELOPMENT = tuple(range(27401, 27409))
SCHEDULES = ("structured", "randomized", "partial")
REGIMES = ("nonmirrored", "mirrored")
METHODS = (
    "frozen",
    "tagged",
    "clock",
    "equal",
    "bag",
    "combined",
    "tagged_track",
    "combined_track",
)
EPOCH = 12_000
PERIOD = 40_000
TAU = 8_000
GROUPS = 512


@dataclass(frozen=True, slots=True)
class InputSpike:
    time_us: int
    channel: int


@dataclass(frozen=True, slots=True)
class Decision:
    time_us: int
    target: int
    draw: float


@dataclass(frozen=True, slots=True)
class Replay:
    events: tuple
    switches: tuple[int, ...]


def teacher_weights(regime, phase):
    sign = (-1) ** phase
    return (0.65, 4 * sign, -1.2) if regime == "nonmirrored" else (0, 4 * sign, -4 * sign)


def probability(logit):
    return exp(-softplus(-logit))


def feature(ages):
    return (1.0, *(exp(-age / TAU) for age in ages))


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def fixture(seed, regime, schedule):
    if type(seed) is not int or seed not in DEVELOPMENT:
        raise ValueError("P1B accepts only development seeds")
    if regime not in REGIMES or schedule not in SCHEDULES:
        raise ValueError("unknown P1B regime or schedule")
    return _fixture(seed, regime, schedule)


def _fixture(seed, regime, schedule):
    inputs, targets, timing, assignment, outputs, switches_rng = (
        Random(10 * seed + k) for k in range(6)
    )
    switches = tuple(
        EPOCH + PERIOD * (group + switches_rng.randint(-8, 8)) + offset
        for group, offset in ((128, 10_000), (256, 30_000), (384, 10_000))
    )
    events = []
    for group in range(GROUPS):
        start = EPOCH + group * PERIOD
        first_ages, second_ages = (
            (inputs.choice((2_000, 6_000, 10_000)), inputs.choice((3_000, 7_000, 11_000)))
            for _ in range(2)
        )
        if regime == "mirrored":
            second_ages = first_ages[::-1]
        decisions = []
        for offset, ages in zip((0, 20_000), (first_ages, second_ages), strict=True):
            time = start + offset
            weights = teacher_weights(regime, bisect_right(switches, time))
            target = int(targets.random() < probability(dot(weights, feature(ages))))
            decision = Decision(time, target, outputs.random())
            decisions.append(decision)
            events.extend(InputSpike(time - age, channel) for channel, age in enumerate(ages))
            events.append(decision)
        bit = timing.randrange(2)
        draw = assignment.random()
        if schedule == "structured":
            first = bit
        elif schedule == "randomized":
            first = int(draw >= 0.5)
        else:
            first = bit if draw < 0.75 else 1 - bit
        for offset, origin in ((85_000 + 1000 * bit, first), (95_000, 1 - first)):
            decision = decisions[origin]
            events.append(
                TaggedDelivery(Delivery(start + offset, decision.target), decision.time_us)
            )

    def event_key(event):
        if type(event) is TaggedDelivery:
            return event.public.time_us, 3
        return event.time_us, event.channel if type(event) is InputSpike else 2

    return Replay(tuple(sorted(events, key=event_key)), switches)


def assignment_update(weight, features, labels, prior, *, payload):
    """Per-example NLL (or fixed-credit surrogate), score and posterior for first origin 0."""
    logits = tuple(dot(weight, x) for x in features)
    probs = tuple(probability(logit) for logit in logits)
    assignments = (labels, labels[::-1])
    losses = tuple(
        sum(softplus((1 - 2 * y) * z) for y, z in zip(ys, logits, strict=True))
        for ys in assignments
    )
    posterior = prior
    loss = dot((prior, 1 - prior), losses)
    if payload and 0 < prior < 1 and labels[0] != labels[1]:
        terms = (log(prior) - losses[0], log1p(-prior) - losses[1])
        peak = max(terms)
        log_mass = peak + log1p(exp(min(terms) - peak))
        posterior = exp(terms[0] - log_mass)
        loss = -log_mass
    expected_first = posterior * labels[0] + (1 - posterior) * labels[1]
    expected_second = posterior * labels[1] + (1 - posterior) * labels[0]
    direction = tuple(
        ((expected_first - probs[0]) * a + (expected_second - probs[1]) * b) / 2
        for a, b in zip(*features, strict=True)
    )
    return loss / 2, direction, posterior


@dataclass(slots=True)
class Pending:
    features: list
    first: Delivery | TaggedDelivery | None = None


class Learner:
    def __init__(self, method, schedule):
        self.method = method
        self.schedule = schedule
        self.weights = (0.0, 0.0, 0.0)
        self.pending = {}
        self.traces = [0.0, 0.0]
        self.clock = None
        self.next_decision = EPOCH

    def advance(self, time):
        validate_time_us(time)
        if self.clock is not None:
            if time < self.clock:
                raise ValueError("event time moved backward")
            decay = exp(-(time - self.clock) / TAU)
            self.traces = [value * decay for value in self.traces]
        self.clock = time

    def spike(self, event):
        if type(event) is not InputSpike or event.channel not in (0, 1):
            raise TypeError("invalid spike payload")
        if not self.next_decision - 12_000 <= event.time_us < self.next_decision:
            raise ValueError("spike outside the open window")
        self.advance(event.time_us)
        self.traces[event.channel] += 1

    def predict(self, time, draw):
        if time != self.next_decision or time >= EPOCH + GROUPS * PERIOD:
            raise ValueError("prediction outside the next decision slot")
        self.advance(time)
        group = (time - EPOCH) // PERIOD
        x = (1.0, *self.traces)
        self.pending.setdefault(group, Pending([])).features.append(x)
        self.traces = [0.0, 0.0]
        self.next_decision += 20_000
        logit = dot(self.weights, x)
        p = probability(logit)
        return logit, p, int(draw < p)

    def learn(self, message):
        tagged = self.method in ("tagged", "tagged_track")
        if tagged and type(message) is TaggedDelivery:
            public = message.public
        elif not tagged and type(message) is Delivery:
            public = message
        else:
            raise TypeError("invalid teaching contract")
        group, offset = divmod(public.time_us - EPOCH - 80_000, PERIOD)
        pending = self.pending.get(group)
        if pending is None or len(pending.features) != 2 or public.label not in (0, 1):
            raise ValueError("teaching requires both predictions")
        if self.next_decision < min(public.time_us, EPOCH + GROUPS * PERIOD):
            raise ValueError("teaching cannot skip a preceding prediction")
        if tagged and message.origin_us - EPOCH - group * PERIOD not in (0, 20_000):
            raise ValueError("origin outside teaching group")
        if pending.first is None:
            if offset not in (5_000, 6_000):
                raise ValueError("invalid first delivery")
            self.advance(public.time_us)
            pending.first = message
            return None
        if offset != 15_000:
            raise ValueError("invalid second delivery")
        first = pending.first
        if tagged and first.origin_us == message.origin_us:
            raise ValueError("duplicate origin")
        self.advance(public.time_us)
        del self.pending[group]
        if self.method == "frozen":
            return ()
        if tagged:
            prior = float((first.origin_us - EPOCH) % PERIOD == 0)
            first = first.public
        elif self.method in ("clock", "combined", "combined_track"):
            reliability = {"structured": 1.0, "randomized": 0.5, "partial": 0.75}[self.schedule]
            prior = reliability if (first.time_us - EPOCH) % PERIOD == 5_000 else 1 - reliability
        else:
            prior = 0.5
        _, direction, posterior = assignment_update(
            self.weights,
            pending.features,
            (first.label, public.label),
            prior,
            payload=self.method in ("bag", "combined", "combined_track"),
        )
        retention = 0.985 if self.method.endswith("_track") else 1.0
        self.weights = tuple(
            retention * w + 0.6 * step for w, step in zip(self.weights, direction, strict=True)
        )
        return (posterior,)

    def state_scalars(self):
        # Constant intercept omitted from the logical feature count.
        return 7 + sum(
            1
            + 2 * len(pending.features)
            + (0 if pending.first is None else 3 if type(pending.first) is TaggedDelivery else 2)
            for pending in self.pending.values()
        )


def summarize(records):
    losses, posterior_rows = zip(*records, strict=True)
    origins = [row for row in posterior_rows if row]
    result = {"groups": len(records), "log_loss": fmean(losses)}
    if origins:
        for i, name in enumerate(("accuracy", "true_mass", "entropy")):
            result[name] = fmean(row[i] for row in origins)
    return result


def run(seed, regime, schedule, method, *, timed=False):
    replay = fixture(seed, regime, schedule)
    neuron = Learner(method, schedule)
    losses, predictions = [], defaultdict(list)
    strata = defaultdict(list)
    outstanding, older_losses, trajectory = [], [], [(0, neuron.weights)]
    peak_state = hard_errors = spike_errors = updates = stale_labels = 0
    durations, counts = defaultdict(int), defaultdict(int)
    first_labels = {}
    for event in replay.events:
        if type(event) is InputSpike:
            before = process_time_ns() if timed else 0
            neuron.spike(event)
            metric = "spike"
        elif type(event) is Decision:
            group = (event.time_us - EPOCH) // PERIOD
            older = any(g < group for g in neuron.pending)
            outstanding.append(sum(len(p.features) for p in neuron.pending.values()))
            before = process_time_ns() if timed else 0
            prediction = neuron.predict(event.time_us, event.draw)
            elapsed = process_time_ns() - before if timed else 0
            logit, p, spike = prediction
            loss = softplus((1 - 2 * event.target) * logit)
            losses.append((event.time_us, loss))
            predictions[group].append(loss)
            if older:
                older_losses.append(loss)
            hard_errors += (p >= 0.5) != event.target
            spike_errors += spike != event.target
            metric = "prediction"
        else:
            public = event.public
            group = (public.time_us - EPOCH - 80_000) // PERIOD
            message = event if method in ("tagged", "tagged_track") else public
            before = process_time_ns() if timed else 0
            result = neuron.learn(message)
            elapsed = process_time_ns() - before if timed else 0
            metric = "first_delivery" if result is None else "update"
            if result is None:
                first_labels[group] = (public.label, event.origin_us)
            else:
                label, origin = first_labels.pop(group)
                start = EPOCH + group * PERIOD
                initial_phase = bisect_right(replay.switches, start)
                final_phase = bisect_right(replay.switches, public.time_us)
                within = bisect_right(replay.switches, start + 20_000) > initial_phase
                crossing = initial_phase != final_phase
                stale_labels += sum(
                    bisect_right(replay.switches, start + offset) != final_phase
                    for offset in (0, 20_000)
                )
                updates += 1
                if updates % 16 == 0 or crossing:
                    trajectory.append((updates, neuron.weights))
                posterior_row = ()
                if result:
                    q = result[0]
                    true_zero = origin == start
                    posterior_row = (
                        (q >= 0.5) == true_zero,
                        q if true_zero else 1 - q,
                        -sum(p * log2(p) for p in (q, 1 - q) if p > 0),
                    )
                label_key = "same_labels" if label == public.label else "different_labels"
                crossing_key = "crossing" if crossing else "noncrossing"
                row = (fmean(predictions.pop(group)), posterior_row)
                for key in ("all", label_key, crossing_key, f"{crossing_key}_{label_key}"):
                    strata[key].append(row)
                if crossing:
                    strata["within_pair" if within else "after_pair"].append(row)
        if timed:
            durations[metric] += process_time_ns() - before if metric == "spike" else elapsed
            counts[metric] += 1
        peak_state = max(peak_state, neuron.state_scalars())
    first_windows, next_windows = [], []
    for switch in replay.switches:
        following = [loss for t, loss in losses if t > switch][:64]
        first_windows.extend(following[:32])
        next_windows.extend(following[32:])
    row = {
        "seed": seed,
        "regime": regime,
        "schedule": schedule,
        "method": method,
        "log_loss": fmean(loss for _, loss in losses),
        "hard_errors": hard_errors,
        "spike_errors": spike_errors,
        "switch_first_32": fmean(first_windows),
        "switch_next_32": fmean(next_windows),
        "older_outstanding_count": len(older_losses),
        "older_outstanding_loss": fmean(older_losses),
        "peak_outstanding": max(outstanding) + 1,
        "mean_outstanding_before": fmean(outstanding),
        "peak_state_scalars": peak_state,
        "stale_labels": stale_labels,
        "trajectory": trajectory,
        "switches_us": replay.switches,
        "strata": {key: summarize(rows) for key, rows in sorted(strata.items())},
    }
    if timed:
        row["cpu_us"] = {key: durations[key] / (1000 * counts[key]) for key in durations}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timed", action="store_true")
    args = parser.parse_args()
    for seed in DEVELOPMENT:
        for regime in REGIMES:
            for schedule in SCHEDULES:
                for method in METHODS:
                    print(
                        json.dumps(
                            run(seed, regime, schedule, method, timed=args.timed), sort_keys=True
                        )
                    )


if __name__ == "__main__":
    main()
