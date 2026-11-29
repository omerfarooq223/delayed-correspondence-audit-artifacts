"""Deterministic offline fixtures of a continuous stream, with disjoint public/private outputs.

No neuron model, eligibility score, detector, parameter update, or performance metric.
"""

import math
from dataclasses import dataclass

import numpy as np

from contextsurvival_snn.evaluation.annotations import (
    Condition,
    EvaluationMetadata,
    FeedbackOrigin,
    HiddenBurst,
    Intervention,
)

from .events import (
    LONG_PATTERN_US,
    MIN_ONSET_GAP_US,
    RESPONSE_LATENCY_US,
    SHORT_PATTERN_US,
    WINDOW_US,
    FeedbackEvent,
    ObservableStream,
    SpikeEvent,
    SpikeKind,
    event_key,
)
from .seeds import SeedPartition, validate_seed

FEEDBACK_PERIOD_US = 100_000
FEEDBACK_DELAYS_US = (50_000, 500_000, 1_500_000)
SILENCE_DURATION_US = 1_000_000
NOMINAL_EXP_MEAN_US = 20_000
RATE_EXP_MEANS_US = {Condition.RATE_INCREASE: 5_000, Condition.RATE_DECREASE: 140_000}


@dataclass(frozen=True, slots=True)
class StreamConfig:
    warmup_observations: int = 512
    scored_observations: int = 1024

    def __post_init__(self) -> None:
        for count in (self.warmup_observations, self.scored_observations):
            if type(count) is not int or count < 1:
                raise ValueError("observation counts must be positive integers")


@dataclass(frozen=True, slots=True)
class GeneratedStream:
    """An offline fixture container, NOT an acceptable observer input."""

    observable: ObservableStream
    evaluation: EvaluationMetadata


def _gap_us(unit_exponential: float, mean_us: int) -> int:
    # Ceiling of the positive continuous exponential draw: never schedule early.
    return MIN_ONSET_GAP_US + math.ceil(unit_exponential * mean_us)


def _between_bursts_time(requested_us: int, schedule: list[tuple[int, int, int, int]]) -> int:
    """An intervention at any occupied timestamp moves 1 us past that window."""
    for onset, _, close, _ in schedule:
        if onset <= requested_us <= close:
            return close + 1
    return requested_us


def _feedback_schedule(
    sensory_end_us: int, phase: int
) -> tuple[tuple[FeedbackEvent, ...], tuple[FeedbackOrigin, ...]]:
    origins = tuple(
        sorted(
            (
                FeedbackOrigin(
                    index,
                    origin,
                    origin + FEEDBACK_DELAYS_US[(index + phase) % len(FEEDBACK_DELAYS_US)],
                )
                for index, origin in enumerate(
                    range(FEEDBACK_PERIOD_US, sensory_end_us + 1, FEEDBACK_PERIOD_US)
                )
            ),
            key=lambda item: (item.arrival_us, item.emission_index),
        )
    )
    return tuple(FeedbackEvent(item.arrival_us) for item in origins), origins


def generate_stream(
    seed: int,
    condition: Condition,
    *,
    partition: SeedPartition = SeedPartition.DEVELOPMENT,
    config: StreamConfig | None = None,
) -> GeneratedStream:
    """Generate a fixture without touching global RNGs; held-out generation is disabled.

    PCG64 SeedSequence children: onset gaps, patterns, response uniforms,
    intervention offset, feedback phase, initial orientation, silence restart gap.
    These paths/indices are fixed across conditions. Full records are deliberately
    evaluator-side O(T) fixtures, not a bounded-memory online learner.
    """
    validate_seed(seed, partition)  # Must run before initializing or drawing any RNG.
    if type(condition) is not Condition:
        raise ValueError("select an explicit Condition")
    config = StreamConfig() if config is None else config
    if type(config) is not StreamConfig:
        raise TypeError("config must be a StreamConfig")
    rngs = [
        np.random.Generator(np.random.PCG64(child))
        for child in np.random.SeedSequence(seed).spawn(7)
    ]
    (
        onset_rng,
        pattern_rng,
        response_rng,
        intervention_rng,
        feedback_rng,
        orientation_rng,
        resume_rng,
    ) = rngs
    count = config.warmup_observations + config.scored_observations
    gaps = onset_rng.exponential(1.0, size=count)
    patterns = pattern_rng.choice((-1, 1), size=count)
    responses = response_rng.random(size=count)
    offset_us = int(intervention_rng.integers(8_000_000, 12_000_001))
    phase = int(feedback_rng.integers(0, len(FEEDBACK_DELAYS_US)))
    orientation = int(orientation_rng.choice((-1, 1)))
    resume_gap = _gap_us(float(resume_rng.exponential()), NOMINAL_EXP_MEAN_US)

    # Build a common nominal timeline first, so the intervention RNG and warm-up
    # boundary never depend on which condition is requested.
    nominal: list[tuple[int, int, int, int]] = []
    onset = 0
    for index in range(count):
        if index:
            onset += _gap_us(float(gaps[index]), NOMINAL_EXP_MEAN_US)
        pattern = int(patterns[index])
        width = SHORT_PATTERN_US if pattern == 1 else LONG_PATTERN_US
        nominal.append((onset, onset + width, onset + width + WINDOW_US, pattern))
    requested = nominal[config.warmup_observations - 1][2] + offset_us
    if requested >= nominal[-1][2]:
        raise ValueError("stream too short to contain the specified 8–12 s intervention offset")

    silence: tuple[int, int] | None = None
    rate_effective: int | None = None
    schedule = nominal
    if condition in (Condition.STABLE_SILENCE, Condition.SILENT_SWITCH):
        start = _between_bursts_time(requested, nominal)
        silence = (start, start + SILENCE_DURATION_US)
        schedule = []
        previous_onset = 0
        resumed = False
        for index, (_, _, _, pattern) in enumerate(nominal):
            onset = (
                0
                if index == 0
                else previous_onset + _gap_us(float(gaps[index]), NOMINAL_EXP_MEAN_US)
            )
            if not resumed and onset >= start:
                # Restart even if a nominal gap spans the entire quiet interval.
                onset = silence[1] + resume_gap
                resumed = True
            width = SHORT_PATTERN_US if pattern == 1 else LONG_PATTERN_US
            schedule.append((onset, onset + width, onset + width + WINDOW_US, pattern))
            previous_onset = onset
    elif condition in RATE_EXP_MEANS_US:
        schedule = []
        previous_onset = 0
        for index, (_, _, _, pattern) in enumerate(nominal):
            mean = NOMINAL_EXP_MEAN_US
            if previous_onset >= requested:
                mean = RATE_EXP_MEANS_US[condition]
                if rate_effective is None:
                    # The new gap parameter starts at the previous onset; the
                    # first affected arrival is the next onset, one gap later.
                    rate_effective = previous_onset
            onset = 0 if index == 0 else previous_onset + _gap_us(float(gaps[index]), mean)
            width = SHORT_PATTERN_US if pattern == 1 else LONG_PATTERN_US
            schedule.append((onset, onset + width, onset + width + WINDOW_US, pattern))
            previous_onset = onset

    change_times: tuple[int, ...] = ()
    interventions: list[Intervention] = []
    if condition is Condition.OBSERVABLE_SWITCH:
        effective = _between_bursts_time(requested, schedule)
        change_times = (effective,)
        interventions.append(Intervention("mapping_switch", requested, effective))
    elif condition is Condition.SILENT_SWITCH:
        assert silence is not None
        effective = silence[0] + SILENCE_DURATION_US // 2
        change_times = (effective,)
        interventions.append(Intervention("mapping_switch", effective, effective))
    if silence is not None:
        interventions.append(Intervention("silence_start", requested, silence[0]))
    if condition in RATE_EXP_MEANS_US:
        if rate_effective is None:
            raise ValueError("stream too short for a rate-affected interval")
        interventions.append(Intervention("rate_gap_parameter", requested, rate_effective))

    spikes: list[SpikeEvent] = []
    bursts: list[HiddenBurst] = []
    for index, (onset, second, close, pattern) in enumerate(schedule):
        segment = int(bool(change_times) and close >= change_times[0])
        active_orientation = orientation if segment == 0 else -orientation
        probability = 0.9 if active_orientation * pattern == 1 else 0.1
        response = int(responses[index] < probability)
        spikes.extend((SpikeEvent(onset, SpikeKind.PRE), SpikeEvent(second, SpikeKind.PRE)))
        if response:
            spikes.append(SpikeEvent(second + RESPONSE_LATENCY_US, SpikeKind.POST))
        bursts.append(
            HiddenBurst(
                onset,
                second,
                close,
                pattern,
                response,
                segment,
                probability,
                float(responses[index]),
            )
        )
    spikes.sort(key=event_key)
    sensory_end = bursts[-1].close_us
    feedback, origins = _feedback_schedule(sensory_end, phase)
    metadata = EvaluationMetadata(
        seed=seed,
        partition=partition,
        condition=condition,
        initial_orientation=orientation,
        requested_intervention_us=requested,
        bursts=tuple(bursts),
        change_times_us=change_times,
        interventions=tuple(interventions),
        silence_us=silence,
        feedback_origins=origins,
        warmup_end_us=bursts[config.warmup_observations - 1].close_us,
        sensory_end_us=sensory_end,
        drain_end_us=max(sensory_end, origins[-1].arrival_us if origins else sensory_end),
    )
    return GeneratedStream(ObservableStream(tuple(spikes), feedback), metadata)
