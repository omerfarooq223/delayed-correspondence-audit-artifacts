"""Minimal public payloads, integer clocks, and deterministic event ordering."""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from heapq import merge

US_PER_SECOND = 1_000_000
MIN_ONSET_GAP_US = 20_000
SHORT_PATTERN_US = 2_000
LONG_PATTERN_US = 6_000
WINDOW_US = 4_000
RESPONSE_LATENCY_US = 2_000


def validate_time_us(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("time must be a nonnegative integer number of microseconds")


def us_to_seconds(value: int) -> float:
    validate_time_us(value)
    return value / US_PER_SECOND


class SpikeKind(StrEnum):
    PRE = "pre"
    POST = "post"


@dataclass(frozen=True, slots=True)
class SpikeEvent:
    time_us: int
    kind: SpikeKind

    def __post_init__(self) -> None:
        validate_time_us(self.time_us)
        if type(self.kind) is not SpikeKind:
            raise ValueError("kind must be a SpikeKind")


@dataclass(frozen=True, slots=True)
class FeedbackEvent:
    """Unit probe at delivery: no origin, index, seed, context or target label."""

    time_us: int
    value: int = 1

    def __post_init__(self) -> None:
        validate_time_us(self.time_us)
        if type(self.value) is not int or self.value != 1:
            raise ValueError("M1B supports unit probes only, not outcome-learning signals")


def event_key(event: SpikeEvent | FeedbackEvent) -> tuple[int, int]:
    priority = 2 if type(event) is FeedbackEvent else (0 if event.kind is SpikeKind.PRE else 1)
    return event.time_us, priority


@dataclass(frozen=True, slots=True)
class ObservableStream:
    """Offline fixture buffers. Feed only individual spikes/clock ticks to the observer."""

    spikes: tuple[SpikeEvent, ...]
    feedback: tuple[FeedbackEvent, ...]

    def __post_init__(self) -> None:
        if type(self.spikes) is not tuple or type(self.feedback) is not tuple:
            raise TypeError("observable buffers must be immutable tuples")
        for events, expected in ((self.spikes, SpikeEvent), (self.feedback, FeedbackEvent)):
            if any(type(event) is not expected for event in events):
                raise TypeError("observable buffers must contain exact public event types")
            if any(event_key(a) > event_key(b) for a, b in zip(events, events[1:], strict=False)):
                raise ValueError("observable buffers must already be chronologically ordered")

    def iter_events(self) -> Iterator[SpikeEvent | FeedbackEvent]:
        """Raw spikes precede feedback on ties; observer timers close between them."""
        yield from merge(self.spikes, self.feedback, key=event_key)
