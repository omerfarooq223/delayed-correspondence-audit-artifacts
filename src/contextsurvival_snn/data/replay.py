"""Canonical causal replay with separate completed-observation and feedback channels.

Only public ObservableStream input is accepted. No evaluator, seed, origin inference,
score, eligibility or learning is part of this module. A replay owns one observer and
is single-use. Any parsing/channel/callback error is fatal: it is re-raised, the
observer is discarded, and the replay cannot resume. Already delivered records are
not rolled back. Direct LocalObserver users must also discard an observer on error.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby

from .events import FeedbackEvent, ObservableStream, SpikeEvent, validate_time_us
from .observer import LocalObservation, LocalObserver


@dataclass(frozen=True, slots=True)
class ObservationChannel:
    """Approved future gate input: completed local observations only, never feedback.

    Completion provenance is supplied by EventReplay, not a security token. Consumers
    must not capture private fixtures or use other channels as gate inputs.
    """

    sink: Callable[[LocalObservation], None]

    def __post_init__(self) -> None:
        if not callable(self.sink):
            raise TypeError("observation sink must be callable")

    def deliver(self, observation: LocalObservation) -> None:
        if type(observation) is not LocalObservation:
            raise TypeError("observation channel accepts exact completed LocalObservation records")
        validate_time_us(observation.time_us)
        if type(observation.pattern) is not int or observation.pattern not in (-1, 1):
            raise ValueError("local pattern must be integer -1 or +1")
        if type(observation.response) is not int or observation.response not in (0, 1):
            raise ValueError("local response must be integer 0 or 1")
        self.sink(observation)


@dataclass(frozen=True, slots=True)
class FeedbackChannel:
    """Separate public delivery channel for future teaching signals; origins are omitted.

    The unchanged periodic schedule permits origin inference from arrival times.
    This channel provides no statistical or information-theoretic origin secrecy.
    """

    sink: Callable[[FeedbackEvent], None]

    def __post_init__(self) -> None:
        if not callable(self.sink):
            raise TypeError("feedback sink must be callable")

    def deliver(self, feedback: FeedbackEvent) -> None:
        if type(feedback) is not FeedbackEvent:
            raise TypeError("feedback channel accepts exact public FeedbackEvent records")
        self.sink(feedback)


class ReplayStatus(StrEnum):
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ReplayStateError(RuntimeError):
    """A single-use replay was invoked more than once or re-entered."""


class EventReplay:
    """Replay public events and local timers in simulated physical time, without repair.

    For timestamp t: fire deadlines < t; process all raw spikes in their existing
    PRE/POST order; close windows due at t; deliver feedback at t. At EOF, a pending
    full response window closes on its local timer; an unmatched first PRE is an
    explicit error. There is no wall-clock/real-time latency guarantee.

    Neither an existing observer nor evaluator annotations can be injected. Gate
    consumers receive only ObservationChannel records, not observer state or raw
    events. A new EventReplay is required for every independent replay attempt.
    """

    def __init__(self, stream: ObservableStream) -> None:
        if type(stream) is not ObservableStream:
            raise TypeError("replay accepts an exact public ObservableStream only")
        self._stream = stream
        self._observer: LocalObserver | None = None
        self._status = ReplayStatus.READY
        self._time_us = 0

    @property
    def status(self) -> ReplayStatus:
        return self._status

    @property
    def time_us(self) -> int:
        """Current simulated dispatch time; only observation.time_us belongs to gate input."""
        return self._time_us

    def run(self, *, observations: ObservationChannel, feedback: FeedbackChannel) -> None:
        if self._status is not ReplayStatus.READY:
            raise ReplayStateError(
                "replay is single-use; completed/failed/running instances cannot run"
            )
        self._status = ReplayStatus.RUNNING
        try:
            if (
                type(observations) is not ObservationChannel
                or type(feedback) is not FeedbackChannel
            ):
                raise TypeError(
                    "use separate exact ObservationChannel and FeedbackChannel instances"
                )
            observer = LocalObserver()
            self._observer = observer
            for time_us, group in groupby(
                self._stream.iter_events(), key=lambda event: event.time_us
            ):
                while observer.next_deadline_us is not None and observer.next_deadline_us < time_us:
                    self._time_us = observer.next_deadline_us
                    for record in observer.advance_to(self._time_us):
                        observations.deliver(record)
                self._time_us = time_us
                # All records in this batch have arrived at the same simulated time.
                # No sorting, interpolation, event repair, or later-time batch is used.
                batch = tuple(group)
                for event in batch:
                    if type(event) is SpikeEvent:
                        for record in observer.observe(event):
                            observations.deliver(record)
                for record in observer.advance_to(time_us):
                    observations.deliver(record)
                for event in batch:
                    if type(event) is FeedbackEvent:
                        feedback.deliver(event)
            if observer.state.awaiting_second:
                raise ValueError(
                    "malformed finite stream ended before the second presynaptic spike"
                )
            if observer.next_deadline_us is not None:
                self._time_us = observer.next_deadline_us
                for record in observer.advance_to(self._time_us):
                    observations.deliver(record)
        except BaseException:
            # Mark terminal before re-raising, including cancellation or sink errors.
            # Never expose, resume, or reuse a potentially partially mutated observer.
            self._status = ReplayStatus.FAILED
            raise
        else:
            self._status = ReplayStatus.COMPLETED
        finally:
            self._observer = None
