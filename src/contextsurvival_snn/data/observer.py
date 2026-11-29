"""Causal, bounded-state parser. No generator, RNG, evaluator, detector, or trace imports."""

from dataclasses import dataclass

from .events import (
    LONG_PATTERN_US,
    SHORT_PATTERN_US,
    WINDOW_US,
    SpikeEvent,
    SpikeKind,
    event_key,
    validate_time_us,
)


@dataclass(frozen=True, slots=True)
class LocalObservation:
    time_us: int
    pattern: int
    response: int


@dataclass(frozen=True, slots=True)
class ObserverState:
    clock_us: int
    sealed_through_us: int
    last_spike_key: tuple[int, int] | None
    last_pre_us: int | None
    awaiting_second: bool
    deadline_us: int | None
    pattern: int | None
    response_seen: bool


class LocalObserver:
    """Consume exact SpikeEvent objects and monotone clock ticks, never whole datasets.

    At a timestamp, feed all raw spikes first, then call advance_to(t), then handle
    feedback outside this class. advance_to seals that timestamp against late spikes.
    observe also completes any timers strictly earlier than an arriving raw spike.
    There is no reset API; create one instance per independent continuous stream.
    """

    def __init__(self) -> None:
        self._clock = 0
        self._sealed = -1
        self._last_key: tuple[int, int] | None = None
        self._last_pre: int | None = None
        self._awaiting_second = False
        self._deadline: int | None = None
        self._pattern: int | None = None
        self._response_seen = False

    @property
    def state(self) -> ObserverState:
        return ObserverState(
            self._clock,
            self._sealed,
            self._last_key,
            self._last_pre,
            self._awaiting_second,
            self._deadline,
            self._pattern,
            self._response_seen,
        )

    @property
    def next_deadline_us(self) -> int | None:
        return self._deadline

    def _close(self) -> LocalObservation:
        assert self._deadline is not None and self._pattern is not None
        result = LocalObservation(self._deadline, self._pattern, int(self._response_seen))
        self._sealed = max(self._sealed, self._deadline)
        self._deadline = None
        self._pattern = None
        self._response_seen = False
        return result

    def observe(self, event: SpikeEvent) -> tuple[LocalObservation, ...]:
        if type(event) is not SpikeEvent:
            raise TypeError("observer accepts exact SpikeEvent payloads only")
        key = event_key(event)
        if event.time_us < self._clock or event.time_us <= self._sealed:
            raise ValueError("late spike would revise an already observed/sealed history")
        if self._last_key is not None and key < self._last_key:
            raise ValueError("raw spikes must follow pre-before-post timestamp ordering")
        completed = ()
        if self._deadline is not None and self._deadline < event.time_us:
            completed = (self._close(),)
        if event.kind is SpikeKind.POST:
            if self._deadline is None or self._last_pre is None:
                raise ValueError("postsynaptic spike outside a presynaptically opened window")
            if not self._last_pre < event.time_us <= self._deadline:
                raise ValueError("response window is open on the left and closed on the right")
            self._response_seen = True
        else:
            if self._deadline is not None:
                raise ValueError("overlapping response windows/bursts are unsupported")
            if self._last_pre is None:
                self._awaiting_second = True
            else:
                gap = event.time_us - self._last_pre
                if self._awaiting_second:
                    if gap not in (SHORT_PATTERN_US, LONG_PATTERN_US):
                        raise ValueError("expected a 2 ms or 6 ms second presynaptic spike")
                    self._pattern = 1 if gap == SHORT_PATTERN_US else -1
                    self._deadline = event.time_us + WINDOW_US
                    self._awaiting_second = False
                elif gap > 10_000:
                    self._awaiting_second = True
                else:
                    raise ValueError("inter-burst presynaptic gap must exceed 10 ms")
            self._last_pre = event.time_us
        self._clock = event.time_us
        self._last_key = key
        return completed

    def advance_to(self, time_us: int) -> tuple[LocalObservation, ...]:
        """Finalize due windows, including observed nonresponses, without inventing evidence."""
        validate_time_us(time_us)
        if time_us < self._clock:
            raise ValueError("clock must be monotone")
        completed = ()
        if self._deadline is not None and self._deadline <= time_us:
            completed = (self._close(),)
        self._clock = time_us
        self._sealed = time_us
        return completed
