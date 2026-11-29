from copy import deepcopy
from dataclasses import fields, replace
from math import exp, isclose

import pytest

from contextsurvival_snn.evaluation.pivot_p0 import Delivery, TaggedDelivery
from contextsurvival_snn.evaluation.pivot_p1b import Decision, assignment_update, feature
from contextsurvival_snn.evaluation.pivot_p2c import (
    AGES,
    CLOCKS,
    PAIRS,
    BatchLearner,
    Membership,
    dispatch,
    evaluate_fork,
    fixture,
    paired_fork,
)

SEED = 27801


@pytest.mark.parametrize("seed", [1000, 27001, 27101, 27201, 27401, 27501, 27601, 27809])
def test_partition_guard(seed):
    with pytest.raises(ValueError, match="fresh development"):
        next(fixture(seed, "near", "random"))


def test_factorial_preserves_stream_and_all_delivery_times():
    def fingerprint(grouping, clock):
        return [
            e.public.time_us if type(e) is TaggedDelivery else e
            for e in fixture(SEED, grouping, clock)
            if type(e) is not Membership
        ]

    expected = fingerprint("identical", "random")
    for grouping in PAIRS:
        for clock in CLOCKS:
            assert fingerprint(grouping, clock) == expected


@pytest.mark.parametrize(
    ("grouping", "expected"),
    [
        ("identical", 0.0),
        ("near", (exp(-3 / 8) - exp(-5 / 8)) / 2),
        ("far", (exp(-2 / 8) - exp(-10 / 8)) / 2),
    ],
)
def test_score_geometry_for_every_pattern_pair(grouping, expected):
    for i, j in PAIRS[grouping]:
        fs = feature(AGES[i // 2]), feature(AGES[j // 2])
        _, g0, _ = assignment_update((0.2, -0.4, 0.3), fs, (1, 0), 1, payload=True)
        _, g1, _ = assignment_update((0.2, -0.4, 0.3), fs, (1, 0), 0, payload=True)
        actual = sum((a - b) ** 2 for a, b in zip(g0, g1, strict=True)) ** 0.5
        assert actual == pytest.approx(expected)
        _, e0, _ = assignment_update((0.2, -0.4, 0.3), fs, (1, 1), 1, payload=True)
        _, e1, _ = assignment_update((0.2, -0.4, 0.3), fs, (1, 1), 0, payload=True)
        assert e0 == e1


def test_private_tags_and_future_targets_do_not_reach_public_prediction_or_update():
    assert [f.name for f in fields(Delivery)] == ["time_us", "label"]
    learners = BatchLearner("random"), BatchLearner("random")
    for event in fixture(SEED, "far", "random"):
        if type(event) is TaggedDelivery:
            with pytest.raises(TypeError, match="information contract"):
                learners[1].receive(event)
            altered = replace(event, origin_us=-1)
        elif type(event) is Decision:
            altered = replace(event, target=1 - event.target)
        else:
            altered = event
        assert dispatch(learners[0], event) == dispatch(learners[1], altered)
        assert learners[0].weights == learners[1].weights
        if type(event) is TaggedDelivery and not learners[0].messages:
            break


def test_batch_update_and_clock_equivalence():
    tagged, anon = BatchLearner("structured", tagged=True), BatchLearner("structured")
    for event in fixture(SEED, "far", "structured"):
        before = anon.weights
        a, b = dispatch(tagged, event), dispatch(anon, event)
        if type(event) is TaggedDelivery and b is None:
            assert anon.weights == before
        if type(event) is TaggedDelivery and b is not None:
            assert a == b
            assert tagged.weights == anon.weights
            assert anon.weights != before
            assert not anon.pending
            break


def test_intervention_is_one_pair_and_continuation_leaves_parent_untouched():
    events = tuple(fixture(SEED, "far", "random"))
    anon = BatchLearner("random")
    first_origins = []
    for event_index, event in enumerate(events):
        pre = anon.weights
        if type(event) is Membership:
            candidates = event.candidates
        if type(event) is TaggedDelivery:
            if len(first_origins) < 2:
                event = replace(event, public=replace(event.public, label=1 - len(first_origins)))
            first_origins.append(event.origin_us)
        scores = dispatch(anon, event)
        if type(event) is TaggedDelivery and scores:
            future = events[event_index + 1 :]
            break
    parent = deepcopy(anon)
    s = scores[0]
    actual = first_origins[0] == candidates[0][0]
    result = paired_fork(anon, pre, s, actual, future)
    tail = 1 - s.q if actual else s.q
    assert result["parameter_gap_sq"] == pytest.approx(
        (0.60 / 4 * tail * result["score_distance"]) ** 2
    )
    assert result["frozen"]["1"] == result["continued"]["1"]
    assert result["continued"]["32"] != result["frozen"]["32"]
    assert anon.__dict__ == parent.__dict__
    zero = evaluate_fork(anon, anon.weights, future, continuing=True)
    assert all(isclose(row["gap"], 0) for row in zero.values())
