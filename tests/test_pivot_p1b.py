from math import exp, log

import pytest

from contextsurvival_snn.evaluation.pivot_p0 import Delivery, TaggedDelivery
from contextsurvival_snn.evaluation.pivot_p1b import (
    EPOCH,
    Decision,
    InputSpike,
    Learner,
    assignment_update,
    fixture,
    run,
    teacher_weights,
)


def test_leaky_spikes_and_chronology():
    learner = Learner("bag", "randomized")
    learner.weights = (0.1, 2, -1)
    learner.spike(InputSpike(EPOCH - 8_000, 0))
    learner.spike(InputSpike(EPOCH - 4_000, 1))
    with pytest.raises(ValueError, match="backward"):
        learner.spike(InputSpike(EPOCH - 5_000, 0))
    learner.spike(InputSpike(EPOCH - 2_000, 0))
    logit, p, _ = learner.predict(EPOCH, 0.5)
    expected = 0.1 + 2 * (exp(-1) + exp(-0.25)) - exp(-0.5)
    assert logit == pytest.approx(expected)
    assert p == pytest.approx(1 / (1 + exp(-expected)))
    assert learner.predict(EPOCH + 20_000, 0.5)[0] == pytest.approx(0.1)


@pytest.mark.parametrize("prior", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("labels", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_assignment_gradient_matches_direct_mixture(prior, labels):
    features = ((1, 0.2, 0.8), (1, 0.7, 0.3))
    weights = (0.2, -1.0, 0.8)

    def independent(w):
        p, q = (1 / (1 + exp(-sum(a * b for a, b in zip(w, x, strict=True)))) for x in features)
        a, b = labels
        x = (p if a else 1 - p) * (q if b else 1 - q)
        y = (p if b else 1 - p) * (q if a else 1 - q)
        mass = prior * x + (1 - prior) * y
        return -log(mass) / 2, prior * x / mass

    loss, score, q = assignment_update(weights, features, labels, prior, payload=True)
    expected_loss, expected_q = independent(weights)
    assert loss == pytest.approx(expected_loss)
    assert q == pytest.approx(expected_q)
    for i in range(3):
        low, high = list(weights), list(weights)
        low[i] -= 1e-5
        high[i] += 1e-5
        assert score[i] == pytest.approx((independent(low)[0] - independent(high)[0]) / 2e-5)


def test_overlap_update_uses_current_parameters_and_public_prefix():
    learners = [Learner("bag", "randomized") for _ in range(2)]
    for learner in learners:
        with pytest.raises(ValueError, match="both predictions"):
            learner.learn(Delivery(EPOCH + 85_000, 1))
        for i in range(5):
            learner.predict(EPOCH + i * 20_000, 0.4)
        assert len(learner.pending) == 3
        public = Delivery(EPOCH + 85_000, 1)
        with pytest.raises(TypeError, match="contract"):
            learner.learn(TaggedDelivery(public, EPOCH))
        assert learner.learn(public) is None
        assert learner.weights == (0, 0, 0)
        # An intervening parameter change must be used at completion.
        learner.weights = (log(3), 0, 0)
        assert learner.learn(Delivery(EPOCH + 95_000, 0)) == pytest.approx((0.5,))
        assert learner.weights == pytest.approx((log(3) - 0.15, 0, 0))
        assert len(learner.pending) == 2
    assert learners[0].weights == learners[1].weights


def test_fixture_pairing_order_and_crossing():
    a = fixture(27401, "nonmirrored", "structured")
    b = fixture(27401, "nonmirrored", "randomized")
    assert a == fixture(27401, "nonmirrored", "structured")
    assert a.switches == b.switches
    times = []
    targets = {e.time_us: e.target for e in a.events if type(e) is Decision}
    crossing = []
    for left, right in zip(a.events, b.events, strict=True):
        if type(left) is TaggedDelivery:
            assert left.public.time_us == right.public.time_us
            assert left.public.label == targets[left.origin_us]
            assert right.public.label == targets[right.origin_us]
            times.append(left.public.time_us)
            crossing.extend(s for s in a.switches if left.origin_us < s < times[-1])
        else:
            assert left == right
            times.append(left.time_us)
    assert times == sorted(times)
    assert set(crossing) == set(a.switches)


def test_teacher_changes_count_distribution_only_in_nonmirrored_example():
    def expected_count(regime, phase, features):
        weights = teacher_weights(regime, phase)
        return sum(
            1 / (1 + exp(-sum(a * b for a, b in zip(weights, x, strict=True)))) for x in features
        )

    mirrored = ((1, 0.2, 0.8), (1, 0.8, 0.2))
    nonmirrored = ((1, 0.2, 0.8), (1, 0.5, 0.3))
    assert expected_count("mirrored", 0, mirrored) == pytest.approx(1)
    assert expected_count("mirrored", 1, mirrored) == pytest.approx(1)
    assert expected_count("nonmirrored", 0, nonmirrored) != pytest.approx(
        expected_count("nonmirrored", 1, nonmirrored)
    )


def test_contract_equivalences_and_determinism():
    def evaluate(schedule, method):
        result = run(27401, "nonmirrored", schedule, method)
        return {k: v for k, v in result.items() if k not in ("method", "peak_state_scalars")}

    assert evaluate("structured", "tagged") == evaluate("structured", "clock")
    assert evaluate("structured", "clock") == evaluate("structured", "combined")
    assert evaluate("randomized", "clock") == evaluate("randomized", "equal")
    assert evaluate("randomized", "bag") == evaluate("randomized", "combined")
    assert evaluate("randomized", "bag") == evaluate("randomized", "bag")


@pytest.mark.parametrize("seed", [1000, 27001, 27101, 27201, 27501, 27601])
def test_partition_guard(seed):
    with pytest.raises(ValueError, match="development"):
        fixture(seed, "nonmirrored", "randomized")
