from math import exp, isfinite, log

import pytest

from contextsurvival_snn.data.events import SpikeEvent, SpikeKind
from contextsurvival_snn.evaluation.pivot_p0 import Delivery, Neuron, TaggedDelivery
from contextsurvival_snn.evaluation.pivot_p1a import (
    STEP,
    BlockNeuron,
    bag_loss_gradient,
    equal_credit_direction,
    run,
)


def prepare(neuron):
    for start, end in ((8_000, 10_000), (34_000, 40_000)):
        neuron.predict(tuple(SpikeEvent(t, SpikeKind.PRE) for t in (start, end)), 0.4)


@pytest.mark.parametrize("weight", [-2.0, 0.0, 1.3])
@pytest.mark.parametrize("label", [0, 1])
def test_p0_opposite_feature_gradient_cancels_label(weight, label):
    p = exp(weight) / (1 + exp(weight))
    expected = 0.5 - p
    assert equal_credit_direction((1, -1), label, (p, 1 - p)) == pytest.approx(expected)
    neuron = Neuron("equal", "randomized")
    neuron.weight = weight
    prepare(neuron)
    neuron.learn(Delivery(60_000, label))
    assert neuron.weight == pytest.approx(weight + 0.15 * expected)


@pytest.mark.parametrize(
    ("xs", "labels", "count_probability", "expected_gradient"),
    [
        ((1, 1), (1, 1), 0.64, -0.20),
        ((1, 1), (0, 1), 0.32, 0.30),
        ((1, -1), (0, 0), 0.16, 0.30),
        ((1, -1), (1, 0), 0.68, -12 / 85),
    ],
)
def test_hand_calculated_bag_gradients(xs, labels, count_probability, expected_gradient):
    loss, derivative, _ = bag_loss_gradient(log(4), xs, labels)
    assert loss == pytest.approx(-log(count_probability) / 2)
    assert derivative == pytest.approx(expected_gradient)


@pytest.mark.parametrize("xs", [(1, 1), (1, -1), (-1, 1), (-1, -1)])
@pytest.mark.parametrize("labels", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("weight", [-2.1, 0.0, 0.8])
def test_gradient_matches_finite_difference_of_direct_probability(weight, xs, labels):
    def independent_loss(w):
        p, q = (1 / (1 + exp(-w * x)) for x in xs)
        counts = ((1 - p) * (1 - q), p * (1 - q) + (1 - p) * q, p * q)
        return -0.5 * log(counts[sum(labels)])

    loss, derivative, _ = bag_loss_gradient(weight, xs, labels)
    h = 1e-5
    assert loss == pytest.approx(independent_loss(weight))
    assert derivative == pytest.approx(
        (independent_loss(weight + h) - independent_loss(weight - h)) / (2 * h), abs=1e-9
    )


@pytest.mark.parametrize("weight", [-1000, 1000])
def test_extreme_logits_are_finite(weight):
    for labels in ((0, 0), (0, 1), (1, 1)):
        loss, derivative, _ = bag_loss_gradient(weight, (1, -1), labels)
        assert isfinite(loss) and isfinite(derivative)


def test_bag_symmetry_and_payload_order():
    loss, derivative, guess = bag_loss_gradient(log(4), (1, -1), (1, 0))
    assert bag_loss_gradient(log(4), (1, -1), (0, 1)) == (loss, derivative, 1 - guess)
    other_loss, other_derivative, _ = bag_loss_gradient(-log(4), (1, -1), (1, 0))
    assert other_loss == pytest.approx(loss)
    assert other_derivative == pytest.approx(-derivative)


@pytest.mark.parametrize("method", ["tagged", "timing", "bag", "equal", "recency", "frozen"])
def test_update_waits_for_complete_pair(method):
    neuron = BlockNeuron(method, "structured")

    def message(time, label, origin):
        delivery = Delivery(time, label)
        return TaggedDelivery(delivery, origin) if method == "tagged" else delivery

    prepare(neuron)
    neuron.weight = 0.5
    with pytest.raises(ValueError, match="slot"):
        neuron.learn(message(80_000, 0, 40_000))
    assert neuron.learn(message(60_000, 1, 10_000)) is None
    assert neuron.weight == 0.5
    with pytest.raises(ValueError, match="slot"):
        prepare(neuron)
    guesses = neuron.learn(message(80_000, 0, 40_000))
    if method == "frozen":
        assert guesses == () and neuron.weight == 0.5
    else:
        assert len(guesses) == 2 and neuron.weight != 0.5
    assert neuron.state_scalars() == 1


def test_tagged_step_and_anonymous_causal_interface():
    tagged = BlockNeuron("tagged", "structured")
    bag = BlockNeuron("bag", "randomized")
    prepare(tagged)
    prepare(bag)
    first = TaggedDelivery(Delivery(60_000, 1), 10_000)
    with pytest.raises(TypeError, match="contract"):
        bag.learn(first)
    tagged.learn(first)
    assert tagged.learn(TaggedDelivery(Delivery(80_000, 0), 40_000)) == (0, 1)
    assert tagged.weight == pytest.approx(STEP / 2)
    bag.learn(first.public)
    assert bag.learn(Delivery(80_000, 0)) == (0, 1)
    assert bag.weight == 0  # Sign symmetry at zero for an opposite-feature bag.


@pytest.mark.parametrize("seed", [1000, 27101, 27201])
def test_runner_excludes_protected_partitions(seed):
    with pytest.raises(ValueError, match="development"):
        run(seed, "randomized", "bag")
