from dataclasses import fields, replace

import pytest

from contextsurvival_snn.evaluation.pivot_p0 import (
    Delivery,
    Neuron,
    TaggedDelivery,
    run,
    stream,
)

SEED = 27001


def test_paired_streams_and_causal_delivery():
    structured = list(stream(SEED, "structured"))
    randomized = list(stream(SEED, "randomized"))
    assert structured == list(stream(SEED, "structured"))
    assert any(
        a.first_origin != b.first_origin for a, b in zip(structured, randomized, strict=True)
    )
    for a, b in zip(structured, randomized, strict=True):
        assert (a.inputs, a.labels, a.draws) == (b.inputs, b.labels, b.draws)
        assert [item.time_us for item in a.deliveries] == [item.time_us for item in b.deliveries]
        for block in (a, b):
            assert block.inputs[1][1].time_us < block.deliveries[0].time_us
            assert tuple(item.label for item in block.deliveries) == (
                block.labels[block.first_origin],
                block.labels[1 - block.first_origin],
            )


@pytest.mark.parametrize("seed", [20, 1000, 27101, 27201, 27000])
def test_partition_guard(seed):
    with pytest.raises(ValueError, match="development"):
        next(stream(seed, "structured"))


def test_untagged_learners_reject_private_origin_and_future_inputs():
    assert [field.name for field in fields(Delivery)] == ["time_us", "label"]
    block = next(stream(SEED, "structured"))
    public = block.deliveries[0]
    for method in ("frozen", "recency", "equal", "timing"):
        neuron = Neuron(method, "structured")
        with pytest.raises(ValueError, match="predictions"):
            neuron.learn(public)
        for spikes in block.inputs:
            neuron.predict(spikes, 0.5)
        with pytest.raises(TypeError, match="contract"):
            neuron.learn(TaggedDelivery(public, block.inputs[0][1].time_us))
        with pytest.raises(ValueError, match="predictions"):
            neuron.learn(replace(public, time_us=block.inputs[0][1].time_us))
        assert neuron.weight == 0


def test_structured_clock_decodes_both_assignments_without_labels():
    for bit in (0, 1):
        block = next(stream(SEED, "structured"))
        for label in (0, 1):
            neuron = Neuron("timing", "structured")
            for spikes in block.inputs:
                neuron.predict(spikes, 0.5)
            assert neuron.learn(Delivery(60_000 + 1000 * bit, label)) == (1 - bit, bit)
            assert neuron.learn(Delivery(80_000, label)) == (bit, 1 - bit)


def test_identical_public_prefix_is_invariant_to_private_swap():
    # Same-feature blocks permit a swap with exactly the same public payload,
    # even with an independently flipped target at one of the origins.
    blocks = iter(stream(SEED, "randomized"))
    block = next(
        b
        for b in blocks
        if b.labels[0] != b.labels[1]
        and b.inputs[0][1].time_us - b.inputs[0][0].time_us
        == b.inputs[1][1].time_us - b.inputs[1][0].time_us
    )
    swapped = replace(block, first_origin=1 - block.first_origin, labels=block.labels[::-1])
    next_inputs = next(blocks).inputs[0]

    def prefix(world):
        neuron = Neuron("timing", "randomized")
        predictions = [
            neuron.predict(spikes, draw)
            for spikes, draw in zip(world.inputs, world.draws, strict=True)
        ]
        credits = [neuron.learn(public) for public in world.deliveries]
        return predictions, credits, neuron.predict(next_inputs, 0.5)

    assert prefix(block) == prefix(swapped)
    assert prefix(block)[1] == [(0.5, 0.5), (0.5, 0.5)]


def test_delayed_label_changes_future_prediction_with_expected_gradient():
    first, second = list(stream(SEED, "structured"))[:2]
    a, b = (Neuron("tagged", "structured") for _ in range(2))
    for spikes in first.inputs:
        assert a.predict(spikes, 0.5) == b.predict(spikes, 0.5) == (0, 0.5, 0)
    origin = first.inputs[0][1].time_us
    a.learn(TaggedDelivery(Delivery(60_000, 1), origin))
    b.learn(TaggedDelivery(Delivery(60_000, 0), origin))
    x = 1 if origin - first.inputs[0][0].time_us == 2000 else -1
    assert a.weight == pytest.approx(0.075 * x)
    assert b.weight == -a.weight
    assert a.predict(second.inputs[0], 0.5)[1] != b.predict(second.inputs[0], 0.5)[1]


def test_reproduction_and_control_equivalences():
    timing = run(SEED, "structured", "timing")
    assert timing == run(SEED, "structured", "timing")
    tagged = run(SEED, "structured", "tagged")
    random_timing = run(SEED, "randomized", "timing")
    equal = run(SEED, "randomized", "equal")
    assert timing["log_loss"] == tagged["log_loss"]
    assert timing["accuracy"] == tagged["accuracy"] == 1
    assert random_timing["log_loss"] == equal["log_loss"]
    assert random_timing["accuracy"] == random_timing["same_accuracy"] == 0.5
    assert random_timing["ambiguity"] == random_timing["same_ambiguity"] == 1
