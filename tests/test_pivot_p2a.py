import pytest

from contextsurvival_snn.evaluation.pivot_p1b import assignment_update
from contextsurvival_snn.evaluation.pivot_p2a import (
    disagreement,
    fork,
    require_validation,
    score_fork,
)


@pytest.mark.parametrize("q", [0, 0.25, 0.5, 0.75, 1])
@pytest.mark.parametrize("labels", [(1, 1), (0, 1)])
@pytest.mark.parametrize("features", [((1, 2), (1, -1)), ((1, 2), (1, 2))])
def test_variance_matches_explicit_weighted_squared_disagreement(q, labels, features):
    weight = (0.1, -0.2)
    _, g0, _ = assignment_update(weight, features, labels, 1, payload=False)
    _, g1, _ = assignment_update(weight, features, labels, 0, payload=False)
    _, g, _ = assignment_update(weight, features, labels, q, payload=False)
    explicit = sum(
        q * (a - c) ** 2 + (1 - q) * (b - c) ** 2 for a, b, c in zip(g0, g1, g, strict=True)
    )
    _, _, row = fork(weight, features, labels, q, True, 0.6, 0.985)
    posterior = row["q"]
    separation, variance = disagreement(features, labels, q)
    assert variance == pytest.approx(explicit)
    assert separation == pytest.approx(sum((a - b) ** 2 for a, b in zip(g0, g1, strict=True)))
    assert row["parameter_disagreement_sq"] == pytest.approx(
        0.6**2 * (1 - posterior) ** 2 * separation
    )
    if labels[0] == labels[1] or features[0] == features[1]:
        assert g0 == g1
        assert row["vg"] == row["parameter_disagreement_sq"] == 0


def test_frozen_fork_horizons_and_cancellation():
    result = score_fork((1,), (-1,), [((1,), 0), ((1,), 1)] * 4)
    assert set(result) == {"1", "8"}
    assert result["1"]["signed"] == pytest.approx(-1)
    assert result["8"]["signed"] == pytest.approx(0)
    assert result["8"]["mean_absolute"] == pytest.approx(1)


@pytest.mark.parametrize(
    "dataset,seed",
    [
        ("P1A", 27001),
        ("P1A", 27201),
        ("P1B", 27401),
        ("P1B", 27601),
        ("P1A", 27501),
        ("P1B", 27101),
        ("P1B", 1000),
    ],
)
def test_validation_refuses_development_cross_partition_and_heldout(dataset, seed):
    with pytest.raises(ValueError, match="validation"):
        require_validation(dataset, seed)
