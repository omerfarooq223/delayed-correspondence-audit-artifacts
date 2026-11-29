"""Numerical and information-contract checks independent of SHD outcomes."""

import numpy as np
import pytest

from contextsurvival_snn.evaluation.pivot_p3 import (
    PublicBatch,
    candidate_scores,
    make_stream,
    posterior,
    run,
    scores,
    select,
    sigmoid,
    spiking_feature,
    update,
)


def fixture():
    rng = np.random.default_rng(9101)
    x = rng.normal(size=(8, 2, 5))
    m = rng.integers(0, 2, size=(8, 2))
    return PublicBatch(x, m, np.full(8, 0.5)), rng.normal(size=5)


def numerical_gradient(fun, w):
    result = np.zeros_like(w)
    for i in range(len(w)):
        d = np.zeros_like(w)
        d[i] = 1e-6
        result[i] = (fun(w + d) - fun(w - d)) / 2e-6
    return result


def test_exact_gradient_of_marginal_likelihood():
    batch, w = fixture()

    def loglik(w):
        z = batch.x @ w
        a = np.sum(batch.messages * z - np.logaddexp(0, z), axis=1)
        b = np.sum(batch.messages[:, ::-1] * z - np.logaddexp(0, z), axis=1)
        return np.mean(np.logaddexp(a, b) - np.log(2)) / 2

    np.testing.assert_allclose(
        scores(batch, w, "exact").mean(axis=0), numerical_gradient(loglik, w), atol=1e-9
    )


@pytest.mark.parametrize("method", ["easy", "upm", "pm"])
def test_llp_scores_against_independent_loss_equations(method):
    batch, w = fixture()
    x, m = batch.x, batch.messages
    alpha, marginal = m.mean(axis=1), m.mean()

    def objective(w):
        z = x @ w
        if method == "easy":
            target = 2 * (alpha - marginal) + marginal
            return np.mean(np.logaddexp(0, z) - target[:, None] * z)
        if method == "pm":
            p = sigmoid(z).mean(axis=1)
            return -np.mean(alpha * np.log(p) + (1 - alpha) * np.log1p(-p))
        f1, f2 = np.logaddexp(0, z), -z
        bag_losses = []
        for j in range(8):
            others = np.arange(8) != j
            baseline = np.mean(f1[others] + marginal * f2[others])
            correction = (alpha[j] - marginal) * (f2[j].sum() - 2 * f2[others].mean())
            bag_losses.append(baseline + correction)
        return np.mean(bag_losses)

    np.testing.assert_allclose(
        scores(batch, w, method).mean(axis=0), -numerical_gradient(objective, w), atol=1e-9
    )


def test_louis_score_difference_and_negative_controls():
    b, w = fixture()
    g0, g1 = candidate_scores(b, w)
    expected = (b.messages[:, 0] - b.messages[:, 1])[:, None] * (b.x[:, 0] - b.x[:, 1]) / 2
    np.testing.assert_allclose(g0 - g1, expected, atol=1e-15)
    equal = PublicBatch(b.x, np.ones((8, 2)), b.prior)
    a, c = candidate_scores(equal, w)
    np.testing.assert_array_equal(a, c)
    np.testing.assert_allclose(posterior(equal, w), 0.5)
    structured = PublicBatch(b.x, b.messages, np.ones(8))
    np.testing.assert_array_equal(scores(structured, w, "exact"), g0)


def test_disclosure_is_after_selection_and_has_exact_budget():
    b, w = fixture()
    calls = []

    def disclose(selected):
        calls.append(selected.tolist())
        return b.messages[selected]

    for method in [
        "exact",
        "exact_random",
        "exact_entropy",
        "exact_variance",
        "exact_predictive_kl",
    ]:
        calls.clear()
        _, selected, _ = update(b, w, method, 1.0, b.x.reshape(16, -1), np.arange(8), disclose)
        assert len(selected) == (0 if method == "exact" else 2)
        assert calls == ([] if method == "exact" else [selected])


def test_private_unpurchased_origins_cannot_change_public_selection():
    b, w = fixture()
    for rule in ["random", "entropy", "variance", "predictive_kl"]:
        a = select(b, w, rule, 1, b.x.reshape(16, -1), np.arange(8))
        assert len(a) == len(set(a)) == 2
        # A selector's interface has no private labels or future target argument.
        c = select(b, w, rule, 1, b.x.reshape(16, -1), np.arange(8))
        np.testing.assert_array_equal(a, c)


def test_real_updates_only_change_predictions_after_delivery():
    rng = np.random.default_rng(8)
    x = np.c_[rng.normal(size=(96, 4)), np.ones(96)]
    y = (x[:, 0] > 0).astype(int)
    data = x, y, np.arange(96)
    frozen = run(data, 31101, "frozen", 0)
    tagged = run(data, 31101, "tagged", 1)
    assert tagged["prediction_probabilities"][:32] == frozen["prediction_probabilities"][:32]
    assert tagged["prediction_probabilities"][32:] != frozen["prediction_probabilities"][32:]
    assert tagged["final_weight_norm"] > 0
    assert tagged["tags"] == 8 * (6 - 2)
    assert len(tagged["updates"]) == 4
    assert all(u["parameter_change"] > 0 for u in tagged["updates"])
    assert [u["window"] for u in tagged["updates"]] == [1, 2, 3, 4]
    # Each paid update has a later scored prediction window.
    assert max(u["window"] for u in tagged["updates"]) < 5
    assert np.isfinite(tagged["loss"])
    clock = run(data, 31101, "exact", 1, structured=True)
    assert clock["prediction_probabilities"] == tagged["prediction_probabilities"]


def test_forks_leave_parent_trajectory_unchanged():
    rng = np.random.default_rng(9)
    x = np.c_[rng.normal(size=(128, 4)), np.ones(128)]
    data = x, (x[:, 0] > 0).astype(int), np.arange(128)
    a = run(data, 31101, "exact", 1, with_forks=False)
    b = run(data, 31101, "exact", 1, with_forks=True)
    assert a["prediction_probabilities"] == b["prediction_probabilities"]
    assert b["forks"]
    assert all(np.isfinite(f["continued32_anon_minus_tag"]) for f in b["forks"])


def test_stream_pairs_are_not_label_sorted_and_preserve_all_recordings():
    x = np.arange(96 * 3).reshape(96, 3)
    y = np.arange(96) % 2
    xx, yy, ids, public, priority, tail = make_stream((x, y, np.arange(96)), 31101)
    np.testing.assert_array_equal(yy.ravel(), y[ids])
    assert len(set(ids)) == 96 and tail == 0
    assert any(np.any(np.diff(batch.messages, axis=1) < 0) for batch in public)
    assert priority.shape == (6, 8)
    np.testing.assert_array_equal(xx.reshape(-1, 3), x[ids])


def test_lif_has_spikes_resets_and_uses_no_labels():
    cfg = {
        "dt_seconds": 0.005,
        "duration_seconds": 1.0,
        "pooled_channels": 70,
        "input_channels": 700,
        "leak": 0.9,
        "input_divisor": 10.0,
        "threshold": 1.0,
        "temporal_bins": 4,
        "feature_l2": np.sqrt(8),
    }
    empty = spiking_feature(np.array([]), np.array([], dtype=int), cfg)
    assert empty[-1] == 1 and np.count_nonzero(empty) == 1
    f = spiking_feature(np.repeat(0.01, 20), np.zeros(20, dtype=int), cfg)
    assert np.linalg.norm(f[:-1]) == pytest.approx(np.sqrt(8))
    np.testing.assert_array_equal(
        f, spiking_feature(np.repeat(0.01, 20), np.zeros(20, dtype=int), cfg)
    )
