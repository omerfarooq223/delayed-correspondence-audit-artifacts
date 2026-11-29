"""Check target equivalence and the actual paid-query boundary."""

import pytest
import torch

from contextsurvival_snn.evaluation.provenance_queries import resolve_pair_targets


def test_public_equal_targets_avoid_provider_access():
    messages = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    calls = []

    def query(index):
        calls.append(index)
        return torch.tensor([1.0, 0.0])

    targets, paid = resolve_pair_targets(messages, [0, 1, 2], query, cancel_redundant=True)
    assert calls == paid == [2]
    assert torch.equal(targets, torch.tensor([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]]))


def test_all_mixed_pairs_have_no_query_savings():
    messages = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    calls = []

    def query(index):
        calls.append(index)
        return messages[index].flip(0)

    targets, paid = resolve_pair_targets(messages, [1, 0], query, cancel_redundant=True)
    assert calls == paid == [1, 0]
    assert torch.equal(targets, messages[[1, 0]].flip(1))


def test_all_equal_pairs_need_no_queries():
    messages = torch.tensor([[2, 2], [3, 3]])

    def forbidden(index):
        raise AssertionError(f"Unexpected query {index}")

    targets, paid = resolve_pair_targets(messages, [0, 1], forbidden, cancel_redundant=True)
    assert paid == []
    assert torch.equal(targets, messages)


@pytest.mark.parametrize("indices", [[0, 0], [0, 2], [-1], [True], [1.5]])
def test_invalid_proposals_fail_before_any_provider_call(indices):
    def forbidden(index):
        raise AssertionError(f"Unexpected query {index}")

    with pytest.raises(ValueError):
        resolve_pair_targets(
            torch.tensor([[0.0, 0.0], [0.0, 1.0]]),
            indices,
            forbidden,
            cancel_redundant=True,
        )


def test_inconsistent_paid_response_is_rejected():
    with pytest.raises(ValueError):
        resolve_pair_targets(
            torch.tensor([[0.0, 1.0]]),
            [0],
            lambda _: torch.tensor([1.0, 1.0]),
            cancel_redundant=True,
        )


def test_reference_pays_for_equal_pairs_and_empty_proposals_are_supported():
    messages = torch.tensor([[1.0, 1.0]])
    calls = []

    def query(index):
        calls.append(index)
        return messages[index]

    targets, paid = resolve_pair_targets(messages, [0], query, cancel_redundant=False)
    assert calls == paid == [0]
    assert torch.equal(targets, messages)
    empty, paid = resolve_pair_targets(messages, [], query, cancel_redundant=True)
    assert empty.shape == (0, 2) and paid == []
