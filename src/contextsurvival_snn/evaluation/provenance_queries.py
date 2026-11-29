"""Resolve proposed pair targets using public equality before paid provenance."""

from collections.abc import Callable, Sequence

import torch


def resolve_pair_targets(
    messages: torch.Tensor,
    proposed: Sequence[int],
    query: Callable[[int], torch.Tensor],
    *,
    cancel_redundant: bool,
) -> tuple[torch.Tensor, list[int]]:
    """Return targets in proposal order and the actual paid pair indices.

    Public messages contain both labels of each completed pair. The provider
    returns those labels in prediction order. This routine does not determine
    physical origin for equal labels or change the caller's proposal schedule.
    """
    if messages.ndim != 2 or messages.shape[1] != 2 or not torch.isfinite(messages).all():
        raise ValueError("Messages must be a finite pair-label matrix")
    indices = list(proposed)
    if (
        any(not isinstance(i, int) or isinstance(i, bool) for i in indices)
        or len(set(indices)) != len(indices)
        or any(i < 0 or i >= len(messages) for i in indices)
    ):
        raise ValueError("Proposals must be unique valid integer pair indices")
    targets, paid = [], []
    for index in indices:
        if cancel_redundant and bool(messages[index, 0] == messages[index, 1]):
            target = messages[index].detach().clone()
        else:
            target = (
                torch.as_tensor(query(index), dtype=messages.dtype, device=messages.device)
                .detach()
                .clone()
            )
            if target.shape != (2,) or not torch.equal(
                target.sort().values, messages[index].sort().values
            ):
                raise ValueError("Provider targets must match the public pair labels")
            paid.append(index)
        targets.append(target)
    resolved = torch.stack(targets) if targets else messages.new_empty((0, 2))
    return resolved, paid
