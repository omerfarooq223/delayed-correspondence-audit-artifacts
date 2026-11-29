"""Unqueried physical assignments must not affect the zero-query learner."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch


def test_zero_query_updates_ignore_hidden_assignments(monkeypatch):
    pytest.importorskip("h5py")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_p3o_budget as budget
    from run_p3f_snn import Model, stream

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    generator = np.random.default_rng(71)
    features = torch.tensor(np.log1p(generator.poisson(0.5, (64, 40, 70))) / 3, dtype=torch.float32)
    targets = torch.tensor(generator.integers(0, 2, 64), dtype=torch.float32)
    data = stream(features, targets, 35101)
    alternate = (data[0], data[1].flip(2), data[2], data[3])
    states = []
    original_step = torch.optim.SGD.step

    def traced_step(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        digest = hashlib.sha256()
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                digest.update(parameter.detach().numpy().tobytes())
        states.append(digest.hexdigest())
        return result

    monkeypatch.setattr(torch.optim.SGD, "step", traced_step)
    try:
        initial = Model(35101)
        first = budget.trajectory(initial, data, "exact_0", 0.02)
        first_states = states.copy()
        states.clear()
        second = budget.trajectory(initial, alternate, "exact_0", 0.02)
        assert first_states == states
        assert first["query_count"] == second["query_count"] == 0
        assert first["parameter_change"] == second["parameter_change"]
    finally:
        torch.set_num_threads(previous_threads)
