"""Matched zero-query GeneralUPM baseline, added before confirmation outcomes."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import run_p3o_budget as budget
import torch
from run_p3f_snn import stream
from run_p3l_stability import verify_freeze
from run_p3m_stability import RATES, SEEDS, load, pretrain

ROOT = Path("experiments/p3o")


def no_query(*_args):
    return []


def run(phase):
    verify_freeze(
        ROOT / ("baseline_repeat_freeze.json" if phase == "calibration" else "evaluation_freeze.json")
    )
    inventory = json.loads(Path("experiments/p3m/inventory.json").read_text())
    source_x, source_y = load(inventory["source"])
    partition = "validation" if phase == "calibration" else "heldout"
    groups = {g: load(spec) for g, spec in inventory["groups"][partition].items()}
    if phase == "calibration":
        rates = RATES
    else:
        base = json.loads((ROOT / "calibration.json").read_text())
        chosen = json.loads((ROOT / "upm_zero_calibration.json").read_text())["selected_rate"]
        rates = sorted({base["common_rate"], chosen})
    rows = []
    for seed in SEEDS:
        initial, _ = pretrain(source_x, source_y, seed)
        for group, (x, y) in groups.items():
            data = stream(x, y, seed)
            for rate in rates:
                with patch.object(budget, "proposals", no_query):
                    row = budget.trajectory(initial, data, "upm_0", rate)
                assert row["query_count"] == 0
                rows.append({"group": group, "seed": seed, **row})
    if phase == "calibration":
        candidates = [(budget.cell(rows, "upm_0", rate)["mean_loss"], rate) for rate in rates]
        best = min(v for v, _ in candidates)
        chosen = min(r for v, r in candidates if v <= best + 1e-12)
    return {"rows": rows, "selected_rate": chosen if phase == "calibration" else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("calibration", "evaluation"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = run(args.phase)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
