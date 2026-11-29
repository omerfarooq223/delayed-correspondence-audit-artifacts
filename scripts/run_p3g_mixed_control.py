"""Budget-matched mixed-label random baseline for the frozen P3F SNN."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from run_p3f_snn import DEV, EVAL, SEEDS, digest, read, stream, trajectory

ROOT = Path("experiments/p3g")


def mixed_schedule(messages, priority):
    schedules = []
    for values, tie in zip(messages[:-2], priority[:-2], strict=True):
        equal = (values[:, 0] == values[:, 1]).numpy()
        chosen = np.lexsort((tie, equal))[:2].tolist()
        assert len(set(chosen)) == 2
        assert sum(not equal[i] for i in chosen) == min(2, int((~equal).sum()))
        schedules.append(chosen)
    return schedules


def execute():
    freeze = json.loads((ROOT / "freeze.json").read_text())
    for path, expected in freeze["sha256"].items():
        assert digest(path) == expected, path
    base = Path("experiments/p3f")
    rate = json.loads((base / "evaluation_freeze.json").read_text())["rate"]
    archive = json.loads((base / "evaluation.json").read_text())["rows"]
    prior = {(r["speaker"], r["seed"], r["method"]): r for r in archive}
    rows = []
    for speaker, x, y in read(DEV + EVAL):
        for seed in SEEDS:
            data = stream(x, y, seed)
            _, _, messages, priority = data
            schedule = mixed_schedule(messages, priority)
            mixed = trajectory(data, seed, "upm_transplant", rate, source=schedule)
            assert mixed["schedule"] == schedule
            mixed["method"] = "upm_mixed_random"
            arms = [mixed]
            for method in ("upm_random", "upm_variance"):
                row = trajectory(data, seed, method, rate)
                if speaker in EVAL:
                    archived = prior[speaker, seed, method]
                    np.testing.assert_allclose(
                        row["losses"], archived["losses"], atol=1e-12, rtol=0
                    )
                    assert row["schedule"] == archived["schedule"]
                arms.append(row)
            if speaker in EVAL:
                arms.append(prior[speaker, seed, "upm_transplant"])
            for row in arms:
                equal = messages[:, :, 0] == messages[:, :, 1]
                purchased_mixed = sum(
                    int((~equal[j, chosen]).sum()) for j, chosen in enumerate(row["schedule"])
                )
                rows.append(
                    {
                        "speaker": speaker,
                        "seed": seed,
                        **row,
                        "mixed_purchases": purchased_mixed,
                        "purchases": 2 * len(schedule),
                    }
                )
    summaries = {}
    for label, speakers in (("development", DEV), ("reused_validation", EVAL)):
        per_speaker = {}
        for speaker in speakers:
            selection = [r for r in rows if r["speaker"] == speaker]
            by_arm = {(r["seed"], r["method"]): r["loss"] for r in selection}
            arms = list(dict.fromkeys(r["method"] for r in selection))
            record = {
                "means": {
                    arm: float(np.mean([by_arm[seed, arm] for seed in SEEDS])) for arm in arms
                }
            }
            contrasts = [
                ("upm_mixed_random", "upm_variance"),
                ("upm_random", "upm_mixed_random"),
            ]
            if speaker in EVAL:
                contrasts.append(("upm_mixed_random", "upm_transplant"))
            for a, b in contrasts:
                values = [by_arm[seed, a] - by_arm[seed, b] for seed in SEEDS]
                record[f"{a}_minus_{b}"] = {
                    "mean": float(np.mean(values)),
                    "order_range": [min(values), max(values)],
                }
            per_speaker[str(speaker)] = record
        summaries[label] = per_speaker
    return {"rows": rows, "summaries": summaries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with args.output.open("x") as out:
        json.dump(execute(), out, indent=2, allow_nan=False)
        out.write("\n")
