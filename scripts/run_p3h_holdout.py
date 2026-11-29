"""Run the frozen final SHD speaker comparison on CPU."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import run_p3f_snn as snn
import torch
from run_p3g_mixed_control import mixed_schedule

ROOT = Path("experiments/p3h")
SPEAKERS = (10, 11)
METHODS = ("random", "mixed_random", "variance")


def run_arm(data, seed, rate, method):
    _, _, messages, priorities = data
    selection_ns = 0
    original = snn.choose

    def timed_choose(*args):
        nonlocal selection_ns
        start = time.process_time_ns()
        result = original(*args)
        selection_ns += time.process_time_ns() - start
        return result

    if method == "variance":
        with patch.object(snn, "choose", timed_choose):
            result = snn.trajectory(data, seed, "upm_variance", rate)
    else:
        start = time.process_time_ns()
        if method == "mixed_random":
            schedule = mixed_schedule(messages, priorities)
        else:
            schedule = [np.argsort(row)[:2].tolist() for row in priorities[:-2]]
        selection_ns = time.process_time_ns() - start
        result = snn.trajectory(data, seed, "upm_transplant", rate, source=schedule)
        assert result["schedule"] == schedule
    assert len(result["schedule"]) == len(messages) - 2
    purchases = sum(len(row) for row in result["schedule"])
    assert purchases == 2 * len(result["schedule"])
    mixed = messages[:, :, 0] != messages[:, :, 1]
    mixed_purchases = sum(int(mixed[j, row].sum()) for j, row in enumerate(result["schedule"]))
    return {
        **result,
        "method": method,
        "purchases": purchases,
        "mixed_purchases": mixed_purchases,
        "selection_cpu_ns": selection_ns,
    }


def summarize(rows):
    per_speaker = {}
    contrasts = {}
    for speaker in SPEAKERS:
        group = [row for row in rows if row["speaker"] == speaker]
        per_speaker[str(speaker)] = {
            m: float(np.mean([r["loss"] for r in group if r["method"] == m])) for m in METHODS
        }
    for a, b in (("random", "mixed_random"), ("mixed_random", "variance"), ("random", "variance")):
        group_stats = {}
        for speaker in SPEAKERS:
            index = {
                (row["seed"], row["method"]): row["loss"]
                for row in rows
                if row["speaker"] == speaker
            }
            diffs = [index[seed, a] - index[seed, b] for seed in snn.SEEDS]
            group_stats[str(speaker)] = {
                "mean": float(np.mean(diffs)),
                "order_range": [min(diffs), max(diffs)],
            }
        means = [entry["mean"] for entry in group_stats.values()]
        overall = float(np.mean(means))
        contrasts[f"{a}_minus_{b}"] = {
            "mean": overall,
            "speaker": group_stats,
            "passes": overall >= 0.01 and all(m > 0 for m in means),
        }
    selection = {}
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        windows = sum(len(r["schedule"]) for r in group)
        selection[method] = {
            "cpu_ms_per_window": sum(r["selection_cpu_ns"] for r in group) / (1e6 * windows),
            "mixed_purchases": sum(r["mixed_purchases"] for r in group),
            "purchases": sum(r["purchases"] for r in group),
        }
    return {
        "rows": rows,
        "per_speaker": per_speaker,
        "contrasts": contrasts,
        "selection": selection,
    }


def execute():
    freeze = json.loads((ROOT / "freeze.json").read_text())
    assert tuple(freeze["speakers"]) == SPEAKERS
    for path, expected in freeze["sha256"].items():
        assert snn.digest(path) == expected, path
    rate = json.loads(Path("experiments/p3f/evaluation_freeze.json").read_text())["rate"]
    assert rate == 1.0
    rows = []
    for speaker, x, y in snn.read(SPEAKERS):
        for seed in snn.SEEDS:
            data = snn.stream(x, y, seed)
            for method in METHODS:
                rows.append(
                    {
                        "speaker": speaker,
                        "inventory": len(y),
                        "seed": seed,
                        **run_arm(data, seed, rate, method),
                    }
                )
    return summarize(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with args.output.open("x") as f:
        json.dump(execute(), f, indent=2, allow_nan=False)
        f.write("\n")
