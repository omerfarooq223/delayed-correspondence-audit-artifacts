"""Development-only control for supervised credit on publicly resolved pairs."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import run_p3f_snn as snn
import torch
import torch.nn.functional as F
from run_p3g_mixed_control import mixed_schedule

ROOT = Path("experiments/p3j")
ARMS = ("random", "mixed_random", "variance")


def public_bag_loss(logits, messages, estimator):
    assert estimator == "upm"
    aggregate = ORIGINAL(logits, messages, estimator)
    resolved = messages[:, 0] == messages[:, 1]
    supervised = F.binary_cross_entropy_with_logits(logits, messages, reduction="none").mean(1)
    return torch.where(resolved, supervised, aggregate)


ORIGINAL = snn.bag_loss


def run():
    freeze = json.loads((ROOT / "freeze.json").read_text())
    for path, expected in freeze["sha256"].items():
        assert snn.digest(path) == expected, path
    old = json.loads(Path("experiments/p3g/results.json").read_text())["rows"]
    archived = {(r["speaker"], r["seed"], r["method"]): r for r in old}
    rows = []
    for speaker, x, y in snn.read(snn.DEV):
        for seed in snn.SEEDS:
            data = snn.stream(x, y, seed)
            schedule = mixed_schedule(data[2], data[3])
            for objective, score in (("original", ORIGINAL), ("public", public_bag_loss)):
                with patch.object(snn, "bag_loss", score):
                    for arm in ARMS:
                        method = "upm_transplant" if arm == "mixed_random" else f"upm_{arm}"
                        row = snn.trajectory(data, seed, method, 1.0, source=schedule)
                        if objective == "original":
                            ref = archived[speaker, seed, f"upm_{arm}"]
                            assert row["schedule"] == ref["schedule"]
                            np.testing.assert_allclose(
                                row["losses"], ref["losses"], atol=1e-12, rtol=0
                            )
                        rows.append(
                            {
                                **row,
                                "speaker": speaker,
                                "seed": seed,
                                "method": arm,
                                "objective": objective,
                            }
                        )
    per_speaker = {}
    for speaker in snn.DEV:
        per_speaker[str(speaker)] = {
            objective: {
                arm: float(
                    np.mean(
                        [
                            r["loss"]
                            for r in rows
                            if r["speaker"] == speaker
                            and r["objective"] == objective
                            and r["method"] == arm
                        ]
                    )
                )
                for arm in ARMS
            }
            for objective in ("original", "public")
        }
    contrasts = {}
    for objective in ("original", "public"):
        for a, b in (("random", "mixed_random"), ("mixed_random", "variance")):
            d = [m[objective][a] - m[objective][b] for m in per_speaker.values()]
            mean = float(np.mean(d))
            contrasts[f"{objective}_{a}_minus_{b}"] = {
                "speaker_gains": d,
                "mean": mean,
                "passes": mean >= 0.01 and sum(v > 0 for v in d) >= 3,
            }
    return {"rows": rows, "per_speaker": per_speaker, "contrasts": contrasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with args.output.open("x") as f:
        json.dump(run(), f, indent=2, allow_nan=False)
        f.write("\n")
