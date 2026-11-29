# P3 — original manuscript strengthening pilot

Decision: **REVISE-SCOPE**. Stop after this bounded CPU pilot. No GPU, Kaggle,
validation, held-out execution, outreach, push, merge or submission.

Read [thesis](../../docs/p3/research_thesis.md), [frozen protocol](../../docs/p3/frozen_protocol.md),
[inventory amendment](../../docs/p3/inventory_amendment.md),
[results](../../docs/p3/baseline_comparison_results.md),
[adversarial decision](../../docs/p3/scientific_decision.md), and
[manuscript map](../../docs/p3/manuscript_revision_map.md).
[Study A specification](../../docs/p3/study_a_execution_spec.md) is unexecuted.

## Reproduce only the archived analysis

From repository root with Python 3.12 and uv:

```sh
uv sync --locked
uv run --locked python scripts/summarize_p3.py experiments/p3/results/results.jsonl.gz > /tmp/p3-summary.json
cmp /tmp/p3-summary.json experiments/p3/results/baseline_summary.json
uv run --locked pytest -q tests/test_pivot_p3.py
```

This uses stored authorized predictions and does not access any spike or protected data.
The archive has all 408 run rows, per-prediction probabilities, targets and recording
IDs, update magnitudes, purchased groups and fork outcomes. Timing is measured and
not deterministic. Tuning has three equal learning-rate trials per training method,
on speakers 0/1 only. `data_access.json` enumerates all labels/spikes accessed by the
successful run; reserved groups occur only in metadata. The failed inventory attempt
read the same authorized six speakers and performed zero model updates.

## Reproduce the executed model pilot

```sh
uv run --locked python scripts/p3_download_shd.py --directory data/p3-fresh
uv run --locked --with h5py==3.15.1 python -m contextsurvival_snn.evaluation.pivot_p3 --data data/p3-fresh/shd_train.h5 --output outputs/p3/fresh-reproduction
uv run --locked python scripts/summarize_p3.py outputs/p3/fresh-reproduction/results.jsonl > /tmp/p3-reproduced-summary.json
```

The downloader fetches only the official 125 MiB train archive, verifies the published
MD5 before extraction, and refuses to replace an existing extracted file. Read SHD
attribution/license in `data_provenance.json` and the thesis. Expected optional
runtime: h5py 3.15.1, numpy 2.x (the existing project lock supplies NumPy). No GPU is
required; no unexecuted GPU result or Kaggle notebook is presented. Model run cap
600 seconds, downloader cap 1200 seconds; the executed model run took about 5.24 seconds.
Recordings and spikes remain in ignored `data/`; the small compressed prediction
archive is reviewable without them.

The entrypoint verifies both original protocol hashes and the P3-1a amendment/source
hashes, and refuses to overwrite an output directory. `archive/pilot_v1.py` is a
historical snapshot of the implementation that stopped, not an executable entrypoint.
The original freeze and stop are preserved. The `study_a_freeze.json` is a prospective
freeze only for the unexecuted A design, recorded after B/C; it must never be described
as part of the pre-B/C model freeze. No archived historical threshold is replaced.

A second execution reproduced all 408 rows and tuning selections exactly after removing
only selection/update timing. The summary script independently recalculates losses
from probabilities and enforces tag totals, recording uniqueness and future-scored
update placement. Tests numerically differentiate independently written loss formulas
for all four estimators and verify delayed prediction effects and replay isolation.

## Artifact map

- `protocol.json`, `freeze_manifest.json`: original P3-1 design freeze.
- `implementation_freeze.json`, `archive/pilot_v1.py`: original checked implementation.
- `initial_stop.json`: original inventory stop before any model outcome.
- `protocol_v1a.json`, `amendment_freeze.json`: disclosed pre-model inventory amendment.
- `results/`: complete successful pilot and analysis artifacts.
- `historical_integrity.json`: all 21 historical P2D hash checks passed.
- `verification.json`, `artifact_manifest.json`: final checks and P3 artifact hashes.

No existing tracked manuscript, branch, historical result or backup was replaced.
