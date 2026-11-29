# Delayed Correspondence Audit — Research Artifacts

Code, protocols and recorded outcomes associated with:

**When Does Delayed Label Correspondence Matter? A Methodological Audit of Spike-Based Online Learning**

Muhammad Umar Farooq, Muhammad Soban and Daniyal Adeeb — University of Management and Technology, Lahore, Pakistan.

This repository is a focused release of an existing research archive, assembled on 30 November 2026. Its new release commits do **not** date the original experiments or constitute public preregistration. Original local commit metadata, frozen protocols, amendments and matching source snapshots are recorded in `provenance/`.

## Scope and results

The contribution is a controlled methodological audit of assignment uncertainty, update disagreement and signed future prediction loss. Exact marginalization, LLP objectives and Louis's identity are established methods.

- Teaching-label allocation reverses the effect of disclosure, replicated on 32 fresh synthetic streams.
- Pooled movement diagnostics weaken within matched experimental conditions.
- A calibrated source-trained binary speech-spike case satisfies its frozen mean-loss tolerance without additional origin queries.
- Its later equal-label-only comparison is inconclusive: exact-minus-pure benefit 0.00357 nats, descriptive 95% interval [−0.00088, 0.00801].
- Longer delays in the fixed horizon reduce both available updates and gains. Query elimination did not save CPU time in the measured Apple M2 profile.

Historical failed screens and later exploratory analyses are included. Post-review P3Q/P3R checks reuse consumed cohorts and add no independent confirmation. No general acquisition-policy, hardware-energy or natural-feedback-provenance advantage is claimed.

## Install and verify recorded evidence

Python 3.12 is required. The original project/package names are retained for frozen imports and manifests.

```sh
uv sync --locked
uv run --locked --with h5py==3.16.0 python scripts/verify_release.py
uv run --locked --with h5py==3.16.0 pytest -q
```

The evidence check uses recorded predictions, recomputes reported comparisons in a temporary directory, validates frozen-source snapshots. It does not download data or train models. The manuscript is not included. An optional `--manuscript` argument checks an external private TeX file without copying it here. CPU timing and memory measurements are descriptive, machine-specific outcomes.

## Reproduce model updates

`notebooks/reproduce_online_learning_audits.ipynb` is self-contained and includes the selected drivers, protocols and recording inventory. Run it in order with Internet enabled. A CPU session is sufficient; a GPU is unnecessary. It runs the equal-label-only comparison and the separately frozen delay/resource check. The notebook embeds its own source snapshot; results are written beneath its execution directory.

The raw SSC archives require about 1.35 GB of downloads and about 4.1 GB of storage including extraction. Source training and online replay are actual model updates; future losses are measured before their feedback arrives. All four ablation controls are rerun in the same environment. Do not retune on the consumed confirmation cohorts or describe a rerun as fresh independent evidence.

The original standalone drivers remain in `scripts/`. Historical freezes refer to exact original file versions: `provenance/freeze_path_audit.json` distinguishes current matches, archived source matches, alternate-path snapshots and externally downloaded data. An archived snapshot is not a silent replacement for a current driver. The P3O baseline path conflict is documented in `experiments/p3o/provenance_note.md`.

## Experiment and evidence map

| Paper component | Source and evidence |
| --- | --- |
| Historical P1A/P1B and failed P2A/P2C screens | `src/contextsurvival_snn/evaluation/pivot_p*.py`, `outputs/pivot_p*/`, `docs/pivot_p*.md` |
| Factorial study and conditioned diagnostics | `experiments/p3b/`, `experiments/p3c/` |
| Teaching-law replication and step-size sensitivity | `experiments/p3d/`, `experiments/p3k/` |
| Recurrent SHD, public-target and independent cold-start controls | `experiments/p3f/` through `experiments/p3l/` |
| Failed source-trained feasibility screen | `experiments/p3m/` |
| Query cancellation and calibrated budget case | `experiments/p3n/`, `experiments/p3o/` |
| Post-review equal-label-only ablation | `experiments/p3q/` |
| Post-review delay and CPU resource profile | `experiments/p3r/` |

Historical README files and decisions describe their original stage, not the present release status. The original unrelated CSE, optical-tracking, STARE, WISDM and other feasibility branches are excluded from this focused repository, and remain in the private research archive. Source proposals, backups, scheduling scripts, credentials, environments, raw recordings and model checkpoints are not distributed here.

## Data and availability

Raw SHD/SSC data are not redistributed. Download scripts use official Zenke Lab endpoints and record checksums and dataset attribution; see `experiments/p3/data_provenance.json` and `experiments/p3m/data_provenance.json`. Recording IDs, grouping rules, class counts and evaluated prediction outputs accompany the relevant studies. Code availability is distinct from a dataset license or a guarantee of generalization.

This public repository contains code, protocols and recorded evidence, not the manuscript. It is intended as a persistent reproducibility resource. The full research archive remains private. No paper submission or outreach has been performed. Release v1.1.0 supersedes the withdrawn v1.0.0 artifact tag after manuscript removal. Original experiment protocols and outcomes are unchanged.
