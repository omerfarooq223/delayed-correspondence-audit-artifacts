# P3 baseline comparisons — executed CPU pilot

P3-1 stopped at the data inventory gate. These results belong to the pre-model P3-1a amendment (minimum 48 recordings), with all scientific effect thresholds unchanged. Study A was designed but not executed. No GPU result is claimed.

Primary losses are means of speaker means, after averaging six seeds within each of four speakers. The four speakers are the uncertainty units; seeds resample the same recordings. Descriptive 95% t intervals use df=3 and are not confirmation. All training methods independently selected learning rate 1.0 from the same three-trial tuning grid.

| Method | Tags | Future loss (nats) | Descriptive 95% interval | Hard accuracy |
|---|---:|---:|---|---:|
| easy | 0 | 0.465605 | [0.385919, 0.545291] | 0.789 |
| easy_random | 108 | 0.480786 | [0.383092, 0.578481] | 0.807 |
| exact | 0 | 0.566258 | [0.489745, 0.642772] | 0.693 |
| exact_entropy | 108 | 0.541320 | [0.462443, 0.620198] | 0.722 |
| exact_predictive_kl | 108 | 0.498671 | [0.407426, 0.589915] | 0.776 |
| exact_random | 108 | 0.533752 | [0.444172, 0.623332] | 0.727 |
| exact_variance | 108 | 0.496316 | [0.404607, 0.588024] | 0.781 |
| frozen | 0 | 0.693147 | [0.693147, 0.693147] | 0.498 |
| pm | 0 | 0.573776 | [0.510809, 0.636744] | 0.690 |
| pm_random | 108 | 0.539523 | [0.460248, 0.618798] | 0.725 |
| tagged | 432 | 0.447591 | [0.354294, 0.540888] | 0.849 |
| upm | 0 | 0.436009 | [0.348076, 0.523942] | 0.822 |
| upm_random | 108 | 0.451963 | [0.348747, 0.555180] | 0.804 |

Tags are pair-origin requests across all 24 runs. Each paid window spends exactly 2 of 8 requests for budget policies; fully tagged spends 8. All 54 paid update opportunities have later scored predictions. Zero-tag versus paid-tag contrasts use different feedback information and are not allocation effects.

## Primary allocation contrasts

Positive comparator-minus-variance loss favors variance. The frozen allocation screen required at least 0.01 nats and positive differences in at least 3/4 speaker groups against **every** listed established comparator.

| Comparator | Difference | 95% interval | Positive groups | Pass |
|---|---:|---|---:|---|
| easy_random | -0.015529 | [-0.042604, +0.011546] | 1/4 | False |
| exact_entropy | +0.045005 | [+0.020777, +0.069233] | 4/4 | True |
| exact_predictive_kl | +0.002355 | [-0.005937, +0.010647] | 2/4 | False |
| exact_random | +0.037437 | [+0.025271, +0.049602] | 4/4 | True |
| pm_random | +0.043207 | [+0.022468, +0.063947] | 4/4 | True |
| upm_random | -0.044352 | [-0.071728, -0.016977] | 0/4 | False |

**Allocation gate FAILED.** Variance improves on random and entropy within the exact learner, but differs from predictive KL by only 0.002355 nats (2/4 groups positive). GeneralUPM with the same random-tag budget outperforms variance by 0.044352 nats, in all four groups. Common-rate exact-policy comparisons are identical because tuning independently selected the same rate. EasyLLP with random tags also has lower mean loss than variance. These do not support a differentiated allocation method.

## Recording groups and task feasibility

| Speaker | Authorized class recordings | Predictions/run | Primary predictions/run | Excluded tail/run | Updates/run | Frozen minus tagged |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 103 | 96 | 64 | 7 | 4 | 0.321605 |
| 3 | 58 | 48 | 16 | 10 | 1 | 0.178577 |
| 6 | 53 | 48 | 16 | 5 | 1 | 0.239385 |
| 7 | 86 | 80 | 48 | 6 | 3 | 0.242658 |

The task gate PASSED: mean frozen-minus-tagged loss 0.245556 nats, positive in 4/4 groups, above 0.02. Actual tagged weights changed at delivered updates; initial 32 predictions precede learning and are 0.5 for all methods. The reduction is task feasibility evidence, not a full SHD benchmark result. The shortest speakers have one scored future window.

## One-time disclosure replay

Forks use the causal no-tag exact trajectory and one scheduled pair, without changing the parent. Thirty complete 32-decision forks are available across speakers 2 and 7 only; 15 have mixed labels. Speakers 3 and 6 have no eligible complete continuation horizon and are not assigned zero effects.

| Speaker | Frozen next16 anonymous-minus-single-tag loss | Continued next32 difference |
|---|---:|---:|
| 2 | 0.008437 | 0.008482 |
| 7 | 0.009788 | 0.010363 |

These small positive effects are conditional replay measurements on two recording groups. They neither validate a selection policy nor estimate the accumulated effect of repeatedly purchasing tags. Overlapping horizons and six reused-recording orders are dependent. No factorial change of the real-data generating distribution is made in B/C.

## Controls, costs and verification

All 24 structured-clock exact trajectories match fully tagged prediction probabilities exactly at the same learning rate. Numerical gradient checks independently verify exact likelihood, EasyLLP, GeneralUPM and PM. Paid disclosures occur only after public selection; every run preserves recording order, targets, delivery slots and update cadence across methods. No reserved speaker labels/spikes were read.

| Method | Selection seconds/update | Total update seconds, 24 runs |
|---|---:|---:|
| exact_random | 0.00000144 | 0.003769 |
| exact_entropy | 0.00004233 | 0.005890 |
| exact_variance | 0.00004227 | 0.005876 |
| exact_predictive_kl | 0.00020852 | 0.014876 |
| upm_random | 0.00000124 | 0.002761 |

Timing is CPU wall time for tiny batches, includes measurement overhead, and is descriptive. The 5.24-second first run includes feature extraction and tuning; download is separate. Predictive KL performs more selection computation; optimizer steps and tuning trials are matched, not wall time. GeneralUPM uses other public bags as references; all arms have access to these features and delivered counts. IID/population guarantees are not claimed for this finite speaker sequence and plug-in marginal estimate.

Independent rerun: all 408 result rows reproduce exactly after removing measured timing; tuning rows and selected rates match exactly. Archived predictions reproduce every primary and full-stream loss. Historical P2D manifest: all 21 files match. Full regression at this stage: 338 passed, one CUDA availability skip; lint/format checks passed.

Run artifacts are in `experiments/p3/results/`; regenerate the summary with `uv run --locked python scripts/summarize_p3.py experiments/p3/results/results.jsonl.gz`. Raw spike data remain in the ignored data cache; only authorized recording IDs and outcomes are archived.
