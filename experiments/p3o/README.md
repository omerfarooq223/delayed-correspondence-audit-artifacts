# Calibrated ongoing-provenance budget

Decision is STRENGTHEN THE CONDITIONAL COST CLAIM. All frozen primary criteria passed. The margins are narrow, and the shared initial supervision and exact estimator are essential to the claim.

## Selection and chronology

The validation rule selected exact marginalization with zero paid pair-origin queries. Each original updating arm received the same four rates and four calibration cohorts. Full and every original arm selected 0.02, so the primary common-rate and separately tuned comparisons coincide. A matched zero-query GeneralUPM baseline selected 0.005 with the same allowance. The selected primary policy was never replaced after confirmation.

The protocol was committed in 4ce1e34 and the original implementation in 0849378. Selected settings, comparison rates, exact reserved IDs and code were sealed in fa456ff before model outcomes on those groups. baseline_protocol_snapshot.md and provenance_note.md preserve the extra-baseline addendum and metadata-only manifest-path correction. The original design protocol and calibration are intact.

## Data, information and cost

All arms share 384 labelled SSC source recordings (291 speakers) and calibration on 735 labelled examples (196 speakers). Initial labelled supervision is an explicit requirement. Public numeric target messages continue to arrive one window later with pair membership. Zero ongoing queries means no extra origin disclosures.

Eight previously unevaluated SSC-training-archive cohorts reserve 1,381 recordings and 371 speakers disjoint from source and calibration. Each order retains 160 records per cohort and scores 128 after startup. Scored predictions represent 370 speakers. Three orders reuse recordings. Eight cohorts are the uncertainty units, conditional on the common source initialization.

The complete-target reference already answers public equal pairs for free and queries only mixed pairs. It made 798 requests across 24 replays. Counts are simulated provider calls, without measured monetary, human-time or energy cost.

## Complete comparison

| Learner | Selected rate | Mean loss | Accuracy | Paid origin calls |
|---|---:|---:|---:|---:|
| full | 0.02 | 0.465691 | 83.50% | 798 |
| exact_0 | 0.02 | 0.470293 | 83.46% | 0 |
| exact_1 | 0.02 | 0.467079 | 83.30% | 192 |
| exact_2 | 0.02 | 0.466303 | 83.46% | 381 |
| exact_entropy | 0.02 | 0.469096 | 83.46% | 192 |
| exact_variance | 0.02 | 0.467803 | 83.50% | 192 |
| upm_1 | 0.02 | 0.473435 | 83.40% | 192 |
| frozen | — | 0.481124 | 81.58% | 0 |
| GeneralUPM zero, matched information | 0.005 | 0.477787 | 82.03% | 0 |

Means give each cohort equal weight after averaging three orders. GeneralUPM zero at the common 0.02 rate has loss 0.478075, versus 0.477787 at its selected rate. The primary comparisons coincide under both rate rules and provide one confirmation, not two independent replications.

## Every frozen primary criterion

| Criterion | Requirement | Observed | Outcome |
|---|---|---|---|
| Excess loss versus efficient complete targets | One-sided 95% t upper bound <0.01 | Mean +0.004603, upper 0.008881 | Pass |
| Utility versus source-trained freezing | Gain >=0.01, >=6/8 positive, two-sided lower bound >0 | +0.010831, 6/8, interval [0.000793,0.020869] | Pass |
| Discrimination | Accuracy >=70% | 83.46% | Pass |
| Ongoing query saving | >=50% versus efficient complete targets | 798 to zero, 100% | Pass |
| Software and information | Finite scores, correct budgets, changing trainable weights | Verified | Pass |

The 0.01 margin corresponds approximately to a 1% tolerated ratio of geometric mean assigned-target probabilities. It does not guarantee an accuracy difference bound. The scale comes from the earlier speech-policy practical threshold and was specified before this confirmation.

## All cohort contrasts

| Cohort | Frozen minus selected | Selected minus complete targets |
|---|---:|---:|---:|
| 0 | +0.020388 | -0.002632 |
| 1 | +0.017522 | +0.007190 |
| 2 | -0.001060 | +0.009958 |
| 3 | +0.008966 | +0.001073 |
| 4 | +0.019771 | -0.005225 |
| 5 | +0.003594 | +0.013653 |
| 6 | -0.008399 | +0.005948 |
| 7 | +0.025865 | +0.006857 |

Two cohorts worsened relative to freezing, and one exceeded the 0.01 loss margin. The confidence calculation is a descriptive mean-risk t model over eight streams. Its upper bound is close to the margin, and the mean gain clears its floor by only 0.000831 nats. Do not claim universal equivalence or a large robust learning effect.

## Relation to earlier results

The P3L cold-start failures and P3M 0.02-nat learning-screen failure remain unchanged. P3O tests a separately frozen cost-tolerance question for a source-trained learner, using the earlier 0.01 speech-policy scale. It does not retrospectively pass the earlier gate.

Exact likelihood, pure-bag inference and validation-based budget choice have established precedents. The evidence supports this operating point in an online trainable SNN. It establishes no new estimator, adaptive-ranking advantage or overall state of the art. The one- and two-query results are secondary cost-quality context and cannot replace the selected primary policy after outcomes.

## Reproduction

~~~sh
uv run --locked --with h5py==3.15.1 python scripts/run_p3o_budget.py calibration /tmp/p3o-calibration.json
uv run --locked --with h5py==3.15.1 python scripts/run_p3o_budget.py evaluation /tmp/p3o-evaluation.json
uv run --locked --with h5py==3.15.1 python scripts/run_p3o_upm_zero.py calibration /tmp/p3o-upm-calibration.json
uv run --locked --with h5py==3.15.1 python scripts/run_p3o_upm_zero.py evaluation /tmp/p3o-upm-evaluation.json
uv run --locked --with h5py==3.15.1 python -m pytest -q
~~~

All 396 calibration and 240 confirmation trajectories reproduced byte for byte. The 252-trajectory P3N cancellation audit also reproduced exactly. Tests passed 349 with one CUDA availability skip. The zero-query regression changes hidden assignments while preserving public messages and verifies identical post-update parameters. Dataset hashes, labels, mean losses, updates and paid-query budgets were checked. No GPU result was used.

The reserved groups are now consumed and cannot become untouched confirmation for a retuned method. Stop after this pilot.
