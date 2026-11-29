# Claim verification

Reviewed source is paper/origin_ambiguity_reviewed.tex. The original six-page PDF at 93017dc, the later eight-page PDF and corresponding source were inspected. The final source-only continuation is newer than the PDFs and ZIP. Its rendering and final page count remain unverified by instruction.

## Claim-to-evidence ledger

| Manuscript location | Claims and source | Verification and scope |
|---|---|---|
| Introduction and historical online table | P1 development gaps, P2A five validation contrasts, losses, intervals and origin MAP | outputs/pivot_p1a, outputs/pivot_p1b and outputs/pivot_p2a/summary.json. Cross-checked against historical reports. Twenty seeds per task, generator replication only. |
| Historical proxy screen | 0.22531 to 0.22559, 13 positive P1A seeds, 0.10/15-of-20 conjunction | Recomputed the two mean correlations from seed rows. Historical P2A failed. The threshold is unchanged. |
| P2C screen | 0.000859 interaction versus 0.005, 0.001065 continued effect versus 0.001 | outputs/pivot_p2c/summary.json and original protocol. Mean continued effect recomputed. The conjunction failed. |
| Controlled factorial | 72 cells, 32 nested states, 2304 rows, structural equivalence, radius effects and proxy screens | experiments/p3b/factorial.jsonl and factorial_summary.json, scripts/run_p3b_factorial.py. Fresh reconstruction was done in P3C. Current audit checks preserved hashes and summary mapping. |
| Pooled and conditioned proxy table | 0.418 to 0.183 and 0.403 to 0.102, descriptive intervals and evaluator gap | experiments/p3c/strata.json. Current reanalysis reproduced byte for byte. Four-state within-cell ranks are retrospective and imprecise. |
| Teaching-law intervention | -0.01443 to +0.03108, paired shift and expected-loss check | experiments/p3c/teaching.json. Current rerun reproduced byte for byte. States and futures reused across laws. |
| Fresh horizon | 32 seeds, seven later updates, early/late signed and expected losses | experiments/p3d/horizon.json. Current rerun reproduced byte for byte. Same generator and one cell. |
| Fixed-front-end SHD | Four speakers, inventories, scored counts, tag counts, 2x2 estimator/schedule losses and contrasts | experiments/p3/results/results.jsonl.gz and experiments/p3c/shd.json. Recomputed all 408 original loss rows with archive audit. Crossed summaries match reports. |
| Inventory sensitivity and own-state selector | Original-floor subset, adaptive loss, overlap 97/108 and incremental -0.00103 | experiments/p3e/review.json. Development-only reused recordings. Full own-state replay was reproduced in the earlier execution record, not rerun against raw recordings in this audit. |
| Recurrent validation table | All seven methods, per-speaker and overall means, step selection and changes | experiments/p3f/development.json, evaluation.json and experiments/p3g/results.json. Recomputed means from per-order losses and checked mean archived per-prediction loss. |
| Public-label control | Four speaker gains and 0.04764 filter advantage, 0.00489 increment | experiments/p3j/results.json. Checked archived losses. Prior byte-identical replay documented in README. Objective changes worsened all absolute losses at the same step. |
| Final SHD transfer | 0.50934, 0.40630, 0.40297 and contrasts 0.10303/0.00333 | experiments/p3h/results.json. Recomputed equal-speaker means after within-speaker averaging. Two speaker units. |
| Final SHD timing and accuracy | 0.005/0.019/10.274 ms and 75.35/86.20/86.46 percent | Archived selection measurements and per-prediction losses. Timing is implementation-specific. Accuracy is a secondary post-outcome derivation at threshold 0.5. |
| Initial-step sweep | 32 fresh seeds, 10 steps, two laws, signed losses and Taylor coefficients | experiments/p3k/results.json. Full CPU run and byte-identical repeat. All distance/zero-step/finite checks pass. Subsequent steps held at 0.2. |
| Mathematics and training details | Logistic score gap, posterior-weighted covariance, exact likelihood and GeneralUPM soft-target terms | Source definitions in pivot_p3.py and run_p3f_snn.py. Standard identities correctly attributed. The Taylor statement concerns frozen expected loss and follows ordinary differentiation. |

The decimal locator check matched 162 of 182 unique outcome-sized decimal tokens directly to archived scalars in the pre-sweep source. Remaining tokens include configured retention and derived means. This text-search count is only a source locator, not a semantic proof. scripts/verify_p3d_claims.py explicitly recomputes 14 derived claims, including the unmatched principal recurrent means, final means and historical correlations. docs/p3d_claim_checks.json records those checks.

## Information and independence audit

Single-update forks hold future inputs and outcomes fixed. Continued forks include later updates and have a different estimand. Teaching-law contrasts change the assignment-generating law. Fixed-schedule contrasts keep purchased labels fixed across estimators. Own-state policy contrasts allow purchases to change through learner state. These questions are not interchangeable.

Speaker means average six orders before equal-speaker averaging. Orders reuse recordings and cannot supply independent-speaker confidence. Two-speaker transfer passes a declared descriptive margin and direction rule, without establishing population reliability or equivalence of ranking and filtering.

The fixed-front-end and recurrent models use different representations. A shared step count does not equal a shared gradient-computation budget, nor does a common rate optimize each objective fairly. The paper claims fixed-configuration contrasts.

## Integrity and chronology

All 21 historical-integrity files and all 28 P3 package files matched. The current P3B-P3K freezes matched their recorded files. The implementation freeze intentionally points to an earlier pilot implementation, preserved byte for byte in experiments/p3/archive/pilot_v1.py. The initial P3E freeze points to a runner before a documented lint-only adjustment. Its earlier bytes are not independently recovered here, so its historical byte identity cannot be newly certified. The final P3E freeze matches.

M4D, P2E and R5A external archive checksums all passed. Git fsck passed. Those snapshots predate later work and do not back up this new source by themselves. No historical threshold, result or protocol was edited.

The inventory amendment has hashes and a local narrative but lacks a pre-outcome commit. Hashes verify preserved content, not external temporal precedence. The present archival commit is after outcomes. It cannot retroactively preregister any experiment.
