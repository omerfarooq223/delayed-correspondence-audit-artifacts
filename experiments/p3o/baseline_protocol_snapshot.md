# P3O — calibrated ongoing provenance budget

## Motivation and scope

P3M remains a failed 0.02-nat incremental-learning screen. P3N subsequently tested a different operational question and established exact target/trajectory preservation when public equal-label answers replace paid queries. In the reused P3N streams, sparse exact-likelihood updates were close to full supervision in loss. This motivates a new prospective cost-versus-prediction test. The questions and criteria below are frozen before its new validation comparisons and before any model outcome on the reserved speaker groups.

The proposed operational policy is a calibration-selected cap of zero, one or two paid origins per completed eight-pair window, with public equal-label targets supplied free and exact marginalization for unresolved pairs. This uses established LLP and active-learning concepts. No new theorem, estimator, or universal acquisition-optimality claim.

The task is maintaining useful prediction after shared source training and labelled calibration while reducing ongoing provenance requests. It does not reclassify P3M as passing, establish cold-start learning, or count the initial source and calibration labels as free.

## Fixed data, initial state and update rule

Reuse the P3M source set (384 labelled recordings, 291 speakers), its 735 labelled validation recordings (four streams, 196 speakers), and its sealed eight held-out training-archive streams (1381 recordings, 371 speakers). Validation outcomes have been consumed by P3M and P3N and serve as development/calibration. The eight reserved groups have no model outcomes. Use their original count-balanced assignment and fixed IDs. No regrouping, extra records or new held-out classes.

Use P3M's recurrent SNN, preprocessing, eight source-training Adam epochs, 16-record windows, one-window feedback delay, norm clipping 1.0, decay 0.0001 and four-window replay. Seeds 35101-35103. Score prequential log loss after 32 startup predictions. The same source initialization, prediction stream, public labels/timing and training-update counts apply across policies.

Publicly determined equal pairs use supervised loss in every arm. The efficient full-supervision reference buys origins only for mixed-label pairs and recovers the complete target vector. The proposed exact-0/1/2 policies select uniformly from mixed pairs up to the paid cap; unresolved mixed pairs use exact likelihood. If fewer mixed pairs exist, buy fewer tags.

Strong comparisons at paid cap one are exact assignment entropy, exact conditional score variance and public-normalized GeneralUPM with mixed-label random. Include frozen source-trained predictions. Entropy and variance never query equal-label pairs. All selectors use only current public information. No expected-risk selector is claimed or evaluated in this bounded test. Thus no assertion of superiority over all acquisition methods is permitted.

## Equal tuning and calibration rule

Every updating arm receives rates {0.005,0.02,0.08,0.32}, three calibration orders and four groups, with no further optimizer search. Select each arm's lowest equal-group validation loss, ties within 1e-12 favoring smaller rate. The tagged-selected rate defines the common-rate comparison. Report both separately tuned and common-rate results.

Candidate budget policies are exact-0, exact-1 and exact-2, in increasing paid-cap order. Choose the first candidate satisfying all of the following on calibration under both rate-comparison rules:

- Mean frozen-minus-candidate loss >=0.01 nats and positive means in at least three of four groups.
- Mean accuracy >=0.70.
- For candidate-minus-efficient-full loss, the one-sided descriptive 95% t upper bound across four group means (df 3, critical value 2.353363435) is <0.01 nats.

If none qualifies, stop before held-out model outcomes. No threshold relaxation, extra pretraining or new horizons. The 0.01 scale is the paper's earlier speech-policy practical threshold. The noninferiority margin defines tolerated predictive cost for ongoing metadata savings, rather than the different P3M 0.02 incremental-learning objective.

Freeze the selected budget, every rate, source/model hashes and held-out IDs in a local commit before test outcomes. No selection based on test results.

## Independent primary claim

On the eight reserved streams, evaluate the selected policy, efficient full supervision, no updates, exact-0/1/2, entropy-one, variance-one and GeneralUPM-one. Reuse duplicate settings, with source state reset for every group/order. Three orders reuse recordings; average orders within group and give eight groups equal weight.

A credible useful-budget claim requires every condition below under both common-rate and separately tuned comparisons:

1. Selected-minus-efficient-full loss has descriptive one-sided 95% t upper bound <0.01, df 7 and critical value 1.894578605.
2. Frozen-minus-selected mean loss is >=0.01, positive in at least six of eight groups, with the two-sided descriptive 95% t lower endpoint above zero (critical value 2.364624251).
3. Selected mean accuracy >=0.70.
4. Actual paid provider calls are at least 50% lower than the already efficient full reference, which itself cancels all publicly answered requests.
5. Finite scores, correct budgets, nonzero input and recurrent changes for updating runs, and no information-leakage failure.

Report the full group's losses, accuracies, source/pretraining cost, calibration-label count, online query counts, exact prediction-update counts and measured selection time. All numeric label messages continue to arrive; lower origin-query cost does not mean fewer target messages or a measured reduction in human time/energy.

The hypothesis concerns a single calibration-selected policy. Exact-0/1/2, entropy, variance and GeneralUPM are required context, without post-test winner replacement. Report each comparator and its cost. An unplanned best-arm or ranking-superiority claim is forbidden. Any failed primary condition keeps the broad practical claim unsupported.

## Limits and stop

Calibration: at most 4 groups x 3 orders x (7 updating arms x 4 rates + frozen) = 348 trajectories. Test: at most eight groups x three orders x (seven updating arms x two rates + frozen) = 360. No new architectures, classes, delays, samples or tag budgets. No GPU assumed. At most four hours CPU plus one deterministic reproduction per stage, timings excluded. Stop on failed freezes, nonfinite predictions, budget violations, or insufficient calibration. Preserve all historical failed gates and report every missed independent condition.

This test broadens the operational cost claim only if its primary conditions pass. Even a pass leaves novelty inherited from LLP and scope limited to a source-trained binary speech task with imposed feedback correspondence.

## Pre-confirmation matched-information baseline

Calibration selected exact-0 before any reserved-group model outcome. Add GeneralUPM-0 as a secondary matched-information baseline, using the same public-equal normalization, source data and four-rate allowance on validation. Freeze its chosen rate before test evaluation. This baseline cannot change the selected primary policy, the primary criteria or the budget-calibration result. Preserve the original seven-arm calibration. Its at-most-48 additional calibration and at-most-48 test trajectories serve estimator attribution at zero paid cost. Report it even if it performs better than the selected exact policy.
