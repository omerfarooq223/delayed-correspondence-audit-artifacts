# P3N — exact trajectory preservation with fewer provenance queries

This is a post-outcome operational audit motivated by P3L-P3M. It is a new cost question, with no altered learning gate or acquisition-efficacy claim. P3M remains stopped. Its eight sealed speaker groups remain outside this study.

## Information contract and rule

At completed feedback windows, each public pair has two known numeric label values. A paid query reveals which value labels which buffered prediction. If the two values are equal, the target vector is already known. For a fixed proposal list, answer those requests from the public values and issue paid queries only for remaining proposals. Maintain the same proposal schedule and virtual per-window budget. Do not reinvest saved queries or let paid cost alter the proposal policy.

If both runs receive identical target vectors and perform the same deterministic objective and optimizer operations, induction gives identical gradients, optimizer state, parameters and future predictions. This is an application of established target equivalence, not new mathematics. It requires origin to affect training only through completed-pair target assignment. It does not recover physical origin.

For exact marginalization, the equal-pair term is already supervised. GeneralUPM requires a common normalization in both reference and wrapped arms: always use supervised targets for publicly resolved pairs, whether proposed for purchase or not. Without that normalization, deleting an equal-pair purchase could change the estimator objective. This is the historical confound identified in P3J; it must be disclosed.

## Data and learner

Use only already consumed P3M validation streams (four groups), P3L SSC official-test streams (eight groups) and P3L SHD official-test speakers 4 and 5. The same recordings have earlier outcomes and provide diagnostic reuse, not new independent performance confirmation.

All runs use the same P3F trainable recurrent SNN, P3M source initialization from 384 labelled SSC source examples and eight epochs, fixed online rate 0.02, clipping norm 1 and four-window replay. The rate comes from the earlier P3M validation result and is not tuned here. The additional common source supervision must remain explicit.

Use three seeds 35101-35103, the same preprocessing, 16-record windows, one-window delay, public message swaps and 32-prediction startup exclusion. Match all features, targets, orders, proposal priorities, initial weights, updates and objectives.

## Comparisons

Compare paid-reference versus query cancellation for full proposals (eight pairs), exact random proposals (two) and public-normalized GeneralUPM random proposals (two). Both versions use the identical proposed indices. Full proposals are a complete-target control. Random proposals test integration with partial assignment marginalization and replay.

Three arms x 14 groups x three orders x two versions = 252 trajectories maximum, plus one deterministic reproduction. No new rates, architectures, classes, budgets or hidden split outcomes.

## Primary outcomes and checks

Require exact equality of resolved target tensors, proposed-index lists, scored logits/losses and parameter hashes after every update between paid and cancelled runs. Require at least one actual update and finite outputs in all trajectories. Query calls must be counted at the provider boundary, not inferred from desired savings. Verify reference queries equal proposal count and cancelled queries equal the number of proposed mixed-label pairs. Actual calls can never exceed reference.

Report per-stratum and per-group query counts, saved fraction, paired loss difference, maximum absolute logit difference and identity failures. Report future loss to show which learner is preserved, not a learning benefit from cancellation. The criterion is exact identity and nonincreased query count. Savings depend on the observed public-label composition; there is no prespecified minimum savings percentage.

Unit checks must include all mixed pairs (zero savings), all equal pairs (no paid calls), invalid proposals rejected before any query and inconsistent provider labels rejected. Reproduction excludes no outcome fields because timing is not a primary outcome. No claims about monetary fees, total feedback bits, latency or energy.

## Stop conditions

Commit code, protocol and input hashes before first paired trajectory outcome. Stop on target inconsistency, invalid budgets, nonfinite outputs, any trajectory identity failure or protected-group access. Software fixes require a recorded failed check and a new pre-run implementation freeze. Do not modify historical results. Stop after this audit and revise the existing LaTeX source only to the extent supported.
