# P3B baseline fairness audit

The SHD result compared exact marginalization with variance-selected tags against a GeneralUPM adaptation with randomly selected tags. The comparison changes **both the estimator and the selector**. The same-estimator policy comparisons and the same-selector estimator comparisons support separate conclusions.

| Audit dimension | Finding |
|---|---|
| Candidate sets and timing | All 17 archived rows within each speaker–seed replay have identical recording IDs, targets, prediction counts and delivery-window indices. Each delivery draws from eight adjacent chronological pairs in the same earlier 16-recording window. Permutations and tie priorities are generated from shared replay seeds. The archive contains selected indices, rather than full serialized public batches. |
| Paid disclosure | Each 25% policy buys exactly two distinct pair identities per eligible window and 108 in total across 24 runs. No purchases occur after the last eligible future prediction window. Full tagging buys eight per eligible window and serves as an information endpoint. |
| Update rule | The schedule, selected step size (1.0), weight decay and averaging are matched. Both methods insert supervised gradients for purchased groups. Exact marginalization averages compatible assignment scores on other groups. GeneralUPM computes a different loss-gradient estimator using public batch prevalence and leave-one-bag-out features. The gradient at a purchased group can also differ as the weights diverge. |
| Public access | Selection receives delayed pair features, binary messages, prior, current weights, public tie priorities and the current prediction-window features. Predictive KL uses those already observed features without their pending labels. The disclosure callback is invoked after selection and returns the private assignments only for selected pairs. Evaluation reads labels for scoring in a separate path. These access properties are code findings. The prediction archive alone cannot independently prove the absence of leakage. |
| Compute | Each adaptive method has the same count of synchronized gradient steps and three tuning trials. Across all archived runs, measured update time including selection was 5.88 ms for exact variance, 3.77 ms for exact random, 2.76 ms for GeneralUPM random and 14.88 ms for exact predictive KL. These small wall times are descriptive and hardware-dependent. Equal step counts and tuning allowances do not imply equal arithmetic or runtime. |
| Replication | Four speaker groups are the descriptive inference units. Six seeds permute the same recordings, messages and tie priorities. Twenty-four paired runs are repeated randomizations within speakers. |
| Inventory amendment | P3-1 stopped before model evaluation at 64 recordings. P3-1a lowered the minimum to 48 after seeing class counts. Its local manifest records a pre-outcome UTC timestamp and checksums consistent with the executed config and source digests. Git history contains **no pre-evaluation commit** of the amendment. The hash record is consistent with the stated order but provides no independent timestamp. Speakers 3 and 6 each have one scored future window of 16 predictions per run. This is inventory-informed development evidence with limited precision and no independent confirmation. |

## Recomputed contrasts

All 408 archived rows reproduce their primary log losses from stored predictions and targets. Positive values favor the second method. The intervals use paired speaker means, with six runs averaged per speaker and descriptive t intervals with 3 df. Speaker columns are IDs 2, 3, 6 and 7 in order.

| First − second (nats) | Mean | 95% interval | Speaker means | Positive runs / 24 |
|---|---:|---|---|---:|
| Exact random − exact variance | +0.037437 | [0.025269, 0.049604] | +0.03784, +0.03406, +0.03000, +0.04785 | 24 |
| Exact entropy − exact variance | +0.045005 | [0.020773, 0.069236] | +0.05535, +0.03406, +0.03000, +0.06061 | 24 |
| Exact predictive KL − exact variance | +0.002355 | [−0.005938, 0.010648] | +0.00054, −0.00122, 0, +0.01009 | 7 |
| EasyLLP random − exact variance | −0.015529 | [−0.042608, 0.011549] | −0.01851, −0.01138, −0.03663, +0.00441 | 8 |
| GeneralUPM random − exact variance | −0.044352 | [−0.071732, −0.016973] | −0.04661, −0.02776, −0.06741, −0.03563 | 3 |
| PM random − exact variance | +0.043207 | [0.022465, 0.063950] | +0.05350, +0.03406, +0.03000, +0.05527 | 24 |
| GeneralUPM random − exact random | −0.081789 | [−0.105263, −0.058315] | −0.08445, −0.06181, −0.09741, −0.08348 | 2 |
| GeneralUPM random − GeneralUPM no tags | +0.015954 | [−0.012363, 0.044272] | +0.0131, +0.0419, +0.0047, +0.0040 | 16 |
| Frozen − fully tagged | +0.245556 | [0.152246, 0.338866] | +0.32160, +0.17858, +0.23938, +0.24266 | 24 |

The shared random policy purchased identical indices in all random-tag estimators. GeneralUPM versus exact random isolates the estimator substitution in that specific hybrid with selected groups receiving supervised gradients. Exact random, entropy, variance and predictive KL share the exact learner and common selected rate. Their differences estimate policy effects over complete replay trajectories. A GeneralUPM variance-selector arm is missing, so there is no estimator-by-selector interaction estimate. The no-tag GeneralUPM contrast adds information and changes the mix of supervised and aggregate gradient terms.

The full 4-by-6 matrices, descriptive means for each seed across speakers, and interval calculations are in [archive_audit.json](../experiments/p3b/archive_audit.json). The per-seed means share the same four speakers and should not be used as independent samples. Run `uv run --locked python scripts/audit_p3b_archive.py` to reproduce the audit from the prediction archive.
