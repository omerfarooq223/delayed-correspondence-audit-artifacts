# P3L — learning stability and independent transfer

Protocol dated 7 November 2026. This extension is motivated by observed P3F tagged-learning failure and later methodological review. Earlier outcomes remain exploratory motivation. Commit this protocol and runner hashes before the first new model outcome. Access test metadata for feasibility, grouping and duplicate checks before outcomes, then freeze the exact eligible IDs and selected rates before test execution. Never select a setting from test losses.

## Questions and hypotheses

Does fair rate selection restore meaningful tagged learning? Does mixed-label random retain a meaningful advantage over unrestricted random after identical tuning allowances? Does variance add benefit beyond that filter? Test under one fixed recurrent SNN and feedback contract. A second corpus tests speech-task transfer, not a new sensing modality or natural feedback delay.

## Learner and information

Reuse the P3F model, 70 pooled input channels, 40 time bins, recurrent hard-spiking forward pass and surrogate gradients. Use its original GeneralUPM and exact objectives without correction or public-label override. One 16-record window contains eight pairs. Predict before one-window-delayed feedback and make one update per eligible delivery, skipping updates with no later predictions. The previous input buffer is recomputed at current weights. Buy exactly two pair tags for selective arms. Use the same seeded random priorities, inputs, physical swaps, initialization and feedback for each matched comparison. Full tagging uses eight tags and anonymous endpoints use none. They are controls with different information budgets.

Arms are frozen, fully tagged, exact anonymous, exact mixed-label random, GeneralUPM anonymous, GeneralUPM random, GeneralUPM mixed-label random and GeneralUPM variance. No new model or acquisition score. Variance uses its learner's current state. Exact mixed-label random provides a matched-estimator control for the same public purchase rule.

## Development and rate selection

All seven updating arms receive the same four rates {0.01, 0.05, 0.25, 1.0}, one pass per replay and no early stopping. Use three orders 34101-34103 for the four historical development speakers {2,3,6,7}, then the two previously consumed validation speakers {8,9}. These are reused groups, not fresh validation.

Select each arm's rate by lowest equal-speaker validation mean, ties within 1e-12 favoring the smaller rate. Also report all arms at the common rate chosen by fully tagged validation loss. Both comparisons are mandatory. Do not extend the grid if the best rate is an endpoint. The no-update control has no rate and is computed once per replay.

A stable-learning development/validation screen requires tagged-minus-frozen improvement of at least 0.02 nats and positive improvement on both validation speakers, with input and recurrent changes exceeding 1e-6 in every tagged run. If it fails, stop before independent outcomes and report failure. A coarse grid cannot establish a globally optimal rate or identify a unique physical cause of instability.

## Independent test sources and group rules

Use the official SHD test archive and SSC test archive from Zenke Lab with published MD5s. SHD classes remain 0 and 1. Only speaker IDs absent from the training archive are eligible for the primary SHD evaluation. Exact raw spike/label fingerprints must not overlap any SHD training record. Record metadata inventories for excluded seen speakers, without using their model outcomes.

SSC selects the classes named zero and one using the archived key mapping. Use all eligible SSC test speaker IDs, assigned to eight disjoint cohorts by SHA256(str(speaker_id)) modulo 8. Each cohort is a separate online stream and independent speaker set. Use up to 256 recordings per cohort, selected by a fixed hash of the official record index before outcomes. Require at least 80 recordings per cohort, otherwise stop SSC evaluation and report insufficient inventory. This is mixed-speaker stream evidence, not eight individual-speaker replications. Report speaker counts and recording counts per cohort. Do not rebalance by outcomes or tune on SSC. Check exact fingerprints against the SHD corpus and across test groups.

For each eligible SHD unseen speaker require at least 48 binary records. Use all complete windows, up to 256 records. Three fixed orders reuse each group's selected recordings. Model state resets at each group/order, and every recording's recurrent state resets as in P3F. Duplicate recordings may not appear in different groups. All rate choices are frozen from SHD validation and transferred to SSC without adjustment.

## Metrics, effects and uncertainty

Primary loss is binary prequential log loss in nats per prediction after 32 startup predictions. Average three reused orders within each group, then equally across independent groups. Record per-prediction loss and labels for audit, purchased pairs, total tags, mixed tags, update counts and parameter changes. Report secondary threshold-0.5 accuracy, selection time and total training time, with timings descriptive.

Primary acquisition contrast is GeneralUPM random minus GeneralUPM mixed-label random. Incremental contrast is mixed-label random minus variance. Also report frozen minus tagged, exact-anonymous minus GeneralUPM-anonymous and exact-filter minus GeneralUPM-filter. Evaluate each under common-rate and separately tuned comparisons.

A practical acquisition signal requires >=0.01 nats and positive means in at least six of eight SSC cohorts. For SHD require positive means on every unseen speaker as well as >=0.01 mean. Claim robustness to fair tuning only if primary direction and magnitude criteria hold under both comparisons. These thresholds reuse the earlier binary speech task's 0.01-nat scale. They are descriptive screens and do not guarantee significance. Stable test learning uses >=0.02-nat tagged gain and positive means in six of eight SSC groups, or every unseen SHD speaker. The 0.02 scale follows the earlier tagged-feasibility criterion.

For eight cohorts give descriptive 95% t intervals with seven degrees of freedom and all cohort means. For two SHD speakers report both and no population interval. Orders are not independent groups. Missing thresholds do not establish equivalence. Report all tests and treat the two corpus results separately. No pooled p value or selective reporting.

## Limits and stopping

No additional classes, architectures, windows, rates, tag budgets, timing laws or tuning after independent results. Maximum development/validation trajectories are 6 speakers x 3 orders x (7 updating arms x 4 rates + frozen) = 522. Maximum independent trajectories are 10 groups x 3 orders x (7 arms at at most two rates each + frozen) = 450. Stop on nonfinite scores, duplicate leakage, missing provenance/group IDs, inconsistent budgets, hash mismatch or failed stability screen. Preserve partial diagnostics and errors. Allow one deterministic replay with timing fields excluded. Target single-thread Mac CPU, at most two hours model execution; no GPU result is assumed.

After results, revise only the existing reviewed LaTeX in place, simplify around mechanism audit, fair-tuning comparison and independent transfer, and document limitations. Stop with a scientific decision and actionable remaining gaps.
