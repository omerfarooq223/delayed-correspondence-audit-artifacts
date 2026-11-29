# P3 frozen experimental protocol

Freeze P3-1 before inspecting SHD labels or evaluating any P3 model outcomes.
`experiments/p3/protocol.json` is machine-readable. The freeze manifest records
SHA-256, UTC wall time and base commit before outcomes; this is a local prospective
freeze, not a public registration. Corrections after freeze must be documented;
no threshold changes after outcomes. Preserve all historical P2 artifacts.

## Partitions and bounded execution

Download only official `shd_train.h5.gz` (130839480 bytes), verify published MD5
`d47c9825dee33347913e8ce0f2be08b0`, then archive SHA-256 and source URL.
Sort unique speaker IDs using metadata only. First two speakers tune, next four
are the development pilot, next two validation reserved, remaining speakers held
out. Stop if fewer than eight speakers or fewer than 64 class-0/1 examples in any
pilot speaker. Do not inspect reserved speakers' labels or spikes: select indices
by speaker metadata first, then read individual authorized labels only. File-level
hashing is allowed. Official test is neither downloaded nor read. No old seed
partition is used. Pilot recordings are never called held-out confirmation.

Use disjoint speaker groups, reset weights for each speaker and seed, and one
random permutation of that speaker's authorized recordings per run. Do not repeat
recordings within a run. Tuning seeds 31001–31002; pilot 31101–31106. Seeds change
order, anonymous message permutations and tie breaks, not recording independence.
Average seeds within each speaker before uncertainty across four speaker groups;
never treat 24 correlated runs as 24 independent recordings. Report all four group
contrasts and descriptive t intervals (df=3, 3.182 multiplier), not decisive p-values.

## Model and public feedback intervention

For each input use the first 1 second at 5 ms resolution, pool contiguous sets of
10 of the 700 cochlear channels into 70. At each bin set v=0.9v+count/10; spike
when v>=1; subtract one threshold on a spike. Reset for each recording. Average
spikes in four 250 ms bins, flatten, normalize per-example to L2=sqrt(8), append
bias 1. Zero activity gives zeros plus bias. Train only logistic readout weights,
initially zero, using mean scores and weight decay 1e-4 per update. This is a fixed
spiking feature layer plus learned readout, not a trained recurrent SNN.

Take complete 16-recording windows, report excluded tail count, predict all 16
before receiving earlier-window feedback. Just after predictions in window t,
window t-1's eight disjoint pair memberships and their ordered binary messages
arrive. Each pair's message order is an independent fair permutation, independent
of labels, features and timing. Thus public clock prior is exactly 1/2; membership
is disclosed only at delivery. Pair chronological adjacent predictions; never
label-sort or rebalance groups. Tags disclose the first message's origin within
the pair; the second follows by exclusion. No ground-truth identity enters a
selector before purchase. Score all candidates at the pre-update weight, buy
exactly 2/8 pair identities and perform one synchronized mean update. Finish after
the last prediction window; do not buy terminal tags without scored future decisions.
Every paid update affects the following window or later. All training arms receive
the same delivery times, public features and counts. Frozen receives feedback but
does not update. Feature processing is label-free and independent of readout state.

## Baselines, tuning, and fairness

Exact: sum both assignment likelihoods using the correct uniform prior and current
weight. Tagged: true assigned labels, same update cadence. EasyLLP: Eq. 3 effective
label k(alpha-p)+p, without clipping. PM: binary cross entropy of bag mean predicted
probability with observed alpha. GeneralUPM: Eq. 2 with leave-one-bag-out model-loss
expectations over other seven public bags in the completed batch (Appendix D.3).
Both modern estimators use the same current completed-batch estimate p=mean(alpha),
as in the source's online chunk protocol. This is a small-batch adaptation; iid and
finite-sample plug-in caveats must remain. No claim to reproducing their reported
accuracy or theory in a speaker sequence. For *_random use supervised score on
randomly purchased groups and the specified estimator on others. Baseline selectors
and pseudo-label estimators see no hidden tags on unpaid groups.

Tune each of 12 training methods independently across learning rates 0.25,1,4 on
the two tuning speakers and two seeds, minimizing mean full-stream prequential
log loss, ties to smaller rate. All get exactly three trials, identical windows,
one gradient step per delivered batch, no early stopping or extra epochs. Frozen
has no tuning. No tuning on pilot groups. Policy comparisons also report a common
learning-rate sensitivity using the no-tag exact learner's tuning-selected rate
for all exact-based policies, to separate allocation from optimizer tuning.

At 25% compare random, entropy, conditional score variance and expected predictive
KL. Entropy is first-origin binary entropy; repeated labels retain physical identity
uncertainty. Variance uses q(1-q)||g0-g1||² and is explicitly Louis-derived. Predictive
KL averages posterior-weighted Bernoulli KL between each possible one-pair tagged
update and the anonymous batch update on the 16 **currently available** prediction
features; a pair contributes 1/8 of the batch score. Those features have been predicted,
but their feedback is still pending. This is a public probe, not future labeled data.
All selectors use common random tie-break priorities per completed window. Random
has the same exact budget, including wasted requests on equal-label groups. Record
selection cost; no claim to equal wall time. No equal-information claim comparing
25% against zero or 100% tags. Full tags and no-update are endpoints.

## Estimands and gates

Primary B metric: mean future prequential Bernoulli log loss, nats per prediction,
over complete windows after the initial two windows, before any target is available.
Also report full stream loss, hard accuracy, Brier score, actual update count and tags.
Task feasibility requires frozen-minus-tagged loss >=0.02 and positive in >=3/4
speaker means, with finite nonzero actual weight updates. The threshold represents
about 2% improvement in geometric assigned probability and is sufficient to avoid
studying tiny differences between nonlearning models. It does not replace P2A's
0.02 historical comparison or either historical failed gate.

If task gate passes, run the remaining already specified pilot methods only. Primary
C is best established equal-budget comparator loss minus variance-policy loss:
comparators exact_random, exact_entropy, exact_predictive_kl, easy_random,
upm_random, pm_random. Claim viable allocation only if every comparator contrast
has mean >=0.01 nats and positive in >=3/4 speaker means, including common-rate
exact-policy comparisons. One nat is dimensionless; 0.01 corresponds to roughly
1% geometric probability improvement for a 25% tag expenditure. This prospective
engineering minimum reflects allocation overhead, not a fitted significance cutoff.
Report negative and null contrasts. A best-observed comparator is a conservative
benchmark envelope, not a deployable method selected on evaluation data.

At each exact no-tag trajectory's delivered batch, fork from the common state:
no tags versus a single tag on a uniformly scheduled pair index (window modulo 8).
Measure next 16-prediction frozen loss difference and parameter gap. A second fork
continues each branch with the same subsequent anonymous deliveries and scores
next 32 decisions, requiring full availability. These are one-time interventions,
not the allocation policies. No original trajectory is changed. Future evaluation
labels never enter updates early. Full online policy effects can accumulate and
are reported separately. No data-generating distribution changes occur in B/C;
A's explicit training-label/feature interventions belong to another estimand.

## Resources, stop conditions, decision

CPU only: NumPy float64, h5py; <=2GB RAM, <=600 seconds model execution; 125 MiB
download and expanded HDF5 cache. Cap download at 1200 seconds, fail closed on hash
mismatch. No GPU required; therefore no Kaggle GPU run or unexecuted GPU result.
No large factorial, other tasks, extra architectures or parameter sweeps in P3.
Stop on leakage/control failure, nonfinite values, budget violation, insufficient
data, compute limit, or failed task feasibility. Preserve partial diagnostics.
If task fails, do not rescue with post-hoc classes, epochs or features; C remains
unexecuted. A is designed only. If task passes, complete this fixed C comparison
and forks, then stop. Do not open validation/held-out speakers even on success.

STRONGEN requires task and allocation gates, passing controls, group consistency,
and a defensible gap beyond the strongest existing-method explanation. REVISE-SCOPE
is appropriate for useful learning/audit evidence without differentiated allocation,
or an informative task failure limiting conclusions. NO-GO applies if the pilot
cannot add materially trustworthy evidence beyond historical demonstrations.
No decision guarantees publication. Full-paper expansion always needs independently
frozen speaker-disjoint validation, a broader trained SNN and observed feedback
relevance; all remain outside this bounded pilot.
