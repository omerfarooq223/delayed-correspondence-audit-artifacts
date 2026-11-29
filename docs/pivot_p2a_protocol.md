# P2A independent validation protocol

## Scope and partitions

Use P1A validation 27101–27120 and P1B validation 27501–27520 only.
Retain the exact historical generators, learning rules, learning rates,
teachers, clocks, seeds-to-RNG mappings and tie conventions. Legacy
development entry points retain their guards. The validation entry
point accepts only these validation partitions. All historical and
pivot held-out partitions remain unopened.

Fix P1A block-tagged versus bag under randomization and block-tagged
versus clock under structured timing. Fix P1B tagged tracking versus
combined tracking under structured, partial and randomized delivery
in both regimes. These are matched updates, with no retrospective
baseline selection. Evaluate prequential log loss (nats), hard and
sampled errors, and first/next 32 decisions after a switch. Report
seed-paired differences, means and descriptive 95% normal intervals
(mean ± 1.96 sample SD / sqrt(20)). Report counts exceeding the
historical 0.02 screen for context only. Independent validation
is distinct from held-out confirmation.

## Update diagnostic

Let f_i be the buffered feature vector including any intercept and
p_i the prediction computed at the common pre-update weight. Define
g_0 = [(y_a−p_0)f_0 + (y_b−p_1)f_1]/2 and g_1 using swapped labels.
These are per-example mean log-likelihood ascent directions. The
difference is Δg = (y_a−y_b)(f_0−f_1)/2. Either identical labels
or identical features makes the directions exactly equal. If q is
the model posterior of assignment zero given authorized clock,
features and delivered labels, the anonymous direction is
ḡ = qg_0 + (1−q)g_1. The trace of its complete-score conditional
covariance is Vg = q(1−q)||Δg||². This is a squared Euclidean score
quantity before the learning rate, and its units depend on the feature
and parameter coordinates. The posterior depends on the current model,
and may be misspecified, including at context switches. The posterior
mean squared parameter disagreement with a posterior-drawn assignment
is η²Vg. A realized tagged update can disagree by more or less.
Common forgetting cancels from the parameter difference.

## Controlled replay

Use every completed group as a fork point from the causally trained
anonymous learner's pre-update state. Hold the original learner's
continuation unchanged. Apply the actual assignment in the evaluator
oracle fork and the anonymous posterior mean in the other, with the
same step and forgetting. Score both frozen fork parameters on the
next 1, 8 and 32 decisions in chronological order after completion,
excluding a fork from a horizon if the full horizon is unavailable.
Both forks use identical future spike features and no subsequent
updates. Both logits are computed before evaluator target scoring.
Replay features are sufficient because neither architecture's
presynaptic feature depends on parameters or sampled output.
Report anonymous minus oracle loss, its absolute value, mean absolute
per-decision difference within the horizon, and realized squared
parameter disagreement. Quantify cancellation among unequal-gradient
cases as the proportion with absolute mean 32-decision loss difference
at most half the mean absolute individual loss difference, restricted
to positive individual difference magnitude. The oracle is an
evaluator intervention, not a deployable learner.

## Stratification and decision criteria

Report origin MAP accuracy (first origin zero at exact ties), posterior
true mass, entropy, Vg, parameter disagreement and fork losses.
Separate equal/mixed labels, identical/different features, mirrored/
nonmirrored P1B and P1A's scalar regime, crossing/noncrossing groups
and early/late switches. Entropy bins are <0.8 or ≥0.8 bits. Vg bins
are exact zero, positive <0.01, or ≥0.01 score². Joint strata include
label × feature × crossing × entropy × Vg within each dataset/regime/
clock. Use exact buffered feature equality. Report empty strata as
unavailable. P1A group-complete delivery never crosses switches.

For each seed/setting, compute Pearson correlations of entropy and
Vg with realized squared parameter disagreement and with absolute
mean 32-decision fork loss, restricted to mixed labels and different
features. Constant or undersized strata have undefined correlation.
Also report per-seed correlations of entropy with Vg, and paired
origin MAP and online loss across contracts (descriptive only).
As a stringent methodology screen, Vg must improve the average
within-seed correlation with absolute 32-decision fork loss over
entropy by at least 0.10, with positive improvement in at least
15/20 seeds in each of randomized P1A and randomized nonmirrored
P1B. Both correlations must exist to count as positive. This is an
engineering criterion for proceeding to held-out review, not a
significance test. If it fails, or the literature already establishes
a substantially equivalent evaluated protocol, recommend NO-GO.
Record exact equivalence results and failure to predict signed loss
regardless of the screen. Observational strata do not establish
causal effects. The controlled fork isolates one update under its
fixed future sequence and frozen parameters.
