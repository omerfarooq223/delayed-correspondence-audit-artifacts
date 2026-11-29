# P3 scientific decision: REVISE-SCOPE

The pilot adds credible but narrow evidence beyond the original generator: actual
online readout updates on SHD speech-derived spikes, measured future prediction
loss, equal-budget disclosure comparisons, and modern LLP estimators. It does
**not** establish a new diagnostic or allocation algorithm deserving expansion
as a successful full-paper contribution. Stop after this pilot. The preserved
regular manuscript is not submission-ready; P2D/P2E's historical regular-paper
NO-GO is not retrospectively changed.

## Adversarial review

**Is there a new contribution beyond theory and LLP?** A modest implemented audit
capability, not a demonstrated new scientific principle. Louis supplies conditional
score covariance. Exact likelihood, debiasing, assignment marginalization and
expected-information acquisition are established. P3 prospectively tests whether
the diagnostic changes allocation under a matched public information contract.
That allocation screen fails. Variance improves over random by 0.037437 nats and
over origin entropy by 0.045005 within the exact learner, but those comparisons
cannot carry a novelty claim after the stronger comparisons below.

**Does it matter outside the synthetic generator?** It can be measured outside it:
SHD binary classes 0/1 support useful online learning (tagged 0.447591 vs frozen
0.693147 future nats), with paired replay and fixed-budget disclosure. The input
spikes encode public speech recordings through a model cochlea. They are not
biological recordings. Feedback censoring and the delay law are imposed by the
experiment, not observed from a real annotation system. This is external input
transfer for the evaluation procedure, not evidence of naturally ambiguous delayed
feedback, deployment value, or a full 20-class SHD SNN result. A fixed LIF layer
with a learned linear readout remains a limited architecture.

**Are benefits large and reliable enough?** Task learning is large: 0.245556 nats
better than frozen, positive in all four speakers. The proposed allocation advantage
is not established: variance 0.496316 vs predictive KL 0.498671 is only 0.002355
nats, below the frozen 0.01, with two positive groups, one negative and one tie.
The descriptive interval [-0.005937,0.010647] includes zero. GeneralUPM with random
tags achieves 0.451963, better by 0.044352 in all groups. Four groups, six repeated
orders, 16 primary predictions per smallest speaker and no validation evaluation
cannot support strong reliability claims. The data inventory amendment must be
visible: original P3-1 stopped, P3-1a reduced only the minimum inventory before
any model evaluation. It is not an unamended preregistered success.

**Could the strongest existing method explain the findings?** Yes. GeneralUPM
without tags achieves 0.436009, even below this finite-step fully tagged learner's
0.447591. At equal 25% tag budget, random-tag GeneralUPM beats the proposed
variance selector on every speaker. Predictive KL almost matches variance within
the exact estimator. This supports an ordinary estimator/finite-step optimization
explanation and an established acquisition explanation. Full tags are not a
finite-sample optimization lower bound. A gap relative to exact likelihood alone
would have overstated the diagnostic's value. Better likelihood optimization,
more UPM tuning or another existing method could strengthen this objection further.

**What evidence is essential for a full paper?** The following are future requirements,
not permission to start more work in P3:

1. Execute the orthogonal mechanism study A with both feature orientations and
   explicit training-label interventions. Report covariance and future-loss
   differences separately, including null results. No claim that the synthetic
   label law itself is held fixed across those interventions.
2. Independently freeze and evaluate validation with substantially more recordings
   and speaker groups, then assess whether any meaningful effect remains. Keep
   old protected seeds and current held-out speakers closed. Four tiny pilot groups
   do not establish broad transfer.
3. Show full-task online learning in a trained temporal/recurrent SNN, with
   meaningful absolute task performance. Broader models should be justified by
   the question; adding hardware alone cannot rescue novelty.
4. Compare disclosure policies on top of the strongest estimator, including
   covariance, function-space acquisition, uniform/random and a stronger tag-aware
   LLP combination, across predeclared budgets. Current C compares these policies
   within exact and modern estimators with random spending; it does not evaluate
   covariance on GeneralUPM. Do not infer a universal policy ranking from that gap.
5. Establish a consequential real feedback use case or explicitly pitch a
   correspondence-censoring benchmark. Document what timestamps, membership,
   aggregate labels and costs are actually public. Avoid claiming naturally
   anonymous supervision from SHD's class labels.
6. Demonstrate that the audit changes a practical scientific conclusion beyond
   reporting known covariance identities and bag-learning behavior. If it does
   not, the defensible contribution remains negative methodology.

## Scope that the evidence can support

A methodological or negative-results paper can report that provenance metrics
need prediction-level validation, and that a covariance-based rule which improves
over entropy/random need not improve over a standard function-space acquisition
rule or a modern LLP estimator. The external binary pilot adds a concrete example,
not a universal negative theorem about provenance. A full paper would still need
broader external tests and a clear audience/use case. Acceptance is uncertain.

STRONGEN is rejected: the differentiated allocation screen failed.
NO-GO for all research reporting is unnecessarily strong: the pilot gives a
reproducible external-input comparison and reveals that exact likelihood alone
was an insufficient practical comparator. Therefore choose **REVISE-SCOPE**,
while maintaining **NO-GO for submission of the current regular manuscript**.

No outreach, submission, push, merge, large sweep, new topic, validation or
held-out execution occurred. Stop here after documentation and verification.
