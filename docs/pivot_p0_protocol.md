# PIVOT-P0 protocol freeze

## Question and scope

Can public delivery timestamps identify the source of an untagged teaching
signal, and does that information change future spike probabilities and
prequential loss? This is a separate supervised study. Its evaluation concerns
prediction, with exogenous labels and no learner influence on the scheduler.

## Stream and interventions

Run 512 blocks of 100 ms. In block b, decision times are b·100 ms + 10 and
40 ms, designated slots 0 and 1. Each presents two presynaptic spikes ending
at decision time, with independently equiprobable interspike intervals of
2 or 6 ms. Set feature x to +1 for the short interval and −1 for the long
interval. A private rule sign starts at +1 and alternates every 128 blocks.
For each decision the teacher independently gives label 1 if rule sign times
x is positive, then flips the binary label with probability 0.10. The label
is issued at decision time and queued privately until delivery. Neither the
teacher nor the learner depends on previous sampled output spikes.

One fair public timing bit B per block determines two delivery timestamps,
block start + 60 ms + B·1 ms and +80 ms. Each delivery carries one binary
label. Under the structured schedule the first delivery belongs to slot B,
and the second to its complement. Under the randomized schedule the first
origin is an independent fair bit A and the second is its complement. B and
A are independently generated per block. The paired schedules share all
input events, targets and delivery timestamps. Both use one delivery per
origin. Delays are delivery minus issue time. Structured slot 0 delays
are 50 or 70 ms and slot 1 delays are 21 or 40 ms, each equiprobable.
Randomized slot 0 delays are 50, 51, 70 ms with probabilities 1/4, 1/4, 1/2
and slot 1 delays are 20, 21, 40 ms with those probabilities. Differences
in label order and assignment to staleness are part of the intervention.
No clock tied to a private issue ID, pre-delivery label, or regime flag is
available. Prediction precedes all deliveries in a block.

Use Python Random with separate streams seeded at 10·seed + k for k=0
(input bits), 1 (flips), 2 (timing bits), 3 (permutations), and 4 (paired
output spike draws). Development seeds are 27001–27008. Reserve 27101–27120
for validation and 27201–27240 for new held-out evaluation. The P0 runner
accepts only development seeds. The historical held-out split stays closed.

## Model, contracts and fixed controls

A reset-per-decision stochastic spike neuron emits z ~ Bernoulli(p) at
the second presynaptic spike, with p = sigmoid(w·x). There is one trainable
weight initialized to zero and no bias. Record the probability before any
teaching update and score binary log loss with the evaluator's target.
Each learner sees the same clock and input events. All use the same weight
capacity, two saved features per block and fixed step size η = 0.15. No
parameter search. For a delivered label y, use

    w ← w + η Σ_j q_j [y − sigmoid(w·x_j)] x_j.

This is gradient descent on a weighted average of Bernoulli negative
log-likelihoods, with the origin weights q held fixed for the update.
The current weight evaluates the past feature, so the gradient differs
from a stored prediction-time gradient when the weight has changed.
This mixture of gradients differs from the gradient of a marginal
likelihood of the anonymous payload.

- Anonymous delivery exposes time and y. Run a recency rule (q on slot 1
  for both messages) and an equal-credit rule (q = 1/2 on both slots).
  These controls use no subslot timing to choose credit.
- Timing inference uses the same anonymous interface and the declared
  schedule law. Under structured delivery it decodes B at the first
  delivery and remembers it for the second. Under random delivery it
  uses equal credit. Inference never consults y to choose q.
- Tagged delivery adds the true origin decision timestamp, with q on
  the corresponding slot. This deliberately augments the information.
- A frozen weight control uses the same neuron and public delivery
  stream with zero updates. This tests whether training changes loss.

Randomized timing gives a uniform posterior for either origin under the
timing-only contract, including the first timestamp at the second delivery.
With payloads, distinct input features can make assignments unequally
likely. Independent label noise gives both permutations positive likelihood
even given the true mapping. For same-feature blocks within a regime, the
payloads are exchangeable and the two origin assignments are exactly
equally likely given the full public history through delivery. Report
that stratum separately. This is ambiguity about origin identity, even
when assigning either origin would yield the same gradient.

## Measures and decision gates

Report results per seed and means across paired seeds. For each learning
rule report hard origin accuracy (equal weights break ties to slot 0),
fraction of messages with two supported origins, and mean origin-weight
entropy in bits. The latter two are calibrated ambiguity metrics for the
timing and tagged contracts only. Report same-feature randomized timing
accuracy and ambiguity. Report mean log loss in nats, total hard
classification error using p >= 0.5, sampled spike error as a secondary
check, and cumulative loss excess over the frozen control. This is an
empirical loss difference, without a regret bound. Measure switch
recovery as mean loss for the first 32 decisions and the next 32 after
each switch, pooled across switches. Give final weight, update count and
count of predictions changed from the frozen control. Measure maximum
logical learner state and median across seeds of mean CPU time per
decision plus per delivery, separately, excluding evaluator and generation.
CPU values are descriptive and excluded from deterministic reproduction.

Development feasibility requires exact timing recovery and agreement
with tagged learning under the structured schedule, randomized timing
recovery of 0.5 with entropy 1 bit, and tagged learning below the frozen
control. The two primary paired contrasts are equal-credit loss minus
timing loss under the structured schedule, and timing loss minus tagged
loss under the randomized schedule. Each must average at least 0.02
nats per decision and be positive in at least seven of eight development
seeds to warrant consideration for scaling. These thresholds are
engineering gates rather than significance tests. Failure, a causal
interface breach, or a substantive literature collision means NO-GO
under this protocol. Even a pass supports scaling only. A paper needs
an independently frozen replication, a second regime and a stronger
payload-aware anonymous baseline. If the tag gap collapses against a
matched strong anonymous learner, or the phenomenon disappears under a
meaningfully different regime, the proposed general contribution fails.
