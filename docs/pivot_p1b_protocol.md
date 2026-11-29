# PIVOT-P1B protocol freeze

## Regimes and partitions

Use new development seeds 27401–27408 only. Reserve 27501–27520 for
validation and 27601–27640 for held-out. Earlier partitions stay closed.
Each seed runs separate nonmirrored and mirrored 512-group streams.
Use independent Python Random streams initialized at 10·seed+k for
k=0 inputs, 1 target draws, 2 clock bits, 3 assignment draws, 4 output
draws, 5 switch locations. Common draws pair the schedules and methods.

The replay clock adds a common 12 ms epoch so the initial input spikes
have nonnegative timestamps. In the following, times are relative to
that epoch. Group g decisions occur at 40g and 40g+20 ms. Each decision receives
one spike per channel in the preceding 12 ms. Channel ages are
independently sampled from (2,6,10) ms and (3,7,11) ms. In the mirrored
control the second decision exchanges the first decision's channel ages.
Switches occur in groups independently sampled from integer offsets
−8 through +8 around groups 128, 256 and 384. The offsets within those
groups are +10, +30 and +10 ms respectively. The rule starts in regime 0
and alternates. Switch times are private and independent of assignment.
Count a group as crossing if any switch occurs strictly after its first
decision and at or before its last delivery. Separately count within-pair
and both-issued-before-switch crossings and stale labels, defined by a
switch between the origin decision and the group's update.

The neuron resets its input traces each decision window. Channel j
contributes x_j = Σ_s exp(−(t−s)/8 ms) over its spikes in the window.
Membrane logit is b + w₀x₀ + w₁x₁. At decision time sample one
Bernoulli output spike with probability sigmoid(logit). This is a
finite-window leaky synaptic integration and discrete stochastic escape
readout. There is no recurrent state across windows, output reset
dynamics, refractory period or surrogate gradient. The independent
teacher samples Bernoulli targets with the same response family using
(b,w₀,w₁) = (0.65, ±4, −1.2) for nonmirrored inputs and (0, ±4, ∓4)
for the separately labeled mirrored control. In the latter, same-regime
pairs have complementary probabilities. The control changes both
coefficients deliberately. The primary stream retains bias and channel
1's coefficient through switches.

## Feedback and matched updates

Group g deliveries occur at 40g+85+B and 40g+95 ms, with B a fair bit.
First origin equals B under structured delivery, an independent fair
bit under randomized delivery, and equals B with probability 0.75
under partial leakage. The second origin is the complement. Generate
one uniform assignment draw per group and couple the schedules using
that draw. Public time identifies the group, never the private regime.
The public message is time and label. Tagged adds origin timestamp.
All input events, targets, decision draws and delivery timestamps are
paired across schedules. Replay in ascending time, with spike ties in
channel order. Learners receive current events only.

Every group trains once at its second delivery. Store the feature vectors
from their prediction times and evaluate likelihoods at the current
weight, including intervening updates from other groups. Start all
parameters at zero. Take a step of 0.6 times the complete-data score
averaged over the two examples and weighted by assignment posterior.
For assignment a, the score is Σ_i (y_a(i)−p_i)(1,x_i0,x_i1).
For posterior methods combine log prior and the two Bernoulli log
likelihoods with log-sum-exp. Equal labels give identical assignment
scores and an unchanged assignment posterior. Use no tuning.

- Frozen abstains and never changes parameters.
- Tagged and clock-only use respectively the true assignment and the
  schedule's clock prior (point mass, uniform or 0.75/0.25).
- Equal credit uses uniform weights. Bag updates the uniform prior
  with the joint label likelihood. Combined updates the clock prior
  with that likelihood. Under randomization bag and combined coincide.
- Tagged tracking and combined tracking use the same additional
  forgetting. At each complete group, apply w ← 0.985w + 0.6 score/2,
  including bias in w. Compute score at the pre-update weight. No
  switch information enters this rule.

## Evaluation and falsification

Primary contrast is nonmirrored randomized anonymous minus tagged
prequential Bernoulli log loss per decision. For a conservative
engineering screen, take the lowest per-seed loss among eligible
nontracking anonymous arms (equal, clock, bag, combined) and
tracking combined. Compare tracking combined with tracking tagged
when selected, and nontracking arms with tagged otherwise. Also
report the minimum anonymous loss minus plain tagged and both fixed
matched bag/combined contrasts. This per-seed envelope is descriptive,
with retrospective baseline selection, and is not a deployable learner.

A tagged advantage of at least 0.02 nats in at least seven of eight
seeds for the primary contrast is a feasibility pass. Also report the
same gate for the mirrored control separately. Failure on nonmirrored
streams rejects the proposed generalization at this screen. A gap
confined to mirrored, switch, or label strata must be stated. Contract
equivalences (structured tagged/clock/combined and randomized bag/
combined and clock/equal) must hold. A causal breach invalidates the run.

Report all seed rows and paired means, prequential hard errors at
p≥0.5, sampled spike errors, mean loss in first and next 32 decisions
after each switch, group loss and assignment metrics by crossing and
same/different labels, and prediction loss with older groups outstanding.
Use pre-update assignment MAP (ties slot zero), mean posterior mass on
the true first origin and binary entropy. Report peak outstanding
examples, peak logical scalar state and sampled parameter trajectories
(initial and every 16 updates plus crossing groups). Measure process CPU
per prediction, first delivery and complete update, separately from
generation and scoring. These timings exclude spike callback cost,
which is measured separately. Peak logical state excludes Python
overhead. No isolated no-overlap arm is included, so effects of overlap
are descriptive. Neither development stream establishes publication
readiness.
