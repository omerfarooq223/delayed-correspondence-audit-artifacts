# P2C frozen factorial protocol

## Question and design boundary

Can changing which examples are plausible alternatives change the cost
of hiding label origins while the spike task, teacher and update times
stay fixed? The target is an interaction in this controlled task.
This design does not explain the historical P1A–P1B difference
uniquely. Grouping changes the within-pair feature and label-count
distribution and therefore changes the anonymous observation law.
Candidate score distance cannot be varied here while also keeping
the full anonymous joint evidence fixed. We vary the grouping rule
before labels are sampled. Equal-label strata are observational.

## Common stream and independent controls

Use fresh development seeds 27801–27808 only. No parameter search or
access to any other partition. A seed initializes Python Random
streams at 10·seed+k for k=0 permutation, 1 target draw, 2 output
draw, 3 clock bits and 4 assignment uniforms. No other randomization.

Use 128 blocks of 160 ms, starting at the P1B 12 ms epoch. Eight
decisions in each block occur every 20 ms from offset zero. Each
block has two copies of each age combination (channel 0 at 2 or
10 ms, channel 1 at 3 or 5 ms). Shuffle the eight indexed copies
uniformly before assigning them to decision slots. The trace and
Bernoulli readout are exactly P1B's. Its nonmirrored logistic
teacher uses bias 0.65, channel 0 coefficient ±4 and channel 1
coefficient −1.2, changing the sign every 32 blocks. Draw a fresh
label for each decision even on identical features. Sample one
output spike per decision using the paired draw.

Form four disjoint public pairs by indexed identity within each
block. Order pair members by decision time. Number patterns 0–3
as (2,3), (2,5), (10,3), (10,5), and copies 0 then 1. Identical
pairs combine both copies of the same pattern. Near pairs combine
patterns (0,1), (2,3), one pair per copy. Far pairs combine
patterns (0,2), (1,3), one pair per copy. Order near and far pairs
by pattern pair then copy. Pairs are fixed by features and public
slot mapping before reading labels. This manipulation changes
whether the two candidate feature vectors are identical, separated
along channel 1 only or separated along channel 0 only.

Pair j receives its first message at block offset (141+2j+0.25B) ms
and its second at (142+2j) ms. All eight messages arrive before
the first input spike of the next block. Its fair public bit B encodes first
origin index 0 or 1 relative to the ordered pair. First origin
equals B when an independent common uniform is below r, and 1−B
otherwise. Reliability r is 0.50 (random), 0.75 (partial), or 1
(structured). The two messages disclose time and binary label.
Tagged adds origin time. The learner knows the grouping rule,
declared clock reliability and public pair membership, delivered after the eighth
prediction as four pairs of candidate decision timestamps. It receives no regime ID.

All nine factorial cells and their tagged controls share the exact
ordered input spikes, decisions, targets, output draws and per-slot
feedback times within a seed. The marginal first-origin slot index
is fair in each law. Across grouping rules, per-example arrival
times, within-pair features and the joint payload/count law can
change. Because teaching opportunities and weight evaluations
are synchronized across all four pairs, the common
batch step removes individual-origin staleness from optimizer
timing. It does not preserve the P1B overlap between update
and subsequent predictions. That is a deliberate experimental
control. A comparison of paired labels at equal features is a
negative control, not the main evidence of a useful interaction.

## Learners and interventions

Use the P1B learner's leaky event trace, prediction and exact
assignment likelihood. Change only scheduling and batch grouping.
Compute each pair's posterior and mean normalized score at the
current weight, using the correct clock prior and both labels.
The four pair likelihoods factor at the current weight. Average
the four per-pair scores and apply the same P1B tracking update
(w' = 0.985w + 0.60\bar g) once at the fourth pair's second
delivery. The tagged reference substitutes true assignments.
Structured and tagged weights must match within 1e-12 and all
tagged predictions must be invariant to grouping and clock within
that tolerance. The identical-feature arm must match tagged.
Equal-label swaps must give exactly equal candidate scores.

Fork at completed zero-based block indices 8, 16, ..., 112.
Select pair (block index / 8) modulo 4, regardless of payload or
gradient. Both branches share the same causal anonymous weight
and the other three anonymous scores. One replaces the selected
pair's update by its true-assignment score. The other retains
its posterior mean. This is an evaluator-only one-time tag.
Score the same next 1, 8 and 32 decisions. Evaluate both with
frozen weights and with each branch continuing independently
on exactly the same anonymous public stream. Subsequent labels
are delivered on schedule. Future labels are evaluator-only at
prediction. No fork feeds the original trajectory. For mixed labels,
the possible score separation is ((y_a-y_b)(f_0-f_1)/2); the
selected pair's actual parameter intervention scales this by
0.60/4 and its realized posterior tail.

## Outcomes and decision rule

Primary outcome is mean prequential log loss in nats. Per seed,
report each anonymous-minus-tagged gap, each gap's descriptive
95% normal interval across seeds, and the interaction
(far random gap − far structured gap) −
(near random gap − near structured gap).
Partial clock supplies a descriptive intermediate check. Also
report hard and sampled errors, first and next 32 predictions
after switches, MAP first-origin accuracy (ties to first member),
entropy, mean true-origin mass and mean candidate-score distance.
Tabulate mixed and equal label pairs separately. Compare far
against near, where both have nonzero score separation for mixed
labels. The identical condition and fully informative clock
are negative controls for loss and update differences.

Report per-seed mean signed loss gaps and mean absolute
horizon-average gaps, paired across fork modes and cells.
Report immediate squared parameter gap, and the subset where
the selected labels differ separately. The latter is descriptive
and cannot isolate a factor across grouping rules because which
pairs are mixed can change. Under randomization, also compare
far versus near on jointly mixed fork indices in each seed,
as a descriptive check using the intersection only.

The engineering screen for a meaningful nontrivial effect is an
absolute mean online interaction of at least 0.005 nats/decision
with that direction in at least seven seeds, plus an absolute
mean continued 32-decision far-random signed effect of at least
0.001 nats/decision among selected mixed-label forks with that
direction in at least seven seeds. Controls must pass. This is
not significance testing. A pass justifies consideration of a
separately frozen practical experiment. A failure supports at most
a controlled diagnosis, with no recommendation to deploy a tag
policy. No post-run changes to conditions, selection or thresholds.
