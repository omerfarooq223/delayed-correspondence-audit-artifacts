# PIVOT-P1A protocol freeze

## Question and inputs

Does explicit provenance improve prediction against exact likelihood
learning from anonymous label pairs? Reuse P0's paired streams, two-spike
inputs, binary label noise, 512 blocks, two schedules, one-weight neuron,
zero initialization and sampled spike draws. Use development seeds
27001–27008 only. Validation 27101–27120, pivot held-out 27201–27240
and the historical protected partition remain closed.

## Block update

Predict both examples with the current weight. Buffer the first delivery
without changing that weight. After the second delivery, compute one
gradient at that common weight and take a step of 0.30 on the negative
log likelihood divided by two. This matches the first-order scale of
two P0 steps of 0.15 on single targets. No optimizer state or tuning.
P0's sequential steps re-evaluate the gradient after the first update
and can depend on arrival order. Compare block-tagged with the archived
P0 immediate-tagged results as a descriptive comparison.

The tagged arm sees origin timestamps. Structured timing decodes the
first origin from its timestamp and uses the other origin for the second.
Randomized timing falls back to equal credit. The equal-credit arm
averages over both candidate origins for each delivery. Recency assigns
both labels to the latest feature. The bag arm uses only the unordered
count of positive labels and the two buffered features, even under the
structured schedule. Frozen never updates. All arms have the same
opportunities to predict and train.

For feature x_i, let p_i = sigmoid(w x_i). Each distinct compatible
assignment a has log probability l_a = Σ_i log P(a_i | x_i,w) and score
s_a = Σ_i x_i(a_i − p_i). The bag loss is −logsumexp(l_a)/2. Its
negative gradient is Σ_a softmax(l)_a s_a / 2. An equal-label bag has
one distinct assignment and a mixed-label bag has two. The randomized
arrival sequence likelihood for mixed labels differs from the count
likelihood by a constant factor of one half, with the same gradient.
The tagged loss is the same per-example scaling with one true assignment.
The evaluator alone can access private targets at prediction time,
true origins and regime boundaries.

## Measurements and gate

For each schedule, arm and seed, record mean prequential Bernoulli log loss,
hard errors (p ≥ 0.5 predicts one), sampled spike errors, and mean loss in
the first and next 32 decisions after each switch. Split prediction loss
by same/opposite feature and summarize update magnitude, direction and
nonzero rate by feature and label equality, together and separately.
Direction is measured as the sign of the weight change relative to the
evaluator's current rule sign. Count both marginal and joint strata.
Report origin identification accuracy separately, overall and by joint
stratum. Evaluate the bag arm's MAP assignment at the second delivery
using the pre-update weight. Break assignment ties by assigning the first
delivery to slot zero. Equal-label identity remains unresolved in the
bag arm even though the assignment of label values is known. Timing and
tagged recover origins from their contract. Equal credit guesses slot
zero per delivery, and recency guesses slot one. Frozen abstains.

Report median across seeds of mean process CPU time per prediction and
per block-end update. Also report first-delivery buffer CPU separately.
Report maximum logical learner state in scalars, counting weight,
buffered feature timestamps and values, and retained first-delivery fields.
Exclude evaluator, method constants, random draws supplied for pairing,
temporary calculations and Python object overhead. CPU times are excluded
from deterministic reproduction.

Primary contrast per seed is randomized bag loss minus randomized tagged
loss. The engineering gate requires at least 0.02 nats per decision in at
least seven of eight seeds. Report mean and individual differences.
Secondary paired contrasts are equal credit, timing and recency minus
bag, under each schedule. Report structured timing versus tagged and
randomized timing versus equal as contract checks. Compare the remaining
gap with P0 and with the matched equal-credit gap. A substantial closure
is a reduction of at least half of the matched equal-credit gap.
If closure is substantial and the primary gate fails, treat the P0
learning advantage as primarily a baseline weakness. If a gap passes the
gate, assess what the label multiset cannot identify and whether the
effect is tied to symmetry. Report mixed recovery and error outcomes
even if a gate passes. Any next stage requires a second regime and review.
Development results are feasibility evidence on reused seeds.
