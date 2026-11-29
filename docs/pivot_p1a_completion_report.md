# PIVOT-P1A completion report

**Recommendation for review.** Proceed to a separately frozen P1B
second-regime test. The exact anonymous bag learner did not close the
matched provenance gap on the P0 streams. Randomized bag minus tagged
loss was **0.08344 nats per decision**, exceeding 0.02 on all eight
development seeds. This result is compatible with a task-specific
failure to identify the sign of the target rule. It establishes neither
a general value of tags nor publication readiness.

## Equal-credit information loss

For x₀ = +1 and x₁ = −1, put p = sigmoid(w). The P0 update direction
for one delivered y is

    [(y − p) − (y − (1 − p))] / 2 = 1/2 − p.

The derivative of the equal-credit loss is its negative. Both possible
labels give the same direction, which shrinks nonzero weights toward
zero. P0 applies this rule twice at successive weights. P1A averages
the two directions evaluated at one common weight. Both discard
label-dependent information in opposite-feature blocks.

There were 4,096 unique underlying blocks across seeds. Each schedule
uses these same blocks, so the counts below are counted once.

| Features | Equal labels | Different labels | Total |
| --- | ---: | ---: | ---: |
| Same | 1,639 (40.01%) | 389 (9.50%) | 2,028 (49.51%) |
| Opposite | 385 (9.40%) | 1,683 (41.09%) | 2,068 (50.49%) |
| Total | 2,024 (49.41%) | 2,072 (50.59%) | 4,096 |

Same-feature pairs give the exact tagged gradient at a common weight,
for any count. Equal-label pairs also give the tagged gradient because
the label values are determined even though message identity is
ambiguous. For opposite features and different labels, the bag count
likelihood is p² + (1−p)². It identifies confidence magnitude but is
invariant to w → −w. Its gradient vanishes at zero and otherwise
pushes away from zero. For opposite features with equal labels the
likelihood is p(1−p), which favors smaller magnitude. Under the symmetric
teacher, the count probabilities on opposite-feature pairs are identical
in the two regimes. Only same-feature blocks give the bag evidence of
the rule sign. The tagged arm gets sign evidence from mixed-label
opposite-feature blocks through the missing pairing.

## Exact marginal likelihood and timing

For each distinct assignment a consistent with the count, let
L_a = ∏ᵢ P(aᵢ | xᵢ,w) and s_a = Σᵢ xᵢ(aᵢ − pᵢ). Then

    loss = −(1/2) log Σ_a L_a
    d(loss)/dw = −(1/2) Σ_a [L_a / Σ_b L_b] s_a.

Equal labels give one term. Mixed labels give two terms. Each term
is a sum of stable log-sigmoid values in log space, combined with
max-shifted log-sum-exp. The learner sees two public features and only
the delivered labels. Its origin diagnostic uses MAP under the
pre-update model, while training uses the soft assignment weights.
This is the two-item version of probabilistic count learning with
latent instance labels. Sun, Sheldon and O’Connor derive exact
marginalization with cardinality potentials. Yang, Zhang and Lam use
feature-label matching as another way to use uncertain instance
assignments. EasyLLP estimates individual supervised losses from
aggregates under its sampling assumptions. These methods predate this
experiment. [Sun et al.](https://people.cs.umass.edu/~sheldon/papers/election-icdm2017.pdf) · [Yang et al.](https://proceedings.mlr.press/v157/yang21b.html) · [EasyLLP](https://proceedings.neurips.cc/paper_files/paper/2023/file/3085fd61063840fdb2e6eafac58589f8-Paper-Conference.pdf)

All adaptive arms take one step of 0.30 on a loss normalized per
example after the second delivery. Frozen receives both deliveries
and holds its weight. Every prediction is scored before any update
from its block. Structured timing exactly matched tagged prediction
statistics and randomized timing matched equal credit. The bag arm
deliberately ignores the clock's assignment signal in both schedules.
Its learning path is identical across schedules because the count
does not change.

Block-tagged loss was 0.43209 under both schedules versus the P0
immediate-tagged 0.43317 structured and 0.43319 randomized. The paired
mean differences were approximately −0.00108 and −0.00110 nats,
respectively, with a small improvement on every seed. P0 re-evaluates
the second gradient after the first update. P1A evaluates both at the
same weight, so the tagged update is invariant to arrival order.

## Prediction, recovery and resource results

Errors are mean counts per seed over 1,024 predictions. These predictive
metrics are identical across schedules for each corresponding rule,
with structured timing matching tagged and randomized timing matching
equal credit.

| Arm | Log loss | Hard errors | Sampled errors | First 32 after switch | Next 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tagged / structured timing | 0.43209 | 166.25 | 271.00 | 1.08490 | 0.41526 |
| Bag | 0.51553 | 232.00 | 325.50 | 1.45810 | 0.74024 |
| Equal / randomized timing | 0.50061 | 157.25 | 383.63 | 0.77816 | 0.51397 |
| Recency | 0.50206 | 159.75 | 382.88 | 0.77233 | 0.51612 |
| Frozen | 0.69315 | 521.00 | 510.75 | 0.69315 | 0.69315 |

| Seed | Bag − tagged | Equal − bag | Recency − bag |
| --- | ---: | ---: | ---: |
| 27001 | 0.060592 | 0.006071 | 0.003303 |
| 27002 | 0.086173 | −0.029391 | −0.024477 |
| 27003 | 0.082303 | −0.008307 | 0.001983 |
| 27004 | 0.056986 | −0.001757 | −0.004685 |
| 27005 | 0.068843 | −0.006481 | −0.012632 |
| 27006 | 0.107259 | −0.026950 | −0.028152 |
| 27007 | 0.134619 | −0.060876 | −0.066729 |
| 27008 | 0.070745 | 0.008322 | 0.023656 |
| Mean | 0.083440 | −0.014921 | −0.013467 |

The table applies under both schedules. Timing minus bag equals the
equal-minus-bag column under randomization and the negative of
bag-minus-tagged under structured delivery.

| Randomized arm | Same-feature loss | Opposite-feature loss | Same mean absolute step | Opposite mean absolute step | Same direction | Opposite direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tagged | 0.43522 | 0.42950 | 0.07067 | 0.07031 | 0.621 | 0.623 |
| Bag | 0.52182 | 0.50960 | 0.08535 | 0.04356 | 0.647 | 0.430 |
| Equal / timing | 0.50200 | 0.49945 | 0.09405 | 0.05165 | 0.614 | −0.888 |
| Recency | 0.50258 | 0.50173 | 0.09387 | 0.06977 | 0.613 | −0.715 |
| Frozen | 0.69315 | 0.69315 | 0 | 0 | 0 | 0 |

Direction averages +1 for an update aligned with the evaluator's
current rule, −1 for opposed and 0 for unchanged. Bag updates were
nonzero on 100% of same-feature and 99.71% of opposite-feature blocks
on average. The joint strata show why a positive average direction
does not settle adaptation. In opposite-feature mixed-label blocks
the bag mean absolute step was 0.03385 and mean direction was +0.700.
In opposite-feature equal-label blocks those values were 0.08648 and
−0.752. The positive mixed-label alignment is consistent with
reinforcing the sign learned elsewhere. If the sign is stale, that
same update can reinforce it after a switch.

Origin accuracy was 100% for tags and structured timing and 50% for
equal, recency and randomized timing. Bag MAP recovered 63.99% of
randomized message origins overall, 50.06% on same features and 77.64%
on opposite features. It recovered 83.70% on opposite-feature
mixed-label blocks, where predictions supply assignment evidence.
Same-feature and equal-label cases with tied assignment likelihood
use slot zero for the first delivery and its complement for the
second. Small finite-sample deviations from chance in those cases
do not establish identifiability. The structured bag accuracy was
63.82%, with the clock unused. Frozen abstains.

| Arm | Peak logical scalars | Structured CPU µs predict / buffer / update | Randomized CPU µs predict / buffer / update |
| --- | ---: | --- | --- |
| Tagged | 8 | 0.798 / 0.817 / 2.301 | 0.804 / 0.805 / 2.344 |
| Timing | 7 | 0.810 / 0.577 / 2.074 | 0.813 / 0.560 / 3.381 |
| Bag | 7 | 0.804 / 0.586 / 4.773 | 0.787 / 0.564 / 4.708 |
| Equal | 7 | 0.796 / 0.539 / 3.323 | 0.808 / 0.563 / 3.349 |
| Recency | 7 | 0.798 / 0.570 / 1.708 | 0.794 / 0.551 / 1.655 |
| Frozen | 7 | 0.782 / 0.531 / 0.962 | 0.774 / 0.543 / 0.979 |

Peak state consists of a weight, two timestamp/feature pairs and the
first message's timestamp and label, plus the authorized origin for
tagged. CPU times are medians of per-seed means and include clock
measurement overhead. These are logical state and host implementation
costs.

## Scientific gate and P1B design

- **A. Gap closure.** The matched equal-credit gap was 0.06852 nats.
  The exact bag gap was larger by 0.01492 on average. It beat equal
  credit in two seeds and recency in three. P0 equal credit discarded
  signal, but replacing it with exact count likelihood did not account
  for the observed tagged advantage.
- **B. Remaining gap.** The gate passed in 8/8. For opposite-feature
  mixed-label blocks, the absent pairing determines which feature
  carries the positive target. The bag likelihood cannot resolve the
  regime sign from this stratum. Exact marginalization is an appropriate
  comparator for the stated model. Its development loss is not a bound
  on all possible causal anonymous learners.
- **C. Mixed outcomes.** The bag had fewer sampled errors than equal
  credit but more hard errors and higher log loss, with substantially
  worse switch-aligned loss. Tagged also trailed equal credit on hard
  errors and in the first switch window. These outcomes distinguish
  calibration, recovery and attribution.

**Proposed P1B.** Issue paired predictions at 40g and 40g+20 ms
for group g. Put the two feedback slots at 40g+85+B and 40g+95 ms,
where B is a fair public timing bit. Several groups remain outstanding
simultaneously. Public slot rules reveal group membership. In structured
delivery B gives the first origin within that group. In random delivery
an independent fair bit gives the first origin. Hold input, teacher
targets, all delivery slots and initialization paired across schedules.
Use the same post-second-delivery update time in each arm. Randomize
private context switches independently of the schedule, including
switches between the two decisions and switches after issuance but
before delivery. Report crossing and noncrossing groups separately.

Use two presynaptic channels whose relative order encodes one feature
and whose short/long gap encodes a second. Independently vary channel
order and interval, and use a noisy logistic teacher with a nonzero
bias and two unequal coefficients. Change one coefficient while the
other remains stable. The resulting logits need not be complements
within a pair. Keep a deliberately mirrored subset as a control.
Check that under both teacher regimes the public count likelihood
differs on the nonmirrored subset. Compare clock-only, count-only,
clock-plus-payload, and tagged prediction under the same update
timing. Add a causal tracking baseline that can discount stale
evidence using public history and is equally available to tagged and
anonymous arms.

The falsifiable question is whether a matched tag advantage remains
on nonmirrored, cross-switch streams after the payload becomes
informative about the change. If the gap concentrates on mirrored
pairs or disappears against a matched tracking learner, narrow the
candidate to the demonstrated identifiability condition. A gap in
nonmirrored cases would motivate testing whether partial clock leakage
predicts recovery and loss on an independently frozen task. P1B
remains a design for review.

## Verification, artifacts and Git

Base P0 is `59dbf899cf7c987298e14771c72c54df5c6d7133`. The protocol,
evaluation and tests were committed before development execution at
`50b2b856ca72ce869b1775da6bd542be9d1d0ab2`. The protocol SHA-256 is
`d205f029f9b26b4879693436f8485439f1b98f095ac82e2fd6928b0029d05dcf`.

Run the following from the project root.

~~~sh
mkdir -p outputs/pivot_p1a
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p1a > outputs/pivot_p1a/results.jsonl
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p1a --timed > outputs/pivot_p1a/timed.jsonl
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv pip check
uv build
uv run --locked python -I scripts/check_package.py
~~~

The 96 untimed per-seed rows reproduced byte for byte. The timed
run matched all scientific fields after CPU fields were removed.

| Artifact under outputs/pivot_p1a | SHA-256 |
| --- | --- |
| results.jsonl | `ed8cac36214d2214ffcdc539b247bba50fabeb68305dd9c30a111aa9ad8f7953` |
| timed.jsonl | `2d31a59474e75097f0efc092c4cf06a8f0274408d59880d65a32b85a7889aad6` |

All 71 P1A tests passed, including independent direct-probability
finite differences, hand-calculated gradients, historical P0
equal-credit updates, causal delivery guards and partition guards.
The full suite passed 232 tests with one CUDA availability skip.
Lint, formatting, the 20-package dependency check, source and wheel
builds, repository package smoke checks and a P1A wheel import and
likelihood smoke passed. Git object checks, the historical backup
checksum check and both P0 output hashes passed.

The branch is `pivot/p1a-payload-aware`. The tracked changes add
only P1A files. The reproducible JSONL files are ignored in a
separate output directory. The original manuscripts, P0 implementation
and results, CSE historical branches and backup are preserved. No
validation or held-out data were generated. No remote actions were taken.
