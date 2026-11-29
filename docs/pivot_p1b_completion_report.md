# PIVOT-P1B completion report

**NO-GO for a general provenance advantage claim.** The nonmirrored
development regime missed the 0.02-nat screen in all eight seeds.
The mean matched tagged advantage was 0.00201 nats per decision.
The mirrored control also missed its screen, with three of eight
seeds passing. P1A remains evidence for its original symmetric task.
This second regime does not support scaling that effect into a general
NICE regular-paper claim.

## Frozen design and audit

P1B uses eight new seeds, 27401–27408. Two channels integrate actual
spikes with an 8 ms exponential decay in reset-per-decision windows.
A Bernoulli escape readout samples a spike from a logit with two
channel weights and a bias. The nonmirrored teacher uses the same
model class and switches one coefficient. The mirrored control
swaps channel ages within groups and flips both opposing teacher
coefficients. Same-regime mirrored groups have complementary teacher
probabilities. Groups crossing a switch need not be complementary.

The public event stream shares group membership, input events and
delivery times across schedules. It exposes only current inputs and
delivered labels. The tagged interface additionally exposes origin
time. Structured, randomized and partial schedules encode the first
origin in the clock with reliability 1, 0.5 and 0.75, respectively.
The second origin is the complement. Each learner predicts before
feedback and trains only when the group completes. Features are
stored at prediction, with the gradient evaluated at update-time
parameters. Exact assignment marginalization uses both permutations
with their clock or uniform priors. In equal-label groups, both
assignments imply the same training targets and the posterior remains
the prior. Tracking multiplies the old parameters by 0.985 at each
group update for both matched arms.

Structured clock and combined matched tagged prediction statistics,
assignments and trajectories exactly in all seeds and regimes.
Randomized clock matched equal credit, and randomized combined
matched bag. The chronological replay and validation tests cover
integration, independent gradient checks, overlap, stale delivery,
message projection, nonmirrored teaching, determinism and partition
guards. A pre-run test exposed a terminal replay guard that expected
predictions after the declared stream end. The fix was committed before
development output generation. The supplemental wheel smoke initially
used exact floating-point equality for a posterior of one half and
passed with a tolerance. The frozen implementation and results retain
floating-point MAP comparisons. Near-ties can choose either side at
machine precision, so interpret chance-level MAP together with
posterior mass and entropy.

## Primary comparison

The best eligible anonymous loss was from combined tracking in every
seed of both regimes. The primary contrast therefore uses tagged
tracking as its matched reference. The untracked bag and combined are
identical under randomization. Positive differences favor tagging.

| Seed | Nonmirrored matched | Nonmirrored bag − tagged | Nonmirrored best − plain tagged | Mirrored matched |
| --- | ---: | ---: | ---: | ---: |
| 27401 | 0.002869 | 0.001310 | −0.003599 | 0.019816 |
| 27402 | 0.002343 | 0.002404 | −0.004075 | 0.014267 |
| 27403 | 0.001732 | 0.000751 | −0.003289 | 0.024464 |
| 27404 | 0.003106 | 0.002381 | −0.002091 | 0.022963 |
| 27405 | 0.000826 | 0.000873 | −0.002488 | 0.017559 |
| 27406 | 0.001340 | 0.000981 | −0.004113 | 0.017242 |
| 27407 | 0.002233 | 0.002824 | −0.004048 | 0.020031 |
| 27408 | 0.001627 | 0.000081 | −0.002615 | 0.017784 |
| Mean | 0.002010 | 0.001451 | −0.003290 | 0.019266 |
| Seeds ≥ 0.02 | 0/8 | 0/8 | 0/8 | 3/8 |

The retrospective envelope is an engineering screen, not a tuned
or deployable learner. The fixed matched comparison reaches the
same decision. P1A's 0.08344-nat gap did not transfer. The gap was
already small with equal credit in the nonmirrored regime, so the
collapse cannot be attributed to a gain from marginalization alone.

## Prediction and context change

Mean randomized loss and mean error counts over 1,024 predictions per
seed. Every row uses the same teacher draws within its regime.

| Regime | Rule | Loss | Hard errors | Spike errors | First 32 after switch | Next 32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Nonmirrored | Frozen | 0.69315 | 497.625 | 511.250 | 0.69315 | 0.69315 |
| Nonmirrored | Tagged | 0.43904 | 164.625 | 261.125 | 0.83371 | 0.39333 |
| Nonmirrored | Equal / clock | 0.44020 | 164.375 | 262.125 | 0.82772 | 0.39168 |
| Nonmirrored | Bag / combined | 0.44049 | 164.500 | 260.875 | 0.83128 | 0.39215 |
| Nonmirrored | Tagged tracking | 0.43374 | 161.750 | 277.750 | 0.76499 | 0.39594 |
| Nonmirrored | Combined tracking | 0.43575 | 162.375 | 279.250 | 0.76474 | 0.39662 |
| Mirrored | Frozen | 0.69315 | 506.125 | 513.750 | 0.69315 | 0.69315 |
| Mirrored | Tagged | 0.71087 | 487.875 | 508.125 | 0.80539 | 0.76986 |
| Mirrored | Equal / clock / bag / combined | 0.71881 | 511.750 | 516.250 | 0.72546 | 0.71776 |
| Mirrored | Tagged tracking | 0.69815 | 470.000 | 504.875 | 0.76237 | 0.72976 |
| Mirrored | Combined tracking | 0.71742 | 514.000 | 514.875 | 0.72349 | 0.71713 |

In the mirrored control even tagged tracking had worse log loss than
frozen. The matched gap there is a difference between methods that
underperformed frozen on the primary scoring rule.

A maximum of five examples and three groups were outstanding, with
3.492 outstanding examples on average immediately before prediction.
For every seed, 1,022 of 1,024 predictions had older groups pending.
Nonmirrored mean loss on those predictions was 0.43854 tagged,
0.43999 bag, 0.43323 tagged tracking and 0.43524 combined tracking.
These values describe performance under overlap. There is no isolated
delay or overlap intervention.

Each seed had eight crossing groups, two with a switch between
decisions and six with both decisions before a switch. Fourteen
targets were stale at group update. The table below scores predictions
belonging to those groups at their original decision times. It does
not measure a causal effect of applying stale updates.

| Randomized arm | Crossing | Noncrossing | Switch within pair | Switch after pair | Equal labels | Mixed labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nonmirrored tagged | 0.49204 | 0.43819 | 0.91219 | 0.35199 | 0.25108 | 1.04996 |
| Nonmirrored bag | 0.49243 | 0.43966 | 0.90845 | 0.35375 | 0.25309 | 1.04963 |
| Nonmirrored tagged tracking | 0.47622 | 0.43306 | 0.84376 | 0.35371 | 0.26764 | 0.97290 |
| Nonmirrored combined tracking | 0.47696 | 0.43509 | 0.84112 | 0.35558 | 0.26995 | 0.97397 |
| Mirrored tagged | 0.68061 | 0.71135 | 0.70603 | 0.67214 | 0.72610 | 0.70120 |
| Mirrored bag | 0.73129 | 0.71861 | 0.70574 | 0.73981 | 0.72162 | 0.71701 |
| Mirrored tagged tracking | 0.69033 | 0.69828 | 0.69873 | 0.68754 | 0.72254 | 0.68259 |
| Mirrored combined tracking | 0.72836 | 0.71725 | 0.70341 | 0.73667 | 0.72062 | 0.71537 |

Both nonmirrored tracking arms reduced early post-switch loss by
roughly 0.07 nats relative to their nontracking counterparts, with
a small cost in the next window and more sampled-spike errors overall.
The first windows include predictions made with stale targets still
queued and after some have arrived. Neither learner detects switches
or discards old labels. A stale-label suppression counterfactual would
be needed to isolate their effect.

The artifacts include all sampled parameter trajectories. For example,
nonmirrored randomized mean channel-0 weights at completed groups
112, 240, 368 and 512 were (1.329, −0.872, 1.002, −1.353) for
tagged and (0.967, −0.724, 0.844, −0.974) for bag. The mirrored
randomized bag retained equal channel weights throughout from equal
initialization, whereas tagged learned opposing weights. This is a
symmetry of the likelihood and optimizer path, not a limit on all
anonymous algorithms.

## Origin identification and costs

| Nonmirrored schedule and arm | Loss | Origin MAP accuracy | True-origin mass | Entropy, bits |
| --- | ---: | ---: | ---: | ---: |
| Structured clock / combined / tagged | 0.43904 | 1.000 | 1.000 | 0.000 |
| Randomized clock / equal | 0.44020 | 0.512 | 0.500 | 1.000 |
| Randomized bag / combined | 0.44049 | 0.544 | 0.506 | 0.997 |
| Randomized combined tracking | 0.43575 | 0.546 | 0.505 | 0.998 |
| Partial bag | 0.44049 | 0.548 | 0.506 | 0.997 |
| Partial clock | 0.43955 | 0.759 | 0.630 | 0.811 |
| Partial combined | 0.43985 | 0.759 | 0.634 | 0.806 |
| Partial combined tracking | 0.43504 | 0.759 | 0.633 | 0.808 |

On randomized nonmirrored mixed labels, bag MAP was 0.636 with
mean true-origin mass 0.524 and entropy 0.986 bits. Equal labels
gave posterior mass 0.500 and one bit. Crossing versus noncrossing
bag MAP was 0.563 versus 0.543, based on only eight crossing groups
per seed. In the mirrored randomized control bag MAP was about
0.497 with one bit of entropy. In partial delivery, adding payload
to the clock increased true-origin posterior mass slightly in the
nonmirrored regime without improving hard MAP or log loss relative
to clock alone. The partial combined tracking gap versus tagged
tracking was 0.00131 nats. Origin identifiability and prediction
quality are distinct outcomes.

| Randomized nonmirrored rule | Logical scalars | CPU µs per spike / prediction / first delivery / update |
| --- | ---: | --- |
| Frozen | 22 | 0.626 / 1.520 / 0.831 / 0.902 |
| Tagged | 23 | 0.648 / 1.588 / 0.890 / 6.297 |
| Clock | 22 | 0.651 / 1.572 / 0.862 / 6.247 |
| Equal | 22 | 0.667 / 1.569 / 0.884 / 6.175 |
| Bag | 22 | 0.644 / 1.604 / 0.837 / 6.282 |
| Combined | 22 | 0.659 / 1.597 / 0.879 / 6.547 |
| Tagged tracking | 23 | 0.647 / 1.588 / 0.912 / 6.327 |
| Combined tracking | 22 | 0.647 / 1.613 / 0.860 / 6.465 |

CPU figures are medians of per-seed means and include timing overhead.
Logical state counts parameters, clock and decision state, two traces,
pending group keys, buffered features and first message fields.
These are host measurements of a small model.

## Reproduction and preservation

Base P1A is `1c6ec5baa7ca315bfbdca3ee317b5403f8b4267e`.
Protocol freeze is `c304c2f6e282cdba881fa8b625e28e37db4b68c9`.
Implementation and tests are `752e620ed1fa46b6d7ca6d9e31afec172537d127`.
Final pre-run replay guard fix is `e04e9dcdcc950f9081eca11a8016a1444a33370b`.
Protocol SHA-256 is
`d4e10d958b55363a752c2ffcf010a5576b47e2d6f19955004a586cbefcd0a51e`.

~~~sh
mkdir -p outputs/pivot_p1b
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p1b > outputs/pivot_p1b/results.jsonl
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p1b --timed > outputs/pivot_p1b/timed.jsonl
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv pip check
uv build
uv run --locked python -I scripts/check_package.py
~~~

The 384 untimed rows reproduced byte for byte and matched all
non-CPU timed fields. The SHA-256 values are
`7ca65b40ce994c835122b39593b17c38f042d0714579cdd30c90112e512033de`
for results.jsonl and
`65eded6225d554d3e4228a3975c2afcac53b61cfa450e4cc714787c92447f84a`
for timed.jsonl. The old CSE, P0 and P1A tracked files were untouched.
No validation or held-out seed was generated. The full regression
suite passed 263 tests, with one CUDA availability skip, including
31 new P1B tests. Ruff lint and formatting, the 20-package dependency
check, source and wheel builds, repository wheel checks and the P1B
wheel smoke passed. Git object verification, both historical pivot
output hash pairs and the M4D backup checksums matched. The branch
is `pivot/p1b-second-regime` and the tracked working tree is clean
after the reporting commit. No remote actions were taken.

## What remains for publication

A defensible paper could investigate when origin recovery and learning
decouple, with P1A as a symmetry example and P1B as a falsification
case. It would need an independently frozen confirmatory protocol,
uncertainty on paired effects, stronger causal tracking and payload
comparators, and explicit controls for overlapping versus isolated
delays and stale-label handling. Eight crossing groups per seed give
limited resolution. The synthetic tasks, fixed optimizer and small
neuron support neither general hardware claims nor scalability claims.
A deeper benchmark novelty check is still required.
