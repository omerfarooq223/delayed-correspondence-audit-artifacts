# PIVOT-P0 completion report

## Decision for external scientific review

**GO for scaling the candidate after external review.** The eight-seed
development experiment passed both frozen loss gates. Under structured
delivery the clock recovered every origin and reproduced the tagged
learner's predictions. Under randomized delivery the timing-only
posterior had one bit of entropy and tagging lowered mean log loss
by 0.06817 nats per decision relative to timing inference. This establishes
a learning effect for the tested rules in the constructed task. A regular
submission requires replication, a second regime, a matched payload-aware
learner and a deeper novelty review.

## Preservation

Read the M4C completion report, specification, tables, paper feasibility
review and novelty matrix, and the M4D supervisor brief, archive index
and future research plan. Checked local history and ran Git object
verification. The proposal manifest, M1B recorded file hashes, M4D archive
fingerprints, M4A configuration/protocol/runner/output hashes, M4B output
hashes and M4C pair digest matched. The M4A untimed scientific digest
matched for both archived original and reproduced runs.

The backup is at
`<PRIVATE_LOCAL_PATH>`.
It contains `research.bundle` (all eight pre-pivot local branches),
`outputs.tar.gz` (all pre-pivot ignored outputs), `branches.txt` and
`SHA256SUMS`. Bundle verification and all checksum checks passed.
The first temporary import used an unborn branch named main, which Git
refused to overwrite. A fresh temporary repository with an independent
initial branch imported all eight refs. Branch tip IDs matched the manifest.
It checked out M4D, passed object verification and extracted outputs
matching the original directory byte for byte.

| Backup file | SHA-256 |
| --- | --- |
| branches.txt | `8c221e3b3625a38b9b06a9599bc79427d0d0d9970712ceb693a5dfdc26f9f247` |
| research.bundle | `d56bc716749790c6886999768aceaa9b9dafa40756edb55444228922742782c6` |
| outputs.tar.gz | `df349c78942cd725c8bbfab809c7148c379d2fcccd2988b8681d331408aa1bbf` |

The base remains M4D at `1a385b438a68201b406962ba4ffba51db401f186`.
Every tracked pivot change is a new file. The approved proposals, H1–H4,
frozen experiments and historical held-out guard are intact. No remote
actions were taken.

## Novelty boundary

The [primary-source comparison](pivot_p0_novelty_boundary.md) records
recoverability, ambiguity, disclosure and learning for each close work.
NeuroBench, Neuromorphic Sequential Arena and TEMPO benchmark temporal
processing and robustness. E-prop and BrainTrace train online, and CET
tests actual learning with fixed, mistuned and variable delays. Anonymous
bandit studies already establish learning consequences of unknown origins.
Delayed continual learning supplies the closest tagged supervised benchmark,
and label proportions supplies a close anonymous supervised baseline.
No reviewed source jointly tests the proposed timing and tag interventions
on paired spike-learning streams. This was a focused search, with the TEMPO
comparison scoped to its accessible author record and implementation.
The unpaired supervision and label-proportion literatures remain the
highest collision risks.

## Task and learning evidence

The [protocol](pivot_p0_protocol.md) was committed before execution in
`eeee7a5af63f02af903b813d317b1da28517a559`. Its SHA-256 is
`d0ccc008ad01c700f9550cc9270cd0b3a81a7c97db82893275b82ce1a641b1e2`.
The new runner reuses the existing integer-microsecond validation,
spike payloads and interval constants. Its block replay projects one
event at a time. The historical replay and unit probes serve the
diagnostic contract and were left intact.

The neuron emits a Bernoulli spike with probability sigmoid(w·x),
where x is decoded from two presynaptic spikes. At each delayed binary
target the common update is
`w += 0.15 × Σ_j q_j (y − sigmoid(w·x_j)) x_j`.
This is the negative gradient of the current weight's weighted
Bernoulli log loss on the buffered inputs. The evaluator scores the
recorded decision probability before teaching and never passes target
or regime metadata to prediction. In a controlled test, opposite labels
at the same delivery changed the weight by ±0.075 times the origin
feature and changed the next decision's spike probability in opposite
directions. In the stream, tagged learners made 1,024 nonzero updates
per seed and changed 1,022 of 1,024 probabilities from the frozen
control. Their log loss was lower than frozen in every seed. Sampled
spike errors also fell.

## Origin recovery

| Schedule | Rule | Hard accuracy | Two supported origins | Weight entropy, bits |
| --- | --- | ---: | ---: | ---: |
| Structured | Recency | 0.50 | 0% | 0 |
| Structured | Equal credit | 0.50 | 100% | 1 |
| Structured | Timing | 1.00 | 0% | 0 |
| Structured | Tagged | 1.00 | 0% | 0 |
| Randomized | Recency | 0.50 | 0% | 0 |
| Randomized | Equal credit | 0.50 | 100% | 1 |
| Randomized | Timing | 0.50 | 100% | 1 |
| Randomized | Tagged | 1.00 | 0% | 0 |

Recency and equal credit show the support of update weights. Timing and
tagged support describe the stated origin information contracts.
The randomized same-feature stratum has 4,056 deliveries across the eight
seeds. Timing accuracy is 0.50 and ambiguity is 100% in that stratum.
The 0.50 hard accuracy is exact by design since a fixed tie choice is
correct once per pair. With identical features, the two label assignments
are exchangeable even after observing both payloads. For differing
features the payload can shift the origin posterior, so the one-bit result
for the whole stream concerns timing only. Across all blocks both
permutations have positive likelihood under independent teacher noise.

## Prequential performance

Means across eight seeds, each with 1,024 predictions per arm. Error
columns are counts per seed. Switch windows pool the three switches per
seed. Cumulative excess is the difference from the frozen learner's
cumulative log loss, in nats.

| Schedule | Rule | Log loss | Hard errors | Spike errors | Cumulative excess | First 32 after switch | Next 32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | Frozen | 0.69315 | 521.00 | 510.75 | 0.00 | 0.69315 | 0.69315 |
| Structured | Recency | 0.50278 | 160.50 | 383.63 | −194.94 | 0.77530 | 0.51810 |
| Structured | Equal credit | 0.50138 | 157.75 | 383.63 | −196.37 | 0.78146 | 0.51634 |
| Structured | Timing / tagged | 0.43317 | 166.75 | 271.88 | −266.22 | 1.09067 | 0.41876 |
| Randomized | Recency | 0.50280 | 161.00 | 383.38 | −194.91 | 0.77553 | 0.51871 |
| Randomized | Equal credit / timing | 0.50136 | 157.75 | 383.75 | −196.39 | 0.78148 | 0.51658 |
| Randomized | Tagged | 0.43319 | 166.75 | 272.00 | −266.20 | 1.09072 | 0.41893 |

The origin-informed learner did worse in the first 32 predictions after a
switch and made nine more hard errors per seed than equal credit overall.
Its advantage appears in the proper scoring loss and realized spike
errors, alongside larger early switch costs. Both deliveries in a block
precede the next prediction. This measures adaptation to a changed rule
without testing labels that cross a switch.

| Seed | Structured equal minus timing | Randomized timing minus tagged |
| --- | ---: | ---: |
| 27001 | 0.066508 | 0.066361 |
| 27002 | 0.056440 | 0.056434 |
| 27003 | 0.073602 | 0.073778 |
| 27004 | 0.054762 | 0.054759 |
| 27005 | 0.061991 | 0.062033 |
| 27006 | 0.079949 | 0.079778 |
| 27007 | 0.073817 | 0.073646 |
| 27008 | 0.078641 | 0.078590 |
| Mean | 0.06821 | 0.06817 |

Both contrasts cleared 0.02 nats and were positive on all eight seeds.
Structured timing and tagging agreed exactly on prediction statistics.
Randomized timing and equal credit agreed exactly. Tag performance was
similar across schedules. That cross-schedule comparison is descriptive
because changing the order of updates also changes the training path.

| Schedule | Rule | Peak logical scalars | CPU µs/decision | CPU µs/delivery |
| --- | --- | ---: | ---: | ---: |
| Structured | Frozen | 5 | 0.658 | 0.643 |
| Structured | Recency | 5 | 0.654 | 1.419 |
| Structured | Equal credit | 5 | 0.632 | 1.374 |
| Structured | Timing | 6 | 0.648 | 1.510 |
| Structured | Tagged | 5 | 0.653 | 1.792 |
| Randomized | Frozen | 5 | 0.664 | 0.627 |
| Randomized | Recency | 5 | 0.642 | 1.426 |
| Randomized | Equal credit | 5 | 0.634 | 1.399 |
| Randomized | Timing | 5 | 0.657 | 1.387 |
| Randomized | Tagged | 5 | 0.649 | 1.793 |

Resource times are medians of per-seed process CPU means, with timer
overhead included. They exclude evaluator work and generation.
Learner state counts one weight, two timestamp/feature pairs and one
remembered origin for structured timing. The output draws are supplied
externally for pairing. State counts exclude configuration, evaluator
and Python allocation overhead.

## Verification and reproduction

From the locked environment:

~~~sh
mkdir -p outputs/pivot_p0
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p0 > outputs/pivot_p0/results.jsonl
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p0 --timed > outputs/pivot_p0/timed.jsonl
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
~~~

The 80 untimed per-seed rows reproduced byte for byte. SHA-256 is
`476bc0a800892225feb47a59f43b0831e0938350b1f5d1130c7e7e7b4829e86e`.
The timed run reproduced all scientific fields after dropping two CPU
columns. Its original file hash is
`0addbf31a17b80e20e17b93354f15a6c3e94e2edbf6153c4311bf573ca74681c`.
The full suite passed 161 tests with one CUDA availability skip. Ruff
lint and format checks passed. Tests cover development gating,
paired streams, clock-only decoding, identical public prefixes with
swapped private assignments, rejection of tags on public interfaces,
rejection of teaching before prediction, and the effect of an actual
delayed label on a future prediction. New data used development seeds
27001–27008 only.

Git verification on `pivot/feedback-provenance-audit` found a clean
tracked working tree after the local commit. Relative to M4D, the branch
adds four Markdown files, the runner and its tests. The new JSONL files
are ignored and live separately under `outputs/pivot_p0/`.

## Requirements for a regular submission

- Fit the causal payload-aware marginal likelihood over assignments with
  the same feature memory and compute budget. For a fair comparison, test a
  tagged learner with the same block update timing as the bag learner.
- Replicate on a meaningfully different stream, including feedback that
  crosses a switch. Include a faithful temporal-memory or recurrent online
  spiking comparator where it addresses the same contract.
- Freeze validation and held-out inference, effect intervals and scheduling
  controls independently. Test partial leakage and larger candidate sets.
- Complete the novelty search around unpaired labels and timestamp-based
  association, then confirm venue fit and page count in the IEEE template.

The [working manuscript](../paper/pivot_p0_manuscript.md) leaves results
and claims that depend on replication as placeholders.
