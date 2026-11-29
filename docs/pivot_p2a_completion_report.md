# P2A completion report

**NO-GO for a frozen held-out manuscript evaluation.** The update
diagnostic resolves exact ambiguity in both tasks and adds predictive
resolution for isolated loss magnitude in nonmirrored P1B. It failed
the prespecified cross-task screen in P1A. The closest mathematical
precedent is direct. The remaining benchmark contribution is an
evaluated protocol and a negative transfer result. Preserve the
held-out partitions for a separately justified future study.

## Mathematical audit

At a common pre-update weight, the normalized logistic ascent
direction for assignment zero is
`g0 = [(ya − p0) f0 + (yb − p1) f1]/2`.
For assignment one swap the two labels. Subtracting cancels both
prediction terms and gives
`Δg = (ya − yb)(f0 − f1)/2`.
Equal labels or identical features give exactly the same direction
in both assignments. For the model posterior q over assignment zero,
the deviations from the posterior mean are `(1−q)Δg` and `−qΔg`.
Their posterior-weighted squared norms sum to
`Vg = q(1−q)||Δg||²`. This is the trace of a conditional score
covariance with per-example normalization and Euclidean coordinates.

The squared parameter difference for the actual assignment is
`η²(1−q)²||Δg||²` or `η²q²||Δg||²`, depending on the true
origin. Averaging under the model posterior gives `η²Vg`.
The common retention multiplier cancels. The posterior is derived
from permitted clock, features and labels at the current weight,
so the result depends on the posterior model and coordinates.
High confidence can coexist with a wrong assignment. Gradient
agreement and future loss are separate outcomes. The variance
formula instantiates known missing-information theory.
[Novelty decision](pivot_p2a_novelty_decision.md)

## Independent online validation

Twenty new seeds per task. The methods were fixed before running.
P1A compares exact bag or structured timing with tagged block
updates. P1B compares combined tracking with tagged tracking under
each schedule. No per-seed winning-baseline envelope is used.
Positive paired differences favor tagging. Intervals are descriptive
seed-paired normal intervals, without a significance claim.

| Task and clock | Origin MAP | Anonymous minus tagged log loss | Descriptive 95% interval | Seeds ≥ 0.02 |
| --- | ---: | ---: | --- | ---: |
| P1A randomized | 0.643 | 0.08863 | [0.07928, 0.09799] | 20/20 |
| P1B nonmirrored randomized | 0.539 | 0.00172 | [0.00136, 0.00208] | 0/20 |
| P1B nonmirrored partial | 0.750 | 0.00128 | [0.00098, 0.00158] | 0/20 |
| P1B mirrored randomized | 0.505 | 0.02065 | [0.01933, 0.02197] | 13/20 |
| P1B mirrored partial | 0.750 | 0.01489 | [0.01379, 0.01600] | 0/20 |
| Structured, every setting | 1.000 | 0 | [0, 0] | 0/20 |

The large P1A and small nonmirrored P1B development differences
replicated. The weaker origin accuracy in nonmirrored P1B accompanied
a much smaller learning gap. The mirrored control's tagged loss was
0.69594, slightly above the constant 0.5 forecast's 0.69315, so its
paired gap does not establish strong learning. In randomized P1B
nonmirrored, the anonymous loss was lower in the first 32 post-switch
decisions (0.75856 versus 0.76111) and higher in the next 32 (0.42644
versus 0.42542). In P1A, it was higher in both windows
(1.52794 versus 1.13879, then 0.76446 versus 0.43698).

## Isolated update intervention

The oracle and anonymous forks start at the same causal anonymous
pre-update state. They differ by one assignment update. Both then
score identical future decisions with fixed parameters. Neither fork
feeds the original learner. The audit cross-checks the hypothetical
anonymous update against the real learner after each group. Full
1-, 8- and 32-decision windows have separate denominators.

| Randomized task | Equal-gradient groups | Mean squared parameter gap | Signed 32-decision loss gap | Descriptive 95% interval |
| --- | ---: | ---: | ---: | --- |
| P1A | 6,050 / 10,240 | 0.004767 | 0.011317 | [0.010104, 0.012529] |
| P1B nonmirrored | 7,828 / 10,240 | 0.000711 | 0.000185 | [0.000140, 0.000230] |
| P1B mirrored | 4,008 / 10,240 | 0.002585 | 0.001078 | [0.001003, 0.001153] |

All nonmirrored randomized groups had entropy at least 0.8 bits.
The 7,828 zero-separation groups include 7,756 equal-label groups
and 72 additional mixed-label identical-feature groups. All had
exactly zero isolated loss differences. P1A's 6,050 zero-separation
groups include 949 mixed-label identical-feature groups.
P1B's mirrored design uses different feature vectors within a pair,
so its randomized zero-separation groups come from equal labels.
Structured schedules produced zero fork differences in every regime
even where the counterfactual assignments had distinct gradients.

For unequal-gradient randomized forks, cancellation occurred in
50.9% of eligible P1A cases, 65.5% of nonmirrored P1B cases and
39.8% of mirrored P1B cases. These cases had nonzero individual
loss differences, unlike equal-gradient groups. In nonmirrored P1B,
mixed-label, different-feature, high-entropy, noncrossing groups
had 32-decision signed gaps of 0.000360 at low positive variance
(1,261 groups) and 0.001339 at high variance (1,098 groups). The
analogous crossing gaps were −0.001618 and +0.000277, with only
27 and 26 groups. This small observational stratum cannot establish
a stale-feedback effect.

| Randomized task | Entropy and squared parameter gap, r | Vg and squared parameter gap, r | Entropy and absolute 32-decision loss, r | Vg and absolute 32-decision loss, r | Mean improvement and positive seeds |
| --- | ---: | ---: | ---: | ---: | --- |
| P1A | 0.208 | 0.207 | 0.22531 | 0.22559 | +0.00029, 13/20 |
| P1B nonmirrored | −0.351 | 0.895 | −0.190 | 0.294 | +0.484, 20/20 |
| P1B mirrored | Undefined | 1.000 | Undefined | 0.763 | Undefined |

Correlations are means of within-seed correlations on mixed-label,
different-feature full-horizon forks. In P1A the feature separation
is fixed on that stratum and entropy and Vg correlate at 0.996.
In randomized mirrored P1B, entropy is constant and the squared
parameter gap is proportional to Vg. In nonmirrored randomized P1B,
correlations with **signed** loss were 0.019 for entropy and 0.120
for Vg. Absolute effect size and direction of benefit should be
reported separately. The required improvement was +0.10 and at least
15 positive seeds in each of P1A and nonmirrored P1B. P1A failed
both parts.

## Artifacts and verification

- Branch base P1B `3c5431673946cecfbc46ce0b639f4a7c175501ad`.
- Protocol freeze `10c425c54b699f019184ddd020d86a74aeda52f8`.
- Validation and summary implementation freeze
  `bbaf2f6d649c951183c8747da64e650bb8a66983`.
- Final pre-validation math fix
  `3e4fd6e3dc416328cf2f44c892e0cb2fb24e1703`. The first math
  test exposed a roundoff-sized discrepancy in an equal-feature
  fork. Exact equal-feature canonicalization now preserves the
  mathematically identical fork parameters, without changing the
  actual online learner. This fix preceded validation generation.

~~~sh
mkdir -p outputs/pivot_p2a
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p2a > outputs/pivot_p2a/validation.jsonl
uv run --locked python scripts/summarize_pivot_p2a.py outputs/pivot_p2a/validation.jsonl > outputs/pivot_p2a/summary.json
uv run --locked --with matplotlib==3.10.8 python scripts/plot_pivot_p2a.py outputs/pivot_p2a/summary.json paper/figures/pivot_p2a
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv pip check
uv build
uv run --locked python -I scripts/check_package.py
~~~

The 160 validation rows contain 81,920 completed group records.
A second validation run matched byte for byte. The summary contains
per-seed contrasts and correlations, all populated marginal and joint
strata, 1-, 8- and 32-decision loss magnitudes, assignment metrics
and switch results. Empty joint cells are unavailable.

| Artifact | SHA-256 |
| --- | --- |
| Protocol | `9c44d18319b700941d97f107c1f471e914c0d1a68eacc9fe61f3e3b8a962ee2b` |
| validation.jsonl | `da3abb80db3f0be701416840e20725cfae72108d5a5f753d6bbc8e75a6dac025` |
| summary.json | `7dccf1f30f931e674b53b959fc32e665642ca2cca0acea5118282eb94e72e002` |

The full regression suite passed 291 tests with one CUDA skip,
including 28 P2A tests. Lint, formatting, the 20-package dependency
check, source and wheel builds, existing wheel smoke checks and
a P2A wheel import and mathematical smoke passed. Git object
verification, archived P0/P1A/P1B output hashes and the verified
M4D backup checksums matched. The old development APIs and tests
retain their partition guards. Only the original generator bodies
were factored behind those guards for reuse by the separate validation
entry point. No held-out streams were generated. No remote actions
were taken.

The [full draft](../paper/pivot_p2a_full_draft.md) uses IEEE-style
numbered sections and citations. It is Markdown with vector PDF/SVG
figures. Final IEEE template pagination has not been measured.
