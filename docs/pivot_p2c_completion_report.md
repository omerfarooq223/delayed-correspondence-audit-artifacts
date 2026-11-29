# P2C completion report

**Recommendation. REVISE before regular-paper submission.** The
controlled factorial separates the assigned clock prior from candidate
grouping while holding the prediction stream, teacher and tagged
training fixed. It found a positive but small online interaction
against the exact anonymous likelihood. The online magnitude gate
failed. The continuing-fork gate passed on the selected mixed-label
subset. The conjunction failed, and the result does not justify a tag
policy or explain the historical P1A–P1B difference in full.

## Design and controls

The [protocol](pivot_p2c_protocol.md) used eight fresh development seeds
27801–27808, with 128 blocks and 1,024 predictions per seed and cell.
The verified P1B temporal trace, stochastic readout, exact assignment
likelihood, retention and step size were reused. The adapter groups
eight decisions into four publicly identified pairs and evaluates all
four at the same update-time weight. The grouping law and clock law
are assigned independently. Changes to within-pair payloads and
score direction are documented in the [causal analysis](pivot_p2c_causal_analysis.md).

Tagged predictions matched across all nine cells within the frozen
tolerance. The identical-feature and structured cells had zero online
and fork gaps. The equal-label fork sanity check gave zero candidate
and parameter differences. Public delivery passes only time and label,
with candidate membership separately public. The original path is
independent of both cloned fork paths.

## Online factorial

Mean over seeds. Positive gap means higher anonymous loss. Intervals
are descriptive mean ± 1.96 seed standard errors. Mean candidate
distance uses all 4,096 pairs per cell.

| Grouping | Clock | Tagged loss | Anonymous loss | Paired gap [interval] | MAP | Entropy bits | Distance |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Identical | Random | 0.477669 | 0.477669 | 0 [0, 0] | 0.4939 | 1.0000 | 0 |
| Identical | Partial | 0.477669 | 0.477669 | 0 [0, 0] | 0.7371 | 0.8113 | 0 |
| Identical | Structured | 0.477669 | 0.477669 | 0 [0, 0] | 1.0000 | 0 | 0 |
| Near | Random | 0.477669 | 0.477838 | 0.000168 [0.000093, 0.000243] | 0.4910 | 0.9997 | 0.01717 |
| Near | Partial | 0.477669 | 0.477842 | 0.000172 [0.000086, 0.000258] | 0.7371 | 0.8113 | 0.01717 |
| Near | Structured | 0.477669 | 0.477669 | 0 [0, 0] | 1.0000 | 0 | 0.01717 |
| Far | Random | 0.477669 | 0.478697 | 0.001027 [0.000683, 0.001371] | 0.5801 | 0.9977 | 0.06544 |
| Far | Partial | 0.477669 | 0.478631 | 0.000961 [0.000703, 0.001220] | 0.7371 | 0.8054 | 0.06544 |
| Far | Structured | 0.477669 | 0.477669 | 0 [0, 0] | 1.0000 | 0 | 0.06544 |

Mean true-origin mass was 0.49996 and 0.50948 in randomized near
and far, and 0.61847 and 0.62548 in partial near and far. Near had
925 mixed-label pairs and far had 1,089. Within those randomized
subsets the candidate distances were 0.076014 and 0.246148, MAP
was 49.1% and 82.1%, and entropy was 0.99889 and 0.99124 bits.
Equal-label strata had zero separation and one bit under randomization.
Partial near did not improve mean loss over randomized near.

| Seed | Primary online interaction | Far-random mixed continued 32 gap |
| --- | ---: | ---: |
| 27801 | 0.000401 | 0.000917 |
| 27802 | 0.000740 | 0.001295 |
| 27803 | 0.001204 | 0.001350 |
| 27804 | 0.001517 | 0.000610 |
| 27805 | 0.000705 | 0.002738 |
| 27806 | 0.001627 | 0.000190 |
| 27807 | 0.000175 | 0.000414 |
| 27808 | 0.000503 | 0.001006 |
| Mean | 0.000859 | 0.001065 |
| Descriptive interval | [0.000490, 0.001228] | [0.000518, 0.001612] |

The online interaction was positive 8/8 but below the 0.005
magnitude threshold. The continued effect exceeded the 0.001
mean threshold and was positive 8/8. The prespecified combined
screen failed.

The far-random anonymous arm had fewer hard errors per seed
(197.375 versus 198.625) but more sampled errors (322.875 versus
319.625) and higher full-stream log loss. Its first 32 post-switch
predictions had lower loss (1.01977 versus 1.03753), followed by
slightly higher loss in the next 32 (0.50347 versus 0.50331).
These secondary metrics qualify a uniform advantage claim.

## One-time tag and continued learning

There were 112 prespecified forks per cell. The table uses only
selected mixed-label forks. Entries are pooled signed means in nats
per future decision. The decision gate above weights seeds equally.
Frozen and continued branches agree over the first eight decisions
because the next update occurs after those predictions.

| Grouping / clock | Mixed forks | Mean squared parameter gap | Next 1 | Next 8 | Frozen next 32 | Continued next 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Near random | 24 | 0.00003253 | −0.000141 | −0.000047 | −0.000051 | −0.000033 |
| Near partial | 24 | 0.00002722 | −0.000083 | 0.000032 | −0.000015 | −0.000009 |
| Far random | 26 | 0.00032663 | 0.001557 | 0.001808 | 0.001806 | 0.001071 |
| Far partial | 26 | 0.00017879 | 0.001074 | 0.001217 | 0.001132 | 0.000699 |

Far-random mean absolute 32-decision horizon gaps were 0.002214
frozen and 0.001388 continued among mixed forks. Across all 112
far-random forks, the signed continued mean was about 0.000249,
since the equal-label cases have zero effect. The sparse jointly
mixed comparison was smaller. The [causal analysis](pivot_p2c_causal_analysis.md)
addresses why this is insufficient to choose which future tags to buy.
Per-fork anonymous and oracle losses, individual signed gaps,
controls, and seed-level metrics are in the JSONL.

## Reproduction and verification

~~~sh
mkdir -p outputs/pivot_p2c
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p2c > outputs/pivot_p2c/results.jsonl
uv run --locked python -m contextsurvival_snn.evaluation.pivot_p2c --summary > outputs/pivot_p2c/summary.json
uv run --locked ruff check .
uv run --locked ruff format --check .
uv pip check
uv build
uv run --locked python -I scripts/check_package.py
uv run --locked pytest -q
~~~

The 72 development rows reproduced byte for byte, and the summary
regenerated exactly from the archived rows. The initial fork test
expected a mixed pair in one fixture block and found none. The test
was corrected before the sweep to supply a hand-set mixed pair.
The protocol's public membership and exact slot encoding were
clarified in the pre-run implementation commit. No evaluation
threshold or selection rule changed.

| Artifact | SHA-256 |
| --- | --- |
| Frozen protocol | `a5c83086bb87f72f494994d77d2f90f3d805e29024aa6409a384adb02ee64275` |
| results.jsonl | `6466f964eeb66906c0556e6df5777a0adcbed089b033080f2527e7ac765a1be3` |
| summary.json | `09198f5ca5c18eb8f4cfdab7c331d3ad575bed33a39e6d591273d1ee10ee2710` |

The full suite passed 306 tests with one CUDA availability skip.
All 15 P2C tests, lint, formatting, the 20-package dependency check,
source and wheel builds, repository and P2C wheel smoke tests and Git
object verification passed. The M4D backup, archived P0–P2A outputs,
and the NICE source and PDF matched their recorded checksums.

Branch `pivot/p2c-controlled-ablation` starts at P2B
`88eecc6109522f64591dec9c1a77f3050b6964c2`. The protocol freeze was
`fae538ff3c9d06da702719e8644df5dd969e1421`. The implementation and
protocol clarification were committed at
`8c90160d9bfcf7743fdef99492edfee2c14f0a9a`, and the final pre-run
test commit was `d9a0123a204e5eb2a8a07e6185a748dddebd7c5a`.
The results report is committed separately. The manuscript and
novelty claim were left intact. No previous development, validation
or held-out streams were generated. No push, merge or submission
was performed.
