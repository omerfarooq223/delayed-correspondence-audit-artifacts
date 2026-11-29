# P3B controlled factorial results

Study A evaluated 72 cells at four paired states across eight development seeds, producing 2,304 rows. The original frozen radius screen passed. Variance ranked the magnitude of continued loss changes better than entropy under the precommitted restricted grid. The directional proxy and mean disclosure-benefit screens failed.

## Frozen and continued outcomes

| Prespecified contrast (nats per prediction) | Mean | Descriptive 95% seed interval | Positive seeds | Gate |
|---|---:|---|---:|---|
| Radius 2 − 0.5, absolute frozen loss, predictive axis | +0.016422 | [0.009633, 0.023211] | 8/8 | Pass |
| Radius 2 − 0.5, absolute frozen loss, nuisance axis | +0.002145 | [0.001523, 0.002768] | 8/8 | Pass |
| Anonymous − tagged, signed frozen loss, target predictive cell | −0.014848 | [−0.026478, −0.003217] | 1/8 | Descriptive |
| Anonymous − tagged, signed continued loss, target predictive cell | −0.014426 | [−0.025684, −0.003169] | 1/8 | Fail |
| Anonymous − tagged, teacher-expected continued loss, target cell | −0.015192 | [−0.025708, −0.004676] | 1/8 | Descriptive |

The radius contrasts and target cell use mixed labels, k=2 and a random clock. The target signed-loss cell fixes radius 2 on the predictive axis. Five of its 32 nested state–seed forks improved by at least 0.002 nats after disclosure, 25 worsened by at least that amount, and two fell between the thresholds. These counts describe the preselected cell. They do not establish a reproducible positive-mean regime. Correct tags reveal the correspondence of the imposed teaching labels. Those labels are balanced and randomly allocated within a group, so they need not agree with the future teacher. The nuisance radius contrast clears the point threshold narrowly and its interval includes 0.002.

Across 1,024 imperfect-clock, equal-label or zero-radius rows, physical origin uncertainty coexisted with numerical update equivalence. In the 512 active mixed-label rows with positive radius and imperfect clock, every realized parameter gap was nonzero and 273 continued horizon-mean loss gaps had absolute value below 0.002. That threshold measures similarity of aggregate loss, which can hide pointwise changes. The archive includes mean absolute pointwise loss differences.

## Proxy test

Each seed ranks the same 64 state–cell rows. Intervals describe eight seed coefficients, not 512 independent observations. Positive signed loss means disclosure helps.

| Proxy | Spearman rho vs absolute continued loss [95% interval] | Positive | Spearman rho vs signed benefit [95% interval] | Positive |
|---|---|---:|---|---:|
| Physical assignment entropy | −0.098 [−0.218, 0.022] | 2/8 | +0.026 [−0.049, 0.101] | 4/8 |
| Conditional batch score variance | +0.418 [0.353, 0.483] | 8/8 | −0.146 [−0.268, −0.025] | 1/8 |
| Public predictive KL | +0.403 [0.216, 0.590] | 8/8 | −0.114 [−0.332, 0.103] | 3/8 |
| Realized squared update gap, evaluator only | +0.810 [0.721, 0.900] | 8/8 | −0.336 [−0.549, −0.122] | 0/8 |

The variance-minus-entropy absolute-rank improvement was +0.517 [0.384, 0.649], positive in 8/8, clearing the +0.10 screen. Variance, predictive KL and the evaluator-only gap passed the absolute 0.30/6-of-8 screen. All signed screens failed. No correlations were undefined. The strong evaluator-only result concerns a gap that requires the true assignment. Its coefficient is diagnostic and does not give a public selector. The small difference between variance and KL provides no basis for a superiority claim. Correlations pool the controlled radius, orientation, clock and size levels within each seed. They do not establish ranking reliability within a single fixed deployment regime.

## Clock, size and geometry

The following fixed radius-2 mixed-label slice shows every clock and size for both axes. Exact permutation recovery is fractional on ties. Physical entropy is divided by log(k!). Recovery chance is 0.5 at k=2 and 1/24 at k=4.

| Axis | Clock | k | Recovery | Normalized entropy | Batch variance | Absolute continued loss |
|---|---:|---:|---:|---:|---:|---:|
| Predictive | 0 | 2 | 0.473 | 0.947 | 0.00464 | 0.01950 |
| Predictive | 0 | 4 | 0.047 | 0.984 | 0.00318 | 0.01306 |
| Predictive | 0.5 | 2 | 0.754 | 0.801 | 0.00372 | 0.01545 |
| Predictive | 0.5 | 4 | 0.516 | 0.685 | 0.00251 | 0.00994 |
| Predictive | 1 | 2 | 1 | 0 | 0 | 0 |
| Predictive | 1 | 4 | 1 | 0 | 0 | 0 |
| Nuisance | 0 | 2 | 0.457 | 0.997 | 0.00498 | 0.00267 |
| Nuisance | 0 | 4 | 0.057 | 0.999 | 0.00333 | 0.00258 |
| Nuisance | 0.5 | 2 | 0.770 | 0.813 | 0.00376 | 0.00242 |
| Nuisance | 0.5 | 4 | 0.516 | 0.691 | 0.00257 | 0.00218 |
| Nuisance | 1 | 2 | 1 | 0 | 0 | 0 |
| Nuisance | 1 | 4 | 1 | 0 | 0 | 0 |

Under random timing and k=2, the nuisance axis had slightly larger local variance but much smaller continued loss magnitude. The axis changes the relation of the update to the teacher, even when feature radius is held constant. The size contrast also changes grouping and the number of compatible assignments. A higher size can increase origin uncertainty while decreasing the realized prediction change in this design.

The common pending window caused an actual intervening update in every continuing fork. The largest absolute change from the frozen signed gap was 0.003668 nats. The original empty-queue next-32 schedule places its first new update after the scoring horizon and is represented by the frozen contrast. The empirical continuation result covers one later update, with independent clone weights and identical arrived evidence.

Full cells include collapsed label entropy, candidate score diameter, realized disagreement, no-update, tagged, exact, EasyLLP, GeneralUPM and PM losses. At partial clock the latter three ignore the public clock field, so those rows cannot support an equal-information estimator ranking. See [factorial_summary.json](../experiments/p3b/factorial_summary.json) and [raw rows](../experiments/p3b/factorial.jsonl). The runner took 4.59 seconds on CPU with peak RSS 40,812,544 bytes.
