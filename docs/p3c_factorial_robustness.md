# P3C factorial robustness

We verified all 2,304 archived rows against the complete 8-seed × 4-state × 72-cell grid. The original magnitude and signed-benefit analyses remain in [P3B](p3b_controlled_factorial_results.md). This post-outcome diagnostic restricts proxy comparisons to the same 16 active cells and changes the ranking estimand explicitly.

For each seed, rank the four states separately within each cell, center those ranks, concatenate the 16 groups, and correlate. This removes cross-cell ordering by radius, orientation, clock, candidate-set size and label composition. The eight seed summaries are the units for descriptive 95% t intervals. Shared states across cells and overlapping future windows are paired. The adjusted and original ranks answer different questions, so their difference is not a variance-explained decomposition.

| Proxy | Original pooled rho | Cell-conditioned rho | Descriptive 95% interval | Positive seeds |
|---|---:|---:|---|---:|
| entropy | -0.098 | 0.077 | [-0.200, 0.353] | 5/8 |
| batch_variance | 0.418 | 0.183 | [-0.132, 0.498] | 6/8 |
| predictive_kl | 0.403 | 0.102 | [-0.213, 0.416] | 6/8 |
| update_gap_sq | 0.810 | 0.827 | [0.747, 0.906] | 8/8 |

Both public movement proxies attenuate substantially. Cross-condition variation contributed substantially to the original pooled association. The adjusted estimates are weak and imprecise. The realized update gap, an evaluator-only quantity, retains a strong association. The P3B threshold and its historical decision apply to its original pooled estimand.

## Within each identifiable regime

These Spearman coefficients use eight seed means, each averaged over four states. Positive and negative values are descriptive. No cell-level significance tests were performed. The 56 structural control cells have invariant loss up to rounding, so their correlations are undefined. Every reported cell uses mixed labels and an imperfect clock.

| Radius | Axis | Clock | Size | Entropy | Variance | KL | Realized gap |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5 | predictive | 0 | 2 | 0.048 | 0.048 | 0.214 | 0.929 |
| 0.5 | predictive | 0 | 4 | 0.048 | 0.048 | -0.167 | 0.929 |
| 0.5 | predictive | 0.5 | 2 | -0.048 | -0.048 | -0.190 | 1.000 |
| 0.5 | predictive | 0.5 | 4 | 0.714 | 0.595 | -0.619 | 0.905 |
| 0.5 | nuisance | 0 | 2 | 0.024 | 0.024 | -0.143 | 0.190 |
| 0.5 | nuisance | 0 | 4 | -0.452 | -0.452 | 0.310 | 0.429 |
| 0.5 | nuisance | 0.5 | 2 | 0.286 | 0.286 | 0.190 | -0.429 |
| 0.5 | nuisance | 0.5 | 4 | 0.381 | 0.500 | 0.381 | 0.357 |
| 2 | predictive | 0 | 2 | -0.333 | -0.333 | 0.524 | 1.000 |
| 2 | predictive | 0 | 4 | 0.214 | 0.214 | -0.143 | 0.857 |
| 2 | predictive | 0.5 | 2 | -0.071 | -0.167 | 0.310 | 0.929 |
| 2 | predictive | 0.5 | 4 | 0.548 | 0.833 | 0.095 | 0.881 |
| 2 | nuisance | 0 | 2 | -0.095 | -0.095 | 0.000 | 0.143 |
| 2 | nuisance | 0 | 4 | -0.357 | -0.357 | 0.143 | 0.381 |
| 2 | nuisance | 0.5 | 2 | 0.048 | 0.048 | 0.381 | -0.024 |
| 2 | nuisance | 0.5 | 4 | 0.429 | 0.429 | 0.357 | 0.429 |

Full coefficients and seed arrays are in [strata.json](../experiments/p3c/strata.json).
