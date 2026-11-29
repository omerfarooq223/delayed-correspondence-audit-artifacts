# Exact query-cancellation audit

All 126 paired comparisons (252 trajectories) passed exact target, post-update parameter-hash and future-logit identity. Reproduction was byte identical. Source initialization and the pretraining cost of 384 labelled examples were common. The recordings are reused, and this is an operational diagnostic rather than new independent efficacy confirmation.

| Data stratum | Proposal rule | Reference calls | Cancelled calls | Saved | Loss in both runs |
|---|---|---:|---:|---:|---:|
| shd_test | full | 144 | 76 | 47.22% | 0.278152 |
| shd_test | exact_random | 36 | 19 | 47.22% | 0.279504 |
| shd_test | upm_random | 36 | 19 | 47.22% | 0.287649 |
| ssc_test | full | 1800 | 907 | 49.61% | 0.461337 |
| ssc_test | exact_random | 450 | 233 | 48.22% | 0.462938 |
| ssc_test | upm_random | 450 | 233 | 48.22% | 0.467685 |
| ssc_validation | full | 864 | 428 | 50.46% | 0.505981 |
| ssc_validation | exact_random | 216 | 108 | 50.00% | 0.502828 |
| ssc_validation | upm_random | 216 | 108 | 50.00% | 0.506131 |

Calls are charged pair-origin requests at the local provider boundary, not actual invoices, human annotations or energy measurements. Public numeric labels still arrive. Pure bags reveal their individual targets in established LLP work. This implementation preserves predictions by supplying the same targets and retaining proposal schedules. It does not infer physical origin for equal labels.

For GeneralUPM, both arms normalize public equal-label pairs to supervised terms. Suppressing queries against the old unnormalized objective would change the update and break this guarantee. No saved budget is reinvested. An origin-dependent timing or provenance-audit use case falls outside the guarantee. All-mixed inputs yield zero savings.

The reusable resolver is in src/contextsurvival_snn/evaluation/provenance_queries.py. Tests cover mixed-only and equal-only cases, invalid proposals and inconsistent provider replies. The runner is scripts/run_p3n_query_cost.py. Its protocol and freeze precede paired model outcomes in the local Git record. P3M sealed groups were excluded from this audit.
