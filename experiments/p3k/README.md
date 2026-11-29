# Initial assignment step sensitivity

This development follow-up was frozen locally before its outcomes. It uses 32 fresh synthetic seeds and changes only the initial assignment step. Later anonymous updates stay at 0.2. The deterministic reproduction is byte identical. All algebraic and finite-value checks passed.

Positive anonymous-minus-tagged loss favors disclosure. Negative loss means the forced tagged step performed worse. The uniform law showed increasingly negative mean contrasts over the tested steps. Signed loss had a nonzero first-order term. Quadratic scaling of squared parameter distance therefore does not imply quadratic scaling of predictive harm.

| Step | Uniform early | Uniform late | Aligned early | Aligned late |
|---:|---:|---:|---:|---:|
| 0 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| 0.025 | -0.001461 | -0.001252 | +0.003098 | +0.002538 |
| 0.05 | -0.002946 | -0.002521 | +0.006112 | +0.005010 |
| 0.1 | -0.005988 | -0.005110 | +0.011888 | +0.009760 |
| 0.2 | -0.012366 | -0.010496 | +0.022453 | +0.018499 |
| 0.4 | -0.026300 | -0.022110 | +0.039818 | +0.033129 |
| 0.8 | -0.058806 | -0.048613 | +0.061163 | +0.052458 |
| 1.6 | -0.140327 | -0.113309 | +0.063664 | +0.060376 |
| 3.2 | -0.348046 | -0.283503 | -0.018062 | -0.000613 |
| 4 | -0.464906 | -0.384632 | -0.079300 | -0.052311 |

Loss is in nats per prediction. Early is predictions 1-32 and late is 97-128. All 32 seed rows, paired intervals and teacher-expected outcomes are in results.json.

For teacher-expected frozen loss over 128 predictions, the mean Taylor coefficients (linear, quadratic) were (-0.0623945, -0.0177034) for uniform teaching and (+0.1312238, -0.0672094) for aligned teaching. At steps 0.025, 0.05 and 0.1 the uniform mean absolute second-order residual was 1.96e-8, 1.55e-7 and 1.22e-6 nats. The aligned residual was 8.22e-8, 6.71e-7 and 5.57e-6. These are direct derivative calculations at the common initial weight, without fitting a power law.

At steps 3.2 and 4 even aligned teaching had negative mean early contrasts. Finite-step optimization sensitivity can reverse disclosure benefit under either law. This does not replicate the SHD step-4 experiment, which uses a different model and changes its online optimization rate.

Reproduce with the locked environment using python scripts/run_p3k_step_sensitivity.py and compare stdout to results.json. No SHD data is read.

Uniform mean harm did not clear the combined 24-of-32 direction marker at step 0.2 (22 negative seeds) or step 4 (23 negative seeds). Their descriptive mean intervals excluded zero, at [-0.01919,-0.00555] and [-0.67033,-0.25948]. A negative mean is not a uniform seed-level effect. The direction marker remains unchanged.
