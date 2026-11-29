# Final SHD speaker transfer result

The [protocol](protocol.md) and [checksums](freeze.json) were recorded before reading final holdout outcomes. This experiment consumed the remaining speaker holdout within the SHD training archive. The official test archive stays reserved. The CPU run used the existing recurrent SNN and GeneralUPM model, step, two-tag budget and replay schedule without tuning.

| Policy | Speaker 10 | Speaker 11 | Equal-speaker mean | Mixed tags / all tags | Selection CPU ms/window |
|---|---:|---:|---:|---:|---:|
| Unrestricted random | 0.51000 | 0.50868 | 0.50934 | 29/60 | 0.0053 |
| Mixed-label random | 0.39088 | 0.42172 | 0.40630 | 59/60 | 0.0191 |
| Variance ranking | 0.39224 | 0.41370 | 0.40297 | 59/60 | 10.2736 |

Loss is prequential log loss in nats per scored prediction. Speaker 10 had 83 binary recordings, 80 used per order and 48 scored after startup. Speaker 11 had 76 recordings, 64 used and 32 scored. Six orders reuse recordings within each speaker. They are paired sensitivity repeats. Timing covers selection only, including the extra gradient computations in the variance arm, and describes this single-thread CPU implementation.

The public filter improved on unrestricted random by 0.11911 and 0.08696 nats on the two holdout speakers, for a mean 0.10303. It cleared the frozen 0.01 margin and direction screen. Variance's incremental gain over the filter was −0.00136 and +0.00802, mean +0.00333. It cleared neither the magnitude nor the direction criterion. The filter has prospective transfer evidence within this task and corpus. The evidence does not establish statistical equivalence between the filter and variance or support population-level inference from two speakers.

[Complete per-order results](results.json) include outcomes, schedules, update changes and measured CPU cost. The deterministic replay reproduced all non-timing fields exactly. All 11 targeted regression tests passed.

~~~sh
uv run --locked --with h5py==3.15.1 python scripts/run_p3h_holdout.py /tmp/p3h-holdout-repeat.json
~~~

## Secondary accuracy check requested in review

Using the archived per-prediction binary log losses, a prediction at probability threshold 0.5 is correct exactly when its loss is below ln(2), barring ties. All scored losses were more than 1e-6 from ln(2). Accuracy is averaged over six orders per speaker, then equally over the two speakers. This is a post-outcome descriptive metric on the same holdout replays. Log loss remains primary.

| Policy | Speaker 10 | Speaker 11 | Equal-speaker mean |
|---|---:|---:|---:|
| Unrestricted random | 71.53% | 79.17% | 75.35% |
| Mixed-label random | 85.42% | 86.98% | 86.20% |
| Variance ranking | 85.42% | 87.50% | 86.46% |
