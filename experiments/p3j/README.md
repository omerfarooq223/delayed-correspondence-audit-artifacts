# Public-label update control

[Protocol](protocol.md) · [Local freeze](freeze.json) · [Full results](results.json)

This development-only control addresses an alternative explanation for the mixed-label purchase result. In the original GeneralUPM replay, a paid tag on an equal-label pair replaces an aggregate objective with a supervised objective despite revealing no new individual label. The public-label control uses the supervised objective on equal-label pairs in all arms, irrespective of purchases, using only their public message values. Unpurchased mixed-label pairs retain the original GeneralUPM loss. The same SNN, step, seeds, budgets and development recordings apply to both objectives.

| Objective | Unrestricted random | Mixed-label random | Variance |
|---|---:|---:|---:|
| Original | 0.41413 | 0.34582 | 0.34590 |
| Public labels on equal pairs | 0.54631 | 0.49867 | 0.49379 |

Losses are in nats per scored prediction, with equal speaker weighting after averaging six orders.

The random-minus-filter gap declined from 0.06831 to 0.04764, remaining positive on all four speakers and clearing the 0.01 descriptive screen. The public-label speaker gains for IDs 2, 3, 6 and 7 were +0.06293, +0.04825, +0.02520 and +0.05418. The variance increment was 0.00489 and missed the magnitude screen.

The filter benefit therefore survives this particular change to the learner, which removes the objective change induced by purchasing an equal-label pair. The change reduced absolute performance at the unchanged step for all three policies. This is a diagnostic comparison and supplies no claim that the altered estimator is an improvement, no attribution of a percentage of the original effect, and no independent confirmation. Only development recordings were read. The original arm matched its archived predictions and purchases, and the six-cell experiment reproduced byte for byte.

~~~sh
uv run --locked --with h5py==3.15.1 python scripts/run_p3j_public_credit.py /tmp/p3j-reproduction.json
cmp /tmp/p3j-reproduction.json experiments/p3j/results.json
~~~
