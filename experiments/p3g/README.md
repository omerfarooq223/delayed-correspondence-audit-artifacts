# Mixed-label random comparison

[Protocol](protocol.md) · [Local freeze](freeze.json) · [Complete output](results.json)

The comparator uses only the two public message values to decide which pairs are eligible. It ranks mixed-label pairs using the existing seeded random priorities and fills the budget from remaining pairs when needed. It runs through the same GeneralUPM purchase-and-update code as the schedule-transplant arm, supplying its own fixed schedule. The trainable SNN, initialization, step, evidence and scoring are unchanged. This is a follow-up on already examined speakers, with no access to final held-out speakers or the official test archive.

| GeneralUPM policy | Development, 4 speakers | Reused validation, 2 speakers |
|---|---:|---:|
| Unrestricted random | 0.41413 | 0.71947 |
| Mixed-label random | 0.34582 | 0.63159 |
| Adaptive variance | 0.34590 | 0.62291 |
| Exact schedule transplant | — | 0.62284 |

The primary signed difference, mixed-label random minus adaptive variance, was +0.01236 on speaker 8 and +0.00500 on speaker 9, mean +0.00868. Positive means favor variance. The mean did not clear the 0.01 descriptive margin, while both speaker means were positive. The four-speaker development mean was −0.000075. Mixed-label random minus transplant averaged +0.00875 on the reused validation speakers. Orders are paired repeats. Individual order contrasts vary in sign.

Mixed-label random recovered 0.08788 of the original 0.09656-nat advantage over unrestricted random, approximately 91% as an arithmetic comparison of these mean losses. Both variance schedules and mixed-label random spent 59 of 60 tags on mixed pairs, versus 35 of 60 for unrestricted random. The remaining gap provides limited evidence about the value of ranking mixed pairs. The result establishes neither equivalence nor a population-level fraction of benefit.

An equal-label pair's targets are already determined. Buying it still replaces a GeneralUPM gradient term with a supervised term. The mixed-only baseline isolates a practical selection rule at a fixed budget. It does not assume that every redundant purchase is a no-op for the estimator.

The run verified previously archived adaptive and random losses and schedules on the two validation speakers. It also preserves the earlier transplant results in the output. No earlier threshold or decision was changed.

~~~sh
uv run --locked --with h5py==3.15.1 python scripts/run_p3g_mixed_control.py /tmp/p3g-reproduction.json
cmp /tmp/p3g-reproduction.json experiments/p3g/results.json
~~~
