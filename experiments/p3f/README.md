# Trainable recurrent SNN on reserved SHD speakers

Executed on Mac CPU. [Design](design.md), [development outcomes](development.json), [pre-evaluation freeze](evaluation_freeze.json), [evaluation outcomes](evaluation.json).

## Development feasibility

Fully tagged online updates beat the frozen recurrent SNN by 0.27742 nats per scored prediction at learning rate 1.0, positive on all four development speakers. The minimum recurrent or input weight change over those tagged runs was 0.07231 in Frobenius norm. Rate 0.25 also cleared the development gate (0.11159 mean gain). Rate 4 failed (−0.75167). The chosen 1.0 rate and code/data hashes were recorded before evaluating reserved validation IDs 8 and 9. Final held-out IDs 10 and 11 and the official test archive were outside this study.

## Reserved-speaker results

Speaker 8 had 75 class-0/1 recordings, of which 64 entered each replay and 32 entered the primary score. Speaker 9 had 93 recordings, of which 80 entered each replay and 48 entered the primary score. Each cell averages six orders of the same recordings. The overall mean weights the two speakers equally. Each selective arm bought 60 pair assignments across the 12 streams, two of eight per eligible update. The exact-source arm generated the transplanted schedule separately on each stream.

| Arm | Speaker 8 | Speaker 9 | Equal-speaker mean |
|---|---:|---:|---:|
| Frozen recurrent SNN | 0.68655 | 0.69073 | 0.68864 |
| Fully tagged | 0.69081 | 0.69651 | 0.69366 |
| Exact learner with variance selection | 0.72981 | 0.71378 | 0.72179 |
| GeneralUPM with random selection | 0.69693 | 0.74202 | 0.71947 |
| GeneralUPM with adaptive variance selection | 0.60776 | 0.63807 | 0.62291 |
| GeneralUPM with transplanted exact schedule | 0.60776 | 0.63792 | 0.62284 |

Random minus adaptive was +0.08917 and +0.10395 nats across speakers, averaging +0.09656 and clearing the 0.01 descriptive screen. It was positive on all 12 orders, which are paired repeats rather than independent speaker replicates. Random minus transplant averaged +0.09664. Transplant minus adaptive averaged −0.000075 and missed the adaptive-over-transplant screen. The two schedules shared 58 of 60 purchases.

Fully tagged updates averaged 0.00502 nats worse than frozen, with a small negative mean on both speakers. The tagged task-feasibility improvement on development did not transfer to the reserved evaluation speakers. The signed policy result therefore supports a budget-matched comparison within GeneralUPM on two new speakers. It gives limited evidence for generalization and no advantage of recomputing the score at GeneralUPM's own weights. The task is binary and the feedback delay and censoring are imposed. The recurrent input and synaptic parameters both changed during evaluation, with surrogate-gradient temporal backpropagation on buffered spike counts at delivery.

## Verification

Both executions reproduced byte for byte on the same CPU. Evaluation took approximately 4 seconds including runner startup and the archive checksum. The exact and GeneralUPM gradients matched the archived linear-score implementation in a separate numerical check. The variance gradient difference matched direct candidate-loss differentiation. Lint and formatting passed, and all 11 targeted P3 tests passed.

~~~sh
uv run --locked --with h5py==3.15.1 python scripts/run_p3f_snn.py development /tmp/p3f-dev-reproduction.json
cmp /tmp/p3f-dev-reproduction.json experiments/p3f/development.json
uv run --locked --with h5py==3.15.1 python scripts/run_p3f_snn.py evaluation /tmp/p3f-eval-reproduction.json
cmp /tmp/p3f-eval-reproduction.json experiments/p3f/evaluation.json
~~~
