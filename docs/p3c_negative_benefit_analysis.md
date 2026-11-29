# P3C negative disclosure benefit analysis

In the prespecified Study A cell, the correct physical tags identify which feature generated each imposed label. The original teaching assignment is uniform conditional on one positive per pair. The future Bernoulli teacher instead depends on the predictive coordinate. A correct tag can therefore direct a finite logistic step toward a label arrangement that poorly predicts the future. The anonymous step uses a fitted model posterior and can average out some of this variation. An optimal policy with access to additional information can always ignore it. The experiment concerns forced updates at fixed optimization settings.

The [frozen follow-up](../experiments/p3c/protocol.md) keeps the same warmup, features, future draws, count, clock law, permutation draws and pending update. In the aligned arm the feature-conditional odds of a positive assignment equal those of the future teacher given one positive in the pair. At radius 2 this puts probability sigmoid(6) on the positive-coordinate member. This is conditional alignment of labels, with the count and feature distributions still experimentally imposed. Uniform effects matched all 32 archived state–seed rows within 1e-12.

| Outcome | Uniform | Aligned | Paired shift | Descriptive 95% interval for shift |
|---|---:|---:|---:|---|
| frozen | -0.014848 | 0.031679 | 0.046527 | [0.033201, 0.059852] |
| continued | -0.014426 | 0.031075 | 0.045502 | [0.032803, 0.058200] |
| expected | -0.015192 | 0.031989 | 0.047181 | [0.036862, 0.057499] |

Positive anonymous-minus-tagged loss favors correct disclosure. Means and intervals use eight paired seeds with four states each. The aligned law reversed the mean effect in the tested cell. Under the uniform clock, the anonymous likelihood and update depend on the unchanged counts. The effect therefore comes from how the tagged step uses the newly aligned assignments. The reversal also appears when loss is averaged over the known future label probabilities, so sampled future labels alone cannot account for it.

This targeted sensitivity test was motivated by the original negative result and reuses its states and futures. It supports a distribution-specific explanation. It provides no guarantee for other horizons, architectures or learning rules. The original negative result and failed signed-benefit screen still stand. See [paired rows and intervals](../experiments/p3c/teaching.json).
