# Practical policy options and reviewer objections

The user requested deeper evaluation and implementation. The aim is a defensible operational claim. Neither an AI reviewer nor a human reviewer can be expected to accept a manuscript automatically.

| Option | Evidence needed | Present obstacle | Decision |
|---|---|---|---|
| Improve forecast loss with more variance ranking | Beat random, mixed-label random and risk-based acquisition with stable independent learning | Incremental ranking screens failed; P3M failed its declared learning gate | Do not expand the claim |
| Resume source-trained risk-based acquisition | A new prospectively specified development stage and successful feasibility screen, then sealed confirmation | P3M stopped at 0.01401 against 0.02; reusing its gate as a pass would change history | Keep as future conditional work |
| Claim aggregate learning saves all tags at equal accuracy | Predictive utility and predeclared noninferiority versus full supervision | The P3M gate stopped before these comparisons | Remains unestablished |
| Train a predictor of signed disclosure benefit | Separate training, calibration and evaluation of intervention outcomes | Requires a substantial new dataset of valid intervention outcomes and careful outcome-leakage controls | Excessive scope for the current paper |
| Cancel requests whose target answers are already public | Exact target, parameter and future-prediction identity, paired query counts, explicit information contract | Applies only where origin is used through completed-pair targets; pure-bag inference is known | Implement bounded operational audit |

## Selected claim

For a learner that uses origin only to assign the targets of a completed pair, a request on an equal-label pair can be answered from the public labels. With a fixed proposal policy and target-equivalent objective, cancel those paid requests and preserve the entire deterministic learning trajectory. Report fewer additional provenance requests at identical predictions.

This can make the practical component more credible because its benefit is query reduction with exact trajectory preservation. It does not establish improved future loss, a better acquisition ranking, a new latent-assignment identity, reduced total label acquisition, or hardware energy savings.

## Novelty boundary from primary literature

Pure bags reveal every instance label in existing active LLP work. Active learning from weak and strong labelers also precedes selective expensive-query avoidance. The new implementation must not claim that this inference is novel. The contribution remains an auditable application to the paper's delayed-feedback contract, with complete SNN replay and explicit accounting.

- Poyiadzi, Santos-Rodriguez and Twomey, Active Learning with Label Proportions, ICASSP 2019, 3097-3101. https://research-information.bris.ac.uk/en/publications/active-learning-with-label-proportions/
- Zhang and Chaudhuri, Active Learning from Weak and Strong Labelers, NeurIPS 2015. https://papers.nips.cc/paper/5988-active-learning-from-weak-and-strong-labelers
- Applebaum et al., Optimal Learning from Label Proportions with General Loss Functions, ICML 2026. https://proceedings.mlr.press/v306/applebaum26a.html

## Likely rejection arguments after implementation

The cancellation rule is elementary and cannot rescue novelty by itself. Its cost assumes an explicit unit charge per pair-origin query. It has no savings when every proposed pair has different labels. Physical origin remains unknown even when targets are determined. Systems that update on the first message, use origin in plasticity timing, or need provenance for auditing may still need that metadata. These limits belong in the paper.

The selected rule complements the original causal audit. It does not replace the failed practical learning studies or convert repeated recordings into new independent evidence.
