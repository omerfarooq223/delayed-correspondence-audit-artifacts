# P3 research thesis — preserved regular manuscript

Date: 2026-11-05. Target: *Origin Ambiguity Is Not Learning Ambiguity:
A Causal Audit of Delayed Supervision in Spike-Based Online Learning*.
The regular revision `paper/nice2027_regular_revised.tex` is the historical
starting point; P3 does not overwrite it or reopen another research topic.

## Evidence and attribution audit

| Claim | Status and permissible interpretation |
|---|---|
| Origin uncertainty can coexist with identical supervised scores | Correct algebra; inherited latent-assignment reasoning, not a new theorem. Equal labels or equal buffered features suffice in this readout. |
| Conditional score covariance measures missing information | Attribute to Louis (1982). Its trace depends on coordinates and a model posterior. It is neither a calibrated tag value nor a theorem about future loss. |
| Exact count/assignment likelihood learns without origins | Established probabilistic LLP (Sun, Sheldon and O'Connor, 2017), shuffled/latent-assignment literature. No algorithmic novelty claim. |
| Bag geometry matters | Established, including LLP-Bench. A grouping effect is not an isolated distance effect. |
| P1A's large tagging gap generalizes | Unsupported. Development gaps were 0.08344 versus 0.00201 in nonmirrored P1B; P2A independent validation reproduced 0.08863 versus 0.00172 nats. These are different generators, not a causal cross-task comparison. |
| Score variance predicts consequential updates better than entropy | P2A's cross-task screen FAILED: required correlation improvement >=0.10 and positive improvement in >=15/20 seeds on each task. Scalar correlations 0.22531 vs 0.22559 fail. Nonmirrored improvement does not rescue the combined gate. |
| Controlled grouping yields a useful online interaction | P2C combined screen FAILED. Online interaction 0.000859 <0.005 nats; conditional continuing effect 0.001065 over 32 decisions meets its magnitude component but only 26/112 far-random forks were mixed. Near/far also changed direction, distance and count composition. |
| Joint clock/grouping audit with paired single-update and continuing replay | A narrow implemented evaluation capability; methodological combination of established tools. P2D/P2E kept regular paper NO-GO; late-breaking suitability does not reverse that decision. |
| Practical disclosure policy, external relevance, recurrent/hardware benefit | Unestablished. Requires prospective prediction-loss tests against exact marginalization, modern LLP and acquisition baselines. |

Read inputs: P1A and P1B completion/protocol documents, P2A protocol, completion
and novelty decision, P2B evidence/reviewer/readiness audits, P2C protocol,
completion and causal analysis, P2D contribution/review/submission package,
P2E final review and future-work requirements, and the complete regular LaTeX.
The supplied external objections and local reviewer-style audits are distinct:
no new independent human review is claimed by P3.

## Adversarially defensible thesis

The possible contribution is a falsifiable evaluation procedure for deciding
whether missing correspondence is consequential for a particular online learner.
It measures origin uncertainty, score disagreement, single-update prediction
consequences, and continued training separately under a declared public clock
and candidate-membership contract. Its value must be demonstrated by changing
a consequential evaluation or disclosure decision beyond what established LLP
and standard information-acquisition rules already achieve. A failure to do so
supports a bounded negative audit, not a new learning rule or diagnostic theorem.

P3 asks whether score covariance adds predictive or allocation utility beyond
entropy and a function-space expected-information baseline on public speech-derived
spikes. No positive result is presumed. A selected tag is additional information;
its advantage over zero tags cannot establish a better algorithm at equal information.
Only equal-budget comparisons address allocation. Full tags are a reference, not
a guaranteed optimum of finite-step optimization.

## Three connected studies

**A — orthogonal mechanism experiment.** At a common causally trained state,
construct k=2,4 candidate features f_i=mu+r*a_i*v, with centered unit-RMS a_i,
r=0,0.5,2 and v parallel or perpendicular to the future teacher direction.
Cross equal labels (all one independent fair bit) and mixed labels (k/2 positives,
uniform assignment), with clock reliability 0.5,0.75,1. For k=4 the clock channel
is a known noisy permutation channel: with probability rho reveal the true
permutation; otherwise a uniform permutation, with the public symbol always a
permutation. Enumerate all k! assignments including repeated physical message
identities, normalize by k!, and retain their posterior prior factors. Report
label-assignment rather than physical-message entropy separately when labels repeat.
Use 16 shared examples per synchronized update, average per-example scores and
one common step; candidate size cannot alter step count. Equal and mixed labels
are explicitly randomized interventions in a constructed training-label law.
They change that law; do not describe this as holding the complete data-generating
distribution fixed. Future predictions and teacher remain fixed across forks.
Report radius and orientation separately at each label law, k and clock; never
pool near/far observational strata as a distance intervention. A second fixed-data
regrouping analysis is descriptive with respect to resulting label counts.

At scheduled indices apply exactly one batch update in paired forks and score
next 32 predictions frozen, then the same 32 with later common public feedback
and independently evolving learner weights. Online full-trajectory differences
are a third estimand. Negative controls: zero radius, equal labels, fully informative
clock, tagged regrouping invariance. Primary mechanism estimand: difference in
mean absolute 32-decision fork loss between radii 2 and 0.5, separately by
orientation in mixed k=2 random-clock cells. Magnitude >=0.002 nats and same
sign >=6/8 fresh development seeds justify later validation; not a new historical
gate. Its scale is a deliberately small mechanism effect (0.2% geometric likelihood),
not a practical policy gain. Full factorial is DESIGNED, NOT RUN in this pilot.

**B — external spike task.** Use official SHD training recordings only. The spikes
are artificial-cochlea encodings of recorded speech, not measured biological spikes.
Binary classes 0 and 1 are a resource-limited feasibility task, not the 20-class
SHD benchmark. A fixed LIF feature layer and online trainable Bernoulli readout
are the minimum SNN experiment. No hidden-layer learning, hardware claim,
state-of-the-art accuracy claim, or naturally anonymous feedback claim follows.
Inject known delayed delivery and censor only the correspondence of disjoint
pairs. Retain the public membership, input features and delivery calendar equally
for all arms. The full study would require all classes, a trained recurrent or
surrogate-gradient SNN, multiple delays and speaker-disjoint evaluation.

**C — disclosure budget.** At completed feedback windows, buy exactly two pair
origins out of eight pairs (25% group budget). Compare random, origin entropy,
Louis score-covariance trace, and posterior expected predictive KL from candidate
tagged updates to the anonymous update on already public probe inputs. The latter
is an expected model-change/information-acquisition baseline, not a claimed exact
reproduction of BALD. Exact marginalization uses every untagged group. Include
modern LLP with random tags at the same budget, no tags, full tags and no updates.
Full study budgets 0,12.5,25,50,100%; pilot fixes 25% and endpoints. Equal-label
groups still cost one request under random/entropy; no free oracle filtering.
Measure future prequential loss, tag count, selection time and training time.
Score variance must beat strong equal-information baselines before policy utility
can be claimed. Even success need not imply novel mathematics.

## Primary sources checked for P3

- Louis (1982), [observed information with EM](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x).
- Sun et al. (2017), [probabilistic LLP](https://people.cs.umass.edu/~sheldon/papers/election-icdm2017.pdf).
- Busa-Fekete et al. (2023), [EasyLLP, Eq. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/3085fd61063840fdb2e6eafac58589f8-Paper-Conference.pdf).
- Applebaum et al. (2026), [GeneralUPM, Eq. 2 and Appendix D.3](https://proceedings.mlr.press/v306/applebaum26a.html).
- Brahmbhatt et al., [LLP-Bench](https://arxiv.org/html/2310.10096): bag geometry and nine methods already covered.
- Cramer et al. (2022), [SHD dataset and attribution](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/), CC BY 4.0.

These establish close precedents, not an exhaustive novelty certificate. Predictive
KL acquisition is an established design principle; P3's implementation is a specified
one-step approximation using available public inputs, without future targets.
