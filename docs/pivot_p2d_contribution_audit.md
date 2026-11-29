# P2D contribution audit

## What the benchmark adds

The useful capability is a controlled comparison of three outcomes
for the same event stream: how well a learner recovers feedback origins,
whether the remaining plausible assignments produce different updates,
and how one assignment decision changes subsequent prediction loss.
The clock intervention pairs input events, target draws and delivery
slots. The regrouping ablation also keeps the tagged reference fixed.
A common-state fork separates a single assignment update from
differences accumulated over an entire online run. Continued forks
then expose both branches to the same later anonymous messages.

This is an audit protocol for a specified information contract and
learner. Its combination is distinguishable from the reviewed
benchmarks. That distinction alone does not establish sufficient
scientific contribution for a regular paper.

## Closest capabilities in prior work

| Prior work | Capability already established | Remaining P2D distinction and limitation |
| --- | --- | --- |
| LLP-Bench | Feature-defined and random bags, geometry and label-proportion hardness measures, instance-level evaluation and broad comparisons. Its study covers 70 Criteo-derived datasets and analyzes nine methods. Its inter/intra-bag separation metric and label-proportion variability directly overlap the rationale for regrouping. | P2C changes publicly declared pair memberships while pairing the entire chronological prediction and tagged update path, crosses them with a delivery-clock prior, and scores matched one-update forks. Bag geometry and evaluation from aggregate labels are established. P2C is far narrower and synthetic. [Paper, §§3–7](https://arxiv.org/html/2310.10096) · [CIKM publication](https://doi.org/10.1145/3627673.3680032) |
| Exact LLP and strong debiased LLP | Probabilistic count learning integrates compatible assignments. EasyLLP and the low-variance general-loss work by Applebaum et al. provide different estimators and broader empirical comparisons. | A two-candidate exact likelihood is an appropriate strong comparator under the declared assignment model, with the partial prior incorporating authorized timing. It is not a demonstrated best learner across tasks or under drift. Neither debiasing nor larger bags were compared in this project. [Exact count likelihood](https://people.cs.umass.edu/~sheldon/papers/election-icdm2017.pdf) · [EasyLLP](https://doi.org/10.52202/075280-0656) · [Applebaum et al.](https://proceedings.mlr.press/v306/applebaum26a.html) |
| Delayed supervised and anonymous online learning | Tagged delayed rounds and continual learning establish the consequences of delayed supervision. Anonymous bandits study learning from unattributed aggregate or composite outcomes. | This replay exposes public pair membership and two binary messages, varies timing evidence at fixed slots and measures both exact score agreement and supervised loss. It does not establish new delay guarantees or anonymous-bandit performance. [Joulani et al.](https://proceedings.mlr.press/v28/joulani13.html) · [Delayed-label continual learning](https://doi.org/10.52202/079017-3813) · [Anonymous bandits](https://proceedings.mlr.press/v80/pike-burke18a.html) · [Composite feedback](https://www.jmlr.org/papers/v23/21-1443.html) |
| NeuroBench and Neuromorphic Sequential Arena | Broad task, temporal processing and resource evaluation. NeuroBench includes streaming continual learning, and NSA compares temporal models on seven tasks. | The reviewed task definitions do not jointly vary origin information, regrouping and a matched supervised update. These works provide stronger neuromorphic and task coverage. P2C is an audit for a small stochastic spike readout, with no hardware or representative recurrent model result. [NeuroBench](https://doi.org/10.1038/s41467-025-56739-4) · [NSA](https://ijcai.org/proceedings/2025/544) |
| Missing information and counterfactual replay | Conditional complete-score covariance and matched counterfactual replay are established. | Applying them together to this information contract is the contribution. The variance formula and replay principle are not new. [Louis](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x) · [Oberst and Sontag](https://proceedings.mlr.press/v97/oberst19a.html) |

## What depends on the construction

The generator makes the clock prior auditable, membership public and
the true assignment available to the evaluator. Its duplicated
temporal features and synchronous batch update make the tagged
reference invariant under regrouping. Real feedback need not expose
membership, have only two candidates, or arrive under a known clock
law. The near and far arms change both feature direction and distance.
They also alter the probability of mixed labels and the available
payload evidence. The experiment isolates grouping by clock under a
fixed prediction task, rather than the effect of distance alone. It
does not explain the historical P1A–P1B discrepancy completely.

## What accuracy alone would get wrong

A researcher could rank contracts by first-origin MAP, infer that
poor assignment implies a large prediction penalty, and allocate
effort to recovering indices that would yield exactly the same update.
In P2A randomized nonmirrored P1B, MAP was 53.9%, lower than P1A's
64.3%, while its paired loss gap was 0.00172 versus 0.08863 nats.
This is a concrete reversal of the proxy across those tasks, not a
causal comparison between their architectures. In P2C randomized
mixed pairs, far grouping gave higher recovery and a larger score
separation than near grouping. Neither example validates a tag policy.

## Algebra, data and reviewer burden

- Equal features or equal labels imply equal candidate scores at a
  common weight. Point-prior structured timing gives the true score
  by design. Tagged batch invariance follows from summing the same
  labeled scores. The tests are negative controls for those identities.
- The prevalence of equivalence (7,828/10,240 in the P2A nonmirrored
  randomized setting), cancellation (1,436/2,194 eligible forks),
  online gaps, P2A variance-screen failure and P2C small interaction
  are empirical. The pooled P2C far-random continuing gap shrinks
  when equal-label forks are included. The conditional continuing
  effect cannot substitute for the failed online magnitude gate.
- A skeptical reviewer can accept all of these observations and
  still find the evidence insufficient. Both tasks use engineered
  supervision and small readouts. The paired ablation is controlled
  but does not show that the added audit changes an evaluation
  conclusion in a representative neuromorphic task. The private
  artifacts and lack of a matched broader LLP baseline compound that
  concern. Absence of an identical paper is not evidence of impact.
