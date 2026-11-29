# P2A novelty decision

## Direct mathematical precedent

**Collision on the diagnostic's mathematical core.** Louis's observed
information identity contains the conditional covariance of the
complete-data score given observed data. Taking its trace and restricting
the latent variable to a two-point assignment produces the P2A score
variance (up to the stated per-example normalization). The conditional
mean score is the marginal likelihood score. This is established
missing-information theory. Neither the conditional variance nor its
binary simplification is a theoretical contribution.
[Louis, JRSS B, 1982](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x)

## Closest empirical and methodological work

| Primary work | Overlap and remaining distinction |
| --- | --- |
| Joulani, György and Szepesvári, delayed online learning. [ICML 2013](https://proceedings.mlr.press/v28/joulani13.html) | Formal delayed online feedback and performance consequences. The origin round is available with feedback. P2A intervenes on within-group assignment while preserving the delivery clock. |
| Botos Csaba et al., label delay in online continual learning. [NeurIPS 2024](https://papers.neurips.cc/paper_files/paper/2024/file/d8f5f134febb4bd74d8f79e338de382c-Paper-Conference.pdf) | Predictive evaluation under delayed supervised data and drift. Delayed examples become labeled with their association. It supplies a strong precedent for delay and prequential measurement. |
| Pike-Burke et al. and Cesa-Bianchi et al., anonymous delayed bandits. [ICML 2018](https://proceedings.mlr.press/v80/pike-burke18a.html) · [JMLR 2022](https://www.jmlr.org/papers/v23/21-1443.html) | Establish learning with unlinked aggregate or composite losses. P2A exposes individual binary values with public pair membership and measures assignment, conditional score and isolated prediction effects. Anonymous feedback itself is established. |
| Sun, Sheldon and O’Connor, probabilistic label proportions. [ICDM 2017](https://people.cs.umass.edu/~sheldon/papers/election-icdm2017.pdf) | Exact count likelihood, latent label assignments and marginal inference. P2A's randomized bag update is a size-two instance, with clock priors in the partial condition. The learner and posterior weighting are prior art. |
| Busa-Fekete et al., EasyLLP. [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3085fd61063840fdb2e6eafac58589f8-Abstract-Conference.html) · Li et al., optimistic LLP rates. [COLT 2024](https://proceedings.mlr.press/v247/li24b.html) | Debiased instance-loss estimation, SGD, estimator variance and bag-size dependence. Their estimator variability is distinct from conditional covariance over assignments at a fixed observed bag and weight. Both establish that ambiguous labels can support useful learning. P2A evaluates exact likelihood and does not compare a debiased estimator. |
| Fang and Li, permuted generalized linear models. [ICML 2023](https://proceedings.mlr.press/v202/fang23a.html) · Pananjady, Wainwright and Courtade, shuffled regression. [Author paper](https://arxiv.org/abs/1608.02902) · Abid and Zou, stochastic EM. [Author paper](https://arxiv.org/abs/1804.00681) | Closely overlapping latent data association, parameter estimation and permutation recovery. Distinguishing parameter recovery from permutation recovery is established. P2A adds a causal timestamp contract and a common-state online update fork. |
| Yik et al., NeuroBench, and Chen et al., Neuromorphic Sequential Arena. [Nature Communications 2025](https://doi.org/10.1038/s41467-025-56739-4) · [IJCAI 2025](https://ijcai.org/proceedings/2025/544) | Establish comparative neuromorphic task and temporal evaluation. Their reviewed tasks do not vary within-pair label association under a matched delivery clock. |
| Bellec et al., e-prop, and Ralambomihanta et al., Cascading Eligibility Traces. [Nature Communications 2020](https://doi.org/10.1038/s41467-020-17236-y) · [ICLR 2026 paper](https://openreview.net/pdf?id=yQ7ssakeKM) | Established temporal supervision and online credit, including delays. Recovering useful past activity and identifying which example supplied a target are distinct experimental interventions. P2A uses existing minimal spike learners. |

No substantially equivalent **joint evaluated protocol** was identified
in this focused primary-source search. The narrow candidate is a matched
clock intervention and isolated future-loss replay, with independent
validation of where origin and predictive outcomes diverge. Existing
work already contains the covariance argument, the exact likelihood,
anonymous learning and a distinction between assignment and estimation.
The evaluation did not clear its cross-task utility gate. **NO-GO for
opening held-out seeds for this manuscript.** This is a scope and
evidence decision, rather than a claim that the literature search is
exhaustive.
