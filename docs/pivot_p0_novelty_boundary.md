# PIVOT-P0 novelty boundary

The candidate contribution is a controlled benchmark intervention. It asks
whether a public clock discloses which earlier prediction a delayed target
labels, how changing that clock-to-origin relationship affects identifiability,
and whether the same learner benefits from either inference or disclosure.
The effect of label delay, anonymous credit assignment, and training with
temporally selective traces each have direct precedents.

## Primary-source comparison

| Work and closest overlap | Timing recovery and ambiguity | Tags and actual learning | Boundary |
| --- | --- | --- | --- |
| Yik et al., NeuroBench. Algorithm track includes keyword class-incremental learning, event detection, motor decoding and chaotic forecasting. [Paper, Table 1 and Methods](https://arxiv.org/html/2304.04640) | Evaluates temporal inputs and tasks. The reviewed v1.0 tasks have no anonymous delivery-to-origin intervention. | Includes learned systems and resource metrics. No matched timing-inferred versus disclosed origin arm in these tasks. | Adopt its separation of predictive quality and resource metrics. Distinction lies in the delivery contract. |
| Neuromorphic Sequential Arena, IJCAI 2025. Seven temporal tasks and comparisons across neuron models. [Proceedings, §§2–3](https://www.ijcai.org/proceedings/2025/0544.pdf) | Probes dependence on the temporal structure of inputs. No randomized permutation of delayed targets among prediction origins. | Compares trained models and costs, with no controlled origin disclosure. | Useful for choosing a second regime. Spike timing on the input and timing of teaching messages are separate experimental factors. |
| TEMPO, Temporal Encoding Morse Protocol for Operators. Morse recognition under fitted operator timing variability. [Author institutional record](https://experts.boisestate.edu/en/publications/tempo-a-stochastic-benchmarking-protocol-for-evaluating-temporal-/) · [Authors’ implementation](https://github.com/tessercode/tempo) | Stochastic mark timing and count-preserving input perturbations test temporal robustness. | Reports classification by trained networks. No anonymous target binding or disclosure comparison is described. | Strong precedent for timing interventions in neuromorphic benchmarking, with a different object of intervention. Scope checked against the accessible author record and repository. |
| Ralambomihanta et al., Cascading Eligibility Traces. Temporal selection of past activity for delayed error signals. [ICLR paper, §§3–4 and App. H, L](https://openreview.net/pdf?id=yQ7ssakeKM) | Tests fixed lag, mistuned trace peaks and variable/unknown delay cases. This is the closest spiking credit precedent. A trace that weights past activity does not itself measure the posterior over the source of a delivered target. | Includes actual learning, including LIF RL experiments. Some retrograde experiments explicitly provide oracle derivatives. No matched anonymous timing-recovery, ambiguous assignment and tag experiment identified. | A faithful CET with the same available timing or tag information is a meaningful follow-up. Fixed-delay learning and performance under delay variability are prior work. |
| Bellec et al., e-prop. Online recurrent SNN learning through local eligibility and learning signals, including late supervision. [Published article](https://doi.org/10.1038/s41467-020-17236-y) · [Author precursor](https://arxiv.org/abs/1901.09049) | Addresses temporal credit within neural computation. No studied ambiguity over which prediction a teaching message labels. | Demonstrates learning with task-provided learning signals. No origin-tag intervention. | Eligibility factorization is complementary to an origin contract. |
| BrainTrace. Linear-memory online SNN training via eligibility propagation. [Published full text, Results and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12913608/) | Treats loss at specified target times and distributes gradients through neural dynamics. No public-clock identification audit. | Demonstrates trainable SNNs and resource tradeoffs. No paired origin disclosure intervention. | Strong scaling comparator under matched information. P0 provides no training scalability advance. |
| Joulani et al., delayed online learning. [ICML paper, §2](https://proceedings.mlr.press/v28/joulani13.pdf) | Arriving feedback includes its issuing round in the formal model. | Learning and regret under delay, with origin available by design. | Tagged delayed updates already have a substantial literature. |
| Pike-Burke et al., delayed aggregated anonymous bandits. [ICML paper, §§2–4](https://proceedings.mlr.press/v80/pike-burke18a.html) | The learner sees a current aggregate without the number or origins of constituent rewards. Known delay properties enter algorithms. | Regret and experiments establish consequences for real online decisions. The setup distinguishes standard tagged delayed feedback conceptually. | Direct collision with any broad claim that anonymous delayed feedback changes learning. P0 isolates paired item-level assignments, timing recovery and disclosure at fixed delivery times in supervised spike prediction. |
| Cesa-Bianchi et al., composite anonymous nonstochastic bandits. [JMLR paper, §§1–3](https://www.jmlr.org/papers/volume23/21-1443/21-1443.pdf) | Time-distributed loss components arrive summed and anonymous. An upper bound on the delay enters the wrapper. | Actual regret analysis for learning with ambiguous attribution. No item-level recovery or matched disclosure benchmark. | Further precedent against general anonymity or learning-cost claims. |
| Mandel et al., Queue Method. [AAAI paper](https://grail.cs.washington.edu/projects/bandit/banditpaper.pdf) | Uses arm-indexed queues to handle asynchronous reward. | Actual delayed bandit evaluation. | Known arm association solves a different information problem from anonymous paired targets. |
| Label Delay in Online Continual Learning. [Author paper, §3](https://arxiv.org/html/2312.00923) | Paired examples and labels become available after an imposed delay. | Online accuracy and computationally matched baselines. | Close precedent for real delayed-supervised evaluation. Timing-based association and anonymous target binding are separate interventions. |
| Learning with Label Proportions. [Primary study](https://research.google/pubs/nearly-optimal-sample-complexity-for-learning-with-label-proportions/) | Learns from bags with aggregate label counts and ambiguous per-example assignments. | Supervised learning from partial label information, with sample complexity analysis. | In P0 the two randomized labels reduce to a bag count once both arrive. A matched bag-likelihood learner is a required close baseline. |

## Assessment

No substantially equivalent joint benchmark was identified in this focused
review. The constituent ideas are established. The narrow distinction is a
controlled audit of how the delivery clock changes origin information, with
paired inputs and delivery timestamps and a separate tag intervention whose
consequences are measured on future predictions. An elementary permutation
construction plus a one-neuron result is insufficient to establish benchmark
novelty or external relevance. In particular, delayed anonymous bandits
already establish learning consequences, and bag-label learning can exploit
the randomized P0 payload even when exact identity remains ambiguous.

The next novelty review needs a deeper search on asynchronous unpaired
supervision, label proportions and data association with timing side channels.
An equivalent study jointly manipulating recoverability and disclosure with
matched online learning would invalidate the proposed framing.
