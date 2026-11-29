# P2C causal analysis

## What was manipulated

Each seed contains the same ordered eight labeled decisions per block
under every condition. Two independently drawn targets are available
for each of four temporal patterns. The pattern copies are shuffled
before assigning decision times. The teacher, sampled spike draws,
input events, training times and step sizes are shared exactly.
Pair membership is public and determined by the prespecified
pattern-copy rule independently of the labels. The first-origin law
is then varied at fixed grouping and fixed delivery slots through
a common fair bit and a common independent uniform.

At any fixed pair grouping, changing the clock reliability changes
the association between the first origin and its public bit. The
unconditional first origin is fair at all three reliabilities, since
the bit is fair and the uniform is independent. At any fixed clock
law, changing grouping changes the candidate feature pair without
changing the ordered prediction stream or the block target multiset.
The tagged score summed over all four pairs is algebraically
invariant to grouping and arrival order. Evaluating at the same
pre-update parameters and applying retention once removes a
group-dependent optimizer step as an alternative explanation.

The factorial controls the **clock prior** independently of grouping.
It does not fix the realized posterior or its accuracy across
groupings. Grouping changes the joint distribution of pair features,
label counts and per-example arrival ages. In particular, observed
mixed labels are more frequent under far grouping. Far also moves
along the switching channel and near moves along the stable channel.
The intervention therefore changes direction as well as distance.
It identifies a grouping-by-clock effect and cannot isolate an
orientation-independent dose response to score distance. P2C also
synchronizes all group updates between decision blocks, unlike the
overlapping P1B task. It does not reconstruct or uniquely explain
the historical P1A–P1B difference.

## Candidate geometry and the paired intervention

For first delivery value a and second value b, the two normalized
logistic score directions at a shared weight differ by

    g0 − g1 = (a − b)(f0 − f1)/2.

The bias component cancels. For mixed labels, the exact score
distance is 0 for identical grouping, 0.076014 for near, and
0.246148 for far. Equal labels give zero in all groupings. Near
and far were manipulated before outcome generation. Equal and mixed
subsets are diagnostic strata, not randomized interventions.

At a selected completed block, a single tagged assignment replaces
one marginal score. The companion pair scores, retention, model state
and all future public events are shared. This changes the selected
score by the realized posterior tail times the candidate separation,
scaled by 0.60/4. Frozen evaluation prevents later updates. Continued
evaluation gives the independently evolving clones the same
anonymous membership, labels and timestamps. Thus the fork answers
what one extra tag changed in that particular causal state and
future replay. It does not test a policy that chooses tags.

## What the factorial showed

The far-minus-near randomized gap, corrected by the same contrast
under structured timing, was +0.000859 nats per decision. The
direction agreed across all eight seeds. Both near and far can have
distinct candidate scores, so the interaction is not a contrast
between a trivial exact-zero group and an informative group. But
the effect was below the frozen 0.005 threshold. The partial
clock gave almost the same near gap as the random clock, so the
intermediate condition did not show a clean monotonic dose response.

The exact marginal learner recovered 82.1% of far randomized mixed
origins versus 49.1% of near randomized mixed origins, despite higher
score separation in the far groups. Its mean entropy on far mixed
groups remained 0.991 bits. MAP and posterior confidence capture
different features of the evidence. Larger feature separation can
both increase the consequence of a wrong assignment and make
the payload more useful for resolving it. That coupling is why
observed recoverability is not a substitute for the randomized clock
factor.

One-time tagging in the far-random mixed forks retained a positive
32-decision effect under continuing learning. The seed-weighted mean
was +0.001065 nats, with all eight seeds positive, and exceeded the
fork threshold. Continued learning reduced the pooled signed effect
from 0.001806 frozen to 0.001071. The 11 jointly mixed far/near
fork indices were sparse, absent in one seed, and their seven
available seed means averaged only +0.000227. That comparison is
descriptive because selection conditions on both resulting payloads.
There is no reliable basis for estimating a tag budget from it.

## Scientific and practical judgment

The construction shows that changing public grouping can produce a
clock interaction within a fixed prediction task even with an exact
anonymous likelihood. It provides one controlled mechanism for
different effects of ambiguity. It leaves the magnitude of the P1A–P1B
difference unexplained and does not establish a general diagnostic
for deciding when a tag is worth obtaining.

A developer can check for exact update equivalence at a given
state and information contract. Outside those cases, P2C does not
supply a validated decision rule or practical threshold. A tag-budget
experiment is not justified by the small online effect and sparse
jointly mixed forks. A representative recurrent or hardware-linked
SNN experiment would require a separate externally motivated task
with delayed supervision and a falsifiable reason that group
geometry matters there. The current evidence does not justify
adding such a model simply to extend the paper.

The reviewed NeuroBench and Neuromorphic Sequential Arena tasks
evaluate temporal performance and resources. Their published task
specifications do not show a paired regrouping intervention that
keeps tagged learning fixed while varying the informativeness of
feedback clocks. P2C adds that controlled capability in a narrow
synthetic setting. Exact anonymous likelihood is established in
learning from label proportions. These comparisons do not revise
the P2B novelty claim.
[NeuroBench](https://arxiv.org/html/2304.04640) · [Neuromorphic Sequential Arena](https://ijcai.org/proceedings/2025/544) · [P2B reviewer audit](pivot_p2b_reviewer_audit.md)

## Proposed manuscript revision plan

1. Keep the manuscript and existing claims intact for external review.
   Add a future methods and results subsection only after review.
2. Lead with the controlled regrouping estimand, tagged invariance and
   failed online gate. Place continuing forks alongside frozen forks,
   with the mixed-label selection and denominators visible.
3. State the direction-versus-distance and joint-payload limitations.
   Keep the historical cross-task comparison descriptive.
4. Avoid a tag-budget claim. Seek an independently motivated
   representative task before expanding any neuromorphic or
   practical claim.
