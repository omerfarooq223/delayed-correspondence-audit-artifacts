# Study A execution specification — designed, not executed

This supplemental freeze resolves the k>2 clock notation before any A outcomes.
It does not alter P3-1a's executed B/C protocol or its thresholds. Study A is not
authorized for execution in this bounded P3 stage; the stop remains after B/C pilot.

## Exact future mechanism experiment

Development seeds 31201–31208; validation 31301–31312; held-out 31401–31416.
All remain ungenerated. RNG is NumPy PCG64 with SeedSequence(seed).spawn(6) for
warmup inputs/targets, future inputs/targets, common candidate centers, training
label-law bits, label assignments, and clock permutations respectively. Study A
has no dependency on any legacy or SHD held-out data. Use eight fresh development
seeds only if a separately authorized expansion proceeds. No adaptive tuning on A.

For each seed, draw 64 warmup examples with feature f=(1,z1,z2), z iid N(0,1),
y~Bernoulli(sigmoid(0.2+1.5*z1)). Initialize w=0 and train tagged mean scores
at step 0.2 in batches of 16 with no weight decay. Save the causal w after each
batch. Draw and store 128 future examples from the same teacher before any factor
assignment. The four saved states and the same future suffix per state are paired
across all cells. These are four correlated states per seed, not four replicates.
Report each seed's average. This is a common-state intervention; a wholly different
online training history is not used to isolate a factor.

At each state generate 16 candidate examples, partitioned into 8 groups of k=2 or
4 groups of k=4. Draw one common center mu per four examples; duplicate centers
as needed so the mean center across the 16 examples agrees for k=2 and k=4.
For a group set f_i=(1,mu+r*a_i*v), where a=(-1,1) for k=2 and
(-3,-1,1,3)/sqrt(5) for k=4, r in {0,0.5,2}, and v in {(1,0),(0,1)}.
The latter two orientations are predictive and nuisance relative to the fixed
future teacher. Coordinates and mean radius are matched; direction is an explicit
factor, not a hidden difference between near and far conditions. Mu coordinates
are iid N(0,1), shared across cells.

Equal-label training law: one fair independent bit for all k members. Mixed law:
k/2 positives, uniformly assigned. These training-label laws are interventions;
they deliberately need not follow the future teacher. This prevents label equality
from being an observational stratum, but means the experiment describes the local
mechanism under controlled teaching, not a natural prevalence or guaranteed tag
benefit. Future features, targets and teacher do not change. Record that the
candidate feature and training-label distribution changes across cells.

Actual physical-message permutation A is uniform on S_k. Public clock symbol C
is A with probability lambda, otherwise an independent uniform permutation, with
lambda in {0,0.5,1}. Thus P(A=a|C=c)=lambda*1[a=c]+(1-lambda)/k! before payload.
For k=2 the probability of correct clock identification is 0.5,0.75,1; for k=4
it is 1/24,25/48,1. **Use lambda, not a common raw accuracy across k.** This
supersedes the shorthand k=4 clock wording in the original thesis. Fixed public
calendar: all 16 predictions occur at integer slots 0–15; k messages for group j
arrive in slots 17+j*k through 16+(j+1)*k; one synchronized update follows slot32.
The clock symbol is a public side field so it cannot change delay or step count.

Enumerate all k! physical permutations in log space, add the declared clock
log-prior and all Bernoulli log probabilities, normalize, and compute posterior
mean complete score per example. Keep multiplicities for repeated labels; report
both physical-origin entropy and entropy after collapsing equal label assignments.
Mean the scores over all 16 examples; apply exactly one step of 0.2. Fully tagged
uses all true assignments with the same normalization. No-update uses saved w.
The exact clock-payload posterior is a baseline, not a new estimator.

For equal-information learning comparisons also evaluate EasyLLP, GeneralUPM and
PM with the same 16 examples and one step. Give them the same perfect-clock tags
when lambda=1. Intermediate-clock comparisons must use an explicit clock-aware
extension or be marked information-discarding ablations; no claim of superiority
from using additional information is allowed. Their random-clock formulas match
B/C, using public batch p and leave-one-bag-out references. Step 0.2 is common for
the local mechanism estimand; full learning claims need a separate equal-budget
development grid {0.05,0.2,0.8} per estimator and validation before confirmation.

## Outcomes, checks and boundaries

Apply one-update anonymous/tagged forks at each saved state. Primary mechanism
outcome: mean absolute difference of horizon-mean log loss on the same next32
future examples. Report signed difference, mean pointwise absolute difference,
score covariance, parameter gap, and origin diagnostics separately. Compare radius2
minus radius0.5 in mixed k=2 random-clock cells separately for each orientation.
The original thesis's >=0.002 nats and >=6/8 common-direction development rule stays.
No pooling over orientations or choosing a successful orientation afterward.

Continuing forks then receive the same future public labels in consecutive random
pairs, delayed by one 16-example window, step0.2, exact marginalization and k=2 for
both clones. Score the next32 predictions before delivery. This distinguishes the
initial controlled intervention from later learning under the fixed future law.
An all-trajectory variant would have a changed training data distribution throughout
and must be labeled a different estimand; it is not included in this A freeze.

Controls: r=0, equal labels, lambda=1 exact/tagged, no-update future equality,
score normalization, duplicate-label entropy and no candidate-size-dependent step
counts. Tagged invariance is required under regrouping of an unchanged block;
it is not expected when the manipulated feature/label law itself changes.
Require numerical agreement <=1e-12 for identities and finite probabilities.
Any failure stops A before inferential analysis. CPU float64, <2GB RAM and 600s
per development run, no GPU, 72 factor cells x 4 saved states x 8 seeds; enumeration
caps at 24 permutations. Stop without validation if magnitude/direction rule fails,
controls fail or compute cap is reached. No new labels, horizons or cells after results.

Validation would test the same two predeclared orientation contrasts; require
>=0.002 in both with positive lower descriptive seed-t intervals, adjusting two
confirmatory comparisons with simultaneous 97.5% intervals. Held-out remains closed
until a separately justified review. A mechanism pass alone cannot override the
B/C policy gate or establish an actionable disclosure policy.
