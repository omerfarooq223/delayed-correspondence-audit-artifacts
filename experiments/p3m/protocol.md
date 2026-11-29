# P3M — source-trained, warm-start provenance acquisition

This is a new study motivated by the failed independent cold-start learning check in P3L. Preserve that failure. The user authorized a search for a stronger practical policy claim. The intended scope is incremental provenance purchases for a source-trained learner on new speaker groups. It does not establish a from-scratch policy or reverse the earlier cold-start outcome.

Commit this protocol and initial implementation before new model outcomes. Commit exact source, validation and held-out IDs before model fitting. Commit selected settings and the final runner before held-out evaluation. The consumed P3L SHD and SSC binary test sets are excluded from tuning and confirmation.

## Dataset and partitions

Download the official SSC training and validation archives using their published MD5s. Use the already specified zero/one labels and original preprocessing. Treat speaker IDs as decoded strings. Reserve SSC-training speakers for confirmation when SHA256("reserve:"+speaker_id) modulo 4 is zero. The other speakers form the source/development pool. Assign held-out speakers to eight streams by SHA256("test:"+speaker_id) modulo 8. Validation uses the official SSC validation archive, excluding any speaker present in SSC training or in the consumed SSC test archive. Use four validation streams by SHA256("validation:"+speaker_id) modulo 4.

Select the 384 source recordings with smallest SHA256("source:"+official_record_index) from the eligible nonreserved training pool. All arms receive the identical 384 labelled records and source-trained initialization. These are a shared initial supervision cost, separate from online tag budgets. A fixed 32-record probe is the first 32 of these 384 source records. Every policy has access to the same labels. The probe-risk selector uses them to score hypothetical updates.

Remove source records from development replay. Assign remaining source-pool speakers to four development streams using SHA256("development:"+speaker_id) modulo 4. Development streams may share speakers with pretraining and make no independence claim. Each development stream takes at most 384 records, validation and test streams at most 256, by fixed hash of record index. Require at least 128 records per stream. Do not rebalance by outcomes. Whole 16-record windows and three seeds 35101-35103 apply throughout.

Check speaker separation between source, validation, held-out and consumed test groups, and exact spike fingerprints across selected partitions. Any overlap or inadequate stream stops the study. Metadata and fingerprint checks may precede fitting; no held-out model outcomes may be computed until the final freeze.

## Fixed stabilization and initial learning screen

Reuse the P3F recurrent LIF model and preprocessing. Pretrain it for exactly eight epochs on the 384 source records using Adam, rate 0.001, batches of 32, weight decay 0.0001 and gradient norm clipping at 1.0. Initialize from Model(seed+300000) and deterministic epoch permutations. No architecture selection or early stopping. Preserve source-trained weights as the frozen endpoint.

Online learning uses SGD, weight decay 0.0001, clipping at 1.0 and the mean objective over the most recent four completed feedback windows. This bounded replay buffer is identical across updating methods. Each past window retains only its publicly determined targets and purchased origins for supervised terms. Future evaluation labels never enter policy scores or anonymous terms.

A public equal-label pair is supervised for free under every objective and purchase policy. This makes an equal-pair tag incapable of changing its training term. Mixed unpurchased pairs use exact marginalization or the declared GeneralUPM formula. Report this departure from P3L explicitly.

First run only source-pretrained frozen and fully tagged controls over rates {0.005,0.02,0.08,0.32} on development and the four fresh validation streams, at most 120 trajectories. Select tagged rate by equal-stream validation loss, smaller-rate tie break. Continue only if tagged gain over freezing is >=0.02 nats and positive in >=3/4 validation streams, all input/recurrent changes exceed 1e-6, and mean tagged accuracy is >=0.60. The 0.02 criterion follows the previous learning gate; accuracy 0.60 requires nontrivial discrimination on a binary speech task. If no rate qualifies, stop without policy tuning or held-out model outcomes. Report this attempted stabilization as a failed feasibility screen.

## Conditional acquisition study

Only after the learning screen passes, implement and freeze these comparisons.

Use frozen, full tags, exact anonymous, exact mixed-label random, GeneralUPM anonymous, unrestricted random, mixed-label random, label-assignment entropy, conditional score variance and one-step expected source-probe loss selection. All selective policies buy the same budget, and all see the same available features, public clocks, labels and source data. No new acquisition theory or algorithmic novelty is claimed for these established ideas.

Entropy is binary entropy of the model assignment posterior on mixed pairs, zero for equal pairs. Variance uses the original complete-score covariance with gradients over all trainable parameters. For the risk baseline, compute the gradient of the shared replay objective before new tags. For a proposed purchase set, enumerate its two-way assignments with independent current-model posterior weights. Replace only purchased mixed-pair terms by their hypothetical supervised terms, apply the actual clipped SGD and decay virtually, and evaluate mean binary cross-entropy on the fixed 32 source probes. Greedily add the candidate minimizing posterior expected probe loss, breaking ties by the shared random priorities. This is a one-step source-probe approximation to risk-based acquisition, not an oracle of future loss. It has a larger computation cost, which must be reported.

Give every updating arm the same four online rates and three validation orders at budget two of eight, selecting its lowest equal-stream validation loss. No grid expansion. Also compare at the tagged-selected common rate. Freeze all choices. Held-out evaluation uses both budgets one and two of eight, without retuning for budget one. Full/no-tag endpoints are evaluated once per rate when reusable across budgets. Include all arms and both common-rate and separately tuned contrasts.

## Outcomes and claim gates

Primary outcome is prequential binary log loss after 32 startup predictions, averaging three orders within a stream and then streams equally. Secondary outcomes are accuracy, mixed purchases, update counts, source and online label cost, and CPU selection/training time. Preserve per-prediction losses, targets and purchases.

For a useful practical policy claim, independent tagged learning must improve on the pretrained frozen endpoint by >=0.02 nats with >=6/8 positive stream gains. The candidate selective policy must also beat freezing by >=0.01 and have >=6/8 positive streams. Its comparison with unrestricted random requires >=0.01 and >=6/8 positive streams at both budgets, under both rate-comparison rules. A claim that purchases themselves add value additionally requires >=0.01 over the corresponding no-tag estimator under the same direction rule. A new adaptive-ranking claim requires >=0.01 over mixed-label random and both entropy and variance, with >=6/8 positive streams. These are descriptive practical criteria using the existing binary-task scale, not significance guarantees. Report all misses.

Use eight-stream descriptive 95% t intervals (df 7), with each stream containing disjoint speakers. Reused orders and individual speakers within a stream are not independent policy replications. Report all stream gains. No claim of universal benefit, corpus-independent superiority or new mathematics follows.

## Bounded execution and stopping

No held-out outcome before both the learning and frozen acquisition prerequisites pass. Stop on missing provenance, failed hashes, duplicate leakage, inadequate inventory, nonfinite scores or incorrect tag counts. No new architecture, budget, rate, pretraining epoch count or replay length after outcomes. At most eight hours single-thread CPU after downloads; prepare a reproducible GPU runner only if measured CPU cost requires it. No GPU result is assumed. Permit one deterministic reproduction per completed stage, excluding timings.

If the learning screen fails, preserve all results, leave the held-out model evaluation unopened, and stop with a feasibility decision. This protocol does not authorize chasing a positive outcome by changing the task after a failed screen.

## Pre-outcome efficiency question

Added before downloading finished, before source fitting and before any P3M model outcome. A useful provenance policy can also be to avoid purchasing tags when aggregate supervision already suffices. Exact marginalization is the prespecified primary estimator for this budget-saving question; GeneralUPM is secondary. Their established LLP mathematics receives no new-method claim.

The exact no-tag learner must improve on the pretrained frozen endpoint by >=0.01 nats with >=6/8 positive stream means, while the independent full-tag learning gate also passes. For each stream compute exact-no-tag minus full-tag loss. Require its descriptive one-sided 95% t upper bound (df 7, critical value 1.894578605) below the predeclared 0.01-nat practical margin, under both common-rate and separately tuned comparisons. Report the complete contrasts and the same comparison for GeneralUPM even if they fail. This is a bounded empirical budget-saving screen with eight stream units, not universal equivalence or a new learning theorem. The shared cost of 384 labelled source recordings remains explicit. No extra experiment, selector, rate or outcome-driven choice is authorized by this additional question.
