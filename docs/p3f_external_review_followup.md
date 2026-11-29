# External review follow-up

This tracks the two supplied reviews and their final summary. The trainable-SNN evaluation adds an out-of-development comparison on two reserved SHD speakers. The main claim remains an empirical distinction between origin recovery, update disagreement and signed future loss.

| Reviewer request | Status | Evidence or remaining limit |
|---|---|---|
| 1. State the main contribution directly | Addressed | The introduction states when origin uncertainty can coexist with update equivalence and explains why differing updates need not improve future predictions. |
| 2. Explain attenuation after conditioning | Addressed | The factorial section and results figure distinguish ranking across geometry and timing conditions from ranking within fixed regimes. The lower correlations do not quantify the share explained by any factor. |
| 3. Evaluate more speakers and reserved recordings | Partly addressed | The trainable model was evaluated on two reserved speakers after freezing. Six orders per speaker reuse recordings. Broader independent coverage, the final holdout, and external datasets remain open. |
| 4. Test a trainable SNN | Addressed for a recurrent backbone | The new experiment trains input and recurrent parameters through hard spikes with surrogate gradients. It uses temporal backpropagation on buffered inputs. Local plasticity and deployment efficiency remain untested. |
| 5. Test adaptive selection at GeneralUPM weights | Addressed | Both the fixed-front-end development replay and the recurrent reserved-speaker replay include an adaptive arm. On the reserved speakers adaptive beats random at equal budget, while the transplanted schedule performs almost identically. |
| 6. Explain the teaching-label alignment reversal | Addressed | The intervention changes feature-to-label assignments at fixed delivered label counts. The paired sign reversal persists in a 32-seed simulator replication through predictions 97–128. |
| 7. Separate diagnostic magnitude from learning benefit | Addressed | The paper reports absolute and signed effects separately, preserves the failed signed proxy screens, and presents the new policy comparison as an empirical outcome rather than a signed prediction from variance. |
| 8. Explain and check the 64-to-48 inventory amendment | Partly addressed | The manuscript documents the original stop, feasibility rationale and locally hashed amendment. All matched contrast directions persist when restricted to the two development speakers meeting 64. The retrospective two-speaker restriction cannot establish that the amendment had no effect. Both new validation speakers satisfy 64. |
| 9. Clarify the experimental chronology | Addressed | The evidence map separates development, reserved validation, retrospective checks and independent simulator replication. Recording orders and nested states remain repeated units. |

## Effect on the paper's claims

The recurrent validation strengthens the case that a matched purchase-schedule comparison is informative on new speakers and under a trainable backbone. GeneralUPM adaptive beats GeneralUPM random by 0.09656 nats per prediction on average, with positive means on both speakers. The adaptive advantage over the transplanted schedule is absent. Fully tagged delayed updates also increase loss relative to freezing by 0.00502 nats, despite a substantial development gain. These controls narrow any claim that adaptive variance is superior or that more correspondence improves every learner.

The manuscript should proceed as a scoped methodological audit. The clearest remaining experiment for broader claims is a prospectively frozen evaluation on more independent recording groups or a second corpus, with a longer scored stream. A separate experiment would be required for a claim about local plasticity. The current paper provides a reproducible recurrent validation and gives its negative outcomes equal visibility. [Full experiment record](../experiments/p3f/README.md)
