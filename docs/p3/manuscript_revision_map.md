# P3 specific manuscript revision map

Target source: `paper/nice2027_regular_revised.tex`. Keep that historical file and
PDF unchanged. This map specifies a separate future revision, not a claim that the
preserved seven-page manuscript has already become submission-quality.

| Manuscript location | Required change | Evidence/constraint |
|---|---|---|
| Title | Retain *Origin Ambiguity Is Not Learning Ambiguity*; consider a scope subtitle such as *A Negative Audit of Correspondence Diagnostics in Online Spike Readouts*. | Avoid suggesting a new learning algorithm or general causal theory. |
| Abstract | Retain historical P2A/P2C failed gates. Add the bounded SHD pilot, modern estimator comparison and failed allocation gate; remove any prospective implication that covariance is a practical tag-value rule. | P3 task 0.245556 frozen-minus-tagged; variance vs predictive KL 0.002355, vs random-tag GeneralUPM -0.044352. Distinguish development evidence from independent confirmation. |
| Introduction, contribution paragraph | Lead with an evaluation question: when does missing correspondence change future prediction, and can an update diagnostic guide disclosure beyond existing estimators/acquisition rules? Claim an audit plus negative evidence. | `research_thesis.md`; `scientific_decision.md`. No theorem or covariance novelty. |
| Related work, LLP paragraph | Keep Sun et al. for exact likelihood. Expand EasyLLP and Applebaum et al. from citations to directly implemented comparisons, citing equations and finite-batch adaptations. Add the precise provenance-acquisition baseline relationship. | EasyLLP Eq.3; GeneralUPM Eq.2 and Appendix D.3. Predictive KL is a specified one-step expected model-change baseline, not exact BALD or a novel method. |
| Gradient-equivalence analysis | Preserve score normalization, equal-label/feature cases, coordinate dependence and Louis attribution. Do not add a new theorem label for the trace identity. Add why parameter-space variance and predictive-KL can rank tags similarly. | Existing derivation plus P3 result; empirical similarity is not an equivalence theorem. |
| Problem/information contracts | Add a table separating original synthetic clocks from SHD's imposed random pair delivery, public memberships, purchase times and paid origins. | SHD has authentic speech source inputs, artificial cochlea spikes and artificial feedback censoring. No real-world delay distribution claim. |
| Causal benchmark protocol | Keep original P1A/P1B unchanged. Add P3's 16-example windows, one-window lag, one synchronized readout update and future prediction scoring after initial32. Clearly label readout-only SNN. | `frozen_protocol.md`, `inventory_amendment.md`, machine-readable configs and source. Do not call it a trained recurrent SNN or full SHD benchmark. |
| Partitions/reproducibility subsection | Add speaker0/1 tuning, 2/3/6/7 development, 8/9 reserved validation and 10/11 reserved held-out. Disclose P3-1 inventory stop and P3-1a pre-model amendment. | Original protocol and freeze remain archived. No old held-out partition opened. Four speaker means, not 24 independent recordings. |
| New P3 baseline table | Include frozen, tagged, exact, EasyLLP, GeneralUPM, PM and all six 25%-budget comparisons, with matched tuning allowance and absolute loss. | `baseline_comparison_results.md`; `results/baseline_summary.json`. Full tags are an endpoint, not a guaranteed optimization bound. |
| New P3 allocation table | Report every comparator-minus-variance contrast, including failures versus predictive KL, EasyLLP and GeneralUPM. Mention common-rate equality. | Do not headline only random/entropy wins. Loss margins 0.01 and group-direction rule were frozen before model outcomes. |
| New P3 fork subsection | Report frozen16 and continuing32 effects separately from full online policies, 30 forks, 15 mixed, only two eligible speaker groups. | Speakers3/6 lack full32 future horizons. No zero imputation; no independent-fork intervals. |
| Existing validation and controlled grouping sections | Preserve P2A/P2C numbers, thresholds and failed results verbatim. Keep their roles distinct from P3 development. | P2A +0.10, 15/20 in each task failed; P2C 0.005 online interaction failed despite conditional continuing component. |
| Study A extension | Put the prospective design in future-work/reproduction material, not Results. Correct the k=4 clock via lambda noisy-permutation channel. | `study_a_execution_spec.md` was designed but never executed. No invented factorial outcomes. |
| Discussion | Make strong baselines central: diagnostic utility against exact likelihood alone did not establish practical advantage; established UPM and predictive KL explain the strongest comparisons. | The result supports narrower evaluation methodology, not algorithm development success. |
| Limitations/conclusion | Add binary restriction, small speaker denominators, fixed LIF layer, artificial feedback, plug-in estimator adaptations and untested validation. Conclude REVISE-SCOPE; current full-paper submission remains NO-GO. | Do not generalize a negative pilot into universal uselessness of provenance. |
| Acknowledgment/artifacts | Retain existing assistance disclosure and provide local hashes, run commands, authorized-data access manifest and archived predictions for owner review. | No public code release, sharing or submission has been performed. |

## Proposed contribution paragraph for a later revision

We present an information-controlled audit of correspondence censoring in online
spike readouts. The audit separates physical origin uncertainty, conditional score
disagreement, isolated update effects and accumulated future prediction loss.
It uses established latent-assignment likelihoods and Louis's missing-information
covariance rather than introducing a new learning rule. Historical synthetic screens
and a bounded development pilot on SHD speech-derived spikes show why improvements
over origin entropy or random disclosure do not establish a useful allocation method:
a function-space acquisition baseline nearly matches covariance selection, and a
modern label-proportion estimator with random disclosure performs better. These
results delimit the diagnostic's demonstrated utility and motivate stricter baseline
and information controls for provenance evaluation.
