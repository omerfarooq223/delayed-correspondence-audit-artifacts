# P2B completion report

**Recommendation. REVISION REQUIRED for regular submission.**
The full IEEE manuscript is preserved as a technical report and is
ready for external scientific review. Consider the separate
late-breaking abstract after author and owner review. The current
evidence supports the bounded protocol, with limited empirical
coverage and no cross-task score-variance predictor.

## Review package

- [Compiled IEEE manuscript](../paper/nice2027_submission_candidate.pdf)
  and [editable LaTeX](../paper/nice2027_submission_candidate.tex).
- [Late-breaking abstract candidate](../paper/nice2027_late_breaking_abstract_candidate.md).
- [Claim-to-evidence audit](pivot_p2b_evidence_audit.md),
  [reviewer audit](pivot_p2b_reviewer_audit.md), and
  [submission readiness](pivot_p2b_submission_readiness.md).

The numerical audit reproduced the frozen P2A summary from the original
validation JSONL without regenerating streams. An independent pass
counted 81,920 completed groups across 160 seed-setting rows. It
confirmed the 5,522/10,240 origin MAP count, 7,828/10,240 exact
candidate-update equality count and 1,436/2,194 eligible cancellation
count for randomized nonmirrored P1B. The manuscript preserves the
0.08863 versus 0.00172 validation contrast, descriptive intervals,
error-metric differences, switch results, mirrored-control weakness
and the failed P2A utility criterion. Development results are labeled
as exploratory. The isolated update effect is distinct from the
observational crossing and variance strata.

## Typesetting and visual verification

The source uses the official IEEEtran conference layout. Tectonic
0.17.0 compiled it with IEEEtran V1.8b. Poppler reports six US Letter
pages at 612 by 792 points. Main text reaches page six, where the
references begin. All pages were rendered and inspected for column
flow, figures, tables, equations and citations. The two experimental
figures use the archived vector PDFs. The contract and measurement
schematics contain no experimental data. The font inventory shows
embedded fonts. There are no missing-character, overfull-box or
unresolved-reference warnings. The compiler reports initial font
fallback warnings before the T1 font setup and underfull vertical
boxes from column layout. The rendered pages were checked for their
visible impact.

The manuscript includes 14 numbered references and distinguishes
Louis's covariance identity, exact label-proportion likelihood,
and established causal replay from the evaluated protocol. The
official template and NICE page rules were verified. Author metadata
is intentionally withheld in the review copy pending author approval.

Build from the repository root with:

~~~sh
(cd paper && tectonic nice2027_submission_candidate.tex)
~~~

| Artifact | SHA-256 |
| --- | --- |
| LaTeX source | `3b8c981cac1e8f9bfaba9258b118a8c3d67fbe8f17ae99ecdca01fbf8090cf14` |
| Compiled review PDF | `cc203f939856c82c596b493a20777266f46928461a1151b694cdc399069be969` |

## Verification and preservation

The full regression suite passed 291 tests with one CUDA availability
skip. Ruff lint and formatting and the 20-package dependency check
passed. Git object verification, all archived pivot output hashes
and M4D backup checksums passed. No historical tracked files were
changed. No validation streams were generated, no held-out partition
was opened, and no submission, push or merge was performed.

The work is on `pivot/p2b-paper-finalization`, based on P2A
`5bc1be6be660c05fb960ed9130d4fdff63259f55`. The working tree was
checked clean after the local reporting commit. The private remote
and local ignored outputs do not provide a reviewer reproduction
path. Owner-authorized artifact access and approved author metadata
remain practical blockers in addition to the scientific scope concerns.
