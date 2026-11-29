# P2B submission readiness

## Verdict

**REVISION REQUIRED for the regular track.** The PDF is formatted
and reviewable. The author decision should remain separate from
formatting. Preserve the [full manuscript](../paper/nice2027_submission_candidate.pdf)
as a technical report and consider the
[late-breaking abstract candidate](../paper/nice2027_late_breaking_abstract_candidate.md)
after owner and author review. Neither artifact has been submitted.

## Contribution and evidence

The submission candidate is a benchmark protocol for measuring origin
recoverability, candidate update equivalence and subsequent prediction
loss under matched delivery clocks. The demonstration uses two small
synthetic spike-based task families, independent validation seeds and
a common-state one-update fork. Every central number traces to an
archived output. The score-variance screen failed across tasks and
the manuscript reports that failure. No new outcomes, intervals,
hardware claims or algorithmic successes were fabricated.
[Evidence audit](pivot_p2b_evidence_audit.md)

The regular-paper weaknesses are limited task and model coverage,
synthetic supervision, no hardware evaluation, no new successful
learner, a direct mathematical precedent for score covariance, an
unopened held-out partition, and a question shaped by prior
development. Chronological replay identifies the within-fork
intervention. It does not identify the separate impact of stale
feedback or establish external transfer. The available evidence
supports the bounded diagnostic contribution. [Reviewer audit](pivot_p2b_reviewer_audit.md)

## Formatting and venue

- The official IEEE conference starter uses
  `\documentclass[conference]{IEEEtran}`. The compilation log
  identifies IEEEtran V1.8b. The PDF is US Letter and two-column.
  Main text occupies pages 1 through 6, and references share page 6.
  The six-page file fits the official 4–8-page rule excluding references.
  [IEEE starter](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn) · [NICE call](https://easychair.org/cfp/nice2027)
- Four figures and four tables were reviewed in the rendered PDF.
  Two figures reproduce unchanged P2A vector plots and two are
  explanatory schematics. The 14 bibliography items resolve in the
  manuscript. Author, title, venue and year were checked against
  proceedings, publisher or author records.
- The author block identifies this as a scientific review copy.
  Approved authorship, affiliations and any venue-specific review
  presentation need confirmation before external submission. The
  draft includes a Codex disclosure in the acknowledgment.
  [IEEE submission policies](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/)
- The official call specifies 11 November 2026 AoE for regular
  papers, no supplemental material, and 1 February 2027 AoE for
  1–2-page late-breaking abstracts. The latter can be considered for
  presentation and are excluded from the proceedings.
  [NICE call](https://easychair.org/cfp/nice2027)

## Access and approvals

The repository's configured GitHub remote was verified as private.
The P2B branch and validation artifacts are local. The original
validation JSONL is ignored by Git. Reviewer access to either the
code or outputs has not been established. The PDF can be reviewed
independently, with the tables and methods needed to interpret
the findings. Reproduction requires an authorized package or
access path.

Publishing the code, synthetic validation outputs or any related
dataset package, changing repository visibility, granting access
and submitting through EasyChair each require explicit owner
approval. The scope of any approved release should exclude protected
seeds and unrelated historical supervisor material. Check permitted
artifact access against the venue's no-supplement rule before using
an external review link.
