# P3B scientific decision

**NARROW-PAPER.** Study A adds a prospectively specified empirical contrast beyond the historical negative screens. Raising the candidate radius increased the absolute frozen loss difference in both orientations. Score variance ranked the size of continued loss changes better than physical assignment entropy in this grid. The directional and mean disclosure-benefit screens failed. Predictive KL was competitive and the synthetic teaching labels constrain the interpretation of the negative signed result.

The SHD archive supports the narrower lesson that both the learner and the acquisition policy matter. Within exact marginalization, variance improved on random and entropy under the fixed tag budget. Under identical random purchases, GeneralUPM and exact marginalization diverged substantially. GeneralUPM random versus exact variance therefore cannot identify a selector effect. Four speaker groups and a locally recorded, uncommitted inventory amendment provide development evidence.

A paper scoped to empirical limitations of provenance proxies could report these results with their clock, geometry and teaching-law controls. Evidence for a differentiated full-paper contribution would require a new prospectively specified test and external replication. The regular manuscript is preserved as the object of independent review.

## Deliverables

- [Baseline fairness audit](p3b_baseline_fairness_audit.md)
- [Frozen factorial protocol](p3b_controlled_factorial_protocol.md)
- [Controlled factorial results](p3b_controlled_factorial_results.md)
- [Cross-experiment synthesis](p3b_cross_experiment_synthesis.md)
- [Manuscript contribution assessment](p3b_manuscript_contribution_assessment.md)

The local P3B protocol and runner were committed before outcomes in `40ffbc4` on `codex/p3b-mechanism-audit`. The frozen continuation specification adds a shared pending feedback window so an update falls inside the scored horizon. The original empty-queue timing gives the same next-32 contrast as frozen scoring. The radius gate uses the original frozen estimand.

To reproduce in the P3 workspace, run the archive audit and factorial runner, passing a fresh output path to the runner. Compare that output against the archived JSONL. The summary script reads the archived factorial rows and regenerates the cell and seed-level tables.

```sh
uv run --locked python scripts/audit_p3b_archive.py
p3b_replay=$(mktemp -d)
uv run --locked python scripts/run_p3b_factorial.py "$p3b_replay/factorial.jsonl"
cmp experiments/p3b/factorial.jsonl "$p3b_replay/factorial.jsonl"
uv run --locked python scripts/summarize_p3b.py
```

P3B ends at the development audit and this verdict. Validation and held-out data remain reserved for separate review.

## Verification record

- The second Study A execution reproduced all 2,304 JSONL rows byte for byte. Grid coverage, clock controls and continued update checks passed.
- Six independent automatic differentiation checks matched the exact marginal score for k=2 and k=4 at all three clock strengths to 1e-12.
- Regression suite passed 338 tests with one CUDA availability skip. Formatting, lint and Git object checks passed.
- All 21 historical artifact hashes, all 28 P3 package hashes and all nine P2E backup checksums matched. The archived P3 predictions were the sole SHD outcome input to this audit.
