# P3C completion report

**Decision: READY FOR EXTERNAL REVIEW.** The separate six-page manuscript incorporates the fixed-regime sensitivity analysis, the matched SHD replay and the conditional teaching-law experiment. The title and conference format follow the supplied manuscript.

- [Factorial robustness](p3c_factorial_robustness.md)
- [Matched SHD comparison](p3c_matched_shd_comparison.md)
- [Negative benefit analysis](p3c_negative_benefit_analysis.md)
- [Manuscript source](../paper/origin_ambiguity_revised.tex) and [PDF](../paper/origin_ambiguity_revised.pdf)
- [Adversarial review](p3c_adversarial_review.md) and [publication decision](p3c_publication_decision.md)

## Chronology and scope

The P3C replay and teaching-law protocols and runner were locally committed in 577bedb before their first executions. The fixed-regime ranking is a post-outcome reanalysis of the unchanged P3B factorial. The conditional teaching-law contrast was motivated by the original result and reuses its 32 states. The SHD replay adds only 24 trajectories on reused recordings to the three reproduced arms. It uses the exact learner's realized variance purchases as a shared schedule. This resolves the estimator/schedule attribution in the crossed replay and leaves adaptive GeneralUPM selection outside the comparison.

The original P3 inventory stop and local pre-outcome amendment record are preserved. Archival files that had been untracked are committed now to make the reviewed workspace reproducible. This archival commit occurs after their original outcomes and supplies no earlier timestamp. Historical protocols, results and manuscripts match their manifests.

## Verification

- Recomputed all 408 archived SHD primary losses from predictions. Three crossed replay arms matched archived probabilities within 1e-12.
- Reproduced all 2,304 factorial rows, crossed SHD results, teaching-law results and stratified summaries byte for byte. Verified that the anonymous branch is invariant to the teaching-law switch within 1e-12.
- Checked all 21 historical artifact hashes, all 28 P3 package hashes, P3C freeze hashes and all nine P2E backup checksums. Git object integrity passed.
- Regression suite passed 338 tests with one CUDA availability skip. Ruff lint and formatting passed.
- Built the LaTeX source with Tectonic. Rendered all six final pages with Poppler at 100 dpi and visually inspected the tables, equations, plot, citations and page boundaries. The build has underfull-box and font fallback warnings, with no overfull boxes or unresolved references in the final pass.

## Reproduction

From the repository root, use the official training archive described in the P3 provenance. The SHD runner checks its digest and reads spike arrays only for archived development IDs.

~~~sh
uv sync --locked
p3c_replay=$(mktemp -d)
uv run --locked python scripts/audit_p3b_archive.py
uv run --locked python scripts/run_p3b_factorial.py "$p3c_replay/factorial.jsonl"
cmp "$p3c_replay/factorial.jsonl" experiments/p3b/factorial.jsonl
uv run --locked python scripts/analyze_p3c_strata.py > "$p3c_replay/strata.json"
cmp "$p3c_replay/strata.json" experiments/p3c/strata.json
uv run --locked --with h5py==3.15.1 python scripts/run_p3c.py shd "$p3c_replay/shd.json"
cmp "$p3c_replay/shd.json" experiments/p3c/shd.json
uv run --locked python scripts/run_p3c.py teaching "$p3c_replay/teaching.json"
cmp "$p3c_replay/teaching.json" experiments/p3c/teaching.json
(cd paper && tectonic origin_ambiguity_revised.tex)
~~~

P3C stops at local independent-review handoff.
