# P2D external review package

## Review copies and scope

- [Regular revision PDF](../paper/nice2027_regular_revised.pdf)
  and [LaTeX](../paper/nice2027_regular_revised.tex).
- [Late-breaking PDF](../paper/nice2027_late_breaking_candidate.pdf)
  and [LaTeX](../paper/nice2027_late_breaking_candidate.tex).
- [Contribution audit](pivot_p2d_contribution_audit.md) and
  [submission verdict](pivot_p2d_submission_decision.md).
- [P2B evidence matrix](pivot_p2b_evidence_audit.md) for the historical
  claims retained in the revision, and [P2C report](pivot_p2c_completion_report.md)
  and [causal analysis](pivot_p2c_causal_analysis.md) for the added section.

P2D reports archived evidence. It changes neither the previous papers
nor the experimental record. The regular manuscript previously drew
Weak Reject concerns about causal isolation, limited neuromorphic
relevance and lack of a practical diagnostic use. P2C addresses some
isolation concerns and fails its combined gate. The revised PDFs
are supplied for assessment. No additional human review was commissioned.

## Partitions and evidence roles

| Stage | Evidence used here |
| --- | --- |
| P0 and P1A development | 27001–27008, reused by P1A. Exploratory comparator and clock checks. |
| P1B development | 27401–27408. Exploratory overlapping temporal task. |
| P2A independent validation | P1A 27101–27120 and P1B 27501–27520. Fixed comparisons on new seeds from the same generators. |
| P2C controlled development | 27801–27808. New factorial streams. The combined engineering screen failed. |
| Protected data | P1A 27201–27240 and P1B 27601–27640 remained unopened. The original CSE held-out restrictions remain in force. |
| P2D | Archived evidence, document compilation and artifact verification only. |

## Local environment and reproduction

Install Python 3.12 and uv, then run `uv sync --locked` in the
repository root of an authorized checkout. Use Tectonic 0.17.0 with
IEEEtran V1.8b and Poppler for PDF inspection. Matplotlib 3.10.8
is used as a temporary dependency only for the archived figure check.

The following verification commands consume the original rows and
write build products to a temporary directory. They do not execute
an experiment generator.

~~~sh
set -eu
review_dir=$(mktemp -d)
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv pip check
uv build
uv run --locked python -I scripts/check_package.py
uv run --locked pytest -q
uv run --locked python scripts/summarize_pivot_p2a.py outputs/pivot_p2a/validation.jsonl > "$review_dir/p2a.json"
cmp "$review_dir/p2a.json" outputs/pivot_p2a/summary.json
uv run --locked python - <<'PY'
import json
from pathlib import Path
from contextsurvival_snn.evaluation.pivot_p2c import summarize
root = Path("outputs/pivot_p2c")
rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
assert len(rows) == 72
assert json.dumps(summarize(rows), sort_keys=True) + chr(10) == (
    root / "summary.json"
).read_text()
PY
uv run --locked --with matplotlib==3.10.8 python scripts/plot_pivot_p2a.py "$review_dir/p2a.json" "$review_dir/figures"
diff -qr "$review_dir/figures" paper/figures/pivot_p2a
for name in nice2027_regular_revised nice2027_late_breaking_candidate; do
  (cd paper && tectonic --keep-logs --outdir "$review_dir" "$name.tex")
  pdfinfo "$review_dir/$name.pdf"
  pdftoppm -r 120 -png "$review_dir/$name.pdf" "$review_dir/$name"
done
~~~

The frozen [P2A report](pivot_p2a_completion_report.md) and
[P2C report](pivot_p2c_completion_report.md) record the original
generation commands for separately authorized reproduction.
No reproduction step requires held-out inputs.

## Experiment-to-figure and table provenance

| Element | Provenance |
| --- | --- |
| Regular Figs. 1–2 | Explanatory LaTeX schematics of the declared clock laws and audit levels. They contain no data points. |
| Regular Fig. 3 | Unchanged P2A `p2a_online.pdf`. The archived validation rows supply seed-paired online loss and origin MAP. |
| Regular Fig. 4 | Unchanged P2A `p2a_forks.pdf`. The same archived rows supply full-horizon fork gaps and within-seed correlations. |
| Regular Tables I–IV | P2A validation JSONL and frozen summary. The seed, not the overlapping fork, is the unit of descriptive uncertainty. |
| Regular Table V and ablation text | P2C archived development rows and summary. The one-time tag subset and threshold were specified before the sweep. |
| Late-breaking abstract | Text only. Its key counts, loss gaps and ablation metrics trace to the same P2A and P2C artifacts. |

## SHA-256 manifest

Paths are relative to the repository root. Validation and development
JSONL are locally archived under ignored output directories.

~~~text
d0ccc008ad01c700f9550cc9270cd0b3a81a7c97db82893275b82ce1a641b1e2  docs/pivot_p0_protocol.md
d205f029f9b26b4879693436f8485439f1b98f095ac82e2fd6928b0029d05dcf  docs/pivot_p1a_protocol.md
d4e10d958b55363a752c2ffcf010a5576b47e2d6f19955004a586cbefcd0a51e  docs/pivot_p1b_protocol.md
9c44d18319b700941d97f107c1f471e914c0d1a68eacc9fe61f3e3b8a962ee2b  docs/pivot_p2a_protocol.md
a5c83086bb87f72f494994d77d2f90f3d805e29024aa6409a384adb02ee64275  docs/pivot_p2c_protocol.md
476bc0a800892225feb47a59f43b0831e0938350b1f5d1130c7e7e7b4829e86e  outputs/pivot_p0/results.jsonl
0addbf31a17b80e20e17b93354f15a6c3e94e2edbf6153c4311bf573ca74681c  outputs/pivot_p0/timed.jsonl
ed8cac36214d2214ffcdc539b247bba50fabeb68305dd9c30a111aa9ad8f7953  outputs/pivot_p1a/results.jsonl
2d31a59474e75097f0efc092c4cf06a8f0274408d59880d65a32b85a7889aad6  outputs/pivot_p1a/timed.jsonl
7ca65b40ce994c835122b39593b17c38f042d0714579cdd30c90112e512033de  outputs/pivot_p1b/results.jsonl
65eded6225d554d3e4228a3975c2afcac53b61cfa450e4cc714787c92447f84a  outputs/pivot_p1b/timed.jsonl
7dccf1f30f931e674b53b959fc32e665642ca2cca0acea5118282eb94e72e002  outputs/pivot_p2a/summary.json
da3abb80db3f0be701416840e20725cfae72108d5a5f753d6bbc8e75a6dac025  outputs/pivot_p2a/validation.jsonl
6466f964eeb66906c0556e6df5777a0adcbed089b033080f2527e7ac765a1be3  outputs/pivot_p2c/results.jsonl
09198f5ca5c18eb8f4cfdab7c331d3ad575bed33a39e6d591273d1ee10ee2710  outputs/pivot_p2c/summary.json
a8112f53a0067827594434f5daab8b1075425e0560f54537d094381ace7d7218  paper/figures/pivot_p2a/p2a_forks.pdf
edbc5de9e70109e46421357d8c5f3c71c130cb75774e6bd6d6a79e7deff1ce63  paper/figures/pivot_p2a/p2a_online.pdf
4d4ecb5f19ad3a737a44fa071d449069e460a01bd3a5ae302add1ad72404bad4  paper/nice2027_regular_revised.tex
030e73fbae188939a0b826b99d199ee7bf21bc703144f2aa67cbfb76b7e67cf8  paper/nice2027_regular_revised.pdf
684a738d93791f5cadc29e36931fb6dca4c991b1db80c89044e93a229a40ff66  paper/nice2027_late_breaking_candidate.tex
aa29eed80d92ee5af8c65b71a847ee429fe7f6640ac674dda038ad13a317412c  paper/nice2027_late_breaking_candidate.pdf
~~~

## Access and independent reviewer questions

The configured remote was verified private in P2B. The P2D branch and
original outputs are local, and external reviewer access is unverified.
The PDFs can be evaluated on their own. Source and data verification
requires an owner-approved artifact package or access path. The regular
call excludes supplemental material. Confirm allowable access and
approved author metadata before any actual submission.
[NICE call](https://easychair.org/cfp/nice2027)

1. Is the clock-by-grouping intervention and matched update fork a
   sufficient benchmark capability beyond LLP-Bench's bag analysis
   and established delay evaluation? Which comparison is closest?
2. Does the fixed tagged reference sufficiently address the original
   isolation objection given the coupled changes in feature direction,
   distance and label counts?
3. What representative neuromorphic task would make the distinction
   consequential? Would a direct debiased or drift-aware baseline
   change the reviewer's interpretation?
4. Do the failed gates and sparse mixed-label forks limit the work to
   a work-in-progress report? Which conclusion, if any, warrants
   a new frozen experiment?

## Verification record

The regular PDF is seven US Letter pages with main text and references
sharing page seven. The late-breaking PDF is one US Letter page.
Both use IEEEtran conference mode. Every rendered page was inspected.
All 16 regular and three late-breaking citation keys resolve in
first-use order. Build logs show initial font-encoding fallback and
some regular-paper underfull boxes, with embedded fonts and no
overfull boxes, missing characters or unresolved references.

The locked regression suite passed 306 tests with one CUDA skip.
Lint, formatting, dependency, source and wheel build and package
smoke checks passed. The archived summaries and P2A figures
reproduced byte for byte. The historical backup checksums and Git
object check passed. No validation, historical or held-out streams
were generated. No remote changes or submission occurred.

The branch is `pivot/p2d-publication-gate`, based on P2C
`9cd6a225cfc83a4b06f26dd8dc4569fcaf158338`.
