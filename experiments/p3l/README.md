# P3L — equal-rate search and independent transfer

Scientific decision is REVISE-SCOPE. The manuscript submission verdict remains REVISION REQUIRED. The relative filter result transfers, but the independent learning control fails.

## Chronology and information

Protocol and runner were committed in 28a43cb before the new tuning model outcomes. The independently audited groups, selected rates and implementation hashes were committed in dd55f05 before independent model outcomes. These are local freezes. They are not a public preregistration or an externally authenticated timestamp.

All seven updating arms received the same four rates, one SGD step per eligible delivery, the same inputs, messages, public timing and fixed replay seeds. Full supervision and anonymous endpoints have different information budgets from the selective policies. Rate 1.0 minimized reused-validation loss for every arm, so common-rate and separately selected-rate comparisons coincide. The upper endpoint was retained without expanding the grid.

The stability screen passed on the three new reused-validation orders. Tagged gains on speakers 8 and 9 were 0.07686 and 0.12149 nats. That differs from the original six-order failure at the same rate and therefore cannot be attributed to successful rate retuning. Initialization/order sensitivity remains.

## Independent sample

SHD official test speakers 4 and 5 supplied 84 and 90 zero/one recordings. Both are absent from the full SHD training archive. They provide 48 scored predictions per order after complete-window truncation and startup exclusion.

SSC official test supplied 1,520 zero/one recordings from 388 speakers. SHA256 of decoded speaker IDs assigned eight disjoint cohorts, containing 38-55 speakers and 157-241 records each. Three reused orders per cohort retain 1,456 full-window recordings and score 1,200 predictions per order across cohorts. The eight cohorts are the units for descriptive intervals. They are not 388 independent policy trajectories. SSC adds another corpus with the same cochlear spike conversion, not another sensing modality.

All selected test recordings were fingerprinted from raw spike times and units. No exact match occurred against the complete SHD training archive or another selected group. The download MD5s matched the official source. This check rules out exact duplicate records, not every possible shared upstream provenance or transformed duplicate.

## Losses

| Arm | SHD two-speaker mean | SSC eight-cohort mean | SSC accuracy |
|---|---:|---:|---:|
| frozen | 0.692360 | 0.694040 | 51.06% |
| tagged | 0.732375 | 0.748422 | 52.91% |
| exact_anonymous | 0.846421 | 0.740547 | 52.58% |
| exact_mixed_random | 0.797670 | 0.745794 | 53.03% |
| upm_anonymous | 0.766232 | 0.766732 | 53.37% |
| upm_random | 0.792235 | 0.772678 | 52.42% |
| upm_mixed_random | 0.668549 | 0.748745 | 53.55% |
| upm_variance | 0.656204 | 0.749255 | 53.80% |

Losses are nats per prediction. Means give each group equal weight after averaging three reused orders. Log loss is primary. Threshold-0.5 accuracy is secondary. Neither the modest SSC accuracy changes nor relative policy contrasts override the failed primary learning screen.

## Frozen comparisons

### shd_test

| Contrast | Mean gain | Positive groups | 95% descriptive interval | Frozen screen |
|---|---:|---:|---|---|
| upm_random_minus_upm_mixed_random | +0.123686 | 2 | Not estimated for two speakers | Pass |
| upm_mixed_random_minus_upm_variance | +0.012345 | 1 | Not estimated for two speakers | Fail |
| frozen_minus_tagged | -0.040015 | 1 | Not estimated for two speakers | Fail |
| exact_anonymous_minus_upm_anonymous | +0.080189 | 2 | Not estimated for two speakers | Pass |
| exact_mixed_random_minus_upm_mixed_random | +0.129121 | 2 | Not estimated for two speakers | Pass |
### ssc_test

| Contrast | Mean gain | Positive groups | 95% descriptive interval | Frozen screen |
|---|---:|---:|---|---|
| upm_random_minus_upm_mixed_random | +0.023932 | 8 | [0.014291, 0.033574] | Pass |
| upm_mixed_random_minus_upm_variance | -0.000510 | 4 | [-0.004367, 0.003348] | Fail |
| frozen_minus_tagged | -0.054382 | 0 | [-0.072103, -0.036661] | Fail |
| exact_anonymous_minus_upm_anonymous | -0.026185 | 0 | [-0.040586, -0.011785] | Fail |
| exact_mixed_random_minus_upm_mixed_random | -0.002952 | 3 | [-0.010213, 0.004309] | Fail |

The 0.01-nat and direction screens for random-minus-filter pass on both corpora. Variance fails its incremental screen on both. On SHD its mean increment exceeds 0.01, but only one speaker improves. On SSC its increment is slightly negative and its descriptive interval spans zero. This is not an equivalence result.

Full tagging fails the independent learning screen on both corpora. On SSC all eight cohorts have worse tagged loss than freezing, and every updating arm has worse overall mean loss. GeneralUPM versus exact anonymous reverses direction between SHD and SSC. Neither overall estimator superiority nor useful acquisition beyond freezing is established.

## What is stronger and what is weaker

The extra corpus, complete controls, equal tuning allowance and committed freezes strengthen the methodological audit. The public filter survives a more demanding relative comparison. The practical policy claim weakens because the independent corpus does not demonstrate meaningful online learning. The experiment does not fix the original instability or establish its cause. Retain it prominently.

## Reproduction

Use the locked repository environment with h5py 3.15.1. The runner is CPU-only. Commands below are issued from the repository root. Existing output paths are deliberately never overwritten.

~~~sh
uv run --locked python scripts/download_p3l_data.py
uv run --locked --with h5py==3.15.1 python scripts/run_p3l_stability.py tuning /tmp/p3l-tuning.json
uv run --locked --with h5py==3.15.1 python scripts/run_p3l_stability.py evaluation /tmp/p3l-evaluation.json
uv run --locked python -c 'import sys,json; sys.path.insert(0,"scripts"); from summarize_p3l import summarize; print(json.dumps(summarize(),indent=2))' > /tmp/p3l-summary.json
uv run --locked --with h5py==3.15.1 python -c 'import sys,json; sys.path.insert(0,"scripts"); from audit_p3l_inventory import audit; print(json.dumps(audit(),indent=2))' > /tmp/p3l-inventory.json
~~~

The module calls above regenerate the inventory and summary into temporary files without replacing the archived outcomes. Compare regenerated IDs and fingerprints to the archived inventory before evaluating. The model evaluation verifies the committed tuning.json and inventory.json hashes, so the /tmp tuning rerun is for comparison and does not silently replace frozen choices.

All 522 tuning trajectories and 240 independent trajectories reproduced exactly with selection_seconds and training_seconds excluded. The full existing suite passed 338 tests with one CUDA availability skip. No GPU outcome was used. Historical result and freeze files were preserved.
