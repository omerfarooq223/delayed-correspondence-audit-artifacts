# P3M source-trained feasibility result

Decision is STOP AT THE LEARNING SCREEN. The route produces a discriminative warm-started learner and positive mean online gains on all four fresh validation streams. It misses the prespecified 0.02-nat incremental gain criterion. Purchase policies and held-out model outcomes were not evaluated.

## Design and supervision

The same P3F recurrent SNN received 384 labelled SSC source recordings, eight Adam epochs, clipped gradients and four-window online replay. These changes form a common stabilization package, not a separately identified causal explanation for improvement. All later policy arms would have shared this source supervision and initialization. The 384 source labels are an additional common information cost compared with P3L cold starts.

The source set spans 291 speakers. Four fresh official-validation streams contain 176,197,203 and 159 binary recordings from 196 distinct speakers in total. Three fixed orders reuse recordings. Development and validation use disjoint speaker sets. Eight sealed confirmation streams reserve 1,381 recordings from 371 additional speakers in the SSC training archive. They have no model outcomes.

## Inventory amendment and chronology

The original hash assignment stopped because one confirmation stream had 103 records against the frozen 128 minimum. initial_inventory_stop.json and initial_inventory_error.txt retain this failure. Before any P3M fitting, the metadata-only amendment balanced counts by whole speakers, keeping the reserved pool and minimum intact. This gives streams of 172-173 records. The amendment was committed in 6533762, and the exact final source/validation/confirmation IDs and screen hashes were committed in 8e9793b before fitting. This differs from the older inventory change that lacked a pre-outcome commit.

## Validation outcomes

| Online rate | Mean log loss | Accuracy | Gain versus frozen |
|---:|---:|---:|---:|
| Frozen after source training | 0.519992 | 78.98% | — |
| 0.005 | 0.510343 | 79.50% | +0.009648 |
| 0.02 | 0.505981 | 79.20% | +0.014011 |
| 0.08 | 0.529552 | 77.72% | -0.009561 |
| 0.32 | 0.678649 | 61.88% | -0.158658 |

Rate 0.02 minimized mean validation loss. Its stream gains were +0.01369,+0.01405,+0.01693 and +0.01137 nats. Mean gain was 0.01401, below 0.02. The direction, accuracy and parameter-change components passed. Larger rates 0.08 and 0.32 increased mean validation loss relative to the source-trained frozen model.

The development gain at rate 0.02 was 0.02487 nats, but it did not reach the same size on fresh validation streams. This preserves the distinction between development promise and validation headroom. No outcome-driven grid extension, threshold relaxation or policy test followed.

## Interpretation

The practical next direction is common source initialization, corpus-specific rate selection and controlled replay. This screen supports useful classification and modest online learning in that setting. It does not establish stronger provenance acquisition, a benefit from tags over an anonymous learner, or which stabilization component caused the gain. Those comparisons remain unexecuted because the gate failed. The earlier independent cold-start failures remain unchanged.

To support a broader policy claim, a future separately frozen study would need enough incremental learning headroom over the pretrained endpoint, followed by random, public-filter, entropy, variance, risk-based, exact-likelihood, full-tag and no-update comparisons on fresh groups. The current held-out model outcomes remain available for such a properly specified continuation. There is no claim of successful policy transfer from this development screen.

## Reproduction and checks

All 120 trajectories reproduced byte for byte. All archived prediction-loss means were recomputed. The existing suite passed 338 tests with one CUDA availability skip. No GPU execution was used.

~~~sh
uv run --locked python scripts/download_p3m_data.py
uv run --locked --with h5py==3.15.1 python -c 'import sys,json,torch; from pathlib import Path; sys.path.insert(0,"scripts"); from run_p3m_stability import run; torch.set_num_threads(1); torch.use_deterministic_algorithms(True); Path("/tmp/p3m-screen.json").write_text(json.dumps(run(),indent=2)+"\n")'
cmp experiments/p3m/stability.json /tmp/p3m-screen.json
~~~

The archived protocol, amendment, selected IDs and screen_freeze.json record the exact design. Inventory regeneration can use audit_p3m_inventory.audit() in a temporary output, preserving the archived inventory. Raw public datasets stay outside Git.
