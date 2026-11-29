# P3-1a inventory amendment — before model outcomes

P3-1 stopped exactly as specified: two authorized pilot speakers contain fewer
than 64 class-0/1 recordings. Preserve `initial_stop.json`, original protocol,
implementation freeze and `archive/pilot_v1.py`. No P3 model was evaluated and no
prediction, update, task gate or policy outcome was available at this point.
Authorized counts are speaker 2:103, 3:58, 6:53, 7:86. Tuning speakers 0 and 1
have 95 and 85. Reserved IDs 8,9,10,11 are known only from metadata.

P3-1a changes **only the minimum data inventory from 64 to 48**. Three complete
windows permit one paid online update before a scored future window; this is the
smallest executable feasibility study under the unchanged 16-example batch and
one-window feedback lag. The scientific task/policy thresholds, classes, partitions,
learning rates, features and methods do not change. No additional examples, repeated
epochs, label balancing, speaker substitution or reserved data are authorized.

This is an explicit pre-model feasibility amendment after a failed inventory screen,
not a pass of P3-1 or retrospective selection on prediction outcomes. It reduces
precision substantially: speakers 3 and 6 have only 16 primary scored predictions
per seed. Any result must expose that denominator and cannot establish a reliable
full-paper claim. A separate validation protocol would be essential. If the amended
task gate fails, stop again without running C or changing the task. No further
amendment to rescue outcomes is permitted in P3.
