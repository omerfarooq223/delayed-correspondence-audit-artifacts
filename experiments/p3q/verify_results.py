"""Recompute summaries and compare all replayed historical controls."""
import hashlib
import json
import math
from pathlib import Path
import statistics

root=Path('experiments/p3q')
x=json.loads((root/'evaluation.json').read_text())
c=json.loads((root/'calibration.json').read_text())
old=json.loads(Path('experiments/p3o/evaluation.json').read_text())
index={(r['arm'],r['group'],r['seed'],r['rate']):r for r in old['rows']}
matched=0
for row in x['rows']:
 assert len(row['losses'])==128
 assert math.isclose(statistics.mean(row['losses']),row['loss'],abs_tol=1e-15)
 assert all(math.isfinite(v) for v in row['losses'])
 if row['arm']=='pure':
  assert row['query_count']==0
  assert all(not pair for pair in row['purchases'])
 else:
  archived=index[row['arm'],row['group'],row['seed'],row['rate']]
  for key in ('losses','targets','loss','accuracy','query_count','parameter_change'):
   assert row[key]==archived[key], (row['arm'],row['group'],key)
  matched+=1
means={}
for arm in ('pure','exact_0','full','frozen'):
 means[arm]=[statistics.mean(r['loss'] for r in x['rows'] if r['group']==str(g) and r['arm']==arm) for g in range(8)]
d=[a-b for a,b in zip(means['pure'],means['exact_0'])]
m=statistics.mean(d)
se=statistics.stdev(d)/math.sqrt(8)
interval=[m-2.364624251*se,m+2.364624251*se]
reported=x['comparisons']['common']['pure_minus_exact']
assert abs(m-reported['mean'])<1e-15
assert all(abs(a-b)<1e-15 for a,b in zip(interval,reported['interval95']))
assert x['comparisons']['common']==x['comparisons']['tuned']
result={'all_passed':True,'calibration_trajectories':len(c['rows']),'evaluation_trajectories':len(x['rows']),
 'historical_control_trajectories_matching_exactly':matched,'scored_predictions_per_trajectory':128,
 'pure_queries':0,'mean_pure_minus_exact':m,'interval95':interval,'positive_cohorts':sum(v>0 for v in d),
 'meaningful_increment_pass':x['comparisons']['common']['meaningful_increment'],
 'protocol_commit':'018eca6','selection_commit':'bbfe84d',
 'evaluation_sha256':hashlib.sha256((root/'evaluation.json').read_bytes()).hexdigest()}
(root/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
