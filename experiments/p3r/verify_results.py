"""Audit post-review delay and resource outputs against original replay controls."""
import json, math, statistics
from pathlib import Path
root=Path('experiments/p3r')
x=json.loads((root/'delay_results.json').read_text())
q=json.loads(Path('experiments/p3q/evaluation.json').read_text())
old={(r['arm'],r['group'],r['seed']):r for r in q['rows']}
assert len(x['rows'])==360
matches=0
for r in x['rows']:
 assert len(r['losses'])==128 and all(math.isfinite(v) for v in r['losses'])
 assert abs(statistics.mean(r['losses'])-r['loss'])<1e-15
 assert r['updates']==(0 if r['arm']=='frozen' else 9-r['delay'])
 if r['delay']==1:
  archived=old[r['arm'],r['group'],r['seed']]
  for k in ('losses','loss','parameter_change','query_count'):assert r[k]==archived[k]
  matches+=1
for delay,v in x['summaries'].items():
 vals=[a-b for a,b in zip(v['cells']['frozen']['losses'],v['cells']['exact_0']['losses'])]
 assert abs(statistics.mean(vals)-v['gain']['mean'])<1e-15
 assert v['cells']['exact_0']['queries']==0
r=json.loads((root/'resources.json').read_text())
assert len(r['workers'])==12
for worker in r['workers']:
 a=worker['arm'];expected=old[a,'0',worker['seed']]
 assert worker['loss']==expected['loss']
 assert len(worker['replay_ms'])==3 and all(v>0 for v in worker['replay_ms'])
 assert worker['forward_counts']==[10 if a=='frozen' else 18]*3
 assert worker['backward_counts']==[0 if a=='frozen' else 8]*3
 assert worker['worker_peak_mib']>0
summary={'all_passed':True,'delay_trajectories':360,'exact_delay_one_control_matches':matches,
 'isolated_resource_workers':12,'measured_resource_replays':36,'hardware':r['hardware'],
 'protocol_commit':'75e02f6','new_independent_cohorts':False,'delay_and_update_count_separated':False}
(root/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
