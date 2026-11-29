"""Fixed-rate, finite-horizon post-review delay sensitivity and CPU profiling."""
import argparse
import copy
import hashlib
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from run_p3q_pure_pairs import base
from run_p3m_stability import load, pretrain, SEEDS
from run_p3f_snn import stream
from contextsurvival_snn.evaluation.provenance_queries import resolve_pair_targets

ROOT=Path('experiments/p3r')
proposals=base.proposals
memory_loss=base.memory_loss

def delayed_trajectory(initial, data, arm, rate, delay):
    x, y, messages, priority = data
    model = copy.deepcopy(initial)
    initial_parameters = {k: v.detach().clone() for k, v in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=rate, weight_decay=0.0001)
    losses, labels, purchases, memory = [], [], [], []
    provider_calls = []
    for t, features in enumerate(x):
        with torch.no_grad():
            losses.extend(
                F.binary_cross_entropy_with_logits(
                    model(features), y[t].flatten(), reduction="none"
                ).tolist()
            )
            labels.extend(y[t].flatten().tolist())
        if arm == "frozen" or t < delay or t == len(x) - 1:
            continue
        j = t - delay
        proposed = proposals(model, x[j], messages[j], priority[j], arm)

        def query(index, window=j):
            provider_calls.append((window, index))
            return y[window, index]

        targets, paid = resolve_pair_targets(messages[j], proposed, query, cancel_redundant=True)
        assert all(messages[j, i, 0] != messages[j, i, 1] for i in paid)
        expected = (
            len(paid)
            if arm == "full"
            else (int(arm[-1]) if arm in ("exact_0", "exact_1", "exact_2", "upm_1") else 1)
        )
        assert len(paid) <= expected and (arm == "full" or paid == proposed)
        memory.append(
            {"features": x[j], "messages": messages[j], "proposed": proposed, "targets": targets}
        )
        memory = memory[-4:]
        objective = memory_loss(model, memory, arm)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        purchases.append(paid)
    scored = np.asarray(losses[32:])
    assert len(scored) and np.isfinite(scored).all()
    changes = {
        k: float((v.detach() - initial_parameters[k]).norm()) for k, v in model.named_parameters()
    }
    if arm != "frozen":
        assert changes["inputs"] > 1e-6 and changes["recurrent"] > 1e-6
    assert len(provider_calls) == sum(map(len, purchases))
    return {
        "arm": arm,
        "rate": rate,
        "loss": float(scored.mean()),
        "accuracy": float((scored < np.log(2)).mean()),
        "losses": scored.tolist(),
        "targets": labels[32:],
        "purchases": purchases,
        "query_count": len(provider_calls),
        "updates": len(purchases),
        "parameter_change": changes,
    }


def save(name,data):
    (ROOT/name).write_text(json.dumps(data,indent=2)+'\n')


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen=json.loads((ROOT/'freeze.json').read_text())
    for path,value in frozen['sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==value
    inventory=json.loads(Path('experiments/p3m/inventory.json').read_text())
    source_x,source_y=load(inventory['source'])
    groups={g:load(spec) for g,spec in inventory['groups']['heldout'].items()}
    rows=[]
    for seed in SEEDS:
        initial,_=pretrain(source_x,source_y,seed)
        torch.save(initial.state_dict(),ROOT/f'source_{seed}.pt')
        for group,(x,y) in groups.items():
            data=stream(x,y,seed)
            for delay in (0,1,2,4,8):
                for arm in ('frozen','exact_0','full'):
                    row=delayed_trajectory(initial,data,arm,.02,delay)
                    rows.append({'group':group,'seed':seed,'delay':delay,**row})
        print('delay seed complete',seed,flush=True)
    summaries={}
    for delay in (0,1,2,4,8):
        subset=[r for r in rows if r['delay']==delay]
        cells={a:base.cell(subset,a,.02) for a in ('frozen','exact_0','full')}
        summaries[str(delay)]={'cells':cells,
            'gain':base.describe(np.subtract(cells['frozen']['losses'],cells['exact_0']['losses'])),
            'excess':base.describe(np.subtract(cells['exact_0']['losses'],cells['full']['losses'])),
            'updates_per_replay':next(r['updates'] for r in subset if r['arm']=='exact_0')}
    save('delay_results.json',{'rows':rows,'summaries':summaries,'torch':torch.__version__,'platform':platform.platform()})
    # Isolated processes exclude source fitting from the replay-worker memory peak.
    for seed in SEEDS:
        for arm in ('frozen','pure','exact_0','full'):
            subprocess.run([sys.executable,__file__,'worker','--seed',str(seed),'--arm',arm],check=True)
    workers=[json.loads(p.read_text()) for p in sorted(ROOT.glob('resource_*.json'))]
    save('resources.json',{'workers':workers,'summary':{
        arm:{'median_replay_ms':statistics.median(t for r in workers if r['arm']==arm for t in r['replay_ms']),
             'median_update_ms':statistics.median(t for r in workers if r['arm']==arm for t in r['update_ms']) if arm!='frozen' else None,
             'median_worker_peak_mib':statistics.median(r['worker_peak_mib'] for r in workers if r['arm']==arm),
             'forwards_per_replay':next(r['forward_counts'][0] for r in workers if r['arm']==arm),
             'backwards_per_replay':next(r['backward_counts'][0] for r in workers if r['arm']==arm)}
        for arm in ('frozen','pure','exact_0','full')},
        'memory_scope':'Isolated process high-water RSS including import, model, one cohort and warm-up; excludes source fitting; not tensor-only memory or a paired incremental allocation.',
        'timing_scope':'One warm-up plus three measured replays in each of three seed-specific isolated processes per arm; same first consumed cohort; one CPU thread; no accelerator.',
        'hardware':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip() if sys.platform=='darwin' else platform.processor(),
        'torch':torch.__version__})


def worker(seed,arm):
    global memory_loss
    from run_p3f_snn import Model
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inventory=json.loads(Path('experiments/p3m/inventory.json').read_text())
    x,y=load(inventory['groups']['heldout']['0'])
    data=stream(x,y,seed)
    model=Model(seed+300000)
    model.load_state_dict(torch.load(ROOT/f'source_{seed}.pt',map_location='cpu',weights_only=True))
    counters={'forward':0,'backward':0,'updates':[],'started':0}
    def hook(module,args,output):
        counters['forward']+=1
    model.register_forward_hook(hook)
    original=memory_loss
    def timed_loss(*args):
        counters['started']=time.perf_counter()
        counters['backward']+=1
        return original(*args)
    memory_loss=timed_loss
    step=torch.optim.SGD.step
    def timed_step(optimizer,*args,**kwargs):
        value=step(optimizer,*args,**kwargs)
        counters['updates'].append(1000*(time.perf_counter()-counters['started']))
        return value
    torch.optim.SGD.step=timed_step
    replay_ms=[]; update_ms=[]; forwards=[]; backwards=[]
    for repeat in range(4):
        counters.update(forward=0,backward=0,updates=[],started=0)
        started=time.perf_counter()
        result=delayed_trajectory(model,data,arm,.02,1)
        elapsed=1000*(time.perf_counter()-started)
        if repeat:
            replay_ms.append(elapsed);update_ms.extend(counters['updates'])
            forwards.append(counters['forward']);backwards.append(counters['backward'])
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib=peak/(1024**2) if sys.platform=='darwin' else peak/1024
    save(f'resource_{arm}_{seed}.json',{'arm':arm,'seed':seed,'replay_ms':replay_ms,'update_ms':update_ms,
         'forward_counts':forwards,'backward_counts':backwards,'worker_peak_mib':peak_mib,
         'queries_per_replay':result['query_count'],'loss':result['loss']})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['run','worker'])
    parser.add_argument('--seed',type=int)
    parser.add_argument('--arm')
    args=parser.parse_args()
    run() if args.mode=='run' else worker(args.seed,args.arm)
