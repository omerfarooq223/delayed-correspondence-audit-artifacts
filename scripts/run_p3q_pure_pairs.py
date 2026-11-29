"""Post-review pure-pair ablation; run calibration, freeze selection, then evaluation."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import run_p3o_budget as base
from run_p3f_snn import stream
from run_p3m_stability import load, pretrain, RATES, SEEDS

ROOT = Path('experiments/p3q')
ARMS = ('pure', 'exact_0', 'full')
original_loss, original_proposals = base.memory_loss, base.proposals


def pure_loss(model, memory):
    logits = model(torch.cat([r['features'] for r in memory])).reshape(len(memory), 8, 2)
    labels = torch.stack([r['messages'] for r in memory])
    mask = labels[:, :, 0] == labels[:, :, 1]
    terms = F.binary_cross_entropy_with_logits(logits, labels, reduction='none').mean(-1)
    # Fixed denominator includes ignored mixed pairs, matching the original objective scale.
    return (terms * mask).mean()


def objective(model, memory, arm):
    return pure_loss(model, memory) if arm == 'pure' else original_loss(model, memory, arm)


def proposals(model, features, messages, priorities, arm):
    return [] if arm == 'pure' else original_proposals(model, features, messages, priorities, arm)


base.memory_loss, base.proposals = objective, proposals


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest():
    paths = ['scripts/run_p3q_pure_pairs.py', 'experiments/p3q/protocol.md',
             'experiments/p3m/inventory.json', 'scripts/run_p3o_budget.py',
             'scripts/run_p3f_snn.py', 'scripts/run_p3m_stability.py',
             'scripts/run_p3n_query_cost.py']
    return {p: sha(p) for p in paths}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def run(phase):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    freeze = json.loads((ROOT/'freeze.json').read_text())
    assert manifest() == freeze['sha256'], 'Frozen inputs changed'
    inventory = json.loads(Path('experiments/p3m/inventory.json').read_text())
    provenance = json.loads(Path('experiments/p3m/data_provenance.json').read_text())
    for name, expected in provenance.items():
        assert sha(f'data/p3m/{name}.h5') == expected['extracted_sha256']
    source_x, source_y = load(inventory['source'])
    which = 'validation' if phase == 'calibration' else 'heldout'
    groups = {g: load(spec) for g, spec in inventory['groups'][which].items()}
    choices = None if phase == 'calibration' else json.loads((ROOT/'selection.json').read_text())
    if choices is not None:
        assert sha(ROOT/'selection.json') == (ROOT/'selection.sha256').read_text().strip()
    rows = []
    started = time.monotonic()
    for seed in SEEDS:
        initial, source_loss = pretrain(source_x, source_y, seed)
        for group, (x, y) in groups.items():
            data = stream(x, y, seed)
            before = time.monotonic()
            row = base.trajectory(initial, data, 'frozen', RATES[0])
            rows.append({'group':group, 'seed':seed, 'seconds':time.monotonic()-before, **row})
            for arm in ARMS:
                rates = RATES if phase == 'calibration' else sorted({choices['common_rate'], choices['selected_rates'][arm]})
                for rate in rates:
                    before = time.monotonic()
                    row = base.trajectory(initial, data, arm, rate)
                    if arm == 'pure':
                        assert row['query_count'] == 0
                    rows.append({'group':group, 'seed':seed, 'seconds':time.monotonic()-before, **row})
            save(ROOT/f'{phase}_partial.json', {'rows':rows})
            print(phase,seed,group,'elapsed_seconds',round(time.monotonic()-started,1),flush=True)
            if time.monotonic()-started > 7200:
                raise RuntimeError('Two-hour per-phase cap exceeded; no partial result is confirmatory')
    result = {'rows':rows, 'seconds':time.monotonic()-started,
              'torch':torch.__version__, 'python':platform.python_version(), 'freeze':freeze}
    if phase == 'calibration':
        selected = {}
        for arm in ARMS:
            candidates=[(base.cell(rows,arm,rate)['mean_loss'],rate) for rate in RATES]
            best=min(v for v,_ in candidates)
            selected[arm]=min(r for v,r in candidates if v <= best+1e-12)
        result['selected_rates']=selected
        result['common_rate']=selected['full']
        save(ROOT/'selection.json', {'selected_rates':selected,'common_rate':selected['full']})
        (ROOT/'selection.sha256').write_text(sha(ROOT/'selection.json')+'\n')
    else:
        result['comparisons']={}
        for mode in ('common','tuned'):
            cells={a:base.cell(rows,a,choices['common_rate'] if mode=='common' else choices['selected_rates'][a]) for a in ARMS}
            cells['frozen']=base.cell(rows,'frozen',RATES[0])
            contrast=base.describe(np.subtract(cells['pure']['losses'],cells['exact_0']['losses']))
            result['comparisons'][mode]={'cells':cells,'pure_minus_exact':contrast,
                'meaningful_increment':bool(contrast['mean']>=0.002 and contrast['interval95'][0]>0 and contrast['positive_groups']>=6)}
    save(ROOT/f'{phase}.json',result)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['calibration','evaluation'])
    run(parser.parse_args().phase)
