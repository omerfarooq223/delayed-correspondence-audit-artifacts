"""Verify a focused paper release without training or modifying archived outcomes."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []
    for row in json.loads((ROOT/'provenance/freeze_path_audit.json').read_text()):
        if row['status'] == 'external_dataset_excluded':
            continue
        assert row['status'] in ('current_match','archived_match','alternate_path_match'), row
        path = ROOT/(row['path'] if row['status']=='current_match' else row['snapshot'])
        assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'], row
    checks.append('original frozen source bytes and disclosed external-data exclusions')
    tex=(ROOT/'paper/nice2027_revised_after_review.tex').read_text()
    labels=re.findall(r'\\label\{([^}]+)\}',tex)
    refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',tex)
    assert len(labels)==len(set(labels)) and set(refs)<=set(labels)
    citations={k for value in re.findall(r'\\cite\{([^}]+)\}',tex) for k in value.split(',')}
    assert citations==set(re.findall(r'\\bibitem\{([^}]+)\}',tex))
    assert not re.search(r'\\(?:input|includegraphics)\b',tex)
    checks.append('self-contained TeX; all 21 references and internal labels resolved')
    with tempfile.TemporaryDirectory(prefix='correspondence-verify-') as temporary:
        scratch=Path(temporary)
        for directory in ('experiments','outputs','docs','scripts'):
            shutil.copytree(ROOT/directory,scratch/directory)
        for script in ('scripts/verify_p3d_claims.py','experiments/p3q/verify_results.py','experiments/p3r/verify_results.py'):
            subprocess.run([sys.executable,script],cwd=scratch,check=True)
    checks.append('historical and post-review metrics independently recomputed in scratch space')
    # Check current manuscript budget/delay/resource table cells directly against archives.
    budget=json.loads((ROOT/'experiments/p3o/evaluation.json').read_text())['tables']['tuned']
    pure=json.loads((ROOT/'experiments/p3q/evaluation.json').read_text())['comparisons']['tuned']['cells']['pure']
    expected=[('Frozen source-trained','frozen'),('Complete targets, public resolution','full'),
              ('Exact / zero (selected)','exact_0'),('Exact / one random mixed pair','exact_1'),
              ('Exact / two random mixed pairs','exact_2'),('Exact / one entropy-ranked pair','exact_entropy'),
              ('Exact / one variance-ranked pair','exact_variance'),('GeneralUPM / one random mixed pair','upm_1')]
    for label,arm in expected:
        row=budget[arm]
        assert f"{label} & {row['mean_loss']:.5f}".replace('0.','.') in tex
        assert re.search(re.escape(label)+r'\s*&[^&]+&\s*'+str(row['queries'])+r'\s*\\\\',tex)
    assert f"Pure pairs only (post-review) & {pure['mean_loss']:.5f}".replace('0.','.') in tex
    delay=json.loads((ROOT/'experiments/p3r/delay_results.json').read_text())['summaries']
    for lag,row in delay.items():
        expected=f"{lag} & {row['updates_per_replay']} & {row['cells']['exact_0']['mean_loss']:.5f} & {row['cells']['full']['mean_loss']:.5f}".replace('0.','.')
        assert expected in tex, expected
    checks.append('current manuscript budget and delay table values match recorded outcomes')
    for p in ROOT.rglob('*'):
        if not p.is_file() or '.git' in p.parts or '.venv' in p.parts or '__pycache__' in p.parts:continue
        if p.suffix in ('.h5','.pt','.pth','.ckpt','.pem','.key'):raise AssertionError(f'Unexpected raw data, checkpoint or key: {p}')
        if p.name in ('auto_daily_pusher.sh','push_in_23_commits.sh','setup_daily_schedule.sh'):raise AssertionError(f'Scheduler included: {p}')
    checks.append('no raw recordings, checkpoints, credential-key files or push schedulers')
    print(json.dumps({'all_passed':True,'checks':checks},indent=2))


if __name__=='__main__':
    main()
