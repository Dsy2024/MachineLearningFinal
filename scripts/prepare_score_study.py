"""Snapshot tracked inputs without altering live data; run before score-study."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
base = ROOT/'artifacts/score_study_inputs'
cfg = json.loads((ROOT/'configs/default.json').read_text())
files = subprocess.check_output(['git','ls-tree','-r','--name-only',revision,*cfg['sources']], cwd=ROOT, text=True).splitlines()
manifest = {'revision':revision, 'files':{}}
import hashlib
for name in files:
    content = subprocess.check_output(['git','show',f'{revision}:{name}'], cwd=ROOT)
    target = base/name
    if target.exists() and target.read_bytes() != content:
        raise ValueError(f'Existing snapshot differs: {target}; preserve the locked study inputs')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    manifest['files'][name] = hashlib.sha256(content).hexdigest()
(base/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
cfg['models'] += sorted('weighted_'+name for name in cfg['models'] if name.endswith('_classifier') and not name.startswith('weighted_'))
cfg['sources'] = [str(base/s) for s in cfg['sources']]
cfg['info'] = str(base/cfg['info'])
(ROOT/'configs/score_study.json').write_text(json.dumps(cfg,indent=2)+'\n')
print(f'Snapshotted {len(files)} inputs from {revision}')
