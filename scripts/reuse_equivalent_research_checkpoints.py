"""Explicit, audited checkpoint copy after a proven numerically equivalent refactor.

Never use after an estimator, feature, data, hyperparameter or scoring change.
Original checkpoints remain immutable. Requires the old code hash and a reason;
only requested stage's completed inner fits are copied, never outer estimates.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from threadpoolctl import threadpool_limits
from src.common import digest,json_write
from src.statistical_research.core import Data,load_config
from src.statistical_research.models import candidates


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old-code-file',required=True);p.add_argument('--stage',required=True,choices=['D','E','F']);p.add_argument('--reason',required=True);p.add_argument('--config',default='configs/statistical_research.json');a=p.parse_args()
 old=Path(a.old_code_file).read_text().strip();source=Path(__file__).resolve().parents[1]/'src/statistical_research';new=hashlib.sha256(''.join(digest(source/f) for f in ['core.py','features.py','models.py','validation.py']).encode()).hexdigest()
 with threadpool_limits(limits=4):d=Data(load_config(a.config))
 plans=[s for s in candidates(d.cfg) if s['stage']==a.stage or (a.stage=='D' and s['stage']=='baseline')];cp=d.work/'checkpoints';records=[]
 for i,fold in enumerate(d.cfg['outer_folds']):
  for k,(cut,val) in enumerate(d.inner_splits(fold['start'])):
   for original in plans:
    spec=dict(original,_cutoff=str(cut))
    for params in original['grid']:
     identity=dict(stage=a.stage,fold=i,inner=k,cutoff=str(cut),spec=spec,params=params,code=old,snapshot=d.snapshot)
     x=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();identity['code']=new;y=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
     if not (cp/(x+'.json')).exists():continue
     r=json.loads((cp/(x+'.json')).read_text())
     if r.get('status')!='ok':continue
     for ext in ['.json','.npz']:
      before=cp/(x+ext);after=cp/(y+ext)
      if before.exists():
       if after.exists():assert digest(after)==digest(before)
       else:shutil.copyfile(before,after)
     records.append(dict(old=x,new=y))
 out=d.root/f'checkpoint_equivalence_reuse_{a.stage}_{old[:8]}_{new[:8]}.json'
 if not out.exists():json_write(out,dict(old_code=old,new_code=new,count=len(records),records=records,reason=a.reason))
 print(len(records),'unchanged inner fits reused')

if __name__=='__main__':main()
