import json,joblib,numpy as np,pandas as pd
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from threadpoolctl import threadpool_limits
from src.common import ROOT,json_write,digest
from src.models.registry import training_rows
from scripts.diagnose_phase2 import find_training_cache
with threadpool_limits(limits=2):
 pointer=json.loads((ROOT/'artifacts/models/current.json').read_text());bundle=joblib.load(pointer['file']);source,_=find_training_cache(bundle)
 frame=pd.read_pickle(source);date=pd.Timestamp(bundle['trained_for']);tr=training_rows(frame.loc[frame.date<date],date,bundle['config']);del frame
 pipe=bundle['models']['elastic'];model=pipe['model'];z=pipe['pre'].transform(tr[bundle['features']+['stock_id']]);y=tr.realized_return.to_numpy();rho=model.l1_ratio
 alpha_max=float(np.max(np.abs(z.T@(y-y.mean())))/len(y)/rho)
 result=dict(model_version=bundle['version'],model_sha256=digest(Path(pointer['file'])),training_rows=len(tr),training_end=str(tr.date.max()),label_cutoff=str(date),alpha=float(model.alpha),l1_ratio=float(rho),alpha_max=alpha_max,alpha_ratio=float(model.alpha/alpha_max),nonzero=int(np.count_nonzero(model.coef_)),transformed_features=z.shape[1],intercept=float(model.intercept_),target_std=float(y.std()),training_cache_sha256=digest(source))
 json_write(ROOT/'reports/statistical_research/phase3_v1/current_elastic_regularization_diagnostic.json',result);print(json.dumps(result,indent=2))
