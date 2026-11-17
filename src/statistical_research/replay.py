"""Read-only replay of frozen fitted shadows; no refit, model choice or labels."""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.common import ROOT,digest,json_write
from src.statistical_research.core import Data,load_config,protected_files,verify_protected
from src.statistical_research.models import View,returns_probability


def run(data):
    records=[]
    for file in sorted(data.root.glob('shadow*/*/*/metadata.json')):
        md=json.loads(file.read_text());folder=file.parent;source=Path(md['original_features_file'])
        if not source.exists():source=ROOT/'artifacts/predictions'/md['date']/source.parent.name/'features.csv'
        assert digest(source)==md['feature_sha256']
        f=pd.read_csv(source,dtype={'stock_id':str});saved=pd.read_csv(folder/'shadow_predictions.csv',dtype={'stock_id':str},float_precision='round_trip')
        v=View(f[data.names].to_numpy(np.float32),f.stock_id.to_numpy(),pd.to_datetime(f.date).to_numpy());model_hashes=pd.read_csv(folder/'prediction_distribution.csv').set_index('model').model_sha256
        for name in md['families']:
            native=folder/(name+'.joblib');assert digest(native)==model_hashes[name];model=joblib.load(native)
            a=model.predict(data,v);b=model.predict(data,v);np.testing.assert_array_equal(a,b)
            ref=saved.loc[saved.model.eq(name)];assert ref.stock_id.tolist()==v.stock.tolist()
            np.testing.assert_allclose(a,ref.signal.to_numpy(),atol=1e-12,rtol=0.)
            directions=(a>(.5 if returns_probability(model) else 0.)).astype(int);np.testing.assert_array_equal(directions,ref.prediction)
            records.append(dict(model=name,cohort=md.get('cohort','primary'),snapshot_id=md['snapshot_id'],rows=len(a),max_signal_error=float(np.max(np.abs(a-ref.signal.to_numpy()))),repeat_predict_bitwise_equal=True))
    out=dict(status='passed',models=len(records),rows=sum(r['rows'] for r in records),records=records,note='Frozen native artifacts replayed only; no refit and no labels. CSV comparisons use 1e-12 tolerance; repeated native calls are bitwise equal.')
    json_write(data.root/'shadow_replay_verification.json',out);return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/statistical_research.json');a=p.parse_args();cfg=load_config(a.config);before=protected_files()
    with threadpool_limits(limits=cfg['n_jobs']):result=run(Data(cfg))
    verify_protected(before);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
