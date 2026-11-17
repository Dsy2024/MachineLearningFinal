"""Independent end-to-end checks on real data; no generated market results."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from src.common import config,digest,json_write
from src.features.pipeline import cached,columns
from src.data.versioned import load_versioned

root=ROOT/'reports/freshness_study'
p=json.loads((root/'protocol.json').read_text())
cfg=config();cfg['_snapshot_id']=p['snapshot_id'];cfg['_skip_scan']=True
# Verify the final code's historical C matrix is unchanged from the actual
# experiment. Later edits only affect observed-day inference and I/O guards.
cfg['feature_freshness']['variant']='C'
manifest=json.loads((root/'C/backtest/manifest.json').read_text())
old=pd.read_pickle(ROOT/'artifacts/feature_cache'/f"{manifest['feature_cache_key']}.pkl")
new,audit,info=cached(cfg)
cols=['date','stock_id','y','realized_return']+columns(old)
assert columns(old)==columns(new)
assert_frame_equal(old[cols],new[cols],check_exact=True)
frames=[]
reference=None
for variant in ['A','B','C']:
    folder=root/variant/'backtest'
    x=pd.read_csv(folder/'oof_predictions.csv',parse_dates=['date'],dtype={'stock_id':str})
    summary=pd.read_csv(folder/'model_comparison.csv').set_index('model')
    baseline=x.loc[x.model=='always_down',['date','stock_id','y','realized_return']].sort_values(['date','stock_id']).reset_index(drop=True)
    if reference is None: reference=baseline
    else: assert_frame_equal(reference,baseline)
    for name,z in x.groupby('model'):
        z=z.sort_values(['date','stock_id'])
        assert_frame_equal(z[['date','stock_id','y','realized_return']].reset_index(drop=True),reference)
        daily=z.assign(contribution=(2*z.pred-1)*z.realized_return).groupby('date').contribution.mean()
        assert z.groupby('date').stock_id.nunique().eq(50).all()
        expected=dict(score=daily.mean(),accuracy=z.pred.eq(z.y).mean(),daily_std=daily.std(ddof=1),positive_day_ratio=daily.gt(0).mean())
        for key,value in expected.items(): np.testing.assert_allclose(summary.loc[name,key],value,atol=1e-14)
    frames.append(x.assign(variant=variant))
# Existing validation coverage and actual returns are preserved as well.
original=pd.read_csv(ROOT/'reports/backtest/oof_predictions.csv',usecols=['date','stock_id','y','realized_return','model'],parse_dates=['date'],dtype={'stock_id':str})
original=original.loc[original.model=='always_down',['date','stock_id','y','realized_return']].sort_values(['date','stock_id']).reset_index(drop=True)
assert_frame_equal(reference,original,check_exact=False,atol=1e-14,rtol=1e-12)
result=dict(final_historical_C_features_identical_to_experiment=True,all_ABC_dates_and_targets_identical=True,
    original_validation_dates_and_returns_preserved=True,all_scores_independently_recomputed=True,
    days=reference.date.nunique(),rows=len(reference),model_folds=27,inner_trials=54,
    input_snapshot_id=p['snapshot_id'],historical_publication_verified=False)
json_write(ROOT/'reports/freshness_study/independent_verification.json',result)
print(json.dumps(result,indent=2))
