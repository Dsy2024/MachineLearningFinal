"""Independently recompute scores, compare original coverage, and audit cutoffs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.common import json_write, digest

folder=ROOT/'reports/score_study/backtest'
x=pd.read_csv(folder/'oof_predictions.csv',parse_dates=['date'],dtype={'stock_id':str})
a=pd.read_csv(folder/'model_comparison.csv').set_index('model')
cfg=json.loads((ROOT/'configs/score_study.json').read_text())
raw=[]
for source in cfg['sources']:
    for file in sorted((Path(source)/'market').glob('*.csv')):
        q=pd.read_csv(file, usecols=['date','etl:adj_open','etl:adj_close'],parse_dates=['date'])
        q['stock_id']=file.stem
        raw.append(q)
raw=pd.concat(raw).drop_duplicates(['date','stock_id'],keep='last')
raw['independent_return']=(raw['etl:adj_close']-raw['etl:adj_open'])/raw['etl:adj_open']
check=x.loc[x.model=='ridge'].merge(raw[['date','stock_id','independent_return']],on=['date','stock_id'],validate='one_to_one')
np.testing.assert_allclose(check.realized_return,check.independent_return,atol=1e-14)
manifest=json.loads((ROOT/'artifacts/score_study_inputs/manifest.json').read_text())
for name,sha in manifest['files'].items():
    assert digest(ROOT/'artifacts/score_study_inputs'/name)==sha

original=pd.read_csv(ROOT/'reports/backtest/oof_predictions.csv',parse_dates=['date'],dtype={'stock_id':str})
reference=original.loc[original.model=='ridge',['date','stock_id','y','realized_return']].sort_values(['date','stock_id']).reset_index(drop=True)
for name,z in x.groupby('model'):
    actual=z[['date','stock_id','y','realized_return']].sort_values(['date','stock_id']).reset_index(drop=True)
    pd.testing.assert_frame_equal(reference,actual,check_exact=False,atol=1e-14,rtol=1e-12)
    v=(2*z.pred-1)*z.realized_return
    daily=z.assign(value=v).groupby('date').value.mean()
    assert z.groupby('date').stock_id.nunique().eq(50).all()
    for key,val in dict(score=v.mean(),mean_daily_score=daily.mean(),accuracy=z.pred.eq(z.y).mean(),daily_std=daily.std(ddof=1),positive_day_ratio=daily.gt(0).mean()).items():
        np.testing.assert_allclose(a.loc[name,key],val,atol=1e-14)
folds=pd.read_csv(folder/'fold_results.csv')
for _,row in folds.iterrows():
    assert pd.Timestamp(row.train_end)<pd.Timestamp(row.validation_start)
    start=pd.Timestamp(['2024-01-01','2025-01-01','2026-01-01'][int(row.fold)])
    assert pd.Timestamp(row.train_label_cutoff)<=start
search=json.loads((folder/'search_trials.json').read_text())
for t in search:
    assert pd.Timestamp(t['inner_train_end'])<pd.Timestamp(t['validation_start'])
    assert pd.Timestamp(t['inner_label_cutoff'])<=pd.Timestamp(t['validation_start'])
    assert len(t['trials'])==2
b=pd.read_csv(folder/'return_buckets.csv')
np.testing.assert_allclose(b.groupby('model').score_contribution.sum().sort_index(),a.score.sort_index(),atol=1e-14)
lock=json.loads((ROOT/'reports/score_study/study_lock.json').read_text())
for file,sha in lock['implementation'].items():
    assert digest(ROOT/file)==sha
result=dict(models=len(a),model_folds=len(folds),inner_trials=sum(len(t['trials']) for t in search),
            original_validation_data_and_dates_identical=True,raw_adjusted_ohlc_returns_match=True,input_snapshot_hashes_valid=True,all_official_metrics_independently_recomputed=True,
            all_outer_and_inner_label_cutoffs_valid=True,bucket_contributions_reconcile=True,
            frozen_implementation_hashes_valid=True,independent_historical_final_test=False)
json_write(folder/'independent_verification.json',result)
print(json.dumps(result,indent=2))
