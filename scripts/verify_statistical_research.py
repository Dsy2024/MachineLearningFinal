"""Verify actual Phase 3 artifacts and frozen production integrity, without fitting."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.statistical_research.core import load_config,resolve,verify_protected
from src.common import json_write


def main():
 cfg=load_config('configs/statistical_research.json');r=resolve(cfg['reports']);work=resolve(cfg['artifacts']);meta=json.loads((r/'experiment_metadata.json').read_text());verify_protected(meta['production_hashes'])
 required=['REPORT.md','target_statistics.csv','stock_statistics.csv','feature_statistics.csv','feature_ic.csv','rolling_ic.csv','feature_quantile_results.csv','feature_redundancy.csv','pca_analysis.csv','market_model_comparison.csv','stock_model_comparison.csv','regularization_path.csv','weighted_classification_results.csv','model_comparison.csv','fold_results.csv','paired_score_differences.csv','daily_scores.csv','runtime_summary.csv','experiment_metadata.json']
 for name in required:assert (r/name).is_file() and (r/name).stat().st_size>0,name
 results=pd.read_csv(r/'model_comparison.csv');daily=pd.read_csv(r/'daily_scores.csv',parse_dates=['date']);folds=pd.read_csv(r/'fold_results.csv');oof=pd.read_pickle(work/'oof_predictions.pkl')
 assert len(folds)==177 and folds.status.eq('ok').all();assert folds.groupby('model').fold.nunique().eq(3).all()
 assert daily.groupby('model').size().eq(683).all() and daily.n.eq(50).all();assert len(results)==61
 for name,p in oof.groupby('model'):
  score=np.mean((2*p.pred-1)*p.realized_return);reported=float(results.loc[results.model.eq(name),'score'].iloc[0]);np.testing.assert_allclose(score,reported,atol=1e-14,rtol=0)
  assert len(p)==34150 and pd.to_datetime(p.date).max()<=pd.Timestamp('2026-11-16')
  assert p.groupby('date').stock_id.nunique().eq(50).all() and p.pred.isin([0,1]).all()
 trial_count=0
 for stage in ['D','E','F']:
  t=pd.read_csv(r/f'inner_trials_{stage}.csv');trial_count+=len(t);assert t.status.eq('ok').all()
  assert (pd.to_datetime(t.train_end)<pd.to_datetime(t.validation_start)).all()
  assert (pd.to_datetime(t.label_cutoff)<=pd.to_datetime(t.validation_start)).all()
 for _,row in folds.iterrows():
  start=pd.Timestamp(cfg['outer_folds'][int(row.fold)]['start']);assert pd.Timestamp(row.train_end)<start and pd.Timestamp(row.label_cutoff)<=start
 shadows=[]
 for p in r.glob('shadow*/*/*/shadow_predictions.csv'):
  f=pd.read_csv(p);assert f.groupby('model').size().eq(50).all() and f.prediction.isin([0,1]).all();shadows.append(f)
 shadow=pd.concat(shadows);assert len(shadow)==350 and shadow.model.nunique()==7
 assert pd.read_csv(r/'training_availability_audit.csv').unreleased_market_targets.eq(0).all()
 verify_protected(meta['production_hashes'])
 result=dict(status='passed',complete_models_or_policies=61,outer_fits=177,inner_fits=trial_count,scored_days_each=683,stock_rows_each=34150,shadow_models=7,shadow_rows=350,production='unchanged',no_11_17_outcome_used=True)
 json_write(r/'verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
