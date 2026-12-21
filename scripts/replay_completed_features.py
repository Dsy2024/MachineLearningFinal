"""Counterfactual feature completion, fixed saved models, no target-day data."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from src.common import digest
from src.data.versions import field_states
from src.data.pipeline import clean_stock
from src.features.pipeline import build
from src.features.freshness import summarize_freshness
from src.shadow import jointa,selector_runtime

ORIGINAL=ROOT/'artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-20'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,default=str)


def prior_rows(frame,date):
    x=frame.copy();x['date']=pd.to_datetime(x.date)
    return x.loc[x.date<pd.Timestamp(date)].copy()


def completed_day(path,date,completion_date,kind,rules):
    # Rows on prediction date or later are discarded BEFORE numeric validation,
    # library construction, model input, outcome evaluation or fitting.
    raw=pd.read_csv(path)
    eligible=prior_rows(raw,date)
    row=eligible.loc[eligible.date.eq(pd.Timestamp(completion_date))].copy()
    if len(row)!=1:raise ValueError('Expected exactly one completion-date row: '+str(path))
    values,states,_=field_states(row,kind,rules)
    return row,values,dict(file=str(path),sha256=digest(path),
        retained_date=completion_date,discarded_target_or_future_rows=int(len(raw)-len(eligible)))


def overlay(stocks,glob,release,date,completion_date,cfg):
    xs={s:prior_rows(x,date) for s,x in stocks.items()};xg=prior_rows(glob,date)
    receipts,changes=[],[]
    rules=cfg.get('version_store',{}).get('field_rules',{})
    for stock,x in xs.items():
        file=release/'market'/f'{stock}.csv'
        row,values,receipt=completed_day(file,date,completion_date,'market',rules)
        receipt['stock_id']=stock;receipts.append(receipt)
        mask=x.date.eq(pd.Timestamp(completion_date))
        if mask.sum()!=1:raise ValueError('Archived completion date missing: '+stock)
        for col in values:
            if col=='y':continue  # No labels are replaced or used for fitting.
            new=values[col].iloc[0]
            if pd.isna(new):continue
            if col not in x:x[col]=np.nan
            old=x.loc[mask,col].iloc[0]
            if pd.isna(old) or not np.isclose(float(old),float(new),rtol=1e-12,atol=1e-12):
                changes.append(dict(stock_id=stock,column=col,date=completion_date,old_value=old,new_value=new))
            x.loc[mask,col]=new
        xs[stock]=clean_stock(x)
    row,values,receipt=completed_day(release/'global/global_data.csv',date,completion_date,'global',rules)
    receipts.append(receipt)
    mask=xg.date.eq(pd.Timestamp(completion_date))
    if mask.sum()!=1:raise ValueError('Archived global completion date missing')
    for col in values:
        if col=='y':continue
        new=values[col].iloc[0]
        if pd.isna(new):continue
        if col not in xg:xg[col]=np.nan
        old=xg.loc[mask,col].iloc[0]
        if pd.isna(old) or not np.isclose(float(old),float(new),rtol=1e-12,atol=1e-12):
            changes.append(dict(stock_id='GLOBAL',column=col,date=completion_date,old_value=old,new_value=new))
        xg.loc[mask,col]=new
    return xs,xg,receipts,changes


def make_features(stocks,glob,date,cfg,ids,names):
    for x in list(stocks.values())+[glob]:
        if pd.to_datetime(x.date).ge(pd.Timestamp(date)).any():raise ValueError('Target-day/future raw input')
    local=copy.deepcopy(cfg);local.update(_observed_replay=True,_build_recent_only=True)
    matrix=build(stocks,glob,local,date)
    missing=set(names)-set(matrix)
    if missing:raise ValueError('Missing frozen required features: '+repr(missing))
    target=matrix.loc[matrix.date.eq(pd.Timestamp(date))].set_index('stock_id').loc[ids].reset_index()
    for c in target:
        if c.endswith('__source_date') and pd.to_datetime(target[c]).dropna().ge(pd.Timestamp(date)).any():
            raise ValueError('Target-day/future feature source')
    if np.isinf(target[names].to_numpy(float)).any():raise ValueError('Infinite feature input')
    keep=['date','stock_id']+names+[c for c in target if c.endswith('__source_date')]
    return target[keep]


def run(release,experiment):
    date='2026-11-20';completion_date='2026-11-19'
    output=ROOT/'artifacts/feature_completion_replay'/experiment
    output.mkdir(parents=True,exist_ok=False)
    protected={str(p.relative_to(ROOT)):digest(p)
        for base in ['artifacts','reports','src','scripts','configs','submissions']
        for p in (ROOT/base).rglob('*') if p.is_file() and output not in p.parents and '__pycache__' not in p.parts}
    for name in ['sample_submission.csv','SUBMISSION.md']:protected[name]=digest(ROOT/name)
    write(output/'protected.json',protected)
    saved=ORIGINAL/'sealed';commit=json.loads((saved/'COMMIT.json').read_text())
    for name,sha in commit['files'].items():
        if digest(saved/name)!=sha:raise ValueError('Original sealed file changed: '+name)
    cfg=json.loads((ROOT/'artifacts/jointa_shadow/20261118T_new_v2/recipe.json').read_text())['base_config']
    audit=json.loads((saved/'input_snapshot.json').read_text())
    cache=ORIGINAL/'private_data/versioned_cache'/f"{audit['fingerprint']}.pkl"
    stocks,glob,_=pd.read_pickle(cache)
    old=pd.read_csv(saved/'features.csv',dtype={'stock_id':str},parse_dates=['date'])
    ids=old.stock_id.tolist();strict=joblib.load(saved/'jointa_bundle.joblib')
    soft=joblib.load(saved/'soft_blend_bundle.joblib');names=strict['features']
    if soft['features']!=names:raise ValueError('Different saved feature schemas')
    print('Rebuilding archived baseline using only dates before 11/20',flush=True)
    before={s:prior_rows(x,date) for s,x in stocks.items()};bg=prior_rows(glob,date)
    baseline=make_features(before,bg,date,cfg,ids,names)
    np.testing.assert_allclose(baseline[names],old[names],rtol=1e-12,atol=1e-8,equal_nan=True)
    print('Overlaying only completed 11/19 fields; excluding all 11/20 rows',flush=True)
    after,ag,receipts,changes=overlay(stocks,glob,release,date,completion_date,cfg)
    new=make_features(after,ag,date,cfg,ids,names)
    new.to_csv(output/'completed_features.csv',index=False)
    summarize_freshness(new).to_csv(output/'completed_freshness.csv',index=False)
    pd.DataFrame(changes).to_csv(output/'raw_field_changes.csv',index=False)
    changed=[]
    for c in names:
        mask=~np.isclose(baseline[c].to_numpy(float),new[c].to_numpy(float),rtol=1e-12,atol=1e-10,equal_nan=True)
        for i in np.flatnonzero(mask):changed.append(dict(stock_id=ids[i],feature=c,old_value=old[c].iloc[i],new_value=new[c].iloc[i]))
    pd.DataFrame(changed).to_csv(output/'feature_changes.csv',index=False)
    results=[];summary=[];active=[]
    for model,bundle,predict in [('jointa',strict,lambda b,x:jointa.predict(b,x)[0]),('soft_blend',soft,selector_runtime.predict)]:
        archived=pd.read_csv(saved/(model+'_predictions.csv'),dtype={'stock_id':str}).set_index('stock_id').loc[ids]
        old_signal=predict(bundle,old);baseline_signal=predict(bundle,baseline);new_signal=predict(bundle,new)
        np.testing.assert_allclose(old_signal,archived.score,rtol=0,atol=1e-12)
        np.testing.assert_allclose(baseline_signal,old_signal,rtol=0,atol=1e-12)
        pred=(new_signal>0).astype(int)
        frame=pd.DataFrame(dict(stock_id=ids,model=model,old_raw_score=archived.score.to_numpy(),new_raw_score=new_signal,
            old_prediction=archived.prediction.to_numpy(),new_prediction=pred,threshold=0.))
        frame['same_direction']=frame.old_prediction.eq(frame.new_prediction)
        frame['raw_delta']=frame.new_raw_score-frame.old_raw_score;results.append(frame)
        summary.append(dict(model=model,original_up=int(archived.prediction.sum()),completed_up=int(pred.sum()),
            matched=int(frame.same_direction.sum()),different=int((~frame.same_direction).sum()),
            max_raw_delta=float(abs(new_signal-old_signal).max()),baseline_rebuild_max_raw_error=float(abs(baseline_signal-old_signal).max())))
        for label,data in [('old',old),('completed',new)]:
            pd.DataFrame({'id':ids,date:(predict(bundle,data)>0).astype(int)}).to_csv(output/(model+'_'+label+'_submission.csv'),index=False,encoding='utf-8-sig')
        original=bundle['models']['original'];transformed=bundle['pre'].get_feature_names_out()
        old_x=np.asarray(bundle['pre'].transform(old[names+['stock_id']]))
        new_x=np.asarray(bundle['pre'].transform(new[names+['stock_id']]))
        for index in np.flatnonzero(original.coef_):
            active.append(dict(model=model,feature=str(transformed[index]),coefficient=float(original.coef_[index]),
                max_transformed_change=float(abs(new_x[:,index]-old_x[:,index]).max()),
                max_return_contribution_change=float(abs((new_x[:,index]-old_x[:,index])*original.coef_[index]).max())))
    pd.concat(results,ignore_index=True).to_csv(output/'prediction_comparison.csv',index=False)
    pd.DataFrame(active).to_csv(output/'active_feature_audit.csv',index=False)
    metadata=dict(prediction_date=date,completion_date=completion_date,release=str(release),
        original_saved=str(saved.relative_to(ROOT)),original_raw_cache_sha256=digest(cache),
        retrospective_counterfactual=True,valid_prospective=False,refitted=False,ground_truth_evaluated=False,
        rule='Only 11/19 confirmed valid fields replace original archived raw fields; all raw rows >=11/20 excluded before feature engineering; no model or scaler fitting',
        raw_field_changes=len(changes),feature_value_changes=len(changed),changed_features=sorted({x['feature'] for x in changed}),
        discarded_target_or_future_rows=sum(x['discarded_target_or_future_rows'] for x in receipts),results=summary,
        max_raw_source_date=str(max([x.date.max() for x in after.values()]+[ag.date.max()])),
        caveat='Completed 11/19 values were obtained in a later release; this is a counterfactual sensitivity check, not evidence that the completed values were known at original prediction time',
        script_sha256=digest(__file__))
    write(output/'input_receipts.json',receipts)
    for r in receipts:
        if digest(Path(r['file']))!=r['sha256']:raise ValueError('Source changed during replay')
    changed_files=[p for p,sha in protected.items() if not (ROOT/p).exists() or digest(ROOT/p)!=sha]
    if changed_files:raise ValueError('Preexisting file changed: '+repr(changed_files))
    metadata['protected_files_unchanged']=len(protected)
    write(output/'summary.json',metadata)
    report=ROOT/'reports/feature_completion_replay'/experiment;report.mkdir(parents=True,exist_ok=False)
    lines=['# 補齊11/19特徵後，固定模型重播11/20','',
        '固定原本模型、scaler、encoding、schema及fallback／融合選擇，不重新fit。使用原input snapshot的raw cache為底，只覆蓋新版資料中11/19的有效欄位。11/20及之後的所有market/global rows均排除，不用11/20 ground truth評分。','',
        '| Model | 原Up/Down | 補齊後Up/Down | 一致 | 最大raw差異 |','| --- | --- | --- | --- | --- |']
    for r in summary:lines.append(f"| {r['model']} | {r['original_up']}/{50-r['original_up']} | {r['completed_up']}/{50-r['completed_up']} | {r['matched']}/50 | {r['max_raw_delta']:.12g} |")
    lines+=['',f"原始欄位變更{len(changes)}筆；feature值變更{len(changed)}筆。詳見artifacts/feature_completion_replay/{experiment}/中的feature_changes.csv、active_feature_audit.csv、prediction_comparison.csv與summary.json。",'',metadata['caveat']]
    with (report/'REPORT.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps(metadata,ensure_ascii=False,indent=2));print(report/'REPORT.md',flush=True)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',type=Path,required=True);p.add_argument('--experiment',required=True);v=p.parse_args()
    if Path(v.experiment).name!=v.experiment or v.experiment in ['.','..']:raise ValueError('Invalid experiment ID')
    run(v.release.resolve(),v.experiment)
