"""Evaluate sealed prospective predictions only. Never regenerates predictions."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import digest
from src.shadow import workflow as f
from src.validation.metrics import bootstrap


def outcomes(root,date,confirmation):
    folder=root/'outcomes'/date
    if (folder/'receipt.json').exists():
        receipt=json.loads((folder/'receipt.json').read_text())
        if digest(folder/'actuals.csv')!=receipt['actuals_sha256']:raise ValueError('Saved outcomes changed')
        return pd.read_csv(folder/'actuals.csv',dtype={'stock_id':str})
    if not confirmation:return None
    close=pd.Timestamp(date,tz=f.TZ)+pd.Timedelta(hours=13,minutes=30)
    if f.now()<close:return None
    recipe,_=f.verify(root);cfg=copy.deepcopy(recipe['base_config']);cfg['artifacts']=str(root/'live/data')
    for key in ['_snapshot_id','_skip_scan','_as_of','_inference_only']:cfg.pop(key,None)
    from src.data.versioned import load_versioned
    from src.data.versions import VersionStore
    stocks,_,audit,info=load_versioned(cfg)
    if set(info['Top50@Y'])!=set(recipe['stock_ids']):raise ValueError('Outcome universe mismatch')
    store=VersionStore(cfg)
    try:versions={r['version']:r for r in store.records(audit['as_of'])}
    finally:store.db.close()
    rows=[]
    for stock in recipe['stock_ids']:
        one=stocks[stock].loc[stocks[stock].date.eq(pd.Timestamp(date))]
        if len(one)!=1:return None
        row=one.iloc[0];o=row['etl:adj_open'];c=row['etl:adj_close']
        if not np.isfinite([o,c,row.realized_return]).all() or o<=0 or c<=0:return None
        provenance=pd.read_pickle(audit['selection_provenance'][stock])
        source=provenance.loc[provenance.date.eq(pd.Timestamp(date)),'etl:adj_close']
        if len(source)!=1 or source.isna().any():return None
        version=versions[source.iloc[0]]
        # A close first observed pre-close may be provisional; require a later vintage.
        if pd.Timestamp(version['first_seen'])<close:return None
        rows.append(dict(date=date,stock_id=stock,adjusted_open=float(o),adjusted_close=float(c),realized_return=float(c/o-1),
                         close_source_version=version['version'],close_source_sha256=version['sha'],close_first_seen=version['first_seen']))
    frame=pd.DataFrame(rows);f.check_ids(frame,recipe['stock_ids'],binary=None)
    folder.mkdir(parents=True,exist_ok=False);f.csv(folder/'actuals.csv',frame)
    f.write(folder/'receipt.json',dict(date=date,observed_at=f.now().isoformat(),source_snapshot_id=audit['snapshot_id'],source_as_of=audit['as_of'],
        official_confirmation=confirmation,market_close=close.isoformat(),actuals_sha256=digest(folder/'actuals.csv'),
        note='Provider official status is operator-attested; raw object vintages and first_seen are locally auditable'))
    return frame


def metrics(pred,actual):
    joined=pred.merge(actual[['stock_id','realized_return']],on='stock_id',validate='one_to_one')
    if len(joined)!=50 or joined.realized_return.isna().any():raise ValueError('Incomplete prospective returns')
    p=joined.prediction.to_numpy();r=joined.realized_return.to_numpy();up=p==1
    return dict(score=float(((2*p-1)*r).mean()),accuracy=float((p==(r>0)).mean()),up=int(up.sum()),all_down=bool(not up.any()),all_up=bool(up.all()),
                up_precision=float((r[up]>0).mean()) if up.any() else None,up_mean_return=float(r[up].mean()) if up.any() else None)


def recommendation(scored,due_count,recipe):
    cfg=recipe['prospective'];n=len(scored)
    result=dict(recommendation='CONTINUE_SHADOW_EVALUATION',paired_sessions=n,min_sessions=cfg['min_sessions'],
        complete_schedule=cfg['complete_schedule'],missing_or_pending_due=max(0,due_count-n),ci_low=None,ci_high=None,
        uncertainty='No prospective evidence yet' if not n else 'Small samples and dependent days require caution',automatic_promotion=False)
    if not n:return result
    d=scored.paired_score_difference.to_numpy();mean=float(d.mean());result['paired_mean']=mean
    result['champion_mean_score']=float(scored.champion_score.mean());result['jointa_mean_score']=float(scored.jointa_score.mean())
    result['champion_all_down_ratio']=float(scored.champion_all_down.mean());result['jointa_all_down_ratio']=float(scored.jointa_all_down.mean())
    if n>=5:result['ci_low'],result['ci_high']=[float(x) for x in bootstrap(d,cfg['bootstrap_samples'],cfg['seed'],block=cfg['block'])]
    result['largest_absolute_day_share']=float(np.max(abs(d))/np.sum(abs(d))) if np.sum(abs(d)) else 0.
    result['worst_leave_one_out_mean']=float(np.min((d.sum()-d)/(n-1))) if n>1 else None
    regimes=[]
    for name in ['positive_EN_market','nonpositive_EN_market']:
        values=scored.loc[scored.regime.eq(name),'paired_score_difference']
        regimes.append(dict(regime=name,n=len(values),mean_delta=float(values.mean()) if len(values) else None))
    result['regimes']=regimes
    if n<cfg['min_sessions']:return result
    if mean<=0 or result['jointa_all_down_ratio']>=result['champion_all_down_ratio']:
        result['recommendation']='KEEP_CHAMPION';return result
    regime_ok=all(r['n']>=cfg['min_regime_sessions'] and r['mean_delta']>=0 for r in regimes)
    enough=cfg['complete_schedule'] and due_count==n and result['ci_low'] is not None and result['ci_low']>0
    stable=result['largest_absolute_day_share']<=.25 and result['worst_leave_one_out_mean']>0 and regime_ok
    if enough and stable:result['recommendation']='PROMOTION_RECOMMENDED'
    return result


def evaluate(root,confirmation=None):
    recipe,seal=f.verify(root);p=recipe['prospective'];registrations={path.stem:json.loads(path.read_text()) for path in (root/'registrations').glob('*.json')}
    planned=sorted(set(p['calendar_dates'])|{d for d,v in registrations.items() if v['in_observation_window']})[:p['max_sessions']]
    dates=sorted(set(planned)|set(registrations));rows=[]
    for date in dates:
        row=dict(date=date,in_cohort=date in planned,deadline=f.deadline(date).isoformat(),status=None,regime=None,
                 champion_score=None,jointa_score=None,paired_score_difference=None)
        path=root/'sessions'/date/'COMMIT.json'
        if not path.exists():
            row['status']='SCHEDULED' if f.now()<f.deadline(date) else ('MISSING_PROSPECTIVE_PREDICTION' if row['in_cohort'] else 'MISSING_PRELAUNCH_OR_OUTSIDE_COHORT')
            rows.append(row);continue
        try:
            meta=f.verify_session(root,date)
            if pd.Timestamp(meta['created_at'])<pd.Timestamp(recipe['created_at']):raise ValueError('Prediction predates recipe registration')
            actual=outcomes(root,date,confirmation)
            if actual is None:row['status']='PENDING_OFFICIAL_OUTCOMES';rows.append(row);continue
            row['regime']=meta['regime']
            for model,label in [('production','champion'),('shadow','jointa')]:
                prediction=pd.read_csv(root/'sessions'/date/model/'predictions.csv',dtype={'stock_id':str})
                result=metrics(prediction,actual)
                row.update({label+'_'+k:v for k,v in result.items()})
            row['paired_score_difference']=row['jointa_score']-row['champion_score'];row['status']='SCORED' if row['in_cohort'] else 'SCORED_OUTSIDE_COHORT'
        except (ValueError,AssertionError,FileNotFoundError) as error:
            row['status']='INVALID_SAVED_RECORD';row['error']=str(error)
        rows.append(row)
    columns=['date','in_cohort','deadline','status','regime','champion_score','jointa_score','paired_score_difference']
    frame=pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    eligible=frame.status.eq('SCORED')&frame.in_cohort
    frame['cumulative_champion_score']=np.nan;frame['cumulative_jointa_score']=np.nan;frame['cumulative_paired_score_difference']=np.nan
    for source,target in [('champion_score','cumulative_champion_score'),('jointa_score','cumulative_jointa_score'),('paired_score_difference','cumulative_paired_score_difference')]:
        frame.loc[eligible,target]=frame.loc[eligible,source].astype(float).cumsum()
    due=sum(f.now()>=f.deadline(d) for d in planned)
    result=recommendation(frame.loc[eligible],due,recipe)
    result.update(config_hash=seal['config_hash'],created_at=f.now().isoformat(),scheduled_sessions=len(planned),
        status_counts={str(k):int(v) for k,v in frame.status.value_counts().items()},historical_rows_used=0,
        missing_sessions=frame.loc[frame.status.str.startswith('MISSING'), 'date'].tolist(),
        schedule_warning=None if p['complete_schedule'] else 'No complete Phase 2 calendar supplied; missing unregistered sessions cannot be inferred, and promotion recommendation is blocked')
    folder=root/'evaluations'/f.stamp();folder.mkdir(parents=True,exist_ok=False)
    f.csv(folder/'daily_comparison.csv',frame);f.write(folder/'summary.json',result)
    text='# Prospective shadow evaluation\n\n'+f"Recommendation: **{result['recommendation']}**. Paired scored sessions: **{result['paired_sessions']}**. Historical backtest rows used: **0**.\n\n"
    text+='Missing/pending dates are shown in daily_comparison.csv; they are never counted as correct predictions or assigned zero returns.\n\n'
    text+=f"Locked observation window: {p['start']} to {p['end']}; minimum {p['min_sessions']} paired sessions.\n\n"
    text+=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    with (folder/'REPORT.md').open('x') as out:out.write(text)
    return folder,result
