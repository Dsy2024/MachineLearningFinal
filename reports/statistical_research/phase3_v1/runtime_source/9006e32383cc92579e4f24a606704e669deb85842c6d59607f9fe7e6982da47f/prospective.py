"""Research-only frozen-input shadow predictions; never scans or writes production."""
import json
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.common import ROOT,digest,json_write
from src.statistical_research.models import candidates,fit,Preparation,View,view,returns_probability
from src.statistical_research.validation import score_output

# Declared by model family, never selected by exposed outer-fold rankings.
SHADOW_FAMILIES=['ridge_finance','elastic_finance_l1_0.6_ratio_0.1','logistic_return_raw','market_arx','two_stage_panel_partial']


def inventory(data):
    records=[]
    for p in sorted((ROOT/'artifacts/predictions').glob('*/*/metadata.json')):
        d=json.loads(p.read_text());asof=d.get('input_as_of')
        if not asof:continue
        t=pd.Timestamp(asof).tz_convert('Asia/Taipei');hour=t.hour+t.minute/60
        period='early' if hour<5 else ('post_us' if 6<=hour<8 else ('final_preopen' if 8<=hour<9 else 'other'))
        records.append(dict(date=d.get('prediction_date'),as_of=t.isoformat(),period=period,snapshot_id=d.get('input_snapshot_id'),feature_file=str(p.parent/'features.csv'),feature_sha256=digest(p.parent/'features.csv'),metadata_file=str(p)))
    frame=pd.DataFrame(records);frame.to_csv(data.root/'actual_snapshot_inventory.csv',index=False)
    audit=[]
    for _,r in frame.iterrows():
        ff=Path(r.feature_file);f=pd.read_csv(ff,nrows=1)
        for index in ['^GSPC','^IXIC','^VIX']:
            col=f'global__{index}__ret_1';source=col+'__source_date'
            if col not in f:continue
            source_date=f[source].iloc[0] if source in f else None
            # Conditional audit, not an assertion about undocumented provider dates.
            assumed_close=(pd.Timestamp(str(source_date)+' 16:00').tz_localize('America/New_York').tz_convert('Asia/Taipei') if pd.notna(source_date) else pd.NaT)
            before=bool(pd.Timestamp(r.as_of)<assumed_close) if pd.notna(assumed_close) else None
            audit.append(dict(snapshot_id=r.snapshot_id,as_of=r.as_of,index=index,provider_date=source_date,ret_1=f[col].iloc[0],assumed_us_close=assumed_close,
                before_assumed_session_close=before,provider_date_semantics='UNVERIFIED: US trading date vs Taipei date vs live quote',deployment_eligible=False))
    pd.DataFrame(audit).to_csv(data.root/'provider_date_audit.csv',index=False)
    policy=dict(frozen_shadow_families=SHADOW_FAMILIES,selection='Three chronological inner windows, mean official score; no outer ranking used',
        future_start='Next trading date AFTER this protocol is actually recorded, excluding 2026-11-17',
        snapshots=['early actual acquisition','post-US update actual acquisition','08:30 actual acquisition before 09:00 Asia/Taipei'],
        missing_pair='Do not impute, interpolate or reconstruct missing snapshot versions; paired comparison requires both actual inputs',
        date_pairing='Same official 50 stocks, same released labels, one daily score per model/snapshot, evaluate paired date differences',
        evaluation='Freeze protocol first. One predeclared analysis after at least 120 complete paired future trading dates; 10-day moving-block bootstrap, 10000 replicates; BY correction across candidates against both controls.',
        deployment_requirements=['Verified provider timestamp semantics and publication availability','No quality-gate failures and stable replay hashes','Paired excess-score lower bound > 0 against Always-Down AND frozen Current ElasticNet, BY q<0.05','Positive mean excess in both nonoverlapping 60-date halves; report every day and failed snapshots','Manual deployment review; never auto-change production'],
        status='No future paired outcomes yet. Existing same-day shadows are retrospective pipeline checks, not fresh test evidence.')
    p=data.root/'prospective_protocol.json'
    if not p.exists():json_write(p,policy)
    else:
        if json.loads(p.read_text())!=policy:raise ValueError('Frozen prospective protocol differs; use a new version')
    receipt=data.root/'prospective_protocol_receipt.json'
    if not receipt.exists():
        now=datetime.now(ZoneInfo('Asia/Taipei'))
        control=json.loads((ROOT/'artifacts/models/current.json').read_text())
        json_write(receipt,dict(recorded_at=now.isoformat(),not_before_date=str((now+timedelta(days=1)).date()),
            protocol_sha256=digest(p),control_model=control,
            note='Actual receipt creation time, not retrodated to earlier file creation. Only later real paired snapshots are future evidence.'))
    elif json.loads(receipt.read_text())['protocol_sha256']!=digest(p):raise ValueError('Prospective protocol hash changed')
    return frame


def run(data,families=None,cohort='primary'):
    from src.statistical_research.safety import check_cutoff
    check_cutoff(data,data.cfg['shadow_date'])
    families=SHADOW_FAMILIES if families is None else list(families)
    frame=inventory(data)
    day=pd.Timestamp(data.cfg['shadow_date']);available=frame.loc[frame.date.eq(str(day.date()))].copy()
    available=available.loc[available.as_of.map(lambda t:pd.Timestamp(t)<day.tz_localize('Asia/Taipei')+pd.Timedelta(hours=9))]
    if available.empty:return dict(status='no_actual_preopen_snapshot',predictions=0)
    source=available.sort_values('as_of').iloc[-1];f=pd.read_csv(source.feature_file,dtype={'stock_id':str})
    if len(f)!=50 or set(f.stock_id)!=set(data.top50):raise ValueError('Shadow source must contain official Top50 exactly')
    v=View(f[data.names].to_numpy(np.float32),f.stock_id.to_numpy(),pd.to_datetime(f.date).to_numpy())
    folder='shadow' if cohort=='primary' else 'shadow_exploratory'
    dest=data.root/folder/str(day.date())/source.snapshot_id;dest.mkdir(parents=True,exist_ok=True)
    fit_manifest=dict(snapshot_id=source.snapshot_id,feature_sha256=source.feature_sha256,training_cache_sha256=digest(data.source),
        models_sha256=digest(Path(__file__).parent/'models.py'),selectors_sha256=digest(Path(__file__).parent/'features.py'),families=families)
    guard=dest/'fit_manifest.json'
    if guard.exists() and json.loads(guard.read_text())!=fit_manifest:raise ValueError('Shadow fit source changed: use a new experiment directory; previous models are immutable')
    if not guard.exists():json_write(guard,fit_manifest)
    specmap={s['name']:s for s in candidates(data.cfg)};scores=[];summaries=[];outputs=[]
    for name in families:
        original=specmap[name];trial_scores=[[] for _ in original['grid']]
        for k,(cut,val) in enumerate(data.inner_splits(day)):
            spec=dict(original,_cutoff=str(cut));tr=data.rows(cut,spec.get('window',504),spec.get('top50',False));prep=Preparation(data)
            for t,params in enumerate(spec['grid']):
                key=f'{name}_inner{k}_trial{t}';cp=dest/(key+'.json')
                if cp.exists():record=json.loads(cp.read_text())
                else:
                    model=fit(data,tr,spec,params,prep);signal=model.predict(data,view(data,val));s=score_output(data,val,signal,returns_probability(model))
                    record=dict(model=name,inner=k,trial=t,params=params,score=s,train_end=str(data.meta.date.iloc[tr].max()),validation_start=str(data.meta.date.iloc[val].min()),validation_end=str(data.meta.date.iloc[val].max()))
                    json_write(cp,record)
                scores.append(record);trial_scores[t].append(record['score'])
        best=int(np.argmax([np.mean(a) for a in trial_scores]));params=original['grid'][best];spec=dict(original,_cutoff=str(day));tr=data.rows(day,spec.get('window',504),spec.get('top50',False))
        mp=dest/(name+'.joblib')
        if mp.exists():model=joblib.load(mp)
        else:model=fit(data,tr,spec,params,Preparation(data));joblib.dump(model,mp)
        signal=model.predict(data,v);repeat=model.predict(data,v);np.testing.assert_array_equal(signal,repeat)
        pred=(signal>(.5 if returns_probability(model) else 0.)).astype(int)
        outputs.append(pd.DataFrame(dict(date=day,stock_id=v.stock,model=name,signal=signal,prediction=pred)))
        summaries.append(dict(model=name,params=params,inner_score=float(np.mean(trial_scores[best])),n=50,up=int(pred.sum()),down=int(50-pred.sum()),signal_min=float(signal.min()),signal_max=float(signal.max()),signal_mean=float(signal.mean()),signal_std=float(signal.std(ddof=1)),model_sha256=digest(mp)))
    out=pd.concat(outputs,ignore_index=True);out.to_csv(dest/'shadow_predictions.csv',index=False)
    pd.DataFrame(scores).to_csv(dest/'inner_trials.csv',index=False);pd.DataFrame(summaries).to_csv(dest/'prediction_distribution.csv',index=False)
    md=dict(date=str(day.date()),snapshot_id=source.snapshot_id,input_as_of=source.as_of,feature_sha256=source.feature_sha256,
        original_features_file=str(source.feature_file),historical_feature_cache_sha256=digest(data.source),families=families,cohort=cohort,
        selected_by_inner_only=max(summaries,key=lambda x:x['inner_score'])['model'],deployment_eligible=False,
        warning='Provider-date semantics not verified; these are retrospective same-day shadow checks. No 11/17 labels accessed. No official submission written.',predictions_sha256=digest(dest/'shadow_predictions.csv'))
    json_write(dest/'metadata.json',md)
    return dict(status='saved_research_only',models=len(summaries),predictions=len(out),directory=str(dest),provider_date_unverified=True)


def exploratory(data):
    families=['ridge_statistical','gam_spline']
    policy=dict(families=families,discovery='Chosen AFTER exposed historical diagnostics; no fresh historical-test claim.',
        future_inference='Only future actual snapshots acquired after this cohort receipt; 11/17 shadows are retrospective checks.',
        controls=['always_down','frozen_current_elastic_C'],analysis='One analysis after 120 complete paired future dates; block10, 10000 replicates; require paired CI lower>0 vs both controls and BY q<0.05 across ALL seven primary+exploratory candidates. Both 60-date halves positive; publication semantics verified; manual review.',
        production='Never auto-promote, never write official submission.')
    p=data.root/'prospective_protocol_exploratory.json'
    if not p.exists():json_write(p,policy)
    elif json.loads(p.read_text())!=policy:raise ValueError('Exploratory cohort policy changed; create a new version')
    receipt=data.root/'prospective_protocol_exploratory_receipt.json'
    if not receipt.exists():
        now=datetime.now(ZoneInfo('Asia/Taipei'));json_write(receipt,dict(recorded_at=now.isoformat(),not_before_date=str((now+timedelta(days=1)).date()),protocol_sha256=digest(p)))
    elif json.loads(receipt.read_text())['protocol_sha256']!=digest(p):raise ValueError('Exploratory protocol hash changed')
    return run(data,families=families,cohort='exploratory')
