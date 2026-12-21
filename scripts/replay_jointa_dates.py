"""Retrospective-only daily replay. Never writes prospective or production data."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from src.common import digest
from src.shadow import jointa,workflow

STUDY=ROOT/'artifacts/jointa_shadow/20261118T084407480481Z'
PANEL=ROOT/'artifacts/champion_challenger/20261118T030000Z/research_panel.pkl'


def initialize(folder):
    workflow.verify(STUDY);folder.mkdir(parents=True,exist_ok=False)
    protected={str(p.relative_to(ROOT)):digest(p) for base in ['artifacts','reports','submissions','configs','src']
        for p in (ROOT/base).rglob('*') if p.is_file() and folder not in p.parents and '__pycache__' not in p.parts}
    for name in ['README.md','uv.lock','sample_submission.csv','pyproject.toml']:protected[name]=digest(ROOT/name)
    workflow.write(folder/'protected.json',protected)
    workflow.write(folder/'replay_protocol.json',dict(dates=['2026-11-16','2026-11-17','2026-11-18'],valid_prospective=False,
        inference='17 exact archive;16/18 strictly prior-source-date reconstruction, unknown historical download vintages',production_changed=False))


def before_date(stocks,glob,date):
    t=pd.Timestamp(date)
    # No target-day bars or same-day global field can enter this reconstruction.
    return {s:x.loc[x.date<t].copy() for s,x in stocks.items()},glob.loc[glob.date<t].copy()


def fingerprint(frame,names):
    cols=['date','stock_id','y','realized_return','label_available_date']+names
    h=hashlib.sha256(json.dumps(cols).encode());h.update(pd.util.hash_pandas_object(frame[cols],index=False).to_numpy().tobytes())
    return h.hexdigest()


def metric(frame):
    if len(frame)!=50 or frame.realized_return.isna().any():return None
    up=frame.prediction.eq(1);r=frame.realized_return
    return dict(score=float(((2*frame.prediction-1)*r).mean()),accuracy=float(frame.prediction.eq(r.gt(0)).mean()),
        up=int(up.sum()),down=int((~up).sum()),all_down=bool(not up.any()),
        up_precision=float(r.loc[up].gt(0).mean()) if up.any() else None,
        up_mean_return=float(r.loc[up].mean()) if up.any() else None)


def comparison_report(folder):
    report=ROOT/'reports/jointa_replay'/folder.name;frame=pd.read_csv(report/'daily_comparison.csv');records=[]
    for date,group in frame.groupby('date'):
        j=group.loc[group.model.eq('frozen_jointA')].iloc[0]
        base_name='pinned_champion' if group.model.eq('pinned_champion').any() else 'original_refit_control'
        b=group.loc[group.model.eq(base_name)].iloc[0]
        records.append(dict(date=date,comparison_model=base_name,jointa_up=int(j.up),jointa_down=int(j.down),
            jointa_score=j.score,jointa_accuracy=j.accuracy,comparison_up=int(b.up),comparison_down=int(b.down),
            comparison_score=b.score,comparison_accuracy=b.accuracy,
            paired_score_difference=j.score-b.score if pd.notna(j.score) and pd.notna(b.score) else np.nan,
            status=j.status,feature_mode=j.feature_mode))
    paired=pd.DataFrame(records);workflow.csv(report/'paired_comparison.csv',paired)
    lines=['# 11/16–11/18 retrospective prediction comparison','',
        '**Not prospective results. 11/18 outcomes are pending; no score was invented.**','',
        '| Date | JointA Up/Down | JointA score | JointA accuracy | Reference | Ref Up/Down | Ref score | Paired delta |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |']
    def number(v):return 'pending' if pd.isna(v) else f'{v:.8f}'
    for _,r in paired.iterrows():
        accuracy='pending' if pd.isna(r.jointa_accuracy) else f'{r.jointa_accuracy:.2%}'
        lines.append(f'| {r.date} | {r.jointa_up}/{r.jointa_down} | {number(r.jointa_score)} | {accuracy} | {r.comparison_model} | {r.comparison_up}/{r.comparison_down} | {number(r.comparison_score)} | {number(r.paired_score_difference)} |')
    lines += ['', '11/16 reference is a legal original-EN refit, not the future-trained pinned champion. 11/17 uses actual saved inference features. 11/16 and 11/18 are reconstructed prior-source-date proxies, with unknown original publication/download vintages; conclusions are conditional on those assumptions.', '',
        'Training cutoff and latest inference source date are different. Frozen JointA may choose zero stock weight or fallback; consult each day metadata.json. No rule, threshold or model was changed based on these results.', '',
        'Do not compare model means from available_days_summary.csv without matching dates: the pinned champion has no legal 11/16 row. Only per-date paired comparisons above have matching coverage.', '',
        'Compatibility finding: recent-only reconstruction enumerates an extra numeric cross__breadth candidate (907 vs frozen 906), while every required frozen feature exists. This replay explicitly selects the frozen 906 columns and ignores the extra candidate. The old live shadow adapter was not changed; its strict candidate-enumeration gate may reject such data and needs a separately versioned compatibility fix before that live path is used. Production model/pipeline and the frozen recipe remain intact.']
    with (report/'COMPARISON.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(paired.to_string(index=False),flush=True)


def run(folder,reuse=None):
    if (folder/'STARTED.json').exists():raise FileExistsError('Replay ID already used')
    recipe,seal=workflow.verify(STUDY);jointa.w.ds.verify(folder)
    workflow.write(folder/'STARTED.json',dict(config_hash=seal['config_hash'],created_at=workflow.now().isoformat(),valid_prospective=False,
        script_sha256=digest(__file__),dates=['2026-11-16','2026-11-17','2026-11-18']))
    shutil.copy2(__file__,folder/'runtime_source.py')
    source_reference=json.load(open(ROOT/'artifacts/return_weighted/20261118T081447049429Z/data_reference.json'))
    if digest(PANEL)!=source_reference['sha256']:raise ValueError('Frozen historical panel changed')
    data=pd.read_pickle(PANEL);names=recipe['feature_schema'];ids=recipe['stock_ids']
    cfg=copy.deepcopy(recipe['base_config']);cfg['artifacts']=str(folder/'raw_reconstruction');cfg.pop('_snapshot_id',None);cfg.pop('_skip_scan',None);cfg.pop('_as_of',None)
    from src.data.versioned import load_versioned
    if reuse:
        source=ROOT/'artifacts/jointa_replay'/reuse
        previous=json.load(open(source/'raw_reconstruction_audit.json'))
        cache=source/'raw_reconstruction/versioned_cache'/f"{previous['fingerprint']}.pkl"
        protected=json.load(open(folder/'protected.json'))
        if digest(cache)!=protected[str(cache.relative_to(ROOT))]:raise ValueError('Cached raw selection changed')
        stocks,glob,audit=pd.read_pickle(cache)
        workflow.write(folder/'raw_cache_reused.json',dict(source=str(cache.relative_to(ROOT)),sha256=digest(cache)))
    else:stocks,glob,audit,info=load_versioned(cfg)
    workflow.write(folder/'raw_reconstruction_audit.json',audit)
    champion=joblib.load(STUDY/'champion/model.joblib')
    report=ROOT/'reports/jointa_replay'/folder.name;report.mkdir(parents=True,exist_ok=False)
    fitted={};rows=[];all_predictions=[];metadata=[]
    for date in ['2026-11-16','2026-11-17','2026-11-18']:
        print('START',date,flush=True);day=folder/date;day.mkdir()
        training,inner,val,_=jointa.w.cc.splits(data,date,cfg,ids)
        key=hashlib.sha256('|'.join(fingerprint(f,names) for f in [training,inner,val]).encode()).hexdigest()
        reusable=(ROOT/'artifacts/jointa_replay'/reuse/date/'bundle.joblib') if reuse else None
        if reusable is not None and reusable.exists():
            protected=json.load(open(folder/'protected.json'))
            if digest(reusable)!=protected[str(reusable.relative_to(ROOT))]:raise ValueError('Previously fitted replay model changed')
            old_panel=json.load(open(reusable.parent.parent/'protected.json'))
            if digest(PANEL)!=old_panel[str(PANEL.relative_to(ROOT))]:raise ValueError('Training panel differs from reused fit')
            bundle=joblib.load(reusable)
            if bundle['recipe_hash']!=seal['config_hash'] or pd.Timestamp(bundle['training_cutoff'])!=pd.Timestamp(date):raise ValueError('Reused model recipe/cutoff mismatch')
            if pd.Timestamp(bundle['max_training_label_available'])!=training.label_available_date.max() or pd.Timestamp(bundle['training_end'])!=training.date.max():raise ValueError('Reused eligible labels differ')
            if int(bundle['pre']['numeric']['scale'].n_samples_seen_)!=len(training):raise ValueError('Reused training row count differs')
            reused=str(reusable.relative_to(ROOT));fitted[key]=(bundle,date)
            print('Reusing verified fitted replay model',reused,flush=True)
        elif key in fitted:
            original_bundle,origin=fitted[key];bundle=copy.copy(original_bundle);bundle['training_cutoff']=str(pd.Timestamp(date));reused=origin
            print('Identical eligible train/inner rows; reusing fitted estimators from',origin,flush=True)
        else:
            local=copy.deepcopy(cfg);local['_top50']=ids
            bundle=jointa.fit(data,date,local,names);fitted[key]=(bundle,date);reused=None
        bundle.update(version=f'jointa_replay_{folder.name}_{date}',replay_only=True,valid_prospective=False,recipe_hash=seal['config_hash'])
        with (day/'bundle.joblib').open('xb') as f:joblib.dump(bundle,f)
        if date=='2026-11-17':
            source=STUDY/'champion/reference_features.csv';target=pd.read_csv(source,dtype={'stock_id':str},parse_dates=['date'])
            provenance=dict(mode='exact archived pre-deadline inference rows',file=str(source.relative_to(ROOT)),sha256=digest(source),
                original_input_snapshot_id='533ad8192148544161eb0ebfadb5e9ba5cf1d54abbd4462809aeb99c9a6db6e0',publication_vintage_verified=True)
        else:
            xs,xg=before_date(stocks,glob,date)
            local=copy.deepcopy(cfg);local.update(_observed_replay=True,_build_recent_only=True)
            from src.features.pipeline import build,columns
            matrix=build(xs,xg,local,date)
            missing=set(names)-set(matrix.columns)
            if missing:raise ValueError('Missing frozen features: '+str(sorted(missing)))
            extra=sorted(set(columns(matrix,'F'))-set(names))
            target=matrix.loc[matrix.date.eq(pd.Timestamp(date))].set_index('stock_id').loc[ids].reset_index()
            provenance=dict(mode='reconstructed prior-date latest-feature proxy; not a saved historical input snapshot',raw_snapshot_id=audit['snapshot_id'],
                strict_source_date_before=date,publication_vintage_verified=False,
                ignored_extra_candidate_features=extra,feature_alignment='exact frozen ordered schema; no new numeric candidate is used',
                caveat='Only source dates are bounded; original pre-deadline downloads and revision vintages unavailable')
            del matrix,xs,xg
        target=target.set_index('stock_id').loc[ids].reset_index();workflow.check_ids(target,ids,binary=None)
        for c in target:
            if c.endswith('__source_date') and pd.to_datetime(target[c]).dropna().gt(pd.Timestamp(date)).any():raise ValueError('Future feature source')
        if np.isinf(target[names].to_numpy(float)).any():raise ValueError('Infinite inference value')
        score,components=jointa.predict(bundle,target)
        original_score=components['original_refit']
        signals=[('frozen_jointA',score),('original_refit_control',original_score)]
        if pd.Timestamp(champion['trained_for'])<=pd.Timestamp(date) and pd.Timestamp(champion['label_cutoff'])<=pd.Timestamp(date):
            signals.append(('pinned_champion',champion['models']['elastic'].predict(target[names+['stock_id']])))
        # Actual returns are selected independently AFTER model/decision fitting.
        actual=[]
        for s in ids:
            observed=stocks[s].loc[stocks[s].date.eq(pd.Timestamp(date))]
            if len(observed)==1 and np.isfinite(observed.iloc[0].realized_return):
                x=observed.iloc[0];actual.append(dict(stock_id=s,adjusted_open=float(x['etl:adj_open']),adjusted_close=float(x['etl:adj_close']),realized_return=float(x.realized_return)))
        actual=pd.DataFrame(actual,columns=['stock_id','adjusted_open','adjusted_close','realized_return'])
        status='AVAILABLE_RETROSPECTIVE_OUTCOMES' if len(actual)==50 else 'PENDING_ACTUAL_OHLC'
        workflow.csv(day/'actuals.csv',actual)
        for name,raw in signals:
            prediction=pd.DataFrame(dict(date=date,stock_id=ids,model=name,raw_score=raw,threshold=0.,prediction=(raw>0).astype(int)))
            prediction=prediction.merge(actual,on='stock_id',how='left',validate='one_to_one')
            values=metric(prediction)
            rows.append(dict(date=date,model=name,status=status,score=values['score'] if values else None,accuracy=values['accuracy'] if values else None,
                up=int(prediction.prediction.sum()),down=int(prediction.prediction.eq(0).sum()),all_down=bool(prediction.prediction.eq(0).all()),
                up_precision=values['up_precision'] if values else None,up_mean_return=values['up_mean_return'] if values else None,
                feature_mode=provenance['mode'],publication_vintage_verified=provenance['publication_vintage_verified']))
            all_predictions.append(prediction);workflow.csv(day/f'{name}_predictions.csv',prediction)
        keep=['date','stock_id']+names+[c for c in target if c.endswith('__source_date')]
        workflow.csv(day/'inference_features.csv',target[list(dict.fromkeys(keep))])
        from src.features.freshness import summarize_freshness
        workflow.csv(day/'freshness.csv',summarize_freshness(target))
        workflow.csv(day/'components.csv',pd.DataFrame(dict(stock_id=ids,**components)))
        record=dict(date=date,recipe_hash=seal['config_hash'],model_version=bundle['version'],choice=bundle['choice'],
            training_start=bundle['training_start'],training_end=bundle['training_end'],training_cutoff=bundle['training_cutoff'],max_training_label_available=bundle['max_training_label_available'],
            training_data_fingerprint=key,reused_identical_fit_from=reused,inference=provenance,
            source_dates=sorted({str(v) for c in target if c.endswith('__source_date') for v in target[c].dropna().unique()}),
            actuals_status=status,created_at=workflow.now().isoformat(),valid_prospective=False,production_changed=False)
        workflow.write(day/'metadata.json',record);metadata.append(record)
        print('FINISHED',date,'JointA Up',int((score>0).sum()),'fallback',bundle['choice']['fallback'],'actuals',status,flush=True)
    comparison=pd.DataFrame(rows);pred=pd.concat(all_predictions,ignore_index=True)
    comparison.to_csv(report/'daily_comparison.csv',index=False);pred.to_csv(report/'stock_predictions.csv',index=False)
    workflow.write(report/'metadata.json',metadata)
    # Available outcomes only; pending dates are kept explicit in the daily table.
    summary=comparison.loc[comparison.score.notna()].groupby('model').agg(evaluated_days=('score','size'),mean_score=('score','mean'),mean_accuracy=('accuracy','mean'),all_down_days=('all_down','sum')).reset_index()
    summary.to_csv(report/'available_days_summary.csv',index=False)
    workflow.write(report/'verification.json',dict(protected_files=jointa.w.ds.verify(folder),valid_prospective=False,production_changed=False,
        prospective_ledger_modified=False,recipe_hash=seal['config_hash'],days=3,pending_actuals=comparison.loc[comparison.status.eq('PENDING_ACTUAL_OHLC'),'date'].unique().tolist()))
    lines=['# JointA retrospective replay: 2026-11-16 to 2026-11-18','',
        '**Post-hoc diagnostics only; not prospective evidence. Production and prospective ledgers unchanged.**','',
        '| Date | Model | Score | Accuracy | Up | Down | Actuals |','| --- | --- | --- | --- | --- | --- | --- |']
    for _,r in comparison.iterrows():
        score='pending' if pd.isna(r.score) else f'{r.score:.8f}';accuracy='pending' if pd.isna(r.accuracy) else f'{r.accuracy:.2%}'
        lines.append(f'| {r.date} | {r.model} | {score} | {accuracy} | {r.up} | {r.down} | {r.status} |')
    lines += ['', '11/17 uses the exact archived inference rows. 11/16 and 11/18 reconstruct prior-source-date features from current raw files; actual publication/download times and vintages cannot be recovered. Comparisons are conditional on this assumption, not proof of historical PIT.', '',
        'The pinned champion trained_for 11/17 is not used on 11/16. That day only the original EN recipe refit at cutoff 11/16 is a legal comparison. 11/18 lacks current actual OHLC, so no score/accuracy is invented.', '',
        'Models use the same frozen JointA recipe with labels passing each date cutoff. Identical train/inner rows may reuse identical deterministic fitted estimators; hashes and real max-label dates are saved. No target-day label enters fitting. Three days (only two observed) cannot establish model superiority.', '',
        'Daily raw scores, binary predictions, current-source actuals, choices, source dates, feature values and model bundles are under the matching artifacts/jointa_replay directory.']
    with (report/'REPORT.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    comparison_report(folder)
    print(comparison.to_string(index=False),flush=True);print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay',required=True);p.add_argument('--reuse-replay');p.add_argument('--compare-only',action='store_true');a=p.parse_args()
    if Path(a.replay).name!=a.replay or a.replay in ['.','..']:raise ValueError('Invalid replay ID')
    if a.reuse_replay and (Path(a.reuse_replay).name!=a.reuse_replay or a.reuse_replay in ['.','..']):raise ValueError('Invalid reuse ID')
    folder=ROOT/'artifacts/jointa_replay'/a.replay
    if a.compare_only:comparison_report(folder)
    else:
        if not folder.exists():initialize(folder)
        run(folder,a.reuse_replay)
