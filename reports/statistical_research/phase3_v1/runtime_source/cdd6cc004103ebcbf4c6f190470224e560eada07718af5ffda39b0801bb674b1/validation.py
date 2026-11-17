"""Multiple chronological inner windows; all outer folds are diagnostics only."""
import copy
import hashlib
import json
import time
import traceback
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.common import digest,json_write
from src.statistical_research.core import daily_metrics,summary,mbb_mean
from src.statistical_research.features import training_select
from src.statistical_research.models import Preparation,View,view,fit,candidates,returns_probability


def feature_sets(data):
    records=[]
    for i,fold in enumerate(data.cfg['outer_folds']):
        rows=data.rows(fold['start'],504)
        for profile in ['full','dedup','statistical','pca','finance']:
            idx=training_select(data,rows,profile)
            for j in idx:records.append(dict(fold=i,profile=profile,feature=data.names[j],train_start=data.meta.date.iloc[rows].min(),train_end=data.meta.date.iloc[rows].max(),
                note='Outer train diagnostic only; inner preprocessing independently refits its own selection'))
    frame=pd.DataFrame(records);frame.to_csv(data.root/'feature_set_definitions.csv',index=False)
    return dict(feature_set_rows=len(frame),profiles=frame.groupby(['fold','profile']).size().to_dict().__str__())


def output(data,rows,values,model,fold,probability=False):
    meta=data.meta.iloc[rows]
    pred=(np.asarray(values)>(.5 if probability else 0.)).astype(int)
    return pd.DataFrame(dict(date=meta.date.to_numpy(),stock_id=meta.stock_id.to_numpy(),realized_return=meta.realized_return.to_numpy(),
        y=meta.y.to_numpy(),signal=values,pred=pred,model=model,fold=fold))


def score_output(data,rows,values,prob=False):return float(daily_metrics(output(data,rows,values,'temp',0,prob)).score.mean())


def run(data,stage):
    root=data.root;work=data.work;checkpoint=work/'checkpoints';checkpoint.mkdir(exist_ok=True)
    source=''.join(digest(Path(__file__).parent/p) for p in ['core.py','features.py','models.py','validation.py'])
    code=hashlib.sha256(source.encode()).hexdigest()
    plans=[s for s in candidates(data.cfg) if s['stage']==stage or (stage=='D' and s['stage']=='baseline')]
    json_write(root/f'candidates_{stage}.json',plans)
    trials=[];folds=[];timings=[];predictions=[];regularization=[]
    for fold_id,fold in enumerate(data.cfg['outer_folds']):
        cutoff=pd.Timestamp(fold['start']);test=data.test_rows(fold['start'],fold['end']);inner=data.inner_splits(cutoff)
        prep=Preparation(data)
        trial_scores={s['name']:[[] for _ in s['grid']] for s in plans}
        # Fit all candidate recipes for each chronological split; transforms can
        # be reused within a split and are freed before advancing to a new split.
        for inner_id,(inner_cutoff,val) in enumerate(inner):
            prep.clear()
            for original in plans:
                spec=dict(original,_cutoff=str(inner_cutoff));rows=data.rows(inner_cutoff,spec.get('window',data.cfg['training_days']),spec.get('top50',False))
                assert data.meta.date.iloc[rows].max()<inner_cutoff
                assert data.meta.label_available_date.iloc[rows].max()<=inner_cutoff
                for trial_id,params in enumerate(spec['grid']):
                    identity=dict(stage=stage,fold=fold_id,inner=inner_id,cutoff=str(inner_cutoff),spec=spec,params=params,code=code,snapshot=data.snapshot)
                    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();cache=checkpoint/f'{key}.json'
                    if cache.exists():record=json.loads(cache.read_text())
                    else:
                        started=time.perf_counter();record=dict(model=spec['name'],stage=stage,fold=fold_id,inner=inner_id,trial=trial_id,params=params,
                            train_start=str(data.meta.date.iloc[rows].min()),train_end=str(data.meta.date.iloc[rows].max()),label_cutoff=str(data.meta.label_available_date.iloc[rows].max()),
                            validation_start=str(data.meta.date.iloc[val].min()),validation_end=str(data.meta.date.iloc[val].max()),training_rows=len(rows),training_universe='Top50' if spec.get('top50') else 'Top100')
                        try:
                            with warnings.catch_warnings(record=True) as warns:
                                warnings.simplefilter('always');model=fit(data,rows,spec,params,prep)
                                values=model.predict(data,view(data,val))
                                if not np.isfinite(values).all():raise ValueError('Nonfinite prediction')
                                record.update(status='ok',score=score_output(data,val,values,returns_probability(model)),
                                    prediction_std=float(np.std(values,ddof=1)),details=model.details,warnings=list(dict.fromkeys(str(w.message) for w in warns)))
                            np.savez_compressed(checkpoint/f'{key}.npz',rows=val,signal=values)
                        except Exception as e:record.update(status='failed',score=None,error=repr(e),traceback=traceback.format_exc())
                        record['seconds']=time.perf_counter()-started;json_write(cache,record)
                    trials.append(record)
                    trial_scores[spec['name']][trial_id].append(record['score'] if record['status']=='ok' else np.nan)
                    if record['status']=='failed':print(f"FAILED inner {fold_id}/{inner_id} {spec['name']}: {record['error']}",flush=True)
            print(f'Stage {stage} fold={fold_id} inner={inner_id} completed {len(plans)} recipes',flush=True)
        prep.clear()
        for original in plans:
            scores=trial_scores[original['name']]
            averages=[float(np.mean(v)) if len(v)==data.cfg['inner_windows'] and np.isfinite(v).all() else -np.inf for v in scores]
            if not np.isfinite(averages).any():
                folds.append(dict(model=original['name'],stage=stage,fold=fold_id,status='failed_inner',error='No trial completed all chronological windows'));continue
            best=int(np.argmax(averages));params=original['grid'][best];spec=dict(original,_cutoff=str(cutoff))
            rows=data.rows(cutoff,spec.get('window',data.cfg['training_days']),spec.get('top50',False))
            identity=dict(stage=stage,fold=fold_id,spec=spec,params=params,code=code,snapshot=data.snapshot)
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();cache=checkpoint/f'outer_{key}.json';predfile=checkpoint/f'outer_{key}.pkl'
            if cache.exists() and predfile.exists():record=json.loads(cache.read_text());out=pd.read_pickle(predfile)
            else:
                started=time.perf_counter();record=dict(model=spec['name'],stage=stage,fold=fold_id,params=params,selected_trial=best,inner_score=float(averages[best]),
                    inner_scores=scores[best],train_start=str(data.meta.date.iloc[rows].min()),train_end=str(data.meta.date.iloc[rows].max()),
                    label_cutoff=str(data.meta.label_available_date.iloc[rows].max()),validation_start=str(data.meta.date.iloc[test].min()),validation_end=str(data.meta.date.iloc[test].max()))
                try:
                    with warnings.catch_warnings(record=True) as warns:
                        warnings.simplefilter('always');model=fit(data,rows,spec,params,prep)
                        values=model.predict(data,view(data,test));out=output(data,test,values,spec['name'],fold_id,returns_probability(model))
                        if not np.isfinite(values).all():raise ValueError('Nonfinite outer prediction')
                        daily=daily_metrics(out)
                        train_eval=data.test_complete_between(data.meta.date.iloc[rows].min(),data.meta.date.iloc[rows].max(),cutoff)
                        train_values=model.predict(data,view(data,train_eval));train_score=score_output(data,train_eval,train_values,returns_probability(model))
                        record.update(status='ok',**summary(daily),raw_prediction_std=float(np.std(values,ddof=1)),training_score=train_score,
                            details=model.details,warnings=list(dict.fromkeys(str(w.message) for w in warns)))
                    out.to_pickle(predfile);joblib.dump(model,checkpoint/f'outer_{key}.joblib')
                except Exception as e:record.update(status='failed_outer',error=repr(e),traceback=traceback.format_exc());out=None
                record['seconds']=time.perf_counter()-started;json_write(cache,record)
            folds.append(record)
            if record['status']=='ok':predictions.append(out)
            if spec['kind']=='elastic' and record['status']=='ok':
                det=record['details'];regularization.append(dict(model=spec['name'],fold=fold_id,profile=spec.get('profile'),alpha=det['alpha'],alpha_max=det['alpha_max'],alpha_ratio=det.get('alpha_ratio'),l1_ratio=det['l1_ratio'],
                    target_scaled=spec.get('target_scaled',False),nonzero=det['nonzero'],transformed_features=det['transformed_features'],training_score=record['training_score'],inner_score=record['inner_score'],
                    oos_score=record['score'],prediction_std=record['raw_prediction_std'],all_up_ratio=record['all_up_ratio'],all_down_ratio=record['all_down_ratio'],dual_gap=det['dual_gap'],n_iter=det['n_iter']))
            print(f"Stage {stage} fold={fold_id} {spec['name']} {record['status']} score={record.get('score')}",flush=True)
        pd.DataFrame([{k:v for k,v in r.items() if k not in ['details','traceback']} for r in trials]).to_csv(root/f'inner_trials_{stage}.csv',index=False)
        pd.DataFrame([{k:v for k,v in r.items() if k not in ['details','traceback']} for r in folds]).to_csv(root/f'fold_results_{stage}.csv',index=False)
        if predictions:pd.concat(predictions,ignore_index=True).to_pickle(work/f'predictions_{stage}.pkl')
    if regularization:pd.DataFrame(regularization).to_csv(root/'regularization_path.csv',index=False)
    aggregate(data)
    return dict(candidate_recipes=len(plans),inner_fits=len(trials),outer_rows=len(folds),failed_inner=sum(r['status']!='ok' for r in trials),failed_outer=sum(r['status']!='ok' for r in folds))


def aggregate(data):
    root=data.root;parts=[]
    for stage in ['D','E','F']:
        p=data.work/f'predictions_{stage}.pkl'
        if p.exists():parts.append(pd.read_pickle(p))
    ref=pd.read_csv(__import__('src.statistical_research.core',fromlist=['resolve']).resolve(data.cfg['reference_oof']),parse_dates=['date'],dtype={'stock_id':str})
    ref=ref.loc[ref.model=='elastic'].copy();ref['model']='current_elastic_C';parts.append(ref)
    output=pd.concat(parts,ignore_index=True)
    output.to_pickle(data.work/'oof_predictions.pkl')
    summaries=[];dailies=[]
    reference=ref[['date','stock_id','y','realized_return']].sort_values(['date','stock_id']).reset_index(drop=True)
    for name,pred in output.groupby('model'):
        q=pred[['date','stock_id','y','realized_return']].sort_values(['date','stock_id']).reset_index(drop=True)
        complete=len(q)==len(reference)
        if complete:
            pd.testing.assert_frame_equal(q,reference,check_exact=False,atol=1e-14,rtol=1e-12)
        else:continue  # Incomplete models retained in fold files but not promoted to pooled leaderboard.
        daily=daily_metrics(pred);s=summary(daily);summaries.append(dict(model=name,**s));dailies.append(daily.reset_index().assign(model=name))
    if not summaries:return
    summary_frame=pd.DataFrame(summaries).sort_values('score',ascending=False)
    daily=pd.concat(dailies,ignore_index=True)
    paired=[]
    for baseline in ['always_down','current_elastic_C']:
        base=daily.loc[daily.model==baseline,['date','score']]
        if base.empty:continue
        for name,d in daily.groupby('model'):
            merged=d.merge(base,on='date',suffixes=('','_base'),validate='one_to_one');delta=merged.score-merged.score_base
            lo,hi=mbb_mean(delta,data.cfg['bootstrap_samples'],data.cfg['seed'],data.cfg['bootstrap_block'])
            paired.append(dict(model=name,baseline=baseline,excess_score=delta.mean(),ci_low=lo,ci_high=hi,days=len(delta)))
    paired=pd.DataFrame(paired);paired.to_csv(root/'paired_score_differences.csv',index=False)
    for baseline in ['always_down','current_elastic_C']:
        q=paired.loc[paired.baseline==baseline].set_index('model')
        if len(q):summary_frame['excess_over_'+baseline]=summary_frame.model.map(q.excess_score)
    summary_frame.to_csv(root/'model_comparison.csv',index=False);daily.to_csv(root/'daily_scores.csv',index=False)
    fs=[]
    for stage in ['D','E','F']:
        p=root/f'fold_results_{stage}.csv'
        if p.exists():fs.append(pd.read_csv(p))
    if fs:pd.concat(fs,ignore_index=True).to_csv(root/'fold_results.csv',index=False)
    weighted=summary_frame.loc[summary_frame.model.str.contains('logistic|classifier')]
    weighted.to_csv(root/'weighted_classification_results.csv',index=False)
    summary_frame.loc[summary_frame.model.str.startswith('market_')].to_csv(root/'market_model_comparison.csv',index=False)
    summary_frame.loc[summary_frame.model.str.contains('two_stage|panel_|ridge_finance|ols_finance')].to_csv(root/'stock_model_comparison.csv',index=False)
