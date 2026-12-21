"""Isolated, inner-selected direction decisions on frozen walk-forward folds.

No production activation or submission generation. All outputs are exclusive.
"""
import argparse
import copy
import importlib.util
import importlib.metadata
import json
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common import digest
from src.models.registry import estimator, parameters
from src.validation.metrics import bootstrap, score_rows, summarize

spec=importlib.util.spec_from_file_location('cc',ROOT/'scripts/champion_challenger.py')
cc=importlib.util.module_from_spec(spec);spec.loader.exec_module(cc)
SOURCE=ROOT/'artifacts/champion_challenger/20261118T030000Z'
THRESHOLDS=[0.,-.0005,-.001,-.002,.0005,.001,.002]
PROTOCOL=dict(seed=42,thresholds=THRESHOLDS,ensemble_weights=[0.,.25,.5,.75,1.],
    demean_weights=[0.,.25,.5,.75,1.],rank_weights=[0.,.1,.25,.5,1.],
    zscore_weights=[0.,.1,.25,.5,1.],relative_weights=[0.,.1,.25,.5,1.],
    training_days=504,inner_days=60,base_trials=2,bootstrap_samples=2000,
    calibration='earliest half of inner dates',decision_selection='last half of inner dates',
    base_tuning='same full inner official-score objective; archived EN/LightGBM selected params reused',
    calibration_limitation='upstream base hyperparameters use full inner; second half is not an independent inner test',
    joint_A='inner score > original zero AND fewer all-Down dates than original zero; fallback original',
    joint_B='inner score > max(original, expanded) AND fewer all-Down dates than original; fallback original',
    tie_break='score within 1e-12: fewer all-Down, then earlier predeclared candidate; no outer data',
    ranking='average ties; market-anchored rank adjustment; never top-k or fixed Up quota',
    weighted_classification='abs(training realized_return) / mean(abs(training realized_return)); no test weights',
    market_target='daily mean of AVAILABLE training Top100 realized returns; never observed test market return',
    historical_limitation='frozen retrospective delay assumptions, not verified publication-time PIT; previously exposed 683 days',
    production='unchanged; no promotion API')


def initialize(folder):
    folder.mkdir(parents=True,exist_ok=False)
    protected={str(p.relative_to(ROOT)):digest(p) for base in ['artifacts','reports','submissions','configs','src']
               for p in (ROOT/base).rglob('*') if p.is_file() and folder not in p.parents and '__pycache__' not in p.parts}
    for name in ['README.md','uv.lock','sample_submission.csv']:protected[name]=digest(ROOT/name)
    for name in ['champion','challengers']:shutil.copytree(SOURCE/name,folder/'references'/name)
    for name in ['registry.json','challengers.json','data_provenance.json']:shutil.copy2(SOURCE/name,folder/'references'/name)
    panel=SOURCE/'research_panel.pkl'
    write(folder/'data_reference.json',dict(file=str(panel.relative_to(ROOT)),sha256=digest(panel),read_only=True))
    write(folder/'protected.json',protected)
    print('Initialized',folder,'protected files',len(protected))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,default=str,allow_nan=False)


def verify(folder):
    protected=json.loads((folder/'protected.json').read_text())
    for name,sha in protected.items():
        if digest(ROOT/name)!=sha:raise ValueError(f'Protected file changed: {name}')
    return len(protected)


def frame_order(frame):
    out=frame.sort_values(['date','stock_id']).reset_index(drop=True)
    if out.duplicated(['date','stock_id']).any() or not out.groupby('date').size().eq(50).all():
        raise ValueError('Need unique, complete Top50 dates')
    return out


def align_saved(saved,keys,model):
    saved=saved.loc[saved.model.eq(model)]
    out=keys[['date','stock_id','y','realized_return']].merge(
        saved[['date','stock_id','y','realized_return','signal']],on=['date','stock_id'],
        how='left',validate='one_to_one',suffixes=('','_saved'))
    np.testing.assert_allclose(out.realized_return,out.realized_return_saved,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(out.y,out.y_saved)
    if not np.isfinite(out.signal).all():raise ValueError('Missing cached signal')
    return out.signal.to_numpy()


def decision_features(meta):
    # Explicit allowlist; y and same-day realized returns never enter a decision.
    return dict(regime=meta['cross__market_mean'].to_numpy().reshape(-1,50).mean(axis=1)>0,
                relative=meta['cross__relative_strength'].fillna(0).to_numpy().reshape(-1,50))


def transform(signal,features,kind,weight,scale):
    s=np.asarray(signal,float).reshape(-1,50)
    mean=s.mean(axis=1,keepdims=True)
    if kind=='plain':return s
    if kind=='demean':return s-weight*mean
    if kind=='rank':return s+weight*scale*(rankdata(s,axis=1,method='average')/50-.51)
    if kind=='zscore':
        std=s.std(axis=1,keepdims=True)
        centered=np.divide(s-mean,std,out=np.zeros_like(s),where=std>1e-12)
        return mean+weight*scale*centered
    if kind=='relative':return s+weight*features['relative']
    raise ValueError(kind)


def metrics(pred,returns):
    p=np.asarray(pred).reshape(-1,50);r=np.asarray(returns).reshape(-1,50)
    return float(((2*p-1)*r).mean()),int((p.sum(axis=1)==0).sum())


def choose(records,baseline_score,baseline_down,goal='score',expanded_score=None):
    """Only inner records enter selection. Deterministic, score-first tie break."""
    feasible=[]
    for r in records:
        required=max(baseline_score,expanded_score) if goal=='jointB' else baseline_score
        if goal!='score' and not (r['score']>required+1e-12 and r['all_down']<baseline_down):continue
        feasible.append(r)
    if not feasible:return None
    best=feasible[0]
    for r in feasible[1:]:
        if r['score']>best['score']+1e-12 or (abs(r['score']-best['score'])<=1e-12 and r['all_down']<best['all_down']):best=r
    return best


def calibrate(signal,realized,probability=False,weighted=False):
    """Calibration receives only earlier inner rows; never outer labels."""
    s=np.asarray(signal,float);r=np.asarray(realized,float)
    if probability:
        if weighted:
            base_scale=max(float(np.mean(abs(r))),1e-12)
            offset,slope=-base_scale,2*base_scale
        else:
            pos=r[r>0];neg=r[r<=0]
            down=float(neg.mean()) if len(neg) else 0.
            up=float(pos.mean()) if len(pos) else 0.
            offset,slope=down,up-down
        return dict(offset=offset,slope=slope,method='magnitude probability' if weighted else 'conditional return means')
    variance=float(np.var(s))
    slope=float(np.clip(np.mean((s-s.mean())*(r-r.mean()))/variance,0,2)) if variance>1e-16 else 0.
    return dict(offset=float(r.mean()-slope*s.mean()),slope=slope,method='nonnegative affine return calibration, slope [0,2]')


def apply_calibration(signal,cal):return cal['offset']+cal['slope']*np.asarray(signal)


def enumerate_rules(s,features,r,scale,kinds=('plain',)):
    records=[]
    for kind in kinds:
        weights=[0.] if kind=='plain' else PROTOCOL[{'demean':'demean_weights','rank':'rank_weights','zscore':'zscore_weights','relative':'relative_weights'}[kind]]
        for w in weights:
            adjusted=transform(s,features,kind,w,scale)
            for threshold in THRESHOLDS:
                score,down=metrics(adjusted>threshold,r)
                records.append(dict(kind=kind,weight=w,threshold=threshold,score=score,all_down=down))
    return records


def regime_rule(s,features,r):
    out={};adjusted=np.asarray(s).reshape(-1,50);ret=np.asarray(r).reshape(-1,50)
    for label,value in [('down',False),('up',True)]:
        mask=features['regime']==value
        if not mask.any():out[label]=0.;continue
        records=[]
        for t in THRESHOLDS:
            score,down=metrics(adjusted[mask]>t,ret[mask]);records.append(dict(threshold=t,score=score,all_down=down))
        out[label]=choose(records,0,0)['threshold']
    threshold=np.where(features['regime'],out['up'],out['down'])[:,None]
    score,down=metrics(adjusted>threshold,r)
    return dict(kind='regime',thresholds=out,score=score,all_down=down)


def decide(s,features,rule,scale):
    if rule['kind']=='regime':
        adjusted=np.asarray(s).reshape(-1,50)
        threshold=np.where(features['regime'],rule['thresholds']['up'],rule['thresholds']['down'])[:,None]
        return adjusted.ravel(),np.broadcast_to(threshold,adjusted.shape).ravel(),(adjusted>threshold).ravel().astype(int)
    adjusted=transform(s,features,rule['kind'],rule.get('weight',0.),scale)
    threshold=rule['threshold']
    return adjusted.ravel(),np.full(adjusted.size,threshold),(adjusted>threshold).ravel().astype(int)


def dump_model(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:joblib.dump(value,f)


def run(folder):
    if (folder/'protocol.json').exists():raise FileExistsError('Experiment already started; use a new ID')
    verify(folder)
    deps=folder/'dependencies'
    if deps.exists():sys.path.insert(0,str(deps))
    write(folder/'protocol.json',PROTOCOL)
    shutil.copy2(__file__,folder/'runtime_source.py')
    versions={}
    for p in ['numpy','pandas','scikit-learn','lightgbm','xgboost-cpu','joblib','optuna']:
        versions[p]=importlib.metadata.version(p)
    write(folder/'environment.json',dict(python=sys.version,versions=versions,lock_sha256=digest(ROOT/'uv.lock')))
    ref=json.loads((folder/'data_reference.json').read_text())
    if digest(ROOT/ref['file'])!=ref['sha256']:raise ValueError('Frozen panel changed')
    data=pd.read_pickle(ROOT/ref['file']);bundle=joblib.load(folder/'references/champion/00_20261117T030517766789.joblib')
    names=bundle['features'];cfg=copy.deepcopy(bundle['config']);cfg['n_jobs']=4
    info=json.loads((ROOT/'fin_pred_data/data/info.json').read_text());ids=list(map(str,info['Top50@Y']))
    original=pd.read_csv(ROOT/'reports/freshness_study/C/backtest/oof_predictions.csv',dtype={'stock_id':str},parse_dates=['date'])
    expanded=pd.read_csv(ROOT/'reports/champion_challenger/20261118T030000Z/oof_predictions.csv',dtype={'stock_id':str},parse_dates=['date'])
    old_choices=json.loads((ROOT/'reports/champion_challenger/20261118T030000Z/selection.json').read_text())['historical']
    old_fits=pd.read_csv(ROOT/'reports/champion_challenger/20261118T030000Z/fits.csv')
    old_folds=pd.read_csv(ROOT/'reports/freshness_study/C/backtest/fold_results.csv')
    grid=cc.candidates(bundle);outputs=[];selected=[];fit_records=[];audits=[];timings=[]
    report=ROOT/'reports/direction_strategy'/folder.name;report.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=4):
        for fold,bounds in enumerate(cfg['folds']):
            print('START fold',fold,flush=True)
            fold_dir=folder/f'fold_{fold}';fold_dir.mkdir()
            train,inner,val,inner_start=cc.splits(data,bounds['start'],cfg,ids)
            val=frame_order(val)
            target_dates=original.loc[original.model.eq('elastic')&original.fold.eq(fold),'date'].unique()
            test=frame_order(data.loc[data.date.isin(target_dates)&data.stock_id.isin(ids)])
            days=sorted(val.date.unique());boundary=pd.Timestamp(days[len(days)//2]);calmask=val.date.lt(boundary).to_numpy();selectmask=~calmask
            assert val.date.max()<pd.Timestamp(bounds['start']) and val.label_available_date.max()<=pd.Timestamp(bounds['start'])
            assert inner.label_available_date.max()<=inner_start and inner.date.max()<val.date.min()
            selectmeta=val.loc[selectmask];selectr=selectmeta.realized_return.to_numpy();features=decision_features(selectmeta);outer_features=decision_features(test)
            scale=float(val.loc[calmask,'realized_return'].abs().mean())
            prei,xi,zi,pi=cc.prepared(inner,val,names,cfg);pre,x,z,po=cc.prepared(train,test,names,cfg)
            bases={};outer={};native={};base_info={}
            cached_inner=pd.read_csv(ROOT/f'reports/freshness_study/C/backtest/inner_predictions_{fold}.csv',dtype={'stock_id':str},parse_dates=['date'])
            for label,family in [('original','A_original'),('expanded','B_weaker')]:
                winner=next(a['winner'] for a in old_choices if a['fold']==fold and a['family']==family)
                kind,params=grid[winner]
                mi,seconds=cc.fit_estimator(kind,params,xi,inner.realized_return.to_numpy(),cfg)
                bases[label]=mi.predict(zi)
                if label=='original':
                    expected=align_saved(cached_inner,val,'elastic');np.testing.assert_allclose(bases[label],expected,rtol=0,atol=1e-10)
                    outer[label]=align_saved(original.loc[original.fold.eq(fold)],test,'elastic')
                else:outer[label]=align_saved(expanded.loc[expanded.fold.eq(fold)],test,'B_weaker')
                saved=old_fits.loc[old_fits.fold.eq(fold)&old_fits.model.eq(winner)].iloc[0]
                base_info[label]=dict(kind='elastic',params=params,inner_fit_seconds=seconds,
                    historical_outer_fit_seconds=float(saved.training_seconds),outer_refit_reused=True,
                    historical_inference_seconds=float(saved.inference_seconds))
                dump_model(fold_dir/f'{label}_inner.joblib',dict(pre=prei,model=mi,features=names,version=folder.name+f'_fold{fold}_{label}_inner'))
            bases['lgb']=align_saved(cached_inner,val,'lgb_regressor')
            outer['lgb']=align_saved(original.loc[original.fold.eq(fold)],test,'lgb_regressor')
            old_lgb=old_folds.loc[old_folds.fold.eq(fold)&old_folds.model.eq('lgb_regressor')].iloc[0]
            base_info['lgb']=dict(kind='lgb_regressor',params=json.loads(old_lgb.params),inner_fit_seconds=0.,
                historical_outer_fit_seconds=None,historical_total_seconds=float(old_lgb.seconds),outer_refit_reused=True,
                historical_inference_seconds=None,timing_limitation='old total combines inner/full fit and inference; cannot separate')
            # New base hyperparameters use the existing seeded two-trial sampler and full inner score.
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            for label,kind in [('xgb','xgb_regressor'),('logistic','logistic'),('weighted_logistic','weighted_logistic')]:
                sampler=optuna.samplers.TPESampler(seed=42);study=optuna.create_study(direction='maximize',sampler=sampler)
                trials=[];models=[];signals=[];times=[]
                for number in range(2):
                    trial=study.ask();params=parameters(kind,trial);model=estimator(kind,cfg,params)
                    kw={};y=inner.y.to_numpy() if 'logistic' in kind else inner.realized_return.to_numpy()
                    if kind=='weighted_logistic':
                        w=inner.realized_return.abs().to_numpy();kw['sample_weight']=w/w.mean()
                    t=time.perf_counter();model.fit(xi,y,**kw);seconds=time.perf_counter()-t
                    if getattr(model,'n_iter_',None) is not None and getattr(model,'max_iter',None) is not None and np.max(model.n_iter_)>=model.max_iter:raise ValueError('Nonconverged '+kind)
                    signal=model.predict_proba(zi)[:,1] if 'logistic' in kind else model.predict(zi)
                    threshold=.5 if 'logistic' in kind else 0.
                    score,_=metrics(signal>threshold,val.realized_return)
                    study.tell(trial,score);trials.append(dict(params=params,score=score,seconds=seconds));models.append(model);signals.append(signal);times.append(seconds)
                best=int(study.best_trial.number);params=trials[best]['params'];bases[label]=signals[best]
                full=estimator(kind,cfg,params);kw={};y=train.y.to_numpy() if 'logistic' in kind else train.realized_return.to_numpy()
                if kind=='weighted_logistic':
                    w=train.realized_return.abs().to_numpy();kw['sample_weight']=w/w.mean()
                t=time.perf_counter();full.fit(x,y,**kw);seconds=time.perf_counter()-t
                if getattr(full,'n_iter_',None) is not None and getattr(full,'max_iter',None) is not None and np.max(full.n_iter_)>=full.max_iter:raise ValueError('Nonconverged full '+kind)
                t=time.perf_counter();raw=full.predict_proba(z)[:,1] if 'logistic' in kind else full.predict(z);infer=time.perf_counter()-t
                outer[label]=raw
                native[label]=.5 if 'logistic' in kind else 0.
                base_info[label]=dict(kind=kind,params=params,trials=trials,inner_fit_seconds=sum(times),historical_outer_fit_seconds=seconds,historical_inference_seconds=infer,outer_refit_reused=False)
                dump_model(fold_dir/f'{label}.joblib',dict(pre=pre,model=full,features=names,version=folder.name+f'_fold{fold}_{label}'))
                print('fold',fold,label,'selected',params,flush=True)
            # Two-part model: only AVAILABLE training labels form market and residual targets.
            market_names=[n for n in names if (n.startswith('global__') or n in ['cross__market_mean','cross__market_median','cross__dispersion','cross__breadth'])
                          and not n.endswith(('_age_trading_days','_is_stale','_is_missing_today','_is_expired','__stale','__missing_fraction','__age_days'))]
            def market_data(training):
                m=training.groupby('date')[market_names].first()
                target=training.groupby('date').realized_return.mean().reindex(m.index)
                residual=training.realized_return.to_numpy()-training.date.map(target).to_numpy()
                return m,target,residual
            def market_predict(model,rows):
                d=rows.groupby('date')[market_names].first();p=pd.Series(model.predict(d),index=d.index)
                return rows.date.map(p).to_numpy()
            im,iy,ir=market_data(inner);fm,fy,fr=market_data(train)
            decomp=[]
            for alpha in [100.,1000.,10000.]:
                t=time.perf_counter();m=make_pipeline(SimpleImputer(keep_empty_features=True),StandardScaler(),Ridge(alpha=alpha));m.fit(im,iy)
                residual=Ridge(alpha=alpha).fit(xi,ir);seconds=time.perf_counter()-t
                signal=market_predict(m,val)+residual.predict(zi);score,_=metrics(signal>0,val.realized_return)
                decomp.append(dict(alpha=alpha,score=score,signal=signal,seconds=seconds))
            best=max(decomp,key=lambda r:r['score']);alpha=best['alpha'];bases['market_residual']=best['signal']
            t=time.perf_counter();m=make_pipeline(SimpleImputer(keep_empty_features=True),StandardScaler(),Ridge(alpha=alpha));m.fit(fm,fy);residual=Ridge(alpha=alpha).fit(x,fr);seconds=time.perf_counter()-t
            t=time.perf_counter();outer['market_residual']=market_predict(m,test)+residual.predict(z);infer=time.perf_counter()-t
            base_info['market_residual']=dict(kind='market_Ridge_plus_residual_Ridge',params=dict(alpha=alpha),
                trials=[{k:v for k,v in a.items() if k!='signal'} for a in decomp],inner_fit_seconds=sum(a['seconds'] for a in decomp),historical_outer_fit_seconds=seconds,historical_inference_seconds=infer,outer_refit_reused=False)
            dump_model(fold_dir/'market_residual.joblib',dict(market=m,market_features=market_names,pre=pre,residual=residual,features=names,version=folder.name+f'_fold{fold}_market_residual'))
            # Save original, uncalibrated base signals for auditable reuse.
            cache=val[['date','stock_id','y','realized_return']].copy();ocache=test[['date','stock_id','y','realized_return']].copy()
            for name in bases:cache[name]=bases[name];ocache[name]=outer[name]
            cache.to_csv(fold_dir/'inner_signals.csv',index=False);ocache.to_csv(fold_dir/'outer_signals.csv',index=False)
            base_score,base_down=metrics(bases['original'][selectmask]>0,selectr)
            expanded_score,_=metrics(bases['expanded'][selectmask]>0,selectr)
            calibrations={};csignals={};couter={}
            for name in bases:
                cal=calibrate(bases[name][calmask],val.loc[calmask,'realized_return'],probability='logistic' in name,weighted=name=='weighted_logistic')
                calibrations[name]=cal;csignals[name]=apply_calibration(bases[name],cal);couter[name]=apply_calibration(outer[name],cal)
            # Catalog is fixed before outer scoring. Each selection uses only inner returns.
            all_candidates=[];policy_outputs=[]
            def add_policy(policy,source,signal,osignal,records,goal='score'):
                chosen=choose(records,base_score,base_down,goal,expanded_score)
                fallback=chosen is None
                if fallback:
                    chosen=dict(kind='plain',weight=0.,threshold=0.,score=base_score,all_down=base_down)
                    source='original';signal=bases['original'];osignal=outer['original']
                t=time.perf_counter();raw,threshold,pred=decide(osignal,outer_features,chosen,scale);seconds=time.perf_counter()-t
                out=test[['date','stock_id','y','realized_return']].copy();out['signal']=raw;out['threshold']=threshold;out['pred']=pred;out['model']=policy;out['fold']=fold
                policy_outputs.append(out)
                selected.append(dict(fold=fold,policy=policy,source=source,rule=chosen,fallback=fallback,
                    goal=goal,calibration_scale=scale,inner_original_score=base_score,inner_original_all_down=base_down,
                    inner_expanded_score=expanded_score,decision_seconds=seconds))
            for name in ['original','expanded']:
                signal=bases[name];osignal=outer[name]
                for threshold in [0.,-.001,-.0005,.0005,.001]:
                    score,down=metrics(signal[selectmask]>threshold,selectr)
                    rule=dict(kind='plain',weight=0.,threshold=threshold,score=score,all_down=down)
                    suffix='zero' if threshold==0 else f'fixed_{threshold:g}'
                    add_policy(name+'_'+suffix,name,signal,osignal,[rule])
                for kind in ['plain','demean','rank','zscore','relative']:
                    records=enumerate_rules(signal[selectmask],features,selectr,scale,[kind])
                    for goal in ['score','jointA']:
                        add_policy(f'{name}_{kind}_{goal}',name,signal,osignal,records,goal)
                    for r in records:all_candidates.append(dict(source=name,signal=signal,outer=osignal,rule=r))
                regimes=[regime_rule(signal[selectmask],features,selectr)]
                for goal in ['score','jointA']:add_policy(f'{name}_regime_{goal}',name,signal,osignal,regimes,goal)
                all_candidates.append(dict(source=name,signal=signal,outer=osignal,rule=regimes[0]))
            for name in ['lgb','xgb','logistic','weighted_logistic','market_residual']:
                threshold=native.get(name,0.)
                score,down=metrics(bases[name][selectmask]>threshold,selectr)
                add_policy(name+'_native',name,bases[name],outer[name],[dict(kind='plain',weight=0.,threshold=threshold,score=score,all_down=down)])
                signal=csignals[name];osignal=couter[name]
                records=enumerate_rules(signal[selectmask],features,selectr,scale,['plain'])
                for goal in ['score','jointA']:add_policy(name+'_calibrated_'+goal,'cal_'+name,signal,osignal,records,goal)
                for r in records:all_candidates.append(dict(source='cal_'+name,signal=signal,outer=osignal,rule=r))
            for en in ['original','expanded']:
                for partner in ['lgb','xgb','logistic','weighted_logistic']:
                    candidates=[];combos={}
                    for weight in PROTOCOL['ensemble_weights']:
                        signal=weight*csignals[en]+(1-weight)*csignals[partner]
                        osignal=weight*couter[en]+(1-weight)*couter[partner]
                        source=f'blend_{en}_{partner}_enweight_{weight:g}'
                        combos[source]=(signal,osignal)
                        for r in enumerate_rules(signal[selectmask],features,selectr,scale,['plain']):
                            r=dict(r,source=source,en_weight=weight);candidates.append(r)
                            all_candidates.append(dict(source=source,signal=signal,outer=osignal,rule=r))
                    for goal in ['score','jointA']:
                        win=choose(candidates,base_score,base_down,goal,expanded_score)
                        if win is None:add_policy(f'ensemble_{en}_{partner}_{goal}','original',bases['original'],outer['original'],[],goal)
                        else:
                            signal,osignal=combos[win['source']]
                            add_policy(f'ensemble_{en}_{partner}_{goal}',win['source'],signal,osignal,[win],goal)
            for goal in ['jointA','jointB']:
                records=[dict(v['rule'],candidate_index=i) for i,v in enumerate(all_candidates)]
                win=choose(records,base_score,base_down,goal,expanded_score)
                if win is None:add_policy('selector_'+goal,'original',bases['original'],outer['original'],[],goal)
                else:
                    item=all_candidates[win['candidate_index']]
                    add_policy('selector_'+goal,item['source'],item['signal'],item['outer'],[win],goal)
            fold_output=pd.concat(policy_outputs,ignore_index=True);fold_output.to_csv(fold_dir/'policy_predictions.csv',index=False)
            outputs.append(fold_output)
            write(fold_dir/'calibration.json',calibrations);write(fold_dir/'base_fits.json',base_info)
            fit_records.extend([dict(fold=fold,model=n,**a) for n,a in base_info.items()])
            audits.append(dict(fold=fold,outer_start=bounds['start'],train_start=str(train.date.min()),train_end=str(train.date.max()),
                max_train_label_available=str(train.label_available_date.max()),inner_train_end=str(inner.date.max()),
                max_inner_label_available=str(inner.label_available_date.max()),inner_start=str(inner_start),
                calibration_start=str(val.loc[calmask,'date'].min()),calibration_end=str(val.loc[calmask,'date'].max()),
                decision_start=str(val.loc[selectmask,'date'].min()),decision_end=str(val.loc[selectmask,'date'].max()),
                max_inner_validation_label_available=str(val.label_available_date.max()),outer_test_start=str(test.date.min()),outer_test_end=str(test.date.max()),
                train_rows=len(train),inner_train_rows=len(inner),preprocessing_fit='training rows only',preprocessing_inner_seconds=pi,preprocessing_outer_seconds=po))
            write(folder/f'selections_fold_{fold}.json',[s for s in selected if s['fold']==fold])
            print('FINISHED fold',fold,'policies',len(policy_outputs),flush=True)
            del xi,zi,x,z
    prediction=pd.concat(outputs,ignore_index=True)
    evaluate(prediction,report,selected,fit_records)
    write(report/'selection.json',selected);write(report/'leakage_audit.json',audits);write(report/'base_fits.json',fit_records)
    write(report/'verification.json',dict(protected_files=verify(folder),production_pointer_changed=False,promotion=False,experiment=folder.name,
        input_panel_sha256=ref['sha256'],original_champion_reproduction=cc.reproduce(SOURCE),
        availability='Conservative frozen historical assumptions; not actual historical publication-time verification'))
    print('DONE',report,flush=True)


def pareto(frame):
    mask=[]
    for _,row in frame.iterrows():
        dominant=(frame.score>=row.score)&(frame.all_down_ratio<=row.all_down_ratio)&((frame.score>row.score)|(frame.all_down_ratio<row.all_down_ratio))
        mask.append(not dominant.any())
    return frame.loc[mask].sort_values(['all_down_ratio','score'],ascending=[True,False])


def evaluate(pred,report,selections,fit_records):
    summaries=[];daily_frames=[];years=[]
    ids=sorted(pred.stock_id.unique())
    for name,part in pred.groupby('model'):
        rows,daily=score_rows(part,ids);up=part.groupby('date').pred.sum()
        daily['up']=up;daily['up_ratio']=up/50
        stats=summarize(rows,daily,2000,42)
        stats.update(model=name,all_down_days=int(up.eq(0).sum()),all_down_ratio=float(up.eq(0).mean()),
            all_up_days=int(up.eq(50).sum()),all_up_ratio=float(up.eq(50).mean()),average_up=float(up.mean()),
            raw_mean=float(part.signal.mean()),raw_std=float(part.signal.std()))
        summaries.append(stats);daily_frames.append(daily.reset_index().assign(model=name))
        for year,p in rows.groupby(rows.date.dt.year):years.append(dict(model=name,year=int(year),score=float(p.contribution.mean()),accuracy=float(p.correct.mean()),all_down_days=int(p.groupby('date').pred.sum().eq(0).sum())))
    daily=pd.concat(daily_frames,ignore_index=True);pivot=daily.pivot(index='date',columns='model',values='score')
    if pivot.isna().any().any():raise ValueError('Policies do not cover same dates')
    for row in summaries:
        delta=pivot[row['model']]-pivot.original_zero
        row['paired_delta_champion']=float(delta.mean());row['paired_ci_low'],row['paired_ci_high']=bootstrap(delta,2000,42,block=10)
        delta=pivot[row['model']]-pivot.expanded_zero
        row['paired_delta_expanded']=float(delta.mean());row['paired_expanded_ci_low'],row['paired_expanded_ci_high']=bootstrap(delta,2000,42,block=10)
    comparison=pd.DataFrame(summaries)
    # These historic targets are reporting filters ONLY, never used by choose().
    comparison['condition_A']=(comparison.score>.00074535)&(comparison.all_down_days<385)
    comparison['condition_B']=(comparison.score>.00080615)&(comparison.all_down_days<385)
    # Include real underlying compute where identifiable; archived LGB timing is explicitly limited.
    computed=[]
    for name in comparison.model:
        train_time=0.;infer_time=0.;decision_time=0.;limitation=[]
        for sel in [s for s in selections if s['policy']==name]:
            src=sel['source'];parts=[]
            if src.startswith('blend_'):
                # Names are from the fixed declared catalog, not parsed user input.
                for en in ['original','expanded']:
                    if src.startswith('blend_'+en+'_'):
                        partner=src[len('blend_'+en+'_'):].split('_enweight_')[0];parts=[en,partner];break
            else:parts=[src.removeprefix('cal_')]
            for part in parts:
                fit=next(f for f in fit_records if f['fold']==sel['fold'] and f['model']==part)
                if fit.get('historical_outer_fit_seconds') is None:limitation.append('lgb historical total only; separate training/inference unavailable')
                else:train_time+=fit['inner_fit_seconds']+fit['historical_outer_fit_seconds']
                if fit.get('historical_inference_seconds') is not None:infer_time+=fit['historical_inference_seconds']
            decision_time+=sel['decision_seconds']
        computed.append(dict(model=name,training_seconds_known=train_time,inference_seconds_known=infer_time+decision_time,
            decision_seconds=decision_time,timing_limitation='; '.join(sorted(set(limitation)))))
    comparison=comparison.merge(pd.DataFrame(computed),on='model').sort_values('score',ascending=False)
    comparison.to_csv(report/'comparison.csv',index=False);daily.to_csv(report/'daily_scores.csv',index=False)
    pd.DataFrame(years).to_csv(report/'yearly.csv',index=False);pred.to_csv(report/'oof_predictions.csv',index=False)
    frontier=pareto(comparison);frontier.to_csv(report/'pareto.csv',index=False)
    comparison.loc[comparison.condition_A].to_csv(report/'condition_A.csv',index=False)
    comparison.loc[comparison.condition_B].to_csv(report/'condition_B.csv',index=False)
    original_ref=pd.read_csv(ROOT/'reports/champion_challenger/20261118T030000Z/comparison.csv').set_index('model')
    for current,previous in [('original_zero','champion_saved_OOF'),('expanded_zero','B_weaker')]:
        a=comparison.set_index('model').loc[current];b=original_ref.loc[previous]
        np.testing.assert_allclose(a.score,b.score,rtol=0,atol=1e-12);assert int(a.all_down_days)==int(b.all_down_days)
    print(comparison[['model','score','accuracy','all_down_days','condition_A','condition_B']].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',required=True)
    parser.add_argument('--initialize',action='store_true',help='Back up references and guard existing files; do not run yet')
    args=parser.parse_args()
    if Path(args.experiment).name!=args.experiment or args.experiment in ['.','..']:raise ValueError('Invalid experiment ID')
    folder=ROOT/'artifacts/direction_strategy'/args.experiment
    if args.initialize:initialize(folder)
    else:run(folder)
