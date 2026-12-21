"""Frozen return-weighted classification research; never activates a model.

All classifier cutoffs remain 0.5; return combinations use zero. No Up quotas.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import optuna

from src.common import digest
from src.models.registry import estimator,parameters
from src.validation.metrics import bootstrap,score_rows,summarize

spec=importlib.util.spec_from_file_location('direction',ROOT/'scripts/direction_strategy_study.py')
ds=importlib.util.module_from_spec(spec);spec.loader.exec_module(ds)
cc=ds.cc
PREVIOUS=ROOT/'artifacts/direction_strategy/20261118T030233540312Z'
SOURCE=ROOT/'artifacts/champion_challenger/20261118T030000Z'
VARIANTS={'lr':['unweighted','abs','clip95','sqrt'],'lgb':['unweighted','abs','clip95'],'xgb':['unweighted','abs','clip95']}
PROTOCOL=dict(seed=42,training_days=504,inner_days=60,trials_per_variant=2,
    variants=VARIANTS,clip_quantile=.95,normalization='weights have mean 1 within each fitting training fold',
    target='1[realized_return > 0]',classifier_threshold=.5,return_threshold=0.,
    additive_weights=[0.,.5,1.,2.],blend_weights=[0.,.25,.5,.75,1.],
    calibration='earliest half of inner complete Top50 dates; regress centered realized return on centered predicted probability',
    stock_slope_bounds=[0.,.1],selection='last half inner; base hyperparameters still use full inner as original protocol',
    inner_limitation='decision half is not independent of upstream full-inner base tuning; outer labels never used for choices',
    regime='sign of EN same-day mean predicted return; no realized test market return',
    joint_selection='inner score improves original (jointB: also expanded), fewer all-Down than original; fallback original',
    sample_weights='training returns only; same C grid and mean-one total weight keep penalty scaling comparable',
    historical_limitation='previously exposed 683 days; conservative availability assumptions, not publication-vintage proof',
    promotion=False)


def write(path,value):ds.write(path,value)


def initialize(folder):
    folder.mkdir(parents=True,exist_ok=False)
    protected={str(p.relative_to(ROOT)):digest(p) for base in ['artifacts','reports','submissions','configs','src']
               for p in (ROOT/base).rglob('*') if p.is_file() and folder not in p.parents and '__pycache__' not in p.parts}
    for name in ['README.md','uv.lock','sample_submission.csv','pyproject.toml']:protected[name]=digest(ROOT/name)
    for name in ['champion','challengers']:shutil.copytree(SOURCE/name,folder/'references'/name)
    for name in ['registry.json','challengers.json','data_provenance.json']:shutil.copy2(SOURCE/name,folder/'references'/name)
    write(folder/'protected.json',protected)
    write(folder/'data_reference.json',dict(file=str((SOURCE/'research_panel.pkl').relative_to(ROOT)),sha256=digest(SOURCE/'research_panel.pkl')))
    print('Initialized',folder)


def weights(training_returns,variant):
    """Only the caller's eligible training returns determine cap and scale."""
    r=np.asarray(training_returns,float)
    if r.ndim!=1 or not len(r) or not np.isfinite(r).all():raise ValueError('Finite training returns required')
    magnitude=abs(r);cap=None
    if variant=='unweighted':raw=np.ones(len(r))
    elif variant=='abs':raw=magnitude
    elif variant=='clip95':
        cap=float(np.quantile(magnitude,.95));raw=np.minimum(magnitude,cap)
    elif variant=='sqrt':raw=np.sqrt(magnitude)
    else:raise ValueError(variant)
    scale=float(raw.mean())
    if scale<=0:raise ValueError('Zero total training weight')
    w=raw/scale
    return w,dict(variant=variant,n=len(r),raw_mean=scale,clip_cap=cap,normalized_mean=float(w.mean()),
                  normalized_sum=float(w.sum()),normalized_min=float(w.min()),normalized_max=float(w.max()),
                  positive_class_weight=float(w[r>0].sum()),negative_class_weight=float(w[r<=0].sum()))


def cache_column(cache,keys,name):
    out=keys[['date','stock_id','y','realized_return']].merge(cache[['date','stock_id','y','realized_return',name]],
            on=['date','stock_id'],how='left',validate='one_to_one',suffixes=('','_cache'))
    np.testing.assert_allclose(out.realized_return,out.realized_return_cache,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(out.y,out.y_cache)
    signal=out[name].to_numpy(float)
    if not np.isfinite(signal).all():raise ValueError('Incomplete cache '+name)
    return signal


def stock_calibration(probability,calibration_returns):
    p=np.asarray(probability,float).reshape(-1,50);r=np.asarray(calibration_returns,float).reshape(-1,50)
    if p.shape!=r.shape or not np.isfinite(p).all() or not np.isfinite(r).all():raise ValueError('Invalid calibration')
    pc=p-p.mean(axis=1,keepdims=True);rc=r-r.mean(axis=1,keepdims=True)
    variance=float(np.mean(pc*pc));slope=float(np.clip(np.mean(pc*rc)/variance,0,.1)) if variance>1e-16 else 0.
    return dict(slope=slope,probability_variance=variance,rows=int(p.size),
        method='through-origin OLS of centered historical return on centered predicted probability; slope clipped [0,.1]')


def stock_signal(probability,cal):
    p=np.asarray(probability,float).reshape(-1,50)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Probability out of bounds')
    return cal['slope']*(p-p.mean(axis=1,keepdims=True))


def combine(en,stock,rule,market=None):
    """Inference receives predictions only, never realized test market returns."""
    s=np.asarray(en,float).reshape(-1,50);residual=np.asarray(stock,float).reshape(s.shape)
    mean=s.mean(axis=1,keepdims=True)
    if rule['kind']=='add':return s+rule['weight']*residual
    if rule['kind']=='blend':return mean+(1-rule['weight'])*(s-mean)+rule['weight']*residual
    if rule['kind']=='regime':
        w=np.where(mean[:,0]>0,rule['weight_up'],rule['weight_down'])[:,None]
        return mean+(1-w)*(s-mean)+w*residual
    if rule['kind']=='ridge_market':
        if market is None:raise ValueError('Predicted market return required')
        return np.asarray(market).reshape(s.shape)+rule['weight']*residual
    raise ValueError(rule['kind'])


def model_fit(kind,params,x,r,w):
    model=estimator(kind,dict(seed=42,n_jobs=4),params)
    t=time.perf_counter();model.fit(x,(np.asarray(r)>0).astype(int),sample_weight=w);elapsed=time.perf_counter()-t
    if getattr(model,'n_iter_',None) is not None and getattr(model,'max_iter',None) is not None and np.max(model.n_iter_)>=model.max_iter:raise ValueError('Model failed to converge')
    return model,elapsed


def dump(path,value):ds.dump_model(path,value)


def run(folder):
    if (folder/'protocol.json').exists():raise FileExistsError('Use a new experiment ID')
    ds.verify(folder)
    write(folder/'protocol.json',PROTOCOL);shutil.copy2(__file__,folder/'runtime_source.py')
    write(folder/'environment.json',dict(python=sys.version,versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','lightgbm','xgboost-cpu','joblib','optuna']},lock_sha256=digest(ROOT/'uv.lock')))
    inventory={}
    for name in ['data/data','data/data 2','data/data 3','data/data4']:
        dates=[str(pd.read_csv(p,usecols=['date']).date.max()) for p in (ROOT/name).rglob('*.csv') if p.parent.name=='market']
        inventory[name]=max(dates) if dates else None
    write(folder/'prospective_status.json',dict(raw_market_max_dates=inventory,
        assessment='Only dates inspected, not extra outcomes. All precede current model design; no genuine prospective evaluation available.',
        evaluation_end='2026-11-16',extra_day_outcomes_used=False))
    ref=json.loads((folder/'data_reference.json').read_text())
    if digest(ROOT/ref['file'])!=ref['sha256']:raise ValueError('Frozen feature panel changed')
    data=pd.read_pickle(ROOT/ref['file']);bundle=joblib.load(folder/'references/champion/00_20261117T030517766789.joblib')
    valid=data.y.isin([0,1])&data.realized_return.notna()
    if not np.array_equal(data.loc[valid,'y'].to_numpy(),(data.loc[valid,'realized_return'].to_numpy()>0).astype(int)):raise ValueError('Targets differ; old classification cache cannot be reused')
    names=bundle['features'];cfg=copy.deepcopy(bundle['config']);cfg['n_jobs']=4
    ids=list(map(str,json.loads((ROOT/'fin_pred_data/data/info.json').read_text())['Top50@Y']))
    report=ROOT/'reports/return_weighted'/folder.name;report.mkdir(parents=True,exist_ok=False)
    all_outputs=[];fits=[];choices=[];audits=[]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=4):
        for fold,bounds in enumerate(cfg['folds']):
            print('START fold',fold,flush=True);outdir=folder/f'fold_{fold}';outdir.mkdir()
            train,inner,val,cut=cc.splits(data,bounds['start'],cfg,ids);val=ds.frame_order(val)
            prior_inner=pd.read_csv(PREVIOUS/f'fold_{fold}/inner_signals.csv',dtype={'stock_id':str},parse_dates=['date'])
            prior_outer=pd.read_csv(PREVIOUS/f'fold_{fold}/outer_signals.csv',dtype={'stock_id':str},parse_dates=['date'])
            test=ds.frame_order(data.loc[data.date.isin(prior_outer.date.unique())&data.stock_id.isin(ids)])
            ri=inner.realized_return.to_numpy();rt=train.realized_return.to_numpy()
            days=sorted(val.date.unique());boundary=pd.Timestamp(days[len(days)//2]);cal=val.date.lt(boundary).to_numpy();sel=~cal
            assert inner.date.max()<val.date.min() and inner.label_available_date.max()<=cut
            assert train.date.max()<pd.Timestamp(bounds['start']) and train.label_available_date.max()<=pd.Timestamp(bounds['start'])
            assert val.date.max()<pd.Timestamp(bounds['start']) and val.label_available_date.max()<=pd.Timestamp(bounds['start'])
            prei,xi,zi,pi=cc.prepared(inner,val,names,cfg);pre,x,z,po=cc.prepared(train,test,names,cfg)
            en={n:cache_column(prior_inner,val,n) for n in ['original','expanded','market_residual']}
            oe={n:cache_column(prior_outer,test,n) for n in en}
            probabilities={};outer_prob={};inner_scores={};fold_fits=[]
            old_fits=json.loads((PREVIOUS/f'fold_{fold}/base_fits.json').read_text())
            for family,variants in VARIANTS.items():
                kind={'lr':'logistic','lgb':'lgb_classifier','xgb':'xgb_classifier'}[family]
                for variant in variants:
                    name=family+'_'+variant;wi,info_i=weights(ri,variant);wt,info_t=weights(rt,variant)
                    cached=family=='lr' and variant in ['unweighted','abs']
                    if cached:
                        column='logistic' if variant=='unweighted' else 'weighted_logistic'
                        probabilities[name]=cache_column(prior_inner,val,column);outer_prob[name]=cache_column(prior_outer,test,column)
                        old=old_fits[column];params=old['params'];trials=old['trials']
                        score,_=ds.metrics(probabilities[name]>.5,val.realized_return)
                        seconds=0.;inference=0.;inner_time=0.
                        artifact=joblib.load(PREVIOUS/f'fold_{fold}/{column}.joblib')
                        artifact=dict(artifact,version=folder.name+f'_fold{fold}_{name}',reused_from=str((PREVIOUS/f'fold_{fold}/{column}.joblib').relative_to(ROOT)),source_sha256=digest(PREVIOUS/f'fold_{fold}/{column}.joblib'))
                        historical=dict(inner_fit_seconds=old['inner_fit_seconds'],full_fit_seconds=old['historical_outer_fit_seconds'],inference_seconds=old['historical_inference_seconds'])
                    else:
                        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42));trials=[];candidate_prob=[];inner_time=0.
                        for number in range(2):
                            trial=study.ask();params=parameters(kind,trial);m,elapsed=model_fit(kind,params,xi,ri,wi);inner_time+=elapsed
                            p=m.predict_proba(zi)[:,1];score,_=ds.metrics(p>.5,val.realized_return)
                            study.tell(trial,score);trials.append(dict(params=params,score=score,seconds=elapsed));candidate_prob.append(p)
                        best=study.best_trial.number;params=trials[best]['params'];probabilities[name]=candidate_prob[best];score=trials[best]['score']
                        m,seconds=model_fit(kind,params,x,rt,wt);t=time.perf_counter();outer_prob[name]=m.predict_proba(z)[:,1];inference=time.perf_counter()-t
                        artifact=dict(pre=pre,model=m,features=names,version=folder.name+f'_fold{fold}_{name}',target='return>0',weight_variant=variant,weight_metadata=info_t)
                        historical=None
                    inner_scores[name]=float(score)
                    for p in [probabilities[name],outer_prob[name]]:
                        if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid probabilities')
                    dump(outdir/f'{name}.joblib',artifact)
                    record=dict(fold=fold,model=name,family=family,weight_variant=variant,params=params,trials=trials,
                        inner_weights=info_i,full_weights=info_t,inner_score=float(score),inner_fit_seconds=inner_time,
                        training_seconds=seconds,inference_seconds=inference,reused=cached,historical_timing=historical,
                        regularization='same C/trial distribution; mean-one weights preserve total mass N',
                        probability_kind='unweighted_direction_probability' if variant=='unweighted' else 'reweighted_class_probability_not_calibrated_direction_probability')
                    fits.append(record);fold_fits.append(record)
                    print('fold',fold,name,'inner',f'{score:.8g}','params',params,'cached',cached,flush=True)
            # Forecast market component using the existing legal two-part model,
            # reconstructing its INNER market head rather than leaking the full fit.
            previous_market=joblib.load(PREVIOUS/f'fold_{fold}/market_residual.joblib');market_names=previous_market['market_features']
            alpha=old_fits['market_residual']['params']['alpha']
            grouped=inner.groupby('date');market_x=grouped[market_names].first();market_y=grouped.realized_return.mean().reindex(market_x.index)
            market=make_pipeline(SimpleImputer(keep_empty_features=True),StandardScaler(),Ridge(alpha=alpha))
            t=time.perf_counter();market.fit(market_x,market_y);market_time=time.perf_counter()-t
            def forecast(model,rows):
                values=rows.groupby('date')[market_names].first();s=pd.Series(model.predict(values),index=values.index)
                return rows.date.map(s).to_numpy()
            market_inner=forecast(market,val);t=time.perf_counter();market_outer=forecast(previous_market['market'],test);market_infer=time.perf_counter()-t
            dump(outdir/'market_component.joblib',dict(model=previous_market['market'],features=market_names,version=folder.name+f'_fold{fold}_market',reused_from=str((PREVIOUS/f'fold_{fold}/market_residual.joblib').relative_to(ROOT))))
            pcal={n:stock_calibration(probabilities[n][cal],val.loc[cal,'realized_return']) for n in probabilities if not n.endswith('_unweighted')}
            stock={n:stock_signal(probabilities[n],pcal[n]) for n in pcal};ostock={n:stock_signal(outer_prob[n],pcal[n]) for n in pcal}
            base_score,base_down=ds.metrics(en['original'][sel]>0,val.loc[sel,'realized_return'])
            expanded_score,_=ds.metrics(en['expanded'][sel]>0,val.loc[sel,'realized_return'])
            results=[];catalog=[]
            def emit(policy,signal,threshold,probability,source,rule,score=None,down=None,fallback=False):
                t=time.perf_counter();decision=(np.asarray(signal)>threshold).astype(int);inference=time.perf_counter()-t
                out=test[['date','stock_id','y','realized_return']].copy();out['signal']=np.asarray(signal).ravel();out['threshold']=threshold
                out['probability']=np.asarray(probability).ravel() if probability is not None else np.nan
                out['pred']=decision.ravel();out['model']=policy;out['fold']=fold;results.append(out)
                choices.append(dict(fold=fold,policy=policy,source=source,rule=rule,inner_score=score,inner_all_down=down,
                    inner_original_score=base_score,inner_original_all_down=base_down,inner_expanded_score=expanded_score,
                    fallback=fallback,decision_seconds=inference))
            for name in en:emit(name+'_reference',oe[name],0.,None,name,dict(kind='reference'))
            for name in probabilities:
                score,down=ds.metrics(probabilities[name][sel]>.5,val.loc[sel,'realized_return'])
                emit(name+'_native',outer_prob[name],.5,outer_prob[name],name,dict(kind='native',threshold=.5),score,down)
                catalog.append(dict(source=name,rule=dict(kind='native',threshold=.5),score=score,all_down=down))
            for family,variants in VARIANTS.items():
                winner=max([family+'_'+v for v in variants],key=inner_scores.get)
                emit(family+'_selected_weight',outer_prob[winner],.5,outer_prob[winner],winner,dict(kind='native',threshold=.5,selection='full inner official score'),inner_scores[winner])
            emit('classifier_selected',outer_prob[max(inner_scores,key=inner_scores.get)],.5,outer_prob[max(inner_scores,key=inner_scores.get)],max(inner_scores,key=inner_scores.get),dict(kind='native',selection='full inner official score'))
            all_combinations=[]
            def selected_policy(policy,records,goal):
                winner=ds.choose(records,base_score,base_down,goal,expanded_score)
                if winner is None:
                    emit(policy,oe['original'],0.,None,'original',dict(kind='reference'),base_score,base_down,True);return
                name=winner['source'];rule=winner['rule']
                if rule['kind']=='native':
                    emit(policy,outer_prob[name],.5,outer_prob[name],name,rule,winner['score'],winner['all_down']);return
                ename=winner.get('en','original')
                signal=combine(oe[ename],ostock[name],rule,market_outer).ravel()
                emit(policy,signal,0.,outer_prob[name],name,dict(rule,en=ename,calibration=pcal[name]),winner['score'],winner['all_down'])
            for ename in ['original','expanded']:
                for kind in ['add','blend','regime']:
                    records=[]
                    for name in pcal:
                        rules=[]
                        if kind=='regime':
                            for down_weight,up_weight in itertools.product(PROTOCOL['blend_weights'],repeat=2):rules.append(dict(kind=kind,weight_down=down_weight,weight_up=up_weight))
                        else:
                            for w in PROTOCOL['additive_weights' if kind=='add' else 'blend_weights']:rules.append(dict(kind=kind,weight=w))
                        for rule in rules:
                            s=combine(en[ename],stock[name],rule)[sel.reshape(-1,50)[:,0]]
                            score,down=ds.metrics(s>0,val.loc[sel,'realized_return'])
                            records.append(dict(source=name,en=ename,rule=rule,score=score,all_down=down))
                    for goal in ['score','jointA']:selected_policy(f'{ename}_{kind}_{goal}',records,goal)
                    all_combinations.extend(records)
            records=[]
            for name in pcal:
                for w in PROTOCOL['additive_weights']:
                    rule=dict(kind='ridge_market',weight=w);s=combine(en['original'],stock[name],rule,market_inner)[sel.reshape(-1,50)[:,0]]
                    score,down=ds.metrics(s>0,val.loc[sel,'realized_return']);records.append(dict(source=name,en='original',rule=rule,score=score,all_down=down))
            for goal in ['score','jointA']:selected_policy('ridge_market_stock_'+goal,records,goal)
            all_combinations.extend(records)
            for goal in ['jointA','jointB']:selected_policy('market_aware_selector_'+goal,all_combinations+catalog,goal)
            output=pd.concat(results,ignore_index=True);output.to_csv(outdir/'predictions.csv',index=False);all_outputs.append(output)
            c=val[['date','stock_id','y','realized_return']].copy();o=test[['date','stock_id','y','realized_return']].copy()
            for name in probabilities:c[name]=probabilities[name];o[name]=outer_prob[name]
            c.to_csv(outdir/'inner_probabilities.csv',index=False);o.to_csv(outdir/'outer_probabilities.csv',index=False)
            write(outdir/'stock_calibration.json',pcal);write(outdir/'fits.json',fold_fits);write(outdir/'selection.json',[r for r in choices if r['fold']==fold])
            audits.append(dict(fold=fold,cutoff=bounds['start'],train_start=str(train.date.min()),train_end=str(train.date.max()),max_train_label_available=str(train.label_available_date.max()),
                inner_train_end=str(inner.date.max()),inner_label_available=str(inner.label_available_date.max()),inner_cutoff=str(cut),
                calibration_start=str(val.loc[cal,'date'].min()),calibration_end=str(val.loc[cal,'date'].max()),
                decision_start=str(val.loc[sel,'date'].min()),decision_end=str(val.loc[sel,'date'].max()),
                max_validation_label_available=str(val.label_available_date.max()),test_start=str(test.date.min()),test_end=str(test.date.max()),
                preprocessing_inner_seconds=pi,preprocessing_outer_seconds=po,market_inner_fit_seconds=market_time,market_inference_seconds=market_infer,
                training_rows=len(train),inner_rows=len(inner),sample_weights_source='eligible training returns only',target_mismatches=0))
            print('FINISHED fold',fold,'policies',len(results),flush=True);del xi,zi,x,z
    pred=pd.concat(all_outputs,ignore_index=True)
    evaluate(pred,report,fits,choices)
    write(report/'fits.json',fits);write(report/'selection.json',choices);write(report/'leakage_audit.json',audits)
    write(report/'verification.json',dict(protected_files=ds.verify(folder),production_changed=False,promotion=False,models=10,policies=pred.model.nunique(),
        original_champion_reproduction=cc.reproduce(SOURCE),source_panel_sha256=ref['sha256'],target='return > 0',prospective_available=False))
    print('DONE',report,flush=True)


def up_return_ci(daily,samples=2000,seed=42,block=10):
    sums=daily.up_return_sum.to_numpy();counts=daily.up_count.to_numpy();n=len(daily);block=min(n,block)
    rng=np.random.default_rng(seed);starts=rng.integers(0,n-block+1,size=(samples,int(np.ceil(n/block))))
    ix=(starts[...,None]+np.arange(block)).reshape(samples,-1)[:,:n]
    denom=counts[ix].sum(axis=1);values=np.divide(sums[ix].sum(axis=1),denom,out=np.full(samples,np.nan),where=denom>0)
    return tuple(np.nanquantile(values,[.025,.975])) if np.isfinite(values).any() else (np.nan,np.nan)


def evaluate(pred,root,fits,choices):
    ids=sorted(pred.stock_id.unique());summaries=[];dailies=[];annual=[];bins=[]
    for name,part in pred.groupby('model'):
        rows,daily=score_rows(part,ids);up=part.pred.eq(1);down=~up
        daily['up_count']=part.groupby('date').pred.sum();daily['up_return_sum']=part.realized_return.where(up,0).groupby(part.date).sum()
        daily['signal_std']=part.groupby('date').signal.std();daily['probability_std']=part.groupby('date').probability.std()
        fraction=daily.up_count/50;entropy=-(fraction*np.log(fraction.where(fraction>0,1))+(1-fraction)*np.log((1-fraction).where(fraction<1,1)))
        stats=summarize(rows,daily,2000,42);stats.update(model=name,all_down_days=int(daily.up_count.eq(0).sum()),all_down_ratio=float(daily.up_count.eq(0).mean()),
            all_up_days=int(daily.up_count.eq(50).sum()),all_up_ratio=float(daily.up_count.eq(50).mean()),mean_up=float(daily.up_count.mean()),up_count=int(up.sum()),
            up_precision=float(part.loc[up,'realized_return'].gt(0).mean()) if up.any() else np.nan,
            mean_return_up=float(part.loc[up,'realized_return'].mean()) if up.any() else np.nan,
            mean_return_down=float(part.loc[down,'realized_return'].mean()) if down.any() else np.nan,
            mean_daily_signal_std=float(daily.signal_std.mean()),mean_daily_probability_std=float(daily.probability_std.mean()),mean_daily_decision_entropy=float(entropy.mean()))
        stats['up_return_ci_low'],stats['up_return_ci_high']=up_return_ci(daily)
        summaries.append(stats);dailies.append(daily.reset_index().assign(model=name))
        for year,p in part.groupby(part.date.dt.year):
            yes=p.pred.eq(1);counts=p.groupby('date').pred.sum()
            annual.append(dict(model=name,year=int(year),score=float(((2*p.pred-1)*p.realized_return).mean()),accuracy=float(p.pred.eq(p.realized_return.gt(0)).mean()),
                all_down_days=int(counts.eq(0).sum()),all_up_days=int(counts.eq(50).sum()),mean_up=float(counts.mean()),
                up_precision=float(p.loc[yes,'realized_return'].gt(0).mean()) if yes.any() else np.nan,mean_return_up=float(p.loc[yes,'realized_return'].mean()) if yes.any() else np.nan))
        if part.probability.notna().any():
            p=part.loc[part.probability.notna()].copy();p['bin']=pd.cut(p.probability,np.linspace(0,1,11),include_lowest=True)
            for label,group in p.groupby('bin',observed=True):bins.append(dict(model=name,bin=str(label),n=len(group),mean_output_probability=float(group.probability.mean()),observed_up_frequency=float(group.realized_return.gt(0).mean()),mean_return=float(group.realized_return.mean())))
    daily=pd.concat(dailies,ignore_index=True);pivot=daily.pivot(index='date',columns='model',values='score');assert not pivot.isna().any().any()
    for row in summaries:
        for baseline,label in [('original_reference','champion'),('expanded_reference','expanded')]:
            diff=pivot[row['model']]-pivot[baseline];row['paired_delta_'+label]=float(diff.mean());row['paired_'+label+'_ci_low'],row['paired_'+label+'_ci_high']=bootstrap(diff,2000,42,block=10)
        if row['model'].endswith('_native'):
            family=row['model'].split('_')[0];diff=pivot[row['model']]-pivot[family+'_unweighted_native']
            row['delta_vs_unweighted']=float(diff.mean());row['vs_unweighted_ci_low'],row['vs_unweighted_ci_high']=bootstrap(diff,2000,42,block=10)
    comparison=pd.DataFrame(summaries)
    comparison['condition_A']=(comparison.score>.00074535)&(comparison.all_down_days<385)
    comparison['condition_B']=(comparison.score>.00080615)&(comparison.all_down_days<385)
    timing=[]
    for name in comparison.model:
        actual_train=0.;historic_train=0.;infer=0.;decision=0.
        for c in [c for c in choices if c['policy']==name]:
            fit=next((f for f in fits if f['fold']==c['fold'] and f['model']==c['source']),None)
            if fit:
                actual_train+=fit['inner_fit_seconds']+fit['training_seconds'];infer+=fit['inference_seconds']
                if fit['historical_timing']:historic_train+=fit['historical_timing']['inner_fit_seconds']+fit['historical_timing']['full_fit_seconds'];infer+=fit['historical_timing']['inference_seconds']
            decision+=c['decision_seconds']
        timing.append(dict(model=name,actual_base_training_seconds=actual_train,reused_historical_training_seconds=historic_train,
            known_base_and_decision_inference_seconds=infer+decision,decision_seconds=decision,
            timing_scope='base estimator + decision; EN/market component and common preprocessing separately audited; not end-to-end'))
    comparison=comparison.merge(pd.DataFrame(timing),on='model').sort_values('score',ascending=False)
    annual=pd.DataFrame(annual)
    comparison.to_csv(root/'comparison.csv',index=False);annual.to_csv(root/'yearly.csv',index=False)
    daily.to_csv(root/'daily_scores.csv',index=False);pred.to_csv(root/'oof_predictions.csv',index=False)
    pd.DataFrame(bins).to_csv(root/'probability_bins.csv',index=False)
    ds.pareto(comparison).to_csv(root/'pareto.csv',index=False)
    comparison.loc[comparison.condition_A].to_csv(root/'condition_A.csv',index=False);comparison.loc[comparison.condition_B].to_csv(root/'condition_B.csv',index=False)
    # Cache equivalence checks are evaluation assertions, not tuning inputs.
    old=pd.read_csv(ROOT/'reports/direction_strategy/20261118T030233540312Z/comparison.csv').set_index('model')
    for current,previous in [('original_reference','original_zero'),('expanded_reference','expanded_zero'),('market_residual_reference','market_residual_native'),('lr_unweighted_native','logistic_native'),('lr_abs_native','weighted_logistic_native')]:
        a=comparison.set_index('model').loc[current];b=old.loc[previous]
        np.testing.assert_allclose(a.score,b.score,atol=1e-12,rtol=0);assert int(a.all_down_days)==int(b.all_down_days)
    print(comparison[['model','score','all_down_days','up_precision','mean_return_up','condition_A','condition_B']].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',required=True);parser.add_argument('--initialize',action='store_true');a=parser.parse_args()
    if Path(a.experiment).name!=a.experiment or a.experiment in ['.','..']:raise ValueError('Invalid experiment ID')
    folder=ROOT/'artifacts/return_weighted'/a.experiment
    if a.initialize:initialize(folder)
    else:run(folder)
