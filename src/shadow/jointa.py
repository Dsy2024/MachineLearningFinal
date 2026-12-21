"""Exact frozen expanded_blend_jointA algorithm, separated from production."""
import copy
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from threadpoolctl import threadpool_limits

from src.common import ROOT
from src.models.registry import estimator,parameters

spec=importlib.util.spec_from_file_location('weighted_recipe',ROOT/'scripts/return_weighted_study.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
SLOTS=['lr_abs','lr_clip95','lr_sqrt','lgb_abs','lgb_clip95','xgb_abs','xgb_clip95']
BLEND_WEIGHTS=[0.,.25,.5,.75,1.]


def source_slot(slot,weighted=True):
    return slot if weighted else slot.split('_')[0]+'_unweighted'


def select(inner,original,expanded,probabilities,weighted=True,joint=True,slots=None):
    """Only inner labels are accepted. Outer arrays are never selection inputs."""
    slots=SLOTS if slots is None else slots
    days=sorted(inner.date.unique());boundary=pd.Timestamp(days[len(days)//2])
    cal=inner.date.lt(boundary).to_numpy();sel=~cal;daymask=sel.reshape(-1,50)[:,0]
    r=inner.loc[sel,'realized_return'].to_numpy()
    base_score,base_down=w.ds.metrics(np.asarray(original)[sel]>0,r)
    expanded_score,_=w.ds.metrics(np.asarray(expanded)[sel]>0,r)
    records=[];calibrations={}
    for alias in slots:
        name=source_slot(alias,weighted)
        calibration=w.stock_calibration(np.asarray(probabilities[name])[cal],inner.loc[cal,'realized_return'])
        calibrations[name]=calibration
        residual=w.stock_signal(probabilities[name],calibration)
        for weight in BLEND_WEIGHTS:
            signal=w.combine(expanded,residual,dict(kind='blend',weight=weight))[daymask]
            score,down=w.ds.metrics(signal>0,r)
            records.append(dict(alias=alias,source=name,weight=weight,score=score,all_down=down))
    chosen=w.ds.choose(records,base_score,base_down,'jointA' if joint else 'score',expanded_score)
    result=dict(fallback=chosen is None,weighted=weighted,joint=joint,
        inner_original_score=base_score,inner_original_all_down=base_down,inner_expanded_score=expanded_score,
        calibration_start=str(inner.loc[cal,'date'].min()),calibration_end=str(inner.loc[cal,'date'].max()),
        decision_start=str(inner.loc[sel,'date'].min()),decision_end=str(inner.loc[sel,'date'].max()),
        fallback_identity='original ElasticNet recipe refit at this cutoff, not pinned production artifact')
    if chosen is None:return dict(result,source='original_refit',weight=0.,threshold=0.)
    return dict(result,**chosen,calibration=calibrations[chosen['source']],threshold=0.)


def apply(choice,original,expanded,probabilities):
    if choice['fallback']:return np.asarray(original,float)
    if choice['weight']==0:return np.asarray(expanded,float)
    p=probabilities[choice['source']]
    stock=w.stock_signal(p,choice['calibration'])
    return w.combine(expanded,stock,dict(kind='blend',weight=choice['weight'])).ravel()


def fit(data,date,cfg,names):
    """Train a new private bundle as of a legal session cutoff; no registry writes."""
    cfg=copy.deepcopy(cfg);cfg['n_jobs']=4
    ids=list(map(str,cfg['_top50']))
    train,inner,val,cut=w.cc.splits(data,date,cfg,ids);val=w.ds.frame_order(val)
    with threadpool_limits(limits=4):
        prei,xi,zi,prep=w.cc.prepared(inner,val,names,cfg)
        # The old B_weaker catalog is a fixed part of the recipe, not expanded here.
        original_params=[dict(alpha=.0001329291894316216,l1_ratio=.9056428757689244),
                         dict(alpha=.001570297088405539,l1_ratio=.5887926357773329)]
        expanded_params=[dict(alpha=.001570297088405539*f,l1_ratio=l)
                         for f in [1.,.5,.2,.1,.05] for l in [.5887926357773329,.2,.9]]
        fits={};elastic_trials=[]
        for p in [original_params[0]]+expanded_params:
            model,seconds=w.cc.fit_estimator('elastic',p,xi,inner.realized_return.to_numpy(),cfg)
            s=model.predict(zi);score,_=w.ds.metrics(s>0,val.realized_return)
            key=(p['alpha'],p['l1_ratio']);fits[key]=(s,float(score));elastic_trials.append(dict(params=p,score=float(score),seconds=seconds))
        def winner(params):return max(params,key=lambda p:fits[(p['alpha'],p['l1_ratio'])][1])
        op=winner(original_params);ep=winner(expanded_params)
        original=fits[(op['alpha'],op['l1_ratio'])][0];expanded=fits[(ep['alpha'],ep['l1_ratio'])][0]
        probabilities={};params={};trials=[]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        for slot in SLOTS:
            family,variant=slot.split('_',1);kind={'lr':'logistic','lgb':'lgb_classifier','xgb':'xgb_classifier'}[family]
            weight,weight_info=w.weights(inner.realized_return.to_numpy(),variant)
            study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42));outputs=[];records=[]
            for i in range(2):
                t=study.ask();p=parameters(kind,t);model,seconds=w.model_fit(kind,p,xi,inner.realized_return.to_numpy(),weight)
                probability=model.predict_proba(zi)[:,1];score,_=w.ds.metrics(probability>.5,val.realized_return)
                study.tell(t,score);outputs.append(probability);records.append(dict(params=p,score=score,seconds=seconds))
            best=study.best_trial.number;probabilities[slot]=outputs[best];params[slot]=records[best]['params']
            trials.append(dict(slot=slot,trials=records,weights=weight_info))
        choice=select(val,original,expanded,probabilities)
        pre=estimator_preprocessor(names,cfg);x=pre.fit_transform(w.cc.aligned(train,names))
        models={}
        for name,p in [('original',op),('expanded',ep)]:models[name]=estimator('elastic',cfg,p).fit(x,train.realized_return.to_numpy())
        weight_info=None
        if not choice['fallback'] and choice['weight']>0:
            slot=choice['source'];family,variant=slot.split('_',1);kind={'lr':'logistic','lgb':'lgb_classifier','xgb':'xgb_classifier'}[family]
            weight,weight_info=w.weights(train.realized_return.to_numpy(),variant)
            models['stock'],_=w.model_fit(kind,params[slot],x,train.realized_return.to_numpy(),weight)
    return dict(pre=pre,models=models,features=names,choice=choice,selected_params=dict(original=op,expanded=ep,stock=params.get(choice['source'])),
        stock_weights=weight_info,elastic_trials=elastic_trials,classifier_trials=trials,
        training_start=str(train.date.min()),training_end=str(train.date.max()),training_cutoff=str(pd.Timestamp(date)),
        max_training_label_available=str(train.label_available_date.max()),inner_training_end=str(inner.date.max()),
        inner_max_label_available=str(inner.label_available_date.max()),inner_cutoff=str(cut),preprocessing_inner_seconds=prep)


def estimator_preprocessor(names,cfg):
    from src.models.registry import make_model
    return make_model('elastic',names,cfg)['pre']


def predict(bundle,frame):
    x=bundle['pre'].transform(w.cc.aligned(frame,bundle['features']))
    original=bundle['models']['original'].predict(x);expanded=bundle['models']['expanded'].predict(x)
    p={}
    if 'stock' in bundle['models']:p[bundle['choice']['source']]=bundle['models']['stock'].predict_proba(x)[:,1]
    result=apply(bundle['choice'],original,expanded,p)
    if not np.isfinite(result).all():raise ValueError('Nonfinite JointA prediction')
    return result,dict(original_refit=original,expanded_refit=expanded,
                       probability=next(iter(p.values())) if p else np.full(len(frame),np.nan))
