"""Optional independent prospective model fit; no production registry writes."""
import copy
import time

import numpy as np
import optuna
from threadpoolctl import threadpool_limits
from src.shadow import jointa
from src.shadow import selector_challenger as selector
from src.models.registry import estimator, parameters


def fit(data, date, cfg, names, config):
    cfg=copy.deepcopy(cfg);cfg['n_jobs']=4
    w=jointa.w
    train,inner,val,cut=w.cc.splits(data,date,cfg,cfg['_top50'])
    val=w.ds.frame_order(val)
    started=time.perf_counter()
    with threadpool_limits(limits=4):
        _,xi,zi,_=w.cc.prepared(inner,val,names,cfg)
        original_params=[dict(alpha=.0001329291894316216,l1_ratio=.9056428757689244),
                         dict(alpha=.001570297088405539,l1_ratio=.5887926357773329)]
        expanded_params=[dict(alpha=.001570297088405539*f,l1_ratio=l)
            for f in [1.,.5,.2,.1,.05] for l in [.5887926357773329,.2,.9]]
        fits={}
        for params in [original_params[0]]+expanded_params:
            model,_=w.cc.fit_estimator('elastic',params,xi,inner.realized_return.to_numpy(),cfg)
            signal=model.predict(zi)
            fits[(params['alpha'],params['l1_ratio'])]=(signal,float(selector.daily(signal,val.realized_return).mean()))
        def winner(options):
            return max(options,key=lambda p:fits[(p['alpha'],p['l1_ratio'])][1])
        op,ep=winner(original_params),winner(expanded_params)
        original=fits[(op['alpha'],op['l1_ratio'])][0]
        expanded=fits[(ep['alpha'],ep['l1_ratio'])][0]
        probabilities,chosen_params={},{}
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        for slot in selector.SLOTS:
            family,variant=slot.split('_',1)
            kind={'lr':'logistic','lgb':'lgb_classifier','xgb':'xgb_classifier'}[family]
            weight,_=w.weights(inner.realized_return.to_numpy(),variant)
            study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42))
            trials=[]
            for _ in range(2):
                trial=study.ask();params=parameters(kind,trial)
                model,_=w.model_fit(kind,params,xi,inner.realized_return.to_numpy(),weight)
                probability=model.predict_proba(zi)[:,1]
                score=float(selector.daily(probability-.5,val.realized_return).mean())
                study.tell(trial,score);trials.append((params,probability))
            chosen_params[slot],probabilities[slot]=trials[study.best_trial.number]
        choice,candidates=selector.select(original,expanded,probabilities,val.realized_return,config)
        pre=jointa.estimator_preprocessor(names,cfg)
        x=pre.fit_transform(w.cc.aligned(train,names))
        models={'original':estimator('elastic',cfg,op).fit(x,train.realized_return.to_numpy())}
        if not choice['fallback']:
            models['expanded']=estimator('elastic',cfg,ep).fit(x,train.realized_return.to_numpy())
            if choice['weight']>0:
                slot=choice['source'];family,variant=slot.split('_',1)
                kind={'lr':'logistic','lgb':'lgb_classifier','xgb':'xgb_classifier'}[family]
                weight,_=w.weights(train.realized_return.to_numpy(),variant)
                models['stock'],_=w.model_fit(kind,chosen_params[slot],x,train.realized_return.to_numpy(),weight)
    return dict(pre=pre,models=models,features=names,choice=choice,inner_candidates=candidates,
        training_end=str(train.date.max()),training_start=str(train.date.min()),training_cutoff=str(date),
        max_training_label_available=str(train.label_available_date.max()),inner_cutoff=str(cut),
        fit_seconds=time.perf_counter()-started,selected_params=dict(original=op,expanded=ep,stock=chosen_params.get(choice['source'])))


def predict(bundle,frame):
    x=bundle['pre'].transform(jointa.w.cc.aligned(frame,bundle['features']))
    original=bundle['models']['original'].predict(x)
    if bundle['choice']['fallback']:
        return original
    expanded=bundle['models']['expanded'].predict(x)
    # weight zero never consumes probability, but the blend API validates shape.
    source=bundle['choice']['source']
    probability=(bundle['models']['stock'].predict_proba(x)[:,1]
                 if 'stock' in bundle['models'] else np.full(len(frame),.5))
    return selector.apply(bundle['choice'],original,expanded,{source:probability}).ravel()
