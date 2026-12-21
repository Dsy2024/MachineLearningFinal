"""Opt-in third shadow. Requires an unchanged, sealed original paired session."""
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from src.common import digest
from src.shadow import selector_challenger as selector, selector_runtime as runtime


def now():return pd.Timestamp.now(tz='Asia/Taipei')
def deadline(date):return pd.Timestamp(date+' 09:00',tz='Asia/Taipei')
def ontime(date):
    t=now()
    if str(t.date())!=date or t>=deadline(date):
        raise ValueError('Must run on the prediction date before 09:00 Asia/Taipei')


def canonical(value):
    import hashlib
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)


def freeze(root,parent,strategy,research):
    if strategy not in selector.CONFIGS:raise ValueError('Unknown selector')
    recipe=json.loads((parent/'recipe.json').read_text())
    seal=json.loads((parent/'seal.json').read_text())
    # Parent uses its own canonical convention; its file hashes are preserved.
    from src.shadow.workflow import canonical as parent_canonical
    if parent_canonical(recipe)!=seal['config_hash']:raise ValueError('Parent seal changed')
    root.mkdir(parents=True,exist_ok=False)
    names=list(recipe['code_contract'])+['src/shadow/selector_challenger.py','src/shadow/selector_runtime.py','scripts/selector_shadow.py']
    contract={n:digest(ROOT/n) for n in names}
    packages={n:importlib.metadata.version(n) for n in recipe['packages']}
    config=dict(version=root.name,strategy=strategy,selector=selector.CONFIGS[strategy],
        parent_root=str(parent.relative_to(ROOT)),parent_recipe_sha256=digest(parent/'recipe.json'),
        parent_seal_sha256=digest(parent/'seal.json'),parent_config_hash=seal['config_hash'],
        base_config=recipe['base_config'],feature_schema=recipe['feature_schema'],stock_ids=recipe['stock_ids'],
        created_at=now().isoformat(),earliest_session=str((now()+pd.Timedelta(days=1)).date()),
        code_contract=contract,packages=packages,research_reference=str(research),
        status='FROZEN_OPTIONAL_SHADOW_NOT_ENABLED',promotion=False,
        rationale='Soft blend is a score/all-Down tradeoff, not a joint improvement; existing pair takes priority')
    write(root/'recipe.json',config);write(root/'seal.json',dict(config_hash=canonical(config)))
    for name in contract:
        target=root/'frozen_code'/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
    return config


def verify(root):
    recipe=json.loads((root/'recipe.json').read_text());seal=json.loads((root/'seal.json').read_text())
    if canonical(recipe)!=seal['config_hash']:raise ValueError('Third shadow recipe changed')
    for name,sha in recipe['code_contract'].items():
        if digest(ROOT/name)!=sha:raise ValueError('Third shadow runtime changed: '+name)
    for name,version in recipe['packages'].items():
        if importlib.metadata.version(name)!=version:raise ValueError('Runtime package changed: '+name)
    parent=ROOT/recipe['parent_root']
    if digest(parent/'recipe.json')!=recipe['parent_recipe_sha256'] or digest(parent/'seal.json')!=recipe['parent_seal_sha256']:
        raise ValueError('Parent frozen study changed')
    return recipe,seal


def prepare(root,date):
    recipe,seal=verify(root);ontime(date)
    if date<recipe['earliest_session']:raise ValueError('Before third shadow preregistration window')
    folder=root/'models'/date
    if folder.exists():raise FileExistsError('Prepared model already exists')
    cfg=copy.deepcopy(recipe['base_config']);cfg['artifacts']=str(root/'private_data')
    for k in ['_snapshot_id','_skip_scan','_as_of']:cfg.pop(k,None)
    from src.features.pipeline import cached
    data,audit,info=cached(cfg,date)
    if set(info['Top50@Y'])!=set(recipe['stock_ids']):raise ValueError('Target universe changed')
    missing=set(recipe['feature_schema'])-set(data)
    if missing:raise ValueError('Missing required frozen features: '+repr(missing))
    cfg['_top50']=recipe['stock_ids']
    bundle=runtime.fit(data,date,cfg,recipe['feature_schema'],recipe['selector'])
    ontime(date)
    folder.mkdir(parents=True,exist_ok=False)
    bundle.update(version=root.name+'_'+date,trained_for=date,recipe_hash=seal['config_hash'],
        training_input_as_of=audit['as_of'],training_input_snapshot=audit['snapshot_id'])
    with (folder/'bundle.joblib').open('xb') as f:joblib.dump(bundle,f)
    write(folder/'metadata.json',{**{k:v for k,v in bundle.items() if k not in ['pre','models','inner_candidates']},
        'sha256':digest(folder/'bundle.joblib'),'created_at':now().isoformat()})
    ontime(date)
    return folder/'bundle.joblib'


def predict(root,date):
    recipe,seal=verify(root);ontime(date)
    if date<recipe['earliest_session']:raise ValueError('Before third shadow preregistration window')
    parent=ROOT/recipe['parent_root']/'sessions'/date
    # Never invoke, alter, regenerate or re-seal the original paired workflow.
    commit=json.loads((parent/'COMMIT.json').read_text())
    if (parent/'LATE.json').exists() or commit['date']!=date:
        raise ValueError('Invalid parent session')
    if commit['config_hash']!=recipe['parent_config_hash'] or not commit['registered_before_deadline']:
        raise ValueError('Parent study/registration mismatch')
    if any(pd.Timestamp(commit[k])>=deadline(date) for k in ['sealed_at','created_at','data_as_of']):
        raise ValueError('Late parent session')
    for name,sha in commit['files'].items():
        if digest(parent/name)!=sha:raise ValueError('Parent session file changed: '+name)
    model=root/'models'/date/'bundle.joblib'
    meta=json.loads(model.with_name('metadata.json').read_text())
    if digest(model)!=meta['sha256']:raise ValueError('Prepared model changed')
    bundle=joblib.load(model)
    if bundle['trained_for']!=date or bundle['recipe_hash']!=seal['config_hash']:
        raise ValueError('Prepared model date/recipe differs')
    if pd.Timestamp(bundle['max_training_label_available'])>pd.Timestamp(date) or pd.Timestamp(bundle['training_end'])>=pd.Timestamp(date):
        raise ValueError('Training label leakage')
    if pd.Timestamp(bundle['training_input_as_of'])>pd.Timestamp(commit['data_as_of']):
        raise ValueError('Prepare third model before parent input snapshot')
    features=pd.read_csv(parent/'features.csv',dtype={'stock_id':str},parse_dates=['date'])
    if features.stock_id.tolist()!=recipe['stock_ids'] or not features.date.eq(pd.Timestamp(date)).all():
        raise ValueError('Inference date/stock alignment differs')
    for c in features:
        if c.endswith('__source_date') and pd.to_datetime(features[c]).dropna().gt(pd.Timestamp(date)).any():
            raise ValueError('Future feature source')
    raw=runtime.predict(bundle,features)
    if not np.isfinite(raw).all():raise ValueError('Nonfinite third shadow prediction')
    dest=root/'sessions'/date
    if dest.exists():raise FileExistsError('Third shadow session already sealed')
    work=root/'attempts'/date/now().strftime('%Y%m%dT%H%M%S%f');work.mkdir(parents=True,exist_ok=False)
    out=pd.DataFrame(dict(date=date,stock_id=features.stock_id,signal=raw,prediction=(raw>0).astype(int),
        fallback=bundle['choice']['fallback'],data_snapshot_id=commit['data_snapshot_id']))
    out.to_csv(work/'predictions.csv',index=False)
    # Preserve the actual upstream prediction bytes and shared feature receipt.
    for name in ['production/predictions.csv','shadow/predictions.csv']:
        path=work/'parent'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((parent/name).read_bytes())
    ontime(date)
    write(work/'COMMIT.json',dict(date=date,created_at=now().isoformat(),sealed_at=now().isoformat(),
        deadline=deadline(date).isoformat(),config_hash=seal['config_hash'],
        parent_commit_sha256=digest(parent/'COMMIT.json'),parent_feature_sha256=digest(parent/'features.csv'),
        shared_input_snapshot=commit['data_snapshot_id'],bundle_sha256=digest(model),choice=bundle['choice'],
        files={str(p.relative_to(work)):digest(p) for p in work.rglob('*') if p.is_file()},prospective=True))
    ontime(date);dest.parent.mkdir(parents=True,exist_ok=True);os.rename(work,dest)
    if now()>=deadline(date):
        write(dest/'LATE.json',dict(valid_prospective=False,recorded_at=now().isoformat()))
        raise ValueError('Commit crossed cutoff; excluded')
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','prepare','predict','verify'])
    p.add_argument('--study',required=True);p.add_argument('--date')
    p.add_argument('--parent',default='20261118T_new_v2')
    p.add_argument('--strategy',default='jointA_soft_blend',choices=list(selector.CONFIGS))
    p.add_argument('--research',default='20261119_selector_v2')
    a=p.parse_args()
    if any(Path(v).name!=v or v in ['.','..'] for v in [a.study,a.parent,a.research]):raise ValueError('Invalid study ID')
    root=ROOT/'artifacts/jointa_selector_shadow'/a.study
    if a.command=='freeze':print(freeze(root,ROOT/'artifacts/jointa_shadow'/a.parent,a.strategy,a.research)['version'])
    elif a.command=='verify':print(verify(root)[1])
    else:
        if not a.date:raise ValueError('--date required')
        date=pd.Timestamp(a.date).strftime('%Y-%m-%d')
        print(prepare(root,date) if a.command=='prepare' else predict(root,date))
