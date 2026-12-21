"""Opt-in daily comparison, preserving all frozen sources and production defaults."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from src.common import digest
from src.shadow import jointa,selector_runtime
from src.shadow import workflow

PARENT=ROOT/'artifacts/jointa_shadow/20261118T_new_v2'
SOFT=ROOT/'artifacts/jointa_selector_shadow/20261119_soft_blend_optional_v1'


def now():return pd.Timestamp.now(tz='Asia/Taipei')
def deadline(date):return pd.Timestamp(date+' 09:00',tz='Asia/Taipei')
def ontime(date):
    if now()>=deadline(date):
        raise ValueError('Finish before 09:00 Asia/Taipei on the prediction date')


def training_cutoff(date,as_of):
    actual=pd.Timestamp(as_of)
    if actual.tzinfo is None:raise ValueError('Snapshot as_of must have a timezone')
    day=actual.tz_convert('Asia/Taipei').tz_localize(None).normalize()
    return min(pd.Timestamp(date),day).strftime('%Y-%m-%d')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,default=str)


def summarize_models(signals,versions=None):
    result={}
    for name,raw in signals.items():
        raw=np.asarray(raw,float)
        if raw.ndim!=1 or not len(raw) or not np.isfinite(raw).all():
            raise ValueError('Expected finite one-dimensional raw scores')
        up=int((raw>0).sum())
        result[name]=dict(model_version=(versions or {}).get(name),up=up,down=len(raw)-up,total=len(raw),threshold=0.,
            raw_score_min=float(raw.min()),raw_score_mean=float(raw.mean()),raw_score_max=float(raw.max()),raw_score_std=float(raw.std()),
            official_score=None,accuracy=None,predictions_csv=name+'_predictions.csv',submission_csv=name+'_submission.csv')
    return result


def label_selection_scores(summary):
    """Keep selector validation, raw forecasts and realized scores distinct."""
    for name,key in [('jointa','jointa_choice'),('soft_blend','soft_blend_choice')]:
        choice=summary.get(key,{})
        score=choice.get('score')
        if score is None and choice.get('fallback'):
            score=choice.get('inner_original_score')
        summary['models'][name]['inner_validation_score']=score
    champion=summary['models']['champion']
    champion['inner_validation_score']=None
    champion['inner_validation_score_reason']='Fixed champion did not participate in this inner selection. Its training period overlaps the current inner window; do not report an in-sample score as comparable validation.'
    summary['score_definitions']=dict(
        inner_validation_score='Historical inner selection score; not the predicted day realized score and not a score of the final full-refit model on an independent test.',
        raw_score_mean='Mean predicted return across the target stocks; not realized performance.',
        official_score='Realized score on the prediction date, available only after ground truth evaluation.')
    return summary


def latest_summary(folder,summary):
    """Mutable analysis view; never modify a sealed forecast or its COMMIT."""
    import uuid
    path=folder/'summary.json'
    if path.exists():
        backup=folder/'summary_history'/(now().strftime('%Y%m%dT%H%M%S%f')+'_'+uuid.uuid4().hex+'.json')
        backup.parent.mkdir(parents=True,exist_ok=True)
        with backup.open('xb') as f:f.write(path.read_bytes())
    temp=folder/('.summary_'+uuid.uuid4().hex+'.tmp')
    write(temp,summary);os.replace(temp,path)


def contracts():
    import importlib.util
    spec=importlib.util.spec_from_file_location('optional_soft_contract',ROOT/'scripts/selector_shadow.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    parent,parent_seal=workflow.verify(PARENT)
    soft,soft_seal=module.verify(SOFT)
    if soft['selector']['rule']!='soft' or soft['parent_root']!=str(PARENT.relative_to(ROOT)):
        raise ValueError('Unexpected soft strategy/parent')
    return parent,parent_seal,soft,soft_seal


def register(root,date,template):
    if now()>=deadline(date):raise ValueError('Registration deadline passed')
    parent,ps,soft,ss=contracts()
    if date<soft['earliest_session']:raise ValueError('Before frozen Soft Blend observation window')
    frame=pd.read_csv(template,dtype=str,encoding='utf-8-sig',keep_default_na=False)
    workflow.check_ids(frame,parent['stock_ids'],'id',None)
    if frame.columns.tolist()!=['id',date]:raise ValueError('Official template date mismatch')
    folder=root/date;folder.mkdir(parents=True,exist_ok=False)
    (folder/'official_template.csv').write_bytes(template.read_bytes())
    recipe=dict(date=date,registered_at=now().isoformat(),deadline=deadline(date).isoformat(),
        parent_recipe=parent['version'],parent_recipe_hash=ps['config_hash'],
        soft_recipe=soft['version'],soft_recipe_hash=ss['config_hash'],
        template_sha256=digest(template),stock_ids=frame.id.tolist(),
        runner_sha256=digest(__file__),feature_schema_sha256=workflow.canonical(parent['feature_schema']),
        alignment='Frozen ordered 906 required features only; extra numeric candidates ignored',
        output_role='opt-in paired research; production pointer and old shadow ledgers untouched')
    write(folder/'registration.json',recipe)
    return folder


def aligned_target(data,date,ids,names):
    if len(names)!=len(set(names)) or data.columns.duplicated().any():raise ValueError('Duplicate feature schema')
    missing=set(names)-set(data)
    if missing:raise ValueError('Missing required features: '+repr(sorted(missing)))
    rows=data.loc[data.date.eq(pd.Timestamp(date))]
    if rows.stock_id.duplicated().any():raise ValueError('Duplicate target stock')
    target=rows.set_index('stock_id').loc[ids].reset_index()
    workflow.check_ids(target,ids,binary=None)
    if np.isinf(target[names].to_numpy(float)).any():raise ValueError('Infinite feature')
    for c in target:
        if c.endswith('__source_date') and pd.to_datetime(target[c]).dropna().gt(pd.Timestamp(date)).any():
            raise ValueError('Future source date')
    return target


def run(root,date):
    ontime(date)
    parent,ps,soft,ss=contracts();folder=root/date
    registration=json.loads((folder/'registration.json').read_text())
    if registration['runner_sha256']!=digest(__file__) or registration['parent_recipe_hash']!=ps['config_hash'] or registration['soft_recipe_hash']!=ss['config_hash']:
        raise ValueError('Registration source/config changed')
    if pd.Timestamp(registration['registered_at'])>=deadline(date):raise ValueError('Late registration')
    if digest(folder/'official_template.csv')!=registration['template_sha256']:raise ValueError('Template changed')
    if (folder/'STARTED.json').exists():raise FileExistsError('Run already started; never overwrite')
    write(folder/'STARTED.json',dict(started_at=now().isoformat()))
    cfg=copy.deepcopy(parent['base_config']);cfg['artifacts']=str(folder/'private_data')
    for k in ['_snapshot_id','_skip_scan','_as_of']:cfg.pop(k,None)
    from src.features.pipeline import cached,columns
    print('Capturing common latest legal data; building full training/inference matrix',flush=True)
    data,audit,info=cached(cfg,date);ontime(date)
    if pd.Timestamp(audit['as_of'])>=deadline(date):raise ValueError('Late data snapshot')
    if pd.Timestamp(audit['as_of'])>now():raise ValueError('Future data snapshot')
    fit_date=training_cutoff(date,audit['as_of'])
    ids=registration['stock_ids'];names=parent['feature_schema']
    if set(info['Top50@Y'])!=set(ids):raise ValueError('Official universe differs')
    target=aligned_target(data,date,ids,names)
    if target['price__source_date'].isna().any() or target['price__stale'].any():raise ValueError('Missing/stale price history')
    from src.features.freshness import META_SUFFIXES,summarize_freshness
    quality=[c for c in names if not c.endswith(META_SUFFIXES+('__stale','__missing_fraction','__age_days'))]
    if (target[quality].isna().mean(axis=1)>cfg['quality']['max_missing_feature_fraction']).any():raise ValueError('Excess missing features')
    for c in cfg['quality']['required_features']:
        if target[c].isna().any():raise ValueError('Missing required feature '+c)
    cfg['_top50']=ids
    print('Preparing Frozen JointA strict with fresh inner selection',flush=True)
    strict=jointa.fit(data,fit_date,cfg,names);ontime(date)
    print('Preparing Soft Blend with fresh inner selection',flush=True)
    blend=selector_runtime.fit(data,fit_date,cfg,names,soft['selector']);ontime(date)
    for bundle in [strict,blend]:
        if pd.Timestamp(bundle['training_end'])>=pd.Timestamp(fit_date) or pd.Timestamp(bundle['max_training_label_available'])>pd.Timestamp(fit_date):
            raise ValueError('Unavailable training labels')
    strict_raw,_=jointa.predict(strict,target)
    soft_raw=selector_runtime.predict(blend,target)
    champion=joblib.load(PARENT/'champion/model.joblib')
    champ_raw=champion['models']['elastic'].predict(target[names+['stock_id']])
    work=folder/'attempt';work.mkdir(exist_ok=False)
    for name,bundle in [('jointa',strict),('soft_blend',blend)]:
        bundle.update(trained_for=date,version=name+'_'+date+'_'+folder.parent.name)
        with (work/(name+'_bundle.joblib')).open('xb') as f:joblib.dump(bundle,f)
        write(work/(name+'_model_metadata.json'),{k:v for k,v in bundle.items() if k not in ['pre','models','inner_candidates']})
    for name,raw in [('jointa',strict_raw),('soft_blend',soft_raw),('champion',champ_raw)]:
        if not np.isfinite(raw).all():raise ValueError('Nonfinite predictions')
        signal=pd.DataFrame(dict(date=date,stock_id=ids,model=name,score=raw,threshold=0.,prediction=(raw>0).astype(int)))
        signal.to_csv(work/(name+'_predictions.csv'),index=False)
        pd.DataFrame({'id':ids,date:signal.prediction}).to_csv(work/(name+'_submission.csv'),index=False,encoding='utf-8-sig')
    comparison=pd.DataFrame(dict(stock_id=ids,jointa_score=strict_raw,soft_blend_score=soft_raw,
        jointa_prediction=(strict_raw>0).astype(int),soft_blend_prediction=(soft_raw>0).astype(int)))
    comparison['same_direction']=comparison.jointa_prediction.eq(comparison.soft_blend_prediction)
    comparison.to_csv(work/'direction_comparison.csv',index=False)
    source_cols=[c for c in target if c.endswith('__source_date')]
    target[['date','stock_id']+names+source_cols].to_csv(work/'features.csv',index=False)
    summarize_freshness(target).to_csv(work/'freshness.csv',index=False)
    write(work/'input_snapshot.json',audit)
    summary=dict(date=date,jointa_up=int((strict_raw>0).sum()),soft_blend_up=int((soft_raw>0).sum()),
        champion_up=int((champ_raw>0).sum()),champion_down=int((champ_raw<=0).sum()),
        jointa_down=int((strict_raw<=0).sum()),soft_blend_down=int((soft_raw<=0).sum()),
        models=summarize_models(dict(jointa=strict_raw,soft_blend=soft_raw,champion=champ_raw),
            dict(jointa=strict['version'],soft_blend=blend['version'],champion=champion.get('version'))),
        training_cutoff=fit_date,input_as_of=audit['as_of'],
        same_direction=int(comparison.same_direction.sum()),different_direction=int((~comparison.same_direction).sum()),
        jointa_choice=strict['choice'],soft_blend_choice=blend['choice'],
        price_source_dates=sorted(target['price__source_date'].dropna().astype(str).unique()),
        ignored_extra_numeric_candidates=sorted(set(columns(data,'F'))-set(names)),
        status='PENDING_GROUND_TRUTH_NO_ACCURACY_OR_SCORE_YET')
    label_selection_scores(summary)
    write(work/'summary.json',summary)
    ontime(date)
    write(work/'COMMIT.json',dict(date=date,sealed_at=now().isoformat(),deadline=deadline(date).isoformat(),
        common_snapshot_id=audit['snapshot_id'],snapshot_as_of=audit['as_of'],
        registration_sha256=digest(folder/'registration.json'),runner_sha256=digest(__file__),
        champion_sha256=digest(PARENT/'champion/model.joblib'),
        files={str(p.relative_to(work)):digest(p) for p in work.rglob('*') if p.is_file()},
        valid_prospective=True,old_shadow_ledgers_changed=False,production_pointer_changed=False))
    ontime(date);os.rename(work,folder/'sealed')
    if now()>=deadline(date):
        write(folder/'sealed/LATE.json',dict(valid_prospective=False,observed_at=now().isoformat()))
        raise ValueError('Late commit; excluded')
    latest_summary(folder,dict(summary,sealed_summary='sealed/summary.json',analysis_updated_at=now().isoformat()))
    print(json.dumps(summary,ensure_ascii=False,indent=2,default=str));print(folder/'sealed')
    return folder/'sealed'


def evaluate(root,date,market):
    if now()<pd.Timestamp(date+' 13:30',tz='Asia/Taipei'):
        raise ValueError('Wait until market close and official adjusted OHLC are available')
    folder=root/date/'sealed'
    commit=json.loads((folder/'COMMIT.json').read_text())
    if (folder/'LATE.json').exists() or pd.Timestamp(commit['sealed_at'])>=deadline(date):
        raise ValueError('Late prediction is not valid prospective evidence')
    for name,sha in commit['files'].items():
        if digest(folder/name)!=sha:raise ValueError('Saved prediction/input changed: '+name)
    if digest(root/date/'registration.json')!=commit['registration_sha256']:
        raise ValueError('Registration changed')
    from scripts.evaluate_saved_prediction import run as score_saved
    import contextlib,io
    output=ROOT/'reports/daily_comparison'/root.name/(date+'_'+now().strftime('%Y%m%dT%H%M%S%f'))
    output.mkdir(parents=True,exist_ok=False)
    metrics=[];evaluations={}
    for model in ['jointa','soft_blend','champion']:
        with contextlib.redirect_stdout(io.StringIO()):
            score_saved(folder/(model+'_predictions.csv'),market,date,output/model)
        summary=json.loads((output/model/'summary.json').read_text())
        evaluations[model]=summary
        metrics.append(dict(model=model,score=summary['official_score'],accuracy=summary['accuracy'],
            correct=summary['correct'],up=summary['prediction_up'],down=summary['prediction_down']))
    frame=pd.DataFrame(metrics);frame.to_csv(output/'comparison.csv',index=False)
    combined=json.loads((folder/'summary.json').read_text())
    signals={name:pd.read_csv(folder/(name+'_predictions.csv')).score.to_numpy() for name in evaluations}
    versions={name:json.loads((folder/(name+'_model_metadata.json')).read_text()).get('version')
              for name in ['jointa','soft_blend']}
    versions['champion']=json.loads((PARENT/'recipe.json').read_text())['champion_version']
    combined['models']=summarize_models(signals,versions)
    label_selection_scores(combined)
    for name,values in evaluations.items():
        combined['models'][name].update(official_score=values['official_score'],accuracy=values['accuracy'],correct=values['correct'],
            provided_label_mismatches=values['provided_label_mismatches'])
        combined[name+'_up']=values['prediction_up'];combined[name+'_down']=values['prediction_down']
    actual=evaluations['jointa']
    combined.update(actual_up=actual['actual_up'],actual_down=actual['actual_down'],actual_flat=actual['actual_flat'],
        status='EVALUATED_WITH_GROUND_TRUTH',analysis_updated_at=now().isoformat(),
        evaluation_report=str(output.relative_to(ROOT)),sealed_summary='sealed/summary.json',
        sealed_commit_sha256=digest(folder/'COMMIT.json'))
    write(output/'summary.json',combined)
    latest_summary(root/date,combined)
    text='# '+date+'：同一輸入的每日比較\n\n'
    text+='| Model | Official Score | Accuracy | Correct | Up / Down |\n| --- | --- | --- | --- | --- |\n'
    for row in frame.itertuples():text+=f'| {row.model} | {row.score:.10f} | {row.accuracy:.2%} | {row.correct}/50 | {row.up}/{row.down} |\n'
    text+='\n僅代表此交易日的表現，不足以認定長期最佳模型；沒有自動切換或上傳submission。原predictions未重新產生，ground truth來源SHA保存在各模型summary.json。\n'
    (output/'REPORT.md').write_text(text)
    print(frame.to_string(index=False));print(output/'REPORT.md')
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','run','evaluate'])
    p.add_argument('--date',required=True);p.add_argument('--template',type=Path)
    p.add_argument('--market',type=Path)
    p.add_argument('--study',default='jointa_soft_daily_v1');v=p.parse_args()
    if Path(v.study).name!=v.study or v.study in ['.','..']:raise ValueError('Invalid study ID')
    date=pd.Timestamp(v.date).strftime('%Y-%m-%d');root=ROOT/'artifacts/daily_comparison'/v.study
    if v.command=='register':
        if not v.template:raise ValueError('--template required')
        print(register(root,date,v.template.resolve()))
    elif v.command=='run':run(root,date)
    else:
        if not v.market:raise ValueError('--market required; official final market CSV directory')
        evaluate(root,date,v.market.resolve())
