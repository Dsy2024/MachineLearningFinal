"""Local, append-only prospective shadow records with deadline enforcement.

This module never calls the production writer or changes a model pointer.
"""
import copy
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

from src.common import ROOT,digest,config
from src.shadow import jointa

TZ='Asia/Taipei'


def now():return pd.Timestamp(datetime.now(timezone.utc))


def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,default=str,separators=(',',':')).encode()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,default=str,allow_nan=False)


def csv(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:frame.to_csv(f,index=False)


def stamp():return now().strftime('%Y%m%dT%H%M%S%fZ')


def deadline(date):return pd.Timestamp(date,tz=TZ)+pd.Timedelta(hours=9)


def ensure_ontime(date):
    t=now()
    if t>=deadline(date):
        raise ValueError('Prediction/prepare requires the session day before 09:00 Asia/Taipei; no replay clock is accepted')


def check_ids(frame,ids,column='stock_id',binary='prediction'):
    if len(frame)!=50 or frame[column].astype(str).duplicated().any() or set(frame[column].astype(str))!=set(ids):raise ValueError('Need exactly official 50 stocks')
    if binary and not frame[binary].isin([0,1]).all():raise ValueError('Directions must be 0/1')


def freeze(root,calendar=None,min_sessions=60,window_days=180):
    if min_sessions<20:raise ValueError('At least 20 sessions required; default 60')
    jointa.w.ds.verify(root)
    bundle=joblib.load(root/'champion/model.joblib');features=bundle['features']
    start=(now().tz_convert(TZ).normalize()+pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    end=(pd.Timestamp(start)+pd.Timedelta(days=window_days-1)).strftime('%Y-%m-%d')
    dates=[]
    if calendar:
        supplied=pd.read_csv(calendar,dtype=str)
        if supplied.columns.tolist()!=['date'] or supplied.date.duplicated().any():raise ValueError('Calendar requires unique date column')
        dates=sorted(supplied.date.tolist())
        if any(str(pd.Timestamp(d).date())!=d or not start<=d<=end for d in dates):raise ValueError('All calendar dates must be future dates inside the locked observation window')
    paths=[ROOT/'src/shadow/jointa.py',ROOT/'src/shadow/workflow.py',ROOT/'src/shadow/evaluation.py',ROOT/'scripts/jointa_shadow.py',
           ROOT/'scripts/return_weighted_study.py',ROOT/'scripts/direction_strategy_study.py',ROOT/'scripts/champion_challenger.py',
           ROOT/'src/common.py',ROOT/'src/submission/pipeline.py',ROOT/'src/artifacts/paths.py',ROOT/'uv.lock']
    paths += [p for base in ['src/features','src/data','src/models','src/validation'] for p in (ROOT/base).rglob('*.py')]
    contract={str(p.relative_to(ROOT)):digest(p) for p in paths}
    recipe=dict(version='expanded_blend_jointA_v1_'+root.name,created_at=now().isoformat(),
        architecture='expanded EN market mean + inner-selected convex blend of EN/weighted-classifier stock residuals',
        original_elastic_params=[dict(alpha=.0001329291894316216,l1_ratio=.9056428757689244),dict(alpha=.001570297088405539,l1_ratio=.5887926357773329)],
        expanded_alpha_factors=[1.,.5,.2,.1,.05],expanded_l1=[.5887926357773329,.2,.9],anchor_alpha=.001570297088405539,
        stock_slots=jointa.SLOTS,stock_hyper_trials=2,blend_weights=jointa.BLEND_WEIGHTS,seed=42,training_days=504,inner_days=60,
        selection='native base hyperparameters: full inner official score; stock calibration: early half; JointA rule: later half; strict score gain + fewer all-Down vs original refit',
        tie_break='score tolerance 1e-12, fewer all-Down, then original catalog order',threshold=0.,
        stock_calibration='centered return on centered probability; slope [0,.1]',
        fallback='original EN refit at cutoff; not necessarily identical to fixed production champion',
        preprocessing='training-only median imputer/add_indicator/keep_empty_features, StandardScaler, stock OneHotEncoder(handle_unknown=ignore)',
        base_config=bundle['config'],feature_schema=features,feature_schema_hash=canonical(features),
        champion_version=bundle['version'],champion_sha256=digest(root/'champion/model.joblib'),
        production_pointer_sha256=digest(ROOT/'artifacts/models/current.json'),production_config_sha256=digest(ROOT/'configs/default.json'),
        stock_ids=list(map(str,json.loads((ROOT/'fin_pred_data/data/info.json').read_text())['Top50@Y'])),code_contract=contract,
        packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','lightgbm','xgboost-cpu','joblib','optuna','scipy','threadpoolctl']},
        prospective=dict(start=start,end=end,min_sessions=min_sessions,max_sessions=60 if min_sessions<=60 else min_sessions,
            complete_schedule=bool(calendar),calendar_dates=dates,schedule_mode='fixed official calendar' if calendar else 'pre-registered official templates; incomplete calendar blocks promotion',
            block=5,bootstrap_samples=5000,seed=42,confidence=.95,min_regime_sessions=10,
            criteria='full due-session coverage; >=min_sessions; positive paired mean and bootstrap lower bound; lower all-Down; nonnegative paired mean in both EN-predicted regimes with >=10 each; leave-one-out mean >0; largest absolute day <=25% of total absolute paired changes',
            recommendations=['KEEP_CHAMPION','CONTINUE_SHADOW_EVALUATION','PROMOTION_RECOMMENDED'],automatic_promotion=False))
    write(root/'recipe.json',recipe);write(root/'seal.json',dict(config_hash=canonical(recipe),code_version=canonical(contract),feature_schema_hash=canonical(features)))
    for p in paths:
        target=root/'frozen_code'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    write(root/'feature_schema.json',features)
    return recipe


def verify(root):
    recipe=json.loads((root/'recipe.json').read_text());seal=json.loads((root/'seal.json').read_text())
    if canonical(recipe)!=seal['config_hash']:raise ValueError('Frozen recipe changed')
    for name,sha in recipe['code_contract'].items():
        if digest(ROOT/name)!=sha:raise ValueError('Frozen runtime code changed: '+name)
    if digest(ROOT/'artifacts/models/current.json')!=recipe['production_pointer_sha256'] or digest(ROOT/'configs/default.json')!=recipe['production_config_sha256']:raise ValueError('Production pointer/config differs from frozen comparator')
    from src.submission.pipeline import load_bundle
    b,file=load_bundle(config())
    if b['version']!=recipe['champion_version'] or digest(file)!=recipe['champion_sha256'] or digest(root/'champion/model.joblib')!=recipe['champion_sha256']:raise ValueError('Champion identity changed')
    for name,version in recipe['packages'].items():
        if importlib.metadata.version(name)!=version:raise ValueError('Runtime package changed: '+name)
    return recipe,seal


def register(root,date,template):
    recipe,seal=verify(root);frame=pd.read_csv(template,dtype=str,encoding='utf-8-sig',keep_default_na=False)
    if frame.columns.tolist()!=['id',date]:raise ValueError('Template date/header mismatch')
    check_ids(frame,recipe['stock_ids'],'id',None)
    path=root/'registrations'/f'{date}.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['template_sha256']!=digest(template):raise ValueError('Session already registered with another template')
        return old
    p=recipe['prospective'];in_window=p['start']<=date<=p['end']
    if in_window and p['complete_schedule'] and date not in p['calendar_dates']:raise ValueError('Date outside frozen session calendar')
    if date>p['end']:raise ValueError('Session outside frozen observation window')
    target=root/'templates'/f'{date}.csv';target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as f:f.write(Path(template).read_bytes())
    record=dict(date=date,registered_at=now().isoformat(),deadline=deadline(date).isoformat(),template_sha256=digest(target),
        stock_ids=frame.id.tolist(),registered_before_deadline=bool(now()<deadline(date)),in_observation_window=in_window,config_hash=seal['config_hash'])
    write(path,record);return record


def mark_missing(root,date,reason):
    record=dict(date=date,recorded_at=now().isoformat(),reason=reason,status='MISSING_PROSPECTIVE_PREDICTION',prediction_created=False)
    write(root/'missing'/date/(stamp()+'.json'),record)
    return record


def capture(root,date,inference=False):
    """Same production feature code/rules, own append-only raw store, one as-of."""
    recipe,_=verify(root);ensure_ontime(date)
    cfg=copy.deepcopy(recipe['base_config']);cfg['artifacts']=str(root/'live/data');cfg['reports']=str(root/'live/diagnostics')
    cfg['submission_dir']=str(root/'unused_submission_writer');cfg['template']=str(root/'templates'/f'{date}.csv')
    cfg.pop('_snapshot_id',None);cfg.pop('_skip_scan',None);cfg.pop('_as_of',None)
    from src.data.versioned import load_versioned
    _,_,audit,info=load_versioned(cfg)
    if pd.Timestamp(audit['as_of'])>=deadline(date):raise ValueError('Input scan missed deadline')
    if set(info['Top50@Y'])!=set(recipe['stock_ids']):raise ValueError('Official universe changed')
    cfg['_snapshot_id']=audit['snapshot_id'];cfg['_skip_scan']=True
    if inference:cfg['_inference_only']=True
    from src.features.pipeline import cached,columns
    data,audit,info=cached(cfg,date)
    if columns(data,'F')!=recipe['feature_schema']:raise ValueError('Feature schema/order changed')
    ensure_ontime(date)
    return data,audit,info,cfg


def prepare(root,date):
    recipe,seal=verify(root);ensure_ontime(date)
    if not (root/'registrations'/f'{date}.json').exists():raise ValueError('Register official session template first')
    data,audit,info,cfg=capture(root,date)
    cfg['_top50']=recipe['stock_ids']
    bundle=jointa.fit(data,date,cfg,recipe['feature_schema']);ensure_ontime(date)
    version=recipe['version']+'_'+stamp();folder=root/'models'/date/version;folder.mkdir(parents=True,exist_ok=False)
    bundle.update(version=version,recipe_hash=seal['config_hash'],trained_for=date,training_input_snapshot=audit['snapshot_id'],training_input_as_of=audit['as_of'])
    with (folder/'bundle.joblib').open('xb') as f:joblib.dump(bundle,f)
    receipt={k:v for k,v in bundle.items() if k not in ['pre','models']}
    receipt.update(created_at=now().isoformat(),bundle_sha256=digest(folder/'bundle.joblib'))
    ensure_ontime(date);write(folder/'metadata.json',receipt)
    return folder/'bundle.joblib'


def prediction_frame(ids,date,signal,version,config_hash,snapshot,created,training_end,training_cutoff,fallback=False):
    result=pd.DataFrame(dict(date=date,stock_id=ids,score=np.asarray(signal),threshold=0.,prediction=(np.asarray(signal)>0).astype(int)))
    result['model_version']=version;result['config_hash']=config_hash;result['data_snapshot_id']=snapshot
    result['created_at']=created;result['training_end']=training_end;result['training_cutoff']=training_cutoff;result['fallback']=fallback
    return result


def commit(root,date,registration,features,audit,champion,bundle,bundle_file):
    """Compute both on identical rows, then exclusively seal before deadline."""
    recipe,seal=verify(root);ensure_ontime(date)
    if (root/'sessions'/date).exists():raise FileExistsError('A sealed prediction already exists for this session')
    check_ids(features,recipe['stock_ids'],binary=None)
    if features.stock_id.tolist()!=registration['stock_ids']:raise ValueError('Template/features stock order differs')
    if pd.Timestamp(audit['as_of'])>=deadline(date):raise ValueError('Snapshot is after cutoff')
    if bundle['trained_for']!=date or bundle['recipe_hash']!=seal['config_hash']:raise ValueError('Prepared model session/recipe mismatch')
    if pd.Timestamp(bundle['max_training_label_available'])>pd.Timestamp(date) or pd.Timestamp(bundle['training_end'])>=pd.Timestamp(date):raise ValueError('Model includes unavailable session labels')
    if pd.Timestamp(bundle['training_input_as_of'])>pd.Timestamp(audit['as_of']):raise ValueError('Inference snapshot predates model inputs')
    sources=[c for c in features if c.endswith('__source_date')]
    for c in sources:
        source=pd.to_datetime(features[c])
        if source.dropna().gt(pd.Timestamp(date)).any():raise ValueError('Future feature source date')
    # This is the same native regression decision as the production pipeline.
    champ=champion['models']['elastic'].predict(features[champion['features']+['stock_id']])
    shadow,components=jointa.predict(bundle,features)
    if not np.isfinite(champ).all():raise ValueError('Nonfinite champion signal')
    created=now().isoformat();work=root/'attempts'/date/stamp();work.mkdir(parents=True,exist_ok=False)
    try:
        primary=prediction_frame(registration['stock_ids'],date,champ,champion['version'],seal['config_hash'],audit['snapshot_id'],created,champion['training_end'],champion['label_cutoff'])
        challenger=prediction_frame(registration['stock_ids'],date,shadow,bundle['version'],seal['config_hash'],audit['snapshot_id'],created,bundle['training_end'],bundle['training_cutoff'],bundle['choice']['fallback'])
        check_ids(primary,recipe['stock_ids']);check_ids(challenger,recipe['stock_ids'])
        csv(work/'production/predictions.csv',primary);csv(work/'shadow/predictions.csv',challenger)
        submission=work/'production'/f'submission_{date}.csv'
        with submission.open('xb') as out:
            out.write(pd.DataFrame({'id':registration['stock_ids'],date:primary.prediction}).to_csv(index=False).encode('utf-8-sig'))
        keep=['date','stock_id']+recipe['feature_schema']+sources
        csv(work/'features.csv',features[list(dict.fromkeys(keep))])
        from src.features.freshness import summarize_freshness
        csv(work/'feature_freshness.csv',summarize_freshness(features))
        csv(work/'shadow/components.csv',pd.DataFrame(dict(stock_id=registration['stock_ids'],**components)))
        write(work/'input_snapshot.json',audit)
        write(work/'model_metadata.json',dict(bundle_file=str(Path(bundle_file).relative_to(root)),bundle_sha256=digest(bundle_file),
            model_version=bundle['version'],selected_params=bundle['selected_params'],choice=bundle['choice'],
            training_input_snapshot=bundle['training_input_snapshot'],training_input_as_of=bundle['training_input_as_of'],training_end=bundle['training_end'],
            max_training_label_available=bundle['max_training_label_available'],training_cutoff=bundle['training_cutoff'],
            champion_version=champion['version'],champion_sha256=recipe['champion_sha256']))
        files={str(p.relative_to(work)):digest(p) for p in work.rglob('*') if p.is_file()}
        metadata=dict(date=date,created_at=created,sealed_at=now().isoformat(),deadline=deadline(date).isoformat(),
            config_hash=seal['config_hash'],recipe_version=recipe['version'],data_snapshot_id=audit['snapshot_id'],data_as_of=audit['as_of'],
            feature_sha256=files['features.csv'],template_sha256=registration['template_sha256'],
            registered_before_deadline=registration['registered_before_deadline'],files=files,
            regime='positive_EN_market' if float(np.mean(components['expanded_refit']))>0 else 'nonpositive_EN_market',
            primary_is_pinned_champion=True,shadow_is_submission=False,local_clock_audit_only=True)
        ensure_ontime(date);write(work/'COMMIT.json',metadata);ensure_ontime(date)
        destination=root/'sessions'/date;destination.parent.mkdir(parents=True,exist_ok=True)
        os.rename(work,destination)  # nonempty existing session cannot be replaced
        if now()>=deadline(date):
            write(destination/'LATE.json',dict(observed_at=now().isoformat(),valid_prospective=False))
            raise ValueError('Final commit crossed deadline; record retained but excluded')
        return destination
    except Exception as error:
        if work.exists():write(work/'FAILED.json',dict(error=str(error),recorded_at=now().isoformat(),valid_prospective=False))
        if now()>=deadline(date):mark_missing(root,date,'processing did not finish before cutoff')
        raise


def predict(root,date,template,bundle_file=None):
    recipe,_=verify(root);registration=register(root,date,template)
    if (root/'sessions'/date).exists():raise FileExistsError('Session already sealed; never overwrite or backfill it')
    if now()>=deadline(date):return mark_missing(root,date,'deadline passed; retrospective shadow generation refused')
    ensure_ontime(date)
    if bundle_file is None:
        choices=sorted((root/'models'/date).glob('*/metadata.json'))
        if not choices:raise ValueError('No prepared model; run prepare before prediction')
        bundle_file=choices[0].parent/'bundle.joblib'
    bundle_file=Path(bundle_file).resolve()
    if not bundle_file.is_relative_to(root.resolve()/'models'):raise ValueError('Prepared model must belong to this study')
    meta=json.loads(bundle_file.with_name('metadata.json').read_text())
    if digest(bundle_file)!=meta['bundle_sha256'] or pd.Timestamp(meta['created_at'])>=deadline(date):raise ValueError('Invalid/late prepared model')
    bundle=joblib.load(bundle_file);data,audit,info,cfg=capture(root,date,True)
    target=data.loc[data.date.eq(pd.Timestamp(date))].set_index('stock_id').loc[registration['stock_ids']].reset_index()
    if target['price__source_date'].isna().any() or target['price__stale'].any():raise ValueError('Missing/stale legal price history')
    for c in cfg['quality']['required_features']:
        if c not in target or target[c].isna().any():raise ValueError('Missing required feature '+c)
    from src.features.freshness import META_SUFFIXES
    quality=[c for c in recipe['feature_schema'] if not c.endswith(META_SUFFIXES+('__stale','__missing_fraction','__age_days'))]
    if target[quality].isna().mean(axis=1).gt(cfg['quality']['max_missing_feature_fraction']).any():raise ValueError('Too many missing model inputs')
    champion=joblib.load(root/'champion/model.joblib')
    return commit(root,date,registration,target,audit,champion,bundle,bundle_file)


def verify_session(root,date):
    recipe,seal=verify(root);folder=root/'sessions'/date;meta=json.loads((folder/'COMMIT.json').read_text())
    if (folder/'LATE.json').exists():raise ValueError('Final commit crossed deadline')
    if meta['date']!=date or meta['config_hash']!=seal['config_hash']:raise ValueError('Session recipe/date mismatch')
    for field in ['created_at','sealed_at','data_as_of']:
        if pd.Timestamp(meta[field])>=deadline(date):raise ValueError('Late saved prediction or data')
    if pd.Timestamp(meta['created_at'])<pd.Timestamp(recipe['created_at']):raise ValueError('Prediction predates frozen recipe')
    if not meta['registered_before_deadline']:raise ValueError('Late session registration')
    registration=json.loads((root/'registrations'/f'{date}.json').read_text())
    if pd.Timestamp(registration['registered_at'])>=deadline(date):raise ValueError('Late registration receipt')
    for name,sha in meta['files'].items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or digest(p)!=sha:raise ValueError('Saved session file changed: '+name)
    features=pd.read_csv(folder/'features.csv',dtype={'stock_id':str})
    check_ids(features,recipe['stock_ids'],binary=None)
    if features.stock_id.tolist()!=registration['stock_ids']:raise ValueError('Feature stock order differs')
    for model in ['production','shadow']:
        p=pd.read_csv(folder/model/'predictions.csv',dtype={'stock_id':str})
        check_ids(p,recipe['stock_ids'])
        if p.stock_id.tolist()!=registration['stock_ids'] or not p.date.eq(date).all():raise ValueError('Stock order/date mismatch')
        if not p.data_snapshot_id.eq(meta['data_snapshot_id']).all() or not p.config_hash.eq(seal['config_hash']).all():raise ValueError('Prediction provenance mismatch')
        if not np.isfinite(p[['score','threshold']]).all().all() or not np.array_equal(p.prediction,(p.score>p.threshold).astype(int)):raise ValueError('Prediction conversion mismatch')
        if (pd.to_datetime(p.created_at)>=deadline(date)).any():raise ValueError('Late prediction timestamp')
    champion=joblib.load(root/'champion/model.joblib');p=pd.read_csv(folder/'production/predictions.csv')
    expected=champion['models']['elastic'].predict(features[champion['features']+['stock_id']])
    np.testing.assert_allclose(p.score,expected,atol=1e-12,rtol=0);np.testing.assert_array_equal(p.prediction,expected>0)
    submission=pd.read_csv(folder/'production'/f'submission_{date}.csv',dtype={'id':str})
    if submission.columns.tolist()!=['id',date] or submission.id.tolist()!=registration['stock_ids']:raise ValueError('Champion submission schema mismatch')
    np.testing.assert_array_equal(submission[date],p.prediction)
    modelmeta=json.loads((folder/'model_metadata.json').read_text());bundle_file=root/modelmeta['bundle_file']
    if not bundle_file.resolve().is_relative_to(root.resolve()/'models'):raise ValueError('Prepared model path escaped study')
    if digest(bundle_file)!=modelmeta['bundle_sha256']:raise ValueError('Prepared bundle changed')
    if pd.Timestamp(modelmeta['max_training_label_available'])>pd.Timestamp(date) or pd.Timestamp(modelmeta['training_end'])>=pd.Timestamp(date):raise ValueError('Unavailable training labels')
    if pd.Timestamp(modelmeta['training_input_as_of'])>pd.Timestamp(meta['data_as_of']):raise ValueError('Model input snapshot is newer than inference')
    return meta
