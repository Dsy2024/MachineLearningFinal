"""Template-driven submission, separated model fitting and daily inference."""
import json
import hashlib
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.common import digest, json_write, path, provenance
from src.features.pipeline import cached, columns
from src.models.registry import directions, fit, make_model, signal, training_rows
from src.validation.backtest import ensemble_inner, tune


def template(cfg, date):
    if cfg.get('version_store',{}).get('enabled'):
        from src.data.versioned import selected_template
        return selected_template(cfg,date)[0]
    file = path(cfg, 'template')
    if not file.exists():
        raise FileNotFoundError(f'Official sample_submission required: {file}')
    x = pd.read_csv(file, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    # This explicit adapter implements the inspected official id,date-column schema.
    # Any different template requires a new reviewed adapter, never heuristics.
    if x.columns.tolist() != ['id', pd.Timestamp(date).strftime('%Y-%m-%d')]:
        raise ValueError(f'Template must have exactly id,{date}; got {x.columns.tolist()}')
    if len(x) != 50 or x.id.eq('').any() or x.id.duplicated().any():
        raise ValueError('Template requires exactly 50 unique nonempty IDs')
    return x


def validate(file, cfg, date, ids=None):
    expected = template(cfg, date)
    if ids is None:
        from src.data.pipeline import universe
        ids = universe(cfg)['Top50@Y']
    if set(expected.id) != set(ids):
        raise ValueError('Template stocks differ from official Top50')
    saved = pd.read_csv(file, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    if saved.columns.tolist() != expected.columns.tolist() or saved.shape != expected.shape:
        raise ValueError('Submission schema/shape differs from template')
    if saved.id.tolist() != expected.id.tolist() or saved.id.duplicated().any():
        raise ValueError('Submission stock IDs/order differ from template')
    if not saved.iloc[:, 1].isin(['0', '1']).all():
        raise ValueError('Submission predictions must be exactly 0 or 1')
    return dict(rows=len(saved), up=int(saved.iloc[:, 1].eq('1').sum()),
                down=int(saved.iloc[:, 1].eq('0').sum()), file=str(file), sha256=digest(file))


def train(cfg, date):
    date = pd.Timestamp(date)
    if cfg.get('version_store',{}).get('enabled'):
        cfg = freeze_inputs(cfg,date,training=True)
    data, audit, info = cached(cfg, date)
    features = columns(data, cfg['feature_set'])
    train_data = training_rows(data, date, cfg)
    models, params, inner, details = {}, {}, {}, {}
    folder = path(cfg, 'artifacts')/'models'
    folder.mkdir(parents=True, exist_ok=True)
    # Deployable selection uses ONLY the historical inner interval; outer result
    # files and old exploratory winners are deliberately never read here.
    with threadpool_limits(limits=cfg['n_jobs']):
        for name in cfg['models']:
            spec = dict(cache=audit['cache_key'], date=str(date), name=name, features=features,
                        seed=cfg['seed'], trials=cfg['trials'], window=cfg['training_days'],
                        inner_days=cfg['inner_days'], jobs=cfg['n_jobs'],
                        code=digest(__file__)+digest(__import__('src.models.registry', fromlist=['']).__file__)
                             +digest(__import__('src.validation.backtest', fromlist=['']).__file__))
            key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            checkpoint = path(cfg, 'artifacts')/'train_cache'/f'{key}.joblib'
            if checkpoint.exists():
                models[name], p, value, out, detail = joblib.load(checkpoint)
            else:
                p, value, out, detail = tune(name, data, date, features, cfg, info['Top50@Y'])
                models[name] = fit(make_model(name, features, cfg, p), name, train_data, features)
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump((models[name], p, value, out, detail), checkpoint)
            params[name], inner[name], details[name] = p, out, dict(score=value, **detail)
            print(f'train {name} inner_score={value:.8f}', flush=True)
    choice, calibration, choices = ensemble_inner(inner, info['Top50@Y'])
    version = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%dT%H%M%S%f')
    selected_models = models if choice == 'ensemble' else ({} if choice.startswith('always_') else {choice: models[choice]})
    import zipfile
    from src.common import ROOT
    archive=folder/f'{version}_source.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for source in sorted((ROOT/'src').rglob('*.py')):
            z.write(source,source.relative_to(ROOT))
        z.write(ROOT/'uv.lock','uv.lock')
        z.writestr('training_config.json',json.dumps(cfg,ensure_ascii=False,indent=2))
    from src.monitoring.drift import reference_statistics
    training_reference = reference_statistics(train_data, features)
    bundle = dict(models=selected_models, training_reference=training_reference, choice=choice, calibration=calibration, features=features,
                  source_archive=str(archive),source_archive_sha256=digest(archive),
                  version=version, trained_for=str(date.date()),
                  training_start=str(train_data.date.min().date()), training_end=str(train_data.date.max().date()),
                  label_cutoff=str(train_data.label_available_date.max().date()),
                  availability=cfg['availability'], windows=cfg['windows'], top100=info['Top100@Y'],
                  feature_freshness=cfg.get('feature_freshness',{}),
                  version_code_sha256=version_code_hash(cfg), input_snapshot_id=audit.get('snapshot_id'),
                  feature_set=cfg['feature_set'], feature_code_sha256=digest(__import__('src.features.pipeline', fromlist=['']).__file__),
                  data_code_sha256=digest(__import__('src.data.pipeline', fromlist=['']).__file__),
                  model_code_sha256=digest(__import__('src.models.registry', fromlist=['']).__file__),
                  dataset_fingerprint=audit['fingerprint'], params=params, **provenance(cfg))
    target = folder/f'{version}.joblib'
    joblib.dump(bundle, target)
    # Advance pointer only after the complete artifact has been successfully read.
    joblib.load(target)
    json_write(folder/'current.json', dict(file=str(target), version=version))
    json_write(folder/f'{version}.json', {k: v for k, v in bundle.items() if k not in ['models', 'training_reference']})
    json_write(folder/f'{version}_selection.json', dict(details=details, selection_scores=choices))
    pd.concat([x.assign(model=n) for n, x in inner.items()]).to_csv(folder/f'{version}_inner_predictions.csv', index=False)
    print(f'Saved model {choice}: {target}', flush=True)
    return target


def load_bundle(cfg):
    pointer = path(cfg, 'artifacts')/'models/current.json'
    if not pointer.exists():
        raise FileNotFoundError('No trained model. Run python -m src.cli train --date YYYY-MM-DD first.')
    file = json.loads(pointer.read_text())['file']
    return joblib.load(file), file


def predict(cfg, date):
    date = pd.Timestamp(date)
    if cfg.get('version_store',{}).get('enabled'):
        cfg = freeze_inputs(cfg,date)
    expected = template(cfg, date)
    bundle, model_file = load_bundle(cfg)
    if bundle['availability'] != cfg['availability'] or bundle['windows'] != cfg['windows']:
        raise ValueError('Feature availability/windows changed; retrain before inference')
    if (bundle.get('feature_freshness',{}).get('enabled') or cfg.get('feature_freshness',{}).get('enabled')) and bundle.get('feature_freshness',{}) != cfg.get('feature_freshness',{}):
        raise ValueError('Feature freshness rules changed; retrain before inference')
    if cfg.get('version_store',{}).get('enabled') and bundle.get('version_code_sha256') != version_code_hash(cfg):
        raise ValueError('Version/freshness/replay implementation changed; run train once before daily inference')
    from src.features import pipeline as feature_module
    from src.data import pipeline as data_module
    if digest(feature_module.__file__) != bundle['feature_code_sha256'] or digest(data_module.__file__) != bundle['data_code_sha256']:
        raise ValueError('Feature/cleaning code changed since training; retrain')
    if digest(__import__('src.models.registry', fromlist=['']).__file__) != bundle['model_code_sha256']:
        raise ValueError('Model inference code changed since training; retrain')
    if digest(__import__('src.common', fromlist=['']).ROOT/'uv.lock') != bundle['lock_sha256']:
        raise ValueError('Dependency lock changed since training; retrain')
    if pd.Timestamp(bundle['trained_for']) > date or pd.Timestamp(bundle['label_cutoff']) > date:
        raise ValueError('Model uses labels unavailable at requested prediction cutoff')
    if cfg.get('version_store',{}).get('enabled'): cfg['_inference_only']=True
    data, audit, info = cached(cfg, date)
    if bundle['top100'] != info['Top100@Y']:
        raise ValueError('Training universe changed; retrain')
    if set(expected.id) != set(info['Top50@Y']):
        raise ValueError('Template does not match Top50')
    ordered = data.loc[data.date == date].set_index('stock_id').loc[expected.id]
    target = pd.DataFrame({c:ordered[c].to_numpy(copy=True) for c in ordered.columns})
    target.insert(0,'stock_id',expected.id.to_numpy())
    if len(target) != 50 or target.stock_id.duplicated().any():
        raise ValueError('Missing/duplicate inference rows')
    if target['price__source_date'].isna().any() or target['price__stale'].any():
        raise ValueError('Missing/stale legal price history for one or more Top50 stocks')
    freshness = None
    if cfg.get('feature_freshness',{}).get('enabled'):
        from src.features.freshness import summarize_freshness
        freshness=summarize_freshness(target)
        critical=cfg.get('quality',{}).get('required_features',[])
        if any(c not in target or target[c].isna().any() for c in critical):
            raise ValueError('Required price features missing/expired; unsafe inference refused')
        from src.features.freshness import META_SUFFIXES
        quality_features=[c for c in bundle['features'] if not c.endswith(META_SUFFIXES+('__stale','__missing_fraction','__age_days'))]
        missing=target[quality_features].isna().mean(axis=1)
        if missing.gt(cfg.get('quality',{}).get('max_missing_feature_fraction',.65)).any():
            raise ValueError('Too many missing model features; unsafe inference refused')
    with threadpool_limits(limits=cfg['n_jobs']):
        signals = {n: signal(m, n, target, bundle['features']) for n, m in bundle['models'].items()}
    if any(not np.isfinite(s).all() for s in signals.values()):
        raise ValueError('Nonfinite model output')
    if bundle['choice'] in ['always_down', 'always_up']:
        values = np.full(len(target), float(bundle['choice'] == 'always_up'))
        pred = values.astype(int)
    elif bundle['choice'] == 'ensemble':
        values = np.mean([bundle['calibration'][n]['offset']+bundle['calibration'][n]['slope']*s for n, s in signals.items()], axis=0)
        pred = (values > 0).astype(int)
    else:
        values = signals[bundle['choice']]
        pred = directions(bundle['choice'], values)
    expected[expected.columns[1]] = pred
    output_dir = path(cfg, 'submission_dir')
    output_dir.mkdir(parents=True, exist_ok=True)
    file = output_dir/f'submission_{date:%Y-%m-%d}.csv'
    if cfg.get('version_store',{}).get('enabled'):
        raw_paths={str(Path(r['path'].split('!')[0]).resolve()) for r in audit['files']}
        if file.resolve().is_relative_to(path(cfg,'data_root').resolve()) or str(file.resolve()) in raw_paths:
            raise ValueError('Submission output must stay outside the raw input data tree; refusing to overwrite input data')
    if not cfg.get('version_store',{}).get('enabled') and file.resolve() == path(cfg, 'template').resolve():
        raise ValueError('Submission cannot overwrite official template')
    with tempfile.NamedTemporaryFile(suffix='.csv', dir=output_dir, delete=False) as f:
        tmp = f.name
    if cfg.get('version_store',{}).get('enabled') and not cfg.get('_replay_requested'):
        from src.data.versions import timestamp,TZ
        if timestamp()>=(date.tz_localize(TZ)+pd.Timedelta(hours=9)).tz_convert('UTC'):
            raise ValueError('09:00 deadline reached during processing; refusing a late prediction')
    expected.to_csv(tmp, index=False, encoding='utf-8-sig')
    validate(tmp, cfg, date, info['Top50@Y'])
    os.replace(tmp, file)
    result = validate(file, cfg, date, info['Top50@Y'])
    now = datetime.now(ZoneInfo('Asia/Taipei'))
    run_id = now.strftime('%Y%m%dT%H%M%S%f')
    snapshot = path(cfg, 'artifacts')/'predictions'/f'{date:%Y-%m-%d}'/run_id
    snapshot.mkdir(parents=True)
    shutil.copyfile(file, snapshot/file.name)
    target[['date', 'stock_id']+bundle['features']+[c for c in target if c.endswith('__source_date')]].to_csv(snapshot/'features.csv', index=False)
    if freshness is not None:
        freshness.to_csv(snapshot/'feature_freshness.csv',index=False)
        counts=freshness.status.value_counts().to_dict()
        print('Feature freshness: '+json.dumps(counts,ensure_ascii=False),flush=True)
        for status,group in freshness.groupby('status'):
            print(f'Features [{status}]: '+', '.join(sorted(group.feature.unique())),flush=True)
        print('Full per-stock feature freshness: '+str(snapshot/'feature_freshness.csv'),flush=True)
        if any('ambiguous' in w.lower() for w in audit['warnings']):
            print('WARNING: ambiguous source values excluded; see metadata and version provenance.',flush=True)
    target.assign(signal=values, prediction=pred)[['date', 'stock_id', 'signal', 'prediction']].to_csv(snapshot/'signals.csv', index=False)
    metadata = dict(**result, **provenance(cfg), prediction_date=str(date.date()),
        model_version=bundle['version'], model_file=model_file, model_sha256=digest(model_file), model_choice=bundle['choice'],
        training_start=bundle['training_start'], training_end=bundle['training_end'], label_cutoff=bundle['label_cutoff'],
        template_sha256=template_provenance(cfg,date)['sha256'], template_version=template_provenance(cfg,date).get('version'),
        input_snapshot_id=audit.get('snapshot_id'), input_as_of=audit.get('as_of'),
        freshness_report=str(snapshot/'feature_freshness.csv') if freshness is not None else None,
        feature_freshness=cfg.get('feature_freshness',{}), freshness_summary=freshness.status.value_counts().to_dict() if freshness is not None else {},
        selection_provenance=audit.get('selection_provenance',{}), dataset_fingerprint=audit['fingerprint'],
        source_files=audit['files'], latest_feature_source=str(target['price__source_date'].max().date()),
        earliest_feature_source=str(target['price__source_date'].min().date()), warnings=audit['warnings'], snapshot=str(snapshot),
        before_deadline=now < datetime.combine(date.date(), datetime.min.time(), ZoneInfo('Asia/Taipei')).replace(hour=9))
    json_write(snapshot/'metadata.json', metadata)
    json_write(file.with_suffix('.json'), metadata)
    if cfg.get('version_store',{}).get('enabled') and metadata['before_deadline'] and not cfg.get('_replay_requested'):
        from src.data.versions import VersionStore
        store=VersionStore(cfg)
        try:
            with store.db:
                store.db.execute('INSERT OR IGNORE INTO settings VALUES(?,?)',('prediction:'+str(date.date()),json.dumps(dict(snapshot_id=audit['snapshot_id'],as_of=audit['as_of'],prediction_snapshot=str(snapshot)))))
        finally: store.db.close()
    print(json.dumps({k: metadata[k] for k in ['file', 'rows', 'up', 'down', 'model_choice', 'training_end', 'label_cutoff', 'latest_feature_source', 'snapshot']}, indent=2))
    return file


def version_code_hash(cfg):
    if not cfg.get('version_store',{}).get('enabled'): return None
    from src.data import versions,versioned
    from src.features import freshness,replay
    return ''.join(digest(x.__file__) for x in [versions,versioned,freshness,replay])


def template_provenance(cfg,date):
    if cfg.get('version_store',{}).get('enabled'):
        from src.data.versioned import selected_template
        return selected_template(cfg,date)[1]
    return dict(sha256=digest(path(cfg,'template')))


def freeze_inputs(cfg,date,training=False):
    """One observed cutoff for info, template, data and all inference features."""
    import copy
    from src.data.versions import timestamp,TZ
    from src.data.versioned import load_versioned
    cfg=copy.deepcopy(cfg)
    day=pd.Timestamp(date)
    now=timestamp()
    deadline=day.tz_localize(TZ)+pd.Timedelta(hours=9)
    if not training and now>=deadline.tz_convert('UTC') and not cfg.get('_snapshot_id'):
        raise ValueError('09:00 submission deadline passed; only replay of a previously saved pre-deadline snapshot is allowed')
    cfg['_replay_requested']=bool(cfg.get('_snapshot_id'))
    # Default selection uses the completed scan's time, so a newly discovered
    # file is available in this same invocation. Explicit snapshots never scan.
    _,_,audit,_=load_versioned(cfg)
    if not training and timestamp(audit['as_of'])>=deadline.tz_convert('UTC'):
        raise ValueError('Saved input snapshot contains post-deadline data')
    cfg['_snapshot_id']=audit['snapshot_id'];cfg['_skip_scan']=True
    return cfg
