"""Execute an exact shared final model/input pair without a historical database."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import ROOT, digest, json_write
from src.artifacts.paths import load_model
from src.artifacts.sharing import CRITICAL, verify_release
from src.monitoring.prediction_diagnostics import raw_predictions, compare_saved


def predict_shared(release, date, output, snapshot=None, project_root=ROOT):
    release=Path(release).resolve();output=Path(output).resolve()
    if output.suffix!='.csv': raise ValueError('Output must use a .csv filename')
    for target in [output,output.with_suffix('.signals.csv'),output.with_suffix('.verification.json')]:
        if target.exists(): raise FileExistsError(f'Refusing to overwrite {target}')
    if output.is_relative_to(release): raise ValueError('Output must be outside the shared release')
    manifest=verify_release(release)
    # Features are already fixed: ingestion, feature engineering and the old
    # version store are not part of this inference operation.
    for key in ['model_code_sha256','lock_sha256']:
        rel=CRITICAL[key]
        if digest(Path(project_root)/rel)!=manifest['model_contract'][key]:
            raise ValueError(f'Model code/environment differs: {rel}; use the sender source and uv.lock')
    runtime=json.loads((release/'runtime_config.json').read_text())
    if runtime.get('data_root'):
        raw=Path(runtime['data_root'])
        raw=raw if raw.is_absolute() else Path(project_root)/raw
        if output.is_relative_to(raw.resolve()): raise ValueError('Output must stay outside raw data/')
    bundle,model_file=load_model({'artifacts':str(release)})
    if digest(model_file)!=manifest['model_sha256']:
        raise ValueError('Shared model differs from its manifest')
    if bundle['version']!=manifest['model_contract']['version']:
        raise ValueError('Shared model version mismatch')
    parent=release/'predictions'/date
    candidates=[]
    for metadata_file in sorted(parent.glob('*/metadata.json')):
        meta=json.loads(metadata_file.read_text())
        if meta.get('model_sha256')==manifest['model_sha256'] and (snapshot is None or metadata_file.parent.name==snapshot):
            candidates.append((metadata_file.parent,meta))
    if len(candidates)!=1:
        raise ValueError(f'Expected one matching input snapshot; found {len(candidates)}. Select --snapshot explicitly.')
    folder,meta=candidates[0]
    if meta['prediction_date']!=date or meta['model_version']!=bundle['version'] or meta['model_choice']!=bundle['choice']:
        raise ValueError('Saved model/date metadata mismatch')
    frame=pd.read_csv(folder/'features.csv',dtype={'stock_id':str},parse_dates=['date'])
    signals=pd.read_csv(folder/'signals.csv',dtype={'stock_id':str})
    reference_file=folder/f'submission_{date}.csv'
    reference=pd.read_csv(reference_file,dtype=str)
    if reference.shape!=(50,2) or reference.columns.tolist()!=['id',date]:
        raise ValueError('Reference must use the exact official id,date schema')
    if len(frame)!=50 or frame.stock_id.duplicated().any() or not frame.date.eq(pd.Timestamp(date)).all():
        raise ValueError('Expected exactly 50 unique stock feature rows for the requested date')
    if frame.stock_id.tolist()!=signals.stock_id.tolist() or frame.stock_id.tolist()!=reference.id.tolist():
        raise ValueError('Feature/signal/template stock order differs')
    raw,threshold,_,_=raw_predictions(bundle,frame)
    checks=compare_saved(raw,threshold,signals,reference)
    if not checks['raw_matches_saved'] or any(v for k,v in checks.items() if k!='raw_matches_saved'):
        raise ValueError(f'Shared inference does not reproduce saved signals/directions: {checks}')
    result=reference.copy();result[date]=(raw>threshold).astype(int)
    original=reference_file.read_bytes()
    encoding='utf-8-sig' if original.startswith(b'\xef\xbb\xbf') else 'utf-8'
    newline='\r\n' if b'\r\n' in original else '\n'
    content=result.to_csv(index=False,lineterminator=newline).encode(encoding)
    import hashlib
    sha=hashlib.sha256(content).hexdigest()
    if sha!=digest(reference_file):
        raise ValueError('CSV bytes differ from sender reference; no output written')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as f:f.write(content)
    raw_file=output.with_suffix('.signals.csv')
    if raw_file.exists(): raise FileExistsError(f'Refusing to overwrite {raw_file}')
    pd.DataFrame({'stock_id':frame.stock_id,'raw_prediction':raw,'threshold':threshold,
                  'prediction':result[date].to_numpy()}).to_csv(raw_file,index=False)
    info=dict(model_version=bundle['version'],model_name=bundle['choice'],model_sha256=digest(model_file),
        input_features_sha256=digest(folder/'features.csv'),input_snapshot=folder.name,
        date=date,rows=50,up=int(result[date].sum()),down=int(result[date].eq(0).sum()),
        output=str(output),sha256=sha,reference_sha256=digest(reference_file),exact_csv_match=True,
        max_raw_difference=float(np.max(np.abs(raw-signals.signal.to_numpy()))),raw_tolerance=1e-12,
        historical_version_store_required=False,model_retrained=False,
        operation='offline inference on exact shared model/features; not evidence of a pre-deadline upload')
    info_file=output.with_suffix('.verification.json')
    if info_file.exists(): raise FileExistsError(f'Refusing to overwrite {info_file}')
    json_write(info_file,info)
    return info
