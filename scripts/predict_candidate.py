"""Explicit single saved regression candidate; no fitting or registry updates."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from src.common import digest

EXPERIMENT=ROOT/'artifacts/champion_challenger/20261118T030000Z'


def target_rows(frame,date,ids,names):
    if frame.columns.duplicated().any():raise ValueError('Duplicate input column')
    missing=set(names)-set(frame)
    if missing:raise ValueError('Missing required model features: '+repr(sorted(missing)))
    rows=frame.loc[pd.to_datetime(frame.date).eq(pd.Timestamp(date))].copy()
    rows['stock_id']=rows.stock_id.astype(str)
    if rows.stock_id.duplicated().any() or not set(ids)<=set(rows.stock_id):raise ValueError('Missing/duplicate target stock')
    rows=rows.set_index('stock_id').loc[ids].reset_index()
    for c in rows:
        if c.endswith('__source_date') and pd.to_datetime(rows[c]).dropna().gt(pd.Timestamp(date)).any():
            raise ValueError('Future feature source date')
    if np.isinf(rows[names].to_numpy(float)).any():raise ValueError('Infinite feature')
    return rows


def run(candidate,date,template,output,features=None):
    manifest=json.loads((EXPERIMENT/'challengers.json').read_text())
    if candidate not in manifest['candidates']:raise ValueError('Unknown candidate: '+candidate)
    item=manifest['candidates'][candidate];model_file=EXPERIMENT/item['file']
    if digest(model_file)!=item['sha256']:raise ValueError('Saved model hash mismatch')
    bundle=joblib.load(model_file);names=bundle['features']
    official=pd.read_csv(template,dtype=str,encoding='utf-8-sig',keep_default_na=False)
    if official.columns.tolist()!=['id',date] or len(official)!=50 or official.id.duplicated().any():raise ValueError('Expected official 50-stock template with requested date')
    ids=official.id.tolist()
    scores_path=output.with_name(output.stem+'.scores.csv');meta_path=output.with_name(output.stem+'.metadata.json')
    for path in [output,scores_path,meta_path]:
        if path.exists():raise FileExistsError(path)
    created=pd.Timestamp.now(tz='Asia/Taipei');deadline=pd.Timestamp(date+' 09:00',tz='Asia/Taipei')
    if features:
        data=pd.read_csv(features,dtype={'stock_id':str},parse_dates=['date'])
        provenance=dict(mode='explicit saved features; no scan or training',file=str(features),sha256=digest(features))
    else:
        if created>=deadline:raise ValueError('Latest-data prediction requires running before the target 09:00 cutoff; use --features for explicit replay')
        cfg=copy.deepcopy(json.loads((ROOT/'artifacts/models/20261117T030517766789.json').read_text())['config'])
        cfg['artifacts']=str(ROOT/'artifacts/single_candidate_inputs'/(candidate+'_'+date+'_'+created.strftime('%Y%m%dT%H%M%S%f')))
        for key in ['_snapshot_id','_skip_scan','_as_of']:cfg.pop(key,None)
        cfg['_inference_only']=True
        from src.features.pipeline import cached
        data,audit,info=cached(cfg,date)
        if pd.Timestamp(audit['as_of'])>=deadline:raise ValueError('Input after cutoff')
        if set(ids)!=set(info['Top50@Y']):raise ValueError('Target universe differs')
        provenance=dict(mode='latest legal local data; no model training',snapshot_id=audit['snapshot_id'],as_of=audit['as_of'],private_artifacts=cfg['artifacts'])
    frame=target_rows(data,date,ids,names)
    raw=np.asarray(bundle['pipeline'].predict(frame[names+['stock_id']]),float)
    if raw.shape!=(50,) or not np.isfinite(raw).all():raise ValueError('Invalid raw prediction')
    if not features and pd.Timestamp.now(tz='Asia/Taipei')>=deadline:raise ValueError('Prediction crossed cutoff')
    prediction=(raw>0).astype(int)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8-sig') as f:pd.DataFrame({'id':ids,date:prediction}).to_csv(f,index=False)
    with scores_path.open('x') as f:pd.DataFrame(dict(stock_id=ids,date=date,raw_score=raw,threshold=0.,prediction=prediction)).to_csv(f,index=False)
    meta=dict(candidate=candidate,version=bundle['version'],model_file=str(model_file),model_sha256=digest(model_file),
        date=date,created_at=created.isoformat(),up=int(prediction.sum()),down=int((prediction==0).sum()),
        raw_min=float(raw.min()),raw_mean=float(raw.mean()),raw_max=float(raw.max()),params=bundle['params'],
        inputs=provenance,submission_sha256=digest(output),refitted=False,production_changed=False,
        historical_replay=bool(created>=deadline),official_upload_verified=False)
    with meta_path.open('x') as f:json.dump(meta,f,ensure_ascii=False,indent=2,default=str)
    print(json.dumps(meta,ensure_ascii=False,indent=2));return meta


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--date',required=True)
    p.add_argument('--template',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--features',type=Path,help='Optional saved features; otherwise scan latest data without training')
    a=p.parse_args();run(a.candidate,pd.Timestamp(a.date).strftime('%Y-%m-%d'),a.template.resolve(),a.output.resolve(),a.features.resolve() if a.features else None)
