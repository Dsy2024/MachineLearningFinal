"""Freeze / prepare / predict / score an isolated JointA shadow study."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from src.common import digest,config
from src.shadow import workflow as flow,jointa,evaluation


def initialize(root):
    root.mkdir(parents=True,exist_ok=False)
    protected={str(p.relative_to(ROOT)):digest(p) for base in ['artifacts','reports','submissions','configs','src'] for p in (ROOT/base).rglob('*') if p.is_file() and root not in p.parents and '__pycache__' not in p.parts}
    for name in ['README.md','uv.lock','sample_submission.csv','pyproject.toml']:protected[name]=digest(ROOT/name)
    champ=root/'champion';champ.mkdir()
    from src.submission.pipeline import load_bundle
    b,file=load_bundle(config());assert b['version']=='20261117T030517766789' and b['choice']=='elastic'
    shutil.copy2(file,champ/'model.joblib');shutil.copy2(Path(file).with_suffix('.json'),champ/'metadata.json')
    source=ROOT/'artifacts/champion_challenger/20261118T030000Z/champion'
    shutil.copy2(source/'03_features.csv',champ/'reference_features.csv');shutil.copy2(source/'04_signals.csv',champ/'reference_signals.csv')
    flow.write(root/'protected.json',protected)
    flow.write(root/'champion_verified.json',dict(version=b['version'],sha256=digest(file),production_pointer_sha256=digest(ROOT/'artifacts/models/current.json')))


def check_champion(root):
    recipe,_=flow.verify(root);b=joblib.load(root/'champion/model.joblib')
    frame=pd.read_csv(root/'champion/reference_features.csv',dtype={'stock_id':str});expected=pd.read_csv(root/'champion/reference_signals.csv')
    p=b['models']['elastic'].predict(frame[b['features']+['stock_id']]);np.testing.assert_allclose(p,expected.signal,atol=1e-12,rtol=0);np.testing.assert_array_equal(p>0,expected.prediction)
    return dict(protected_files=jointa.w.ds.verify(root),champion=recipe['champion_version'],raw_error=float(np.max(abs(p-expected.signal))),direction_mismatches=0)


def offline_check(root,fold):
    recipe,seal=flow.verify(root)
    panel=ROOT/'artifacts/champion_challenger/20261118T030000Z/research_panel.pkl';data=pd.read_pickle(panel)
    cfg=recipe['base_config'].copy();cfg['_top50']=recipe['stock_ids'];date=cfg['folds'][fold]['start']
    bundle=jointa.fit(data,date,cfg,recipe['feature_schema'])
    old=pd.read_csv(ROOT/f'artifacts/return_weighted/20261118T081447049429Z/fold_{fold}/predictions.csv',dtype={'stock_id':str},parse_dates=['date'])
    old=old.loc[old.model.eq('expanded_blend_jointA')].sort_values(['date','stock_id']).reset_index(drop=True)
    test=data.set_index(['date','stock_id']).loc[pd.MultiIndex.from_frame(old[['date','stock_id']])].reset_index()
    raw,_=jointa.predict(bundle,test)
    np.testing.assert_array_equal(raw>0,old.pred);np.testing.assert_allclose(raw,old.signal,atol=1e-9,rtol=0)
    folder=root/'offline_checks'/('fold_'+str(fold)+'_'+flow.stamp());folder.mkdir(parents=True,exist_ok=False)
    with (folder/'bundle.joblib').open('xb') as f:joblib.dump(bundle,f)
    result=dict(historical_diagnostic_only=True,valid_prospective=False,cutoff=date,rows=len(raw),direction_mismatches=0,
        raw_max_error=float(np.max(abs(raw-old.signal))),choice=bundle['choice'],created_at=flow.now().isoformat(),config_hash=seal['config_hash'])
    flow.write(folder/'verification.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('freeze');a.add_argument('--calendar',type=Path);a.add_argument('--min-sessions',type=int,default=60);a.add_argument('--window-days',type=int,default=180)
    for command in ['register','predict']:
        a=s.add_parser(command);a.add_argument('--date',required=True);a.add_argument('--template',required=True,type=Path)
        if command=='predict':a.add_argument('--bundle',type=Path)
    a=s.add_parser('prepare');a.add_argument('--date',required=True)
    a=s.add_parser('evaluate');a.add_argument('--confirm-official',help='Operator confirmation that downloaded adjusted OHLC are official final outcomes')
    s.add_parser('verify');s.add_parser('status')
    a=s.add_parser('offline-check');a.add_argument('--fold',type=int,choices=[0,1,2],default=0)
    args=p.parse_args()
    if Path(args.study).name!=args.study or args.study in ['.','..']:raise ValueError('Invalid study ID')
    root=ROOT/'artifacts/jointa_shadow'/args.study
    if hasattr(args,'date') and str(pd.Timestamp(args.date).date())!=args.date:raise ValueError('Use YYYY-MM-DD date')
    if args.command=='freeze':
        if not root.exists():initialize(root)
        result=flow.freeze(root,args.calendar,args.min_sessions,args.window_days)
    elif args.command=='register':result=flow.register(root,args.date,args.template)
    elif args.command=='prepare':result=str(flow.prepare(root,args.date))
    elif args.command=='predict':result=flow.predict(root,args.date,args.template,args.bundle)
    elif args.command=='evaluate':
        folder,result=evaluation.evaluate(root,args.confirm_official);result=dict(result,report=str(folder))
    elif args.command=='verify':result=check_champion(root)
    elif args.command=='offline-check':result=offline_check(root,args.fold)
    else:
        recipe,seal=flow.verify(root);result=dict(recipe_version=recipe['version'],config_hash=seal['config_hash'],prospective=recipe['prospective'],sessions=sorted(p.name for p in (root/'sessions').glob('*')))
    print(json.dumps(result,indent=2,default=str))


if __name__=='__main__':main()
