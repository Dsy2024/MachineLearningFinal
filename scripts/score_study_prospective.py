"""Predict with the frozen final policy, or reveal its final score once complete."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
from src.common import digest,json_write,path
from src.submission.pipeline import predict
from src.data.pipeline import load
from src.validation.metrics import score_rows,summarize

p=argparse.ArgumentParser(description=__doc__)
s=p.add_subparsers(dest='command',required=True)
a=s.add_parser('predict');a.add_argument('--date',required=True);a.add_argument('--template',type=Path,required=True);a.add_argument('--source',type=Path,action='append',default=[])
a=s.add_parser('evaluate');a.add_argument('--source',type=Path,action='append',required=True)
args=p.parse_args()
folder=ROOT/'reports/score_study/prospective'
m=json.loads((folder/'manifest.json').read_text())
cfg=m['config'];cfg['sources']=list(cfg['sources'])+[str(x.resolve()) for x in args.source]
assert digest(m['model'])==m['model_sha256'],'Frozen model changed'
start,end=pd.Timestamp(m['final_test_start']),pd.Timestamp(m['final_test_end'])
if args.command=='predict':
    if not start<=pd.Timestamp(args.date)<=end:
        raise ValueError('Date outside locked final test')
    cfg['template']=str(args.template.resolve())
    predict(cfg,args.date)
else:
    if (folder/'final_result.json').exists():
        raise ValueError('Final score already revealed; do not re-select on this test')
    stocks,_,audit,info=load(cfg)
    actual=pd.concat([x.assign(stock_id=stock) for stock,x in stocks.items() if stock in info['Top50@Y']])
    if actual.date.max()<end:
        raise ValueError('Final interval has not finished in the supplied data; refusing partial test')
    actual=actual.loc[actual.date.between(start,end)]
    calendar=sorted(set().union(*(set(x.loc[x.date.between(start,end) & x['etl:adj_close'].notna(),'date']) for x in stocks.values())))
    expected=pd.MultiIndex.from_product([calendar,info['Top50@Y']],names=['date','stock_id'])
    actual=actual.set_index(['date','stock_id']).reindex(expected).reset_index()
    if actual.empty or actual.realized_return.isna().any() or actual.y.isna().any():
        raise ValueError('Incomplete final labels; refusing partial test')
    if not actual.groupby('date').stock_id.nunique().eq(50).all():
        raise ValueError('Missing Top50 returns; refusing partial test')
    predictions=[];snapshots=[]
    for date in sorted(actual.date.unique()):
        day=f'{date:%Y-%m-%d}'
        candidates=sorted((path(cfg,'artifacts')/'predictions'/day).glob('*/metadata.json'))
        valid=[]
        for metadata in candidates:
            z=json.loads(metadata.read_text())
            if z['model_sha256']==m['model_sha256'] and z['before_deadline'] and pd.Timestamp(z['created_at'])<pd.Timestamp(day,tz='Asia/Taipei')+pd.Timedelta(hours=9):
                valid.append((metadata,z))
        if not valid:
            raise ValueError(f'No saved pre-deadline prediction for {day}; refusing retrospective fabrication')
        metadata,z=valid[0]  # Earliest eligible snapshot, never the best-performing run.
        csv=metadata.parent/f'submission_{day}.csv'
        assert digest(csv)==z['sha256'],'Prediction snapshot changed'
        frame=pd.read_csv(csv,dtype={'id':str})
        assert frame.columns.tolist()==['id',day]
        frame=frame.rename(columns={'id':'stock_id',day:'pred'}).assign(date=pd.Timestamp(day))
        assert set(frame.stock_id)==set(info['Top50@Y']) and len(frame)==50
        predictions.append(frame);snapshots.append(dict(metadata=str(metadata),sha256=digest(metadata)))
    out=actual[['date','stock_id','y','realized_return']].merge(pd.concat(predictions),on=['date','stock_id'],validate='one_to_one')
    rows,daily=score_rows(out,info['Top50@Y'])
    result=summarize(rows,daily,cfg['bootstrap_samples'],cfg['seed'])
    rows.to_csv(folder/'final_predictions_and_returns.csv',index=False)
    daily.to_csv(folder/'final_daily_scores.csv')
    from src.validation.score_study import plot_panels
    plot_panels(daily.reset_index().assign(model='frozen_inner_selected'),folder)
    json_write(folder/'final_result.json',dict(metrics=result,model_sha256=m['model_sha256'],
        snapshots=snapshots,dataset_fingerprint=audit['fingerprint'],selection_uses_final_test=False))
    print(json.dumps(result,indent=2))
