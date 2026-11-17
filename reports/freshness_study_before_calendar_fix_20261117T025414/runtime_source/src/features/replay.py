"""Frozen historical baseline plus observed-time replay after collection begins."""
import copy
import hashlib
import json

import pandas as pd

from src.common import digest,json_write,path
from src.data.pipeline import OHLC
from src.data.versioned import load_versioned,session
from src.data.versions import timestamp,TZ


def cached_versioned(cfg,target_date=None):
    from src.features.pipeline import build
    # Scan exactly once, then hold a fixed immutable catalog snapshot throughout.
    stocks,glob,audit,info=load_versioned(cfg)
    frozen=copy.deepcopy(cfg);frozen['_snapshot_id']=audit['snapshot_id'];frozen['_skip_scan']=True
    store,as_of,_,records=session(frozen,scan=False)
    try:
        seed=store.bootstrap()
        seed_time=timestamp(seed['as_of'])
        seed_day=seed_time.tz_convert(TZ).tz_localize(None).normalize()
        spec=dict(snapshot=audit['snapshot_id'],seed=seed,availability=cfg['availability'],windows=cfg['windows'],
            freshness=cfg.get('feature_freshness',{}),target=str(target_date),
            code=''.join(digest(p) for p in [__file__,__import__('src.features.pipeline',fromlist=['']).__file__,__import__('src.features.freshness',fromlist=['']).__file__]))
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        file=path(cfg,'artifacts')/'feature_cache'/f'{key}.pkl'
        if file.exists(): return pd.read_pickle(file),dict(cache_key=key,**audit),info
        calendar=pd.DatetimeIndex(sorted(set().union(*(set(x.loc[x[OHLC].notna().all(axis=1),'date']) for x in stocks.values()))))
        if target_date is not None:
            target=pd.Timestamp(target_date)
            calendar=calendar[calendar<=target].union(pd.DatetimeIndex([target]))
        # Before collection began, baseline versions are immutable forever. The
        # report explicitly calls these dates retrospective delay-assumption data.
        seed_cfg=copy.deepcopy(cfg)
        seed_cfg.update(_as_of=seed['as_of'],_max_seq=seed['max_seq'],_skip_scan=True)
        seed_cfg.pop('_snapshot_id',None)
        baseline,bglob,_,_=load_versioned(seed_cfg)
        historical=build(baseline,bglob,seed_cfg,min(seed_day-pd.Timedelta(days=1),calendar.max()))
        historical=historical.loc[historical.date<seed_day]
        if target_date is not None: historical=historical.loc[historical.date<=pd.Timestamp(target_date)]
        chunks=[historical]
        replay_records=[]
        for day in calendar[calendar>=seed_day]:
            deadline=day.tz_localize(TZ)+pd.Timedelta(hours=9)-pd.Timedelta(nanoseconds=1)
            cutoff=min(as_of,deadline.tz_convert('UTC'))
            if cutoff<seed_time:
                # No observed pre-open history exists for a first import made
                # after 09:00. Never turn its later data into a pre-open record.
                continue
            local=copy.deepcopy(cfg);local.update(_as_of=cutoff.isoformat(),_skip_scan=True,_observed_replay=True)
            local.pop('_snapshot_id',None)
            # Replay only versions belonging to the caller's fixed snapshot;
            # concurrent/new imports must not enter a running feature build.
            allowed={r['version'] for r in records}
            chosen=[r for r in store.records(cutoff) if r['version'] in allowed]
            body=dict(as_of=cutoff.isoformat(),versions=[r['version'] for r in chosen],max_seq=None)
            sid=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
            f=store.root/'snapshots'/f'{sid}.json'
            if not f.exists(): json_write(f,body)
            local['_snapshot_id']=sid
            xs,xg,_,_=load_versioned(local)
            matrix=build(xs,xg,local,day)
            chunks.append(matrix.loc[matrix.date==day])
            replay_records.append(dict(date=str(day.date()),as_of=cutoff.isoformat(),snapshot_id=sid))
        data=pd.concat(chunks,ignore_index=True).sort_values(['date','stock_id']).reset_index(drop=True)
        # Labels are selected at training/evaluation snapshot time; never filled
        # across dates. Features above retain their original per-date vintages.
        label_sources=stocks
        labels=pd.concat([x[['date','y','realized_return','_label_available_date']].assign(stock_id=s) for s,x in label_sources.items()])
        if target_date is None:
            # Historical backtests do not take later corrections even as labels.
            initial=pd.concat([x[['date','y','realized_return','_label_available_date']].assign(stock_id=s) for s,x in baseline.items()])
            labels=pd.concat([initial.loc[initial.date<seed_day],labels.loc[labels.date>=seed_day]])
        data=data.drop(columns=['y','realized_return','label_available_date']).merge(labels,on=['date','stock_id'],how='left',validate='one_to_one').copy()
        data['label_available_date']=pd.concat([data.date+pd.Timedelta(days=cfg['availability']['label_days']),data['_label_available_date']],axis=1).max(axis=1)
        data=data.drop(columns='_label_available_date')
        data.attrs['freshness_variant']=cfg.get('feature_freshness',{}).get('variant','C')
        data.attrs['input_snapshot_id']=audit['snapshot_id']
        file.parent.mkdir(parents=True,exist_ok=True);data.to_pickle(file)
        json_write(file.with_suffix('.json'),dict(snapshot_id=audit['snapshot_id'],bootstrap=seed,replayed_dates=replay_records,
            historical_limitation='Frozen bootstrap with declared delays before first_seen; not proven historical publication vintages.'))
        return data,dict(cache_key=key,**audit),info
    finally: store.db.close()
