"""Per-feature bounded causal carry, measured on the Taiwan trading calendar."""
import fnmatch
import numpy as np
import pandas as pd

from src.data.versions import FORBIDDEN

META_SUFFIXES=('_age_trading_days','_is_stale','_is_missing_today','_is_expired')


def feature_policy(cfg):
    return cfg.get('feature_freshness',{})


def max_age(name,group,cfg):
    p=feature_policy(cfg)
    for pattern,value in p.get('max_age_overrides',{}).items():
        if fnmatch.fnmatchcase(name,pattern): return int(value)
    return int(p.get('max_age_trading_days',{}).get(group.split('__')[0],3))


def bounded_asof(targets,source_dates,values,delay,group,cfg,calendar):
    if any(str(c) in FORBIDDEN for c in values):
        raise ValueError('Targets and raw Open/Close must never be forward filled')
    target=pd.DatetimeIndex(pd.to_datetime(targets)).sort_values()
    source=pd.DatetimeIndex(pd.to_datetime(np.asarray(source_dates)))
    order=np.argsort(source);source=source[order]
    v=values.iloc[order].copy().replace([np.inf,-np.inf],np.nan).reset_index(drop=True)
    calendar=pd.DatetimeIndex(calendar).sort_values().unique()
    variant=feature_policy(cfg).get('variant','C')
    if variant not in ['A','B','C']: raise ValueError('Freshness variant must be A, B or C')
    eligible=target-pd.Timedelta(days=delay)
    positions=source.searchsorted(eligible,side='right')-1
    out={'date':target}
    # Group source remains an audit/safety field. Per-feature dates below are
    # authoritative; a fresh volume column cannot freshen a missing price one.
    group_sources=[]
    for col in v:
        name=f'{group}__{col}'
        numeric=pd.to_numeric(v[col],errors='coerce').to_numpy(dtype=float)
        valid=np.isfinite(numeric)
        last=np.maximum.accumulate(np.where(valid,np.arange(len(v)),-1)) if len(v) else np.array([],dtype=int)
        picked=np.full(len(target),-1,dtype=int)
        ok=positions>=0
        if len(v): picked[ok]=positions[ok] if variant=='A' else last[positions[ok]]
        has=picked>=0
        selected=np.full(len(target),np.nan)
        selected[has]=numeric[picked[has]]
        chosen_dates=np.full(len(target),np.datetime64('NaT','ns'),dtype='datetime64[ns]')
        chosen_dates[has]=source.to_numpy(dtype='datetime64[ns]')[picked[has]]
        # NaN at the selected row is never a valid observation in policy A.
        has &= np.isfinite(selected)
        chosen_dates[~has]=np.datetime64('NaT','ns')
        age=np.full(len(target),np.nan,dtype='float32')
        age[has]=(calendar.searchsorted(target[has],side='right')-calendar.searchsorted(pd.DatetimeIndex(chosen_dates[has]),side='right')).astype('float32')
        limit=max_age(name,group,cfg)
        calendar_age=(target-pd.DatetimeIndex(chosen_dates)).days.to_numpy(dtype=float)
        calendar_limit=int(feature_policy(cfg).get('max_calendar_age_days',{}).get(group.split('__')[0],max(7,3*limit)))
        expired=~has | (age>limit) | (calendar_age>calendar_limit)
        selected[expired]=np.nan
        out[name]=selected
        stem=name.removesuffix('_latest_valid')
        out[stem+'_age_trading_days']=age
        out[stem+'_is_stale']=(~has | (age>0)).astype('uint8')
        # This is about the actual target date, not an artificial fill of raw data.
        same=source.searchsorted(target,side='left')
        present=np.zeros(len(target),dtype=bool)
        inside=same<len(source)
        if len(source): present[inside]=(source[same[inside]]==target[inside]) & valid[same[inside]] & (delay==0)
        out[stem+'_is_missing_today']=(~present).astype('uint8')
        out[stem+'_is_expired']=expired.astype('uint8')
        out[name+'__source_date']=pd.to_datetime(chosen_dates)
        group_sources.append(pd.Series(pd.to_datetime(chosen_dates)))
    out[f'{group}__source_date']=pd.concat(group_sources,axis=1).max(axis=1) if group_sources else pd.NaT
    if group_sources:
        value_cols=[f'{group}__{c}' for c in v]
        missing=np.column_stack([pd.isna(out[c]) for c in value_cols])
        out[f'{group}__stale']=missing.all(axis=1).astype('uint8')
        out[f'{group}__missing_fraction']=missing.mean(axis=1)
    else:
        out[f'{group}__stale']=1
        out[f'{group}__missing_fraction']=1.
    return pd.DataFrame(out)


def summarize_freshness(target):
    records=[]
    for col in target:
        if not col.endswith('_age_trading_days'): continue
        stem=col.removesuffix('_age_trading_days')
        value=stem+'_latest_valid' if stem+'_latest_valid' in target else stem
        if value not in target: continue
        age=target[col]
        expired=target[stem+'_is_expired'].astype(bool)
        for i in target.index:
            records.append(dict(stock_id=str(target.loc[i,'stock_id']),feature=value,
                latest_valid=None if pd.isna(target.loc[i,value]) else float(target.loc[i,value]),
                age_trading_days=None if pd.isna(age.loc[i]) else int(age.loc[i]),
                calendar_is_estimated=int(target.loc[i,'calendar_is_estimated']) if 'calendar_is_estimated' in target else 0,
                is_stale=int(target.loc[i,stem+'_is_stale']),
                is_missing_today=int(target.loc[i,stem+'_is_missing_today']),
                is_expired=int(expired.loc[i]),
                source_date=str(target.loc[i,value+'__source_date']) if value+'__source_date' in target else None,
                status=('missing' if pd.isna(age.loc[i]) else 'expired') if expired.loc[i] else ('historical' if age.loc[i]>0 else 'latest')))
    return pd.DataFrame(records)
