"""Compatibility adapter for the existing stock/global feature pipeline."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.common import digest,json_write,path
from src.data.versions import VersionStore,timestamp,validate_info,TZ


def session(cfg, scan=True):
    store=VersionStore(cfg)
    if scan and not cfg.get('_snapshot_id') and not cfg.get('_skip_scan'):
        now=store.scan()
    else:
        now=timestamp()
    as_of=timestamp(cfg.get('_as_of',now))
    if as_of>now:
        raise ValueError('Cannot request a future input availability time')
    if cfg.get('_snapshot_id'):
        file=store.root/'snapshots'/f"{cfg['_snapshot_id']}.json"
        saved=json.loads(file.read_text())
        if hashlib.sha256(json.dumps(saved,sort_keys=True).encode()).hexdigest()!=cfg['_snapshot_id']:
            raise ValueError('Immutable input snapshot changed')
        as_of=timestamp(saved['as_of'])
        all_records=store.records(as_of)
        by_id={r['version']:r for r in all_records}
        try: records=[by_id[v] for v in saved['versions']]
        except KeyError as e: raise ValueError('Input snapshot version unavailable') from e
        key=cfg['_snapshot_id']
    else:
        key,records=store.snapshot(as_of,cfg.get('_max_seq'))
    return store,as_of,key,records


def info_from(store,records):
    rows=[r for r in records if r['kind']=='info']
    if not rows: raise FileNotFoundError('No available info.json; place the official file anywhere under data/')
    return validate_info(json.loads(store.bytes(rows[-1]['sha'])))


def selected_info(cfg):
    store,_,_,records=session(cfg)
    try: return info_from(store,records)
    finally: store.db.close()


def selected_template(cfg,date):
    store,_,key,records=session(cfg)
    try:
        rows=[r for r in records if r['kind']=='template' and r['max_date']==str(pd.Timestamp(date).date())]
        if not rows: raise FileNotFoundError(f'No available official sample_submission for {date}; place it anywhere under data/')
        selected=rows[-1]
        frame=pd.read_csv(store.objects/selected['sha'],dtype=str,keep_default_na=False,encoding='utf-8-sig')
        return frame,dict(version=selected['version'],sha256=selected['sha'],source=selected['source'],snapshot_id=key)
    finally: store.db.close()


def load_versioned(cfg):
    from src.data.pipeline import clean_stock,OHLC
    store,as_of,key,records=session(cfg)
    try:
        info=info_from(store,records)
        fingerprint=hashlib.sha256((key+digest(__file__)+digest(__import__('src.data.versions',fromlist=['']).__file__)+digest(__import__('src.data.pipeline',fromlist=['']).__file__)).encode()).hexdigest()
        file=path(cfg,'artifacts')/'versioned_cache'/f'{fingerprint}.pkl'
        for r in records:
            store.bytes(r['sha'])
            if r['metadata_sha']: store.bytes(r['metadata_sha'])
        if file.exists(): return (*pd.read_pickle(file),info)
        stocks,counts,provenance_files={},dict(missing=0,ambiguous=0,invalid=0,valid=0,revisions=0),{}
        selected_folder=store.root/'selected'/key
        selected_folder.mkdir(parents=True,exist_ok=True)
        old_seed=store.db.execute("SELECT value FROM settings WHERE key='bootstrap'").fetchone()
        seed=json.loads(old_seed[0]) if old_seed else dict(as_of=as_of.isoformat(),max_seq=max(r['seq'] for r in records))
        seed_day=timestamp(seed['as_of']).tz_convert(TZ).tz_localize(None).normalize()
        version_dates={}
        for r in records:
            t=timestamp(r['first_seen']).tz_convert(TZ)
            version_dates[r['version']]=(t.tz_localize(None).normalize()+pd.Timedelta(days=int(t.hour>=9)))
        initial_versions={r['version'] for r in records if r['seq']<=seed['max_seq']}
        by_version={r['version']:r for r in records}
        for stock in info['Top100@Y']:
            frame,provenance,c=store.select(records,as_of,stock)
            if frame.empty: raise FileNotFoundError(f'Missing available Top100 market data: {stock}')
            for col in OHLC+['y']:
                if col not in frame: frame[col]=float('nan')
            stocks[stock]=clean_stock(frame)
            initial_frame=None
            if any(r['seq']>seed['max_seq'] and (r['stock_id']==stock or r['kind']=='panel') for r in records):
                initial_frame,_,_=store.select([r for r in records if r['seq']<=seed['max_seq']],seed['as_of'],stock)
                initial_frame=initial_frame.set_index('date')
            available=frame.date+pd.Timedelta(days=cfg['availability']['label_days'])
            observed=pd.Series(pd.Timestamp('1900-01-01'),index=frame.index)
            for col in ['y','etl:adj_open','etl:adj_close']:
                if col not in provenance: continue
                ids=provenance[col]
                dates=ids.map(version_dates)
                revised=ids.notna() & ~ids.isin(initial_versions)
                if initial_frame is not None and col in initial_frame:
                    original=frame.date.map(initial_frame[col])
                    same=frame[col].eq(original) | (frame[col].isna() & original.isna())
                    revised &= ~same
                needs_observation=revised | frame.date.ge(seed_day)
                observed=observed.where(~needs_observation,pd.concat([observed,dates],axis=1).max(axis=1))
                for version in ids.dropna().unique():
                    raw,_,_,times=store.read_version(by_version[version])
                    if col not in times: continue
                    t=times[col].dt.tz_convert(TZ)
                    explicit=t.dt.tz_localize(None).dt.normalize()+pd.to_timedelta(t.dt.hour.ge(9).astype(int),unit='D')
                    dated=pd.Series(explicit.to_numpy(),index=raw.date)
                    if by_version[version]['kind']=='panel':
                        dated=dated.loc[raw.stock_id.astype(str).eq(stock).to_numpy()]
                    mapped=frame.date.map(dated)
                    active=ids.eq(version)&mapped.notna()
                    observed=observed.where(~active,pd.concat([observed,mapped],axis=1).max(axis=1))
            available=pd.concat([available,observed],axis=1).max(axis=1)
            stocks[stock]['_label_available_date']=available
            p=selected_folder/f'{stock}.pkl'
            if not p.exists(): provenance.to_pickle(p)
            provenance_files[stock]=str(p)
            for k in counts: counts[k]+=c[k]
        glob,gprov,gcount=store.select(records,as_of,kind='global')
        for k in counts: counts[k]+=gcount[k]
        if 'date' not in glob: glob=pd.DataFrame(columns=['date'])
        p=selected_folder/'global.pkl'
        if not p.exists(): gprov.to_pickle(p)
        if not store.db.execute("SELECT 1 FROM settings WHERE key='bootstrap'").fetchone():
            # Freeze only after a complete Top100 load succeeds.
            with store.db:
                store.db.execute('INSERT OR IGNORE INTO settings VALUES(?,?)',('bootstrap',json.dumps(dict(as_of=as_of.isoformat(),max_seq=max(r['seq'] for r in records)))))
        bootstrap=store.bootstrap()
        by_stock={s:dict(rows=len(x),start=str(x.date.min().date()),end=str(x.date.max().date()),valid_labels=int(x.y.notna().sum()),invalid_bars=int(x[OHLC].isna().any(axis=1).sum())) for s,x in stocks.items()}
        warnings=[
            'Actual first_seen is an availability lower bound; filesystem mtime is only an unverified ordering heuristic for files first observed in the same scan.',
            'No historical download/publication snapshots exist before the frozen bootstrap. Earlier dates use that immutable baseline with conservative delays, not proven historical availability.',
            'A version overwritten before its first import cannot be recovered. Imported raw objects and ZIPs are preserved.',
            'Corporate-action vintages and source publication guarantees remain unverified.']
        if counts['ambiguous']: warnings.append(f"{counts['ambiguous']} ambiguous cells excluded from confirmed values; inspect value provenance before trusting signed -1.")
        audit=dict(fingerprint=fingerprint,snapshot_id=key,as_of=as_of.isoformat(),bootstrap=bootstrap,
            counts=counts,files=[dict(path=r['source'],sha256=r['sha'],version=r['version'],imported_at=r['first_seen']) for r in records],
            by_stock=by_stock,selection_provenance=provenance_files,global_selection_provenance=str(p),
            duplicate_dates=counts['revisions'],conflicting_revisions=counts['revisions'],
            zip_count=store.db.execute('SELECT count(*) FROM archives').fetchone()[0],global_columns=glob.columns.tolist(),warnings=warnings)
        json_write(selected_folder/'manifest.json',audit)
        file.parent.mkdir(parents=True,exist_ok=True)
        pd.to_pickle((stocks,glob,audit),file)
        return stocks,glob,audit,info
    finally: store.db.close()
