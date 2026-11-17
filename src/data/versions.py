"""Append-only raw objects and bitemporal, field-level selection.

First observation by this process is a hard lower bound on availability. Neither
mtime nor a supplied publication timestamp can move that bound into the past.
"""
import hashlib
import io
import json
import re
import sqlite3
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.common import digest, json_write, path

TZ = 'Asia/Taipei'
FORBIDDEN = {'y', 'realized_return', 'target_return', 'actual_intraday_return',
             'etl:adj_open', 'etl:adj_close', 'adjusted_open', 'adjusted_close'}


def timestamp(value=None):
    t = pd.Timestamp(value if value is not None else datetime.now(ZoneInfo(TZ)))
    if t.tzinfo is None:
        raise ValueError('Availability timestamps must include a timezone')
    return t.tz_convert('UTC')


def enabled(cfg):
    return cfg.get('version_store', {}).get('enabled', False)


def validate_info(info):
    for key, n in [('Top50@Y', 50), ('Top100@Y', 100)]:
        info[key] = list(map(str, info[key]))
        if len(info[key]) != n or len(set(info[key])) != n:
            raise ValueError(f'{key} requires {n} unique stocks')
    if not set(info['Top50@Y']) <= set(info['Top100@Y']):
        raise ValueError('Top50 must be contained in Top100')
    return info


def field_states(frame, kind, rules=None, metadata=None):
    """Keep raw values elsewhere; only confirmed valid values enter models."""
    rules, metadata = rules or {}, metadata or {}
    values, states, available = {}, {}, {}
    overrides = metadata.get('observations', [])
    for col in frame.columns:
        if col in ['date', 'stock_id'] or col.endswith(('__status', '__available_at')):
            continue
        raw = pd.to_numeric(frame[col], errors='coerce')
        state = pd.Series(np.where(raw.isna() | ~np.isfinite(raw), 'missing', 'valid'), index=frame.index)
        rule = rules.get(col, {})
        positive = col.startswith('etl:adj_') or col in ['SMA','BBANDS_upper','BBANDS_mid','BBANDS_lower'] or (kind == 'global' and str(col).startswith('^'))
        nonnegative = col.startswith('price:') or col == 'ATR'
        bounded = col == 'RSI' or '持股比率' in col
        if positive:
            state.loc[raw <= 0] = 'invalid'
        if nonnegative:
            state.loc[raw < 0] = 'invalid'
        if bounded:
            state.loc[~raw.between(0, 100) & raw.notna()] = 'invalid'
        if col == 'y':
            state.loc[~raw.isin([0,1]) & raw.notna()] = 'invalid'
        minus = raw.eq(-1)
        # In signed/unknown domains -1 has no implicit meaning.
        semantics = rule.get('negative_one', 'missing' if positive or nonnegative or bounded or col == 'y' else 'ambiguous')
        if semantics not in ['valid','missing','ambiguous']:
            raise ValueError(f'Unknown negative_one rule: {col}')
        state.loc[minus] = semantics
        status_col = col+'__status'
        explicit = frame[status_col].astype('string').str.lower() if status_col in frame else pd.Series(pd.NA,index=frame.index,dtype='string')
        times = pd.Series(pd.NaT,index=frame.index,dtype='datetime64[ns, UTC]')
        time_col = col+'__available_at'
        if time_col in frame:
            times = frame[time_col].map(lambda v: pd.NaT if pd.isna(v) else timestamp(v)).astype('datetime64[ns, UTC]')
        for record in overrides:
            if record.get('column') != col:
                continue
            mask = frame.date.eq(pd.Timestamp(record['date']))
            if 'stock_id' in record and 'stock_id' in frame:
                mask &= frame.stock_id.astype(str).eq(str(record['stock_id']))
            if 'status' in record:
                explicit.loc[mask] = record['status']
            if 'available_at' in record:
                times.loc[mask] = timestamp(record['available_at'])
        for status in ['valid','missing','ambiguous','invalid']:
            state.loc[explicit.eq(status).fillna(False)] = status
        if explicit.notna().any() and not explicit.dropna().isin(['valid','missing','ambiguous','invalid']).all():
            raise ValueError(f'Unsupported field status: {col}')
        # An explicit valid flag cannot make impossible values or NaN valid.
        impossible = raw.isna() | ~np.isfinite(raw)
        if positive: impossible |= raw <= 0
        if nonnegative: impossible |= raw < 0
        if bounded: impossible |= ~raw.between(0,100)
        if col == 'y': impossible |= ~raw.isin([0,1])
        state.loc[impossible & state.eq('valid')] = 'invalid'
        if 'min' in rule: state.loc[raw < rule['min']] = 'invalid'
        if 'max' in rule: state.loc[raw > rule['max']] = 'invalid'
        values[col], states[col], available[col] = raw.where(state.eq('valid')), state, times
    return pd.DataFrame(values), pd.DataFrame(states), pd.DataFrame(available)


def inconsistent_bars(raw):
    """Cross-field eligibility is separate from immutable per-field statuses."""
    cols=['etl:adj_open','etl:adj_close','etl:adj_high','etl:adj_low']
    if not set(cols)<=set(raw): return pd.Series(False,index=raw.index)
    x=raw[cols].apply(pd.to_numeric,errors='coerce').where(lambda a:a>0)
    high,low=x['etl:adj_high'],x['etl:adj_low']
    return ((high.notna() & high.lt(x.max(axis=1)-1e-8)) |
            (low.notna() & low.gt(x.min(axis=1)+1e-8)))


class VersionStore:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = path(cfg,'artifacts')/'version_store'
        self.objects = self.root/'objects'; self.objects.mkdir(parents=True,exist_ok=True)
        self.db = sqlite3.connect(self.root/'catalog.sqlite', timeout=60)
        self.db.row_factory = sqlite3.Row
        self._parsed={}
        self.parsed=self.root/'parsed';self.parsed.mkdir(exist_ok=True)
        self.db.executescript('''
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS versions (
          seq INTEGER PRIMARY KEY AUTOINCREMENT, version TEXT UNIQUE NOT NULL,
          sha TEXT NOT NULL, metadata_sha TEXT, kind TEXT NOT NULL, stock_id TEXT,
          first_seen TEXT NOT NULL, mtime_ns INTEGER, source TEXT NOT NULL,
          max_date TEXT, rules TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS locations (
          version TEXT NOT NULL, source TEXT NOT NULL, first_seen TEXT NOT NULL,
          UNIQUE(version,source));
        CREATE TABLE IF NOT EXISTS archives (
          sha TEXT PRIMARY KEY, source TEXT NOT NULL, first_seen TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS archive_locations (sha TEXT NOT NULL,source TEXT NOT NULL,first_seen TEXT NOT NULL,UNIQUE(sha,source));
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS versions_no_update BEFORE UPDATE ON versions BEGIN SELECT RAISE(ABORT,'immutable version'); END;
        CREATE TRIGGER IF NOT EXISTS versions_no_delete BEFORE DELETE ON versions BEGIN SELECT RAISE(ABORT,'immutable version'); END;
        CREATE TRIGGER IF NOT EXISTS bootstrap_no_update BEFORE UPDATE ON settings BEGIN SELECT RAISE(ABORT,'immutable bootstrap'); END;
        CREATE TRIGGER IF NOT EXISTS bootstrap_no_delete BEFORE DELETE ON settings BEGIN SELECT RAISE(ABORT,'immutable bootstrap'); END;
        ''')

    def object(self, content):
        sha = hashlib.sha256(content).hexdigest()
        dest = self.objects/sha
        if dest.exists():
            if digest(dest) != sha: raise ValueError(f'Immutable object changed: {sha}')
        else:
            # Exclusive creation never replaces a stored object.
            try:
                with dest.open('xb') as f: f.write(content)
            except FileExistsError:
                if digest(dest) != sha: raise ValueError('Concurrent object collision')
        return sha

    def bytes(self, sha):
        file=self.objects/sha
        if digest(file)!=sha: raise ValueError(f'Immutable object changed: {sha}')
        return file.read_bytes()

    def register(self, content, source, now, mtime_ns=0, metadata=None):
        now=timestamp(now)
        suffix=PurePosixPath(source.split('!')[-1]).suffix.lower()
        kind,stock,max_date=None,None,None
        if suffix=='.json':
            try: obj=json.loads(content)
            except (ValueError,UnicodeDecodeError): return
            if isinstance(obj,dict) and {'Top50@Y','Top100@Y'}<=set(obj):
                validate_info(obj);kind='info'
        elif suffix=='.csv':
            frame=pd.read_csv(io.BytesIO(content),dtype={'stock_id':str,'id':str})
            if list(frame.columns[:1])==['id'] and len(frame.columns)==2 and re.fullmatch(r'\d{4}-\d{2}-\d{2}',str(frame.columns[1])):
                if len(frame)!=50 or frame.id.duplicated().any(): raise ValueError(f'Invalid official template: {source}')
                kind='template';max_date=frame.columns[1]
            elif 'date' in frame:
                frame['date']=pd.to_datetime(frame.date,errors='raise')
                if frame.date.isna().any() or frame.date.ne(frame.date.dt.normalize()).any(): raise ValueError(f'Invalid dates: {source}')
                stem=PurePosixPath(source.split('!')[-1]).stem
                match=re.match(r'(?:stock[_-]?)?(\d{3,6})(?:[_ .-]|$)',stem)
                if match:
                    stock=match.group(1);kind='market'
                elif 'stock_id' in frame: kind='panel'
                elif 'global' in stem.lower() or any(str(c).startswith('^') for c in frame) or 'TX_OI' in frame: kind='global'
                if kind:
                    keys=['date','stock_id'] if kind=='panel' else ['date']
                    if frame.duplicated(keys).any(): raise ValueError(f'Duplicate dates within source: {source}')
                    max_date=str(frame.date.max().date())
        if kind is None: return
        sha=self.object(content)
        metadata_sha=self.object(json.dumps(metadata,sort_keys=True).encode()) if metadata else None
        rules=self.cfg.get('version_store',{}).get('field_rules',{}) if kind in ['market','global','panel'] else {}
        # Rule versions are immutable too; changing policy creates a new version,
        # and cannot retroactively change the validity of an old snapshot.
        rule_text=json.dumps(rules,sort_keys=True)
        version=hashlib.sha256(json.dumps([sha,metadata_sha,kind,stock,rule_text]).encode()).hexdigest()
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO versions(version,sha,metadata_sha,kind,stock_id,first_seen,mtime_ns,source,max_date,rules) VALUES(?,?,?,?,?,?,?,?,?,?)',
                (version,sha,metadata_sha,kind,stock,now.isoformat(),mtime_ns,source,max_date,rule_text))
            self.db.execute('INSERT OR IGNORE INTO locations VALUES(?,?,?)',(version,source,now.isoformat()))
        if kind in ['market','global','panel']:
            record=dict(self.db.execute('SELECT * FROM versions WHERE version=?',(version,)).fetchone())
            self.read_version(record)

    def scan(self, now=None):
        fixed_clock=now is not None
        now=timestamp(now)
        roots=[path(self.cfg,'data_root')]
        # Bootstrap existing history/template paths without requiring relocation.
        extra=[path(self.cfg,k) for k in ['info','template'] if k in self.cfg]
        roots += [Path(p) if Path(p).is_absolute() else path({'x':p},'x') for p in self.cfg.get('sources',[])]
        files={p.resolve() for root in roots if root.exists() for p in (root.rglob('*') if root.is_dir() else [root]) if p.is_file() and p.suffix.lower() in ['.csv','.json','.zip'] and not p.name.endswith('.availability.json')}
        files.update(p.resolve() for p in extra if p.is_file())
        files=sorted(files,key=lambda p:(p.stat().st_mtime_ns,str(p)))
        for file in files:
            content=file.read_bytes();mtime=file.stat().st_mtime_ns
            observed=now if fixed_clock else timestamp()
            if file.suffix.lower()=='.zip':
                archive_sha=self.object(content)
                # The complete zip is preserved even when its original pathname
                # is subsequently overwritten. Members also retain their bytes.
                rules_hash=hashlib.sha256(json.dumps(self.cfg.get('version_store',{}).get('field_rules',{}),sort_keys=True).encode()).hexdigest()
                marker='archive_rules:'+archive_sha+':'+rules_hash
                with self.db:
                    self.db.execute('INSERT OR IGNORE INTO archive_locations VALUES(?,?,?)',(archive_sha,str(file),observed.isoformat()))
                if self.db.execute('SELECT 1 FROM settings WHERE key=?',(marker,)).fetchone(): continue
                with zipfile.ZipFile(io.BytesIO(content)) as z:
                    members=z.infolist()
                    if sum(m.file_size for m in members)>1024**3: raise ValueError('ZIP uncompressed size exceeds 1 GiB')
                    for m in members:
                        p=PurePosixPath(m.filename)
                        if p.is_absolute() or '..' in p.parts or '\\' in m.filename or (m.external_attr>>16)&0o170000==0o120000:
                            raise ValueError(f'Unsafe ZIP path: {m.filename}')
                    for m in members:
                        if m.is_dir() or PurePosixPath(m.filename).suffix.lower() not in ['.json','.csv'] or m.filename.endswith('.availability.json'): continue
                        side=m.filename+'.availability.json'
                        meta=json.loads(z.read(side)) if side in z.namelist() else None
                        self.register(z.read(m),str(file)+'!'+m.filename,observed,mtime,meta)
                with self.db:
                    self.db.execute('INSERT OR IGNORE INTO archives VALUES(?,?,?)',(archive_sha,str(file),observed.isoformat()))
                    self.db.execute('INSERT OR IGNORE INTO settings VALUES(?,?)',(marker,observed.isoformat()))
            else:
                side=Path(str(file)+'.availability.json')
                meta=json.loads(side.read_text()) if side.exists() else None
                observed=now if fixed_clock else timestamp()
                self.register(content,str(file),observed,mtime,meta)
        return now if fixed_clock else timestamp()

    def records(self, as_of=None, max_seq=None):
        as_of=timestamp(as_of)
        query='SELECT * FROM versions WHERE first_seen<=?';args=[as_of.isoformat()]
        if max_seq is not None: query+=' AND seq<=?';args.append(max_seq)
        # mtime only orders simultaneous bootstrap observations, never proves
        # availability. seq orders later, actually observed imports.
        query+=' ORDER BY first_seen,mtime_ns,seq'
        return [dict(r) for r in self.db.execute(query,args)]

    def bootstrap(self):
        r=self.db.execute("SELECT value FROM settings WHERE key='bootstrap'").fetchone()
        if not r: raise ValueError('No imported data snapshot')
        return json.loads(r[0])

    def snapshot(self, as_of=None, max_seq=None):
        as_of=timestamp(as_of)
        records=self.records(as_of,max_seq)
        body=dict(as_of=as_of.isoformat(),versions=[r['version'] for r in records],max_seq=max_seq)
        key=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
        target=self.root/'snapshots'/f'{key}.json'
        if not target.exists(): json_write(target,body)
        return key,records

    def read_version(self, record):
        if record['version'] in self._parsed: return self._parsed[record['version']]
        saved=self.parsed/(record['version']+'.pkl')
        if saved.exists() and saved.with_suffix('.json').exists():
            manifest=json.loads(saved.with_suffix('.json').read_text())
            if digest(saved)!=manifest['sha256']: raise ValueError('Immutable validity snapshot changed')
            self._parsed[record['version']]=pd.read_pickle(saved)
            return self._parsed[record['version']]
        frame=pd.read_csv(io.BytesIO(self.bytes(record['sha'])),dtype={'stock_id':str})
        frame['date']=pd.to_datetime(frame.date)
        meta=json.loads(self.bytes(record['metadata_sha'])) if record['metadata_sha'] else {}
        values,states,availability=field_states(frame,record['kind'],json.loads(record['rules']),meta)
        self._parsed[record['version']]=(frame,values,states,availability)
        import pickle
        try:
            with saved.open('xb') as f: pickle.dump(self._parsed[record['version']],f,protocol=5)
            json_write(saved.with_suffix('.json'),dict(sha256=digest(saved),created_at=timestamp().isoformat(),content_sha256=record['sha'],validity_code_sha256=digest(__file__)))
        except FileExistsError:
            pass
        return self._parsed[record['version']]

    def select(self, records, as_of, stock=None, kind='market'):
        """Last confirmed valid value per same-date field, never across dates."""
        as_of=timestamp(as_of)
        relevant=[r for r in records if (r['kind']==kind and (stock is None or r['stock_id']==stock)) or (kind=='market' and r['kind']=='panel')]
        result=pd.DataFrame(); provenance=pd.DataFrame();counts={'missing':0,'ambiguous':0,'invalid':0,'valid':0,'revisions':0}
        for r in relevant:
            raw,values,states,availability=self.read_version(r)
            if r['kind']=='panel':
                mask=raw.stock_id.astype(str).eq(str(stock));raw,values,states,availability=[x.loc[mask] for x in [raw,values,states,availability]]
            if raw.empty: continue
            for status in ['missing','ambiguous','invalid','valid']: counts[status]+=int(states.eq(status).sum().sum())
            values=values.copy();availability=availability.copy()
            bad_bar=inconsistent_bars(raw)
            price_cols=[c for c in values if c.startswith('etl:adj_')]
            if price_cols:
                counts['invalid']+=int(values.loc[bad_bar,price_cols].notna().sum().sum())
                values.loc[bad_bar,price_cols]=np.nan
            values.index=raw.date; availability.index=raw.date
            # Future data dates and future publication flags are ineligible.
            day_limit=as_of.tz_convert(TZ).tz_localize(None).normalize()
            values=values.loc[values.index<=day_limit]
            availability=availability.reindex(values.index)
            for col in values:
                values[col]=values[col].where(availability[col].isna() | availability[col].le(as_of))
            index=result.index.union(values.index)
            cols=result.columns.union(values.columns,sort=False)
            result=result.reindex(index=index,columns=cols)
            provenance=provenance.reindex(index=index,columns=cols).astype(object)
            values=values.reindex(index=index,columns=cols)
            good=values.notna()
            counts['revisions']+=int((good & result.notna() & values.ne(result)).sum().sum())
            result=result.where(~good,values)
            provenance=provenance.where(~good,r['version'])
        result.index.name='date';provenance.index.name='date'
        return result.sort_index().reset_index(),provenance.sort_index().reset_index(),counts

    def lookup(self, stock, date, column, as_of):
        """Full raw/validity history of one value, including rejected updates."""
        out=[]
        for r in self.records(as_of):
            if r['kind'] not in ['market','panel'] or (r['kind']=='market' and r['stock_id']!=str(stock)): continue
            raw,values,states,availability=self.read_version(r)
            mask=raw.date.eq(pd.Timestamp(date))
            if r['kind']=='panel': mask &= raw.stock_id.astype(str).eq(str(stock))
            if column not in states: continue
            for i in raw.index[mask]:
                out.append(dict(stock_id=str(stock),date=str(date),column=column,source=r['source'],version=r['version'],
                    imported_at=r['first_seen'],raw_value=None if pd.isna(raw.loc[i,column]) else str(raw.loc[i,column]),
                    validity=states.loc[i,column],selection_status='invalid_bar' if column.startswith('etl:adj_') and inconsistent_bars(raw).loc[i] else states.loc[i,column],available_at=None if pd.isna(availability.loc[i,column]) else availability.loc[i,column].isoformat(),
                    effective_available_at=max(timestamp(r['first_seen']),availability.loc[i,column] if pd.notna(availability.loc[i,column]) else timestamp(r['first_seen'])).isoformat(),
                    eligible_at_snapshot=bool(states.loc[i,column]=='valid' and not (column.startswith('etl:adj_') and inconsistent_bars(raw).loc[i]) and (pd.isna(availability.loc[i,column]) or availability.loc[i,column]<=timestamp(as_of))),content_sha256=r['sha']))
        return out
