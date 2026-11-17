"""Validated, content-addressed ingestion. Never synthesize prices or labels."""
import io
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from src.common import ROOT, digest, json_write, path, provenance

OHLC = ['etl:adj_open', 'etl:adj_high', 'etl:adj_low', 'etl:adj_close']
VOLUME = ['price:成交股數', 'price:成交金額', 'price:成交筆數']


def universe(cfg):
    if cfg.get('version_store', {}).get('enabled', False):
        from src.data.versioned import selected_info
        return selected_info(cfg)
    file = path(cfg, 'info')
    if not file.exists():
        raise FileNotFoundError(f'Missing {file}; put teacher info.json here.')
    info = json.loads(file.read_text())
    for key, n in [('Top50@Y', 50), ('Top100@Y', 100)]:
        ids = [str(s) for s in info[key]]
        if len(ids) != n or len(set(ids)) != n:
            raise ValueError(f'{key} requires {n} unique stocks')
        info[key] = ids
    if not set(info['Top50@Y']) <= set(info['Top100@Y']):
        raise ValueError('Top50 must be contained in Top100')
    return info


def read_csv(file, stock=False):
    x = pd.read_csv(file)
    required = ['date'] + (OHLC + ['y'] if stock else [])
    if not set(required) <= set(x):
        raise ValueError(f'Schema missing {set(required)-set(x)}: {file}')
    x['date'] = pd.to_datetime(x.date, errors='raise')
    if x.date.isna().any() or (x.date != x.date.dt.normalize()).any():
        raise ValueError(f'Invalid date: {file}')
    if x.date.duplicated().any():
        raise ValueError(f'Duplicate dates within source: {file}')
    for c in x.columns.difference(['date']):
        x[c] = pd.to_numeric(x[c], errors='raise')
    return x.sort_values('date')


def clean_stock(x):
    x = x.copy()
    unknown_row = (x[OHLC] <= 0).all(axis=1)
    # Fully unknown placeholder rows must not turn signed sentinel values into observations.
    x.loc[unknown_row, x.columns.difference(['date'])] = np.nan
    for c in OHLC:
        x[c] = x[c].where(x[c] > 0)
    # Incomplete / inconsistent bars cannot supply targets or price features.
    ok = x[OHLC].notna().all(axis=1)
    ok &= x['etl:adj_high'] >= x[['etl:adj_open', 'etl:adj_close', 'etl:adj_low']].max(axis=1) - 1e-8
    ok &= x['etl:adj_low'] <= x[['etl:adj_open', 'etl:adj_close', 'etl:adj_high']].min(axis=1) + 1e-8
    x.loc[~ok, OHLC] = np.nan
    for c in VOLUME:
        if c in x:
            x[c] = x[c].where(x[c] >= 0)
    for c in x:
        if '持股比率' in c or c == 'RSI':
            x[c] = x[c].where(x[c].between(0, 100))
        elif c in ['SMA', 'ATR', 'BBANDS_upper', 'BBANDS_mid', 'BBANDS_lower']:
            x[c] = x[c].where(x[c] >= 0)
    # Signed flows, MACD and TX_OI retain legitimate -1. No blanket replace.
    x['y'] = x.y.where(x.y.isin([0, 1]))
    x['realized_return'] = (x['etl:adj_close'] / x['etl:adj_open'] - 1).where(ok)
    return x.replace([np.inf, -np.inf], np.nan)


def ingest_zips(cfg):
    incoming = path(cfg, 'incoming')
    incoming.mkdir(parents=True, exist_ok=True)
    dest = path(cfg, 'artifacts') / 'imports'
    dest.mkdir(parents=True, exist_ok=True)
    results = []
    for file in sorted(incoming.glob('*.zip')):
        sha = digest(file)
        folder = dest / sha
        if (folder / 'manifest.json').exists():
            results.append(folder)
            continue
        members = []
        # Validate the whole archive before making a durable import.
        with zipfile.ZipFile(file) as z:
            if sum(m.file_size for m in z.infolist()) > 1024**3:
                raise ValueError('ZIP uncompressed size exceeds 1 GiB')
            names = set()
            for member in z.infolist():
                p = PurePosixPath(member.filename)
                if p.is_absolute() or '..' in p.parts or '\\' in member.filename:
                    raise ValueError(f'Unsafe ZIP path: {member.filename}')
                if member.is_dir() or p.suffix.lower() != '.csv':
                    continue
                if p.name == 'global_data.csv':
                    target = Path('global') / p.name
                    stock = False
                elif p.stem.isdigit():
                    target = Path('market') / p.name
                    stock = True
                else:
                    continue  # templates are never auto-selected from an archive
                if str(target) in names:
                    raise ValueError(f'Duplicate ZIP destination {target}')
                names.add(str(target))
                content = z.read(member)
                read_csv(io.BytesIO(content), stock=stock)
                members.append((target, content))
        if not members:
            raise ValueError(f'No teacher market/global CSV files in {file}')
        folder.mkdir(parents=True, exist_ok=True)
        for rel, content in members:
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_bytes(content)
        json_write(folder / 'manifest.json', dict(source=str(file), sha256=sha, **provenance(cfg)))
        results.append(folder)
    return results


def load(cfg):
    if cfg.get('version_store', {}).get('enabled', False):
        from src.data.versioned import load_versioned
        return load_versioned(cfg)
    info = universe(cfg)
    roots = [ROOT / p for p in cfg['sources']]
    imports = ingest_zips(cfg)
    # Import order is first-seen timestamp, never ZIP filename or price date.
    roots += sorted(imports, key=lambda p: json.loads((p/'manifest.json').read_text())['created_at'])
    files = [p for root in roots for p in sorted(root.rglob('*.csv'))
             if p.name == 'global_data.csv' or (p.parent.name == 'market' and p.stem in info['Top100@Y'])]
    manifest = [dict(path=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                     sha256=digest(p), bytes=p.stat().st_size) for p in files]
    import hashlib
    fingerprint = hashlib.sha256((json.dumps(manifest, sort_keys=True)+digest(__file__)).encode()).hexdigest()
    # Preserve first-seen raw bytes, including source revisions, by content hash.
    objects = path(cfg, 'artifacts') / 'raw_objects'
    objects.mkdir(parents=True, exist_ok=True)
    for file, entry in zip(files, manifest):
        target = objects / (entry['sha256'] + '.csv')
        if not target.exists():
            shutil.copyfile(file, target)
    cache = path(cfg, 'artifacts') / 'data_cache' / f'{fingerprint}.pkl'
    if cache.exists():
        stocks, glob, audit = pd.read_pickle(cache)
        return stocks, glob, audit, info
    stock_frames, global_frames = {}, []
    duplicates, conflicts = 0, 0

    def merge(frames):
        nonlocal duplicates, conflicts
        x = pd.concat(frames, ignore_index=True)
        duplicates += int(x.date.duplicated().sum())
        for _, rows in x.loc[x.date.duplicated(keep=False)].groupby('date'):
            conflicts += int(len(rows.drop_duplicates()) > 1)
        # Latest complete source row wins, including missing updates; never
        # silently revive an older value superseded by an unknown revision.
        return x.drop_duplicates('date', keep='last').sort_values('date').reset_index(drop=True)

    for file in files:
        if file.name == 'global_data.csv':
            global_frames.append(read_csv(file))
        else:
            stock_frames.setdefault(file.stem, []).append(read_csv(file, stock=True))
    missing = set(info['Top100@Y']) - set(stock_frames)
    if missing:
        raise FileNotFoundError(f'Missing Top100 market CSVs: {sorted(missing)}')
    stocks = {s: clean_stock(merge(stock_frames[s])) for s in info['Top100@Y']}
    glob = merge(global_frames) if global_frames else pd.DataFrame(columns=['date'])
    by_stock = {s: dict(rows=len(x), start=str(x.date.min().date()), end=str(x.date.max().date()),
                       valid_labels=int(x.y.notna().sum()), invalid_bars=int(x[OHLC].isna().any(axis=1).sum()),
                       label_return_mismatch=int((x.y.notna() & x.realized_return.notna() &
                         (x.y != (x.realized_return > 0).astype(int))).sum()),
                       columns=x.columns.tolist()) for s, x in stocks.items()}
    audit = dict(fingerprint=fingerprint, files=manifest, by_stock=by_stock,
                 duplicate_dates=duplicates, conflicting_revisions=conflicts,
                 zip_count=len(imports), global_columns=glob.columns.tolist(),
                 warnings=[
                    'Historical publication timestamps unavailable. All backtests use declared conservative delay assumptions, not proven historical availability.',
                    'Adjusted OHLC vintage / corporate-action revision history unavailable. Stored raw snapshots only prove availability from collection onward.',
                    'Signed -1 values are retained; missing publication status for signed fields is ambiguous.',
                    'Previously inspected historical periods are research data, not an untouched final test.',
                 ], **provenance(cfg))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((stocks, glob, audit), cache)
    return stocks, glob, audit, info


def inspect(cfg):
    stocks, glob, audit, info = load(cfg)
    report = path(cfg, 'reports')
    report.mkdir(parents=True, exist_ok=True)
    json_write(report/'data_audit.json', audit)
    pd.DataFrame(audit['by_stock']).T.to_csv(report/'stock_audit.csv')
    pdf = ROOT/'final.pdf'
    if pdf.exists():
        from pypdf import PdfReader
        (report/'official_rules.txt').write_text('\n'.join(p.extract_text() for p in PdfReader(pdf).pages))
    print(json.dumps(dict(stocks=len(stocks), rows=sum(map(len, stocks.values())),
                          global_rows=len(glob), zip_count=audit['zip_count'],
                          report=str(report/'data_audit.json'), warnings=audit['warnings']), indent=2))
