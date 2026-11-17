"""Causal, conservative date-to-availability as-of feature joins.

Source dates are not publication timestamps. Delays are explicit assumptions;
no source column, including y, is ever merged directly onto a target date.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from src.common import path, json_write
from src.data.pipeline import OHLC, VOLUME, load

GROUPS = {'A': ['price'], 'B': ['price', 'volume'],
          'C': ['price', 'volume', 'institutional'],
          'D': ['price', 'volume', 'institutional', 'technical'],
          'E': ['price', 'volume', 'institutional', 'technical', 'global'],
          'F': ['price', 'volume', 'institutional', 'technical', 'global', 'cross', 'interaction']}


def ratio(a, b):
    return a / b.replace(0, np.nan)


def price_library(x, windows):
    c, o, h, l = [x[f'etl:adj_{s}'] for s in ['close', 'open', 'high', 'low']]
    r = c.pct_change(fill_method=None)
    result = dict(intraday=c/o-1, ret_1=r, gap=o/c.shift()-1,
                  range=(h-l)/o, location=ratio(c-l, h-l), acceleration=r-r.shift())
    for n in windows:
        result[f'momentum_{n}'] = c/c.shift(n)-1
        result[f'mean_{n}'] = r.rolling(n, min_periods=n).mean()
        if n > 1:
            result[f'volatility_{n}'] = r.rolling(n).std()
        if n >= 5:
            result[f'skew_{n}'] = r.rolling(n).skew()
            result[f'kurt_{n}'] = r.rolling(n).kurt()
        result[f'drawdown_{n}'] = c/c.rolling(n).max()-1
        result[f'ma_distance_{n}'] = c/c.rolling(n).mean()-1
        result[f'min_distance_{n}'] = c/c.rolling(n).min()-1
    return pd.DataFrame(result, index=x.index)


def stock_libraries(x, windows):
    c, h, l = [x[f'etl:adj_{s}'] for s in ['close', 'high', 'low']]
    r = c.pct_change(fill_method=None)
    valid_bars = x[OHLC].notna().all(axis=1)
    libs = {'price': price_library(x.loc[valid_bars], windows).reindex(x.index)}
    vol = {}
    for col in VOLUME:
        if col not in x:
            continue
        s = x[col]
        name = col.split(':')[-1]
        vol[f'{name}_change'] = s.pct_change(fill_method=None)
        for n in [5, 20, 60]:
            vol[f'{name}_surprise_{n}'] = ratio(s, s.rolling(n).mean())
        vol[f'{name}_volatility'] = ratio(s.rolling(20).std(), s.rolling(20).mean())
    if set(VOLUME) <= set(x):
        v, amount, trades = [x[k] for k in VOLUME]
        vol['average_trade_size'] = ratio(v, trades)
        vol['value_per_trade'] = ratio(amount, trades)
        vol['money_flow_proxy'] = ratio((np.sign(r)*v).rolling(5).sum(), v.rolling(5).sum())
        vol['price_volume'] = r * ratio(v, v.rolling(20).mean())
    libs['volume'] = pd.DataFrame(vol, index=x.index)
    inst = {}
    # Only explicitly named share-count flows are divided by share volume.
    flows = [k for k in x if k.startswith('institutional_') and '股數' in k]
    for j, col in enumerate(flows):
        inst[f'flow_{j}_level'] = x[col]
        if VOLUME[0] in x:
            inst[f'flow_{j}_ratio'] = ratio(x[col], x[VOLUME[0]])
            for n in [3, 5, 10, 20]:
                inst[f'flow_{j}_sum_ratio_{n}'] = ratio(x[col].rolling(n).sum(), x[VOLUME[0]].rolling(n).sum())
            inst[f'flow_{j}_momentum'] = inst[f'flow_{j}_ratio'] * r
    if flows:
        inst['flow_agreement'] = np.sign(x[flows]).mean(axis=1)
    for col in x:
        if '持股比率' in col:
            inst['foreign_holding'] = x[col]
            inst['foreign_holding_change'] = x[col].diff()
    libs['institutional'] = pd.DataFrame(inst, index=x.index)
    # Recompute indicators from historical bars. Supplied indicator vintage
    # and corporate-action recalculation conventions cannot be established.
    c, h, l = [x.loc[valid_bars, f'etl:adj_{s}'] for s in ['close', 'high', 'low']]
    r = c.pct_change(fill_method=None)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    true_range = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    mid, std = c.rolling(20).mean(), c.rolling(20).std()
    libs['technical'] = pd.DataFrame(dict(
        rsi=100-100/(1+ratio(gain, loss)), macd=macd/c,
        macd_signal=macd.ewm(span=9, adjust=False).mean()/c,
        macd_hist=(macd-macd.ewm(span=9, adjust=False).mean())/c,
        atr=true_range.rolling(14).mean()/c,
        bb_width=4*std/mid, bb_position=ratio(c-mid, 4*std),
        ema_distance=c/c.ewm(span=20, adjust=False).mean()-1,
        trend_strength=ratio(r.rolling(20).mean(), r.rolling(20).std()),
        volatility_regime=ratio(r.rolling(5).std(), r.rolling(60).std()),
    ), index=x.index)
    return libs


def asof_features(targets, source_dates, values, delay, group, max_age):
    left = pd.DataFrame({'date': pd.to_datetime(targets)}).sort_values('date')
    right = values.copy().replace([np.inf, -np.inf], np.nan)
    right.columns = [f'{group}__{c}' for c in right.columns]
    cols = right.columns.tolist()
    right[f'{group}__source_date'] = np.array(source_dates)
    right['available_date'] = pd.to_datetime(np.array(source_dates)) + pd.Timedelta(days=delay)
    joined = pd.merge_asof(left, right.sort_values('available_date'), left_on='date',
                           right_on='available_date', direction='backward', allow_exact_matches=True)
    age = (joined.date-joined[f'{group}__source_date']).dt.days
    joined[f'{group}__age_days'] = age
    joined[f'{group}__stale'] = (age.isna() | (age > max_age)).astype(float)
    joined.loc[age.isna() | (age > max_age), cols] = np.nan
    joined[f'{group}__missing_fraction'] = joined[cols].isna().mean(axis=1)
    # Keep source dates for audit; they are not model inputs.
    return joined.drop(columns='available_date')


def global_library(glob, targets, policy, cfg=None, calendar=None):
    result = pd.DataFrame({'date': pd.to_datetime(targets)}).sort_values('date')
    for col in glob.columns.difference(['date']):
        s = glob[['date', col]].copy()
        positive_cols = [c for c in glob if c not in ['date', 'TX_OI']]
        if col == 'TX_OI' and positive_cols and not (cfg or {}).get('feature_freshness',{}).get('enabled'):
            s[col] = s[col].where((glob[positive_cols] > 0).any(axis=1))
        if col != 'TX_OI' and (not (cfg or {}).get('feature_freshness',{}).get('enabled') or str(col).startswith('^')):
            s[col] = s[col].where(s[col] > 0)
        full_source=s.copy()
        s=s.dropna()
        if s.empty and not (cfg or {}).get('feature_freshness',{}).get('enabled'):
            continue
        v = s[col]
        vals = {'level': v, 'change': v.diff(), 'zscore': ratio(v-v.rolling(20).mean(), v.rolling(20).std()),
                'trend': ratio(v, v.rolling(20).mean())-1}
        if col != 'TX_OI' and (not (cfg or {}).get('feature_freshness',{}).get('enabled') or str(col).startswith('^')):
            for n in [1, 3, 5]:
                vals[f'ret_{n}'] = v.pct_change(n, fill_method=None)
            vals['volatility'] = v.pct_change(fill_method=None).rolling(20).std()
        if (cfg or {}).get('feature_freshness',{}).get('enabled'):
            from src.features.freshness import bounded_asof
            field_delay=policy['global_days']
            if cfg.get('_observed_replay') and col not in cfg.get('feature_freshness',{}).get('observed_same_day_global_fields',['^GSPC','^IXIC','^VIX']):
                # Taiwan/Korea closes and local OI are not a pre-open outcome.
                field_delay=max(1,field_delay)
            joined = bounded_asof(targets,full_source.date,pd.DataFrame(vals).reindex(full_source.index),field_delay,f'global__{col}',cfg,calendar)
        else:
            joined = asof_features(targets, s.date, pd.DataFrame(vals), policy['global_days'],
                                   f'global__{col}', policy['max_staleness_days'])
        result = result.merge(joined, on='date', validate='one_to_one')
    if all(f'global__{c}__ret_1' in result for c in ['^IXIC', '^TWII']):
        result=result.copy()
        result['global__us_tw_relative'] = result['global__^IXIC__ret_1']-result['global__^TWII__ret_1']
    return result


def build(stocks, glob, cfg, target_date=None):
    policy = dict(cfg['availability'])
    fresh = cfg.get('feature_freshness',{}).get('enabled',False)
    if cfg.get('_observed_replay'):
        for key in ['price_days','volume_days','institutional_days','technical_days','global_days']:
            policy[key]=1
        # Global covariates actually read before submission may carry today's
        # provider date; they are not Taiwan target Open/Close or labels.
        policy['global_days']=0
    # Calendar is observed Taiwan stock dates, not US dates or business-day guesses.
    dates = pd.DatetimeIndex(sorted(set().union(*(set(x.loc[x[OHLC].notna().all(axis=1), 'date']) for x in stocks.values()))))
    last_observed=dates.max()
    age_calendar=dates
    if target_date is not None:
        t = pd.Timestamp(target_date)
        dates = dates[dates <= t].union(pd.DatetimeIndex([t]))
        age_calendar=dates
        if fresh and pd.notna(last_observed) and t>last_observed:
            age_calendar=dates.union(pd.bdate_range(last_observed+pd.Timedelta(days=1),t))
    market_calendar=dates
    if cfg.get('_build_recent_only'):
        dates=dates[-max(120,max(cfg['windows'])+60):]
    frames = []
    for stock, x in stocks.items():
        x = x.sort_values('date').reset_index(drop=True)
        if target_date is not None:
            x = x.loc[x.date <= pd.Timestamp(target_date)].reset_index(drop=True)
        base = pd.DataFrame({'date': dates})
        base['stock_id'] = stock
        base = base.merge(x[['date', 'y', 'realized_return']], on='date', how='left', validate='one_to_one')
        base['label_available_date'] = base.date + pd.Timedelta(days=policy['label_days'])
        if '_label_available_date' in x:
            base=base.merge(x[['date','_label_available_date']],on='date',how='left',validate='one_to_one')
            base['label_available_date']=pd.concat([base.label_available_date,base['_label_available_date']],axis=1).max(axis=1)
            base=base.drop(columns='_label_available_date')
        valid_history = (x.set_index('date').reindex(market_calendar).rename_axis('date').reset_index() if fresh
                         else x.loc[x[OHLC].notna().all(axis=1)].reset_index(drop=True))
        for group, values in stock_libraries(valid_history, cfg['windows']).items():
            # Empty placeholder rows cannot advance a feature block's freshness.
            if fresh:
                from src.features.freshness import bounded_asof
                joined = bounded_asof(dates, valid_history.date, values, policy[f'{group}_days'],group,cfg,age_calendar)
            else:
                valid = values.notna().any(axis=1)
                joined = asof_features(dates, valid_history.loc[valid, 'date'], values.loc[valid],
                                       policy[f'{group}_days'], group, policy['max_staleness_days'])
            base = base.merge(joined, on='date', validate='one_to_one')
        if fresh:
            from src.features.freshness import bounded_asof
            provided=[c for c in ['RSI','SMA','MACD','ATR','BBANDS_upper','BBANDS_mid','BBANDS_lower'] if c in valid_history]
            if provided:
                values=valid_history[provided].rename(columns={c:c+'_latest_valid' for c in provided})
                joined=bounded_asof(dates,valid_history.date,values,policy['technical_days'],'technical',cfg,age_calendar)
                # Distinct names preserve the existing recomputed technical indicators.
                base=base.merge(joined.drop(columns=['technical__source_date','technical__stale','technical__missing_fraction']),on='date',validate='one_to_one')
        frames.append(base)
    data = pd.concat(frames, ignore_index=True).sort_values(['date', 'stock_id']).reset_index(drop=True)
    g = global_library(glob, dates, policy, cfg, age_calendar)
    data = data.merge(g, on='date', how='left', validate='many_to_one').copy()
    # Each cross-sectional constituent has already passed its own availability join.
    group = data.groupby('date')
    ret = 'price__ret_1'
    data['cross__return_rank'] = group[ret].rank(pct=True)
    data['cross__market_mean'] = group[ret].transform('mean')
    data['cross__market_median'] = group[ret].transform('median')
    data['cross__dispersion'] = group[ret].transform('std')
    data['cross__breadth'] = data[ret].gt(0).where(data[ret].notna()).groupby(data.date).transform('mean')
    data['cross__coverage'] = group[ret].transform('count') / len(stocks)
    data['cross__relative_strength'] = data[ret] - data['cross__market_mean']
    for col, name in [('price__volatility_20', 'volatility'), ('volume__成交股數_surprise_20', 'volume')]:
        if col in data:
            data[f'cross__{name}_rank'] = group[col].rank(pct=True)
    beta = pd.Series(np.nan, index=data.index)
    corr = beta.copy()
    for _, part in data.groupby('stock_id', sort=False):
        a, b = part[ret], part['cross__market_mean']
        beta.loc[part.index] = a.rolling(60, min_periods=40).cov(b).to_numpy() / b.rolling(60, min_periods=40).var().replace(0, np.nan).to_numpy()
        corr.loc[part.index] = a.rolling(60, min_periods=40).corr(b).to_numpy()
    data['cross__beta_60'] = beta
    data['cross__correlation_60'] = corr
    for a, b, name in [('price__momentum_5', 'volume__成交股數_surprise_20', 'momentum_volume'),
                        ('price__momentum_5', 'price__volatility_20', 'momentum_volatility'),
                        ('cross__relative_strength', 'volume__成交股數_surprise_20', 'relative_volume'),
                        ('global__^IXIC__ret_1', 'cross__beta_60', 'nasdaq_beta'),
                        ('global__^VIX__level', 'price__momentum_5', 'vix_momentum')]:
        if a in data and b in data:
            data[f'interaction__{name}'] = data[a]*data[b]
    if fresh:
        data['calendar_is_estimated']=data.date.gt(last_observed).astype('uint8')
    data=data.replace([np.inf, -np.inf], np.nan)
    data.attrs['freshness_variant']=cfg.get('feature_freshness',{}).get('variant') if fresh else None
    return data


def columns(data, feature_set='F'):
    groups = GROUPS[feature_set]
    return [c for c in data if any(c.startswith(g+'__') for g in groups)
            and not c.endswith('__source_date') and pd.api.types.is_numeric_dtype(data[c])
            and (data.attrs.get('freshness_variant') not in ['A','B'] or not (c.endswith(('_age_trading_days','_is_stale','_is_missing_today','_is_expired','__stale','__missing_fraction','__age_days'))))]


def cached(cfg, target_date=None):
    if cfg.get('version_store',{}).get('enabled'):
        from src.features.replay import cached_versioned
        return cached_versioned(cfg,target_date)
    stocks, glob, audit, info = load(cfg)
    spec = dict(fingerprint=audit['fingerprint'], availability=cfg['availability'], windows=cfg['windows'],
                target=str(target_date), version='pit-v1')
    # Code hash invalidates the cache after feature or cleaning changes.
    from src.common import digest
    from src.data import pipeline
    spec['code'] = digest(__file__) + digest(pipeline.__file__)
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    file = path(cfg, 'artifacts')/'feature_cache'/f'{key}.pkl'
    if file.exists():
        data = pd.read_pickle(file)
    else:
        data = build(stocks, glob, cfg, target_date)
        file.parent.mkdir(parents=True, exist_ok=True)
        data.to_pickle(file)
    return data, dict(cache_key=key, **audit), info


def build_command(cfg):
    data, audit, _ = cached(cfg)
    cols = columns(data, cfg['feature_set'])
    json_write(path(cfg, 'artifacts')/'feature_manifest.json', dict(
        features=cols, rows=len(data), start=data.date.min(), end=data.date.max(),
        cache_key=audit['cache_key'], availability=cfg['availability'], warnings=audit['warnings']))
    print(f'Built {len(data)} rows, {len(cols)} numeric features; cache {audit["cache_key"]}')
