"""Read-only audits of immutable predictions, independent of current model pointers.

No fit, ingestion, label read, model promotion or submission write is performed.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.common import ROOT, digest, json_write
from src.models.registry import CLASSIFIERS, directions

META = ('_age_trading_days', '_is_stale', '_is_missing_today', '_is_expired',
        '__age_days', '__stale', '__missing_fraction')
DEPENDENCIES = {
    'interaction__vix_momentum': ['global__^VIX__level', 'price__momentum_5'],
    'interaction__nasdaq_beta': ['global__^IXIC__ret_1', 'cross__beta_60'],
    'interaction__momentum_volume': ['price__momentum_5', 'volume__成交股數_surprise_20'],
    'interaction__momentum_volatility': ['price__momentum_5', 'price__volatility_20'],
    'interaction__relative_volume': ['cross__relative_strength', 'volume__成交股數_surprise_20'],
    'global__us_tw_relative': ['global__^IXIC__ret_1', 'global__^TWII__ret_1'],
}


def resolve_recorded(file, expected_sha=None, artifact_roots=()):
    """Resolve relocated repo files, but never substitute another model version."""
    file = Path(file)
    candidates = [file]
    if 'artifacts' in file.parts:
        suffix = file.parts[file.parts.index('artifacts')+1:]
        candidates += [Path(root).joinpath(*suffix) for root in artifact_roots]
    for marker in ['artifacts', 'reports', 'submissions']:
        if marker in file.parts:
            candidates.append(ROOT.joinpath(*file.parts[file.parts.index(marker):]))
    for p in candidates:
        if p.is_file() and (expected_sha is None or digest(p) == expected_sha):
            return p
    raise FileNotFoundError(f'Recorded artifact missing or SHA256 differs: {file}')


def load_evidence(metadata_file):
    metadata_file = Path(metadata_file)
    meta = json.loads(metadata_file.read_text())
    date = meta['prediction_date']
    artifact_roots = [p.parent for p in metadata_file.resolve().parents if p.name == 'predictions']
    evidence = None
    try:
        model_file = resolve_recorded(meta['model_file'], meta['model_sha256'], artifact_roots)
    except FileNotFoundError:
        matches = [p for p in (ROOT/'reports/diagnostics'/date).glob('*/original_evidence/*.joblib')
                   if digest(p) == meta['model_sha256']]
        if not matches:
            raise FileNotFoundError('Exact submitted model missing, including hashed evidence copies; refusing current.json fallback')
        model_file, evidence = matches[0], matches[0].parent
    try:
        snapshot = resolve_recorded(Path(meta['snapshot'])/'features.csv', artifact_roots=artifact_roots).parent
    except FileNotFoundError:
        if evidence is None:
            matches = list((ROOT/'reports/diagnostics'/date).glob('*/original_evidence/*_metadata.json'))
            for p in matches:
                if json.loads(p.read_text()).get('model_sha256') == meta['model_sha256']:
                    evidence = p.parent; break
        if evidence is None:
            raise FileNotFoundError('Exact saved feature snapshot missing; not rebuilding from current data')
        snapshot = evidence
    def saved(name):
        p = snapshot/name
        if p.exists():
            return p
        candidates = sorted(snapshot.glob('*_'+name))
        if not candidates:
            raise FileNotFoundError(f'Missing saved {name} in {snapshot}')
        return candidates[0]
    features, signals, submission = saved('features.csv'), saved('signals.csv'), saved(f'submission_{date}.csv')
    # Evidence copies have an existing independent pre-copy hash inventory.
    original_audit = snapshot.parent/'audit.json'
    if evidence is not None and original_audit.exists():
        hashes = json.loads(original_audit.read_text()).get('original_artifact_hashes', {})
        for p in [features, signals, submission]:
            base = p.name.split('_', 1)[1] if p.parent.name == 'original_evidence' else p.name
            expected = {sha for name, sha in hashes.items() if Path(name).name == base}
            if expected and digest(p) not in expected:
                raise ValueError(f'Evidence hash mismatch: {p}')
    fresh = snapshot/'feature_freshness.csv'
    if not fresh.exists() and evidence is not None:
        fresh = evidence.parent/'feature_freshness.csv'
    return meta, model_file, features, signals, submission, fresh


def raw_predictions(bundle, frame):
    features, choice = bundle['features'], bundle['choice']
    if len(features) != len(set(features)):
        raise ValueError('Duplicate model input names')
    if frame.stock_id.duplicated().any():
        raise ValueError('Duplicate stock IDs')
    values = frame[features].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError('Infinite model inputs; refuse prediction instead of defaulting to zero')
    signals, types = {}, {}
    for name, pipeline in bundle['models'].items():
        expected = features+['stock_id']
        if hasattr(pipeline, 'feature_names_in_') and list(pipeline.feature_names_in_) != expected:
            raise ValueError(f'{name}: bundle and fitted column order differ')
        if list(pipeline['pre'].transformers_[0][2]) != features:
            raise ValueError(f'{name}: numeric selector differs from fitted feature list')
        x = frame[expected]
        types[name] = type(pipeline['model']).__name__
        if name in CLASSIFIERS:
            classes = np.asarray(pipeline.classes_)
            if classes.tolist() != [0, 1]:
                raise ValueError(f'Unexpected positive-class ordering: {classes}')
            signals[name] = pipeline.predict_proba(x)[:, 1]
        else:
            signals[name] = pipeline.predict(x)
        if not np.isfinite(signals[name]).all():
            raise ValueError(f'{name}: nonfinite raw outputs')
    if choice.startswith('always_'):
        raw = np.full(len(frame), float(choice == 'always_up')); threshold = .5
    elif choice == 'ensemble':
        raw = np.mean([bundle['calibration'][n]['offset']+bundle['calibration'][n]['slope']*s for n, s in signals.items()], axis=0)
        threshold = 0.
    else:
        raw = signals[choice]; threshold = .5 if choice in CLASSIFIERS else 0.
    return np.asarray(raw), threshold, signals, types


def compare_saved(raw, threshold, saved, submission):
    expected = (raw > threshold).astype(int)
    observed = pd.to_numeric(saved.prediction, errors='raise').to_numpy()
    submitted = pd.to_numeric(submission.iloc[:, 1], errors='raise').to_numpy()
    return dict(raw_matches_saved=bool(np.allclose(raw, saved.signal, atol=1e-12, rtol=0)),
                conversion_mismatches=int((observed != expected).sum()),
                positive_margin_but_down=int(((raw > threshold) & (observed == 0)).sum()),
                submission_mismatches=int((submitted != observed).sum()),
                invalid_saved_values=int((~np.isin(observed, [0, 1])).sum()),
                invalid_submission_values=int((~np.isin(submitted, [0, 1])).sum()))


def feature_drift(bundle, frame):
    """Exact fitted scaler z-scores; quantile bins from frozen training counts.

    Percentile intervals are approximate decile bins, never exact empirical ranks.
    This compares the original rolling training window, not a fabricated 60-day slice.
    """
    choice = bundle['choice']
    model = bundle['models'].get(choice) or next(iter(bundle['models'].values()), None)
    if model is None:
        return pd.DataFrame(), pd.DataFrame(), None
    features = bundle['features']
    pre = model['pre']; numeric = pre['numeric']
    imp = numeric['impute'].transform(frame[features])
    z = numeric['scale'].transform(imp)
    transformed = pre.transform(frame[features+['stock_id']])
    np.testing.assert_allclose(transformed[:, pre.output_indices_['numeric']], z, atol=1e-12, rtol=0)
    refs = bundle.get('training_reference', {})
    rows, detail = [], []
    for j, name in enumerate(features):
        v = frame[name].to_numpy(dtype=float)
        zz = z[:, j]
        ref = refs.get(name, {})
        edges, counts = np.asarray(ref.get('edges', [])), np.asarray(ref.get('counts', []), dtype=float)
        psi, low, high = None, np.full(len(v), np.nan), np.full(len(v), np.nan)
        if len(edges) > 1 and len(counts):
            pa = counts/counts.sum()
            observed = np.histogram(v[np.isfinite(v)], bins=edges)[0].astype(float)
            if observed.sum():
                pb = observed/observed.sum()
                pa, pb = np.maximum(pa, 1e-4), np.maximum(pb, 1e-4)
                pa, pb = pa/pa.sum(), pb/pb.sum()
                psi = float(((pb-pa)*np.log(pb/pa)).sum())
            bins = np.clip(np.searchsorted(edges, v, side='right')-1, 0, len(counts)-1)
            cumulative = np.r_[0., np.cumsum(counts/counts.sum())]
            low, high = cumulative[bins], cumulative[bins+1]
            low[~np.isfinite(v)], high[~np.isfinite(v)] = np.nan, np.nan
        finite = v[np.isfinite(v)]
        rows.append(dict(feature=name, category='freshness_metadata' if name.endswith(META) else 'value',
                         inference_min=float(finite.min()) if len(finite) else np.nan,
                         inference_max=float(finite.max()) if len(finite) else np.nan,
                         inference_mean=float(finite.mean()) if len(finite) else np.nan,
                         fitted_training_mean=float(numeric['scale'].mean_[j]),
                         fitted_training_std=float(np.sqrt(numeric['scale'].var_[j])),
                         max_abs_z=float(np.max(np.abs(zz))), mean_z=float(np.mean(zz)),
                         constant_training_changed=bool(numeric['scale'].var_[j] == 0 and np.any(zz != 0)),
                         nan_count=int(np.isnan(v).sum()), inf_count=int(np.isinf(v).sum()),
                         distinct_values=int(len(np.unique(finite))), psi=psi))
        detail.extend(dict(stock_id=s, feature=name, value=a, scaled_z=b,
                           train_percentile_low=c, train_percentile_high=d, was_imputed=bool(np.isnan(a)))
                      for s, a, b, c, d in zip(frame.stock_id, v, zz, low, high))
    return pd.DataFrame(rows).sort_values('max_abs_z', ascending=False), pd.DataFrame(detail), (model, transformed)


def history_distribution(file, name, cutoff):
    h = pd.read_csv(file, dtype={'stock_id': str}, parse_dates=['date'])
    h = h.loc[(h.model == name) & (h.date < pd.Timestamp(cutoff))].copy()
    if h.empty:
        raise ValueError(f'No prior OOS records for {name}')
    if h.duplicated(['date', 'stock_id']).any():
        raise ValueError('Duplicate historical prediction rows')
    if not h.groupby('date').stock_id.nunique().eq(50).all():
        raise ValueError('Incomplete historical Top50 dates')
    h['recomputed'] = directions(name, h.signal)
    if not h.recomputed.eq(h.pred).all():
        raise ValueError('Historical raw-to-direction mismatch')
    daily = h.groupby('date').agg(up=('pred', 'sum'), n=('stock_id', 'size'),
        raw_min=('signal', 'min'), raw_max=('signal', 'max'), raw_mean=('signal', 'mean'),
        raw_std=('signal', 'std'), fold=('fold', 'first')).reset_index()
    daily['all_down'] = daily.up.eq(0); daily['all_up'] = daily.up.eq(50)
    daily['near_uniform'] = daily.up.le(2) | daily.up.ge(48)
    return daily


def attach_sources(values, frame, fresh):
    """Attach archived source evidence, including dependencies of interactions.

    Derived source_date denotes latest known direct input date; all direct dates
    are retained in source_dependencies. Unknown lineage stays explicitly absent.
    """
    lookup = fresh.set_index(['stock_id', 'feature']) if len(fresh) else None
    field_names = ['source_date', 'age_trading_days', 'is_stale', 'is_missing_today', 'is_expired']
    from functools import lru_cache
    stock_rows = {stock: row for stock, row in frame.set_index('stock_id').iterrows()}
    @lru_cache(maxsize=None)
    def resolve(stock, feature):
        row = stock_rows[stock]
        for suffix in META:
            if feature.endswith(suffix):
                feature = feature.removesuffix(suffix); break
        if lookup is not None:
            for key in [feature, feature+'_latest_valid']:
                if (stock, key) in lookup.index:
                    item = lookup.loc[(stock, key)]
                    return {f: item[f] for f in field_names}, []
        if feature+'__source_date' in frame:
            return {'source_date': row[feature+'__source_date']}, []
        dependencies = DEPENDENCIES.get(feature, [])
        if dependencies:
            evidence = []
            for name in dependencies:
                info, _ = resolve(stock, name)
                evidence.append(dict(feature=name, **info))
            known = [e['source_date'] for e in evidence if pd.notna(e.get('source_date'))]
            result = {'source_date': max(known)} if len(known) == len(evidence) else {}
            ages = [e['age_trading_days'] for e in evidence if pd.notna(e.get('age_trading_days'))]
            if len(ages) == len(evidence):
                result['age_trading_days'] = min(ages)
            return result, evidence
        return {}, []
    result = values.copy()
    for f in field_names:
        result[f] = None
    evidence_json = []
    for idx, row in result.iterrows():
        info, evidence = resolve(row.stock_id, row.feature)
        for field, value in info.items():
            result.at[idx, field] = value
        evidence_json.append(json.dumps(evidence, default=str))
    result['source_dependencies'] = evidence_json
    return result


def run(metadata_file, output, history=None):
    output = Path(output)
    if output.exists():
        raise ValueError('Choose a new output directory; original evidence is never overwritten')
    meta, model_file, feature_file, signal_file, submission_file, fresh_file = load_evidence(metadata_file)
    protected = {str(p): digest(p) for p in [Path(metadata_file), model_file, feature_file, signal_file, submission_file]}
    bundle = joblib.load(model_file)  # local trusted artifact whose hash was verified
    if bundle['version'] != meta['model_version'] or bundle['choice'] != meta['model_choice']:
        raise ValueError('Metadata/model version mismatch')
    frame = pd.read_csv(feature_file, dtype={'stock_id': str}, parse_dates=['date'])
    saved = pd.read_csv(signal_file, dtype={'stock_id': str})
    submitted = pd.read_csv(submission_file, dtype=str)
    if submitted.shape != (50, 2):
        raise ValueError('Submission requires exactly 50 rows and two columns')
    if frame.stock_id.tolist() != saved.stock_id.tolist() or frame.stock_id.tolist() != submitted.iloc[:, 0].tolist():
        raise ValueError('Saved input/signal/submission stock ordering mismatch')
    if len(frame) != 50 or not frame.date.eq(pd.Timestamp(meta['prediction_date'])).all():
        raise ValueError('Expected 50 inference rows for the exact requested date')
    output.mkdir(parents=True)
    raw, threshold, members, types = raw_predictions(bundle, frame)
    checks = compare_saved(raw, threshold, saved, submitted)
    current_submission = None
    if meta.get('file'):
        try:
            current_submission = resolve_recorded(meta['file'])
        except FileNotFoundError:
            pass
    if current_submission is not None:
        published = pd.read_csv(current_submission, dtype=str)
        checks['published_submission_mismatch'] = int(not published.equals(submitted))
        protected[str(current_submission)] = digest(current_submission)
    debug = pd.DataFrame(dict(stock_id=frame.stock_id, raw_prediction=raw, threshold=threshold,
        decision_margin=raw-threshold, expected_prediction=(raw > threshold).astype(int),
        final_prediction=saved.prediction, prediction_probability=raw if bundle['choice'] in CLASSIFIERS else np.nan,
        has_nan=frame[bundle['features']].isna().any(axis=1),
        has_inf=np.isinf(frame[bundle['features']].to_numpy(dtype=float)).any(axis=1),
        model_name=bundle['choice'], model_type=types.get(bundle['choice'], bundle['choice'])))
    drift, values, transformed = feature_drift(bundle, frame)
    fresh = pd.read_csv(fresh_file, dtype={'stock_id': str}) if fresh_file.exists() else pd.DataFrame()
    if len(fresh):
        fresh.to_csv(output/'feature_freshness.csv', index=False)
    values = attach_sources(values, frame, fresh)
    old_quality = feature_file.parent.parent/'feature_input_quality.csv' if feature_file.parent.name == 'original_evidence' else None
    if old_quality is not None and old_quality.exists():
        quality = pd.read_csv(old_quality)
        drift = drift.merge(quality[['feature', 'training_min', 'training_max']], on='feature', how='left', validate='one_to_one')
        drift['outside_saved_training_range'] = (drift.inference_min < drift.training_min) | (drift.inference_max > drift.training_max)
    contribution_summary = None
    per_stock_contributions = pd.DataFrame({'stock_id': frame.stock_id})
    primary = []
    if transformed is not None:
        model, matrix = transformed; estimator = model['model']
        if hasattr(estimator, 'coef_') and np.asarray(estimator.coef_).ndim == 1:
            coef = estimator.coef_; names = model['pre'].get_feature_names_out()
            contributions = matrix*coef
            reconstruction = float(estimator.intercept_)+contributions.sum(axis=1)
            np.testing.assert_allclose(reconstruction, raw, atol=1e-12, rtol=0)
            cs = pd.DataFrame({'feature': names, 'coefficient': coef, 'mean_contribution': contributions.mean(axis=0)})
            cs.to_csv(output/'linear_contributions.csv', index=False)
            per_stock_contributions['intercept'] = float(estimator.intercept_)
            per_stock_contributions['raw_prediction'] = raw
            for i in np.flatnonzero(coef != 0):
                per_stock_contributions[names[i]] = contributions[:, i]
            per_stock_contributions.to_csv(output/'per_stock_contributions.csv', index=False)
            active = np.flatnonzero(coef != 0)
            primary = [names[i].removeprefix('numeric__') for i in active if names[i].startswith('numeric__')]
            contribution_summary = dict(intercept=float(estimator.intercept_), nonzero=int(len(active)), total=len(coef),
                mean_feature_contribution=float(contributions.sum(axis=1).mean()), reconstructed=True)
    if not primary:
        primary = drift.loc[drift.category.eq('value'), 'feature'].head(5).tolist()
    for feature in primary[:10]:
        if feature not in frame:
            continue
        debug[feature] = frame[feature].to_numpy()
        selected = values.loc[values.feature.eq(feature)].set_index('stock_id').reindex(debug.stock_id)
        debug[feature+'__z'] = selected.scaled_z.to_numpy()
        for field in ['source_date', 'age_trading_days', 'source_dependencies']:
            if field in selected:
                debug[feature+'__'+field] = selected[field].to_numpy()
    for feature in primary:
        if feature+'__source_date' in frame:
            mapping = frame.set_index('stock_id')[feature+'__source_date']
            values.loc[values.feature.eq(feature), 'source_date'] = values.loc[values.feature.eq(feature), 'stock_id'].map(mapping)
            debug[feature+'__source_date'] = debug.stock_id.map(mapping)
    debug.to_csv(output/'per_stock_debug.csv', index=False)
    drift.to_csv(output/'feature_drift.csv', index=False)
    values.to_csv(output/'feature_values.csv', index=False)
    pd.DataFrame({'stock_id': frame.stock_id, **members}).to_csv(output/'member_raw_predictions.csv', index=False)
    historical = None
    if history:
        daily = history_distribution(history, bundle['choice'], meta['prediction_date'])
        daily.to_csv(output/'historical_daily_distribution.csv', index=False)
        daily.loc[daily.near_uniform].to_csv(output/'historical_uniform_dates.csv', index=False)
        historical = dict(days=len(daily), all_down=int(daily.all_down.sum()), all_up=int(daily.all_up.sum()),
                          near_uniform=int(daily.near_uniform.sum()), source=str(history), sha256=digest(history))
    current_pointer = ROOT/'artifacts/models/current.json'
    pointer_version = json.loads(current_pointer.read_text()).get('version') if current_pointer.exists() else None
    asof = pd.Timestamp(meta['input_as_of']) if meta.get('input_as_of') else None
    deadline = pd.Timestamp(meta['prediction_date'], tz='Asia/Taipei')+pd.Timedelta(hours=9)
    summary = dict(model_name=bundle['choice'], model_type=debug.model_type.iloc[0], model_version=bundle['version'],
        published_submission=str(current_submission) if current_submission else None,
        published_sha_matches_metadata=(digest(current_submission) == meta.get('sha256')) if current_submission else None,
        original_model_path=meta['model_file'], resolved_model_path=str(model_file), model_sha256=digest(model_file),
        current_pointer_version=pointer_version, current_pointer_matches_submission=pointer_version == bundle['version'],
        raw_min=float(raw.min()), raw_max=float(raw.max()), raw_mean=float(raw.mean()), threshold=threshold,
        up=int(debug.final_prediction.sum()), down=int(debug.final_prediction.eq(0).sum()),
        all_same_class=bool(debug.final_prediction.nunique() == 1), unique_raw=int(len(np.unique(raw))),
        input_nan_cells=int(frame[bundle['features']].isna().sum().sum()), input_inf_cells=int(debug.has_inf.sum()),
        column_order_verified=True, serialized_preprocessing_verified=True,
        unknown_stock_categories=int((~frame.stock_id.isin(next(iter(bundle['models'].values()))['pre']['stock'].categories_[0])).sum()) if bundle['models'] else 0,
        input_as_of=meta.get('input_as_of'), before_deadline=bool(asof < deadline) if asof is not None else None,
        source_lineage_convention='Derived source_date is latest direct input date; dependencies retained. Cross-sectional full Top100 lineage not inferred from Top50 alone.',
        drift_caveat='Top50 single-day vs rolling Top100 training; shared global levels are one daily observation repeated across stocks. PSI alone is not a drift significance test.',
        prior_training_range_source=str(old_quality) if old_quality is not None and old_quality.exists() else None,
        latest_price_source=str(frame['price__source_date'].max()) if 'price__source_date' in frame else meta.get('latest_feature_source'),
        training_end=bundle['training_end'], training_reference_window='original fitted rolling training window; scaler moments and quantile bins',
        recent_60_day_reference='not independently recomputed by quick audit; frozen fitted-window moments and decile bins used',
        missing_freshness_records=int(values.source_date.isna().sum()) if 'source_date' in values else len(values),
        linear=contribution_summary, historical=historical, checks=checks)
    summary['original_evidence_unchanged'] = all(digest(p) == sha for p, sha in protected.items())
    summary['passed'] = bool(checks['raw_matches_saved'] and not any(checks[k] for k in checks if k != 'raw_matches_saved')
                             and summary['original_evidence_unchanged'] and summary['unknown_stock_categories'] == 0)
    json_write(output/'summary.json', summary)
    print(debug[['stock_id', 'raw_prediction', 'threshold', 'final_prediction', 'prediction_probability', 'has_nan', 'has_inf', 'model_type']].to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
