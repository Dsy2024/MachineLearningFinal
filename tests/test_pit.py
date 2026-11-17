"""Synthetic fixtures test invariants; no fixture is used as market evidence."""
import copy
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from src.common import config
from src.data.pipeline import clean_stock, ingest_zips, read_csv
from src.features.pipeline import asof_features, build, columns
from src.models.registry import training_rows
from src.submission.pipeline import template, validate
from src.validation.metrics import bootstrap, score_rows


@pytest.fixture
def cfg(tmp_path):
    c = config()
    c.update(artifacts=str(tmp_path/'artifacts'), reports=str(tmp_path/'reports'), incoming=str(tmp_path/'incoming'),version_store={'enabled':False},feature_freshness={'enabled':False})
    return c


@pytest.fixture
def stocks():
    days = pd.bdate_range('2025-01-01', periods=100)
    result = {}
    for j, stock in enumerate(['001', '002']):
        c = 100 + np.sin(np.arange(len(days))/5+j)*4+np.arange(len(days))/10
        x = pd.DataFrame({'date': days, 'etl:adj_open': c-0.3, 'etl:adj_close': c,
                          'etl:adj_high': c+1, 'etl:adj_low': c-1,
                          'price:成交股數': 1000+np.arange(len(days)), 'price:成交金額': c*1000,
                          'price:成交筆數': 20., 'institutional_x股數': -1., 'MACD': -1., 'y': 1.})
        result[stock] = clean_stock(x)
    return result


@pytest.fixture
def glob(stocks):
    days = stocks['001'].date
    return pd.DataFrame({'date': days, '^IXIC': np.arange(len(days))+10000.,
                         '^TWII': np.arange(len(days))+20000., 'TX_OI': -1.})


def test_negative_one_semantics(stocks):
    x = stocks['001'].copy()
    x.loc[0, ['etl:adj_open', 'price:成交股數', 'y']] = -1
    cleaned = clean_stock(x)
    assert pd.isna(cleaned.loc[0, 'y']) and pd.isna(cleaned.loc[0, 'etl:adj_open'])
    assert pd.isna(cleaned.loc[0, 'price:成交股數'])
    assert cleaned.loc[0, 'MACD'] == -1 and cleaned.loc[0, 'institutional_x股數'] == -1


def test_asof_weekend_us_holiday_delay():
    # Friday source with 3 calendar days becomes eligible Monday at 09:00.
    values = pd.DataFrame({'level': [10., 20.]})
    result = asof_features(pd.to_datetime(['2025-01-05', '2025-01-06', '2025-01-07']),
        pd.to_datetime(['2025-01-03', '2025-01-06']), values, 3, 'global', 14)
    assert pd.isna(result.loc[0, 'global__level'])
    assert result.loc[1, 'global__level'] == 10
    assert result.loc[2, 'global__level'] == 10


def test_global_missing_day_does_not_require_same_date(cfg, stocks, glob):
    missing = stocks['001'].date.iloc[50]
    a = build(stocks, glob.loc[glob.date != missing], cfg)
    row = a.loc[(a.date == missing) & (a.stock_id == '001')].iloc[0]
    assert row['global__^IXIC__source_date'] < missing
    assert np.isfinite(row['global__^IXIC__level'])
    assert row['global__TX_OI__level'] == -1


def test_every_group_available_before_target(cfg, stocks, glob):
    data = build(stocks, glob, cfg)
    for group in ['price', 'volume', 'institutional', 'technical']:
        source = data[f'{group}__source_date']
        valid = source.notna()
        assert (source[valid]+pd.Timedelta(days=cfg['availability'][f'{group}_days']) <= data.loc[valid, 'date']).all()


def test_future_mutation_features_and_predictions(cfg, stocks, glob):
    cutoff = stocks['001'].date.iloc[70]
    before = build(stocks, glob, cfg)
    changed, global_changed = copy.deepcopy(stocks), glob.copy()
    for frame in changed.values():
        future = frame.date >= cutoff
        for c in frame.columns.difference(['date']):
            frame.loc[future, c] = 9999.
    global_changed.loc[glob.date >= cutoff, glob.columns.difference(['date'])] = 999999.
    after = build(changed, global_changed, cfg)
    cols = columns(before)
    a, b = [x.loc[x.date <= cutoff, ['date', 'stock_id']+cols].reset_index(drop=True) for x in [before, after]]
    assert_frame_equal(a, b)
    train = before.loc[before.date < stocks['001'].date.iloc[55]]
    model = make_pipeline(SimpleImputer(keep_empty_features=True), Ridge())
    model.fit(train[cols], train.realized_return)
    np.testing.assert_array_equal(model.predict(a[cols]), model.predict(b[cols]))


def test_label_leakage(cfg, stocks, glob):
    before = build(stocks, glob, cfg)
    mutated = copy.deepcopy(stocks)
    for x in mutated.values():
        x['y'] = 1-x.y
    after = build(mutated, glob, cfg)
    assert_frame_equal(before[columns(before)], after[columns(after)])
    assert not any('y' == c or 'realized_return' in c for c in columns(before))


def test_unknown_today_cannot_be_price_source(cfg, stocks, glob):
    target = stocks['001'].date.iloc[-1]
    stocks['001'].loc[stocks['001'].date == target, ['etl:adj_open', 'etl:adj_close', 'y']] = -1
    data = build(stocks, glob, cfg, target)
    assert (data.loc[data.date == target, 'price__source_date'] < target).all()


def test_missing_stock_date_still_has_inference_row(cfg, stocks, glob):
    target = stocks['001'].date.iloc[-1]
    stocks['001'] = stocks['001'].iloc[:-3]
    data = build(stocks, glob, cfg, target)
    assert len(data.loc[data.date == target]) == 2
    row = data.loc[(data.date == target) & (data.stock_id == '001')].iloc[0]
    assert row['price__age_days'] >= 3
    assert pd.isna(row.y)


def test_stale_source_disabled():
    out = asof_features(pd.to_datetime(['2025-02-01']), pd.to_datetime(['2025-01-01']), pd.DataFrame({'a': [2]}), 2, 'price', 14)
    assert out.loc[0, 'price__stale'] == 1 and pd.isna(out.loc[0, 'price__a'])


def test_label_cutoff(cfg, stocks, glob):
    data = build(stocks, glob, cfg)
    date = stocks['001'].date.iloc[70]
    data['y'] = np.arange(len(data)) % 2
    tr = training_rows(data, date, cfg)
    assert (tr.label_available_date <= date).all()
    assert tr.date.max() < date


def test_official_daily_score_and_complete_universe():
    x = pd.DataFrame({'date': pd.to_datetime(['2025-01-01']*2+['2025-01-02']*2),
        'stock_id': ['a', 'b']*2, 'y': [1, 0, 1, 0], 'pred': [1, 0, 0, 0],
        'realized_return': [0.1, -0.2, 0.3, -0.4]})
    _, daily = score_rows(x, ['a', 'b'])
    np.testing.assert_allclose(daily.score, [0.15, 0.05])
    assert daily.cumulative_score.iloc[-1] == pytest.approx(.2)
    with pytest.raises(ValueError, match='all 50'):
        score_rows(x.iloc[:-1], ['a', 'b'])


def test_bootstrap_seed():
    assert bootstrap(np.arange(30), 50, 42) == bootstrap(np.arange(30), 50, 42)


def test_submission_template_and_order(cfg, tmp_path):
    ids = [f'{i:04}' for i in range(50)]
    sample = pd.DataFrame({'id': ids, '2026-11-17': [0]*50})
    p = tmp_path/'template.csv'; sample.to_csv(p, index=False)
    cfg['template'] = str(p)
    out = tmp_path/'output.csv'; sample.to_csv(out, index=False)
    assert validate(out, cfg, '2026-11-17', ids)['rows'] == 50
    sample.iloc[::-1].to_csv(out, index=False)
    with pytest.raises(ValueError, match='order'):
        validate(out, cfg, '2026-11-17', ids)
    sample.iloc[0, 1] = 2; sample.to_csv(out, index=False)
    with pytest.raises(ValueError, match='exactly 0 or 1'):
        validate(out, cfg, '2026-11-17', ids)
    with pytest.raises(ValueError, match='Template must'):
        template(cfg, '2026-11-18')


def test_missing_template_fails(cfg):
    cfg['template'] = '/tmp/does-not-exist-phase2-template.csv'
    with pytest.raises(FileNotFoundError, match='Official sample_submission'):
        template(cfg, '2026-11-17')


def test_zip_idempotency_and_traversal(cfg, stocks):
    incoming = Path(cfg['incoming']); incoming.mkdir()
    file = incoming/'data.zip'
    with zipfile.ZipFile(file, 'w') as z:
        z.writestr('data/market/001.csv', stocks['001'].drop(columns='realized_return').to_csv(index=False))
    first = ingest_zips(cfg)
    second = ingest_zips(cfg)
    assert first == second and len(first) == 1
    with zipfile.ZipFile(incoming/'bad.zip', 'w') as z:
        z.writestr('../market/001.csv', 'bad')
    with pytest.raises(ValueError, match='Unsafe ZIP'):
        ingest_zips(cfg)


def test_duplicate_source_dates_fail(tmp_path):
    file = tmp_path/'global_data.csv'
    pd.DataFrame({'date': ['2026-01-01']*2, '^IXIC': [1, 2]}).to_csv(file, index=False)
    with pytest.raises(ValueError, match='Duplicate dates'):
        read_csv(file)


def test_invalid_ohlc_not_target(stocks):
    x = stocks['001'].copy(); x.loc[0, 'etl:adj_high'] = 1
    out = clean_stock(x)
    assert pd.isna(out.loc[0, 'realized_return'])


def test_fully_unknown_rows_do_not_advance_signed_flow_freshness(cfg, stocks, glob):
    x = stocks['001'].copy()
    date = x.date.iloc[80]
    x.loc[x.date == date, x.columns.difference(['date'])] = -1
    stocks['001'] = clean_stock(x)
    data = build(stocks, glob, cfg, date+pd.Timedelta(days=4))
    row = data.loc[(data.date == date+pd.Timedelta(days=4)) & (data.stock_id == '001')].iloc[0]
    assert row['institutional__source_date'] < date


def test_latest_revision_wins_and_raw_bytes_preserved(cfg, stocks, tmp_path, monkeypatch):
    from src.data import pipeline
    roots = [tmp_path/'old', tmp_path/'new']
    for root in roots:
        (root/'market').mkdir(parents=True)
    raw = stocks['001'].drop(columns='realized_return').iloc[:20]
    raw.to_csv(roots[0]/'market/001.csv', index=False)
    new = raw.iloc[-1:].copy()
    new['y'] = -1  # New source explicitly invalidates an older known label.
    new.to_csv(roots[1]/'market/001.csv', index=False)
    cfg['sources'] = [str(r) for r in roots]
    monkeypatch.setattr(pipeline, 'universe', lambda cfg: {'Top50@Y': ['001'], 'Top100@Y': ['001']})
    result, _, audit, _ = pipeline.load(cfg)
    assert pd.isna(result['001'].iloc[-1].y)
    assert audit['duplicate_dates'] == 1 and audit['conflicting_revisions'] == 1
    objects = list((Path(cfg['artifacts'])/'raw_objects').glob('*.csv'))
    assert len(objects) == 2
    again, _, audit_again, _ = pipeline.load(cfg)
    assert_frame_equal(result['001'], again['001'])
    assert audit_again['fingerprint'] == audit['fingerprint']


@pytest.mark.parametrize('name', ['logistic', 'ridge', 'extra_regressor', 'lgb_regressor'])
def test_seeded_model_artifact_roundtrip(name, cfg, stocks, glob, tmp_path):
    import joblib
    from src.models.registry import fit, make_model, signal
    from threadpoolctl import threadpool_limits
    data = build(stocks, glob, cfg)
    data['y'] = np.arange(len(data)) % 2
    features = columns(data, 'A')
    tr, te = data.iloc[:140], data.iloc[140:]
    with threadpool_limits(2):
        one = fit(make_model(name, features, cfg), name, tr, features)
        two = fit(make_model(name, features, cfg), name, tr, features)
        joblib.dump(one, tmp_path/'model.joblib')
        restored = joblib.load(tmp_path/'model.joblib')
        np.testing.assert_array_equal(signal(one, name, te, features), signal(two, name, te, features))
        np.testing.assert_array_equal(signal(one, name, te, features), signal(restored, name, te, features))


def test_monitor_uses_frozen_training_distribution():
    from src.monitoring.drift import drift_from_reference, reference_statistics
    train = pd.DataFrame({'a': np.arange(1000, dtype=float)})
    reference = reference_statistics(train, ['a'])
    original = train.copy()
    train['a'] += 5000  # Later revisions must not change the stored reference.
    assert drift_from_reference(reference, original).psi.iloc[0] == pytest.approx(0)
    assert drift_from_reference(reference, train).psi.iloc[0] > 1


def test_selection_can_prefer_constant_benchmark():
    from src.validation.backtest import ensemble_inner
    days = pd.bdate_range('2025-01-01', periods=20)
    frame = pd.DataFrame({'date': np.repeat(days, 2), 'stock_id': ['a', 'b']*20,
                          'y': [1, 0]*20, 'realized_return': [0.01, -0.03]*20,
                          'signal': 0.01, 'pred': 1})
    choice, _, scores = ensemble_inner({'ridge': frame}, ['a', 'b'])
    assert choice == 'always_down'
    assert not scores['ensemble_eligible']


def test_ensemble_rejects_gain_confined_to_one_time_segment():
    from src.validation.backtest import ensemble_inner
    days = pd.bdate_range('2025-01-01', periods=20)
    base = pd.DataFrame({'date': np.repeat(days, 2), 'stock_id': ['a', 'b']*20,
                         'y': [1, 0]*20, 'realized_return': [0.02, -0.02]*20})
    a, b = base.copy(), base.copy()
    a['signal'] = np.tile([0.01, -0.01], 20)
    b['signal'] = a.signal
    # Second candidate damages only one selection segment; it cannot qualify
    # a blend as a stable improvement on the already correct single model.
    b.loc[b.date.isin(days[10:15]), 'signal'] *= -3
    for out in [a, b]:
        out['pred'] = (out.signal > 0).astype(int)
    choice, _, scores = ensemble_inner({'ridge': a, 'elastic': b}, ['a', 'b'])
    assert choice == 'ridge' and not scores['ensemble_eligible']


def test_daily_pipeline_preserves_template_and_repeats_without_training(cfg, tmp_path, monkeypatch):
    from src.common import ROOT, digest
    from src.submission import pipeline
    from src.features import pipeline as feature_module
    from src.data import pipeline as data_module
    from src.models import registry
    ids = [f'{i:04}' for i in range(50)]
    sample = pd.DataFrame({'id': ids[::-1], '2026-11-17': [0]*50})
    sample.to_csv(tmp_path/'sample.csv', index=False)
    cfg.update(template=str(tmp_path/'sample.csv'), submission_dir=str(tmp_path/'submissions'))
    model_file = tmp_path/'test_model.joblib'; model_file.write_bytes(b'test-only model placeholder')
    bundle = dict(availability=copy.deepcopy(cfg['availability']), windows=cfg['windows'],
        feature_code_sha256=digest(feature_module.__file__), data_code_sha256=digest(data_module.__file__),
        model_code_sha256=digest(registry.__file__), lock_sha256=digest(ROOT/'uv.lock'),
        trained_for='2026-11-17', label_cutoff='2026-11-17', training_start='2025-01-01',
        training_end='2026-11-13', top100=ids, features=['price__ret_1'], choice='always_down',
        models={}, version='test-only', calibration={})
    data = pd.DataFrame({'date': pd.Timestamp('2026-11-17'), 'stock_id': ids,
                          'price__ret_1': .01, 'price__source_date': pd.Timestamp('2026-11-13'),
                          'price__stale': 0})
    monkeypatch.setattr(pipeline, 'load_bundle', lambda cfg: (bundle, str(model_file)))
    monkeypatch.setattr(pipeline, 'cached', lambda *a: (data, {'fingerprint':'test-only','files':[], 'warnings':[]}, {'Top50@Y':ids,'Top100@Y':ids}))
    def forbidden(*args, **kwargs):
        raise AssertionError('Daily inference must not train')
    monkeypatch.setattr(pipeline, 'fit', forbidden)
    first = pipeline.predict(cfg, '2026-11-17')
    first_hash = digest(first)
    second = pipeline.predict(cfg, '2026-11-17')
    assert digest(second) == first_hash
    saved = pd.read_csv(second, dtype=str)
    assert saved.id.tolist() == ids[::-1]
    assert saved.iloc[:,1].eq('0').all()
    assert len(list((Path(cfg['artifacts'])/'predictions/2026-11-17').iterdir())) == 2
    bundle['trained_for'] = '2026-11-18'
    with pytest.raises(ValueError, match='unavailable'):
        pipeline.predict(cfg, '2026-11-17')
