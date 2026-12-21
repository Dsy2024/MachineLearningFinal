import copy

import numpy as np
import pandas as pd
import pytest

from src.common import config
from src.models.registry import make_model
from src.monitoring.prediction_diagnostics import attach_sources, compare_saved, raw_predictions


def test_detect_positive_return_converted_to_down():
    raw = np.array([.01, -.01, 0.])
    saved = pd.DataFrame({'signal': raw, 'prediction': [0, 0, 0]})
    csv = pd.DataFrame({'id': ['a', 'b', 'c'], 'date': [0, 0, 0]})
    result = compare_saved(raw, 0., saved, csv)
    assert result['positive_margin_but_down'] == result['conversion_mismatches'] == 1


def test_positive_probability_below_half_is_correctly_down():
    raw = np.array([.2, .5, .9])
    saved = pd.DataFrame({'signal': raw, 'prediction': [0, 0, 1]})
    csv = pd.DataFrame({'id': ['a', 'b', 'c'], 'date': [0, 0, 1]})
    result = compare_saved(raw, .5, saved, csv)
    assert result['positive_margin_but_down'] == result['conversion_mismatches'] == 0
    assert result['raw_matches_saved']


def test_detect_csv_overwrite():
    saved = pd.DataFrame({'signal': [.1, -.1], 'prediction': [1, 0]})
    csv = pd.DataFrame({'id': ['a', 'b'], 'date': [0, 0]})
    assert compare_saved(np.array([.1, -.1]), 0, saved, csv)['submission_mismatches'] == 1


@pytest.mark.parametrize('name', ['ridge', 'logistic'])
def test_read_only_prediction_and_column_checks(name):
    cfg = config()
    x = pd.DataFrame({'a': [-3., -2., -1., 1., 2., 3.], 'b': [2., 1., 3., 2., 1., 3.], 'stock_id': list('abcdef')})
    model = make_model(name, ['a', 'b'], cfg)
    model.fit(x, [0, 0, 0, 1, 1, 1] if name == 'logistic' else [-.03, -.02, -.01, .01, .02, .03])
    bundle = dict(features=['a', 'b'], choice=name, models={name: model})
    before = model['pre']['numeric']['scale'].mean_.copy()
    raw, threshold, _, _ = raw_predictions(bundle, x[x.columns[::-1]])
    expected = model.predict_proba(x)[:, 1] if name == 'logistic' else model.predict(x)
    np.testing.assert_allclose(raw, expected)
    assert threshold == (.5 if name == 'logistic' else 0)
    np.testing.assert_array_equal(before, model['pre']['numeric']['scale'].mean_)
    bad = dict(bundle, features=['b', 'a'])
    with pytest.raises(ValueError, match='column order'):
        raw_predictions(bad, x)
    infinite = x.copy(); infinite.loc[0, 'a'] = np.inf
    with pytest.raises(ValueError, match='Infinite'):
        raw_predictions(bundle, infinite)
    missing = x.copy(); missing.loc[0, 'a'] = np.nan
    assert np.isfinite(raw_predictions(bundle, missing)[0]).all()


def test_interaction_source_is_derived_from_both_inputs():
    frame = pd.DataFrame({'stock_id': ['a']})
    fresh = pd.DataFrame({'stock_id': ['a', 'a'], 'feature': ['global__^VIX__level', 'price__momentum_5'],
        'source_date': ['2026-11-16', '2026-11-13'], 'age_trading_days': [1, 2],
        'is_stale': [1, 1], 'is_missing_today': [1, 1], 'is_expired': [0, 0]})
    values = pd.DataFrame({'stock_id': ['a'], 'feature': ['interaction__vix_momentum']})
    out = attach_sources(values, frame, fresh)
    assert out.source_date.iloc[0] == '2026-11-16'
    assert '2026-11-13' in out.source_dependencies.iloc[0]


def test_relocated_audit_loads_hashed_evidence_not_current_model(tmp_path, monkeypatch):
    import hashlib
    import json
    from src.monitoring import prediction_diagnostics as audit
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    folder = tmp_path/'reports/diagnostics/2026-11-17/saved/original_evidence'
    folder.mkdir(parents=True)
    (folder/'00_run.joblib').write_bytes(b'exact recorded model')
    for name in ['03_features.csv', '04_signals.csv', '06_submission_2026-11-17.csv']:
        (folder/name).write_text('test-only fixture')
    models = tmp_path/'artifacts/models'; models.mkdir(parents=True)
    (models/'wrong.joblib').write_bytes(b'wrong current model')
    (models/'current.json').write_text(json.dumps({'file': str(models/'wrong.joblib')}))
    meta = dict(prediction_date='2026-11-17', model_file='/old-machine/artifacts/models/run.joblib',
        snapshot='/old-machine/artifacts/predictions/2026-11-17/saved',
        model_sha256=hashlib.sha256(b'exact recorded model').hexdigest())
    metadata = tmp_path/'metadata.json'; metadata.write_text(json.dumps(meta))
    loaded = audit.load_evidence(metadata)
    assert loaded[1] == folder/'00_run.joblib'
    (folder/'00_run.joblib').write_bytes(b'corrupted model')
    with pytest.raises(FileNotFoundError, match='refusing current.json'):
        audit.load_evidence(metadata)
