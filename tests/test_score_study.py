"""Metric identities and training-only magnitude weights."""
import numpy as np
import pandas as pd
import pytest

from src.models.registry import (BASE_CLASSIFIERS, WEIGHTED_CLASSIFIERS, directions,
                                 fit, signal, training_rows)
from src.validation.score_study import magnitude_analysis


def test_bucket_boundaries_and_contributions():
    r = np.array([0,.004,.005,-.01,.02,-.03,.04])
    x = pd.DataFrame(dict(model='m', realized_return=r, pred=[0,1,0,0,1,1,1], y=(r>0).astype(int)))
    a = magnitude_analysis(x)
    assert a.rows.tolist() == [2,1,1,1,2]
    assert a.score_contribution.sum() == pytest.approx(np.mean((2*x.pred-1)*r))
    assert a.sample_ratio.sum() == pytest.approx(1)


@pytest.mark.parametrize('name', sorted(WEIGHTED_CLASSIFIERS))
def test_weights_only_from_fit_rows_and_inference_without_return(name):
    class Recorder:
        def fit(self, x, y, **kw):
            self.kw = kw
            assert x.columns.tolist() == ['f', 'stock_id']
        def predict_proba(self, x):
            assert x.columns.tolist() == ['f','stock_id']
            return np.array([[.4,.6]]*len(x))
    x = pd.DataFrame(dict(f=[1.,2.,3.], stock_id=['a']*3, y=[0,1,1], realized_return=[0.,-.02,.04]))
    m = fit(Recorder(), name, x, ['f'])
    np.testing.assert_allclose(m.kw['model__sample_weight'], [0.,1.,2.])
    a = signal(m, name, x[['f','stock_id']], ['f'])
    np.testing.assert_array_equal(directions(name,a), [1,1,1])
    assert name.removeprefix('weighted_') in BASE_CLASSIFIERS


def test_label_availability_boundary():
    x = pd.DataFrame(dict(date=pd.to_datetime(['2026-01-01','2026-01-02','2026-01-03']),
        label_available_date=pd.to_datetime(['2026-01-04','2026-01-05','2026-01-06']),
        y=[0,1,1],realized_return=[-.01,.02,.03]))
    out = training_rows(x,'2026-01-05',{'training_days':504})
    assert len(out)==2
    changed = x.copy(); changed.loc[2,['y','realized_return']] = [0,-100.]
    pd.testing.assert_frame_equal(out,training_rows(changed,'2026-01-05',{'training_days':504}))


def test_high_accuracy_can_have_lower_official_score():
    from src.validation.metrics import score_rows, summarize
    x = pd.DataFrame(dict(date=[pd.Timestamp('2026-01-01')]*3,
        stock_id=['a','b','c'],realized_return=[.001,.001,-.05],y=[1,1,0],pred=[1,1,1]))
    r,d=score_rows(x,['a','b','c'])
    high=summarize(r,d,20)
    x['pred']=[0,0,0]
    r,d=score_rows(x,['a','b','c'])
    low=summarize(r,d,20)
    assert high['accuracy'] > low['accuracy']
    assert high['score'] < 0 < low['score']
