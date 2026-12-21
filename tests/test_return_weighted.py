"""Training-only weighting and prediction-only market/residual invariants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('return_weighted',Path(__file__).parents[1]/'scripts/return_weighted_study.py')
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)


@pytest.mark.parametrize('variant',['unweighted','abs','clip95','sqrt'])
def test_training_normalization_keeps_regularization_mass(variant):
    r=np.r_[np.linspace(-.05,.05,99),1.]
    w,info=study.weights(r,variant)
    assert np.isfinite(w).all() and (w>=0).all()
    assert w.sum()==pytest.approx(len(r)) and w.mean()==pytest.approx(1.)
    assert info['n']==len(r)
    # Return units must not silently change effective C / tree weight mass.
    scaled,_=study.weights(r*100,variant)
    np.testing.assert_allclose(w,scaled,rtol=1e-12)


def test_clipping_is_estimated_only_from_supplied_training_returns():
    train=np.r_[np.linspace(-.03,.03,100),1.]
    w,info=study.weights(train,'clip95')
    assert info['clip_cap']==pytest.approx(np.quantile(abs(train),.95))
    test=np.array([100.,-999.])
    test[:]=1e9
    np.testing.assert_array_equal(w,study.weights(train,'clip95')[0])
    assert w.max()<study.weights(train,'abs')[0].max()


def test_invalid_or_zero_weight_does_not_silently_fallback():
    for r in [np.array([np.inf,.1]),np.array([np.nan]),np.zeros(10)]:
        with pytest.raises(ValueError):study.weights(r,'abs')


def test_stock_calibration_preserves_market_mean_without_up_quota():
    p=np.tile(np.linspace(.1,.9,50),(2,1))
    realized=.02*(p-p.mean(axis=1,keepdims=True))-.001
    cal=study.stock_calibration(p,realized)
    stock=study.stock_signal(p,cal)
    np.testing.assert_allclose(stock.mean(axis=1),0.,atol=1e-15)
    en=np.r_[np.full(50,.02),np.full(50,-.02)]
    for rule in [dict(kind='add',weight=2),dict(kind='blend',weight=.75),dict(kind='regime',weight_up=.5,weight_down=1.)]:
        signal=study.combine(en,stock,rule)
        np.testing.assert_allclose(signal.mean(axis=1),[.02,-.02],atol=1e-15)
        assert (signal[0]>0).sum()==50 and (signal[1]>0).sum()==0


def test_constant_classifier_signal_cannot_invent_stock_selection():
    p=np.full(100,.4);r=np.linspace(-.02,.02,100)
    cal=study.stock_calibration(p,r)
    assert cal['slope']==0.
    np.testing.assert_array_equal(study.stock_signal(p,cal),np.zeros((2,50)))


def test_probability_is_not_treated_as_predicted_return():
    with pytest.raises(ValueError):study.stock_signal(np.full(50,1.01),dict(slope=.02))
    assert study.PROTOCOL['classifier_threshold']==.5
    assert study.PROTOCOL['return_threshold']==0.
    p=np.tile(np.linspace(.2,.8,50),2)
    cal=study.stock_calibration(p,.01*(p-.5))
    result=study.stock_signal(p,cal)
    assert result.max()<.01 and (result<0).any()


def test_seeded_weighted_classifier_uses_strict_positive_target():
    rng=np.random.default_rng(42);x=rng.normal(size=(100,4));r=np.where(x[:,0]>0,.02,-.01);r[0]=0.
    w,_=study.weights(r,'sqrt')
    a,_=study.model_fit('logistic',{'C':1.},x,r,w)
    b,_=study.model_fit('logistic',{'C':1.},x,r,w)
    np.testing.assert_array_equal(a.classes_,[0,1])
    np.testing.assert_allclose(a.predict_proba(x),b.predict_proba(x),rtol=0,atol=0)
    assert a.predict_proba(x[x[:,0]>.5])[:,1].mean()>.5


def test_regime_and_market_component_use_only_supplied_predictions():
    en=np.full(50,-.001);stock=np.linspace(-.005,.005,50)[None,:]
    rule=dict(kind='ridge_market',weight=.5);market=np.full(50,-.002)
    out=study.combine(en,stock,rule,market)
    np.testing.assert_allclose(out.mean(),-.002)
    with pytest.raises(ValueError):study.combine(en,stock,rule)
