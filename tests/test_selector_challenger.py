import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.shadow import selector_challenger as s
from src.shadow import jointa


def data():
    rng=np.random.default_rng(42)
    returns=rng.normal(0,.01,(60,50))
    original=rng.normal(-.0005,.0001,(60,50))
    expanded=rng.normal(-.0002,.0003,(60,50))
    probabilities={n:rng.uniform(.2,.8,(60,50)).astype(np.float32 if n.startswith('xgb_') else float) for n in s.SLOTS}
    return original,expanded,probabilities,returns


def test_strict_reproduces_frozen_algorithm():
    o,e,p,r=data()
    frame=pd.DataFrame({'date':np.repeat(pd.bdate_range('2020-01-01',periods=60),50),'realized_return':r.ravel()})
    old=jointa.select(frame,o.ravel(),e.ravel(),{k:v.ravel() for k,v in p.items()})
    choice,_=s.select(o,e,p,r,s.CONFIGS['jointA_strict'])
    expected=jointa.apply(old,o.ravel(),e.ravel(),{k:v.ravel() for k,v in p.items()})
    np.testing.assert_allclose(s.apply(choice,o,e,p).ravel(),expected,atol=1e-12,rtol=0)
    assert choice['fallback']==old['fallback']


def test_fallback_and_lambda_zero_preserve_original():
    o,e,p,r=data()
    choice=dict(fallback=True)
    np.testing.assert_array_equal(s.apply(choice,o,e,p),o)
    choice=dict(fallback=False,source='lr_abs',slope=.03,weight=1.,**{'lambda':0.})
    np.testing.assert_array_equal(s.apply(choice,o,e,p),o)


def test_calibration_does_not_read_decision_or_outer_returns():
    o,e,p,r=data()
    _,before=s.select(o,e,p,r,s.CONFIGS['jointA_soft_blend'])
    changed=r.copy();changed[30:]*=-100
    _,after=s.select(o,e,p,changed,s.CONFIGS['jointA_soft_blend'])
    assert [q['slope'] for q in before]==[q['slope'] for q in after]
    # Inference signature contains no outcome/target parameter.
    import inspect
    assert list(inspect.signature(s.apply).parameters)==['choice','original','expanded','probabilities']


def test_probability_residual_is_centered_return_and_lambda_is_separate():
    probability=np.tile(np.linspace(.1,.9,50),(2,1))
    expanded=np.full((2,50),-.001)
    raw=s.blend(expanded,probability,.02,.75)
    np.testing.assert_allclose(raw.mean(axis=1),-.001,atol=1e-16)
    np.testing.assert_allclose(raw, -.001+.75*.02*(probability-.5),atol=1e-16)


def test_score_first_epsilon_never_accepts_large_score_loss():
    records=[dict(index=0,score=.001,all_down=20),dict(index=1,score=.00098,all_down=2),dict(index=2,score=.0001,all_down=0)]
    assert s.choose_score(records,0)['index']==0
    assert s.choose_score(records,.00005)['index']==1


@pytest.mark.parametrize('name',list(s.CONFIGS))
def test_selection_is_deterministic_and_does_not_mutate_inputs(name):
    o,e,p,r=data();saved=copy.deepcopy(p)
    a,_=s.select(o,e,p,r,s.CONFIGS[name]);b,_=s.select(o,e,p,r,s.CONFIGS[name])
    assert a==b
    for n in p:np.testing.assert_array_equal(p[n],saved[n])
    assert a['calibration_days']+a['decision_days']==60
    assert a['lambda'] in s.WEIGHTS


def test_experiment_initialization_cannot_overwrite(tmp_path):
    path=Path(__file__).parents[1]/'scripts/jointa_selector_study.py'
    spec=importlib.util.spec_from_file_location('selector_study_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    # Existing directory is refused before any artifact scans or writes.
    with pytest.raises(FileExistsError):m.initialize(tmp_path)
