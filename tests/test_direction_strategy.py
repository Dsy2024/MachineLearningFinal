"""Decision invariants use synthetic inputs, not financial evaluation evidence."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('direction_study',Path(__file__).parents[1]/'scripts/direction_strategy_study.py')
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)


def features(n=2):
    return dict(regime=np.arange(n)%2==0,relative=np.tile(np.linspace(-.01,.01,50),(n,1)))


def test_cross_sectional_ties_do_not_create_arbitrary_up_stocks():
    s=np.full(100,-.001)
    for kind in ['rank','zscore']:
        out=study.transform(s,features(),kind,.5,.02)
        np.testing.assert_allclose(out,-.001)
        assert not (out>0).any()


def test_cross_sectional_rules_keep_market_information_and_no_fixed_quota():
    s=np.concatenate([np.linspace(.01,.02,50),np.linspace(-.02,-.01,50)])
    for kind in ['rank','zscore']:
        out=study.transform(s,features(),kind,.1,.01)
        assert (out[0]>0).sum()==50
        assert (out[1]>0).sum()==0


def test_decision_features_ignore_labels_and_test_returns():
    meta=pd.DataFrame({'cross__market_mean':np.tile([.01,-.01],50),
                       'cross__relative_strength':np.arange(100)/10000,'y':0,'realized_return':999.})
    a=study.decision_features(meta)
    meta['y']=1;meta['realized_return']=-999.
    b=study.decision_features(meta)
    for key in a:np.testing.assert_array_equal(a[key],b[key])


def test_joint_selection_uses_inner_references_not_historical_targets():
    records=[dict(score=.03,all_down=10,name='high_uniform'),
             dict(score=.02,all_down=2,name='joint'),dict(score=.01,all_down=0,name='low_score')]
    assert study.choose(records,.015,5,'score')['name']=='high_uniform'
    assert study.choose(records,.015,5,'jointA')['name']=='joint'
    assert study.choose(records,.015,5,'jointB',.025) is None


def test_score_first_tie_break_is_deterministic():
    rows=[dict(score=.02,all_down=4,name='first'),dict(score=.02,all_down=3,name='second')]
    assert study.choose(rows,0,0)['name']=='second'
    assert study.choose(rows,0,0)==study.choose(rows,0,0)


def test_threshold_equality_is_down_and_regime_uses_available_feature():
    s=np.full(100,.001)
    _,threshold,p=study.decide(s,features(),dict(kind='plain',threshold=.001),.02)
    assert not p.any()
    _,threshold,p=study.decide(s,features(),dict(kind='regime',thresholds={'up':0.,'down':.002}),.02)
    assert p[:50].sum()==50 and p[50:].sum()==0


def test_calibration_has_no_outer_data_argument_and_fits_given_rows_only():
    s=np.linspace(-.01,.01,100);r=.5*s-.001
    fit=study.calibrate(s,r)
    np.testing.assert_allclose(study.apply_calibration(s,fit),r,atol=1e-12)
    assert fit==study.calibrate(s,r)


def test_pareto_and_exclusive_outputs(tmp_path):
    x=pd.DataFrame({'model':['a','b','c','d'],'score':[.001,.0009,.0011,.0008],
                    'all_down_ratio':[.5,.6,.7,.2]})
    assert set(study.pareto(x).model)=={'a','c','d'}
    study.write(tmp_path/'original.json',dict(protected=True))
    with pytest.raises(FileExistsError):study.write(tmp_path/'original.json',dict(protected=False))
