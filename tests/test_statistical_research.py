"""Synthetic leakage tests; these data are never used as market evidence."""
import copy
import numpy as np
import pandas as pd
from src.statistical_research.core import Data
from src.statistical_research.models import fit,view,Preparation,safe_history,returns_probability


class Synthetic:
    rows=Data.rows
    def __init__(self):
        rng=np.random.default_rng(8);self.dates=pd.bdate_range('2021-01-01',periods=180);self.nstocks=50
        self.ids=[str(1000+i) for i in range(50)];self.top50=self.ids.copy();self.top=np.ones(50,bool)
        self.names=['price__intraday','price__ret_1','price__momentum_5','price__volatility_20','global__^GSPC__ret_1','global__^VIX__ret_1','cross__market_mean','cross__dispersion']
        self.finance=self.names;self.finance_idx=np.arange(8);self.cfg={'n_jobs':2,'feature_max':5}
        self.x=rng.normal(size=(180*50,8));self.x[:,3]=np.abs(self.x[:,3])
        y=rng.normal(-.0005,.01,size=(180,50));self.y=y;self.market=y.mean(axis=1)
        self.market_available=(self.dates+pd.Timedelta(days=4)).to_numpy();self.date_code=np.repeat(np.arange(180),50)
        self.meta=pd.DataFrame({'date':np.repeat(self.dates.to_numpy(),50),'stock_id':self.ids*180,'realized_return':y.ravel(),'y':(y.ravel()>0).astype(int),
            'label_available_date':np.repeat(self.market_available,50)})


def test_train_only_preprocessing_unchanged_by_future_mutation():
    d=Synthetic();cut=d.dates[140];tr=d.rows(cut);q=np.flatnonzero(d.meta.date==cut)
    spec=dict(kind='ridge',profile='finance',stock=True,_cutoff=str(cut));a=fit(d,tr,spec,{'alpha':100},Preparation(d))
    e=copy.deepcopy(d);e.x[q]=99999;e.meta.loc[q,'realized_return']=999
    b=fit(e,tr,spec,{'alpha':100},Preparation(e))
    np.testing.assert_allclose(a.enc.scaler.mean_,b.enc.scaler.mean_)
    np.testing.assert_allclose(a.estimator.coef_,b.estimator.coef_)


def test_alpha_max_all_zero_solution_and_target_scale_inverse():
    d=Synthetic();cut=d.dates[140];tr=d.rows(cut);q=np.flatnonzero(d.meta.date==cut)
    spec=dict(kind='elastic',profile='finance',stock=True,alpha_ratio=1.,l1_ratio=.6,_cutoff=str(cut),target_scaled=True)
    f=fit(d,tr,spec,{},Preparation(d));assert np.max(np.abs(f.estimator.coef_))<1e-9
    np.testing.assert_allclose(f.predict(d,view(d,q)),d.meta.realized_return.iloc[tr].mean(),atol=1e-9)


def test_decomposition_does_not_use_unreleased_current_market_label():
    d=Synthetic();cut=d.dates[140];tr=d.rows(cut);q=np.flatnonzero(d.meta.date==cut)
    spec=dict(kind='two_stage',market_method='ridge',residual_method='panel_partial',arx=True,_cutoff=str(cut))
    f=fit(d,tr,spec,{'alpha':10},Preparation(d));a=f.predict(d,view(d,q))
    market=f.market_part.predict(d,view(d,q));np.testing.assert_allclose(a.mean(),market[0],atol=1e-10)
    d.market[140:]=100.;d.meta.loc[d.meta.date>=cut,'realized_return']=100.
    np.testing.assert_allclose(a,f.predict(d,view(d,q)))
    assert d.market_available[safe_history(d,cut)].max()<=cut.to_datetime64()


def test_market_classifier_outputs_return_units_not_probability_threshold():
    d=Synthetic();cut=d.dates[140];tr=d.rows(cut)
    f=fit(d,tr,dict(kind='market',method='logistic',_cutoff=str(cut)),{'C':1},Preparation(d))
    assert f.class_probability and not returns_probability(f)


def test_raw_abs_return_weights_are_not_normalized(monkeypatch):
    from src.statistical_research import models
    d=Synthetic();cut=d.dates[140];tr=d.rows(cut)
    class Recorder:
        def fit(self,x,y,**kw):self.weights=kw['sample_weight'];return self
    monkeypatch.setattr(models,'_estimator',lambda *a:Recorder())
    f=fit(d,tr,dict(kind='logistic',profile='finance',return_weighted=True),{},Preparation(d))
    np.testing.assert_array_equal(f.estimator.weights,np.abs(d.meta.realized_return.iloc[tr].to_numpy()))


def test_recency_and_label_cutoff_are_training_only():
    d=Synthetic();cut=d.dates[140];tr=d.rows(cut,126)
    assert d.meta.label_available_date.iloc[tr].max()<=cut
    assert d.meta.date.iloc[tr].nunique()==126
    assert d.meta.date.iloc[tr].max()<cut


def test_last_released_baseline_matches_rowwise_reference():
    from src.statistical_research.models import Fitted
    d=Synthetic();q=np.arange(130*50,133*50);v=view(d,q);model=Fitted('last_direction',intercept=-.01)
    expected=[]
    for stock,day in zip(v.stock,v.dates):
        m=d.meta;ix=np.flatnonzero((m.stock_id==stock)&(m.date<pd.Timestamp(day))&(m.label_available_date<=pd.Timestamp(day))&m.realized_return.notna())
        expected.append(m.realized_return.iloc[ix[-1]] if len(ix) else -.01)
    np.testing.assert_array_equal(model.predict(d,v),expected)


def test_garch_uses_released_innovations_and_caches_by_date():
    from src.statistical_research.models import GarchState
    d=Synthetic();cut=d.dates[140];state=GarchState(0.,.000001,.1,.8,.0001)
    a=state.sigma(d,cut);d.market[140:]=100.
    b=GarchState(0.,.000001,.1,.8,.0001).sigma(d,cut)
    assert a==b and state.sigma(d,cut)==a and len(state.cache)==1


def test_statistical_selection_and_pca_ignore_future_labels_and_features():
    from src.statistical_research.features import training_select
    d=Synthetic();cut=d.dates[140];tr=d.rows(cut);e=copy.deepcopy(d)
    future=np.flatnonzero(e.meta.date>=cut);e.x[future]=9999;e.meta.loc[future,'realized_return']=-100.
    np.testing.assert_array_equal(training_select(d,tr,'statistical'),training_select(e,tr,'statistical'))
    spec=dict(kind='ridge',profile='pca',pca=3,_cutoff=str(cut))
    a=fit(d,tr,spec,{'alpha':10},Preparation(d));b=fit(e,tr,spec,{'alpha':10},Preparation(e))
    np.testing.assert_array_equal(a.enc.pca.components_,b.enc.pca.components_)


def test_var_forecasts_across_unreleased_gap_and_next_unseen_date():
    from src.statistical_research.models import View
    d=Synthetic();cut=d.dates[140];tr=d.rows(cut);f=fit(d,tr,dict(kind='var',_cutoff=str(cut)),{},Preparation(d))
    class Capture:
        k_ar=1
        def forecast(self,matrix,steps):self.steps=steps;return np.zeros((steps,3))
    capture=Capture();f.estimator=capture
    day=d.dates.max()+pd.offsets.BDay(1);last=safe_history(d,day)[-1]
    v=View(d.x[-50:],np.asarray(d.ids),np.repeat(day.to_datetime64(),50));f.predict(d,v)
    assert capture.steps==int(np.sum(d.dates>d.dates[last]))+1


def test_source_export_excludes_data_models_history_and_credentials(tmp_path):
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('source_export',Path(__file__).parents[1]/'scripts/export_research_source.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    for name in ['src/a.py','configs/settings.json','data/secret.csv','artifacts/model.joblib','.git/config','.env','credentials.json','tests/test_a.py']:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('example')
    names={str(p.relative_to(tmp_path)) for p in m.allowed_sources(tmp_path)}
    assert names=={'src/a.py','configs/settings.json','tests/test_a.py'}


def test_staggered_market_target_release_fails_closed():
    from src.statistical_research.safety import check_cutoff
    import pytest
    d=Synthetic();cut=d.dates[140]
    check_cutoff(d,cut)
    d.market_available=d.market_available.copy();d.market_available[100]=d.dates[150].to_datetime64()
    with pytest.raises(ValueError,match='heterogeneous release dates'):check_cutoff(d,cut)


def test_market_input_optimization_is_exactly_reference_equivalent():
    from src.statistical_research.models import market_view,market_columns
    d=Synthetic();v=view(d,np.arange(130*50,135*50));cols=market_columns(d);expected=[]
    for day in np.sort(np.unique(v.dates)):
        rows=(v.dates==day)&np.isin(v.stock,d.top50);a=np.nanmean(v.x[rows][:,cols],axis=0);known=safe_history(d,day)
        expected.append(np.r_[a,[d.market[known[-k-1]] if len(known)>k else np.nan for k in range(3)]])
    _,actual=market_view(d,v,arx=True);np.testing.assert_array_equal(actual,expected)


def test_snapshot_inventory_never_manufactures_missing_times_and_freezes_protocol(tmp_path,monkeypatch):
    import json
    import pytest
    from types import SimpleNamespace
    from src.statistical_research import prospective
    monkeypatch.setattr(prospective,'ROOT',tmp_path)
    model=tmp_path/'artifacts/models/current.json';model.parent.mkdir(parents=True);model.write_text(json.dumps({'file':'pinned.joblib','version':'frozen'}))
    for run in ['run1','run2']:
        p=tmp_path/'artifacts/predictions/2026-11-17'/run;p.mkdir(parents=True)
        (p/'features.csv').write_text('stock_id,x\n2330,1\n')
        (p/'metadata.json').write_text(json.dumps(dict(prediction_date='2026-11-17',input_as_of='2026-11-16T19:00:00+00:00',input_snapshot_id='same_immutable_input')))
    root=tmp_path/'research';root.mkdir();data=SimpleNamespace(root=root)
    frame=prospective.inventory(data)
    assert len(frame)==2 and frame.snapshot_id.nunique()==1 and set(frame.period)=={'early'}
    policy=root/'prospective_protocol.json';saved=policy.read_text();policy.write_text(saved.replace('Next trading date','Invented date'))
    with pytest.raises(ValueError,match='Frozen prospective protocol'):prospective.inventory(data)


def test_regime_threshold_never_reads_future_and_marks_unknown():
    from src.statistical_research.eda import known_regimes
    dates=pd.bdate_range('2023-01-02',periods=500);rng=np.random.default_rng(9);market=rng.normal(size=500);vol=np.abs(rng.normal(size=500))
    a=known_regimes(dates,market,vol);changed=vol.copy();changed[100:]=10000;b=known_regimes(dates,market,changed)
    np.testing.assert_array_equal(a.regime.iloc[:100],b.regime.iloc[:100]);np.testing.assert_array_equal(a.threshold.iloc[:100],b.threshold.iloc[:100])
    assert a.regime.iloc[0].endswith('unknown_vol')
