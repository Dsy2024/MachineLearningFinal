import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('challenger', Path(__file__).parents[1]/'scripts/champion_challenger.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def test_exclusive_output_and_experiment_paths(tmp_path):
    file=tmp_path/'model.json';cc.write(file, {'value': 1})
    with pytest.raises(FileExistsError):cc.write(file, {'value': 2})
    assert '1' in file.read_text()
    run=tmp_path/'run';run.mkdir();(run/'RUN_STARTED.json').write_text('{}')
    with pytest.raises(FileExistsError):cc.run(run)
    for value in ['../models', '.', '..', '/tmp/out']:
        with pytest.raises(ValueError):cc.experiment(value)


def test_preprocessing_schema_and_training_only():
    cfg={'seed':42,'n_jobs':1}
    train=pd.DataFrame({'a':[1.,2.,3.,np.nan], 'b':[2.,0.,1.,2.], 'stock_id':['a','b','a','b']})
    test=pd.DataFrame({'a':[1000.], 'b':[np.nan], 'stock_id':['new']})
    pre,x,z,_=cc.prepared(train,test,['a','b'],cfg)
    assert pre['numeric']['scale'].mean_[0]==2.
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(z, pre.transform(cc.aligned(test[test.columns[::-1]],['a','b'])))
    with pytest.raises(ValueError,match='Missing'):cc.aligned(test.drop(columns='a'),['a','b'])
    with pytest.raises(ValueError,match='Infinite'):cc.aligned(test.assign(a=np.inf),['a','b'])


def test_future_labels_excluded_and_splits_unchanged_by_future_outcomes():
    days=pd.bdate_range('2020-01-01',periods=220)
    data=pd.DataFrame({'date':days, 'stock_id':'a','y':np.arange(220)%2,
                       'realized_return':np.where(np.arange(220)%2,.01,-.01),
                       'label_available_date':days+pd.Timedelta(days=4)})
    cfg={'training_days':150,'inner_days':30}
    cutoff=days[-10]
    a=cc.splits(data,cutoff,cfg,['a'])
    changed=data.copy();changed.loc[changed.label_available_date>cutoff,['y','realized_return']]=[1,999.]
    b=cc.splits(changed,cutoff,cfg,['a'])
    for left,right in zip(a[:3],b[:3]):pd.testing.assert_frame_equal(left,right)
    assert a[0].label_available_date.max()<=cutoff
    assert a[1].label_available_date.max()<=a[3]


def test_seeded_fits_reproduce():
    rng=np.random.default_rng(42);x=rng.normal(size=(100,8));y=x[:,0]*.01+rng.normal(size=100)*.01
    cfg={'seed':42,'n_jobs':1};params={'alpha':.0001,'l1_ratio':.6}
    a,_=cc.fit_estimator('elastic',params,x,y,cfg)
    b,_=cc.fit_estimator('elastic',params,x,y,cfg)
    np.testing.assert_array_equal(a.predict(x),b.predict(x))
    ridge,_=cc.fit_estimator('ridge',{'alpha':1.},x,y,cfg)
    assert np.isfinite(ridge.predict(x)).all()


def test_protected_guard_detects_mutation(tmp_path,monkeypatch):
    monkeypatch.setattr(cc,'ROOT',tmp_path)
    p=tmp_path/'production';p.write_text('original')
    run=tmp_path/'experiment';run.mkdir()
    cc.write(run/'protected.json',{'production':cc.digest(p)})
    assert cc.verify_guard(run)==1
    p.write_text('changed')
    with pytest.raises(ValueError,match='Protected'):cc.verify_guard(run)


def test_prediction_cannot_write_production(tmp_path):
    with pytest.raises(ValueError,match='inside'):
        cc.predict(tmp_path/'experiment','champion',tmp_path/'submission.csv')


def test_authorized_pointer_change_only_accepts_exact_champion(tmp_path,monkeypatch):
    import json
    monkeypatch.setattr(cc,'ROOT',tmp_path)
    models=tmp_path/'artifacts/models';models.mkdir(parents=True)
    pointer=models/'current.json';pointer.write_text('{}');old=cc.digest(pointer)
    run=tmp_path/'run';run.mkdir()
    cc.write(run/'protected.json',{'artifacts/models/current.json':old})
    model=models/'champion.joblib';model.write_bytes(b'fixed champion')
    champion=dict(version='v1',sha256=cc.digest(model))
    cc.write(run/'registry.json',{'champion':champion})
    pointer.write_text(json.dumps(dict(file=model.name,**champion)))
    cc.write(run/'authorized_pointer_change.json',dict(before_sha256=old,after_sha256=cc.digest(pointer)))
    assert cc.verify_guard(run)==1
    model.write_bytes(b'other model')
    with pytest.raises(ValueError):cc.verify_guard(run)


def test_real_champion_reproduces_without_pointer_change():
    folder=cc.EXPERIMENT_ROOT/'20261118T022325920130Z'
    if not folder.exists():pytest.skip('Local frozen artifact not distributed with source')
    pointer=cc.ROOT/'artifacts/models/current.json';before=pointer.read_bytes()
    assert cc.reproduce(folder)['up']==0
    assert cc.verify_guard(folder)>=946
    assert pointer.read_bytes()==before
