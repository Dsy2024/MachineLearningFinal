import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from src.common import digest

spec=importlib.util.spec_from_file_location('third_shadow',Path(__file__).parents[1]/'scripts/selector_shadow.py')
shadow=importlib.util.module_from_spec(spec);spec.loader.exec_module(shadow)


def test_clock_requires_actual_session_day_and_before_deadline(monkeypatch):
    monkeypatch.setattr(shadow,'now',lambda:pd.Timestamp('2030-01-01 08:00',tz='Asia/Taipei'))
    with pytest.raises(ValueError):shadow.ontime('2030-01-02')
    monkeypatch.setattr(shadow,'now',lambda:pd.Timestamp('2030-01-02 09:00',tz='Asia/Taipei'))
    with pytest.raises(ValueError):shadow.ontime('2030-01-02')
    monkeypatch.setattr(shadow,'now',lambda:pd.Timestamp('2030-01-02 08:59',tz='Asia/Taipei'))
    shadow.ontime('2030-01-02')


@pytest.fixture
def session(tmp_path,monkeypatch):
    monkeypatch.setattr(shadow,'ROOT',tmp_path)
    monkeypatch.setattr(shadow,'now',lambda:pd.Timestamp('2030-01-02 08:00',tz='Asia/Taipei'))
    date='2030-01-02';ids=[str(1000+i) for i in range(50)]
    root=tmp_path/'third';root.mkdir()
    recipe=dict(parent_root='parent',parent_config_hash='parent-hash',stock_ids=ids,earliest_session='2030-01-02')
    monkeypatch.setattr(shadow,'verify',lambda root:(recipe,dict(config_hash='third-hash')))
    parent=tmp_path/'parent/sessions'/date;parent.mkdir(parents=True)
    pd.DataFrame(dict(date=date,stock_id=ids,x=np.arange(50),price__source_date='2030-01-01')).to_csv(parent/'features.csv',index=False)
    for path in ['production/predictions.csv','shadow/predictions.csv']:
        target=parent/path;target.parent.mkdir();pd.DataFrame(dict(date=date,stock_id=ids,prediction=0)).to_csv(target,index=False)
    commit=dict(date=date,config_hash='parent-hash',registered_before_deadline=True,
        sealed_at='2030-01-02T07:59:00+08:00',created_at='2030-01-02T07:59:00+08:00',
        data_as_of='2030-01-02T07:50:00+08:00',data_snapshot_id='same-input',
        files={str(p.relative_to(parent)):digest(p) for p in parent.rglob('*') if p.is_file()})
    (parent/'COMMIT.json').write_text(json.dumps(commit))
    bundle=dict(trained_for=date,recipe_hash='third-hash',training_end='2029-12-27',max_training_label_available='2029-12-31',
        training_input_as_of='2030-01-02T07:00:00+08:00',choice=dict(fallback=False))
    model=root/'models'/date/'bundle.joblib';model.parent.mkdir(parents=True);joblib.dump(bundle,model)
    model.with_name('metadata.json').write_text(json.dumps(dict(sha256=digest(model))))
    monkeypatch.setattr(shadow.runtime,'predict',lambda b,f:np.full(len(f),.001))
    return root,date,parent,model,bundle


def test_seals_third_predictions_with_same_parent_input_without_mutating_parent(session):
    root,date,parent,_,_=session
    before={str(p):digest(p) for p in parent.rglob('*') if p.is_file()}
    dest=shadow.predict(root,date)
    assert pd.read_csv(dest/'predictions.csv').prediction.eq(1).all()
    assert json.load(open(dest/'COMMIT.json'))['shared_input_snapshot']=='same-input'
    assert before=={str(p):digest(p) for p in parent.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError):shadow.predict(root,date)


def test_parent_tampering_refused(session):
    root,date,parent,_,_=session
    (parent/'features.csv').write_text('corrupt')
    with pytest.raises(ValueError,match='Parent session file changed'):shadow.predict(root,date)


def test_unavailable_labels_refused(session):
    root,date,_,model,bundle=session
    bundle['max_training_label_available']='2030-01-03';joblib.dump(bundle,model)
    model.with_name('metadata.json').write_text(json.dumps(dict(sha256=digest(model))))
    with pytest.raises(ValueError,match='leakage'):shadow.predict(root,date)


def test_original_pair_must_exist_before_third(session):
    root,date,parent,_,_=session
    (parent/'COMMIT.json').unlink()
    with pytest.raises(FileNotFoundError):shadow.predict(root,date)


def test_freeze_refuses_existing_directory_and_detects_runtime_change(tmp_path,monkeypatch):
    monkeypatch.setattr(shadow,'ROOT',tmp_path)
    monkeypatch.setattr(shadow,'now',lambda:pd.Timestamp('2030-01-01 12:00',tz='Asia/Taipei'))
    parent=tmp_path/'parent';parent.mkdir()
    recipe=dict(code_contract={},packages={},base_config={},feature_schema=['x'],stock_ids=['a'])
    from src.shadow.workflow import canonical
    (parent/'recipe.json').write_text(json.dumps(recipe))
    (parent/'seal.json').write_text(json.dumps(dict(config_hash=canonical(recipe))))
    for name in ['src/shadow/selector_challenger.py','src/shadow/selector_runtime.py','scripts/selector_shadow.py']:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('frozen')
    root=tmp_path/'third'
    shadow.freeze(root,parent,'jointA_soft_blend','research')
    assert shadow.verify(root)[0]['earliest_session']=='2030-01-02'
    with pytest.raises(FileExistsError):shadow.freeze(root,parent,'jointA_soft_blend','research')
    (tmp_path/'src/shadow/selector_runtime.py').write_text('changed')
    with pytest.raises(ValueError,match='runtime changed'):shadow.verify(root)


def test_runtime_fallback_does_not_require_stock_or_expanded_model():
    from src.shadow import selector_runtime as runtime
    class Pre:
        def transform(self,x):return np.asarray(x)
    class Model:
        def predict(self,x):return np.full(len(x),-.001)
    bundle=dict(pre=Pre(),models=dict(original=Model()),features=['x'],choice=dict(fallback=True))
    frame=pd.DataFrame(dict(stock_id=[str(i) for i in range(50)],x=1.))
    np.testing.assert_array_equal(runtime.predict(bundle,frame),np.full(50,-.001))


def test_real_experiment_preserves_preexisting_artifacts():
    from scripts.jointa_selector_study import verify_guard,ROOT
    root=ROOT/'artifacts/jointa_selector/20261119_selector_v2'
    if not root.exists():pytest.skip('Local research artifacts are not distributed with source')
    assert verify_guard(root)>=8422
    parity=json.loads((ROOT/'reports/jointa_selector/20261119_selector_v2/baseline_parity.json').read_text())
    assert all(p['direction_mismatches']==0 and p['max_raw_error']==0 for p in parity)
