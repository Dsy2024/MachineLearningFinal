"""Synthetic clocks/returns test prospective integrity, never market evidence."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.shadow import workflow as f,evaluation as e,jointa


class ConstantChampion:
    def predict(self,frame):return np.full(len(frame),.001)


@pytest.fixture
def study(tmp_path,monkeypatch):
    ids=[str(1000+i) for i in range(50)];date='2030-01-02'
    prospective=dict(start=date,end='2030-06-30',min_sessions=60,max_sessions=60,calendar_dates=[],complete_schedule=False,
        bootstrap_samples=200,seed=42,block=5,min_regime_sessions=10)
    recipe=dict(version='test',created_at='2030-01-01T12:00:00Z',feature_schema=['x'],stock_ids=ids,prospective=prospective,
                champion_version='champion',champion_sha256='fixed')
    seal=dict(config_hash='fixed-config')
    monkeypatch.setattr(f,'verify',lambda root:(recipe,seal));monkeypatch.setattr(f,'now',lambda:pd.Timestamp('2030-01-02T00:00:00Z'))
    champion=dict(models={'elastic':ConstantChampion()},features=['x'],version='champion',training_end='2029-12-28',label_cutoff='2029-12-31')
    (tmp_path/'champion').mkdir();joblib.dump(champion,tmp_path/'champion/model.joblib')
    template=tmp_path/'official.csv';pd.DataFrame({'id':ids,date:0}).to_csv(template,index=False)
    registration=f.register(tmp_path,date,template)
    frame=pd.DataFrame(dict(date=pd.Timestamp(date),stock_id=ids,x=np.arange(50.),price__source_date=pd.Timestamp('2030-01-01')))
    bundle=dict(trained_for=date,recipe_hash='fixed-config',version='jointa',features=['x'],max_training_label_available='2029-12-31',
        training_end='2029-12-28',training_cutoff=date,training_input_as_of='2030-01-01T23:00:00Z',training_input_snapshot='training',
        choice=dict(fallback=False,weight=.5),selected_params=dict(stock={'C':1.}))
    file=tmp_path/'models'/date/'model.joblib';file.parent.mkdir(parents=True);joblib.dump(bundle,file)
    monkeypatch.setattr(jointa,'predict',lambda bundle,target:(np.full(len(target),-.001),dict(original_refit=np.full(len(target),.001),expanded_refit=np.full(len(target),.001),probability=np.full(len(target),.4))))
    audit=dict(snapshot_id='same-snapshot',as_of='2030-01-02T00:00:00Z')
    return tmp_path,date,recipe,seal,registration,frame,audit,champion,bundle,file,template


def saved(study):
    root,date,recipe,seal,registration,frame,audit,champion,bundle,file,template=study
    return f.commit(root,date,registration,frame,audit,champion,bundle,file)


def test_atomic_pair_same_snapshot_and_champion_unchanged(study):
    root,date,_,_,_,_,_,champion,_,_,_=study
    before=(root/'champion/model.joblib').read_bytes();folder=saved(study)
    f.verify_session(root,date)
    primary=pd.read_csv(folder/'production/predictions.csv');shadow=pd.read_csv(folder/'shadow/predictions.csv')
    assert primary.prediction.eq(1).all() and shadow.prediction.eq(0).all()
    assert primary.data_snapshot_id.equals(shadow.data_snapshot_id)
    assert primary.config_hash.equals(shadow.config_hash)
    assert before==(root/'champion/model.joblib').read_bytes()
    assert not (root/'submissions').exists()
    with pytest.raises(FileExistsError):saved(study)


def test_saved_prediction_tampering_detected(study):
    root,date,*_=study;folder=saved(study)
    p=folder/'shadow/predictions.csv';p.write_text(p.read_text().replace('0.001','0.002'))
    with pytest.raises(ValueError,match='changed'):f.verify_session(root,date)


def test_late_prediction_is_missing_and_never_replayed(study,monkeypatch):
    root,date,*_=study;template=study[-1]
    monkeypatch.setattr(f,'now',lambda:pd.Timestamp('2030-01-02T01:00:00Z'))
    monkeypatch.setattr(f,'capture',lambda *a,**k:pytest.fail('Late path must not build inference features'))
    result=f.predict(root,date,template)
    assert result['status']=='MISSING_PROSPECTIVE_PREDICTION'
    assert not (root/'sessions'/date).exists()


def test_deadline_during_processing_does_not_commit(study,monkeypatch):
    calls=[]
    def check(date):
        calls.append(date)
        if len(calls)>1:raise ValueError('deadline reached')
    monkeypatch.setattr(f,'ensure_ontime',check)
    with pytest.raises(ValueError,match='deadline'):saved(study)
    assert not (study[0]/'sessions'/study[1]).exists()


def test_unavailable_training_labels_refused(study):
    study[8]['max_training_label_available']='2030-01-03'
    with pytest.raises(ValueError,match='unavailable'):saved(study)


def test_post_cutoff_data_snapshot_refused(study):
    study[6]['as_of']='2030-01-02T01:00:00Z'
    with pytest.raises(ValueError,match='after cutoff'):saved(study)


def test_exact_universe_and_binary_requirements():
    ids=list(map(str,range(50)));good=pd.DataFrame(dict(stock_id=ids,prediction=0))
    f.check_ids(good,ids)
    with pytest.raises(ValueError):f.check_ids(good.iloc[:-1],ids)
    with pytest.raises(ValueError):f.check_ids(good.assign(prediction=2),ids)
    with pytest.raises(ValueError):f.check_ids(good.assign(stock_id='same'),ids)


def test_evaluation_reads_saved_predictions_and_keeps_missing(study,monkeypatch):
    root,date,recipe,*_=study;saved(study)
    actual=pd.DataFrame(dict(stock_id=recipe['stock_ids'],realized_return=np.r_[np.full(25,.02),np.full(25,-.01)]))
    monkeypatch.setattr(e,'outcomes',lambda *a:actual)
    monkeypatch.setattr(jointa,'predict',lambda *a:pytest.fail('Evaluation must not regenerate shadow predictions'))
    monkeypatch.setattr(f,'now',lambda:pd.Timestamp('2030-01-03T00:00:00Z'))
    # A known session missed its deadline, even though no inference was run.
    f.write(root/'registrations/2030-01-03.json',dict(date='2030-01-03',in_observation_window=True))
    monkeypatch.setattr(f,'now',lambda:pd.Timestamp('2030-01-03T02:00:00Z'))
    report,result=e.evaluate(root)
    daily=pd.read_csv(report/'daily_comparison.csv')
    assert result['paired_sessions']==1 and result['historical_rows_used']==0
    scored=daily.loc[daily.status.eq('SCORED')].iloc[0]
    assert scored.champion_score==pytest.approx(.005)
    assert scored.jointa_score==pytest.approx(-.005)
    assert scored.paired_score_difference==pytest.approx(-.01)
    missing=daily.loc[daily.date.eq('2030-01-03')].iloc[0]
    assert missing.status=='MISSING_PROSPECTIVE_PREDICTION' and pd.isna(missing.champion_score)
    assert pd.isna(missing.cumulative_paired_score_difference)
    assert result['recommendation']=='CONTINUE_SHADOW_EVALUATION'


def test_missing_is_not_success_or_zero_return(study,monkeypatch):
    root,date,*_=study
    monkeypatch.setattr(f,'now',lambda:pd.Timestamp('2030-01-02T06:00:00Z'))
    monkeypatch.setattr(e,'outcomes',lambda *a:pytest.fail('Missing prediction must not trigger outcome scoring'))
    report,result=e.evaluate(root)
    assert result['paired_sessions']==0 and date in result['missing_sessions']
    assert pd.read_csv(report/'daily_comparison.csv').champion_score.isna().all()


def test_promotion_criteria_are_predeclared_and_never_activate(study):
    recipe=study[2]
    data=pd.DataFrame(dict(paired_score_difference=np.full(60,.001),champion_score=0.,jointa_score=.001,
        champion_all_down=np.arange(60)%2==0,jointa_all_down=False,
        regime=['positive_EN_market']*30+['nonpositive_EN_market']*30))
    assert e.recommendation(data,60,recipe)['recommendation']=='CONTINUE_SHADOW_EVALUATION'
    recipe['prospective']['complete_schedule']=True
    result=e.recommendation(data,60,recipe)
    assert result['recommendation']=='PROMOTION_RECOMMENDED' and result['automatic_promotion'] is False
    assert e.recommendation(data,61,recipe)['recommendation']=='CONTINUE_SHADOW_EVALUATION'


def test_one_extreme_day_cannot_trigger_promotion(study):
    recipe=study[2];recipe['prospective']['complete_schedule']=True
    differences=np.r_[.2,np.full(59,.001)]
    data=pd.DataFrame(dict(paired_score_difference=differences,champion_score=0.,jointa_score=differences,
        champion_all_down=True,jointa_all_down=False,regime=['positive_EN_market']*30+['nonpositive_EN_market']*30))
    result=e.recommendation(data,60,recipe)
    assert result['largest_absolute_day_share']>.25 and result['recommendation']!='PROMOTION_RECOMMENDED'


def test_ablation_only_changes_weighting_source_slots():
    assert len(jointa.SLOTS)==7
    assert [jointa.source_slot(s,False).split('_')[0] for s in jointa.SLOTS]==[s.split('_')[0] for s in jointa.SLOTS]
    assert len(set(jointa.source_slot(s,False) for s in jointa.SLOTS))==3
