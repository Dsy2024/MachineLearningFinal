import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('daily_pair',Path(__file__).parents[1]/'scripts/compare_daily_jointa_soft.py')
daily=importlib.util.module_from_spec(spec);spec.loader.exec_module(daily)


class ConstantChampion:
    def predict(self,frame):return np.full(len(frame),-.001)


def test_ontime_allows_advance_execution_but_blocks_deadline_and_past(monkeypatch):
    monkeypatch.setattr(daily,'now',lambda:pd.Timestamp('2030-01-01 20:00',tz='Asia/Taipei'))
    daily.ontime('2030-01-02')
    with pytest.raises(ValueError):daily.ontime('2030-01-01')
    monkeypatch.setattr(daily,'now',lambda:pd.Timestamp('2030-01-02 09:00',tz='Asia/Taipei'))
    with pytest.raises(ValueError):daily.ontime('2030-01-02')
    monkeypatch.setattr(daily,'now',lambda:pd.Timestamp('2030-01-02 08:00',tz='Asia/Taipei'))
    daily.ontime('2030-01-02')


def test_advance_training_cutoff_uses_actual_snapshot_day_not_future_target():
    assert daily.training_cutoff('2030-01-02','2030-01-01T20:00:00+08:00')=='2030-01-01'
    assert daily.training_cutoff('2030-01-02','2030-01-01T16:01:00Z')=='2030-01-02'
    assert daily.training_cutoff('2030-01-02','2030-01-02T08:00:00+08:00')=='2030-01-02'


def test_model_summary_distinguishes_raw_scores_from_unavailable_official_score():
    result=daily.summarize_models(dict(champion=np.array([-.01,0.,.02])),dict(champion='fixed'))['champion']
    assert result['up']==1 and result['down']==2 and result['model_version']=='fixed'
    assert result['raw_score_mean']==pytest.approx(.01/3)
    assert result['official_score'] is None and result['accuracy'] is None
    with pytest.raises(ValueError):daily.summarize_models(dict(champion=[np.nan]))


def test_latest_analysis_summary_preserves_prior_and_sealed_summary(tmp_path):
    sealed=tmp_path/'sealed';sealed.mkdir();(sealed/'summary.json').write_text('{"immutable":true}')
    daily.latest_summary(tmp_path,dict(champion_up=42))
    daily.latest_summary(tmp_path,dict(champion_up=42,actual_up=30))
    assert json.load(open(tmp_path/'summary.json'))['actual_up']==30
    backup=list((tmp_path/'summary_history').glob('*.json'))
    assert len(backup)==1 and json.load(open(backup[0]))==dict(champion_up=42)
    assert (sealed/'summary.json').read_text()=='{"immutable":true}'


def test_inner_validation_is_not_mislabeled_as_raw_or_realized_score():
    summary=dict(models=daily.summarize_models({name:[.001] for name in ['jointa','soft_blend','champion']}),
        jointa_choice=dict(fallback=True,inner_original_score=.002),soft_blend_choice=dict(score=.003))
    daily.label_selection_scores(summary)
    assert summary['models']['jointa']['inner_validation_score']==.002
    assert summary['models']['soft_blend']['inner_validation_score']==.003
    assert summary['models']['champion']['inner_validation_score'] is None
    assert 'overlaps' in summary['models']['champion']['inner_validation_score_reason']
    assert summary['models']['soft_blend']['raw_score_mean']==.001
    assert summary['models']['soft_blend']['official_score'] is None


def test_registration_copies_official_template_and_never_overwrites(tmp_path,monkeypatch):
    ids=[str(1000+i) for i in range(50)]
    parent=dict(stock_ids=ids,version='strict',feature_schema=['x'])
    soft=dict(earliest_session='2030-01-02',version='soft')
    monkeypatch.setattr(daily,'contracts',lambda:(parent,dict(config_hash='p'),soft,dict(config_hash='s')))
    monkeypatch.setattr(daily,'now',lambda:pd.Timestamp('2030-01-01 20:00',tz='Asia/Taipei'))
    template=tmp_path/'official.csv';pd.DataFrame({'id':ids,'2030-01-02':0}).to_csv(template,index=False)
    root=tmp_path/'study';folder=daily.register(root,'2030-01-02',template)
    assert (folder/'official_template.csv').read_bytes()==template.read_bytes()
    assert json.load(open(folder/'registration.json'))['stock_ids']==ids
    with pytest.raises(FileExistsError):daily.register(root,'2030-01-02',template)


def test_alignment_ignores_extra_candidate_but_refuses_missing_required_feature():
    ids=[str(1000+i) for i in range(50)]
    x=pd.DataFrame(dict(date=pd.Timestamp('2030-01-02'),stock_id=ids,x=np.arange(50.),cross__breadth=.5,price__source_date=pd.Timestamp('2030-01-01')))
    target=daily.aligned_target(x,'2030-01-02',ids,['x'])
    np.testing.assert_array_equal(target.x,np.arange(50.))
    with pytest.raises(ValueError,match='Missing required'):daily.aligned_target(x,'2030-01-02',ids,['missing'])
    x['price__source_date']=pd.Timestamp('2030-01-03')
    with pytest.raises(ValueError,match='Future source'):daily.aligned_target(x,'2030-01-02',ids,['x'])


def test_evaluation_cannot_run_before_market_close(tmp_path,monkeypatch):
    monkeypatch.setattr(daily,'now',lambda:pd.Timestamp('2030-01-02 10:00',tz='Asia/Taipei'))
    with pytest.raises(ValueError,match='market close'):daily.evaluate(tmp_path,'2030-01-02',tmp_path)


def test_evaluation_refuses_modified_prediction_without_refitting(tmp_path,monkeypatch):
    from src.common import digest
    monkeypatch.setattr(daily,'now',lambda:pd.Timestamp('2030-01-02 18:00',tz='Asia/Taipei'))
    folder=tmp_path/'2030-01-02/sealed';folder.mkdir(parents=True)
    pred=folder/'jointa_predictions.csv';pred.write_text('original')
    commit=dict(sealed_at='2030-01-02T08:00:00+08:00',files={'jointa_predictions.csv':digest(pred)})
    (folder/'COMMIT.json').write_text(json.dumps(commit));pred.write_text('modified')
    with pytest.raises(ValueError,match='changed'):daily.evaluate(tmp_path,'2030-01-02',tmp_path)


@pytest.mark.parametrize('advance',[False,True])
def test_pair_seals_same_input_and_scores_saved_directions_only(tmp_path,monkeypatch,advance):
    import joblib
    ids=[str(1000+i) for i in range(50)];date='2030-01-02'
    parent=dict(stock_ids=ids,version='strict',feature_schema=['x'],
        base_config=dict(quality=dict(required_features=['x'],max_missing_feature_fraction=.65)))
    soft=dict(earliest_session=date,version='soft',selector=dict(rule='soft'))
    monkeypatch.setattr(daily,'contracts',lambda:(parent,dict(config_hash='p'),soft,dict(config_hash='s')))
    monkeypatch.setattr(daily,'PARENT',tmp_path/'parent')
    champion_file=tmp_path/'parent/champion/model.joblib';champion_file.parent.mkdir(parents=True)
    joblib.dump(dict(models=dict(elastic=ConstantChampion())),champion_file)
    monkeypatch.setattr(daily,'now',lambda:pd.Timestamp('2030-01-01 20:00',tz='Asia/Taipei'))
    template=tmp_path/'official.csv';pd.DataFrame({'id':ids,date:0}).to_csv(template,index=False)
    root=tmp_path/'study';daily.register(root,date,template)
    execution='2030-01-01 20:00' if advance else '2030-01-02 08:00'
    snapshot='2030-01-01T19:50:00+08:00' if advance else '2030-01-02T07:50:00+08:00'
    expected_cutoff='2030-01-01' if advance else date
    monkeypatch.setattr(daily,'now',lambda:pd.Timestamp(execution,tz='Asia/Taipei'))
    data=pd.DataFrame(dict(date=pd.Timestamp(date),stock_id=ids,x=np.arange(50.),price__source_date=pd.Timestamp('2030-01-01'),price__stale=False))
    from src.features import pipeline,freshness
    monkeypatch.setattr(pipeline,'cached',lambda cfg,date:(data,dict(snapshot_id='shared',as_of=snapshot),{'Top50@Y':ids}))
    monkeypatch.setattr(freshness,'summarize_freshness',lambda target:pd.DataFrame(dict(stock_id=ids)))
    def bundle():return dict(training_end='2029-12-28',max_training_label_available='2030-01-01',choice=dict(fallback=False),models={},pre=None)
    calls=[]
    def fit(*args):
        calls.append(args[1]);return bundle()
    monkeypatch.setattr(daily.jointa,'fit',fit)
    monkeypatch.setattr(daily.selector_runtime,'fit',fit)
    monkeypatch.setattr(daily.jointa,'predict',lambda *args:(np.full(50,-.001),{}))
    monkeypatch.setattr(daily.selector_runtime,'predict',lambda *args:np.full(50,.001))
    folder=daily.run(root,date)
    assert calls==[expected_cutoff,expected_cutoff]
    assert json.load(open(folder/'summary.json'))['training_cutoff']==expected_cutoff
    assert json.load(open(folder/'COMMIT.json'))['common_snapshot_id']=='shared'
    summary=json.load(open(folder/'summary.json'))
    assert summary['champion_up']==0 and summary['champion_down']==50
    assert summary['models']['champion']['raw_score_mean']==pytest.approx(-.001)
    assert summary['models']['champion']['official_score'] is None
    assert (folder.parent/'summary.json').exists()
    assert pd.read_csv(folder/'jointa_predictions.csv').prediction.eq(0).all()
    assert pd.read_csv(folder/'soft_blend_predictions.csv').prediction.eq(1).all()
    assert not (tmp_path/'submissions').exists()
    with pytest.raises(FileExistsError):daily.run(root,date)
