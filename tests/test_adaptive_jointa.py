import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.shadow import adaptive_jointa as a


def history(n=150):
    dates=pd.bdate_range('2030-01-01',periods=n)
    x=pd.DataFrame(dict(date=dates,epoch='epoch1',available_at=[(d+pd.Timedelta(days=4)).tz_localize('Asia/Taipei').isoformat() for d in dates],
        market_return=np.sin(np.arange(n))*.01,regime=['low_vol','high_vol']*(n//2)+(['low_vol'] if n%2 else [])))
    for i,s in enumerate(a.STRATEGIES):
        x[s+'__score']=.0001*(i+1)
        x[s+'__all_down']=int(s=='original')
    return x


def test_unreleased_current_future_and_different_epoch_are_excluded():
    h=history(80);date=h.date.iloc[50]
    known=a.available_history(h,date,'epoch1')
    assert known.date.max()<date
    assert pd.to_datetime(known.available_at,utc=True).max()<a.cutoff(date)
    assert a.available_history(h,date,'different').empty
    revised=h.copy();row=known.index[-1]
    revised.loc[row,'available_at']=(date+pd.Timedelta(hours=10)).tz_localize('Asia/Taipei').isoformat()
    assert row not in a.available_history(revised,date,'epoch1').index


@pytest.mark.parametrize('name',list(a.CONFIGS))
def test_future_outcome_mutations_cannot_change_today_choice(name):
    h=history();date=h.date.iloc[100]
    before=a.AdaptiveSelector(a.CONFIGS[name]).decide(date,'epoch1',100,h)
    changed=h.copy();mask=pd.to_datetime(changed.available_at,utc=True)>=a.cutoff(date)
    for s in a.STRATEGIES:
        changed.loc[mask,s+'__score']=-9999 if s=='soft_blend' else 9999
    changed.loc[mask,'market_return']=999999
    after=a.AdaptiveSelector(a.CONFIGS[name]).decide(date,'epoch1',100,changed)
    assert before==after


def test_full_window_required_and_epoch_reset_prevents_cross_model_validation():
    h=history(50);date=h.date.iloc[-1]
    state=a.AdaptiveSelector(dict(interval=20,window=60,mode='best'))
    choice=state.decide(date,'epoch1',0,h)
    assert choice['selected_strategy']=='original' and choice['reason']=='insufficient_history_original'
    choice=state.decide(date,'epoch2',0,h)
    assert choice['known_performance_days']==0 and choice['epoch_reset']


def test_hold_between_reviews_even_when_recent_winner_changes():
    h=history();date=h.date.iloc[100]
    state=a.AdaptiveSelector(dict(interval=20,window=20,mode='best'))
    assert state.decide(date,'epoch1',100,h)['selected_strategy']=='soft_blend'
    changed=h.copy();changed['original__score']=1.
    choice=state.decide(date+pd.Timedelta(days=1),'epoch1',101,changed)
    assert choice['selected_strategy']=='soft_blend' and not choice['review']


def test_hysteresis_requires_two_successive_confirmations():
    h=history();date=h.date.iloc[100]
    state=a.AdaptiveSelector(dict(interval=20,window=20,mode='hysteresis',margin_se=1.,confirmations=2))
    first=state.decide(date,'epoch1',100,h)
    assert first['selected_strategy']=='original' and first['pending_confirmations']==1
    second=state.decide(h.date.iloc[120],'epoch1',120,h)
    assert second['selected_strategy']=='soft_blend' and second['scheduled_switch']


def test_margin_estimated_from_legal_validation_delta_only():
    assert a.improvement_margin(np.zeros(40))==0
    assert a.improvement_margin(np.arange(40)/100)>0


def test_regime_uses_only_known_past_returns_and_not_full_period_quantiles():
    h=history();date=h.date.iloc[90]
    known=a.available_history(h,date,'epoch1')
    tag,vol,threshold=a.market_regime(known)
    assert tag in ['high_vol','low_vol'] and vol>=0 and threshold>=0
    assert a.market_regime(known.iloc[:19])[0]=='unknown'


def test_duplicate_candidate_date_is_rejected():
    h=history(50);h=pd.concat([h,h.iloc[:1]],ignore_index=True)
    with pytest.raises(ValueError,match='Duplicate'):a.available_history(h,'2031-01-01','epoch1')


def test_no_overwrite_experiment_initialization(tmp_path):
    spec=importlib.util.spec_from_file_location('adaptive_study_test',Path(__file__).parents[1]/'scripts/adaptive_jointa_study.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with pytest.raises(FileExistsError):module.initialize(tmp_path)


def test_repeated_replay_is_deterministic_and_does_not_mutate_history():
    h=history(80);before=h.copy(deep=True)
    one=a.AdaptiveSelector(a.CONFIGS['adaptive_10_w40']);two=a.AdaptiveSelector(a.CONFIGS['adaptive_10_w40'])
    for i in [0,10,20,30,40,50,60]:
        assert one.decide(h.date.iloc[i],'epoch1',i,h)==two.decide(h.date.iloc[i],'epoch1',i,h)
    pd.testing.assert_frame_equal(h,before)
