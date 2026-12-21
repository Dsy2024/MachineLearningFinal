import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('completed_feature_replay',Path(__file__).parents[1]/'scripts/replay_completed_features.py')
replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)


def test_target_and_future_rows_never_enter_completed_values(tmp_path):
    path=tmp_path/'2330.csv'
    x=pd.DataFrame(dict(date=['2026-11-18','2026-11-19','2026-11-20','2026-11-23'],
        **{'foreign_investors_shareholding:全體外資及陸資持股比率':[60.,61.,99.,100.]}))
    x.to_csv(path,index=False)
    _,before,receipt=replay.completed_day(path,'2026-11-20','2026-11-19','market',{})
    assert receipt['discarded_target_or_future_rows']==2
    x.loc[x.date.ge('2026-11-20'),'foreign_investors_shareholding:全體外資及陸資持股比率']=-999999.
    x.to_csv(path,index=False)
    _,after,_=replay.completed_day(path,'2026-11-20','2026-11-19','market',{})
    pd.testing.assert_frame_equal(before,after)
    assert before.iloc[0,0]==61.


def test_missing_or_duplicate_completion_date_is_rejected(tmp_path):
    path=tmp_path/'2330.csv'
    pd.DataFrame(dict(date=['2026-11-20'],RSI=[50.])).to_csv(path,index=False)
    with pytest.raises(ValueError,match='exactly one'):replay.completed_day(path,'2026-11-20','2026-11-19','market',{})
    pd.DataFrame(dict(date=['2026-11-19','2026-11-19'],RSI=[50.,51.])).to_csv(path,index=False)
    with pytest.raises(ValueError,match='exactly one'):replay.completed_day(path,'2026-11-20','2026-11-19','market',{})


def test_feature_engineering_refuses_target_day_raw_before_build(monkeypatch):
    monkeypatch.setattr(replay,'build',lambda *args:pytest.fail('Must reject raw input before building features'))
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2026-11-19','2026-11-20'])))
    with pytest.raises(ValueError,match='Target-day'):replay.make_features({'2330':frame},frame,'2026-11-20',{},['2330'],['x'])
