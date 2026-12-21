import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('replay_dates',Path(__file__).parents[1]/'scripts/replay_jointa_dates.py')
replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)


def test_target_and_future_bars_cannot_enter_reconstructed_features():
    dates=pd.to_datetime(['2026-11-13','2026-11-16','2026-11-17'])
    x=pd.DataFrame(dict(date=dates,price=[100.,999.,9999.],y=[0,1,1]))
    glob=pd.DataFrame(dict(date=dates,global_price=[10.,999.,9999.]))
    stocks,g=replay.before_date({'a':x},glob,'2026-11-16')
    assert stocks['a'].price.tolist()==[100.] and g.global_price.tolist()==[10.]
    x.loc[x.date>=pd.Timestamp('2026-11-16'),'price']=-9999.
    after,_=replay.before_date({'a':x},glob,'2026-11-16')
    pd.testing.assert_frame_equal(stocks['a'],after['a'])


def test_missing_actuals_are_pending_not_zero_score():
    frame=pd.DataFrame(dict(prediction=np.zeros(50,dtype=int),realized_return=np.nan))
    assert replay.metric(frame) is None
    frame['realized_return']=.01
    assert replay.metric(frame)['score']==-.01
    frame.loc[0,'realized_return']=np.nan
    assert replay.metric(frame) is None


def test_training_reuse_hash_covers_labels_availability_and_feature_values():
    x=pd.DataFrame(dict(date=pd.to_datetime(['2026-11-12']),stock_id=['a'],y=[1.],realized_return=[.01],
        label_available_date=pd.to_datetime(['2026-11-16']),a=[.2]))
    before=replay.fingerprint(x,['a'])
    assert before==replay.fingerprint(x.copy(),['a'])
    for col,value in [('a',.3),('realized_return',.02),('label_available_date',pd.Timestamp('2026-11-17'))]:
        changed=x.copy();changed.loc[0,col]=value
        assert before!=replay.fingerprint(changed,['a'])
