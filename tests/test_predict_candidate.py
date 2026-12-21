import importlib.util
from pathlib import Path
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('single_candidate',Path(__file__).parents[1]/'scripts/predict_candidate.py')
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)


def test_schema_and_stock_order_are_explicit():
    frame=pd.DataFrame(dict(stock_id=['b','a'],date=pd.Timestamp('2030-01-02'),x=[2.,1.],unused=0.))
    rows=candidate.target_rows(frame,'2030-01-02',['a','b'],['x'])
    assert rows.x.tolist()==[1.,2.]
    with pytest.raises(ValueError,match='Missing required'):candidate.target_rows(frame,'2030-01-02',['a','b'],['missing'])


def test_missing_target_duplicate_stocks_and_future_sources_are_rejected():
    frame=pd.DataFrame(dict(stock_id=['a','a'],date=pd.Timestamp('2030-01-02'),x=1.))
    with pytest.raises(ValueError):candidate.target_rows(frame,'2030-01-02',['a'],['x'])
    frame=frame.iloc[:1].copy();frame['price__source_date']='2030-01-03'
    with pytest.raises(ValueError,match='Future'):candidate.target_rows(frame,'2030-01-02',['a'],['x'])
