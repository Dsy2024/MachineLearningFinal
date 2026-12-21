import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('jointa_submission_check',
    Path(__file__).parents[1] / 'scripts/compare_jointa_submission.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_compare_aligns_stock_ids_and_reports_direction_differences():
    prediction = pd.DataFrame({'stock_id': ['2330', '2317'], 'prediction': [0, 1]})
    submitted = pd.DataFrame({'id': ['2317', '2330'], '2026-11-19': [1, 0]})
    assert check.compare(prediction, submitted, '2026-11-19').matches.all()
    submitted.loc[0, '2026-11-19'] = 0
    result = check.compare(prediction, submitted, '2026-11-19')
    assert result.loc[~result.matches, 'stock_id'].tolist() == ['2317']


@pytest.mark.parametrize('ids,values', [(['2330', '2330'], [0, 1]),
    (['2330', '9999'], [0, 1]), (['2330', '2317'], [0, -1]),
    (['2330', '2317'], [0, float('nan')])])
def test_compare_rejects_invalid_submission(ids, values):
    prediction = pd.DataFrame({'stock_id': ['2330', '2317'], 'prediction': [0, 1]})
    submitted = pd.DataFrame({'id': ids, '2026-11-19': values})
    with pytest.raises(ValueError):
        check.compare(prediction, submitted, '2026-11-19')
