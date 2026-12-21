"""Optional regression checks on completed local research artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scripts.adaptive_jointa_study import ROOT,verify_guard,SOURCE,SOURCE_NAMES
from src.shadow.adaptive_jointa import CONFIGS

REPORT=ROOT/'reports/adaptive_jointa/20261119_adaptive_v2'
pytestmark=pytest.mark.skipif(not REPORT.exists(),reason='Local research outputs not distributed with source')


def test_preexisting_models_sources_and_submissions_unchanged():
    assert verify_guard(ROOT/'artifacts/adaptive_jointa/20261119_adaptive_v2')>=8542
    result=json.load(open(REPORT/'verification.json'))
    assert all(x['max_raw_error']==0 and x['direction_mismatches']==0 for x in result['baseline_parity'])
    assert result['prospective_predictions_created']==0 and not result['promotion']


def test_all_decisions_respect_label_and_training_cutoffs():
    x=pd.read_csv(REPORT/'decision_log.csv',parse_dates=['date'])
    label_release=pd.to_datetime(x.validation_available_at_max,utc=True)
    cut=pd.to_datetime(x.available_data_cutoff,utc=True)
    assert (label_release.isna()|label_release.lt(cut)).all()
    assert (pd.to_datetime(x.model_training_cutoff)<=x.date).all()
    assert (pd.to_datetime(x.model_training_end)<pd.to_datetime(x.model_training_cutoff)).all()
    validation_date=pd.to_datetime(x.validation_end)
    assert (validation_date.isna()|validation_date.lt(x.date)).all()
    assert x.loc[x.inner_validation_score.isna(),'selected_strategy'].eq('original').all()


def test_every_routed_prediction_matches_its_existing_causal_candidate():
    x=pd.read_csv(REPORT/'predictions.csv',dtype={'stock_id':str})
    source=pd.read_csv(SOURCE,dtype={'stock_id':str})
    for strategy,old_name in SOURCE_NAMES.items():
        routed=x.loc[x.selected_strategy.eq(strategy)]
        old=source.loc[source.model.eq(old_name),['date','stock_id','signal','pred']]
        aligned=routed.merge(old,on=['date','stock_id'],suffixes=('','_source'),validate='many_to_one')
        np.testing.assert_array_equal(aligned.signal,aligned.signal_source)
        np.testing.assert_array_equal(aligned.pred,aligned.pred_source)


def test_switching_occurs_only_at_predeclared_review_times():
    x=pd.read_csv(REPORT/'decision_log.csv')
    for name,config in CONFIGS.items():
        part=x.loc[x.model.eq(name)]
        review=part.fold_trading_index.mod(config['interval']).eq(0)
        np.testing.assert_array_equal(part.review,review)
        assert not part.loc[~review,'switched'].any()


def test_report_dtype_fix_did_not_change_any_predictions():
    failed=ROOT/'reports/adaptive_jointa/20261119_adaptive_v1/predictions.csv'
    if not failed.exists():pytest.skip('Initial report-only failure not distributed')
    from src.common import digest
    assert digest(failed)==digest(REPORT/'predictions.csv')
