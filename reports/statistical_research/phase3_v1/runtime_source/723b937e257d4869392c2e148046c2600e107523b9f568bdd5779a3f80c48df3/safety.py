"""Fail closed for heterogeneous market-label release dates in frozen studies."""
import numpy as np
import pandas as pd


def check_cutoff(data,cutoff):
    cut=pd.Timestamp(cutoff);rows=data.rows(cut,0);days=np.unique(data.date_code[rows])
    bad=days[np.isfinite(data.market[days])&(data.market_available[days]>cut.to_datetime64())]
    if len(bad):
        raise ValueError('Market target constituents have heterogeneous release dates: some complete Top50 market targets are not yet released. Baseline/VAR would be unsafe; this study must not run before eligibility handling is updated.')
    return dict(cutoff=str(cut),training_rows=len(rows),market_dates=len(days),unreleased_market_targets=len(bad))


def audit(data):
    cuts=[]
    for fold in data.cfg['outer_folds']:
        cuts.append(pd.Timestamp(fold['start']));cuts.extend(c for c,_ in data.inner_splits(fold['start']))
    cuts.append(pd.Timestamp(data.cfg['shadow_date']))
    out=pd.DataFrame([check_cutoff(data,c) for c in sorted(set(cuts))]);out.to_csv(data.root/'training_availability_audit.csv',index=False)
    return out
