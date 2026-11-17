"""Top50-only official daily scoring and date-block uncertainty."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def score_rows(frame, ids, strict=True):
    x = frame.loc[frame.stock_id.isin(ids)].copy()
    if x.duplicated(['date', 'stock_id']).any():
        raise ValueError('Duplicate score row')
    if not x.pred.isin([0, 1]).all() or not np.isfinite(x.realized_return).all():
        raise ValueError('Invalid score values')
    count = x.groupby('date').stock_id.nunique()
    if strict and (count != len(ids)).any():
        raise ValueError('Official scoring requires all 50 realized returns for each date')
    x['contribution'] = (2*x.pred-1)*x.realized_return
    x['correct'] = x.pred == x.y
    daily = x.groupby('date').agg(score=('contribution', 'mean'), accuracy=('correct', 'mean'),
                                 n=('stock_id', 'count'))
    daily['cumulative_score'] = daily.score.cumsum()
    return x, daily


def bootstrap(values, samples=2000, seed=42, block=5):
    """Moving 5-trading-day blocks retain some serial dependence."""
    v = np.asarray(values)
    rng = np.random.default_rng(seed)
    block = min(block, len(v))
    starts = rng.integers(0, len(v)-block+1, size=(samples, int(np.ceil(len(v)/block))))
    draw = v[(starts[..., None]+np.arange(block)).reshape(samples, -1)[:, :len(v)]].mean(axis=1)
    return np.quantile(draw, [0.025, 0.975]).tolist()


def summarize(rows, daily, samples=2000, seed=42, probability=False):
    low, high = bootstrap(daily.score, samples, seed)
    result = dict(score=float(rows.contribution.mean()), mean_daily_score=float(daily.score.mean()), cumulative_score=float(daily.score.sum()),
                  accuracy=float(rows.correct.mean()), daily_std=float(daily.score.std()),
                  daily_median=float(daily.score.median()), positive_day_ratio=float((daily.score > 0).mean()),
                  worst_day=float(daily.score.min()), days=len(daily), rows=len(rows), ci_low=low, ci_high=high)
    result['auc'] = float(roc_auc_score(rows.y, rows.signal)) if probability and rows.y.nunique() == 2 else None
    return result


def complete_dates(data, ids, start, end):
    x = data.loc[data.stock_id.isin(ids) & data.date.between(start, end)
                 & data.y.isin([0, 1]) & data.realized_return.notna()]
    counts = x.groupby('date').stock_id.nunique()
    return counts.index[counts == len(ids)]
