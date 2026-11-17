"""Frozen-split official-objective study; historical exposure is explicit."""
import copy
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import digest, json_write, path, provenance
from src.models.registry import BASE_CLASSIFIERS, WEIGHTED_CLASSIFIERS
from src.validation.backtest import run as backtest
from src.validation.metrics import score_rows, summarize, bootstrap

BINS = [0, .005, .01, .02, .03, np.inf]
LABELS = ['0-0.5%', '0.5-1%', '1-2%', '2-3%', '3%+']


def magnitude_analysis(output):
    x = output.copy()
    x['bucket'] = pd.cut(x.realized_return.abs(), BINS, labels=LABELS, right=False)
    x['contribution'] = (2*x.pred-1)*x.realized_return
    x['correct'] = x.pred == x.y
    a = x.groupby(['model', 'bucket'], observed=False).agg(
        rows=('pred', 'size'), accuracy=('correct', 'mean'),
        contribution_sum=('contribution', 'sum'), bucket_mean_score=('contribution', 'mean'))
    # Each bucket's additive contribution to the overall row-mean score.
    a['sample_ratio'] = a.rows / x.groupby('model').size()
    a['score_contribution'] = a.contribution_sum / x.groupby('model').size()
    return a.reset_index()


def table(frame):
    def cell(v):
        return f'{v:.8f}' if isinstance(v, (float, np.floating)) else str(v)
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |',
                      '| ' + ' | '.join(['---']*len(frame.columns)) + ' |']
                     + ['| ' + ' | '.join(cell(v) for v in row) + ' |'
                        for row in frame.itertuples(index=False, name=None)])


def analyze(folder, cfg):
    from src.data.pipeline import universe
    ids = universe(cfg)['Top50@Y']
    output = pd.read_csv(folder/'oof_predictions.csv', dtype={'stock_id': str}, parse_dates=['date'])
    keys = ['date', 'stock_id']
    reference = None
    summaries, fold_summaries = [], []
    for name, x in output.groupby('model'):
        observed = set(map(tuple, x[keys].to_numpy()))
        if reference is None:
            reference = observed
        assert observed == reference, f'Model coverage differs: {name}'
        rows, daily = score_rows(x, ids)
        summaries.append(dict(model=name, **summarize(rows, daily, cfg['bootstrap_samples'], cfg['seed'])))
        for fold, z in x.groupby('fold'):
            rows, d = score_rows(z, ids)
            fold_summaries.append(dict(model=name, fold=fold, **summarize(rows, d, cfg['bootstrap_samples'], cfg['seed'])))
    comparison = pd.DataFrame(summaries).sort_values('score', ascending=False)
    folds = pd.DataFrame(fold_summaries)
    stability = folds.groupby('model').score.agg(worst_fold='min', fold_std='std', positive_folds=lambda v: int((v > 0).sum()))
    comparison = comparison.merge(stability, on='model')
    comparison.to_csv(folder/'model_comparison.csv', index=False)
    folds.to_csv(folder/'all_fold_metrics.csv', index=False)
    buckets = magnitude_analysis(output)
    buckets.to_csv(folder/'return_buckets.csv', index=False)
    fold_buckets = pd.concat([magnitude_analysis(x).assign(fold=i) for i, x in output.groupby('fold')])
    fold_buckets.to_csv(folder/'return_buckets_by_fold.csv', index=False)
    np.testing.assert_allclose(buckets.groupby('model').score_contribution.sum().sort_index(),
                               comparison.set_index('model').score.sort_index(), atol=1e-14)
    daily = pd.read_csv(folder/'daily_scores.csv', parse_dates=['date'])
    plot_panels(daily, folder)
    paired = []
    for base in sorted(BASE_CLASSIFIERS):
        w = 'weighted_'+base
        a = daily.loc[daily.model == base, ['date','score']]
        b = daily.loc[daily.model == w, ['date','score']]
        z = a.merge(b, on='date', suffixes=('_base','_weighted'), validate='one_to_one')
        delta = z.score_weighted-z.score_base
        lo, hi = bootstrap(delta, cfg['bootstrap_samples'], cfg['seed'])
        paired.append(dict(base=base, weighted=w, score_delta=delta.mean(), ci_low=lo, ci_high=hi,
                           improved_days_ratio=(delta > 0).mean()))
    pd.DataFrame(paired).to_csv(folder/'weighted_comparison.csv', index=False)
    # Previously viewed holdout is explicitly retrospective; never select using it.
    period_records = []
    for period, mask in [('pre_existing_holdout', output.date < pd.Timestamp(cfg['holdout_start'])),
                         ('previously_exposed_holdout', output.date >= pd.Timestamp(cfg['holdout_start']))]:
        for name, x in output.loc[mask].groupby('model'):
            r, d = score_rows(x, ids)
            period_records.append(dict(period=period, model=name, **summarize(r,d,cfg['bootstrap_samples'],cfg['seed'])))
    pd.DataFrame(period_records).to_csv(folder/'historical_periods.csv', index=False)
    ml = comparison.loc[~comparison.model.isin(['always_down','always_up','ensemble','inner_selected'])]
    accuracy = ml.sort_values('accuracy', ascending=False).iloc[0]
    winner = ml.iloc[0]
    selected = comparison.loc[comparison.model == 'inner_selected'].iloc[0]
    cols = ['model','score','accuracy','mean_daily_score','daily_std','positive_day_ratio','worst_fold','positive_folds','ci_low','ci_high','days']
    text = f'''# 官方 Competition Score 完整評估

原始三個 Validation 時間切分、Top50 完整日期篩選、504 日訓練窗、60 日內層驗證、F 特徵組均保留。每個模型每個 outer fold 的超參數只依更早 inner Score 選擇（2 trials，有限搜尋），然後在 outer 開始日重訓，整段 outer 不更新。共 {len(ml)} 個 ML 模型，另加 ensemble、inner_selected、always-down/up；所有 outer fold 一併報告。

Score = mean((2*pred-1)*actual_intraday_return)。Score 使用樣本等權；Mean Daily Score 使用日期等權，完整 Top50 每日均為 50 筆所以兩者相同。日分數標準差使用 ddof=1；正分日比例為 score>0；累積分數為每日分數加總，非複利報酬。報酬以小數呈現（乘 100 為百分比，乘 10000 為 bps）。

## Accuracy 與 Score

ML Accuracy 最高：{accuracy.model}，Accuracy={accuracy.accuracy:.6%}，Score={accuracy.score:.8f}。ML Score 最高：{winner.model}，Accuracy={winner.accuracy:.6%}，Score={winner.score:.8f}。兩者是否不同：{accuracy.model != winner.model}。基準也納入的 Accuracy 最高為 {comparison.sort_values('accuracy', ascending=False).iloc[0].model}。

{table(comparison[cols])}

## 跨 fold 穩定性

{table(folds[['model','fold','score','accuracy','daily_std','positive_day_ratio']])}

## 報酬大小分組

區間採左閉右開：[0,0.5%)、[0.5%,1%)、[1%,2%)、[2%,3%)、[3%,∞)。零報酬依資料提供的 y 評估 Accuracy，Score 為零。bucket_mean_score 是組內平均；score_contribution 是該組 contribution_sum / 全模型樣本數，五組相加恰等於官方 Score。這是事後診斷分組，沒有用來決定推論。

{table(buckets.loc[buckets.model.isin([accuracy.model, winner.model]), ['model','bucket','rows','accuracy','sample_ratio','bucket_mean_score','score_contribution']])}

所有模型、各 fold 分組完整資料見 return_buckets.csv 及 return_buckets_by_fold.csv。

## Return regression 與加權分類

Ridge、LightGBM、XGBoost、CatBoost 等回歸模型直接 fit realized_return；輸出 >0 為 1，否則 0。六組分類家族均比較一般分類與 abs(return) 加權分類；權重只從各次 fit 的訓練列計算並除以訓練平均，零報酬權重為零，沒有 winsorize。此正比例縮放保留相對權重，固定搜尋範圍下正則化效果可能受影響。推論只讀 features 與 stock_id；分類閾值固定 >0.5，沒有使用當期真實報酬或調整 outer 閾值。

{table(pd.DataFrame(paired))}

## 推薦與測試區間限制

{winner.model} 是歷史 pooled OOS Score 最高的候選；須同時檢視 worst_fold、daily_std、positive_day_ratio 及相對基準 paired_excess_ci.csv，不能只看 Accuracy 或最好 fold。這個候選來自已看過 outer 的多模型比較，屬描述性研究推薦，不能當成已通過獨立最終測試的部署結論。真正只讀 inner 的完整選擇政策 inner_selected Score={selected.score:.8f}。其選擇與超參數不讀 outer，但 inner 超參數搜尋與政策選擇共用內層資料，可能對內層過度擬合；outer 評估涵蓋此風險。

既有 reports/backtest/manifest.json 與 EXECUTION.md 已明確記錄歷史後期被查看；2026-09-01 起區間也早已包含在 outer 報告。historical_periods.csv 只能稱 retrospective holdout，無法重建未接觸的獨立測試。為保留原切分，不從現有 outer 刪掉此區間，也不宣稱已滿足獨立歷史 final test。

在本次重跑前寫入 study_lock.json，凍結 future final test：2026-11-17 至 2027-02-26，沿用同一內層選擇政策、特徵、訓練窗、試驗預算，在區間開始前 cutoff 可取得的標籤訓練一次。此期間沒有完整已知標籤，尚未評分；必須在開盤前保存可稽核預測，再於區間結束一次性揭露分數。只有 prospective/manifest.json 及模型不代表曾於開盤前實際預測；尚無此證據。不能以未來 final 分數重新選模型再宣稱同一次測試成功。

歷史發布時間與 adjusted-price vintage 不齊，沿用原 2/3/4 日保守 availability 假設；因此這是真實資料、時間外推的 retrospective OOS，不能證明所有歷史資料版本當時均可用。95% CI 為 5 個交易日 moving-block bootstrap，未修正多模型選擇。沒有單憑正均分宣稱穩定超額。

每日原始分數圖 daily_score.png、20 日均分 score.png、累積分數 cumulative_score.png；每日數字 daily_scores.csv。完整模型參數、日期、內層 trial、政策選擇可在 fold_results.csv、search_trials.json、inner_selection.json 稽核。
'''
    (folder/'REPORT.md').write_text(text)
    json_write(folder/'verification.json', dict(models=len(comparison), ml_models=len(ml),
        all_models_same_rows=True, bucket_contributions_reconcile=True,
        folds=sorted(output.fold.unique().tolist()), days=int(comparison.days.iloc[0]),
        independent_historical_final_test=False, prospective_test_scored=False))
    return comparison


def plot_panels(daily, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = sorted(daily.model.unique())
    for metric in ['score', 'cumulative_score']:
        fig, axes = plt.subplots(int(np.ceil(len(names)/3)), 3, figsize=(18, 2.4*int(np.ceil(len(names)/3))), sharex=True, sharey=True)
        for ax, name in zip(axes.flat, names):
            d = daily.loc[daily.model == name].sort_values('date')
            ax.plot(d.date, d[metric]*10000, linewidth=.7)
            ax.axhline(0, color='black', linewidth=.4)
            ax.set_title(name, fontsize=9)
            ax.tick_params(axis='both', labelsize=7)
        for ax in list(axes.flat)[len(names):]:
            ax.set_visible(False)
        fig.suptitle(('Daily official score' if metric == 'score' else 'Sum of daily official scores')+' (bps; not compounded)')
        fig.autofmt_xdate()
        fig.tight_layout(rect=[0, 0, 1, .98])
        fig.savefig(folder/f'{metric}_panels.png', dpi=120)
        plt.close(fig)


def run(cfg):
    cfg = copy.deepcopy(cfg)
    cfg['models'] = list(cfg['models'])
    cfg['models'] += sorted(WEIGHTED_CLASSIFIERS-set(cfg['models']))
    root = path(cfg, 'reports')/'score_study'
    root.mkdir(parents=True, exist_ok=True)
    cfg['reports'] = str(root)
    lock = dict(**provenance(cfg), historical_holdout_exposed=True,
        final_test_start='2026-11-17', final_test_end='2027-02-26',
        policy='Existing inner_selected; fixed at test start, no final labels in selection',
        implementation={str(p):digest(p) for p in [Path(__file__), Path('src/models/registry.py'), Path('src/validation/backtest.py')]},
        versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','lightgbm','xgboost','catboost','optuna']})
    lockfile = root/'study_lock.json'
    if lockfile.exists():
        old = json.loads(lockfile.read_text())
        if old['implementation'] != lock['implementation'] or old['config'] != lock['config']:
            raise ValueError('Study is frozen; use a new report directory for a new protocol')
    else:
        json_write(lockfile, lock)
    backtest(cfg)
    return analyze(root/'backtest', cfg)
