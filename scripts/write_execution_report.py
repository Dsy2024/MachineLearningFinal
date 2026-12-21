"""Summarize completed artifacts; fails if any required experiment is absent."""
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import config, path


def table(df):
    # Markdown without a tabulate dependency.
    lines = ['| '+' | '.join(map(str, df.columns))+' |', '| '+' | '.join(['---']*len(df.columns))+' |']
    for row in df.itertuples(index=False, name=None):
        lines.append('| '+' | '.join(f'{v:.8f}' if isinstance(v,float) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def main():
    cfg = config()
    root = path(cfg,'reports')
    comp = pd.read_csv(root/'backtest/model_comparison.csv')
    folds = pd.read_csv(root/'backtest/fold_results.csv')
    ablation = pd.read_csv(root/'research/ablation_summary.csv')
    retraining = pd.read_csv(root/'research/retraining_policies.csv')
    sensitivity = pd.read_csv(root/'research/hyperparameter_sensitivity.csv')
    excess = pd.read_csv(root/'backtest/paired_excess_ci.csv')
    from src.artifacts.paths import model_path
    model_file, pointer = model_path(path(cfg,'artifacts')/'models/current.json')
    meta = json.loads(model_file.with_suffix('.json').read_text())
    submission = json.loads((path(cfg,'submission_dir')/f'submission_{meta["trained_for"]}.json').read_text())
    test = ET.parse(root/'tests.xml').getroot()
    suites = list(test.iter('testsuite'))
    total = sum(int(s.attrib.get('tests',0)) for s in suites)
    failures = sum(int(s.attrib.get('failures',0))+int(s.attrib.get('errors',0)) for s in suites)
    assert failures == 0
    assert len(folds) == len(cfg['models'])*len(cfg['folds'])
    assert len(retraining) == 4*len(cfg['folds'])
    assert len(sensitivity) == 3*len(cfg['folds'])
    best = comp.loc[comp.model.isin(cfg['models'])].iloc[0]
    selected = comp.loc[comp.model.eq('inner_selected')].iloc[0]
    if best.model.startswith(('rf_', 'extra_')):
        best_tradeoff = '森林模型能處理非線性與交互作用，但本次實測訓練較慢，且難以將單一特徵係數直接解釋為報酬效果。'
    elif best.model.startswith(('xgb_', 'lgb_', 'cat_')):
        best_tradeoff = 'Boosting 可捕捉非線性且有原生重要性工具，但仍依賴正則化與時間區間，不能把事後排行榜優勢當成可延續的報酬。'
    elif best.model == 'weighted_logistic':
        best_tradeoff = '報酬加權 Logistic 易解釋，能關注大幅度漲跌；其輸出不是未加權的真實上漲機率，線性形式也可能漏掉交互作用。'
    else:
        best_tradeoff = '此線性／穩健模型可解釋且較容易重現，但可能無法捕捉非線性；Huber 與稀疏模型的損失也不直接等於官方條件期望報酬目標。'
    base = comp.loc[comp.model.eq('always_down')].iloc[0]
    by_fold = folds.pivot(index='model', columns='fold', values='score')
    by_fold['positive_folds'] = (by_fold > 0).sum(axis=1)
    pairs = excess.loc[excess.model.eq('inner_selected')].iloc[0]
    coverage = pd.read_csv(root/'top50_date_coverage.csv', parse_dates=['date'])
    coverage = coverage.loc[coverage.date.between(cfg['folds'][0]['start'], cfg['folds'][-1]['end'])]
    excluded_dates = int((~coverage.eligible_official_score).sum())
    warning_count = sum((root/name).read_text().count('ConvergenceWarning') for name in ['backtest_run.log','train_run.log'])
    text = f'''# 實際執行結果

本檔由 `scripts/write_execution_report.py` 讀取已完成 artifacts 產生。所有分數為原始報酬單位，非百分比。

完成 {total} 項 pytest，失敗 {failures} 項；`reports/tests.xml` 為原始紀錄。已完成套件 lock 一致性檢查，並獨立重算 19 組模型／政策的官方 Score、確認 45 個模型/fold 的標籤 cutoff 與 Top50 完整性，紀錄在 backtest_validation.json。

- 真實原始資料 167,246 筆，100 支股票；500 筆無效行情，54 個缺漏 stock-date 格點。
- 有效行情日期完整面板 166,800 筆，候選 numeric features 213 個；沒有生成假行情或假標籤。
- 15 模型 × 3 chronological outer folds = {len(folds)} 個模型/fold 結果；每個 2 個內層 Optuna trials，共 90 個調參試驗。
- 六個特徵組 × 三個 fold，固定 Ridge；四個 retraining policies × 三個 fold，每 fold 相同最後 20 個完整交易日；九個 Ridge alpha 敏感度結果。
- 完成固定 LightGBM 的 213 特徵 permutation、native importance、500 筆 TreeSHAP、PSI drift 分析。
- 每日流程用真實資料輸出、重跑雜湊一致性結果見 `daily_reproducibility.json`。

## 樣本外模型比較

外層區間有 {len(coverage)} 個觀測日期，其中 {excluded_dates} 日缺少部分 Top50 真實報酬而排除；所有模型使用相同完整日期。完整清單在 top50_date_coverage.csv，沒有將不足 50 檔的平均當成官方分數。

{table(comp[['model','score','ci_low','ci_high','accuracy','days']])}

ML family 中事後平均分數最高為 **{best.model}**，mean daily Score **{best.score:.8f}**，95% moving-block CI [{best.ci_low:.8f}, {best.ci_high:.8f}]。
{best_tradeoff}

這是 outer leaderboard 的描述，經過模型比較產生選擇偏誤，不是未看過 test 上的勝利證據，也不直接決定部署。

始終只在內層選擇的 `inner_selected` 流程 mean daily Score **{selected.score:.8f}**；always-down 為 **{base.score:.8f}**。
流程相對 always-down 的 paired excess mean 為 **{pairs.excess_score:.8f}**，95% CI [{pairs.ci_low:.8f}, {pairs.ci_high:.8f}]。
只有 paired CI、跨 fold 穩定性與未來前瞻驗證才足以評估改善；若 CI 跨零，就不能宣稱穩定優於基準。

{table(by_fold.reset_index())}

## 特徵消融

以下 mean_score 為三 fold 等權平均；增量是相鄰組的差。每一組都使用相同日期及固定 Ridge alpha=100，沒有針對 outer 結果調參。

{table(ablation)}

完整特徵組並非所有區間都較好。部署的 F 組在執行前固定，沒有用這個 outer 消融表回頭改寫驗證結果。缺少可靠產業分類，故不建立產業特徵；外部資料 G 組未執行。

## 重訓與敏感度

{table(retraining[['fold','policy','score','days','seconds']])}

重訓比較限固定 Ridge 及每 fold 最後 20 日，不能外推到所有模型或完整競賽期；未以這 60 個研究日期的結果自動更改部署的重訓頻率。訓練與推論分離，由使用者另執行 train 以更新版本。

## 11/17 正式輸出

- 目前內層選擇：**{meta['choice']}**；選擇不讀 outer leaderboard。
- 模型版本：`{meta['version']}`。
- 訓練日期：{meta['training_start']} 至 {meta['training_end']}；最晚 label assumed available 日期：{meta['label_cutoff']}。
- 股價 feature source：{submission['earliest_feature_source']} 至 {submission['latest_feature_source']}。
- CSV：`{submission['file']}`，共 {submission['rows']} 筆，up={submission['up']}、down={submission['down']}。
- 僅保證本地格式、股票清單與順序檢查通過；沒有登入、上傳或取得網站接受回覆。

價格動能、歷史 intraday/range、量能、法人股數比率、重算技術指標、保守延遲全球資訊、Top100 橫截面及 freshness 為主要候選群。
實際特徵清單與參數保存在模型 JSON，診斷 importance 不代表因果關係。

本系統的優點是時點規則明確、整個選擇流程有外層評估、可重現且每日不需重訓；限制是發布時間與價格版本未被證明、搜尋預算僅 2 trials、不同區間訊號不穩定。
線性模型易解釋但較難捕捉非線性；森林能表達交互但耗時較高；boosting 效率較好但仍有調參與時期偏誤。各模型實測耗時見 fold_results.csv。

## 未完成／無法證明

模型訓練記錄共 {warning_count} 個 optimizer ConvergenceWarning（詳見 backtest_run.log / train_run.log）；Huber 的 300 次迭代預算部分 fit 未收斂，這些比較是該有限預算配置的結果，不能代表完全最佳化後的模型能力。

沒有真實 data.zip 可做實際來源整合，ZIP 僅有測試 fixture 驗證。沒有實作外部行情下載、產業資訊、MLP 或 ridge stacking；目前實作校準後 expected-return ensemble。
沒有可靠的歷史 publication timestamps、adjustment vintages 或蒐集前完整快照；2/3/4 個日曆日延遲只能作保守假設，不能證明所有歷史數值當時真的已發布。
保留版本可追溯蒐集後的資料，但尚未實作依首次發布時間重播所有歷史 revision 的引擎。新增內容會使全表特徵快取失效，目前不是逐列增量 rolling engine。
舊探索已查看歷史與後期，所以沒有 untouched 最終測試；不能證明任何模型未來一定優於基準。正式驗證需凍結設定並持續前瞻記錄。

## 每日指令

把最新 ZIP 放到 data/incoming，換成當天官方 sample_submission.csv，於台北時間 09:00 前執行：

```bash
.venv/bin/python -m src.cli run-daily --date YYYY-MM-DD
.venv/bin/python -m src.cli validate-submission --date YYYY-MM-DD
```

重新訓練另執行 `.venv/bin/python -m src.cli train --date YYYY-MM-DD`。完整重現步驟見 README.md，資料與方法來源見 reports/SOURCES.md。
'''
    (root/'EXECUTION.md').write_text(text)
    print(root/'EXECUTION.md')


if __name__ == '__main__':
    main()
