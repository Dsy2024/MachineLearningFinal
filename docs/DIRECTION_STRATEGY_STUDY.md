# Official Score 與 All-Down 雙目標研究

本輪 experiment ID：`20261118T030233540312Z`。已實際完成67個預先定義的決策策略／固定參數 controls，沿用相同906-feature panel、三個年度 walk-forward folds、504日期訓練窗、原60日期 inner window、Top100訓練／Top50評分、683個完整評分日期。

**Condition A=0，Condition B=0；保留 champion，不 promotion。** 正式 `artifacts/models/current.json` 仍指向原 ElasticNet `20261117T030517766789`，模型 SHA256 `60a4dc44e17de06f737cc498044e67d333391906f10928c6f4f714113299355b`。本輪沒有改任何既有模型、config、backtest output 或 submission。Original 與 expanded ElasticNet fitted artifacts 另有備份，3,080個既有檔案的 SHA256 保持不變。

## 結果與取捨

以下為去除相同點後的 Pareto frontier，未將 outer 結果回頭用於調參。

| 策略 | Official score | Accuracy | All-Down 天數／比例 |
| --- | --- | --- | --- |
| Expanded EN，threshold=0 | 0.00080615 | 55.22% | 548／80.23% |
| Original EN，threshold=0 | 0.00074535 | 54.52% | 385／56.37% |
| EN＋XGB，inner jointA 選擇 | 0.00069381 | 52.97% | 321／47.00% |
| 市場＋個股殘差回歸 | 0.00068963 | 52.63% | 54／7.91% |
| 全 catalog 的 inner joint selector | 0.00061928 | 52.25% | 38／5.56% |
| EN demeaning，inner 選參數 | 0.00036096 | 49.83% | 2／0.29% |

所有策略都未同時提高 score 且將 all-Down 降至385天以下。市場＋殘差是最有後續研究價值的取捨候選，但**不建議現在替換**：比原模型少331個 all-Down，score仍較低約0.00005572，paired 95% CI約 `[-0.000443, 0.000276]`。不能將 CI 跨0誤解為證明兩者等效或新模型較好。

| 模型 | 2024 score | 2025 score | 2026 score |
| --- | --- | --- | --- |
| Original EN | 0.00078695 | 0.00073491 | 0.00070903 |
| Expanded EN | 0.00089975 | 0.00073491 | 0.00077766 |
| 市場＋殘差回歸 | 0.000487 | 0.000722 | 0.000887 |

上表年度值部分四捨五入；精確值以 yearly.csv 為準。殘差模型2026改善，但2024退步，不能挑掉不好的年份。EN＋XGB jointA 在2025／2026其實 fallback 原模型；ordinary／weighted Logistic 的 calibrated jointA 三個fold皆 fallback，不是新模型達到了原 score。

單純選更低 threshold 並未成功。Original EN 的 inner-selected threshold分別為 `-.002／-.0005／-.001`，all-Down降至80天，但score只有0.00021548。新增10,490筆 Up 的實際平均報酬約 `-0.000862`，使平均score下降約0.000530。這是 prediction 完成後的診斷，沒有拿來回調 threshold。

## 已執行的方法

- 兩個EN references 的threshold=0、四個事前固定非零threshold、inner-selected threshold、依合法 lagged market state 分別選threshold。
- Demeaning、market-anchored same-day ranking、cross-sectional zscore、合法 lagged relative strength。平均rank處理同分，constant signal不任意拆股票，不使用 top-k 配額。
- EN＋LightGBM／XGBoost／Logistic／weighted Logistic；兩個EN版本皆測。Weights在 `[0,.25,.5,.75,1]` 選，允許純單模型，不能把weight endpoint宣稱成混合有效。
- Return regression、direction classification、return-magnitude-weighted classification。Weighted Logistic 的權重為 `abs(training return)/mean(abs(training return))`，僅用合法訓練列。
- Market Ridge＋stock-specific residual Ridge。Market target是可用training Top100的當日平均報酬，預測時用模型預估market return及其方向，不讀真實test-day market return。
- 每族score-only和inner jointA版本，以及跨catalog的inner jointA／jointB selectors。找不到inner可行解就回到原EN；不強迫每天有Up。

Base hyperparameters仍使用完整inner score。Calibration只fit較早半段inner日期，threshold／weight／rule選較晚半段。由於base hyperparameter已看過完整inner，後半段不是新的獨立inner test；所有outer labels均未參與selection。完整outer predictions產生後，才用使用者給定的score／all-Down門檻做A/B報告篩選。

## 檔案位置

`reports/direction_strategy/20261118T030233540312Z/`：

- `REPORT.md`：全部67策略、完整評估指標、年度表、timing與方法限制。
- `CONCLUSIONS.md`：最有潛力候選、取捨、fallback及為何threshold失敗。
- `comparison.csv`、`yearly.csv`、`daily_scores.csv`：完整指標與相同日期比較。
- `condition_A.csv`／`condition_B.csv`：皆為只有header的空結果，表示無達標方法。
- `pareto.csv`、`pareto.png`、`pareto.svg`：frontier資料與可分享圖；`pareto_unique.png/svg` 將相同prediction點的label統一為真正reference，方便單獨分享。
- `oof_predictions.csv`：每股的transformed score、threshold、final direction。
- `decisions.csv`／`selection.json`：每fold規則、weights、thresholds、inner scores、fallback。
- `decision_changes.csv`：相對champion的方向切換與score contribution分析。
- `distinct_prediction_groups.csv`：辨認不同名稱但相同predictions，避免重複計數。
- `base_fits.json`、`leakage_audit.json`、`verification.json`：模型參數、訓練與label cutoff、保護檢查。
- `new_files_manifest.json`：本輪source與生成檔清單／SHA256。

`artifacts/direction_strategy/20261118T030233540312Z/`：

- `references/`：保留原champion及expanded實驗的所有fitted final artifacts。
- `fold_*/`：新增的XGB、ordinary／weighted Logistic、market/residual fitted models，ordered schema與preprocessor，以及合法inner／outer raw signal caches。EN／LGB outer OOF重用舊快照，不假裝已重新產生不存在的fold模型。
- `protocol.json`／`runtime_source.py`：看新outer結果前固定的候選與實際執行程式。
- `environment.json`／`data_reference.json`：版本及只讀panel SHA。
- `protected.json`：實驗開始前既有檔案雜湊。
- `dependencies/`：獨立安裝的xgboost-cpu 3.4.1；沒有變更production環境或uv.lock。

Artifacts與reports遵循原.gitignore，git pull不會自動取得。重跑需另取得已凍結的research panel、兩個reference模型／prediction caches；一般隊友只要重播正式champion，繼續使用README的final-model ZIP分享流程，不需要整套研究資料。

## 重現指令

在專案根目錄執行，使用全新ID；舊ID拒絕覆寫。

```bash
.venv/bin/python scripts/direction_strategy_study.py --experiment my_direction_run --initialize
uv pip install --target artifacts/direction_strategy/my_direction_run/dependencies --no-deps xgboost-cpu==3.4.1
.venv/bin/python scripts/direction_strategy_study.py --experiment my_direction_run
.venv/bin/python scripts/report_direction_strategy.py --experiment my_direction_run
.venv/bin/python scripts/report_direction_strategy.py --experiment my_direction_run --explain-only
.venv/bin/python scripts/report_direction_strategy.py --experiment my_direction_run --plot-only
```

原本model/preprocessing code、資料與套件版本必須一致。既有LGB／EN OOF可重用；新增models仍重新fit，cache來源與targets必須對齊。報告的known training/inference秒數包含部分historical cached timing，LGB僅有舊流程總時間，無法拆開；不能把部分秒數當作公平硬體benchmark。詳細限制已列於comparison.csv與REPORT.md。

```bash
.venv/bin/python -m pytest -q tests/test_direction_strategy.py tests/test_champion_challenger.py tests/test_team_artifacts.py tests/test_prediction_diagnostics.py tests/test_pit.py tests/test_versions.py tests/test_score_study.py
```

本輪新增source檔案：本文件、`scripts/direction_strategy_study.py`、`scripts/report_direction_strategy.py`、`tests/test_direction_strategy.py`；沒有修改既有production source。

## 後續評估

保留champion。若繼續研究，先固定本輪market/residual方法與inner選擇規則，在真正未觀察日期進行prospective comparison；本輪沒有啟動每日prospective工作，也未產生正式submission。不能用2026單年或outer最佳固定threshold直接部署。

**既有683天已被多次研究，任何新的改善仍需prospective evaluation確認。** Bootstrap CI未修正多模型比較；歷史feature availability沿用保守delay假設，缺少原publication／revision snapshots，不能宣稱已驗證真正歷史PIT。
