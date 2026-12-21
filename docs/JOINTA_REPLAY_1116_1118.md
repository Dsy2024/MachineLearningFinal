# Frozen JointA：11/16–11/18事後重播

本次是retrospective replay，沒有新增任何有效prospective observation，也沒有改production／frozen recipe／shadow ledger。

結果位置：`reports/jointa_replay/20261118_replay_1116_1118_aligned_v2/`。

| 日期 | JointA Up／Down | Daily official score | Accuracy | 同日對照 |
| --- | --- | --- | --- | --- |
| 2026-11-16 | 0／50 | 0.04577154 | 96% | original EN當日cutoff refit，方向與分數相同 |
| 2026-11-17 | 0／50 | -0.00159309 | 60% | 固定champion，方向與分數相同 |
| 2026-11-18 | 14／36 | 尚無實際OHLC | 尚不能計算 | 固定champion，方向相同 |

11/16使用abs-weighted XGBoost、stock weight=1；雖啟用分類器，最後仍全Down。11/17與11/18沒有通過inner JointA條件，按原規則fallback original EN。11/18和11/17可用的train／inner rows完全一樣，因此以完整資料fingerprint驗證後重用相同fit；兩天inference features不同，預測也不同。

## 資料與比較限制

- 11/17使用真正保存的盤前inference features，可重現原champion全部raw signals及directions。
- 11/16與11/18沒有當時input snapshot，故用目前原始資料重建，所有stock與global source date嚴格早於target date；沒有聲稱恢復真實下載／發布時間或修訂vintage。
- 價格source dates依序為11/13、11/16、11/17；training_end依序為11/12、11/13、11/13。Training cutoff不限制inference只能用相同舊日期資料。
- 固定champion trained_for=11/17、label cutoff=11/17，不能假裝它11/16已可用；11/16對照是只用當時合法label的original recipe refit。
- 目前dataset最晚有11/17實際行情。11/18只產生預測，actual return、accuracy、score都保留空值，沒有補0或用上一日結果代替。
- 11/16的50支actual returns已核對與原official backtest targets一致。每日score與長期683日平均不同，不能以極端單日推論模型優勢。
- `available_days_summary.csv`各model的有效日期數不同，不能直接比較其均分；請看同日期的`paired_comparison.csv`。

## 輸出

報告目錄內：`COMPARISON.md`、`REPORT.md`、`paired_comparison.csv`、`daily_comparison.csv`、`stock_predictions.csv`、`jointa_predictions.csv`、`metadata.json`、`verification.json`。

每一天的完整model bundle、906欄features、freshness、raw components、actuals及逐股predictions在：

`artifacts/jointa_replay/20261118_replay_1116_1118_aligned_v2/<date>/`

其中`frozen_jointA_predictions.csv`是該日50支股票的JointA預測；其他文件含original refit control及合法日期的固定champion。

## 重現

```bash
.venv/bin/python scripts/replay_jointa_dates.py --replay NEW_REPLAY_ID
```

新ID自動建立保護清單，沿用frozen model recipe。若要重用本次完全相同的raw selection與已訓練模型以節省成本：

```bash
.venv/bin/python scripts/replay_jointa_dates.py --replay NEW_REPLAY_ID --reuse-replay 20261118_replay_1116_1118_aligned_v2
```

會驗證SHA、recipe、cutoff、training資料來源、row count及實際最大label date；不同日期只在train／inner／validation全資料fingerprint一致時共用fit。所有新輸出exclusive-create。

初次run `20261118T132626692896Z`的model及失敗紀錄保留。錯誤源於recent-only reconstruction多列一個數值型`cross__breadth`候選欄（907 vs frozen906）；所有906 required features皆完整。修正的重播只明確選frozen ordered schema，未新增任何model feature或更改weights／threshold。

這也暴露了原live shadow adapter的strict候選枚舉檢查可能拒絕此類資料；本次未修改frozen live source，應另以版本化相容性修正處理後再使用該live路徑。Production本身依既有bundle features推論，本輪未改。

```bash
.venv/bin/python -m pytest -q tests/test_jointa_replay.py tests/test_jointa_shadow.py tests/test_return_weighted.py tests/test_direction_strategy.py tests/test_champion_challenger.py tests/test_team_artifacts.py tests/test_prediction_diagnostics.py tests/test_pit.py tests/test_versions.py tests/test_score_study.py
```

本輪新增source：`scripts/replay_jointa_dates.py`、`tests/test_jointa_replay.py`與本文件。完整新增檔案／SHA及保護檢查見report目錄的`new_files_manifest.json`與`production_validation.json`。
