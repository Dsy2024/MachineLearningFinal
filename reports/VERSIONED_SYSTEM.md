# 多版本資料與每日預測：實際交付

完成 61 項自動化測試，失敗 0。真實資料合併 100 支股票、305 個內容／規則版本、407 個來源位置。原始來源路徑皆仍存在，原始 object 雜湊皆已核對；沒有自動刪除來源。實際工作目錄 ZIP 數為 0；ZIP 同名覆蓋、去重、原版保存與規則改版用 pytest fixture 驗證，沒有把 fixture 當市場資料。

## 每日指令

```bash
source .venv/bin/activate
python -m src.cli run-daily --date YYYY-MM-DD
```

遞迴掃描 data/，不需指定檔案。舊的資料路徑也保留作 bootstrap 相容來源。Daily 不重新訓練；本次已為新 pipeline 建立相符模型，遷移初始化的三候選設定明列於 configs/daily_freshness_bootstrap.json，經 inner-only 政策選出 elastic。預設 train 的 15 個既有候選、完整 registry 與其他實驗命令保留，沒有宣稱對所有模型完成新版 A/B/C 比較。

## 真實每日執行與重播

- 預測日：2026-11-17，Top50 共 50 筆，up=0、down=50；格式與官方股票順序檢查通過。
- 輸入截止：2026-11-17 03:08:15.730139+08:00（台北），實際輸出在 09:00 前；沒有上傳競賽網站。
- 模型版本：20261117T030517766789；訓練截至 2026-11-13，標籤 availability cutoff=2026-11-17。
- 最新台股價格來源：2026-11-16。沒有把當日實際 Open/Close、y 或 Return 跨日期補值。
- 2330 的 RSI latest_valid=38.8041180993、age_trading_days=1、is_stale=1、is_missing_today=1，來源日為 2026-11-16 00:00:00。這是最近已知 RSI feature，不是改寫今日原始 RSI。
- 新鮮度摘要：{"historical": 8700}；完整逐股票／feature 清單在 /Users/pro/Desktop/ML_Project/MachineLearningFinal/artifacts/predictions/2026-11-17/20261117T030836861543/feature_freshness.csv。
- 用同一模型與 input snapshot 重播，CSV SHA256 完全相同：`0cbe39740d7bc921663e3e201c46911cec42dd8ec94c9058af59250f0fec680b`。
- 模型程式碼／設定／lock ZIP 已保存並核對雜湊。完整原始 metadata、feature values、來源日期與版本均在 prediction snapshot。

## A/B/C 全部三個 folds

同一固定 raw snapshot、同一原 Validation 683 個交易日／34,150 筆目標樣本。3 個預先指定控制模型 × 3 政策 × 3 folds = 27 個模型／fold、54 次內層調參；沒有只報最好 fold。Score 是官方原始報酬單位。

| 模型 | A 不回退 | B 有限回退 | C 回退＋Age／Missingness |
|---|---:|---:|---:|
| ridge | 0.00062589 | 0.00056417 | 0.00065568 |
| elastic | 0.00067966 | 0.00075334 | 0.00074535 |
| lgb_regressor | 0.00058181 | 0.00052914 | 0.00060505 |

效果依模型不同；不能宣稱 Forward Fill 必然改善。C 是本次事先指定的可稽核運作政策，沒有依 outer 最高分回頭換政策；完整配對 CI、Accuracy、日標準差、正分日比例、逐 fold 與每日分數／累積圖在 freshness_study/。回測已獨立重算，核對所有政策相同日期、相同目標報酬，以及最終歷史 C 特徵與實驗完全一致。

全市場沒有有效行情的佔位日期不作已確認交易日塞進 rolling 視窗；原始列仍留在 object store。個股真實市場日期的缺值仍為 NaN。修正前的實驗另存 reports/freshness_study_before_calendar_fix_*，未覆寫原始證據。

## 明確限制

首次匯入前已被覆寫的版本不能還原。沒有當時下載快照的歷史，使用永久固定 bootstrap 與 2/3/4 日保守延遲，不宣稱知道歷史發布狀態或 corporate-action vintage。開始蒐集後，用 first_seen 與欄位 available_at 的較晚者限制輸入，原始檔案 mtime 不作歷史可用時間證據。不同欄位／群組有交易日與日曆日上限；超出已知市場日曆採保守工作日估計並標示。一般 run-daily 過 09:00 或處理跨過截止會拒絕輸出；指定舊 snapshot 的重播不代表當時提交。

signed -1 無法確定時是 ambiguous，原始值與狀態保留，不冒充有效觀測；若沒有可接受的回退，進入訓練時 fit 的 imputer。必要價格缺失／過期、有效值欄位缺值比例超標、模型規則不相容或模板不正確會報錯。輸出不可寫回原始 data/ 或覆蓋已匯入的原始來源。

完整操作、欄位狀態 sidecar、逐值查詢、年齡設定與回放規則見 docs/DATA_MANAGEMENT.md。
