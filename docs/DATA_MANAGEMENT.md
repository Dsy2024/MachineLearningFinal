# 多版本資料與每日預測

資料入口固定為專案的 `data/`，即 `/Users/pro/Desktop/ML_Project/MachineLearningFinal/data`。ZIP、CSV、info.json、官方模板可以放在任意子目錄。舊資料不用搬動或刪除。既有 `fin_pred_data/data` 與根目錄模板也作為相容的首次匯入來源；以後不需要手動指定新檔案。

啟用目前的 Python 環境後，每日只需：

```bash
source .venv/bin/activate
python -m src.cli run-daily --date YYYY-MM-DD
```

新版 pipeline 需要一次相符的訓練模型；本次已實際建立。未來只有主動更新模型時才執行 `python -m src.cli train --date YYYY-MM-DD`。Daily inference 不會重新訓練，也不會自動換成 outer leaderboard 的最高模型。本次遷移初始化以 `configs/daily_freshness_bootstrap.json` 明列的 ElasticNet、Ridge、LightGBM 回歸候選，由原本 inner Score 政策選擇，並非聲稱比較了其他模型的新版 freshness 表現。預設 `train` 仍保留原 15 個模型候選；完整 registry 與其他研究流程維持。變更 freshness、availability、特徵或有效性程式後，舊模型會明確拒絕使用，必須重新訓練。

## 儲存與有效版本

`artifacts/version_store/` 使用 SQLite catalog 與 content-addressed objects：

- `objects/<sha256>`：完整 ZIP、原始 CSV／JSON、可用性 sidecar 原始內容。原始資料不覆寫、不刪除；同內容只儲存一次，但來源路徑另外保留。
- `catalog.sqlite`：內容版本、資料類型、股票、來源、首次讀取時間、規則版本及多個來源位置。版本紀錄與 bootstrap 禁止 UPDATE／DELETE。
- `parsed/<version>.pkl`：不可變的原始值、逐欄有效性、已確認有效值、宣告可用時間；另存雜湊，避免之後改規則而默默重解釋舊版本。
- `snapshots/<snapshot_id>.json`：指定時點包含的版本清單。
- `selected/<snapshot_id>/`：每檔股票每個資料日、每個欄位實際採用的版本，以及匯入稽核。

同一股票／交易日／欄位，後來已確認有效的值可更新舊值；missing、invalid、ambiguous 均不覆蓋舊的已確認有效值。衝突的有效觀測仍完整保留，查詢指定 snapshot 時只選當時已讀取、且已宣告可用的版本。不同交易日不在 raw data 層合併值。不一致的新 OHLC 組合不能覆蓋舊的有效行情；其他獨立欄位仍可更新，逐值查詢另列 selection_status。

同一 ZIP 名稱被手動覆寫後，已讀取過的完整舊 ZIP 與成員內容仍在 object store。若第一次讀取之前就已被覆寫，無法還原，系統不會宣稱有那份版本。尚未識別的其他格式不會被刪除；目前 adapter 支援 ZIP、CSV、JSON，不能推測任意格式的欄位語意。

CSV 辨識支援數字股票檔名及 `2330_update.csv` 等數字前綴、含 stock_id 的 panel CSV、global_data／指數欄位、Top50/Top100 info JSON，以及 `id,YYYY-MM-DD` 的官方 50 列模板。模板從可用版本中依指定日期選取，完全保留其股票順序。缺少當日模板、Top100 資料或必要欄位會報錯。

## -1 與更新狀態

不做全域 replace(-1, NaN)。已知正價格、非負成交數、RSI 0–100、二元 y 有各自的 domain rules。MACD、法人淨流量、未知 signed 欄位中的 -1 預設為 ambiguous；非 -1 的合法負數保留。原始 -1 永久保留在 object／validity snapshots，ambiguous 只代表不可當成已確認的模型觀測。

如來源提供可信的欄位狀態，可使用 CSV 的 `欄位名__status`、`欄位名__available_at`，或同名 sidecar。例如 `2330.csv.availability.json`：

```json
{
  "observations": [
    {"date": "2026-11-16", "column": "MACD", "status": "valid", "available_at": "2026-11-17T06:00:00+08:00"},
    {"date": "2026-11-17", "column": "RSI", "status": "missing"}
  ]
}
```

允許的 status 為 valid、missing、ambiguous、invalid；時間必須含時區。明確 valid 的 MACD=-1 可以使用；價格=-1 即使被標 valid 也不會越過 domain 檢查。可在 `version_store.field_rules` 依欄位設定 `negative_one`（valid/missing/ambiguous）、min、max。只有有來源依據才應宣告 signed -1 為 valid。新規則另建版本，舊快照不重分類。

逐值查詢（含原始值、有效性、檔案、版本、首次讀取、宣告及實際可用時間）：

```bash
python -m src.cli value-history --stock 2330 --date 2026-11-16 --field RSI
```

## 時間邊界與回放

首次實際讀取是可用時間的下限。檔案 mtime 只在第一批來源排序時作未驗證的提示，不能讓資料提前可用；同批歷史修訂的真實下載順序無法保證，audit 明列此限制。提供的 available_at 只能讓值更晚使用，不能把 first_seen 往前移。

預設輸入快照在掃描完成後固定；因此同一次命令就會使用剛讀到的新版本。每個檔案記錄實際讀取時間，09:00 後才讀到的版本不能進入截止前快照。09:00 後執行一般 run-daily、或處理過程跨過 09:00，會停止輸出。

若想保存 00:05、06:00、08:30 的實際版本，可在那些時間執行不需指定檔名的 `python -m src.cli ingest-data`。只在 08:45 首次掃描，不能聲稱知道 06:00 當時的狀態，也無法救回首次掃描前被覆寫的內容。系統不會在未啟動命令時背景監看資料夾。

指定已有快照可以重播；重播不是宣稱在當時已提交：

```bash
python -m src.cli run-daily --date YYYY-MM-DD --snapshot SNAPSHOT_ID
```

同一模型、同一輸入 snapshot、同一 pipeline 規則可重現相同 CSV。第一份成功且在截止前的每日輸入也會另外固定；後續訓練重播該日 feature 時使用這個輸入時點，避免以當天稍晚的新下載值改寫先前實際預測用的 feature。當天再次正常執行仍可使用當時更新的資訊，所有預測各自保存。

## Feature 回退與年齡

原始 y、realized_return、當日實際 Open/Close 不跨日期填補。歷史價格衍生 feature 與原始當日 outcome 分開，保留來源日。每個 feature 獨立挑最近合法來源，沒有 backward fill；不再以一個區塊中任意欄位的新鮮度代表整組資料。

例如 `technical__RSI_latest_valid=42`、`technical__RSI_age_trading_days=1`、`technical__RSI_is_stale=1`、`technical__RSI_is_missing_today=1`；原始 11/17 RSI 仍是 missing。超齡時 latest_valid 為 NaN，保留 age／expired，交給訓練時 fit 的 median imputer 處理。另有重算的 `technical__rsi`，兩者不混為同一個原始欄位。

預設最大年齡：

| 群組 | 最大交易日 | 最大日曆日 |
|---|---:|---:|
| price | 5 | 10 |
| volume | 3 | 7 |
| institutional | 5 | 14 |
| technical | 3 | 7 |
| global | 3 | 7 |

`max_age_overrides` 可依 feature 名稱／pattern 設不同交易日上限，例如 TX_OI 預設 2 日。兩個上限任一超過即停用。Rolling 視窗使用已觀測市場日期；全市場都沒有有效行情的佔位列仍保留在 raw store，但不冒充已確認交易日。個股在真實市場日期的缺值仍是 NaN。交易日來自已觀測台灣行情日期；超出最後已觀測日期時，以工作日作保守估計並記錄 `calendar_is_estimated`，並非宣稱有獨立交易所日曆。日曆日上限防止資料整段停更時無限延用。

有快照後，只用當時已讀取的版本，台股價格與重算的收盤衍生特徵至少落後一個資料日，不使用當日 outcome；已在截止前取得的美股 ^GSPC／^IXIC／^VIX 可採當日 provider date，其可用時間仍受 first_seen／available_at 約束；台股指數、亞洲收盤、TX_OI 與未知來源預設仍至少落後一日，不把未發生的本地收盤當成已知。來源定義經確認後，可用 observed_same_day_global_fields 明確設定允許清單，變更需重訓。首次蒐集以前，使用永久固定的 bootstrap 加原本 2/3/4 日延遲；無法證明當時真的發布、也無法還原 corporate-action vintage。歷史回測會明列這是 retrospective assumption-based research。

Imputation、Scaling、OneHot 均在每次訓練 fit，推論只 transform；每個新訓練版本另外保存 source ZIP、設定與 lock 雜湊，沒有以 validation/test 的統計補值或挑選特徵。候選欄位由規則定義，已訓練模型使用固定 features 清單，新出現的資料欄位不會自動改動舊模型。

## 每日輸出與品質檢查

輸出禁止寫回原始 data/ 樹或覆蓋已匯入來源。輸出仍在 submissions/，並在 `artifacts/predictions/<date>/<run_id>/` 保存：

- 官方格式 CSV、signals、模型版本及模型 SHA256。
- features.csv：實際模型輸入與每 feature 來源日期。
- feature_freshness.csv：每股票／feature 的值、交易日 age、stale、missing_today、expired、來源日與 calendar_estimated。
- metadata.json：input snapshot、as_of、各原始資料版本、選值 provenance、模板版本、新鮮度摘要與警告。

終端顯示 latest、historical、expired、missing 的 feature 清單及完整 CSV 路徑。latest 指當日有效觀測；昨日最新已知值仍會標成 historical/stale，而非假裝是今日資料。

缺少任一必要 Top50 價格 feature、價格過期、有效性不可靠而沒有可接受的回退、原始 feature 缺值比例超過設定、模型／pipeline 規則不相容、非有限預測或官方模板不正確時，會拒絕輸出。缺值比例只計實際值欄位，不讓已知的 missingness metadata 稀釋缺值比例。少量可接受缺值仍由該模型訓練時建立的 imputer 處理；ambiguous 狀態會警告並保留稽核，不擅自推定有效。

## A／B／C 實驗

```bash
python -m src.cli freshness-study
```

A 不跨缺值日期回退；B 有限期回退；C 回退加 age／missingness／expiration。使用同一不可變輸入、原三個 Walk-Forward folds、相同 inner Score 搜尋與訓練窗口；控制模型為 Ridge、ElasticNet、LightGBM Regressor。模型與原研究流程均沿用。C 為本次事先固定的運作規則，用於可稽核 freshness；不因 outer 結果回頭換政策。不能預設 Forward Fill 必然提高分數。

實際結果見 reports/freshness_study/REPORT.md、model_comparison.csv、fold_results.csv、paired_policy_differences.csv、daily_scores.csv 與 comparison.png。原本 Score study 與已凍結的前瞻模型／預測保持原 artifact，不把本次 pipeline 升級冒充原凍結協定的同一版本；舊模型受 code hash guard 保護。
