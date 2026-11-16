# NTU ML Phase 2 股票方向預測系統

本專案以官方 `mean((2*prediction-1)*intraday_return)` 為模型比較目標，入口是 `python -m src.cli`。原有探索程式與舊結果已移除，保留資料集、官方規則與模板，以及目前的系統、模型和報告。歷史資料曾被探索使用，仍不能視為完全未看過的最終測試資料。

## 安裝與操作

需要 Python 3.13 與 uv。在專案根目錄執行：

```bash
uv sync --frozen
.venv/bin/python -m src.cli inspect-data
.venv/bin/python -m src.cli build-features
.venv/bin/python -m pytest -q
.venv/bin/python -m src.cli backtest
.venv/bin/python -m src.cli research
.venv/bin/python -m src.cli train --date 2026-11-17
.venv/bin/python -m src.cli run-daily --date 2026-11-17
.venv/bin/python -m src.cli validate-submission --date 2026-11-17
.venv/bin/python -m src.cli monitor --date 2026-11-17
```

完整設定在 `configs/default.json`。自訂設定放在 `--config`，必須放在子命令前，例如：

```bash
.venv/bin/python -m src.cli --config configs/default.json backtest
```

每日將最新 `data.zip` 放入 `data/incoming/`，將**當天官方**模板放在 `sample_submission.csv`，執行：

```bash
.venv/bin/python -m src.cli run-daily --date YYYY-MM-DD
.venv/bin/python -m src.cli validate-submission --date YYYY-MM-DD
```

輸出 `submissions/submission_YYYY-MM-DD.csv`。每日推論不會重新訓練，無模型時會清楚失敗；另用 `train --date YYYY-MM-DD` 建立／更新模型。請於 Asia/Taipei 09:00 前執行並自行上傳。系統不登入競賽網站。日期不符的舊模板會失敗，絕不自行改模板日期或猜測欄位。

## 真實資料與格式

已掃描資料來源：

- `fin_pred_data/data/market/*.csv`：100 支股票，2020/01/02–2026/08/31。
- `data/data/market/*.csv`：100 支股票，2026/09/01–2026/11/16。
- 兩個來源的 `global/global_data.csv`。
- `fin_pred_data/data/info.json`：Top50 與 Top100。
- `final.pdf`：離線官方規則，解析到 `reports/official_rules.txt`。
- `sample_submission.csv`：已檢查的明確格式為 `id,YYYY-MM-DD`，50 筆。程式實作這個格式的 adapter，其他 schema 必須修改 adapter，不會猜測。

尚無真實 ZIP；ZIP 功能用 pytest 測試檔驗證，沒有把測試資料當成實驗證據。ZIP 支援巢狀 `market/數字.csv` 或數字檔名、`global_data.csv`，檢查路徑穿越、重複目的檔、schema 與大小。首次匯入的原始 CSV 及時間存入 `artifacts/imports/<sha256>/`。重複匯入冪等。歷史及目錄原始檔另外存到 `artifacts/raw_objects/`。

同來源重複日期立即報錯；跨來源同日以設定的來源順序及 ZIP 首次匯入順序取最新整列，包含缺值，並記錄衝突，不會從舊版本偷偷補值。這是目前資料版本的研究合併，不能重建蒐集前的發布版本。缺必要個股／info／模板會失敗，全球資料缺少時可運作 price baseline。

## 資料時點契約與限制

所有目標日期表示台北時間當日 09:00。沒有可靠歷史發布時間，因此預設 **Conservative Backtesting Mode** 使用下列公開設定的假設：

| 特徵區塊 | 來源日期後可用延遲 | 規則 |
|---|---:|---|
| 股價、成交量 | 2 個日曆日 | as-of 向後找來源；當天 OHLC 不會進入當天特徵 |
| 重算技術指標 | 2 個日曆日 | 只用有效歷史 adjusted bars 重算 |
| 法人／持股比率 | 4 個日曆日 | 股數流量除股數成交量，無單位資訊的欄位不強行換算 |
| 老師全球資料 | 3 個日曆日 | 不相信同日期就已發布；美台休市採各欄位有效觀測 as-of |
| 標籤 | 4 個日曆日 | 還需官方 y 為 0/1 且開收盤有效，否則不可訓練 |

這些延遲是保守**假設**，不是已驗證的發布證據。即使延遲數日，仍無法排除之後訂正、回填或 adjusted-price corporate-action 回溯修訂。資料來源沒有 publication timestamps、歷史快照或 adjustment factors；不能宣稱已證明完全不存在所有形式的洩漏。稽核、模型及每日 metadata 都明列警告。新收集資料的原始版本與特徵快照會保留，但目前尚未實作完整依首次發布時間重播每一個歷史版本的引擎。

`^IXIC/^GSPC` 在平台已代表前美股交易日，也仍以平台來源日期加 3 日，刻意不假裝知道原交易所 session 或實際發布時點。其代價是可能少用最新合法訊息。未引入任何需連網抓取的外部資料，外部資料不會阻擋 baseline。

合法負數（法人買賣超、MACD、TX_OI）保留，包括 -1。正價格 <=0、負成交量、非法 y 與不一致 OHLC 視為無效。整列未知行情不會讓 signed placeholders 看似更新。單一 signed -1 在無發布狀態時仍具歧義，報告明列限制。沒有全部 -1 直接轉 NaN，也沒有人工填標籤。

每個區塊記錄來源日期、age、stale、missing fraction；超過 14 個日曆日特徵停用。每日 Top50 的合法價格來源過舊會停止輸出。不同股票缺日不需填假行情，target feature row 與 realized label 分開建立。

整體資料和特徵以內容與程式雜湊快取；相同檔案重跑會重用結果。新版本會使相關全表快取失效並正確重算，目前不是逐列增量 rolling engine。第一次 features 約數十秒，日常重跑直接讀快取。避免手動編輯 joblib/pickle，僅載入本系統建立的可信 artifacts。

## 模型與特徵

15 種實作：regularized Logistic、return-weighted Logistic、RF/ExtraTrees 分類、XGBoost/LightGBM/CatBoost 分類、Ridge、ElasticNet、Huber、RF/ExtraTrees 回歸、XGBoost/LightGBM/CatBoost 回歸。所有 regression 以預測報酬 >0 輸出 1；分類以 probability >0.5 輸出 1。沒有因為舊實驗佳績而沿用 0.001 threshold。

特徵包括 1/2/3/5/10/20/40/60 有效行情觀測窗口的 momentum、mean、volatility、skew、kurtosis、drawdown、MA/min distance，歷史 intraday/gap/range/location；量能異常、成交值／筆數、法人累計比率、持股變化；重算 RSI/MACD/ATR/Bollinger/EMA；全球 level/return/vol/trend/zscore；Top100 legal cross-section rank/breadth/dispersion/relative strength/beta/correlation；有限交互項及 freshness。跨股票統計以**已延遲的合法特徵**計算。beta 是對 legal observed signals 的 trailing 60 目標日期估計，並非原始同日無延遲 market beta。

每次 fit 的 median imputer、missing indicators、scale、stock encoder 都只在當時訓練資料 fit。隨機種子固定為 42，預設原生執行緒限制 8（研究消融這次執行為 2，見其 manifest）。無 random train/test split；樹模型不使用 random early-stopping validation。

## 驗證與研究輸出

預先設定外層：2024、2025、2026/01/01–11/16；每一 fold 用之前 504 個有標籤交易日訓練，最新 60 天作內層調參，標籤另經 4 日延遲檢查。Optuna 預設每模型 2 trials，是有限計算預算，不代表完整搜尋。所有模型使用相同 fold 與 Top50 完整真實報酬日期。官方 daily score 等權 50 檔，cumulative 是跨日 score 相加。缺任何一檔時不把 49 檔平均冒充官方分數。

內層預測分前後半段：前半段將分類 probability 換成 expected-return 單位，後半段比較單模型、always-up/down 與等權 expected-return ensemble。集成還需在該後半段內的前、後兩個時間區塊都優於最佳單一候選，否則使用單一模型或常數基準。回歸本來就在報酬單位；magnitude-weighted 分類以中心化後的報酬尺度校準。每個 outer fold 的 `inner_selected` 只依內層挑選。部署也重新用截止日前的內層挑選，絕不讀 outer leaderboard。生產特徵組 F 在執行前固定；A–F 消融作研究比較，不根據 outer 成績回頭更改宣稱的驗證設定。這是 bounded nested selection；同一內層同時搜尋參數與模型仍有選擇偏誤，所以外層績效才是選擇流程的評估。

先前探索已讀過歷史與 2026/09 以後資料，因此本次無法製造新的「完全未看過」最終測試期。`holdout_start` 僅標示先前已探索的後期，不能宣稱其 untouched。未來收集後應凍結本版設定再做前瞻驗證。絕不透過挑選 outer 最佳模型回頭改善宣稱的 test 分數。

`reports/backtest/` 包含：

- 15 模型、集成、inner-selected 與 always up/down 比較。
- `fold_results.csv`：每 fold 所有結果、內層分數、參數、訓練截止與耗時。
- `oof_predictions.csv`、每 fold `inner_predictions_*.csv`、`search_trials.json`、`inner_selection.json`。
- `daily_scores.csv`、monthly、stock、prior-market-regime 分析。
- 五個交易日 moving-block bootstrap 95% CI 與相對 always-down 的 paired CI。
- daily 20 日均分圖與 cumulative score 圖、REPORT.md。

`reports/research/` 包含：

- A–F feature ablation，固定 Ridge alpha=100，三個相同 outer folds。
- fixed/weekly/daily rolling、daily expanding retraining；固定 Ridge，三 folds 各最後 20 個完整日期比較，不能外推到所有模型或全期間。
- 固定 Ridge alpha 敏感度 1/100/10000，training quantile PSI 與缺值漂移。
- 預先指定 LightGBM 回歸的 native importance、按交易日區塊 permutation importance、native TreeSHAP（500 筆）的 CSV 與圖。這些是固定診斷模型，不冒充事後最佳模型的解釋。
- 外部資料 G 組未執行：沒有已驗證發布規則與來源，不能虛構改善。

`artifacts/models/` 保存每個版本的模型、features、參數、inner predictions、訓練 cutoff、設定、套件 lock 雜湊、原始資料 fingerprint、Git commit（若有）。`current.json` 只在完整保存後更新。每日快照在 `artifacts/predictions/<date>/<run_id>/`，包含模板輸出、feature values、每區塊來源日期、signals 和 metadata。模型不能用於早於其訓練截止的日期；修改 features/cleaning code 或 availability 後必須 retrain。

測試中的合成資料僅用於不變性驗證，包含日期／跨市場／週末／缺值／lag／未來值及 label mutation／過期／Top50 順序／CSV schema／ZIP 重複及 traversal／官方 score／seed 等。真實每日重跑的輸出一致性另記於執行報告。

## 資料來源與方法參考

資料來源為工作目錄內老師提供的 final.pdf、info.json、個股 CSV、global_data.csv 與官方 sample_submission。未使用外部行情。方法實作參考：

- [scikit-learn chronological splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
- [Optuna](https://optuna.readthedocs.io/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [LightGBM](https://lightgbm.readthedocs.io/)
- [CatBoost](https://catboost.ai/docs/)

實際測試、執行範圍與結果請見 `reports/EXECUTION.md`，不要將尚未執行的選項當成已驗證實驗。
