# 11/20 JointA 與 Soft Blend 比較

此入口為 opt-in paired research，不改 Production Original EN、Frozen JointA 的程式／recipe／seal，也不改既有 Soft Blend。新的 operational wrapper 固定沿用兩個已凍結的策略，使用同一 training matrix 與 inference snapshot，原有906個required features依原順序取用；多出的numeric candidate不加入模型。這解決舊inference-only adapter因907 vs906枚舉差異而拒絕輸出的問題，沒有調整模型參數搜尋、threshold或決策規則。

兩者每次run都重新fit／inner selection；training cutoff取「預測日」與「實際輸入snapshot的台北日期」中較早者。例如11/19晚上預測11/20時，training cutoff是11/19，不把11/20才合法可用的labels提前納入；inference仍可使用當下已取得的最新合法資料。JointA可fallback original，Soft Blend可選lambda=0。這不是把歷史年度weight硬套到11/20。新增資料掃描在run開始時固定一次snapshot，之後訓練和預測共用，訓練期間新放入的檔案不會偷偷改寫此次輸入。

## 1. 準備資料與登記（11/19現在即可）

`sample_submission.csv`目前已是`id,2026-11-20`，使用它保存官方股票順序，不自行改成另一日的表頭。

將含11/19實際行情的新資料放進`data/releases/2026-11-19/`。資料夾可在登記後、run前補齊；run會遞迴掃描最新資料。如果尚未拿到11/19資料，仍只能使用更早的合法資料，務必檢查summary的price_source_dates，不能宣稱使用了11/19。

```bash
.venv/bin/python scripts/compare_daily_jointa_soft.py register --date 2026-11-20 --template sample_submission.csv
```

登記會保存模板副本及SHA、兩個策略config hash、906欄schema hash、新runner hash。只執行一次；已存在會拒絕覆寫。登記後改runner或已複製的模板會拒絕run，不會默默更新已登記設定。

## 2. 截止前執行，可提前至11/19晚上

現在允許11/19晚上預測11/20，實際執行與snapshot時間照實保存，不會偽裝成11/20才執行。也可選11/20台北時間07:30–08:00開始；最終commit必須早於11/20 09:00。提前執行不會自動納入之後才下載的資料，若需更新須用新的study ID，仍不得覆寫已保存結果。

```bash
.venv/bin/python scripts/compare_daily_jointa_soft.py run --date 2026-11-20
```

它會自行掃描資料，不需先改production config或執行production train。使用獨立data store、重新訓練JointA／Soft Blend、在同一50股同一snapshot預測，再額外對照固定production champion。兩個研究模型的inner fitting目前各跑一次，沒有宣稱共用同一組已訓練estimators；seed與合法training cutoff一致，完整metadata和model bundles分開保存。

成功輸出：

```text
artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-20/sealed/
  jointa_predictions.csv           # raw score、threshold、0/1
  jointa_submission.csv            # 官方50股schema
  soft_blend_predictions.csv
  soft_blend_submission.csv
  champion_predictions.csv
  champion_submission.csv
  direction_comparison.csv         # 逐股兩策略是否相同
  summary.json                    # Up/Down、fallback、weight、lambda、價格來源日
  jointa_model_metadata.json
  soft_blend_model_metadata.json
  features.csv
  freshness.csv
  input_snapshot.json
  COMMIT.json
```

程式不自動複製到`submissions/`，不自動上傳官方網站、不改`current.json`。三個submission檔可供人工選擇；檔名清楚區分模型，不要把champion_submission誤當JointA。

當下只能比較預測方向、distribution、inner score與fallback，**不能知道11/20誰的實際Score／Accuracy更好**。JointA和Soft Blend若同方向，當日實際成績自然相同；raw scores仍可能不同。

失敗run會保留STARTED及可能的private data，禁止覆寫。若需重試，先確認錯誤原因，再以新的`--study` ID重新register及run；必須仍在截止前完成，不修改原已登記或已seal輸出。跨09:00的run不得當作有效prospective結果，若最終rename跨截止會保存LATE標記。

## 3. 11/20收盤且官方ground truth下載後評分

將包含11/20完整adjusted OHLC的官方資料放進`data/releases/2026-11-20/`，確認其股票CSV實際在`market/`；若解壓路徑不同，修改下方`--market`為真正的market目錄。

```bash
.venv/bin/python scripts/compare_daily_jointa_soft.py evaluate --date 2026-11-20 --market data/releases/2026-11-20/market
```

只讀取已seal的prediction，不重新fit或predict；會驗證prediction、model／feature／registration雜湊，拒絕LATE或被修改的紀錄。未滿13:30或缺少任一股票當日合法OHLC會拒絕，不填0。資料是否為官方最終版仍由操作者確認，程式沒有登入官方網站驗證來源。

輸出到`reports/daily_comparison/jointa_soft_daily_v1/2026-11-20_<timestamp>/`：

- `REPORT.md`：三個模型的Official Score、Accuracy、正確筆數、Up/Down。
- `comparison.csv`：統一比較表。
- 各模型的`stock_comparison.csv`及`summary.json`：逐股ground truth、return、score contribution、來源SHA。

完整三模型摘要也會寫到該次評分目錄的`summary.json`，並更新 `artifacts/daily_comparison/jointa_soft_daily_v1/<日期>/summary.json` 作為最新分析檢視。`models.champion`含固定模型版本、Up／Down、raw score的min／mean／max／std，以及取得ground truth後的`accuracy`、`correct`、`official_score`；其他兩模型亦同。尚未評分時官方分數與accuracy為null，不以raw score冒充實際成績。`actual_down`是非Up數（含平盤），平盤另列`actual_flat`。原始sealed summary與COMMIT不變；更新過的分析summary先保存到`summary_history/`再原子更新。

Official Score以`mean((2*prediction-1)*(adj_close/adj_open-1))`計算；它是主要比較指標，Accuracy另外列出。單日勝出不代表長期最佳，不會自動promote。

注意原本的 `jointa_choice.inner_original_score`、非fallback時的 `jointa_choice.score` 與 `soft_blend_choice.score` 都是**歷史inner選模分數**，不是預測當日的實際分數。新摘要在 `models.<模型>.inner_validation_score` 明確標示它，另保留 `raw_score_mean`（平均預測報酬）與 `official_score`（當日實際成績）。固定champion沒有參與本次inner selection，且目前validation區間與其training period重疊，因此其inner score為null並附原因，不能以訓練內分數冒充可比validation。

## 測試與限制

新測試包括提前執行／09:00截止、實際snapshot日期限制training cutoff、模板不可覆寫、906欄對齊且缺required欄位拒絕、共同snapshot配對seal、model與submission輸出隔離，以及ground truth未到／prediction被改寫時拒絕評分。尚未真正執行11/20訓練或預測，不能宣稱已有11/20prospective成績。

舊研究整體guard包含當時的`sample_submission.csv` SHA；目前模板已由使用者換成11/20，這類舊guard會報模板不同。本入口仍核對兩個策略的runtime contracts，不修改或放寬舊manifest，也不要求把官方模板改回舊日期。
