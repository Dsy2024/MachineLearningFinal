# 每日操作順序：JointA 與 Soft Blend

以下以預測 **2026-11-20** 為例。之後每日替換預測日期及資料路徑；指令在專案根目錄執行。

1. **放入最新資料與官方模板。** 將含11/19行情的新資料放進 `data/releases/2026-11-19/`，並確認官方 `sample_submission.csv` 表頭為 `id,2026-11-20`。程式會遞迴掃描 `data/`；不需更改production config或先跑production train。

2. **登記本次比較，只執行一次。** 保存官方模板副本、模型策略設定及程式雜湊：

   ```bash
   .venv/bin/python scripts/compare_daily_jointa_soft.py register --date 2026-12-01 --template sample_submission.csv
   ```

3. **訓練並產生預測。** 可以在11/19晚上提前執行，也可在11/20早上執行；必須在 **11/20台北時間09:00前完成**：

   ```bash
   .venv/bin/python scripts/compare_daily_jointa_soft.py run --date 2026-12-01
   ```

   JointA與Soft Blend各自重新做inner selection，使用同一資料snapshot及906欄feature schema。提前執行時，training cutoff不會晚於實際snapshot的台北日期；只使用當時已合法可用的labels。固定champion也會以相同inference rows作對照，不更換正式模型。

4. **查看輸出，再自行決定提交哪份。** 結果位於：

   ```text
   artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-20/sealed/
   ```

   - `summary.json`：Up／Down、fallback、weight、lambda、training cutoff與價格來源日。
   - `direction_comparison.csv`：JointA與Soft Blend逐股方向差異。
   - `jointa_submission.csv`：JointA的官方格式預測。
   - `soft_blend_submission.csv`：Soft Blend的官方格式預測。
   - `champion_submission.csv`：固定Original ElasticNet champion的官方格式預測。

   程式不會自動上傳，也不會自動寫入 `submissions/`。確認使用哪份後，將其副本保存到 `submissions/`，以日期與實際模型命名，並更新下方每日紀錄。若JointA fallback或Soft Blend選lambda=0，註明實際使用Original EN；不要只寫外層策略名稱。

5. **收盤並取得官方ground truth後評分。** 將含11/20完整adjusted OHLC的資料放進 `data/releases/2026-11-20/`；確認股票CSV位於其中的 `market/`，再執行：

   ```bash
   .venv/bin/python scripts/compare_daily_jointa_soft.py evaluate --date 2026-11-30 --market data/releases/2026-11-30/market
   ```

   結果位於 `reports/daily_comparison/jointa_soft_daily_v1/2026-11-20_<timestamp>/REPORT.md`，列出JointA、Soft Blend與champion的Official Score、Accuracy及逐股ground truth。只讀已保存的預測，不重新產生方向。**預測當下無法知道實際誰比較好；評分以Official Score為主，單日勝出不代表長期最佳。**

   最新完整摘要另存 `artifacts/daily_comparison/jointa_soft_daily_v1/<日期>/summary.json`，包含 `actual_up`／`actual_down`／`actual_flat` 及 `models.champion`、`models.jointa`、`models.soft_blend`。每個模型包含Up／Down、raw score統計、`accuracy`與`official_score`；尚無ground truth時，後兩項為null。`actual_down`包含平盤，嚴格下跌數為 `actual_down - actual_flat`。`sealed/summary.json`是盤前不可變原始紀錄，評分不覆寫它。

已登記或開始的run不可覆寫。若需重試或更新輸入，用新的 `--study` ID分別執行register、run及evaluate，並仍在截止前完成；已登記後修改runner或模板也需要新ID。完整說明見 [11/20操作文件](docs/RUN_JOINTA_SOFT_2026-11-20.md)。

## 單獨執行弱正則化 ElasticNet（11/25選用）

模型名稱：`elastic_x0.05_l1_0.588793`；直接載入已訓練模型，不需要先跑JointA／Soft Blend，也不重新訓練。

準備最新資料及對應日期的官方 `sample_submission.csv` 後，於預測日台北時間09:00前完成，可提前至前一天執行：

```bash
.venv/bin/python scripts/predict_candidate.py \
  --candidate elastic_x0.05_l1_0.588793 \
  --date 2026-11-25 \
  --template sample_submission.csv \
  --output submissions/en_alpha005_2026-11-25.csv
```

這是11/25已執行的指令及檔案。**輸出已存在，不需要重跑；若截止前取得新資料需重跑，請改用新檔名，例如 `en_alpha005_2026-11-25_run02.csv`，不覆寫原紀錄。** 之後其他日期同時更換 `--date`、官方模板及輸出檔名。

輸出包括官方格式CSV、同檔名前綴的 `.scores.csv`（逐股raw score、threshold與方向）及 `.metadata.json`（模型版本、參數、資料snapshot、Up／Down與SHA）。此指令只更新指定輸出，不會改 `artifacts/models/current.json` 或自動上傳。

---

# 每日 Submission 模型紀錄

依使用者確認的每日使用情況記錄。日期為 Phase 2 預測／提交日期（Asia/Taipei）；本表不代表已核驗官方平台的上傳紀錄。

| 日期       | 使用模型                                                                  | 模型版本／策略版本                                                 |
| ---------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 2026-11-17 | 原版 ElasticNet                                                           | `20261117T030517766789`                                            |
| 2026-11-18 | 原版 ElasticNet                                                           | `20261117T030517766789`                                            |
| 2026-11-19 | Original ElasticNet（JointA fallback，當日 cutoff refit）                 | `expanded_blend_jointA_v1_20261118T_new_v2_20261118T141936400243Z` |
| 2026-11-20 | JointA（fallback至重新訓練的Original ElasticNet）                         | `jointa_2026-11-20_jointa_soft_daily_v1`                           |
| 2026-11-23 | 固定 Champion（Original ElasticNet，已確認使用）                          | `20261117T030517766789`                                            |
| 2026-11-24 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-11-25 | 弱正則化ElasticNet：`elastic_x0.05_l1_0.588793`（已改選；上傳狀態未核驗） | `20261118T030000Z_elastic_x0.05_l1_0.588793`                       |
| 2026-11-26 | Soft Blend（已改選；上傳狀態未核驗）                                      | `soft_blend_2026-11-26_jointa_soft_daily_v1`                       |
| 2026-11-27 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-11-30 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-01 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-02 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-03 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-04 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-07 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-08 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-09 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-10 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-11 | JointA（已選定；fallback至Original EN refit，上傳狀態未核驗）              | `jointa_2026-12-11_jointa_soft_daily_v1`                             |
| 2026-12-14 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-15 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-16 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-17 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-18 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |
| 2026-12-21 | 固定 Champion（Original ElasticNet，已選定；上傳狀態未核驗）              | `20261117T030517766789`                                            |

## 模型對照

- **原版 ElasticNet**：模型檔為 `artifacts/models/20261117T030517766789.joblib`。
- **Original ElasticNet（11/19）**：經 JointA 選模流程後觸發 `fallback=true`，最終輸出使用按當日 cutoff 重新訓練的 original ElasticNet，不是 expanded ElasticNet，也不是直接載入 11/17 的固定 champion。參數為 `alpha=0.001570297088405539`、`l1_ratio=0.5887926357773329`；`training_end=2026-11-13`、`training_cutoff=2026-11-19`。
- **11/19 外層策略與版本追蹤**：凍結策略設定為 `artifacts/jointa_shadow/20261118T_new_v2/recipe.json`；表中 11/19 版本是包裝 original／expanded 模型及選模結果的 JointA bundle 版本，名稱含 JointA 不代表實際啟用了 ensemble。當日選模紀錄見 `artifacts/jointa_shadow/20261118T_new_v2/models/2026-11-19/expanded_blend_jointA_v1_20261118T_new_v2_20261118T141936400243Z/metadata.json`。

## 11/19 重跑核對

載入上述當日保存模型，使用包含 `data/data5/` 的本機資料重建 11/19 輸入，與 `submissions/jointa_prediction_2026-11-19.csv` 按股票 ID 比對：**50/50 方向一致，13 Up／37 Down**。

當日 JointA 的 `fallback=true`，按既定規則使用當日 cutoff 重新訓練的原版 ElasticNet；不等同直接使用固定 champion artifact。此次是事後重建，不證明當時的盤前資料版本或官方上傳狀態。比對結果與 raw predictions：`artifacts/jointa_submission_check/2026-11-19_20261119T024629954569Z/comparison.csv`。

## 11/20 使用紀錄

使用者確認11/20使用JointA。依已保存的模型metadata記錄：

- Bundle版本：`jointa_2026-11-20_jointa_soft_daily_v1`。
- 實際輸出模型：`fallback=true`、`source=original_refit`、`weight=0`、`threshold=0`，即本次重新訓練的Original ElasticNet，不是直接載入固定champion。
- Training cutoff：2026-11-19；training end：2026-11-13；max training label available：2026-11-17。
- Inference價格來源日：2026-11-19；input snapshot時間：2026-11-19 19:09:04（Asia/Taipei），屬提前預測11/20。
- 預測分布：**10 Up／40 Down**。
- 模型：[jointa_bundle.joblib](artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-20/sealed/jointa_bundle.joblib)。
- 模型與fallback紀錄：[jointa_model_metadata.json](artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-20/sealed/jointa_model_metadata.json)。
- 使用的預測CSV：[jointa_submission.csv](artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-20/sealed/jointa_submission.csv)。

此處記錄使用者選用及本機保存的預測，未核驗官方平台的上傳狀態；11/20 ground truth成績待資料到齊後另行評分。

## 11/23 使用紀錄

使用者於2026-11-23再次確認：今天選用**固定champion**，不是本次JointA fallback所用的Original EN refit。

- 模型版本：`20261117T030517766789`。
- 模型檔：[20261117T030517766789.joblib](artifacts/models/20261117T030517766789.joblib)。
- 模型SHA-256：`60a4dc44e17de06f737cc498044e67d333391906f10928c6f4f714113299355b`，與當次保存的COMMIT紀錄一致。
- 預測分布：**42 Up／8 Down**。
- Inference價格來源日：2026-11-20。
- 選用的預測CSV：[champion_submission.csv](artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-23/sealed/champion_submission.csv)。
- 逐股raw score與方向：[champion_predictions.csv](artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-23/sealed/champion_predictions.csv)。

同次JointA／Soft Blend為50 Up／0 Down，未選用。此處記錄使用者確認的模型選擇，未核驗官方平台上傳狀態。

11/23 ground truth已評分：固定champion正確 **36/50，Accuracy 72%，Official Score 0.031351705764382995**。完整三模型摘要見 [summary.json](artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-23/summary.json)。

## 11/25 使用紀錄

使用者改選 **`elastic_x0.05_l1_0.588793`**，取代先前預定的JointA；舊JointA模型與預測仍保留，不覆寫。全域固定champion仍為 `20261117T030517766789`，本次僅更改11/25的選用紀錄。

- 模型版本：`20261118T030000Z_elastic_x0.05_l1_0.588793`。
- 參數：`alpha=0.00007851485442027695`、`l1_ratio=0.5887926357773329`。
- 模型檔：[elastic_x0.05_l1_0.588793.joblib](artifacts/champion_challenger/20261118T030000Z/challengers/elastic_x0.05_l1_0.588793.joblib)。
- 選用的CSV：[en_alpha005_2026-11-25.csv](submissions/en_alpha005_2026-11-25.csv)。
- 逐股分數：[en_alpha005_2026-11-25.scores.csv](submissions/en_alpha005_2026-11-25.scores.csv)。
- 模型／資料來源：[en_alpha005_2026-11-25.metadata.json](submissions/en_alpha005_2026-11-25.metadata.json)。
- 預測分布：**42 Up／8 Down**；執行時間：2026-11-24 23:54（Asia/Taipei），使用當次掃描到的最新合法本機資料，沒有重新fit。
- Submission SHA-256：`34f09e1094436ae8ca2ea3dab66345ec2a498276f8a8b4fa46e0b5d9318d78e3`，已核對與metadata一致。

此處記錄選用檔案，未核驗官方平台上傳狀態；11/25實際成績待ground truth到齊後評分。

## 11/26 使用紀錄

使用者改選已保存的**Soft Blend**，取代先前預定的固定champion；未重新訓練或修改融合參數。原champion、JointA及其預測均保留，全域production預設不變。

- 模型版本：`soft_blend_2026-11-26_jointa_soft_daily_v1`。
- 實際融合：`fallback=false`、`source=lgb_clip95`、residual `weight=1`、第二層 `lambda=1`。
- 最終訊號：Expanded EN的同日市場平均，加上校準後的LightGBM個股residual；未混入Original EN。
- 預測分布：**0 Up／50 Down**。
- 選用CSV：[soft_blend_submission_2026-11-26.csv](submissions/soft_blend_submission_2026-11-26.csv)，已核對與sealed原檔SHA一致。
- 原始模型紀錄：[soft_blend_model_metadata.json](artifacts/daily_comparison/jointa_soft_daily_v1/2026-11-26/sealed/soft_blend_model_metadata.json)。

此處記錄使用者選用結果，未核驗官方平台上傳狀態；當日成績待ground truth到齊後評分。

## 後續更新

每次確認當日使用的模型後，在表格新增一列。建議同時補上實際提交 CSV 路徑、檔案 SHA-256 與當日 model metadata 路徑，以便核對及重現。

此文件只記錄每日使用情況，不會修改正式模型指標。`artifacts/models/current.json` 仍指向原版 ElasticNet `20261117T030517766789`；11/19 使用的是 JointA bundle 內當日 refit 的 original ElasticNet，沒有切換 production 預設模型。
