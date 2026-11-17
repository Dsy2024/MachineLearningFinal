# 2026-11-17 Phase 2 全部預測下跌：診斷報告

結論：沒有發現這次 50 筆輸出為 0 是符號、閾值、載入錯誤或當日所有輸入被相同補值造成。這是已保存 ElasticNet 模型的結果：強正則化後僅 4/1193 個非零係數，負的 intercept／訓練平均報酬占重要影響，當日每支股票的條件預測仍全部負值。50 個預測均不同，因此不是完全常數模型；其收縮程度與跨期大量 all-down 行為仍需正視。保留原模型與所有原始預測，不改方向比例，不更換部署模型，不讀取或評分 11/17 的真實 Label。

## 固定證據與範圍

模型版本 `20261117T030517766789`，模型 SHA256 `60a4dc44e17de06f737cc498044e67d333391906f10928c6f4f714113299355b`。輸入 snapshot `533ad8192148544161eb0ebfadb5e9ba5cf1d54abbd4462809aeb99c9a6db6e0`，台北截止 `2026-11-17 03:18:30.987832+08:00`。以 `/Users/pro/Desktop/ML_Project/MachineLearningFinal/artifacts/predictions/2026-11-17/20261117T031845818283` 的 features.csv／signals.csv／metadata.json／官方輸出為準；原始 artifact 副本與 SHA256 在 20261117T031845818283/original_evidence/、audit.json。診斷沒有呼叫 fit、train 或 run-daily，也沒有移動 current.json。

Ridge／ElasticNet／LightGBM 從該次原始訓練 checkpoint 的精確雜湊 key 取出，key 使用原訓練 feature-cache、參數、cutoff 與 source ZIP 中的程式 hash 重建；不是挑其他日期或重新調參的模型。三模型的 numeric median／scaler／feature names 完全相同。比較只用同一個 50 列 input，11/17 沒有真實分數或勝負判定。

## 1. 原始 predicted return 分布

全部是報酬小數，不是機率；乘 10,000 為 bps。標準差使用 ddof=1，另附 ddof=0 CSV。

| model | n | minimum | maximum | mean | median | std_ddof1 | std_ddof0 | positive | negative | zero | unique |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| elastic | 50 | -0.00207986 | -0.00013522 | -0.00086911 | -0.00085159 | 0.00032337 | 0.00032012 | 0 | 50 | 0 | 50 |
| ridge | 50 | -0.00596721 | 0.00332956 | -0.00005056 | 0.00025907 | 0.00207561 | 0.00205475 | 28 | 22 | 0 | 50 |
| lgb_regressor | 50 | 0.01251581 | 0.01757717 | 0.01428471 | 0.01417988 | 0.00148905 | 0.00147408 | 50 | 0 | 0 | 32 |

ElasticNet 的範圍為 -20.798631～-1.352244 bps，平均 -8.691085 bps、中位數 -8.515858 bps、樣本標準差 3.233693 bps。0 正、50 負、0 精確零，50 個不同值。per_stock_predictions.csv 列出每支股票、每個模型的原始報酬與 0/1。

## 2. ElasticNet intercept、係數與正則化

- intercept=-0.001041344219（-10.413442 bps）。訓練 target mean=-0.001041344219；numeric scaler 的訓練均值已居中，stock dummy 係數全零，因此 intercept 接近訓練平均屬預期結果。
- alpha=0.001570297088、l1_ratio=0.588792635777、fit_intercept=True、max_iter=3000、tol=0.0001；target 使用原始報酬小數，未標準化 y。
- 損失為 SSE/(2n)+alpha*l1_ratio*L1+alpha*(1-l1_ratio)*L2/2。L1 門檻=0.000924579362；係數零值率=99.6647%，強稀疏收縮有明確證據。
- n_iter=7、dual_gap=3.179e-13；KKT active 誤差=1.656e-09、inactive 違反=0，沒有本次未收斂的證據。
- 訓練 50386 筆、100 支股票、504 日期，最晚標籤 cutoff=2026-11-17 00:00:00。訓練預測 std=0.00054749，target std=0.02384152，比例=2.2964%；in-sample R²=0.002817，僅供擬合診斷，不是 OOS 能力證明。

| feature | coefficient | input_unique | contribution_mean | contribution_std_ddof1 |
| --- | --- | --- | --- | --- |
| numeric__price__volatility_40 | -0.00001827 | 50 | -0.00000399 | 0.00002001 |
| numeric__technical__SMA_latest_valid | -0.00001848 | 50 | -0.00000809 | 0.00002871 |
| numeric__global__^GSPC__ret_1 | -0.00024985 | 1 | 0.00008839 | 0.00000000 |
| numeric__interaction__vix_momentum | -0.00041691 | 50 | 0.00009593 | 0.00033114 |

所有 1,193 個係數在 coefficients.csv；四個作用特徵的每股 raw／imputed／scaled 值、來源日及乘積在 active_feature_inputs.csv。`intercept + Σ(coef × transformed_input)` 已逐股重建並核對原始 signal。負向截距比平均 feature 調整更大，故當前所有條件預測仍小於零；不是把原始報酬先取絕對值或切錯符號。

## 3. Input 差異與補值

共有 906 個 numeric candidates，含 freshness metadata；one-hot stock 與 training-fitted missing indicators 後為 1193 維。排除 stock_id／one-hot，只看 numeric input 或四個作用欄位，仍各有 50 個不同的股票列；138 個 numeric 欄位在當日跨股票變動。

| category | features | variable | missing_cells |
| --- | --- | --- | --- |
| freshness_metadata | 716 | 0 | 0 |
| shared_global | 45 | 0 | 0 |
| stock_or_interaction | 145 | 138 | 0 |

當日 45,300 個 numeric input cells 中 missing=0、觸發 imputation=0。這不代表模型沒有 imputer；它表示該次保存的輸入已完整。四個非零係數對應欄位也均未補值。全球變數本來就同日共用一個值；age／stale／missingness 同值是狀態相同，不等於被錯誤填成同一筆股票。S&P return 在四個作用欄位中同日共用，其餘作用欄位有股票差異。stock dummy 的 50 種輸入不同，但該模型 stock 係數全零，故不產生額外股票固定效果。

feature_input_quality.csv 與 per_stock_input_quality.csv 列出每欄 unique、缺值／補值、訓練 median、訓練缺值率、相對訓練 min/max 是否越界與每股票狀態；lightgbm_training_importance.csv 另列固定訓練 gain 與當日 input unique，未使用當日 label 計算 importance。建議區分『缺值補成相同 median』、『全球共用值』與『freshness flags 常數』，不能只看常數欄位總數。

## 4. Missing／ambiguous／expired

保存的 8700 個 feature freshness cells：{"historical": 8700}；expired=0，實際模型 numeric input 缺值比例=0%。歷史來源不等於過期：本次 RSI 等來源是 11/16，age=1、stale=1、missing_today=1，仍在上限內。

原始觀測狀態如下（raw_version_validity.csv）；ambiguous_by_field.csv 另列 signed -1 欄位分布。

| kind | period | status | cells | denominator | ratio |
| --- | --- | --- | --- | --- | --- |
| global | historical_before_11_17 | ambiguous | 10 | 9696 | 0.00103135 |
| global | historical_before_11_17 | invalid | 0 | 9696 | 0.00000000 |
| global | historical_before_11_17 | missing | 10 | 9696 | 0.00103135 |
| global | historical_before_11_17 | valid | 9676 | 9696 | 0.99793729 |
| global | prediction_date_features_only | ambiguous | 1 | 6 | 0.16666667 |
| global | prediction_date_features_only | invalid | 0 | 6 | 0.00000000 |
| global | prediction_date_features_only | missing | 5 | 6 | 0.83333333 |
| global | prediction_date_features_only | valid | 0 | 6 | 0.00000000 |
| market | historical_before_11_17 | ambiguous | 5083 | 3282174 | 0.00154867 |
| market | historical_before_11_17 | invalid | 0 | 3282174 | 0.00000000 |
| market | historical_before_11_17 | missing | 14008 | 3282174 | 0.00426790 |
| market | historical_before_11_17 | valid | 3263083 | 3282174 | 0.99418343 |
| market | prediction_date_features_only | ambiguous | 500 | 1900 | 0.26315789 |
| market | prediction_date_features_only | invalid | 0 | 1900 | 0.00000000 |
| market | prediction_date_features_only | missing | 1400 | 1900 | 0.73684211 |
| market | prediction_date_features_only | valid | 0 | 1900 | 0.00000000 |

這些統計針對此 input snapshot 中的原始版本觀測，排除 y/Return；比例分母為各 period 的原始 feature cells。這包含重疊版本，不能誤當 50 股票 input 缺值率。prediction_date_features_only 只診斷當日 feature 可用狀態，不讀該日 Label。原始 signed -1 的 ambiguous 狀態保留；它先被排除、再依規則選舊的有效值或轉 NaN。這次沒有 NaN 進 imputer，也沒有 expired 值傳給模型。四個作用特徵的 raw 依賴是價格、SMA、正值美股指數與 VIX，沒有直接使用 ambiguous signed -1；其他零係數欄位在固定此模型時不會直接改變線性預測，但不能據此宣稱其訓練期間或其他模型完全不受缺值策略影響。

## 5. 0/1 轉換與同 Snapshot 模型比較

`src/models/registry.py::signal` 對三個 regressor 都呼叫 predict，`directions` 使用 `(predicted_return > 0).astype(int)`；負值／精確零為 0，正值為 1。分類器才使用 0.5，這三個模型不在 CLASSIFIERS。daily pipeline 的單模型分支及 research.py 都呼叫同一 directions；ensemble 是預測報酬平均後 >0；歷史 backtest 同樣使用 directions。獨立檢查 [-0.01,0,0.01]→[0,0,1] 通過，native predict、保存 signal、保存 prediction、官方 CSV 逐筆一致。

Ridge 有正有負、LightGBM 此日全部正值，並不表示應換成較多上漲的模型。它們都是固定歷史訓練快取、同一輸入的診斷對照；LightGBM 的 50 個正值同樣可能受共同市場因子主導。沒有使用 11/17 真實回報比較誰對，沒有更換部署模型。

## 6. 歷史 Walk-Forward 是否經常 all-down

使用與目前 C pipeline 對應的既有三個 outer folds，683 個完整 Top50 日期，最後為 2026-11-16。這是每 fold 在更早資料 fit 的 ElasticNet recipe；不是把 11/17 的已擬合模型拿回 2024 年做假 OOS。

| fold | days | all_down_days | all_down_ratio | all_up_days | mixed_days | near_constant_days | elastic_score | always_down_score | excess_score | paired_ci_low | paired_ci_high | positive_excess_day_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 241 | 75 | 0.31120332 | 1 | 165 | 0 | 0.00078695 | 0.00033654 | 0.00045041 | 0.00000540 | 0.00100491 | 0.40663900 |
| 1 | 233 | 228 | 0.97854077 | 0 | 5 | 2 | 0.00073491 | 0.00040968 | 0.00032523 | 0.00000000 | 0.00096802 | 0.01716738 |
| 2 | 209 | 82 | 0.39234450 | 6 | 121 | 0 | 0.00070903 | 0.00077766 | -0.00006864 | -0.00108415 | 0.00111948 | 0.33492823 |
| pooled | 683 | 385 | 0.56368960 | 7 | 291 | 2 | 0.00074535 | 0.00049648 | 0.00024887 | -0.00013845 | 0.00072329 | 0.25183016 |

all-down=385/683（56.3690%），all-up=7，混合方向=291。near_constant_days 定義同日 max-min≤1e-12；其與『全部負但有不同報酬』分開列出。historical_daily_directions.csv 含每一天 50 檔的上漲數、預測範圍、是否接近常數與官方 Score。

## 7. 相同 OOS 日期的官方 Competition Score

Score=mean((2*prediction-1)*actual_intraday_return)，所有模型每天 50 檔，日期權重與樣本權重等價。ElasticNet=0.0007453496；Always-Down=0.0004964754；平均增分=0.0002488742（2.488742 bps）。五日 moving-block bootstrap、2000 次、seed=42 的配對 95% CI=[-0.0001384484,0.0007232930]。

平均較高，但 CI 跨零，不能認定已穩定優於簡單 Baseline。每個 all-down 日期的分數都與 Always-Down 完全相同，只有其他日期能產生增減分；不能把大量相同方向日當作模型獨立優勢。各 fold 也完整列出，沒有只取最佳 fold。歷史資料仍有 bootstrap／延遲假設，且曾經被探索，不是未接觸的 final test；CI 沒有修正模型比較選擇偏誤。

## 8. 主要問題與修正建議（不在本次更改模型）

1. **主要是負訓練均值與強稀疏正則化。** 四個係數提供有限的股票／市場調整，這次無法把任何股票推過零。50 個值仍不同，不能稱完全常數；較適切是『高度收縮且具有共同負向基準』。
2. **資料補值不是這次 all-down 的直接原因。** current input 的 imputation／expired 都為零，作用欄位有差異；metadata 與全球值的共用需保留其語意。維持來源／missingness 稽核，避免為了改方向而納入當日實際 outcome。
3. **Baseline 改善尚未被統計證實。** 維持 Always-Down 基準、配對日期 CI、全部 folds 與每期 all-down frequency；不能只因平均增分或 Accuracy 判勝。
4. 未來可預先登記更完整的 inner-only alpha／l1_ratio 搜尋、檢查 target 單位與 alpha 尺度是否匹配、stock dummy 與 numeric 的縮放差異、模型收縮程度與內層 subperiod 穩定性。只有 2 trials 的結果不代表最佳正則化。這些是後續研究建議，不能因 11/17 的輸出或未來 Label 回頭調參。
5. 若研究 threshold／calibration／constant-model fallback，必須先定義規則，僅在內層資料評估並在獨立未看過期間一次檢驗。禁止為了產生固定上漲比例改閾值、排名切半或強制翻轉方向；也不因 LightGBM 50 漲就選它。

本次沒有發現需修改生產程式的錯誤，沒有 fit、沒有調參、沒有修改模型／閾值／current.json／原始預測。所有原 artifact SHA256 在診斷前後一致；模型與原始預測副本另存 20261117T031845818283/original_evidence/。audit.json 記錄精確 checkpoint、日期與驗證結果。圖片 prediction_diagnosis.png、historical_baseline.png 及全部 CSV 提供可重算證據。


## 補充：原來為何選 ElasticNet，以及研究 recipe 與選模政策的區別

原訓練設定每家族只有 2 個超參數 trials。ElasticNet 整個 60 日 inner 最佳 Score 為 -0.0004074589；既有 ensemble_inner 政策再在內層後半段比較單模型／基準，該段 ElasticNet=0.0002376047、Ridge=-0.0012644157、LightGBM=-0.0006896106、Always-Down=-0.0002287363。因此選為 ElasticNet，並非因 11/17 的結果自動切到 Always-Down。整段 inner 仍負分、較短選擇段卻正分，也說明選擇穩定性值得後續研究；不能只拿其中一段勝利當成可靠優勢。原始 trials 在 original_inner_trials.csv。

下表區分固定家族 recipe 與每 fold 僅讀 inner、可切換家族的完整 inner_selected 政策。兩者都不是將 11/17 的 fitted 模型拿回過去測試；不可把家族事後平均較高直接說成當日部署選模流程已證實成功。

| model | score | accuracy | excess_score | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| elastic | 0.00074535 | 0.54521230 | 0.00024887 | -0.00013845 | 0.00072329 |
| inner_selected | 0.00060801 | 0.54081991 | 0.00011153 | -0.00027991 | 0.00053058 |
| always_down | 0.00049648 | 0.55478770 | 0.00000000 | 0.00000000 | 0.00000000 |

額外檢查：四個作用欄位的當日 50 筆值全在各自原訓練 min/max 內，沒有超出範圍或補值。其他模型可有不同重要欄位，詳見全欄品質及 LightGBM gain 表；不以此保證無分布漂移或有未來優勢。
