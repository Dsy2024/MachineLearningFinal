# Adaptive JointA：Rolling Strategy Selection

實驗：`20261119_adaptive_v2`。相同 683 日、50 支股票、原 scoring 與 availability assumptions。Production Champion、Frozen JointA、Weighted Residual、Soft Blend、所有舊 submission／研究輸出均未修改。

**結論：本輪 10 個預先定義的 selector-only Adaptive 設定，全部比 Frozen JointA 的 Score 低、全 Down 多。保留現有三種角色，不 promote，也不新增 Adaptive prospective shadow。** 這不是對完整 rolling retraining 的否定；本輪沒有重訓 base models。

完整報告與分析：

- `reports/adaptive_jointa/20261119_adaptive_v2/REPORT.md`
- `reports/adaptive_jointa/20261119_adaptive_v2/CONCLUSIONS.md`

## 四種更新頻率

| 流程 | Model parameters | Hyperparameters | Calibration／候選 ensemble weights | 策略選擇／切換 |
| --- | --- | --- | --- | --- |
| 舊歷史 walk-forward | 每年度 fold 重訓 | 每年度 inner tuning | 每年度 inner calibration／selection | fold 起點固定，整年不再更新 |
| 現有 prospective `prepare` | 每次成功呼叫重訓 | 每次重新 tuning | 每次重新 calibration／selection | 每次 prepare 決定，predict 沿用 bundle |
| 本輪 Adaptive | 沿用年度模型 | 沿用年度參數 | 沿用年度五候選的內部設定 | 每 10／20／40 交易日 review，符合規則才切換 |

所以「historical 2026 的 209 個 fallback 日」源於一次年度 selection；並非每日 prepare 也只會選一次。實際每日有沒有呼叫 prepare，仍取決於操作／排程，程式不會因此自動每天執行。

年度候選使用相同 cutoff、training data、features、scaler 規則與 Top50：Original EN、Expanded EN、Weighted Residual、Strict JointA、Soft Blend。Original／Expanded 的參數由原 inner Score 選擇；classifier 由原合法 inner tuning 得到。前半 inner 校準概率到 stock residual return；後半選內部 weight。Strict 要求 Score 改善且全 Down 減少，否則 original refit；Weighted Residual 以 Score 選，Soft Blend 再加入第二層 original／組合 lambda。這些內部設定在本輪各年度都固定。

## 時間因果性與窗口

每個 prediction date 依序：

1. 讀取先前產生的候選預測之績效紀錄。
2. 只保留相同 model epoch、日期早於當天、且 `available_at < 當天09:00 Asia/Taipei` 的完整 50 股 outcomes。
3. 取最近 20／40／60／120 個合法日期作 rolling forward validation，依預先固定規則決定策略。
4. 路由該策略當日已存在的 raw signals，轉成 `signal > 0`。
5. 最後才附上當日實際報酬評分，並記錄其未來合法 release 時點。

這裡的 rolling validation 是先前已預測且已公布的 OOF 成績；不是把 full-fit 模型拿回自己的 training rows 評估。使用更早 outer 日期已公布的結果來決定未來日期，是 prequential／forward selection，不是根據當天 outer outcome 改方向。

三個窗口分開：base training 為原 504 個合法日期；原年度 inner calibration 為 30／30／29 日；Adaptive selection window 為最近 20／40／60／120 個已公布的共同 OOF 日期。每次 model epoch 改變都清空該版本的驗證起點，不能把前一年不同模型的績效當作目前版本的 OOF 成績。資料不足時使用 Original EN，不偷看未來，也不以訓練內預測填補。

歷史 `available_at` 來自 frozen research panel 的 `label_available_date`，每個日期取全部50股最晚可用時間；沿用原保守4日等 availability 規則。原始 features／global inputs 與 preprocessors 沿用既有合法 OOF cache，沒有新 backfill 或 future-fitted scaler。這是**在原 availability 假設下的時間因果研究**，不是聲稱還原了沒有保存的真實歷史下載時間、發布時間或修訂 vintage。

## 固定比較矩陣與結果

W 是「已公布的完整 validation 交易日數」，review interval 也是交易日。

| 策略 | Review／W | Official Score | Accuracy | 全 Down／683 | 使用 original／683 |
| --- | --- | ---: | ---: | ---: | ---: |
| Original EN annual | 年度 | 0.00074535 | 54.52% | 385 | 683 |
| Expanded EN annual | 年度 | 0.00080615 | 55.22% | 548 | 0 |
| Weighted Residual annual | 年度 | 0.00090354 | 54.69% | 246 | 0 |
| **Frozen JointA annual** | **年度** | **0.00088254** | **54.18%** | **119** | **209** |
| Soft Blend annual | 年度 | 0.00090781 | 54.22% | 127 | 0 |
| Simple best | 40／40 | 0.00081417 | 54.39% | 315 | 433 |
| Simple best | 20／40 | 0.00075614 | 54.23% | 297 | 373 |
| Simple best | 10／40 | 0.00080074 | 54.30% | 303 | 370 |
| Simple best | 20／20 | 0.00080092 | 54.42% | 326 | 340 |
| Simple best | 20／60 | 0.00067799 | 54.16% | 285 | 453 |
| Simple best | 20／120 | 0.00076506 | 54.38% | 297 | 520 |
| Minimum margin | 20／40 | 0.00063008 | 54.08% | 283 | 360 |
| Hysteresis | 20／40 | 0.00075647 | 54.39% | 292 | 590 |
| Conservative original | 20／40 | 0.00066055 | 54.33% | 337 | 522 |
| Regime-aware | 20／60 | 0.00061389 | 54.05% | 292 | 393 |

Fallback 指標包含直接選 Original，或選 Strict 但該 epoch 的 Strict 內部 fallback 到 Original；不全是資料不足。`selector_fallback`、實際 `fallback`、reason 與 selected strategy 在逐日 log 分開保存。Annual Original 的100%表示本來就使用Original，不能當作發生錯誤。

沒有在這些 outer 結果上挑 window 回調設定。所有設定在讀取本輪結果前保存於 `artifacts/adaptive_jointa/20261119_adaptive_v2/protocol.json`。

## Switching 與 regime 定義

- Simple：最大化 legal validation Score，同分時優先較少全 Down，再避免無謂改變 incumbent。
- Margin：必須勝過 incumbent，且 paired validation 優勢超過 1 倍五日 block mean 的標準誤；門檻只由當時 validation 算出，乘數事先固定。
- Hysteresis：同一 challenger 必須在連續兩個 scheduled reviews 通過 margin。
- Conservative：候選需勝過 Original 及 margin，否則 Original。
- Regime：已公布最近20日 market return volatility，高低門檻為更早可知 rolling20 volatility 的 expanding median。最近60個validation日期內若同regime至少20日，就用該群組，否則pooled。不用當日市場報酬或全期分位數。

Simple 20/W40 有15次 scheduled switches；Hysteresis降至1次，但分數沒有改善。其另有一次年度reset造成策略名稱改變，總 switches 為2，平均策略名稱持有227.7日。10日review有21次scheduled switches，之後10日相對incumbent較差的比例約47.6%；40日review有11次，約45.5%。Hysteresis唯一一次切換之後10日較差。這些事後統計不能拿來回調當時策略。

策略名稱切換不一定改變0/1：例如40日review的11次scheduled switches，有6次當日50股方向完全相同。底層模型版本更新、策略名稱切換與股票方向改變是不同概念，詳見 `model_epochs.json`、`switch_summary.csv`、`switch_signal_changes.csv`。

## 為什麼更多 review 沒有改善

首先是相同版本歷史的等待成本。20/W40 在三年共有180個coldstart日期；20/W120達420日。40/W40的240個coldstart日，Original Score為0.00085460左右，同日期Strict約0.00104249，且全Down108日對25日。完整數值以 `warmup_diagnostics.csv` 為準。

但這不只是coldstart：40/W40開始有效選擇後，443日的Score仍略低於同日期Strict，全Down207日對94日。不能事後排除coldstart或換fallback來宣稱本輪成功。

Regime selector在high-vol與low-vol都不及Strict，沒有提供新優勢。資料、策略池與margin都有限，本結果只表示這批預先固定設定沒有成功，不能證明所有adaptive方法都無效。

## 年度與信賴區間

| 策略 | 2024 Score | 2025 Score | 2026 Score |
| --- | ---: | ---: | ---: |
| Frozen JointA | 0.00091196 | 0.00100774 | 0.00070903 |
| 40/W40 | 0.00058522 | 0.00082103 | 0.00107051 |
| 20/W40 | 0.00055102 | 0.00084607 | 0.00089240 |
| 10/W40 | 0.00057595 | 0.00093955 | 0.00090521 |
| Hysteresis 20/W40 | 0.00078695 | 0.00076750 | 0.00070903 |
| Regime 20/W60 | 0.00059247 | 0.00089003 | 0.00033075 |

上表為四捨五入摘要；全部15策略年度值見 `yearly.csv`，月度值見 `monthly.csv`。Adaptive中點估計最高的40/W40在2026改善，但2024／2025退步，不能只報最好年份。

40/W40相對Strict的 paired delta 約 `-0.00006837`，95% CI `[-0.00037462, 0.00019318]`。Margin與regime版本的CI甚至整段低於0。所有CI為相同日期daily score差異的moving10-day block bootstrap，5000次seed42，未校正多重比較。沒有新策略具有可信的雙目標優勢。

Pareto frontier只有舊的 Frozen JointA（119日）與Soft Blend（127日）；沒有Adaptive在frontier上。

## 成本與 prospective 判斷

本輪沒有新的ML training或model inference，沿用cache；每策略全部683日的selector時間約1秒，cached signal routing另計，整輪replay約22秒（含I/O、評估與bootstrap）。全部量測見 `comparison.csv`、`compute_cost.csv`、`verification.json`。

完整每40／20／10日重訓會有19／36／70個scheduled model epochs，而原研究只有3個年度epochs。這不是已量測的訓練時間倍數；每個cutoff仍需要合法inner資料、獨立fit的scaler、候選模型、調參與ensemble selection，成本與模型狀態可能不同。本輪沒有完成這個較昂貴的比較，也沒有將selector-only結果標成rolling retraining。

**目前不新增Adaptive shadow。** Production Original EN、Primary Shadow Frozen JointA、Secondary Research Soft Blend維持。這683日已反覆研究，必須用未來事前保存的預測才能確認可靠性。

若將來另做prospective，不能直接把要求「同epoch 20–120日完整績效」的本selector接到每天都換epoch的prepare，否則永遠累積不到足夠歷史。需先凍結候選池refresh schedule，或設計每次新模型的合法held-out／prequential validation，再事前登記新流程。不能在日後ground truth公布後補產生假prospective預測。

## 重現與檔案

```bash
.venv/bin/python scripts/adaptive_jointa_study.py --experiment NEW_UNIQUE_ID
.venv/bin/python scripts/report_adaptive_jointa.py --experiment NEW_UNIQUE_ID
.venv/bin/python -m pytest -q tests/test_adaptive_jointa.py tests/test_adaptive_jointa_artifacts.py
```

已存在ID及報告會拒絕覆寫。新增source：

- `src/shadow/adaptive_jointa.py`：純時間因果selection、available history、regime與state。
- `scripts/adaptive_jointa_study.py`：獨立實驗、前綴逐日replay、保護與評估。
- `scripts/report_adaptive_jointa.py`：coldstart、switch效果與成本補充分析。
- `tests/test_adaptive_jointa.py`、`tests/test_adaptive_jointa_artifacts.py`。
- 本文件。

沒有修改任何既有source或config。新增artifacts位於 `artifacts/adaptive_jointa/`，report位於 `reports/adaptive_jointa/`。完整新增檔案／SHA見成功run的 `new_files_manifest.json`。

初次v1在報告merge遇到date字串／datetime dtype錯誤，輸出的所有股票raw signals和directions已與v2檔案SHA完全相同；v2只修正報告dtype並加入計時，沒有修改selector或參數。保留v1失敗紀錄，沒有覆寫它。

逐日必看檔案：`decision_log.csv`、`candidate_performance_ledger.csv`、`predictions.csv`；評估：`comparison.csv`、`yearly.csv`、`monthly.csv`、`regimes.csv`、`switch_diagnostics.csv`、`fallback_conditional.csv`、`warmup_diagnostics.csv`。

測試涵蓋：未公布／當日／未來label排除、跨epoch重設、修改未來報酬不影響當日選擇、hysteresis確認、非review日不切換、完整window要求、可重現、不可覆寫、五個baseline逐股raw parity、所有實際decision cutoff與原始候選signal alignment。研究guard核對本輪前8,542個檔案不變。

舊的 `test_real_champion_reproduces_without_pointer_change` 仍有先前記錄的模板SHA不一致（舊experiment manifest與本輪開始時現存 `sample_submission.csv` 不同）；本輪不修改模板或放寬舊manifest。新完整regression執行時明確排除此已知不一致測試，沒有把它算成通過。
