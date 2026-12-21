# JointA selector 與 fallback 實驗

本輪完成 6 個預先定義的 selector，加上 3 個既有 reference，在相同 683 個 outer 日期比較。沒有更換 production champion、Frozen JointA、既有 submission 或 prospective workflow。

實驗 ID：`20261119_selector_v2`。完整報告：`reports/jointa_selector/20261119_selector_v2/REPORT.md`。

## 結果

| 策略 | Official Score | Accuracy | 全 Down／683 | Fallback／683 |
| --- | ---: | ---: | ---: | ---: |
| Original EN reference | 0.00074535 | 54.52% | 385 | 不適用 |
| Expanded EN reference | 0.00080615 | 55.22% | 548 | 不適用 |
| Expanded EN + weighted residual reference | 0.00090354 | 54.69% | 246 | 見原研究 |
| Frozen JointA strict | 0.00088254 | 54.18% | 119 | 209 |
| Longer decision | 0.00080625 | 53.97% | 105 | 209 |
| Multiple blocks | 0.00080625 | 53.97% | 105 | 209 |
| Score-first | 0.00088254 | 54.18% | 119 | 209 |
| Stability | 0.00073106 | 53.29% | 83 | 209 |
| Soft blend | 0.00090781 | 54.22% | 127 | 0 |

**沒有新 selector 同時提高 Score 並減少全 Down，保留現有策略，不 promotion。**

- Score-first 的 epsilon 只從 `0`、`0.00005` 中，以 chronological inner blocks 選擇；三個 fold 都選 `0`，最後與 strict 完全相同。這表示本輪沒有證據顯示 all-Down 的硬條件單獨造成不必要的 fallback。
- Longer decision 與 multiblock 少 14 個全 Down，但 Score 下降；stability 少 36 個全 Down，但 Score 明顯下降。
- Soft blend 第二層 lambda 在 2024／2025／2026 分別選 `1／1／0.25`。2026 以 75% original + 25% 校準組合，取消該年的 fallback；全期 Score 增加 `0.0000252705`，但全 Down 增加 8 天。配對 95% CI 為 `[-0.0000289618, 0.0000852178]`，跨 0，屬 inconclusive。
- Pareto frontier：stability（83 天）、longer/multiblock（105 天）、strict/score-first（119 天）、soft blend（127 天）。這只是已研究策略的歷史取捨，不是外層選模或 promotion 依據。

## 年度 Official Score

| 策略 | 2024 | 2025 | 2026 |
| --- | ---: | ---: | ---: |
| Original EN | 0.00078695 | 0.00073491 | 0.00070903 |
| Expanded EN | 0.00089975 | 0.00073491 | 0.00077766 |
| Weighted residual score reference | 0.00091196 | 0.00100774 | 0.00077766 |
| Strict / score-first | 0.00091196 | 0.00100774 | 0.00070903 |
| Longer / multiblock | 0.00081440 | 0.00088503 | 0.00070903 |
| Stability | 0.00048266 | 0.00100774 | 0.00070903 |
| Soft blend | 0.00091196 | 0.00100774 | 0.00079161 |

## 實際規則與資料邊界

Frozen JointA 的 `jointa.select()` 要求候選 inner score 嚴格高於 original（容差 `1e-12`），且 inner 全 Down 天數嚴格較少；在可行候選中最大化 score，再以全 Down 決勝。找不到則 fallback 到當日 cutoff refit 的 original EN。Threshold 固定為 0，不是另行搜尋的參數。`jointa.fit()` 每次都 fit original 與 expanded，fallback 並非重新讀固定 champion。

年 fold 的完整 inner 日期實際為 60／60／58，原版 calibration／decision 為 30/30、30/30、29/29。本輪 longer 改為 20/40、20/40、19/39；只延長同一 inner 中的 decision 部分，沒有另外宣稱完成 90-day inner 的 base-model refit。Multiblock 將 decision 拆成三段；stability 使用原版切分，要求至少兩段 paired 改善，並最大化 mean delta − 0.5 × std(block delta)。

股票 classifier 概率先由較早 calibration returns 轉成 centered residual return，slope 限於 `[0, 0.1]`，才與 EN 的小數報酬混合。Soft blend 的 lambda 是第二層 original／組合權重，與第一層 residual weight 分開；保留 lambda=0，沒有 Up 配額。

所有 base hyperparameter 沿用舊研究以完整 inner 選擇，因此 calibration／decision 不是獨立於上游調參的新測試。所有 selector 只接受 inner outcomes；`apply()` 只接受預測、不接受 outer outcomes。沿用原合法 feature、scaler、encoder、Top50、label cutoff、年度 walk-forward，沒有重訓 base models。原始三個基準的 raw signals 與 directions 都完全重現，誤差為 0。

## Fallback 與不穩定性

- 209 個 fallback 日期均位於 2026 fold，是同一次年度選擇延伸到 209 日，不能當成 209 次獨立的 fallback 決策。
- 2026 fold 原版 inner score `0.00160749`；最佳完整 challenger 僅 `0.00134914`，沒有完整 challenger 的 mean score 優於 original。此處 fallback 有實質理由。
- Strict 的 fallback 日期平均 score `0.00070903`；non-fallback 日期為 `0.00095904`。年份與市場條件不同，這兩個平均不能當作 fallback 的因果效果。
- 2025 strict 的 inner 優勢可在移除單一日期後由正轉負；soft blend 在 2026 的 inner 優勢也如此。Soft blend 當年 mean inner delta 只有約 `0.00001044`，不能據此聲稱可靠改善。
- 相對 original，strict 有 216 個 non-fallback 日事後較差；soft blend 有 261 日。這不是 selector 的當時可得標籤，也不是直接調參目標。
- `fallback_diagnostics.csv` 的 daily oracle 僅是事後診斷。比如 strict fallback 的 209 日中有 56 日事後存在較好候選，並不代表當時能知道是哪個候選，更不能據此聲稱 fallback 是 bug。

完整指標：`comparison.csv`（含 all-Up、mean Up、dispersion、daily std、worst day、timing、paired CI）；`yearly.csv`；`fallback_conditional.csv`；`fallback_diagnostics.csv`；`inner_instability.csv`；`selection_summary.csv`；`pareto.csv`。CI 為配對 daily score 差異的 moving 10-day block bootstrap，5,000 次、seed 42，未校正多重比較。

## 重現歷史研究

```bash
.venv/bin/python scripts/jointa_selector_study.py --experiment NEW_UNIQUE_ID
.venv/bin/python -m pytest -q tests/test_selector_challenger.py tests/test_selector_shadow.py
```

已存在 ID 會拒絕覆寫。設定在讀取本輪 outer outcomes 前保存到 `protocol.json`；source snapshots、原 cache SHA、protected manifests 均保存。新訓練時間為 0，selected model 的舊訓練／inference log 與本輪 selector／組合時間分開列出；舊 log 不是重新計時，也不包含搜尋全部模型池的共用成本。

首次 `20261119_selector_v1` 因校準計算使用 float32 而未通過 strict raw parity，保留失敗紀錄。v2 改為與原版相同的 float64 calibration（讀回 XGBoost cache 時仍先恢復原 float32 值），未放寬 parity tolerance、未改 selector 設定。

## 可選第三條 shadow：已凍結，未啟用

既有 production Original EN + Frozen JointA 優先。Soft blend 雖沒有達成雙目標，但值得觀察較保守混合是否有效，故另存可選研究設定：

`artifacts/jointa_selector_shadow/20261119_soft_blend_optional_v1/`

它不會自動執行、不會寫入 production registry，不會改原 Frozen JointA workflow，亦沒有補造已截止的 11/19 prospective observation。凍結設定最早允許 2026-11-20；若屆時尚未登記或執行，沒有預測就是 missing，不得事後回填。

若日後選擇啟用第三條 shadow，順序為：

1. 在真正預測當日 09:00 前執行獨立 `prepare`。使用自己的 data/version store，完成 inner selection 及新模型 fit，成本與完整 JointA fit 類似。
2. 原 Frozen JointA workflow 照舊完成自己的 production／shadow paired session。
3. 截止前執行獨立 `predict`，只讀取原 paired session 已 seal 的 `features.csv`，第三條預測因此與原兩者使用相同 inference rows／snapshot。第三條 prepare 的訓練快照必須早於該輸入快照。

```bash
.venv/bin/python scripts/selector_shadow.py verify --study 20261119_soft_blend_optional_v1
.venv/bin/python scripts/selector_shadow.py prepare --study 20261119_soft_blend_optional_v1 --date YYYY-MM-DD
# 按 docs/JOINTA_SHADOW.md 正常完成 parent 20261118T_new_v2 的 paired session
.venv/bin/python scripts/selector_shadow.py predict --study 20261119_soft_blend_optional_v1 --date YYYY-MM-DD
```

沒有原 paired session、snapshot 晚於截止、不是當日、原 session 被修改、模型／recipe hash 不符、labels 越界或已存在 session，都會拒絕第三條輸出。最終 commit 跨截止則標為 LATE。此可選流程不會修正原 parent 的任何現存相容性／seal 問題；parent 無法完成時第三條也不會獨自偽造 paired observation。未實際跑 live prepare 或 predict；已以合成 fixtures 測試，不能宣稱有 prospective 成績。

日後 ground truth 到齊，可用 `scripts/evaluate_saved_prediction.py` 對三份已保存的 `predictions.csv` 分別評分；它只讀已存方向，不重跑模型。正式推薦仍需事前完整登記的 paired prospective 評估、穩定改善與可信的配對證據，本輪沒有提出 promotion recommendation。

## 保護與測試

新測試涵蓋 strict parity、fallback、lambda=0、probability-to-return calibration、epsilon 容許的損失上限、重現性、無 outer inference labels、模型／session 不可覆寫、截止時間、共享 inference snapshot、parent 檔案不變、hash tampering 與 label leakage。研究 guard 驗證本輪前 8,422 個檔案均未變更。

較廣的既有 regression suite 有一個先前狀態不一致：`test_real_champion_reproduces_without_pointer_change` 使用舊 experiment `20261118T022325920130Z` 的保護清單，該清單的 `sample_submission.csv` SHA 與本輪開始時現存模板不同。模型本身可重現；本輪沒有修改模板、沒有更新舊 manifest 或放寬該測試。這與新實驗自身的完整 hash guard 分開記錄。

## 新增檔案

- `src/shadow/selector_challenger.py`：純 inner selector、return-unit calibration 與 inference apply。
- `src/shadow/selector_runtime.py`：可選第三條 shadow 的合法 cutoff fit／inference。
- `scripts/jointa_selector_study.py`：獨立實驗、保護清單、歷史比較與報告。
- `scripts/selector_shadow.py`：獨立 freeze／verify／prepare／predict；預設不執行。
- `tests/test_selector_challenger.py`、`tests/test_selector_shadow.py`。
- 本文件。

本輪未修改任何既有 source、README、SUBMISSION、config 或模型檔案。新增研究及 shadow artifacts／reports 見上述獨立目錄；其完整清單另存 `reports/jointa_selector/20261119_selector_v2/new_files_manifest.json`。
