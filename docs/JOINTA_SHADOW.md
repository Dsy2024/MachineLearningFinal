# Frozen JointA、weighting ablation 與 prospective shadow

Study ID：`20261118T084407480481Z`。正式champion仍是ElasticNet `20261117T030517766789`，SHA256 `60a4dc44e17de06f737cc498044e67d333391906f10928c6f4f714113299355b`。沒有修改production模型、config、registry、submission writer或任何既有研究結果。

## 已完成的驗證

| 方法 | Official Score | Accuracy | All-Down |
| --- | --- | --- | --- |
| A：Expanded EN only | 0.00080615 | 55.22% | 548／683 |
| B：Expanded＋unweighted stock blend | 0.00083209 | 54.57% | 320／683 |
| C：Expanded＋weighted stock blend | 0.00090354 | 54.69% | 246／683 |
| D：Frozen weighted JointA | 0.00088254 | 54.18% | 119／683 |
| E：Unweighted JointA | 0.00081109 | 54.06% | 193／683 |

Weighted JointA對unweighted JointA的paired score差約 `+0.00007145`，95% CI `[-0.00007249, 0.00022227]`，仍跨0。Unweighted相同架構本身也改善了點估計，不能將之前所有提升歸因weighting。LR abs／clip95的個別matched-slot差異甚至為負；其他variants有些較好，但CI全跨0。

兩組使用相同資料、features、日期、families、每slot兩個seed42 trial、calibration、lambda grid及inner selector。干預只把training weights改成1。Weighted有7種slot；unweighted維持7個同family slot，實際只有3種不同classifier，另外提供7組matched-slot對照，以拆開variant多樣性的影響。

原weighted C與D的raw／binary OOF皆逐筆完全重現。XGBoost CSV cache明確恢復原float32 dtype，沒有改模型或threshold來通過核對。初次精度檢查失敗log也保留。

另已用新engine從頭重訓2024 fold：12,050筆binary predictions完全相同，raw最大差異 `4.34e-19`。這是historical implementation check，**不是prospective evidence**。

研究檔案：`reports/jointa_shadow/20261118T084407480481Z/ablation/matched_dtype_v1/`，包括REPORT、comparison、yearly、paired_weighting、selection、predictions與parity。此ablation仍是多次曝光過的683天探索性研究。

## Frozen recipe

位置：`artifacts/jointa_shadow/20261118T084407480481Z/recipe.json`

- Version：`expanded_blend_jointA_v1_20261118T084407480481Z`
- Config hash：`44af215bd65868c15cb7fce544c1cbdc41c3fa5132db916c7f8ffb613befb6cf`
- Code version：`b55b3c488abf477094fb9bbd3977a0c7c480274933f3507dbe58970b207efa39`
- Feature schema hash：`f923095ecae4859f426c786df6082820538266f11086f3d2ead6d0041e1309be`

固定的是選擇演算法，沒有把某個outer表現好的權重硬固定：504日期training窗、60日期inner窗、原始兩組EN參數、expanded的15組固定grid、七種weighted stock slots／每種兩個固定seed trial；early-inner fit centered probability→stock return residual calibration，later-inner按score與all-Down條件選classifier及lambda `[0,.25,.5,.75,1]`。Return threshold永遠0。Training-only median imputer／missing indicators／StandardScaler／stock OneHotEncoder沿用原實作。

**Fallback的身份很重要：** 原歷史JointA fallback是「當期cutoff重新fit的original ElasticNet recipe」，不是固定production joblib。本流程保留這個原規則；production champion則始終是上述固定artifact。Shadow components會另外保存original refit控制訊號，兩者不混稱。

`seal.json`、`feature_schema.json`、`frozen_code/`、套件版本與champion備份共同保存契約。改code、lock或production identity會被拒絕；有意改規則必須新study/version，不能沿用舊prospective序列。

## 每日執行

必須在該session當日台北09:00前完成。建議提早prepare，最後predict才掃描最新資料。日期必須來自真正官方模板；不能把舊模板改日期冒充新場次。

```bash
SHADOW_STUDY=20261118T084407480481Z
SESSION_DATE=2026-11-19  # 僅範例；改成真正官方模板所列日期

.venv/bin/python scripts/jointa_shadow.py --study "$SHADOW_STUDY" register --date "$SESSION_DATE" --template sample_submission.csv
.venv/bin/python scripts/jointa_shadow.py --study "$SHADOW_STUDY" prepare --date "$SESSION_DATE"
.venv/bin/python scripts/jointa_shadow.py --study "$SHADOW_STUDY" predict --date "$SESSION_DATE" --template sample_submission.csv
```

`prepare`只在session當日09:00前接受，所有labels通過date／availability cutoff。新bundle保存在private study models，完全不寫production registry。重複prepare各有version；predict預設使用同日最早完整prepared bundle，也可事前明確傳`--bundle PATH`。只有最早一份成功seal的session有效，之後不可覆寫。

`predict`使用自己的append-only VersionStore，沿用production相同feature／freshness code。它在同一個inference snapshot上同時算固定champion與JointA。Training snapshot與inference snapshot分開保存；training_end較早不代表inference只讀舊資料。

若已過09:00，predict只記錄`MISSING_PROSPECTIVE_PREDICTION`，不計算或回填shadow。若processing跨過截止，資料可保留作失敗audit，但不算有效prospective。沒有公開的時鐘回放／as-of override可以繞過截止。

## Output與正式submission

成功session位於：

```text
artifacts/jointa_shadow/<study>/sessions/<YYYY-MM-DD>/
  COMMIT.json
  production/submission_<YYYY-MM-DD>.csv
  production/predictions.csv
  shadow/predictions.csv
  shadow/components.csv
  model_metadata.json
  features.csv
  feature_freshness.csv
  input_snapshot.json
```

`production/submission_*.csv` **只有固定champion的0/1**，是官方schema／BOM格式的獨立copy，可自行確認後使用。此工具不改原`submissions/`、不登入網站、不自動上傳，也不把shadow寫成正式submission。

`shadow/predictions.csv`僅供研究。兩者都有date、stock ID、score、threshold、prediction、model version、config hash、同一data snapshot ID、creation timestamp、training_end／cutoff與fallback。共同features／完整source dates、freshness、selected weights、class calibration、raw object來源、model SHA均由COMMIT雜湊連結。

若另跑既有production命令，可能取得較晚的不同snapshot；本study的paired evaluation只用這裡同時保存的champion copy與shadow，不混用另一份不同時間的submission。

## 每日評估

等該日收盤、正式adjusted OHLC確實下載到data後執行：

```bash
.venv/bin/python scripts/jointa_shadow.py --study "$SHADOW_STUDY" evaluate --confirm-official "teacher final adjusted OHLC downloaded"
```

Confirmation是資料正式狀態的operator attestation，不是自動驗證provider承諾。只有after13:30、同日50支有效adjusted open/close、且close vintage首次觀察不早於收盤，才凍結outcomes。Provisional或缺資料會保持pending；return不跨日期forward-fill。第一次完整outcome另存immutable receipt，後續不回寫prediction。

Report位於`artifacts/jointa_shadow/<study>/evaluations/<run_id>/`：

- `daily_comparison.csv`：兩模型daily official score、paired delta、accuracy、Up數、all-Down／all-Up、Up precision／mean return及cumulative sums。
- `summary.json`：累積期間的official mean score、mean paired delta、block CI、regime／極端日檢查、coverage與recommendation。
- `REPORT.md`：當次完整狀態與限制。

CSV的`cumulative_*_score`是日分數線性總和，不是複利；summary的`*_mean_score`才是目前所有paired stock-days的pooled official平均分。缺預測／缺labels列為missing／pending，分數為空值，不能當0或成功預測；累積值也不在missing列補上。

今日2026-11-18已過deadline且早於本study觀察窗，已實際測試拒絕回填並列為`MISSING_PRELAUNCH_OR_OUTSIDE_COHORT`。目前**0個prospective paired scored session**，沒有宣稱完成尚未發生的評估。歷史資料絕不混入這份報表。

## 事前固定的觀察與promotion criteria

使用者已選擇事前登記官方模板場次：2026-11-19至2027-05-17、最多60場，至少60個完整paired sessions才討論promotion。沒有完整場次表時無法推知未登記的Phase2日期，所以明示coverage限制，**禁止PROMOTION_RECOMMENDED**。

Criteria在recipe建立時已記錄：完整due-session coverage、JointA mean score較高、all-Down ratio較低、paired五日block bootstrap 95% lower bound>0（5,000次、seed42）；正／非正EN預測regime各至少10場且mean delta非負；leave-one-day-out mean delta皆正，單日絕對差異占總絕對差異≤25%。樣本少時只列不確定性。

只可能輸出`KEEP_CHAMPION`、`CONTINUE_SHADOW_EVALUATION`、`PROMOTION_RECOMMENDED`，沒有activate/promote命令。即使最後建議promotion，也必須使用者另行明確批准。觀察不足或結束時未達樣本數，不得事後延長／改門檻冒充同一確認實驗；需另行pre-register新study。

若未來取得完整官方calendar，必須在新study第一筆預測前用`freeze --calendar calendar.csv`（單一date欄）預先固定，不能等看過本study結果再補「完整」聲明。

## 驗證與重現

```bash
.venv/bin/python scripts/jointa_shadow.py --study "$SHADOW_STUDY" verify
.venv/bin/python scripts/jointa_shadow.py --study "$SHADOW_STUDY" status
.venv/bin/python scripts/jointa_ablation.py --study "$SHADOW_STUDY" --run-id new_ablation_id
```

新完整study可執行`--study NEW_ID freeze`，會先備份production champion／建立保護清單。`freeze`、ablation run ID、模型、session、outcome、evaluation report皆exclusive-create。合法新session可自動建立；不會覆寫任何舊檔。

```bash
.venv/bin/python scripts/jointa_shadow.py --study "$SHADOW_STUDY" offline-check --fold 0
.venv/bin/python -m pytest -q tests/test_jointa_shadow.py tests/test_return_weighted.py tests/test_direction_strategy.py tests/test_champion_challenger.py tests/test_team_artifacts.py tests/test_prediction_diagnostics.py tests/test_pit.py tests/test_versions.py tests/test_score_study.py
```

Offline-check輸出只存`offline_checks/`，明確`valid_prospective=false`，不能放進sessions充當未來結果。所有歷史ablation仍有model-selection bias與缺少原publication vintages的限制。Prospective本機clock／SHA提供本地audit，沒有冒稱外部不可偽造時間見證。

新增source：`src/shadow/{__init__,jointa,workflow,evaluation}.py`、`scripts/jointa_shadow.py`、`scripts/jointa_ablation.py`、`tests/test_jointa_shadow.py`與本文件。舊production source完全未改。完整新檔SHA清單見study report的`new_files_manifest.json`。
