# Return-weighted classification／市場感知研究

Experiment：`20261118T081447049429Z`。本輪完成10種classifier設定、33個固定policy，使用相同683個outer日期與34,150個Top50 stock-days。**Condition A有12個、Condition B有6個歷史點估計達標；paired CI仍跨0，未證明可靠優勢，沒有promotion。**

正式champion維持ElasticNet `20261117T030517766789`，SHA256 `60a4dc44e17de06f737cc498044e67d333391906f10928c6f4f714113299355b`。Original／expanded artifacts另有備份，3,248個既有檔案的SHA256保持不變；config、model registry、submission pipeline、舊結果均未改。

## 主要結果

| 方法 | Official score | All-Down | Up precision | Up平均報酬 |
| --- | --- | --- | --- | --- |
| Original EN | 0.00074535 | 385／56.37% | 47.36% | 0.00068574 |
| Expanded EN | 0.00080615 | 548／80.23% | 48.36% | 0.00194475 |
| Clipped-weight XGB native | 0.00072418 | 232／33.97% | 45.35% | 0.00032569 |
| Expanded EN＋stock residual，inner score選擇 | **0.00090354** | **246／36.02%** | 47.83% | 0.00111228 |
| 同組合，inner jointA選擇 | **0.00088254** | **119／17.42%** | 47.52% | 0.00073514 |
| Expanded EN regime jointA | 0.00085103 | 89／13.03% | 46.91% | 0.00060486 |

最高score策略 `expanded_blend_score` 對champion的paired delta為 `+0.00015819`，95% CI `[-0.00029578, 0.00049540]`；對expanded為 `+0.00009739`，CI `[-0.00009684, 0.00029186]`。都跨0，**inconclusive**。單看predicted-Up平均報酬的CI為正，不代表paired總score已顯著改善。

後續prospective研究可優先比較 `expanded_blend_jointA`：score略低於最高點估計，但all-Down更少，inner沒有足夠改善時fallback原模型。它也是探索性候選，**不是現在替換production的建議**。

## Weighting比較

| Family | Unweighted | Abs | Clip95 | Sqrt |
| --- | --- | --- | --- | --- |
| Logistic | 0.00042166 | 0.00041370 | 0.00041105 | **0.00051677** |
| LightGBM classifier | 0.00045259 | **0.00047573** | 0.00046183 | 未測 |
| XGBoost classifier | 0.00042611 | 0.00040453 | **0.00072418** | 未測 |

上表只比較native classifier，threshold固定0.5；精確值以weighting_comparison.csv為準。所有native classifier仍未勝過原champion。達標的是**保留EN市場共同訊號＋weighted classifier個股殘差**的組合。

歸因限制：本輪stock-residual組合只用weighted classifier pool，未做完全相同架構的unweighted-stock ablation；不能把組合的提升全部歸因weighting。Native表提供family內weighting對照，但市場／個股分工與calibration也是組合的新設計。

Weights只用當次fit的training returns計算：abs、training的95% quantile cap、sqrt。每次除以自己的mean，使mean=1、sum=N，避免return單位／weight總量意外改變有效C與tree regularization尺度。Inner fit與outer full refit分別用各自的合法training資料重算cap與normalization。相同family使用相同兩個seed42 hyperparameter trials。

分類target固定`1[r>0]`。Zero return不是Up，abs／sqrt weighting可給它0權重。Probability是重加權分布下的class probability，**不是**expected return，也不必等於真實勝率；另由較早inner日期fit的stock residual calibration換成return units。

## Up品質與年度穩定性

最高score組合總Up為6,249筆，原模型6,197筆，只多52筆。它新增4,034筆Up，這些股票的平均realized return約`+0.000494`；移除3,982筆原Up，其平均return約`-0.000178`。改善主要是重新選擇股票／日期，而非強迫增加Up或降低threshold。

Precision仍低於50%，但獲利與虧損幅度不同，mean return可為正；本任務的主要objective仍是official score。Native中只有XGB clip95與LR sqrt的aggregate Up mean為正，兩者各自的Up mean CI仍跨0，不能誇稱已可靠辨識正期望個股。

| 模型 | 2024 score | 2025 score | 2026 score |
| --- | --- | --- | --- |
| Original EN | 0.00078695 | 0.00073491 | 0.00070903 |
| Expanded EN | 0.00089975 | 0.00073491 | 0.00077766 |
| Expanded blend score | 0.00091196 | 0.00100774 | 0.00077766 |
| Expanded blend jointA | 0.00091196 | 0.00100774 | 0.00070903 |
| Native XGB clip95 | 0.00023149 | 0.00043018 | 0.00162007 |

Native XGB clip95的好成績高度集中2026；2024／2025未超過champion。Weighted natives若看「最差年度score最高」，是LGB clip95；若看「年度score標準差最低」，是LR abs，但兩者總score都較低。穩定不等於有競爭力。

兩個blend在2024選abs-weighted XGB、weight=.25；2025選sqrt-weighted LR、weight=1。2026最高score版本選weight=0，保留expanded EN、209天全Down；jointA版本fallback原EN、82個all-Down。不能宣稱classifier在三年都有效。

## 方法與評估界線

- 沿用Top100訓練／Top50評分、504日期training窗、60日期inner窗、三年度outer folds。Preprocessor只fittraining；所有train rows必須通過date／label availability cutoff。
- LR有unweighted／abs／clip95／sqrt，LGB與XGB各有unweighted／abs／clip95，控制為每variant兩個base trials。舊unweighted／abs LR可重用，因完整凍結panel的y與`r>0`一致，且資料／params／score均已驗證。
- Inner較早半段估stock residual calibration：centered historical return對centered probability做through-origin OLS，slope限制[0,.1]；後半段選classifier、權重與regime。Base hyperparameter曾使用完整inner，因此後半段不是額外獨立test，但所有步驟都在outer之前。
- Composite保留EN每日market mean，混合EN residual與calibrated classifier residual；regime只依EN mean的正負。另測合法market Ridge forecast＋classifier residual，沒有使用test-day actual market return。
- Native cutoff永遠0.5；return composite cutoff永遠0，沒有threshold search、固定Up數或test-based weights。JointA／B以inner references作約束，不用外層683天的數字調參。
- Reporting的A/B門檻只在所有prediction產生後篩選。33個名稱有31組不同binary predictions，不能當作33個獨立發現。
- Score CI用2,000次五日moving blocks；paired CI用同日十日blocks、seed42。Up mean CI重抽每日Up return sum／Up count，保留股票內相關性。未校正多模型比較。
- 既有683天反覆研究，有model-selection bias。可用原始市場資料最晚11-17，早於本輪設計；只盤點其日期，未用額外outcomes作confirmation。沒有真正prospective結果，也沒有用11-17較多Up來選模。

## 檔案與重現

`reports/return_weighted/20261118T081447049429Z/`：

- `CONCLUSIONS.md`：簡潔結論與五個問題的回答。
- `REPORT.md`：完整33策略比較、10種weighting、所有年度、方法與限制。
- `comparison.csv`／`weighting_comparison.csv`／`yearly.csv`／`stability.csv`：全部metrics與paired comparisons。
- `up_quality.csv`／`direction_changes.csv`／`probability_bins.csv`：Up precision、Up／Down mean return、Up-return CI、方向切換與概率診斷。
- `pareto.csv`／`pareto.png`／`pareto.svg`、`up_quality.png/svg`：取捨與Up品質圖。
- `condition_A.csv`／`condition_B.csv`：達標點估計名單。
- `daily_scores.csv`／`oof_predictions.csv`：逐日／逐股票signal、probability、threshold與direction。
- `weight_audit.csv`／`fits.json`／`decisions.csv`／`selection.json`：C／tree參數、train-only caps、normalized weights、calibration與fallback。
- `leakage_audit.json`／`verification.json`／`production_validation.json`／`test_results.txt`：日期邊界、保護與測試。
- `new_files_manifest.json`：本輪完整source／生成檔案與SHA256清單。

`artifacts/return_weighted/20261118T081447049429Z/`保存reference備份、每fold完整classifier/preprocessor、probability caches、market component、stock calibration、protocol、runtime source、套件版本、input SHA及protected manifest。資料與outputs依原.gitignore，不會只靠git pull取得；隊友重跑需另外取得凍結panel與上輪合法prediction caches。

```bash
.venv/bin/python scripts/return_weighted_study.py --experiment my_weighted_run --initialize
.venv/bin/python scripts/return_weighted_study.py --experiment my_weighted_run
MPLCONFIGDIR=/tmp/weighted_plot_cache .venv/bin/python scripts/report_return_weighted.py --experiment my_weighted_run
.venv/bin/python scripts/report_return_weighted.py --experiment my_weighted_run --conclusions-only
```

沿用既有環境，沒有新增依賴或修改uv.lock。所有輸出exclusive-create；重跑必須新ID，失敗紀錄也不覆寫。Actual base fit、cached historical fit與known inference時間分開；共用preprocessing／market component另見audit，不能當作公平end-to-end benchmark。

```bash
.venv/bin/python -m pytest -q tests/test_return_weighted.py tests/test_direction_strategy.py tests/test_champion_challenger.py tests/test_team_artifacts.py tests/test_prediction_diagnostics.py tests/test_pit.py tests/test_versions.py tests/test_score_study.py
```

本輪只新增4個source檔：本文件、`scripts/return_weighted_study.py`、`scripts/report_return_weighted.py`、`tests/test_return_weighted.py`；未修改既有production code。

**Promotion建議：先不替換。** 將本輪策略固定後做prospective comparison；目前保存的是回測fold模型及選擇規則，尚未產生最新日期可直接接入production的ensemble bundle，也未啟動每日prospective工作。
