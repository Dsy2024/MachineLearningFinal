# ElasticNet champion／challenger 實驗

研究本身不會 promotion，也不會改 production pointer、config、既有 reports 或 submissions。研究預設載入指定的 ElasticNet `20261117T030517766789`，SHA256 為 `60a4dc44e17de06f737cc498044e67d333391906f10928c6f4f714113299355b`。Joblib 內含 fitted imputer、StandardScaler、stock OneHotEncoder、ordered feature schema、模型與參數；不是只有 coefficients。

實驗完成後，使用者明確要求將 `artifacts/models/current.json` 改為 champion；目前正式 pointer 已指向上述 ElasticNet，使用相對檔名與 SHA256。先前的 ExtraTrees 模型保留，舊 pointer 備份及切換紀錄在 `artifacts/models/pointer_history/`。各舊實驗的原始保護清單不改，另以 `authorized_pointer_change.json` 記錄本次授權的 before/after SHA；保護檢查只允許這筆指標變更，並再次驗證它確實指向原 champion。沒有升級任何 challenger，其他正式設定與 submissions 未變。

## 本次實際結果

683 個相同評分日期，原逐 fold 選參數 recipe 完整重現：方向差異 0，raw 最大差異 `7.61e-14`。原 fitted champion 重播 50 股票 raw 最大差異 `2.17e-19`。本次驗證的 champion accuracy 是 54.52%；先前參考的 54.89% 來自不同既有結果，不能混用。

| 策略 | Official score | Accuracy | All-Down 天數 |
| --- | --- | --- | --- |
| Champion／A 原流程 | 0.00074535 | 54.52% | 385／683 |
| B 擴大 ElasticNet grid，inner 選參數 | 0.00080615 | 55.22% | 548／683 |
| C Ridge grid，inner 選參數 | 0.00062014 | 53.73% | 213／683 |

B 對 champion 的 paired delta 是 `+0.00006080`，十日 block bootstrap 95% CI 為 `[-0.00033060, 0.00036582]`，跨 0，結論 **inconclusive，保留 champion**。B 的小幅改善並非因為比較常預測 Up；其 Up 比例更低，2026 選到較強的 L1，該 fold 是零係數模型。B 在 2024／2026 改善、2025 相同；Ridge 較能區分股票但 official score 較差。

固定 current l1，降低 alpha×[1,.5,.2,.1,.05]，最後模型非零數依序是 `[4,15,59,84,124]`；B 最終 inner winner (alpha×.1、l1=.2) 為 212 個非零，11-17 的診斷是 29 Up／21 Down。這不代表可以升級；其固定參數的歷史 score 反而低於原逐 fold 選模 recipe。原負截距與 train target mean 相同，KKT／scaling／threshold 沒有發現 bug，不能將 sparsity 直接當作主要績效問題。

完整逐候選表、年度取捨、來源新鮮度與各項統計請讀同 ID 的 `REPORT.md`、`CONCLUSIONS.md`、`comparison.csv`。未執行 optional D dedup，沒有更改原 feature pipeline。

完成的實驗結果與完整比較表放在 `reports/champion_challenger/20261118T030000Z/`；模型、資料與完整保護清單位於 `artifacts/champion_challenger/20261118T030000Z/`。這兩個目錄遵循原本 `.gitignore`，不會僅靠 git pull 自動取得。隊友需要連同該實驗目錄取得模型；既有 final-model ZIP 分享方式仍可使用。

## 載入與驗證

在專案根目錄執行，環境沿用專案既有 `.venv`／`uv.lock`，沒有新增依賴。

```bash
.venv/bin/python scripts/champion_challenger.py verify --experiment 20261118T030000Z
```

這會檢查既有 artifacts/reports/submissions/config 的 SHA256，並直接使用備份 champion 重算原 50 支股票的 raw signals 和 directions。允許的浮點誤差是 `1e-12`，分類結果必須完全相同。registry 的 champion SHA 也必須符合。

下列命令只重播 **2026-11-17 已保存的相同 inference inputs**，輸出有 raw prediction 的研究 CSV，並不是重新下載當天資料或產生未來日期的正式 submission。

```bash
.venv/bin/python scripts/champion_challenger.py predict \
  --experiment 20261118T030000Z \
  --output artifacts/champion_challenger/20261118T030000Z/replayed_champion.csv

.venv/bin/python scripts/champion_challenger.py predict \
  --experiment 20261118T030000Z \
  --candidate elastic_x0.1_l1_0.588793 \
  --output artifacts/champion_challenger/20261118T030000Z/replayed_challenger.csv
```

省略 `--candidate` 永遠選 champion；明確傳 `--candidate champion` 即回到原模型。沒有 activation 或 promotion 子命令，不會留下全域切換狀態。輸出必須位於該 experiment 內，而且每次必須使用不存在的檔名。

Python 直接載入：

```python
import joblib
import pandas as pd
from pathlib import Path
root = Path('artifacts/champion_challenger/20261118T030000Z')
bundle = joblib.load(root / 'champion/00_20261117T030517766789.joblib')
model = bundle['models']['elastic']
columns = bundle['features'] + ['stock_id']
frame = pd.read_csv(root / 'champion/03_features.csv', dtype={'stock_id': str})
# frame 必須是同一 feature pipeline 建立的合法 inference rows。
raw = model.predict(frame[columns])
direction = (raw > 0).astype(int)
```

先執行 `verify` 驗證 SHA，再載入可信來源的 joblib。Challenger 路徑與 SHA 在獨立 `challengers.json`；這不會取代 champion 的 registry。

## 重跑新實驗

```bash
.venv/bin/python scripts/champion_challenger.py init --experiment my_new_experiment
.venv/bin/python scripts/champion_challenger.py run --experiment my_new_experiment
.venv/bin/python scripts/summarize_challengers.py --experiment my_new_experiment
```

`init` 先備份固定 champion 和舊 prediction evidence、建立保護清單。`run` 拒絕重複啟動相同 ID，即使先前失敗也保留失敗紀錄，改用新 ID。每次保存 runtime source、lock SHA、candidate grid、raw source hashes、selection、leakage audit 與完整 OOF rows。實驗耗時取決於機器，請讓程序完成。不同硬體的計時數值不要求相同。

需要重用完全相同的凍結資料時，可以在新 ID 的 `run` 加 `--reuse-data-from 20261118T030000Z`；程式會檢查 champion／config／schema 一致，複製 panel 並記錄 SHA256，所有模型仍重新 fit。`summarize_challengers.py` 產生診斷與完整 REPORT，也拒絕覆寫已存在的報告。

## 比較規則與資料限制

所有新候選使用同一套 Top100 訓練、Top50 評分、504 交易日訓練窗、三個年度 outer folds、60 日 chronological inner validation、train-only imputation/scaling/encoding。A 使用原本 seeded search 的兩組參數；B 與 C 各自只依 inner official score 選參數。固定參數各組也輸出完整結果，不能用 outer 排名回頭改 inner winner。家族的搜尋預算不同，報告會列明；沒有將 outer 最佳固定候選宣稱成可部署的選模策略。

原始 906-feature cache 與原 version store 不在本機。研究以保存的 source manifest 做 SHA256 配對，只匯入相同 bytes（排除不參與訓練的 submission 範本），使用現有 field validation／bounded freshness feature pipeline 重建。沒有將今天的匯入時間偽造為過去 first_seen。歷史仍是 2／3／4 日保守延遲假設，沒有原發布時間／價格修訂版本可證明真正歷史 PIT。重建是否重現原 OOF，請看 `reference_parity.json`，不能只憑欄位數相同推論資料完全相同。

所有評估止於 2026-11-16；11-17 只讀原先保存的 inference feature rows 做 diagnostics。`training_end` 是可用 label 的截止，不是 inference feature 的截止。原 fitted champion 不能拿來直接對自己曾訓練過的歷史日期做 OOS 宣稱；比較使用每個 outer fold 的 training-only 重訓 recipe，以及既有保存的 fold OOF。

此歷史區間已被多次研究過，新 grid 也根據現在知道的 champion 參數設計；它是探索性比較，不是未曝光的 independent test。CI 未修正多候選比較。Official score 比 accuracy、Up 比例或非零係數數量更重要；CI 跨 0 或跨年份不穩定時保持 champion。就算結果較好，也需另行明確批准才可 promotion，建議先固定候選做未來日期的 prospective 評估。

## 結果檔案

- `comparison.csv`：所有候選、A/B/C inner 選模策略、原保存 champion OOF 的 official score、accuracy、daily mean/median/std、positive/worst day、all-Down/Up、Up 比例、signal 分布、bootstrap CI 與對 champion 配對差異。
- `daily_scores.csv`、`yearly.csv`：相同日期的比較、年度穩定性與每日 Up 比例。
- `fits.csv`：每 fold 的參數、inner score、非零數、截距、target mean、訓練／前處理／推論時間。前處理在同一 split 共用；計時欄位分開，不能將重複列加總當總耗時。
- `final_models.csv`、`prediction_2026-11-17.csv`：最後診斷模型的非零數與 50 股票 raw／threshold／direction／feature values／source dates／age／NaN／inf，回歸不提供 probability。
- `selection.json`、`leakage_audit.json`、`reference_parity.json`、`verification.json`：inner winner、日期邊界、原 OOF 重現差異與保護檢查。

測試：

```bash
.venv/bin/python -m pytest -q tests/test_champion_challenger.py tests/test_team_artifacts.py tests/test_prediction_diagnostics.py tests/test_pit.py tests/test_versions.py tests/test_score_study.py
```

原 champion artifact 沒有跟 source 一起交付時，真實 artifact 的 smoke test 會 skip；其餘 schema、exclusive output、train-only preprocessing、日期／label cutoff、seed 重現與 production output 隔離測試仍可執行。

本次新增 source 檔案為本文件、`scripts/champion_challenger.py`、`scripts/summarize_challengers.py`、`tests/test_champion_challenger.py`。沒有修改既有 production source 或 config。生成檔案的完整清單及 SHA256 見結果目錄的 `new_files_manifest.json`。另保留 `20261118T022325920130Z`（舊範本缺失檢查停止）及 `20261118T024000Z`（Ridge None 迭代計數檢查停止）兩個失敗實驗；正式比較結果使用 `20261118T030000Z`，沒有覆寫失敗紀錄。
