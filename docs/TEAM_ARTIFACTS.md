# 共用最終模型與相同預測結果

這份流程只處理「兩邊拿到同一份最後模型，實際執行並跑出一樣的結果」。不需要原始歷史 version_store，也不需要由隊友重新訓練。

## 共享哪些東西

Git 共享程式、設定與 uv.lock；另外共享 inference ZIP：

- 原始最終 joblib bytes，包含模型、fitted imputer/scaler/stock encoder、features 與 ensemble/threshold 規則。
- 該次保存的 50 檔 features、股票順序與日期。
- 原 raw signals、CSV 與 metadata，作為重跑核對。
- 每個檔案的 SHA256；模型不依賴某台電腦的絕對路徑。

只有模型相同、但下載資料或 feature rows 不同，不能保證結果相同。此流程把兩者一起固定。接收者只讀取共享 features，沒有重新 fit 或依賴 current.json 指向另一個模型。

## 目前已準備好的檔案

- ZIP：`artifacts/team_shares/final_model_2026-11-17.zip`
- ZIP SHA256：`abca58e3af90a15469933371bd1c432da68cc04fa49d531483f4f2a387a7c303`
- 最終模型：ElasticNet `20261117T030517766789`
- 模型 SHA256：`60a4dc44e17de06f737cc498044e67d333391906f10928c6f4f714113299355b`
- 參考 CSV SHA256：`0cbe39740d7bc921663e3e201c46911cec42dd8ec94c9058af59250f0fec680b`

已在本機重跑確認 CSV hash 相同；這不是宣稱已在隊友實體電腦執行，也不表示重新提交了 11/17。

## 隊友 pull 後

從專案根目錄執行：

```bash
git pull
uv sync --frozen
.venv/bin/python scripts/team_artifacts.py import --file /path/to/final_model_2026-11-17.zip --sha256 abca58e3af90a15469933371bd1c432da68cc04fa49d531483f4f2a387a7c303
.venv/bin/python scripts/predict_shared.py --release artifacts/team/releases/abca58e3af90a15469933371bd1c432da68cc04fa49d531483f4f2a387a7c303 --date 2026-11-17 --output submissions/reproduced_2026-11-17.csv
```

匯入後直接執行共享預測，不需額外啟用或重訓。import 已存在時可以直接使用該 release；它不覆蓋同名模型。重跑要換一個 output 檔名。

`predict_shared.py` 會：

1. 驗證包內檔案、模型與日期／股票順序。
2. 檢查模型邏輯與 uv.lock 相符。
3. 用原 fitted pipeline 實際重新 predict。
4. 核對 raw signal（絕對容許差 1e-12）、方向與參考 CSV。
5. 只有全部一致，才輸出新的 CSV、`.signals.csv` 與 `.verification.json`。

`exact_csv_match: true` 表示二元提交 CSV bytes/hash 完全相同。浮點 raw signal 不承諾跨硬體 bit-for-bit 相同；若微小差異足以改變二元方向，工具也會失敗，沒有強制調整結果。它不寫回原包、不改正式模型指標、不讀當日真實答案。

## 之後每天如何共享

由一人建立當天合法 features，保存日常 prediction snapshot，再封裝：

```bash
.venv/bin/python scripts/team_artifacts.py export --metadata submissions/submission_YYYY-MM-DD.json --output artifacts/team_shares/final_model_YYYY-MM-DD.zip
```

新 ZIP 名稱須未存在。把 ZIP 及輸出的 SHA256 交給隊友；雙方 import 同一包，各自執行 `predict_shared.py`，使用相同 date 即可。

匯出必須指定 metadata，避免封裝到錯誤 current model。它不需要歷史版本庫，也不會訓練。11/17 的 features 不能改日期拿來預測 11/18；下一天需要新的 features／模板包。如果包內同日有多次保存的 inputs，需以 `--snapshot RUN_ID` 指定，工具不猜哪次最好。

ZIP 不會被 Git 自動上傳；程式碼與 README commit/push 後隊友才可 pull，模型包則透過團隊私有檔案空間另傳。joblib/pickle 只載入可信隊友的檔案。SHA256 保證傳輸一致性，不單獨證明發布者身分。

## 與每日資料管理的關係

此工具只共用最終模型與固定輸入，不再提供版本庫備份、status 或 activate。原有每日資料管理與研究仍保留，見 [DATA_MANAGEMENT.md](DATA_MANAGEMENT.md)。舊 audit 包也可由 predict_shared.py 直接重跑其保存輸入。
