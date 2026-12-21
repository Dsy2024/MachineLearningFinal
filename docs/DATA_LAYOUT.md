# 本機資料命名與舊路徑對照

資料夾依檔案內涵蓋的資料日期命名，**不是下載日期或可取得時間**。真正的首次讀取時間仍由 version store 記錄。

| 舊路徑 | 新路徑 | 內容 |
| --- | --- | --- |
| `data/data/` | `data/history/` | 2020-01-02 至 2026-08-31 的歷史資料 |
| `data/data 2/` | `data/releases/2026-11-16/` | 2026-09-01 至 2026-11-16 |
| `data/data 3/` | `data/releases/2026-11-17_01_partial/` | 列到11/17，但所有股票的有效開收盤行情只到11/16 |
| `data/data4/` | `data/releases/2026-11-17_02_complete/` | 含11/17有效開收盤行情 |
| `data/data5/` | `data/releases/2026-11-18/` | 含11/18有效開收盤行情 |

`complete` 指本次檢查的開收盤行情完整，不保證其他每個欄位都有效。個別 feature 的來源日期及有效性仍以 freshness／provenance 為準。

保留 `data/data -> history` 相對符號連結，供既有 config 與 frozen recipe 的舊 sources 路徑使用。這不是另一份資料；VersionStore 依 resolved path 去重。`fin_pred_data/`、`data/incoming/` 維持原狀。

原CSV／JSON檔名、內容及mtime不變；已核對508個搬移檔案，並確認掃描到的608個候選檔案，其內容與優先順序完全相同。沒有修改config、模型、recipe、seal、舊snapshot、舊報告或submission。歷史紀錄中的舊來源路徑保留原樣，可依上表對照。

之後的新資料放入 `data/releases/` 下新的資料夾。若同一天有多批，使用 `_01`、`_02` 等區分，不覆寫已保存版本。程式會遞迴掃描；放入後及時執行：

```bash
.venv/bin/python -m src.cli ingest-data
```

尚不確定資料涵蓋日期時，可用 `downloaded_YYYY-MM-DD_序號` 命名，但需明確區別它代表下載日期，不能把資料夾名稱當作可用時間證明。
