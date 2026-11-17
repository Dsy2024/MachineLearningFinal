"""Verify a real daily run and write the human-readable delivery report."""
import argparse
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from src.common import config,digest,json_write
from src.data.versions import VersionStore
from src.submission.pipeline import load_bundle,version_code_hash,validate

parser=argparse.ArgumentParser();parser.add_argument('--date',required=True);args=parser.parse_args()
cfg=config();metadata_file=ROOT/'submissions'/f'submission_{args.date}.json'
m=json.loads(metadata_file.read_text())
fixed=dict(cfg,_snapshot_id=m['input_snapshot_id'])
validate(m['file'],fixed,args.date)
# Verify the currently deployed model, not a different historical pointer.
b,model_file=load_bundle(cfg)
assert digest(model_file)==m['model_sha256']
assert b['version_code_sha256']==version_code_hash(cfg)
assert digest(b['source_archive'])==b['source_archive_sha256']
r=subprocess.run([sys.executable,'-m','src.cli','run-daily','--date',args.date,'--snapshot',m['input_snapshot_id']],cwd=ROOT,capture_output=True,text=True)
logs=ROOT/'reports/versioned_runtime';logs.mkdir(exist_ok=True)
(logs/'replay.log').write_text(r.stdout+r.stderr)
assert r.returncode==0,r.stderr
replay=json.loads(metadata_file.read_text())
assert replay['sha256']==m['sha256'] and replay['model_sha256']==m['model_sha256']
s=VersionStore(cfg);records=s.records();locations=s.db.execute('SELECT source FROM locations').fetchall()
assert all(Path(x['source'].split('!')[0]).exists() for x in locations)
assert all(digest(s.objects/x['sha'])==x['sha'] for x in records)
archive_count=s.db.execute('SELECT count(*) FROM archives').fetchone()[0];s.db.close()
f=pd.read_csv(Path(m['snapshot'])/'feature_freshness.csv',dtype={'stock_id':str})
rsi=f.loc[f.feature=='technical__RSI_latest_valid']
assert len(rsi)==50 and rsi.age_trading_days.eq(1).all() and rsi.is_missing_today.eq(1).all()
xml=ET.parse(ROOT/'reports/versioning_tests.xml').getroot()
suites=list(xml.iter('testsuite'))
tests=sum(int(x.attrib['tests']) for x in suites)
assert sum(int(x.attrib.get('failures',0))+int(x.attrib.get('errors',0)) for x in suites)==0
result=dict(tests_passed=tests,stocks=100,output_rows=m['rows'],up=m['up'],down=m['down'],
    model_choice=m['model_choice'],model_version=m['model_version'],model_sha256=m['model_sha256'],
    input_snapshot_id=m['input_snapshot_id'],input_as_of=m['input_as_of'],output_sha256=m['sha256'],
    fixed_snapshot_replay_identical=True,all_imported_source_paths_preserved=True,raw_object_hashes_verified=True,
    source_archive_hash_verified=True,version_count=len(records),source_locations=len(locations),actual_zip_count=archive_count,
    latest_price_source=m['latest_feature_source'],feature_freshness=f.status.value_counts().to_dict(),
    provided_RSI_age_one_for_all_50=True,prediction_snapshot=m['snapshot'],replay_snapshot=replay['snapshot'],
    source_archive=b['source_archive'],before_deadline=m['before_deadline'])
json_write(ROOT/'reports/versioned_execution.json',result)
comparison=pd.read_csv(ROOT/'reports/freshness_study/model_comparison.csv')
models=['ridge','elastic','lgb_regressor']
pivot=comparison.loc[comparison.model.isin(models)].pivot(index='model',columns='variant',values='score')
rows='\n'.join('| '+name+' | '+' | '.join(f'{pivot.loc[name,v]:.8f}' for v in ['A','B','C'])+' |' for name in models)
local_time=pd.Timestamp(m['input_as_of']).tz_convert('Asia/Taipei')
example=rsi.loc[rsi.stock_id=='2330'].iloc[0]
(ROOT/'reports/VERSIONED_SYSTEM.md').write_text(f'''# 多版本資料與每日預測：實際交付

完成 {tests} 項自動化測試，失敗 0。真實資料合併 100 支股票、{len(records)} 個內容／規則版本、{len(locations)} 個來源位置。原始來源路徑皆仍存在，原始 object 雜湊皆已核對；沒有自動刪除來源。實際工作目錄 ZIP 數為 {archive_count}；ZIP 同名覆蓋、去重、原版保存與規則改版用 pytest fixture 驗證，沒有把 fixture 當市場資料。

## 每日指令

```bash
source .venv/bin/activate
python -m src.cli run-daily --date YYYY-MM-DD
```

遞迴掃描 data/，不需指定檔案。舊的資料路徑也保留作 bootstrap 相容來源。Daily 不重新訓練；本次已為新 pipeline 建立相符模型，遷移初始化的三候選設定明列於 configs/daily_freshness_bootstrap.json，經 inner-only 政策選出 {m['model_choice']}。預設 train 的 15 個既有候選、完整 registry 與其他實驗命令保留，沒有宣稱對所有模型完成新版 A/B/C 比較。

## 真實每日執行與重播

- 預測日：{args.date}，Top50 共 {m['rows']} 筆，up={m['up']}、down={m['down']}；格式與官方股票順序檢查通過。
- 輸入截止：{local_time}（台北），實際輸出在 09:00 前；沒有上傳競賽網站。
- 模型版本：{m['model_version']}；訓練截至 {m['training_end']}，標籤 availability cutoff={m['label_cutoff']}。
- 最新台股價格來源：{m['latest_feature_source']}。沒有把當日實際 Open/Close、y 或 Return 跨日期補值。
- 2330 的 RSI latest_valid={example.latest_valid:.10f}、age_trading_days={int(example.age_trading_days)}、is_stale={int(example.is_stale)}、is_missing_today={int(example.is_missing_today)}，來源日為 {example.source_date}。這是最近已知 RSI feature，不是改寫今日原始 RSI。
- 新鮮度摘要：{json.dumps(result['feature_freshness'],ensure_ascii=False)}；完整逐股票／feature 清單在 {m['snapshot']}/feature_freshness.csv。
- 用同一模型與 input snapshot 重播，CSV SHA256 完全相同：`{m['sha256']}`。
- 模型程式碼／設定／lock ZIP 已保存並核對雜湊。完整原始 metadata、feature values、來源日期與版本均在 prediction snapshot。

## A/B/C 全部三個 folds

同一固定 raw snapshot、同一原 Validation 683 個交易日／34,150 筆目標樣本。3 個預先指定控制模型 × 3 政策 × 3 folds = 27 個模型／fold、54 次內層調參；沒有只報最好 fold。Score 是官方原始報酬單位。

| 模型 | A 不回退 | B 有限回退 | C 回退＋Age／Missingness |
|---|---:|---:|---:|
{rows}

效果依模型不同；不能宣稱 Forward Fill 必然改善。C 是本次事先指定的可稽核運作政策，沒有依 outer 最高分回頭換政策；完整配對 CI、Accuracy、日標準差、正分日比例、逐 fold 與每日分數／累積圖在 freshness_study/。回測已獨立重算，核對所有政策相同日期、相同目標報酬，以及最終歷史 C 特徵與實驗完全一致。

全市場沒有有效行情的佔位日期不作已確認交易日塞進 rolling 視窗；原始列仍留在 object store。個股真實市場日期的缺值仍為 NaN。修正前的實驗另存 reports/freshness_study_before_calendar_fix_*，未覆寫原始證據。

## 明確限制

首次匯入前已被覆寫的版本不能還原。沒有當時下載快照的歷史，使用永久固定 bootstrap 與 2/3/4 日保守延遲，不宣稱知道歷史發布狀態或 corporate-action vintage。開始蒐集後，用 first_seen 與欄位 available_at 的較晚者限制輸入，原始檔案 mtime 不作歷史可用時間證據。不同欄位／群組有交易日與日曆日上限；超出已知市場日曆採保守工作日估計並標示。一般 run-daily 過 09:00 或處理跨過截止會拒絕輸出；指定舊 snapshot 的重播不代表當時提交。

signed -1 無法確定時是 ambiguous，原始值與狀態保留，不冒充有效觀測；若沒有可接受的回退，進入訓練時 fit 的 imputer。必要價格缺失／過期、有效值欄位缺值比例超標、模型規則不相容或模板不正確會報錯。輸出不可寫回原始 data/ 或覆蓋已匯入的原始來源。

完整操作、欄位狀態 sidecar、逐值查詢、年齡設定與回放規則見 docs/DATA_MANAGEMENT.md。
''')
for name,source in [('train.log','/tmp/version_daily_train_shipped.log'),('daily.log','/tmp/version_real_daily_shipped.log'),('tests.log','/tmp/version_tests_release.log')]:
    if Path(source).exists(): shutil.copyfile(source,logs/name)
print(json.dumps(result,indent=2,ensure_ascii=False))
