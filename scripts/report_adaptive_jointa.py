"""Supplement a completed causal replay with warmup/switch attribution."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.adaptive_jointa_study import verify_guard,SOURCE,SOURCE_NAMES,table
from src.shadow.adaptive_jointa import CONFIGS


def report(experiment):
    folder=ROOT/'reports/adaptive_jointa'/experiment
    files=['warmup_diagnostics.csv','switch_signal_changes.csv','compute_cost.csv','CONCLUSIONS.md','prospective_status.json']
    if any((folder/p).exists() for p in files):raise FileExistsError('Supplement already exists')
    verify_guard(ROOT/'artifacts/adaptive_jointa'/experiment)
    logs=pd.read_csv(folder/'decision_log.csv',parse_dates=['date'])
    daily=pd.read_csv(folder/'daily_scores.csv',parse_dates=['date'])
    x=pd.read_csv(folder/'comparison.csv');years=pd.read_csv(folder/'yearly.csv')
    base=daily.loc[daily.model.eq('annual_strict')].set_index('date')
    records=[]
    for model,g in logs.groupby('model'):
        rows=daily.loc[daily.model.eq(model)].set_index('date')
        for cold in [True,False]:
            dates=g.loc[g.inner_validation_score.isna().eq(cold),'date']
            p,b=rows.loc[dates],base.loc[dates]
            records.append(dict(model=model,coldstart=cold,days=len(p),score=float(p.score.mean()),
                strict_same_dates_score=float(b.score.mean()),paired_delta=float((p.score-b.score).mean()),
                all_down_days=int(p.up.eq(0).sum()),strict_same_dates_all_down=int(b.up.eq(0).sum()),
                fallback_days=int(p.fallback.sum())))
    cold=pd.DataFrame(records);cold.to_csv(folder/'warmup_diagnostics.csv',index=False)
    source=pd.read_csv(SOURCE,dtype={'stock_id':str},parse_dates=['date'])
    changes=[]
    for event in logs.loc[logs.scheduled_switch].itertuples():
        same=source.loc[source.date.eq(event.date)]
        old=same.loc[same.model.eq(SOURCE_NAMES[event.previous_strategy])].sort_values('stock_id')
        new=same.loc[same.model.eq(SOURCE_NAMES[event.selected_strategy])].sort_values('stock_id')
        np.testing.assert_array_equal(old.stock_id,new.stock_id)
        changes.append(dict(date=event.date,model=event.model,previous=event.previous_strategy,
            selected=event.selected_strategy,direction_changes=int(np.sum(old.pred.to_numpy()!=new.pred.to_numpy()))))
    pd.DataFrame(changes).to_csv(folder/'switch_signal_changes.csv',index=False)
    costs=[]
    for model,config in CONFIGS.items():
        row=x.loc[x.model.eq(model)].iloc[0]
        costs.append(dict(model=model,selector_seconds=row.selector_seconds,
            cached_signal_routing_seconds=row.cached_signal_routing_seconds,
            new_training_seconds=0.,new_model_inference_seconds=0.,
            scheduled_full_refit_epochs_if_future_study=sum(int(np.ceil(n/config['interval'])) for n in [241,233,209]),
            actual_model_epochs=3))
    cost=pd.DataFrame(costs);cost.to_csv(folder/'compute_cost.csv',index=False)
    status=dict(status='DO_NOT_ADD_ADAPTIVE_SHADOW_YET',reason='All 10 selector-only candidates have lower score and more all-Down than Frozen JointA.',
        production='Original ElasticNet unchanged',primary_shadow='Frozen JointA Strict unchanged',
        secondary_research='Soft Blend unchanged',adaptive_shadow_registered=False,
        prospective_predictions_created=0,automatic_promotion=False)
    with (folder/'prospective_status.json').open('x') as f:json.dump(status,f,ensure_ascii=False,indent=2)
    y=years.pivot(index='model',columns='year',values='score').reset_index();y.columns=list(map(str,y.columns))
    text='''# Adaptive JointA：結論與額外診斷

**沒有新候選同時改善Score與全Down；本輪10個adaptive selector甚至全部被Frozen JointA同時支配。保留Production Original EN、Primary Shadow Frozen JointA與Secondary Research Soft Blend，不新增Adaptive Shadow，不promotion。**

這只否定本輪預先固定的selector-only設定，不能推論完整rolling retraining一定無效。完整模型重訓、調參與候選內部weights的rolling更新尚未執行。

## 比較

'''+table(x[['model','score','accuracy','all_down_days','fallback_days','scheduled_switches','paired_ci_low','paired_ci_high']])+'''

## 年度

'''+table(y)+'''

每40日review／40日validation的adaptive點估計最高，但2024與2025都不如Strict，2026則較好；不是跨年度穩定改善。窗口20/40/60/120沒有單調改善：短窗口更快反應但容易追逐近期噪音，長窗口增加同版本歷史的等待期。

## 資料不足等待期

'''+table(cold)+'''

Coldstart定義為尚無完整requested validation window，或等待下一次scheduled review；不是刪除這些日期後重算主結果。所有主表仍保留同683日期。W40／interval20有180個coldstart日，W120／interval20達420日；這是本輪為避免跨模型版本錯用validation所選擇的保守成本。全Down增加不全是coldstart，active期間的同日期差異也另列；不得在看到結果後把coldstart換成其他fallback並宣稱原實驗成功。

Hysteresis只有1次scheduled switch（另1次年度reset策略名稱變更），平均策略持有227.7日，大量保留original，並未提高分數。切換成功率是相對當時incumbent之後10日的描述性比較，不是相對Strict，也不包括全部等待期與整段持有期；不能用平均switch後delta取代整體Score。

Regime selector在high-vol與low-vol都不如Strict。其market volatility及median threshold完全由當時已公布的過去returns建立，沒有使用當日市場報酬或全期切點；結果差不是由故意加入future regime資訊改善的假象。

## 額外計算成本

'''+table(cost)+'''

本輪每策略在全部683日的selector計算約1秒，cached routing另計；整輪wall time約22秒（含資料I/O、評估、bootstrap等）。沒有新的ML模型training或inference calls。若完整每40/20/10日重訓，scheduled epochs分別19/36/70次，相對目前3年度epochs；這只是呼叫次數，不是可保證的時間倍數，完整fit時間需要另量。

## Prospective整合界線

現有每日prepare會產生新模型epoch，不能直接把本研究要求「同一epoch完整20–120日驗證」的selector接上每日新模型，否則歷史永遠不足。要做prospective，需先另行固定候選模型池的refresh schedule，或對每次新池建立合法held-out／prequential validation；不能對新模型在已用來fit的舊訓練日期計分後冒充OOF。由於本輪adaptive沒有優勢，目前優先保留既有兩條shadow／production流程，不增加每日fit負擔。

## 可重現與保護

先執行`.venv/bin/python scripts/adaptive_jointa_study.py --experiment NEW_UNIQUE_ID`，再執行`.venv/bin/python scripts/report_adaptive_jointa.py --experiment NEW_UNIQUE_ID`。所有輸出exclusive-create；原始run的protocol、input receipts與source snapshots已保存。v1已完成相同選擇，但報告merge遇到date字串／datetime dtype錯誤；v2只修正輸出dtype並加入計時，未修改selector或設定，兩者全部predictions、決策結果一致，保留失敗run。

683天已曝光多次，CI未校正多重比較。Historical點估計不是prospective proof；實際歷史資料發布／修訂vintage不可還原，availability沿用先前保守假設。完整CSV、原始raw signals、逐日時間cutoff與model epoch log均保存，所有評估沒有改寫當時的decision。
'''
    with (folder/'CONCLUSIONS.md').open('x') as f:f.write(text)
    print(cold.to_string(index=False));print(folder/'CONCLUSIONS.md')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);v=p.parse_args()
    if Path(v.experiment).name!=v.experiment or v.experiment in ['.','..']:raise ValueError('Invalid experiment ID')
    report(v.experiment)
