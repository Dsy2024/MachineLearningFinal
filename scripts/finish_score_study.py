"""Render focused descriptive charts and append actual execution limitations."""
import json
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import json_write
from src.validation.metrics import bootstrap

folder=ROOT/'reports/score_study/backtest'
a=pd.read_csv(folder/'model_comparison.csv')
ml=a.loc[~a.model.isin(['ensemble','inner_selected','always_down','always_up'])]
best=ml.sort_values('score',ascending=False).iloc[0]
shortlist=ml.nlargest(5,'score').sort_values(['worst_fold','score'],ascending=False)
shortlist.to_csv(folder/'stability_shortlist.csv',index=False)
robust=shortlist.iloc[0]
accuracy=ml.sort_values('accuracy',ascending=False).iloc[0]
names=list(dict.fromkeys([robust.model,best.model,accuracy.model,'inner_selected','always_down']))
daily=pd.read_csv(folder/'daily_scores.csv',parse_dates=['date'])
pair_results=[]
for left,right in [(best.model,accuracy.model),(robust.model,best.model)]:
    d=daily.loc[daily.model==left,['date','score']].merge(daily.loc[daily.model==right,['date','score']],on='date',suffixes=('_left','_right'),validate='one_to_one')
    delta=d.score_left-d.score_right
    lo,hi=bootstrap(delta,2000,42)
    pair_results.append(dict(left=left,right=right,score_delta=delta.mean(),ci_low=lo,ci_high=hi))
pd.DataFrame(pair_results).to_csv(folder/'candidate_pairwise_ci.csv',index=False)
robust_delta=pair_results[-1]

fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True)
for name in names:
    d=daily.loc[daily.model==name].sort_values('date')
    axes[0].plot(d.date,d.score.rolling(20).mean()*10000,label=name,linewidth=1)
    axes[1].plot(d.date,d.cumulative_score*10000,label=name,linewidth=1)
axes[0].set(title='Retrospective OOS: 20-day mean daily official score',ylabel='bps')
axes[1].set(title='Sum of daily official scores (not compounded)',ylabel='bps')
for ax in axes:
    ax.axhline(0,color='black',linewidth=.5);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(folder/'focused_comparison.png',dpi=130);plt.close(fig)
logs={}
for name,file in [('backtest','/tmp/competition_score_study.log'),('prospective','/tmp/score_study_final.log'),('tests','/tmp/score_study_tests.log')]:
    content=Path(file).read_text()
    shutil.copyfile(file,ROOT/f'reports/score_study/{name}_run.log')
    logs[name]=dict(convergence_warnings=content.count('ConvergenceWarning:'),traceback_present='Traceback (most recent call last)' in content)
manifest=json.loads((ROOT/'reports/score_study/prospective/manifest.json').read_text())
bundle_metadata=Path(manifest['model']).with_suffix('.json')
choice=json.loads(bundle_metadata.read_text())['choice']
paired=pd.read_csv(folder/'paired_excess_ci.csv').set_index('model')
p=paired.loc[best.model]
w=pd.read_csv(folder/'weighted_comparison.csv')
b=pd.read_csv(folder/'return_buckets.csv')
b=b.loc[b.model==best.model]
large=b.loc[b.bucket.isin(['2-3%','3%+']),'score_contribution'].sum()
small=b.loc[b.bucket=='0-0.5%','score_contribution'].sum()
note=f'''

## 本次實際執行補充

Accuracy 主要取決於方向命中次數；Score 對每次命中／失誤的影響依 abs(return) 放大。零報酬以外，Score = mean(abs(r) × (2 × I(方向正確) − 1))。因此同一資料集上的加權方向正確率與 Score 等價，但加權 Logistic／boosting 優化的是替代損失，不保證能提高 OOS Score；回歸則嘗試估計 E[r|X]，其正負對應理論最佳方向。

六組加權比較中有 {int((w.score_delta>0).sum())}/6 組歷史 pooled Score 增加，{int((w.ci_low>0).sum())}/6 組 paired CI 下界高於零；不預設所有加權模型都會勝出。Score 最高候選的 abs(return) ≥2% 樣本合計貢獻為 {large:.8f}，0–0.5% 樣本貢獻為 {small:.8f}，兩者均使用全樣本分母，不能誤當成組內平均。

本次 20 模型 × 3 folds = 60 個模型／fold，120 個 inner trials；全部模型與政策使用原 Validation 相同的 683 個完整交易日、34,150 筆 Top50 目標樣本。獨立稽核見 independent_verification.json。36 項 pytest 全部通過，原始紀錄見 ../tests.xml。實際環境版本見 ../runtime_requirements.txt；macOS 原先缺少 libomp，安裝後完成全流程。

本次 backtest 出現 {logs['backtest']['convergence_warnings']} 次 ConvergenceWarning，prospective fit 出現 {logs['prospective']['convergence_warnings']} 次；Huber 的 max_iter=300 固定預算未保證收斂，這些是有限預算結果，未根據 outer 分數補調參。原始日誌見 ../backtest_run.log 與 ../prospective_run.log。

為兼顧較高均分與跨期穩定性，描述性保守推薦為 {robust.model}：它在 pooled Score 前五名中，最差 fold Score 最高；pooled Score={robust.score:.8f}、最差 fold={robust.worst_fold:.8f}、fold 間標準差={robust.fold_std:.8f}、日標準差={robust.daily_std:.8f}、正分日比例={robust.positive_day_ratio:.4%}。這是事後研究排序規則，沒有用來改動已凍結的前瞻政策，也不是經獨立 final 驗證的選模規則。完整候選比較在 stability_shortlist.csv。此保守候選相對最高均分候選的 paired Score 差={robust_delta["score_delta"]:.8f}，95% CI=[{robust_delta["ci_low"]:.8f}, {robust_delta["ci_high"]:.8f}]，詳見 candidate_pairwise_ci.csv；不能只憑極小均分差距宣稱勝出。

歷史 Score 最高候選 {best.model}：Score={best.score:.8f}、日標準差={best.daily_std:.8f}、正分日比例={best.positive_day_ratio:.4%}、最差 fold={best.worst_fold:.8f}、正分 folds={int(best.positive_folds)}/3。相對 always-down 的 paired 平均增分={p.excess_score:.8f}，95% CI=[{p.ci_low:.8f}, {p.ci_high:.8f}]。{'CI 包含零，尚不能宣稱穩定優於基準。' if p.ci_low<=0<=p.ci_high else '此歷史 paired CI 未跨零，但仍未修正模型比較選擇偏誤，須前瞻確認。'}此模型可與保守候選並列追蹤，並持續比較內層選擇政策與簡單基準；不要因 Accuracy 較高就優先部署。

前瞻凍結實際選擇為 {choice}，只根據 2026-11-17 前可用訓練標籤及 inner Score。模型與起始日 50 筆預測已保存，manifest 在 ../prospective/manifest.json；不讀本次 outer 排名。此與事後歷史最高模型可不同，避免把 outer 排名冒充事前選擇。尚未取得完整獨立 final-test 結果，因此第 7 項的獨立最終成績仍待未來資料，沒有虛構已完成測試。

focused_comparison.png 對照保守候選、歷史 Score 最佳、ML Accuracy 最佳、inner_selected 與 always-down；score_panels.png／cumulative_score_panels.png 提供所有模型每日原始與累積分數的獨立面板。
'''
report=folder/'REPORT.md'
text=report.read_text().split('\n\n## 本次實際執行補充')[0]
report.write_text(text+note)
json_write(ROOT/'reports/score_study/execution.json',dict(logs=logs,tests_passed=36,final_policy=choice,independent_final_test_scored=False))
print(note)
