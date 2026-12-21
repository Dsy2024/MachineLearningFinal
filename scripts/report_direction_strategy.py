"""Report one completed frozen study; no tuning, model switching or rewrites."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import hashlib

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('study',ROOT/'scripts/direction_strategy_study.py')
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)


def table(frame):
    def fmt(v):
        if isinstance(v,(float,np.floating)):return f'{v:.8g}'
        return str(v).replace('|','/')
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
                      ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def plot_unique(experiment):
    root=ROOT/'reports/direction_strategy'/experiment
    x=pd.read_csv(root/'comparison.csv');p=pd.read_csv(root/'pareto.csv').drop_duplicates(['score','all_down_ratio']).copy()
    refs=x.set_index('model')
    for i,row in p.iterrows():
        if abs(row.score-refs.loc['original_zero','score'])<1e-12 and row.all_down_days==385:p.loc[i,'model']='original_zero'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,7))
    ax.scatter(x.all_down_ratio*100,x.score*10000,color='0.65',alpha=.65,s=25,label='All evaluated policies')
    p=p.sort_values('all_down_ratio');ax.plot(p.all_down_ratio*100,p.score*10000,'o-',color='seagreen',label='Observed Pareto frontier')
    for _,row in p.iterrows():ax.annotate(row.model,(row.all_down_ratio*100,row.score*10000),xytext=(4,7),textcoords='offset points',fontsize=7)
    for name,color in [('original_zero','firebrick'),('expanded_zero','royalblue')]:
        row=refs.loc[name];ax.scatter(row.all_down_ratio*100,row.score*10000,s=180,marker='*',color=color,label=name)
        ax.axhline(row.score*10000,color=color,linestyle='--',linewidth=.7)
    ax.axvline(385/683*100,color='0.5',linestyle='--',linewidth=.7)
    ax.set(xlabel='All-Down days (%)',ylabel='Official score (basis points per stock-day)',title='Retrospective Pareto frontier — no policy meets both objectives')
    ax.grid(alpha=.15);ax.legend(fontsize=8);fig.tight_layout()
    for suffix in ['png','svg']:
        with (root/f'pareto_unique.{suffix}').open('xb') as f:fig.savefig(f,format=suffix,dpi=160)
    plt.close(fig)


def explain(experiment):
    root=ROOT/'reports/direction_strategy'/experiment
    if (root/'CONCLUSIONS.md').exists():raise FileExistsError('Conclusions already exist')
    pred=pd.read_csv(root/'oof_predictions.csv',usecols=['date','stock_id','model','pred','realized_return'],dtype={'stock_id':str})
    base=pred.loc[pred.model.eq('original_zero')].sort_values(['date','stock_id'])
    r=base.realized_return.to_numpy();bp=base.pred.to_numpy();groups={};changes=[]
    for name,part in pred.groupby('model'):
        p=part.sort_values(['date','stock_id'])
        np.testing.assert_array_equal(p[['date','stock_id']],base[['date','stock_id']])
        decision=p.pred.to_numpy();up=(bp==0)&(decision==1);down=(bp==1)&(decision==0)
        row=dict(model=name,flip_Down_to_Up=int(up.sum()),mean_return_new_Up=float(r[up].mean()) if up.any() else np.nan,
                 flip_Up_to_Down=int(down.sum()),mean_return_new_Down=float(r[down].mean()) if down.any() else np.nan,
                 score_delta_from_new_Up=float(2*r[up].sum()/len(r)),score_delta_from_new_Down=float(-2*r[down].sum()/len(r)))
        row['total_score_delta']=row['score_delta_from_new_Up']+row['score_delta_from_new_Down'];changes.append(row)
        key=hashlib.sha256(np.packbits(decision.astype(np.uint8)).tobytes()).hexdigest()
        groups.setdefault(key,[]).append(name)
    changes=pd.DataFrame(changes);changes.to_csv(root/'decision_changes.csv',index=False,mode='x')
    distinct=pd.DataFrame([dict(prediction_sha256=k,policies=';'.join(v),count=len(v)) for k,v in groups.items()])
    distinct.to_csv(root/'distinct_prediction_groups.csv',index=False,mode='x')
    comparison=pd.read_csv(root/'comparison.csv').set_index('model');years=pd.read_csv(root/'yearly.csv')
    primary=['original_zero','expanded_zero','ensemble_original_xgb_jointA','market_residual_native','selector_jointB','original_demean_score','original_plain_score']
    frontier=pd.read_csv(root/'pareto.csv').drop_duplicates(['score','all_down_ratio'])
    # Prefer the actual reference name when fallbacks share its predictions.
    for i,row in frontier.iterrows():
        ref=comparison.loc['original_zero']
        if abs(row.score-ref.score)<1e-12 and row.all_down_days==ref.all_down_days:frontier.loc[i,'model']='original_zero'
    m=comparison.loc['market_residual_native'];plain=changes.set_index('model').loc['original_plain_score']
    report=f'''# 本輪結論與建議

**67 個預先固定的 policy／controls 中，Condition A=0、Condition B=0。** 所有新方法的 aggregate score 均未超過原 champion；expanded baseline 仍最高但 all-Down 548 天。維持正式 ElasticNet champion，不 promotion。

## 最佳取捨（去除相同點）

{table(frontier[['model','score','accuracy','all_down_days','all_down_ratio','all_up_days','average_up']])}

## 最有研究潛力的候選

`market_residual_native` 是後續 prospective 研究候選，**不是替換建議**。其 score={m.score:.12g}，all-Down=54/683 (7.91%)，相較原 385 天大幅減少，all-Up 僅1天，平均 Up={m.average_up:.4g}/50；不是以固定 Up 配額改善外觀。Score 對 champion 的 paired delta={m.paired_delta_champion:.12g}，95% CI=[{m.paired_ci_low:.12g}, {m.paired_ci_high:.12g}]，跨0且點估計較差。

它的2026 score約0.000887，高於原約0.000709且 all-Down49<82；但2024約0.000487，低於原約0.000787。2025約0.000722，略低於原約0.000735。因此不可只保留2026來宣稱改善，也不應根據年度結果再新增專門開關。

`ensemble_original_xgb_jointA` 的 score約0.000694，all-Down321，比 market-residual 稍高的 score 伴隨更多 uniform Down。且它2025／2026都 fallback 原模型，僅2024實際採 ensemble；不能將整段結果宣稱為 XGBoost 在三年均有效。

`selector_jointA`／`selector_jointB` 在 inner 同時符合 score／all-Down 條件，但 outer 只有約0.000619，38個 all-Down。Inner 達標沒有穩定轉移到外層，說明30日決策段與多候選選擇的估計變異大，無足夠證據支持更換。

## 年度結果

{table(years.loc[years.model.isin(primary)])}

## 為什麼降低 threshold 沒有成功

預期報酬若已校準，score 的最優決策本來就是 estimated E[r|x]>0。把負預估改判 Up，是否有利取決於那些股票的真實條件報酬，與 Up 數量是否平均無關。

原 EN 的 inner-selected plain threshold 在2024／2025／2026分別是 -.002／-.0005／-.001。All-Down 降為80天，但 score降至約0.000215。相對原方向，新增 Up {int(plain.flip_Down_to_Up)} 筆，這些 realized return 平均為 {plain.mean_return_new_Up:.12g}；僅此方向改動的平均 score差為 {plain.score_delta_from_new_Up:.12g}。這是預測完成後的診斷，沒有用來回頭挑 threshold。

{table(changes.loc[changes.model.isin(primary)])}

## Cross-sectional、分類與 ensemble 的解讀

去均值可把共同負訊號移除，但同時移除了有用的市場方向；`original_demean_score` 只剩2個 all-Down，總 score約0.000361，2025還變成負分。Rank／zscore／relative strength 也沒有同時達標。這一輪支持「市場共同訊號有價值」，不支持單純把每日 prediction 中心拉回0。

Logistic、magnitude-weighted Logistic、EN+LGB／XGB／Logistic 的結果詳見 REPORT.md。若校準＋jointA 策略的結果剛好等於原模型，必須查 fallback；例如 `logistic_calibrated_jointA` 與 `weighted_logistic_calibrated_jointA` 皆是三個fold全數 fallback 原模型，不是新分類器達到了原 score。

本輪67個名稱實際只有 {len(groups)} 組不同的 binary predictions；distinct_prediction_groups.csv 可避免重複策略造成錯覺。Ensemble endpoints 可選0／1，代表該 fold 可能根本沒有混合兩個模型，所有 weights 在 decisions.csv。

## 下一步

保留 champion。若要繼續，先固定 `market_residual_native` 的本輪 train／inner alpha selection 規則，在未觀察日期做 prospective comparison；同時保留兩個 EN references。這不是將 outer 最佳固定參數直接 promotion。既有683天已多次使用，新的改善仍需 prospective evaluation；本輪不再根據 outer 結果調整 grid。

模型與規則均位於獨立 experiment `{experiment}`。正式 pointer／模型／config／舊結果全部未變。
'''
    with (root/'CONCLUSIONS.md').open('x') as f:f.write(report)
    print(root/'CONCLUSIONS.md')


def run(experiment):
    if Path(experiment).name!=experiment or experiment in ['.','..']:raise ValueError('Invalid ID')
    artifact=ROOT/'artifacts/direction_strategy'/experiment;root=ROOT/'reports/direction_strategy'/experiment
    if (root/'REPORT.md').exists():raise FileExistsError('Report already exists')
    comparison=pd.read_csv(root/'comparison.csv');yearly=pd.read_csv(root/'yearly.csv');front=pd.read_csv(root/'pareto.csv')
    a=comparison.loc[comparison.condition_A];b=comparison.loc[comparison.condition_B]
    refs=comparison.set_index('model').loc[['original_zero','expanded_zero']]
    selections=json.loads((root/'selection.json').read_text());fits=json.loads((root/'base_fits.json').read_text())
    verification=json.loads((root/'verification.json').read_text())
    flat=[]
    for s in selections:
        r=s['rule'];flat.append(dict(fold=s['fold'],policy=s['policy'],source=s['source'],goal=s['goal'],fallback=s['fallback'],
            kind=r['kind'],weight=r.get('weight'),threshold=r.get('threshold'),regime_thresholds=r.get('thresholds'),
            ensemble_en_weight=r.get('en_weight'),inner_score=r['score'],inner_all_down=r['all_down'],
            inner_original_score=s['inner_original_score'],inner_original_all_down=s['inner_original_all_down'],
            inner_expanded_score=s['inner_expanded_score'],decision_seconds=s['decision_seconds']))
    pd.DataFrame(flat).to_csv(root/'decisions.csv',index=False,mode='x')
    annual=yearly.pivot(index='model',columns='year',values='score').reset_index()
    annual.columns=list(map(str,annual.columns))
    # Explain tradeoffs against BOTH references on identical dates, never feed back to selection.
    champ=refs.loc['original_zero'];expanded=refs.loc['expanded_zero']
    sacrifices=comparison.loc[(comparison.all_down_days<champ.all_down_days)&(comparison.score<=champ.score)]
    stable=[]
    for name in a.model:
        years=yearly.loc[yearly.model.eq(name)].set_index('year').score
        base=yearly.loc[yearly.model.eq('original_zero')].set_index('year').score
        stable.append(dict(model=name,min_yearly_delta=float((years-base).min()),
                           improves_all_three_years=bool(((years-base)>0).all())))
    study.write(root/'yearly_stability.json',stable)
    # Plot is an exported scientific artifact; labels in English avoid font dependencies.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,7))
    ax.scatter(comparison.all_down_ratio*100,comparison.score*10000,c='0.65',s=30,alpha=.65,label='Inner-selected policies / fixed controls')
    unique=front.drop_duplicates(['score','all_down_ratio']).sort_values('all_down_ratio')
    ax.plot(unique.all_down_ratio*100,unique.score*10000,'o-',c='seagreen',label='Observed Pareto frontier')
    for name,color in [('original_zero','firebrick'),('expanded_zero','royalblue')]:
        row=refs.loc[name];ax.scatter([row.all_down_ratio*100],[row.score*10000],c=color,marker='*',s=200,label=name)
    for _,row in unique.iterrows():
        ax.annotate(row.model,(row.all_down_ratio*100,row.score*10000),xytext=(4,6),textcoords='offset points',fontsize=7)
    ax.axvline(385/683*100,c='0.5',ls='--',lw=.7)
    ax.axhline(.00074535*10000,c='firebrick',ls='--',lw=.7)
    ax.axhline(.00080615*10000,c='royalblue',ls='--',lw=.7)
    ax.set(xlabel='All-Down days (%) — lower is better',ylabel='Official score (basis points per stock-day)',
           title='Retrospective score / uniform-Down tradeoff — no production promotion')
    ax.legend(fontsize=8);ax.grid(alpha=.15);fig.tight_layout()
    for suffix in ['png','svg']:
        with (root/f'pareto.{suffix}').open('xb') as f:fig.savefig(f,format=suffix,dpi=160)
    plt.close(fig)
    def names(frame):return ', '.join(frame.model.tolist()) or '無'
    columns=['model','score','accuracy','all_down_days','all_down_ratio','all_up_days','all_up_ratio','average_up',
             'daily_std','worst_day','paired_delta_champion','paired_ci_low','paired_ci_high']
    timing=['model','training_seconds_known','inference_seconds_known','decision_seconds','timing_limitation']
    major=['original_zero','expanded_zero','selector_jointA','selector_jointB','lgb_native','xgb_native','logistic_native',
           'weighted_logistic_native','market_residual_native']
    fit_table=pd.DataFrame([dict(fold=f['fold'],model=f['model'],kind=f['kind'],params=json.dumps(f['params']),
                                reused=f['outer_refit_reused'],training_seconds=f['historical_outer_fit_seconds'],
                                inference_seconds=f.get('historical_inference_seconds')) for f in fits])
    report=f'''# 減少 All-Down 並提高 Official Score：{experiment}

本輪實際完成 {len(comparison)} 個預先定義的 policy／fixed controls，涵蓋相同 683 個 outer 日期、34,150 個 Top50 stock-days。原 champion、expanded ElasticNet、production pointer、config、舊 reports／submissions 全部保留；**沒有 promotion**。

## 結果總覽

{table(comparison.loc[comparison.model.isin(major),columns])}

**Condition A 達標 {len(a)} 個 policy**（score>0.00074535 且 all-Down<385）：{names(a)}。

**Condition B 達標 {len(b)} 個 policy**（score>0.00080615 且 all-Down<385）：{names(b)}。

這兩個報告門檻只在所有 prediction 已產生之後篩選結果，沒有傳入任何 inner selection 函式。數量包含可能產生相同 predictions 的不同策略名稱，不是獨立發現的數量。

## 全部比較

{table(comparison[columns])}

完整欄位在 comparison.csv，另含 score bootstrap CI、對 expanded 的 paired delta／CI、每日正分比例、median、mean signals。Accuracy 不作調參 objective；all-Up 也列入，避免把 all-Down 問題變成 all-Up。

## Pareto frontier

{table(front[['model','score','all_down_days','all_down_ratio','all_up_days','average_up','paired_delta_champion','paired_ci_low','paired_ci_high']])}

![Official score vs All-Down](pareto.png)

Frontier 定義：不存在另一策略有較高或相同 score、較低或相同 all-Down ratio，而且至少一項嚴格更好。相同點可有多個 policy；CSV 保留全部，圖片合併重複點。這是 outer 的描述性 frontier，不是用來回頭修改 threshold 或參數。

## 各年度獨立結果

{table(annual)}

yearly.csv 另含每年的 accuracy／all-Down 天數；yearly_stability.json 列出 Condition A 相對 champion 最差年度的差異。各年度本身仍屬已曝光研究區間，不是獨立未曝光的確認實驗。

## 方法與 inner selection

1. Original／expanded 的 threshold=0 精確重用舊 OOF，並對 score、all-Down 天數做一致性 assert。兩者在每 fold 的 estimator 參數保持原來的 inner winner，並重新訓練相同 earlier-inner estimator 取得合法 validation signals。LightGBM 使用同一 906-feature C study 的 inner／outer OOF；每個 key、y、return 都對齊驗證。
2. 新 XGBoost return regression、Logistic direction classification 與 return-magnitude-weighted Logistic 使用現有 estimator factory、seed42、兩個原 search-space trials；只以完整 inner 60 日 official score 選 base hyperparameters。Training data 是同一 504 日期窗 Top100、同 label availability filter。Preprocessor 只 fit 各次 training rows，schema 不改。
3. Weighted Logistic 的 sample_weight=abs(training realized_return)/mean(abs(training realized_return))，零報酬可得零權重；不使用 outer 的任何 returns 產生 weights。
4. 市場＋殘差模型以合法 training Top100 當日平均報酬作 market target，以個股報酬減去該 training mean 作 residual target。Market Ridge 只用 global／lagged cross-market features；Residual Ridge 用相同 ordered features。Alpha [100,1000,10000] 由 inner official score 選。預測時 market 是模型估計值，**不讀取 test-day realized market return**；其正負即市場方向。
5. Inner 60 日期的較早半段估 calibration，後半段選決策。Regression affine calibration slope 限 [0,2]；ordinary classifier 用較早半段的 up/down conditional mean returns 轉 expected return；weighted classifier 用較早半段平均 abs return 決定 return scale。Base hyperparameters 已使用完整 inner，因此後半段不是新的獨立 inner test；所有步驟都仍在 outer 之前完成。
6. 固定 threshold controls 是事前 [-.001,-.0005,0,.0005,.001]；validation threshold grid 是 [0,-.0005,-.001,-.002,.0005,.001,.002]。市場狀態由合法的 lagged cross__market_mean>0 定義，分別在 inner 後半段選 up／down regime thresholds；沒有用真正當日 return 定義 regime。
7. Cross-sectional demean: s-w*mean(s)；rank: s+w*calibration_abs_return*(average_rank/50-.51)；normalization: mean(s)+w*calibration_abs_return*zscore(s)；relative-strength: s+w*合法 lagged cross__relative_strength。權重與 threshold 只在 inner 後半段選。Rank ties 使用平均名次；constant signal 的 rank/zscore adjustment 是 0，沒有任意選股票或固定 Up 配額。
8. Ensembles 比較 original／expanded EN 加 LGB、XGB、Logistic、weighted Logistic。先用較早 inner calibration 轉成 return units，再在後半段挑 EN weight [0,.25,.5,.75,1] 與 threshold。Endpoint 允許純單模型；如果 weight=0 或1，報告不把它誇稱為 ensemble 分散有效。
9. 每一規則族都有 score-only 與 inner jointA 版本。JointA 必須在 inner 後半段 score 高於 original、all-Down 更少；找不到即 fallback original。selector_jointA／selector_jointB 在整個預先固定 catalog 中依相同 inner 條件選擇，jointB 還要求 inner score 高於 expanded。沒有使用歷史 outer 385／683 或 0.00074535 作 selection target。

Threshold=0 的 raw 與每個 policy 的 transformed score／actual threshold／direction 分別在 artifacts/fold_*/outer_signals.csv 與報告 oof_predictions.csv；decisions.csv、selection.json、每 fold calibration.json 可檢查所有 weights、thresholds、fallback 與 inner objective。

## 減少 uniform Down 但犧牲 score

{table(sacrifices[['model','score','all_down_days','average_up','paired_delta_champion']])}

不能只因 prediction 較平均就替換；Condition A／B 是描述性雙目標條件，也不表示統計上已可靠。

## 計時與重用

{table(comparison[timing])}

Timing 是可辨認的 base inner fit／historical outer fit 加新決策推論；cache 重用的訓練時間屬原研究紀錄，不是本輪重新訓練耗時。LightGBM 原輸出僅有整個流程總秒數，無法誠實拆成 training／inference，故相關 known seconds 是**部分數值**，並明示 limitation；不能拿這些混合來源時間當公平硬體 benchmark。Preprocessing 的新實測時間另在 leakage_audit.json。原 LGB 每 fold 總秒數另在 base_fits.json。

{table(fit_table)}

## 不確定性與建議

score CI 使用 2,000 次五日 moving-block bootstrap；對原／expanded 的 paired score CI 用同日期十日 blocks、seed42。CI 未對多 policy 比較校正。即使 Condition B 或 CI 下界>0，也只是此已曝光歷史資料的探索性結果。

優先檢查事前定義、全程 inner-selected 的 selector_jointB／selector_jointA 是否達標，以及年度表現和兩個 baseline 的 paired CI。不能將單一 outer 年度或 outer 最佳固定 threshold 直接當部署設定。若它們沒達標，保留 frontier 作取捨報告，不強行選較差模型。

**現有 683 天已被多次用於研究；任何改善都需要 prospective evaluation 才能確認可靠性。** 建議固定本輪 grid／選擇規則，之後以真正未觀察日期、同日合法資料與相同 label availability 評估，再討論 promotion。本輪沒有修改 production 模型。

## 保護、來源與重現

{verification['protected_files']} 個既有檔案 SHA256 保持不變；原 fitted champion 50 筆重播仍完全相同。Input panel SHA256: `{verification['input_panel_sha256']}`。原資料僅能支持保守 delay-assumption retrospective 研究，缺少真實歷史下載／publication snapshots，不能宣稱已驗證歷史 vintage PIT。

新模型與 fold checkpoints 在 artifacts/direction_strategy/{experiment}/，報告在本目錄。所有輸出 exclusive-create，重跑要新 experiment ID。兩個 reference 的 fitted artifacts 已複製保留在 references/；production current.json 仍是 ElasticNet champion `20261117T030517766789`。操作請見 docs/DIRECTION_STRATEGY_STUDY.md。
'''
    with (root/'REPORT.md').open('x') as f:f.write(report)
    print('Condition A',len(a),'Condition B',len(b),'Pareto',len(front))
    print(root/'REPORT.md')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--explain-only',action='store_true');p.add_argument('--plot-only',action='store_true');args=p.parse_args()
    if Path(args.experiment).name!=args.experiment or args.experiment in ['.','..']:raise ValueError('Invalid ID')
    if args.plot_only:plot_unique(args.experiment)
    elif args.explain_only:explain(args.experiment)
    else:run(args.experiment)
