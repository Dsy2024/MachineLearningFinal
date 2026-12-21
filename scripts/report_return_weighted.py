"""Read one completed experiment; report quality without modifying any model."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('study',ROOT/'scripts/return_weighted_study.py')
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)


def table(frame):
    def fmt(v):
        if pd.isna(v):return '—'
        if isinstance(v,(float,np.floating)):return f'{v:.8g}'
        return str(v).replace('|','/')
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def conclusions(experiment):
    root=ROOT/'reports/return_weighted'/experiment
    if (root/'CONCLUSIONS.md').exists():raise FileExistsError('Conclusions already exist')
    x=pd.read_csv(root/'comparison.csv').set_index('model');year=pd.read_csv(root/'yearly.csv');summary=json.loads((root/'summary.json').read_text())
    choices=json.loads((root/'selection.json').read_text());changes=pd.read_csv(root/'direction_changes.csv').set_index('model');stable=pd.read_csv(root/'stability.csv')
    focus='expanded_blend_jointA';best='expanded_blend_score'
    names=['original_reference','expanded_reference','xgb_clip95_native',best,focus,'expanded_regime_jointA']
    display=x.loc[names].reset_index()
    stock=changes.loc[best];old=x.loc['original_reference'];top=x.loc[best];joint=x.loc[focus]
    source=[]
    for c in choices:
        if c['policy'] not in [best,focus]:continue
        rule=c['rule'];source.append(dict(fold=c['fold'],policy=c['policy'],classifier=c['source'],weight=rule.get('weight'),fallback=c['fallback']))
    natives=stable.loc[stable.model.str.endswith('_native')&~stable.model.str.contains('_unweighted_')]
    least_variable=natives.sort_values('yearly_score_std').iloc[0]
    text=f'''# 本輪結論：Return-weighted classification 與市場感知組合

**完成10種classifier設定、33個policy。Condition A={summary['condition_A']}、Condition B={summary['condition_B']}。找到同時提高歷史score並減少all-Down的點估計，但 paired CI均不足以證明可靠優勢；不promotion，正式champion完全不變。**

## 主要結果

{table(display[['model','score','accuracy','all_down_days','all_down_ratio','mean_up','up_precision','mean_return_up','paired_champion_ci_low','paired_champion_ci_high']])}

本輪最有後續prospective研究價值的取捨是 `{focus}`：score={joint.score:.12g}，all-Down119/683 (17.42%)；比最高score策略更少uniform Down，且當inner證據不足時保留原模型。最高描述性score則是 `{best}`：{top.score:.12g}、246/683 (36.02%)。

對原champion，最高score策略的 paired delta={top.paired_delta_champion:.12g}、95% CI=[{top.paired_champion_ci_low:.12g}, {top.paired_champion_ci_high:.12g}]；對expanded的delta={top.paired_delta_expanded:.12g}、CI=[{top.paired_expanded_ci_low:.12g}, {top.paired_expanded_ci_high:.12g}]。兩者都跨0。這些是未校正多策略比較的歷史結果，不是獨立未來測試。

## 回答五個問題

1. **Return-weighting有提高score嗎？** Family內有：LR最佳是sqrt (約0.00051677，unweighted約0.00042166)，LGB最佳是abs (約0.00047573，unweighted約0.00045259)，XGB最佳是clip95 (約0.00072418，unweighted約0.00042611)。但沒有native classifier超越原champion；達標的是保留EN市場訊號、加校準stock residual的組合。
2. **有減少all-Down嗎？** 有，多個weighted tree及組合顯著減少天數。這裡「減少」指實際計數，並非統計顯著性宣稱。LR abs/clip並未優於unweighted LR的all-Down天數，因此不能說所有weighting都減少bias。
3. **真的找到值得看多的股票嗎？** 歷史條件平均報酬有改善：最高score策略的predicted-Up precision={top.up_precision:.4%}，mean return={top.mean_return_up:.12g}，而原模型為{old.up_precision:.4%}／{old.mean_return_up:.12g}。Precision仍小於50%，但漲跌幅度不同，正平均return不要求hit rate必然>50%。Weighted概率也不是校準後的真實勝率。
4. **哪個較穩定？** Weighted natives中，最差年度score最高的是 `{summary['most_stable_native']}`；若只看年度score標準差最小，則是 `{least_variable.model}`，兩者aggregate score都不及champion。XGB clip95的好成績高度集中2026，不能只報這一年。組合的完整年度與fallback見下表。
5. **有可靠優於champion的challenger嗎？** 目前沒有prospective確認，paired score CI也跨0。**建議固定本輪policy作prospective comparison，暫不更換champion。** 達標門檻只在prediction完成後篩選，沒有用來回調參數。

## 不是只靠增加Up

最高score策略總Up={int(top.up_count)}，原模型總Up={int(old.up_count)}，只多{int(top.up_count-old.up_count)}筆，平均每天約{top.mean_up:.4g}對{old.mean_up:.4g}。新增Up {int(stock.new_Up)}筆的平均return={stock.new_Up_mean_return:.12g}；移除原Up {int(stock.new_Down)}筆，其平均return={stock.new_Down_mean_return:.12g}。改善主要是重新選股票和日期，並非單純放寬threshold或固定Up配額。

兩個threshold始終固定：classifier p>0.5，return composite>0。Calibrated residual每一天平均0，保留EN預測的market mean。

歸因限制：本輪market＋residual架構的stock pool只包含weighted classifiers，沒有matched unweighted-stock組合ablation。因此不能將組合提升全部歸因return weighting；native weighting表有family內對照，但組合還同時改變了market／stock分工與calibration。這是後續應預先固定的驗證問題，不在看過本輪outer後補調參來宣稱確認。

## 年度與實際選擇

{table(year.loc[year.model.isin(['original_reference','expanded_reference',best,focus,'xgb_clip95_native'])])}

{table(pd.DataFrame(source))}

最高score策略2026選weight=0，仍是expanded EN，該年209天全部all-Down；jointA版本2026 fallback原EN，該年82個all-Down。不能宣稱weighted classifier在三年都成功或已解決每日bias。

## 可重現與限制

Weighting: abs、train-only95%clip、sqrt；每次fit mean-normalize至1，sum=N，保持regularization權重尺度一致。所有base hyperparameters、stock-return calibration、blend weight與regime規則只由inner資料選擇；training preprocessor只fittraining。原y與r>0完全一致，合法舊LR OOF可重用。

已曝光683天有model-selection bias；內層後半段也不是獨立於上游base調參的新test。可用原始資料最晚11-17，早於本輪設計，沒有真正prospective結果。本輪沒有使用該日更多Up來認定勝負。

完整weighting／33策略／probability與Up品質／block CIs／年度／timing／Pareto資料見REPORT.md及CSV；實際weights、caps、calibration與fold模型均保留。Promotion前仍需建立最新合法日期的完整ensemble bundle並完成prospective評估；此處是策略回測與fold checkpoints，未改正式pipeline。
'''
    with (root/'CONCLUSIONS.md').open('x') as f:f.write(text)
    print(root/'CONCLUSIONS.md')


def report(experiment):
    root=ROOT/'reports/return_weighted'/experiment;artifact=ROOT/'artifacts/return_weighted'/experiment
    if (root/'REPORT.md').exists():raise FileExistsError('Report already exists')
    x=pd.read_csv(root/'comparison.csv');year=pd.read_csv(root/'yearly.csv');front=pd.read_csv(root/'pareto.csv')
    fits=json.loads((root/'fits.json').read_text());choices=json.loads((root/'selection.json').read_text());verification=json.loads((root/'verification.json').read_text())
    native=x.loc[x.model.str.endswith('_native')].copy();families=[]
    for family in ['lr','lgb','xgb']:
        rows=native.loc[native.model.str.startswith(family+'_')]
        best=rows.sort_values('score',ascending=False).iloc[0];baseline=rows.loc[rows.model.eq(family+'_unweighted_native')].iloc[0]
        families.append(dict(family=family,unweighted_score=float(baseline.score),best_variant=best.model,
                             best_score=float(best.score),difference=float(best.score-baseline.score)))
    study.write(root/'family_summary.json',families)
    annual=year.pivot(index='model',columns='year',values='score').reset_index();annual.columns=list(map(str,annual.columns))
    stability=[];baseline=year.loc[year.model.eq('original_reference')].set_index('year').score
    for name,part in year.groupby('model'):
        s=part.set_index('year').score;delta=s-baseline
        stability.append(dict(model=name,min_yearly_score=float(s.min()),max_yearly_score=float(s.max()),yearly_score_std=float(s.std()),
                              min_yearly_delta_champion=float(delta.min()),positive_years=int(s.gt(0).sum()),beats_champion_years=int(delta.gt(1e-12).sum())))
    stable=pd.DataFrame(stability);stable.to_csv(root/'stability.csv',index=False,mode='x')
    # Audit changes after predictions were frozen; never used to choose a rule.
    prediction=pd.read_csv(root/'oof_predictions.csv',dtype={'stock_id':str},usecols=['date','stock_id','model','signal','threshold','probability','pred','realized_return'])
    base=prediction.loc[prediction.model.eq('original_reference')].sort_values(['date','stock_id'])
    r=base.realized_return.to_numpy();original=base.pred.to_numpy();changes=[];groups={}
    for name,part in prediction.groupby('model'):
        p=part.sort_values(['date','stock_id']);np.testing.assert_array_equal(p[['date','stock_id']],base[['date','stock_id']])
        np.testing.assert_array_equal(p.pred,(p.signal>p.threshold).astype(int))
        if not np.isfinite(p[['signal','threshold']].to_numpy()).all():raise ValueError('Nonfinite signal')
        probability=p.probability.dropna()
        if not probability.between(0,1).all():raise ValueError('Probability outside [0,1]')
        up=(p.pred.to_numpy()==1)&(original==0);down=(p.pred.to_numpy()==0)&(original==1)
        changes.append(dict(model=name,new_Up=int(up.sum()),new_Up_mean_return=float(r[up].mean()) if up.any() else np.nan,
                            new_Up_precision=float((r[up]>0).mean()) if up.any() else np.nan,
                            new_Down=int(down.sum()),new_Down_mean_return=float(r[down].mean()) if down.any() else np.nan,
                            score_delta_new_Up=float(2*r[up].sum()/len(r)),score_delta_new_Down=float(-2*r[down].sum()/len(r))))
        key=hashlib.sha256(np.packbits(p.pred.to_numpy().astype(np.uint8)).tobytes()).hexdigest();groups.setdefault(key,[]).append(name)
    pd.DataFrame(changes).to_csv(root/'direction_changes.csv',index=False,mode='x')
    pd.DataFrame([dict(prediction_sha256=k,policies=';'.join(v),n=len(v)) for k,v in groups.items()]).to_csv(root/'distinct_predictions.csv',index=False,mode='x')
    quality_columns=['model','score','up_count','mean_up','up_precision','mean_return_up','up_return_ci_low','up_return_ci_high',
                     'mean_return_down','mean_daily_probability_std','mean_daily_signal_std','mean_daily_decision_entropy']
    x[quality_columns].to_csv(root/'up_quality.csv',index=False,mode='x')
    weight_rows=[]
    for f in fits:
        for stage in ['inner','full']:
            w=f[stage+'_weights'];weight_rows.append(dict(fold=f['fold'],model=f['model'],stage=stage,params=json.dumps(f['params']),
                n=w['n'],mean_weight=w['normalized_mean'],total_weight=w['normalized_sum'],cap=w['clip_cap'],raw_mean=w['raw_mean'],
                max_weight=w['normalized_max'],positive_weight=w['positive_class_weight'],negative_weight=w['negative_class_weight'],reused=f['reused']))
    pd.DataFrame(weight_rows).to_csv(root/'weight_audit.csv',index=False,mode='x')
    flat=[]
    for c in choices:
        flat.append(dict(fold=c['fold'],policy=c['policy'],source=c['source'],fallback=c['fallback'],inner_score=c['inner_score'],
                         inner_all_down=c['inner_all_down'],rule=json.dumps(c['rule'],ensure_ascii=False),decision_seconds=c['decision_seconds']))
    pd.DataFrame(flat).to_csv(root/'decisions.csv',index=False,mode='x')
    native.merge(annual,on='model').to_csv(root/'weighting_comparison.csv',index=False,mode='x')
    a=x.loc[x.condition_A];b=x.loc[x.condition_B]
    weighted=native.loc[~native.model.str.contains('_unweighted_')].sort_values('score',ascending=False)
    best=weighted.iloc[0];reduced=weighted.loc[weighted.all_down_days<385]
    most_stable=stable.loc[stable.model.isin(weighted.model)].sort_values(['min_yearly_score','yearly_score_std'],ascending=[False,True]).iloc[0]
    conditional=weighted.loc[weighted.mean_return_up.gt(0)]
    independent_candidates=x.loc[x.condition_A & x.paired_champion_ci_low.gt(0)]
    family_answer='；'.join(f"{f['family']}最佳為{f['best_variant']}，對unweighted差{f['difference']:+.8f}" for f in families)
    def modelnames(frame):return ', '.join(frame.model.tolist()) or '無'
    # Standalone figures: actual outcomes on y; not used for any selection.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,7));ax.scatter(x.all_down_ratio*100,x.score*10000,color='0.65',s=28,alpha=.65,label='All frozen policies')
    unique=front.drop_duplicates(['score','all_down_ratio']).sort_values('all_down_ratio').copy()
    for i,row in unique.iterrows():
        ref=x.loc[x.model.eq('original_reference')].iloc[0]
        if abs(row.score-ref.score)<1e-12 and row.all_down_days==385:unique.loc[i,'model']='original_reference'
    ax.plot(unique.all_down_ratio*100,unique.score*10000,'o-',color='seagreen',label='Descriptive Pareto frontier')
    for _,row in unique.iterrows():ax.annotate(row.model,(row.all_down_ratio*100,row.score*10000),xytext=(5,6),textcoords='offset points',fontsize=7)
    for name,color in [('original_reference','firebrick'),('expanded_reference','royalblue')]:
        row=x.loc[x.model.eq(name)].iloc[0];ax.scatter(row.all_down_ratio*100,row.score*10000,s=170,marker='*',color=color,label=name)
        ax.axhline(row.score*10000,color=color,linestyle='--',linewidth=.7)
    ax.axvline(385/683*100,color='0.5',linestyle='--',linewidth=.7)
    ax.set(xlabel='All-Down days (%)',ylabel='Official score (basis points per stock-day)',title='Return-weighted classification: frozen retrospective results')
    ax.grid(alpha=.15);ax.legend(fontsize=8);fig.tight_layout()
    for suffix in ['png','svg']:
        with (root/f'pareto.{suffix}').open('xb') as f:fig.savefig(f,format=suffix,dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,7))
    for family,color,marker in [('lr','tab:orange','o'),('lgb','tab:green','s'),('xgb','tab:purple','^')]:
        rows=native.loc[native.model.str.startswith(family+'_')]
        ax.scatter(rows.up_precision*100,rows.mean_return_up*10000,color=color,marker=marker,s=65,label=family)
        for _,row in rows.iterrows():ax.annotate(row.model,(row.up_precision*100,row.mean_return_up*10000),xytext=(4,5),textcoords='offset points',fontsize=7)
    for name,color in [('original_reference','firebrick'),('expanded_reference','royalblue')]:
        row=x.loc[x.model.eq(name)].iloc[0];ax.scatter(row.up_precision*100,row.mean_return_up*10000,color=color,marker='*',s=180,label=name)
    ax.axhline(0,color='0.4',linestyle='--',linewidth=.8)
    ax.set(xlabel='Up precision: P(return > 0 | predicted Up) (%)',ylabel='Mean realized return of predicted Up (basis points)',title='Up quality — frequency and payoff magnitude are different objectives')
    ax.grid(alpha=.15);ax.legend(fontsize=8);fig.tight_layout()
    for suffix in ['png','svg']:
        with (root/f'up_quality.{suffix}').open('xb') as f:fig.savefig(f,format=suffix,dpi=160)
    plt.close(fig)
    columns=['model','score','accuracy','all_down_days','all_down_ratio','all_up_days','all_up_ratio','mean_up','up_precision','mean_return_up',
             'daily_std','worst_day','paired_delta_champion','paired_champion_ci_low','paired_champion_ci_high']
    headline=f'''本輪10種classifier／weight variants、33個policy在相同683日完成。Condition A={len(a)}、Condition B={len(b)}。Production champion未變，沒有promotion。'''
    text=f'''# Return-weighted classification：{experiment}

{headline}

## 直接回答

- **是否提高Official Score？** Weighted native的最高點估計為 `{best.model}`：{best.score:.12g}。{family_answer}。各family對unweighted的paired差異／CI在weighting_comparison.csv；不能把family內改善直接當作超越champion。
- **是否減少All-Down？** {len(reduced)}/{len(weighted)}個weighted native少於385天；但必須同時看score。Condition A名單：{modelnames(a)}；Condition B名單：{modelnames(b)}。
- **是否真的找出正報酬個股？** {len(conditional)}/{len(weighted)}個weighted native的predicted-Up平均realized return>0：{modelnames(conditional)}。這是aggregate conditional mean，不代表所有年份都正，也不等於其weighted概率已校準。Up precision、return CI、每年結果另列。
- **年度最穩定？** 在weighted natives中，以最高「最差年度score」作描述性排序，`{most_stable.model}`的min-year score={most_stable.min_yearly_score:.12g}；三個年份不足以證明長期穩定。所有年度與相對champion差異見stability.csv，這個排序沒有回頭用於調參。
- **可靠優於champion？** {len(independent_candidates)}個policy同時達Condition A且未校正paired CI下界>0；即使有，也只是已曝光歷史資料的探索性支持，沒有prospective確認，不能稱為已證明可靠。**目前不建議直接promotion；維持原champion，先固定規則做prospective comparison。**

## Weighting對照（native threshold固定0.5）

{table(native[['model','score','accuracy','all_down_days','mean_up','up_precision','mean_return_up','delta_vs_unweighted','vs_unweighted_ci_low','vs_unweighted_ci_high']])}

四種Logistic weighting：unweighted、abs return、95% clipped abs、sqrt abs；兩種tree各有前三種。所有非unit weights都在當次training fold除以自己的mean，使sum=N。Clip cap只用training的95%quantile；inner/full refit各自重算。相同family沿用相同兩個seed42 hyperparameter trials；不是依outer結果增加C或樹深度。Mean-one normalization避免純粹因return單位或weight總量改變而改變有效regularization。

Logistic是L2、C由原[.01,10] log search的相同兩組值選；tree是現有80-estimator的LightGBM／XGBoost classifier factory及原深度／learning-rate／L2 space。完整實際參數、weight caps／scales／positive-negative mass在fits.json和weight_audit.csv。

## 全部統一比較

{table(x[columns])}

完整comparison.csv另外包含daily mean／median、positive-day ratio、mean return of predicted-Down、daily probability／signal std、decision entropy、score bootstrap CI、對expanded的paired CI及timing。Native score欄是公式評分；OOF的signal欄對classifier是概率，對composite是經校準的return estimate，不可混用單位。

## Up prediction quality

{table(x[['model','up_count','up_precision','mean_return_up','up_return_ci_low','up_return_ci_high','mean_return_down','mean_daily_probability_std','mean_daily_decision_entropy']])}

Up precision定義為P(r>0 | final prediction=Up)。只有return真的>0算成功，零報酬不是Up。Up mean CI用相同十日block重抽「每日Up return sum／Up count」的ratio，保留日期內相關性；不是將各股票視為獨立樣本。

![Up quality](up_quality.png)

Return-weighted predict_proba是重加權分布下的class probability，通常**不是**真實P(r>0|X)，更不是expected return。對abs-weighted的理想模型，p>0.5對應E[r|X]>0，因此保留0.5 cutoff。Clipping／sqrt是robust近似，不再完全等同原score權重。概率bin與真實Up frequency／mean return見probability_bins.csv，不將它們當作已校準的交易報酬。

## 年度穩定性

{table(annual)}

yearly.csv同時記錄每年Up precision、Up mean return、accuracy與uniform days。stability.csv含min/max/std與勝過champion的年份數，不能只挑2026或較好的一年。固定weight variant是事前control；family-selected和classifier-selected的winner僅由inner score決定。

## 市場感知方法

- 所有classifier的方向cutoff固定0.5；所有return composite固定0；沒有lower-threshold search、top-k或每日Up配額。
- 較早半段inner out-of-time predictions用於stock calibration：r減當日calibration market mean，p減當日mean probability，fit through-origin slope並clip到[0,.1]。這一步只接觸過去inner returns；inference只用p及固定slope，不讀當日realized market return。這是明確的return-unit calibration，沒有直接把概率當return。
- Add：EN原始signal＋lambda×classifier residual；Blend：mean(EN)＋(1-w)×EN residual＋w×classifier residual。兩者保留EN的每日market mean；regime用EN mean的正負決定兩組inner-selected weights。
- 另比較predicted market Ridge return＋classifier residual；market head沿用前輪合法模型，inner head用同一inner training重建，不能拿full-fit模型回填inner predictions。
- 七個weighted classifiers與有限weight grid只在inner後半段選；jointA需inner score高於original、all-Down更少；jointB還要高於expanded。無可行解就fallback original。實際classifier／weights／regime／fallback見decisions.csv。
- Base hyperparameters仍使用原完整60日inner score，因此後半段不是獨立inner test；所有outer returns從未參與train weights、calibration、hyperparameters或rule selection。

## Pareto frontier

{table(front[['model','score','all_down_days','all_down_ratio','mean_up','mean_return_up','paired_champion_ci_low','paired_champion_ci_high']])}

![Pareto frontier](pareto.png)

共有{len(groups)}組不同binary predictions，並非每個policy名稱都是獨立發現；fallback或零weight的重複點見distinct_predictions.csv。A/B門檻只在所有outer predictions完成後篩選，不是selector的最佳化目標。

## 評估可信度與重現

所有方法相同Top100 training／Top50 dates、504日訓練窗、三年度outer folds、training-only preprocessor與label availability filters。凍結panel中y與1[r>0]完全一致，因而可重用上輪兩種LR OOF；其score／all-Down與原輸出assert一致。兩種EN與舊market/residual也精確重現。No source/config/submission/model registry changes；{verification['protected_files']}個舊檔SHA不變。

Score CI是2,000次五日moving blocks；paired delta用同683日、十日blocks、seed42、2,000次。多模型CI未校正。既有683天反覆用於研究，存在model-selection bias。真正prospective資料尚不存在：可用raw市場資料最晚11-17、早於本輪設計，本輪不讀其額外outcomes作confirmation，也不憑該日更多Up判定優劣。

Training／inference columns在comparison.csv、fits.json。Cached LR的本輪fit秒數為0，historical training另列，不能誤稱新fit特別快；preprocessing／market-head時間在leakage_audit.json，known estimator＋decision不是end-to-end benchmark。

所有模型／preprocessor／probabilities／weights／calibration／選擇紀錄在artifacts/return_weighted/{experiment}/；所有新檔使用exclusive create。新實驗必須新ID；重現指令與source檔案清單見docs/RETURN_WEIGHTED_STUDY.md。沒有auto-promotion介面。
'''
    with (root/'REPORT.md').open('x') as f:f.write(text)
    summary=dict(experiment=experiment,condition_A=len(a),condition_B=len(b),best_weighted_native=best.model,
                 best_weighted_native_score=float(best.score),most_stable_native=most_stable.model,
                 positive_Up_mean_native=conditional.model.tolist(),family_results=families,unique_predictions=len(groups),promotion=False)
    study.write(root/'summary.json',summary)
    print(json.dumps(summary,indent=2));print(root/'REPORT.md')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--conclusions-only',action='store_true');a=p.parse_args()
    if Path(a.experiment).name!=a.experiment or a.experiment in ['.','..']:raise ValueError('Invalid ID')
    if a.conclusions_only:conclusions(a.experiment)
    else:report(a.experiment)
