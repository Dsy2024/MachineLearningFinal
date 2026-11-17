"""Evidence-based report generation; all historical selection stays descriptive."""
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT,digest,json_write
from src.statistical_research.core import daily_metrics,summary,mbb_mean,hac_mean,fdr,verify_protected
from src.statistical_research.validation import aggregate
from src.statistical_research.prospective import inventory


def table(frame,cols=None,head=None):
    f=frame[cols] if cols else frame
    if head:f=f.head(head)
    def fmt(x):
        if isinstance(x,(float,np.floating)):return f'{x:.8g}'
        return str(x).replace('|','/').replace('\n',' ')
    return '| '+' | '.join(f.columns)+' |\n|'+'|'.join(['---']*len(f.columns))+'|\n'+'\n'.join('| '+' | '.join(fmt(v) for v in r)+' |' for r in f.itertuples(index=False,name=None))


def selections(data):
    root=data.root;folds=pd.read_csv(root/'fold_results.csv');oof=pd.read_pickle(data.work/'oof_predictions.pkl')
    eligible=set(pd.read_csv(root/'model_comparison.csv').model)
    choices=[];parts=[]
    for k in range(3):
        f=folds.loc[folds.fold.eq(k)&folds.status.eq('ok')&folds.model.isin(eligible)]
        best=f.sort_values(['inner_score','model'],ascending=[False,True]).iloc[0]
        choices.append(dict(fold=k,selected_model=best.model,inner_score=best.inner_score,params=best.params))
        p=oof.loc[oof.fold.eq(k)&oof.model.eq(best.model)].copy();p['model']='inner_selected_phase3';parts.append(p)
    pd.DataFrame(choices).to_csv(root/'inner_selected_policy.csv',index=False)
    policy=pd.concat(parts,ignore_index=True)
    daily=pd.read_csv(root/'daily_scores.csv',parse_dates=['date']);daily=daily.loc[~daily.model.eq('inner_selected_phase3')]
    p=daily_metrics(policy).reset_index().assign(model='inner_selected_phase3');daily=pd.concat([daily,p],ignore_index=True)
    results=pd.read_csv(root/'model_comparison.csv');results=results.loc[~results.model.eq('inner_selected_phase3')]
    results=pd.concat([results,pd.DataFrame([dict(model='inner_selected_phase3',**summary(p.set_index('date')))])],ignore_index=True)
    paired=[]
    for base in ['always_down','current_elastic_C']:
        b=daily.loc[daily.model.eq(base),['date','score']]
        for name,q in daily.groupby('model'):
            m=q.merge(b,on='date',suffixes=('','_base'),validate='one_to_one');v=m.score-m.score_base
            lo,hi=mbb_mean(v,data.cfg['bootstrap_samples'],data.cfg['seed'],data.cfg['bootstrap_block']);h=hac_mean(v)
            paired.append(dict(model=name,baseline=base,excess_score=float(v.mean()),ci_low=lo,ci_high=hi,days=len(v),hac_p=h['p']))
    paired=pd.DataFrame(paired);groups=[]
    for base,q in paired.groupby('baseline'):
        # Exclude the tautological self-control from the multiplicity family.
        g=q.loc[~q.model.eq(base)].copy();g=fdr(g,p='hac_p');groups.append(g)
    paired=pd.concat(groups,ignore_index=True)
    paired.to_csv(root/'paired_score_differences.csv',index=False)
    for base in ['always_down','current_elastic_C']:
        q=paired.loc[paired.baseline.eq(base)].set_index('model')
        results['excess_over_'+base]=results.model.map(q.excess_score).fillna(0.)
    results=results.sort_values('score',ascending=False);results.to_csv(root/'model_comparison.csv',index=False);daily.to_csv(root/'daily_scores.csv',index=False)
    # All fixed recipes, original current C, and inner-selected policy are shown.
    annual=daily.assign(year=daily.date.dt.year).groupby(['model','year']).agg(score=('score','mean'),daily_std=('score','std'),days=('score','size'),positive_day_ratio=('score',lambda x:x.gt(0).mean())).reset_index()
    annual.to_csv(root/'model_year_results.csv',index=False)
    assignments=root/'regime_assignments.csv'
    if assignments.exists():
        regimes=pd.read_csv(assignments,parse_dates=['date'])[['date','regime','regime_schema']]
        joined=daily.merge(regimes,on='date',validate='many_to_one')
        joined.groupby(['model','regime_schema','regime']).agg(score=('score','mean'),daily_std=('score','std'),days=('score','size'),positive_day_ratio=('score',lambda x:x.gt(0).mean())).reset_index().to_csv(root/'model_regime_results.csv',index=False)
    return results,daily,paired,folds


def coefficient_paths(data):
    paths=[];trials=[]
    # Only keys belonging to the current D source fingerprint are included,
    # using the current stage CSV identities, not stale interrupted checkpoints.
    active=pd.read_csv(data.root/'inner_trials_D.csv');keys=set(zip(active.model,active.fold,active.inner,active.trial))
    seen=set()
    for p in sorted((data.work/'checkpoints').glob('*.json')):
        r=json.loads(p.read_text());name=r.get('model','')
        if r.get('stage')!='D' or not name.startswith('elastic') or r.get('status')!='ok':continue
        det=r.get('details',{})
        if 'coefficients' not in det:continue
        identity=(name,r['fold'],r.get('inner',-1),r.get('trial',-1))
        if identity in seen:continue
        if r.get('inner') is not None and identity not in keys:continue
        seen.add(identity)
        trials.append(dict(model=name,fold=r['fold'],inner=r.get('inner',-1),alpha=det['alpha'],alpha_max=det['alpha_max'],l1_ratio=det['l1_ratio'],alpha_ratio=det['alpha_ratio'],nonzero=det['nonzero'],dual_gap=det['dual_gap'],n_iter=det['n_iter'],score=r['score'],sample='outer diagnostic' if r.get('inner') is None else 'inner validation'))
        if r.get('inner') is None:
            for n,c in zip(det['coefficient_names'],det['coefficients']):paths.append(dict(model=name,fold=r['fold'],feature=n,coefficient=c,alpha=det['alpha'],alpha_ratio=det['alpha_ratio']))
    pd.DataFrame(trials).to_csv(data.root/'regularization_all_trials.csv',index=False)
    coef=pd.DataFrame(paths);coef.to_csv(data.root/'coefficient_paths.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(16,5))
    for ax,prefix in zip(axs,['elastic_finance_l1_0.6','elastic_scaled','elastic_full']):
        f=coef.loc[coef.fold.eq(0)&coef.model.str.startswith(prefix)]
        keep=f.groupby('feature').coefficient.apply(lambda x:x.abs().max()).nlargest(7).index
        for name in keep:
            q=f.loc[f.feature.eq(name)].sort_values('alpha_ratio');ax.plot(q.alpha_ratio,q.coefficient,marker='o',label=name[:35])
        ax.set_xscale('log');ax.set_title(prefix);ax.set_xlabel('alpha / alpha_max');ax.legend(fontsize=6)
    axs[0].set_ylabel('Transformed target coefficient (scaled-y panel in SD units)');fig.tight_layout();fig.savefig(data.root/'elastic_coefficient_path.png',dpi=160);plt.close(fig)
    return pd.DataFrame(trials)


def git_audit(data):
    paths=subprocess.run(['git','ls-files','-z'],cwd=ROOT,check=True,capture_output=True).stdout.decode().split('\0')
    risky=[]
    for name in paths:
        if not name:continue
        p=ROOT/name
        if name.startswith(('data/','fin_pred_data/','artifacts/','submissions/')) or p.suffix in ['.zip','.sqlite','.db','.pkl','.joblib'] or name.startswith('.env'):
            risky.append(dict(path=name,bytes=p.stat().st_size if p.exists() else None))
    result=dict(tracked_sensitive_or_bulk_files=len(risky),tracked_bytes=sum(r['bytes'] or 0 for r in risky),paths=risky,
        note='.gitignore does not untrack already committed datasets or remove history. No remote/push/history rewrite/deletion was performed. A separately reviewed source-only export is required.')
    json_write(data.root/'git_safety_audit.json',result);return result


def freshness_diagnostics(data):
    bases=['price__intraday','volume__成交股數_change','institutional__flow_0_ratio','technical__rsi','global__^GSPC__ret_1','global__^VIX__ret_1','global__TX_OI__change']
    names=[b+s for b in bases for s in ['_age_trading_days','_is_missing_today','_is_expired'] if b+s in data.names]
    records=[];quantiles=[]
    shadow_date=data.cfg['shadow_date']
    original=json.loads((ROOT/'submissions'/f'submission_{shadow_date}.json').read_text())
    actual=pd.read_csv(ROOT/'artifacts/predictions'/shadow_date/Path(original['snapshot']).name/'features.csv',dtype={'stock_id':str})
    periods=[('reference_train',data.rows('2024-01-01',504,top50=True))]+[(str(y),data.test_rows(f'{y}-01-01',f'{y}-12-31')) for y in [2024,2025,2026]]
    for name in names:
        j=data.names.index(name)
        for period,rows in periods:
            a=np.asarray(data.x[rows,j],float);good=a[np.isfinite(a)]
            records.append(dict(feature=name,period=period,mean=float(np.mean(good)) if len(good) else np.nan,std=float(np.std(good)) if len(good) else np.nan,unique=len(np.unique(good)),missing_ratio=float(np.mean(~np.isfinite(a)))))
        if name in actual:
            a=actual[name].to_numpy(float);good=a[np.isfinite(a)]
            records.append(dict(feature=name,period=f'actual_{shadow_date}_early',mean=float(np.mean(good)) if len(good) else np.nan,std=float(np.std(good)) if len(good) else np.nan,unique=len(np.unique(good)),missing_ratio=float(np.mean(~np.isfinite(a)))))
        for fold in data.cfg['outer_folds']:
            tr=data.rows(fold['start'],504,top50=True);te=data.test_rows(fold['start'],fold['end']);tv=np.asarray(data.x[tr,j],float);vv=np.asarray(data.x[te,j],float)
            if np.isfinite(tv).sum()<100 or np.nanstd(tv)<1e-10:continue
            cuts=np.unique(np.nanquantile(tv,[.2,.4,.6,.8]));tb=np.digitize(tv,cuts);vb=np.digitize(vv,cuts)
            for b in range(len(cuts)+1):
                a=tr[(tb==b)&np.isfinite(tv)];q=te[(vb==b)&np.isfinite(vv)]
                if len(a)<20 or len(q)<5:continue
                mean=data.meta.realized_return.iloc[a].mean();r=data.meta.realized_return.iloc[q];pred=int(mean>0)
                day=pd.DataFrame(dict(date=data.meta.date.iloc[q].to_numpy(),r=r.to_numpy())).groupby('date').r.mean();lo,hi=mbb_mean(day)
                quantiles.append(dict(fold=fold['start'],feature=name,bin=b,cutpoints=str(cuts.tolist()),training_mean=mean,prediction=pred,rows=len(q),days=len(day),mean_return=r.mean(),up_probability=r.gt(0).mean(),mean_abs_return=r.abs().mean(),bucket_score=(2*pred-1)*r.mean(),return_ci_low=lo,return_ci_high=hi,score_contribution=(2*pred-1)*r.sum()/len(te)))
    pd.DataFrame(records).to_csv(data.root/'freshness_distribution_shift.csv',index=False)
    original=pd.read_csv(data.root/'feature_quantile_results.csv');original=original.loc[~original.feature.isin(names)]
    pd.concat([original,pd.DataFrame(quantiles)],ignore_index=True).to_csv(data.root/'feature_quantile_results.csv',index=False)


def score_plots(data,results,daily):
    # Includes all recipes in the comparison; highlight small declared families
    # in detailed plots to keep labels readable, not only the winning fold/model.
    fig,ax=plt.subplots(figsize=(12,15));q=results.sort_values('score')
    y=np.arange(len(q));ax.errorbar(q.score,y,xerr=[q.score-q.ci_low,q.ci_high-q.score],fmt='o',markersize=3,capsize=2)
    ax.set_yticks(y,q.model,fontsize=7);ax.axvline(0,color='gray',lw=.8);ax.set_xlabel('Official score; 95% date-block bootstrap CI (not selection-adjusted)');fig.tight_layout();fig.savefig(data.root/'model_score_comparison.png',dpi=150);plt.close(fig)
    names=['always_down','current_elastic_C','inner_selected_phase3','ridge_finance','logistic_return_raw','market_arx','two_stage_panel_partial','lgb_regression']
    fig,axs=plt.subplots(2,1,figsize=(14,9),sharex=True)
    for name in names:
        q=daily.loc[daily.model.eq(name)].sort_values('date')
        if q.empty:continue
        axs[0].plot(q.date,q.cumulative_score,label=name,lw=1);axs[1].plot(q.date,q.score,label=name,lw=.6,alpha=.65)
    axs[0].set_ylabel('Cumulative official score (sum; no compounding)');axs[1].set_ylabel('Daily official score');axs[0].legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(data.root/'cumulative_daily_score.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(14,11),sharex=True)
    for ax,w in zip(axs,[20,60,120]):
        for name in names:
            q=daily.loc[daily.model.eq(name)].sort_values('date')
            if len(q):ax.plot(q.date,q[f'rolling_{w}'],label=name,lw=1)
        ax.axhline(0,color='gray',lw=.6);ax.set_ylabel(f'{w}-date rolling mean score')
    axs[0].legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(data.root/'rolling_score_comparison.png',dpi=150);plt.close(fig)


def pairwise_checks(data,daily):
    pairs=[('logistic_return_raw','logistic_unweighted'),('lgb_classifier_return_raw','lgb_classifier_unweighted'),('xgb_classifier_return_raw','xgb_classifier_unweighted'),
        ('two_stage_ridge','ridge_finance'),('two_stage_panel_fixed','ridge_finance'),('two_stage_ridge','market_arx'),('two_stage_garch','two_stage_ridge'),('ridge_top50_only','ridge_finance'),('ridge_statistical','historical_stock_mean')]
    records=[]
    for name,base in pairs:
        a=daily.loc[daily.model.eq(name),['date','score']];b=daily.loc[daily.model.eq(base),['date','score']]
        merged=a.merge(b,on='date',suffixes=('','_base'),validate='one_to_one');delta=merged.score-merged.score_base
        lo,hi=mbb_mean(delta);h=hac_mean(delta)
        records.append(dict(model=name,control=base,excess_score=float(delta.mean()),ci_low=lo,ci_high=hi,hac_p=h['p'],days=len(delta)))
    out=fdr(pd.DataFrame(records),p='hac_p');out.to_csv(data.root/'specific_model_pairs.csv',index=False);return out


def run(data):
    aggregate(data);results,daily,paired,folds=selections(data);specific=pairwise_checks(data,daily);path=coefficient_paths(data);snap=inventory(data);audit=git_audit(data);freshness_diagnostics(data);score_plots(data,results,daily)
    root=data.root;target=pd.read_csv(root/'target_statistics.csv');fs=pd.read_csv(root/'feature_statistics.csv');ic=pd.read_csv(root/'feature_ic.csv');red=pd.read_csv(root/'feature_redundancy.csv');pca=pd.read_csv(root/'pca_analysis.csv');ts=pd.read_csv(root/'time_series_tests.csv');sets=pd.read_csv(root/'feature_set_definitions.csv')
    features=ic.loc[ic.period.eq('all')].sort_values('q_by').head(12)
    if features.empty:features=ic.loc[ic.period.eq('all_history')].sort_values('q_by').head(12)
    # Existing CSV uses period 'all'; accept explicit provenance, do not invent.
    if features.empty:features=ic.loc[ic.period.eq(ic.period.iloc[0])].sort_values('q_by').head(12)
    years=ic.loc[ic.period.astype(str).str.fullmatch(r'20\d\d')]
    stability=years.groupby('feature').agg(years=('mean_ic','size'),positive_years=('mean_ic',lambda x:x.gt(0).sum()),negative_years=('mean_ic',lambda x:x.lt(0).sum()),significant_by_years=('q_by',lambda x:x.lt(.05).sum())).reset_index()
    stability.to_csv(root/'feature_stability.csv',index=False)
    freshness=fs.loc[fs.freshness_metadata];rr=red.merge(fs[['feature','freshness_metadata']],on='feature',validate='one_to_one');meta_red=rr.loc[rr.freshness_metadata]
    weighted=results.loc[results.model.str.contains('logistic|classifier')];weighted.to_csv(root/'weighted_classification_results.csv',index=False)
    windows=results.loc[results.model.str.contains('ridge_window|ridge_finance|ridge_recency|ridge_top50')];windows.to_csv(root/'training_window_comparison.csv',index=False)
    shapes=pd.read_csv(root/'feature_quantile_results.csv').groupby(['fold','feature']).apply(lambda q:pd.Series({'training_curvature':float(q.sort_values('bin').training_mean.diff().diff().mean()),'training_slope_sign_changes':int(np.sum(np.diff(np.sign(np.diff(q.sort_values('bin').training_mean)))!=0)) if len(q)>2 else 0,'note':'Descriptive shape, not a significance test; bin directions chosen only on training data'}),include_groups=False).reset_index();shapes.to_csv(root/'quantile_shapes.csv',index=False)
    robust=[]
    for name in results.model:
        p=paired.loc[paired.model.eq(name)&paired.baseline.isin(['always_down','current_elastic_C'])]
        if len(p)==2 and p.ci_low.gt(0).all() and p.q_by.lt(.05).all():robust.append(name)
    market=results.loc[results.model.str.startswith('market_')];stock=results.loc[results.model.str.contains('two_stage|panel_|ridge_finance|ols_finance')]
    market.to_csv(root/'market_model_comparison.csv',index=False);stock.to_csv(root/'stock_model_comparison.csv',index=False)
    byyear=pd.read_csv(root/'model_year_results.csv');chosen=pd.read_csv(root/'inner_selected_policy.csv')
    failed=folds.loc[~folds.status.eq('ok')];fail_inner=[]
    for stage in ['D','E','F']:
        p=root/f'inner_trials_{stage}.csv'
        if p.exists():
            f=pd.read_csv(p);fail_inner.append(f.loc[~f.status.eq('ok')])
    failed.to_csv(root/'failed_outer_fits.csv',index=False)
    if fail_inner:pd.concat(fail_inner).to_csv(root/'failed_inner_fits.csv',index=False)
    md=json.loads((root/'experiment_metadata.json').read_text());verify_protected(md['production_hashes'])
    current_diag=json.loads((root/'current_elastic_regularization_diagnostic.json').read_text())
    best_accuracy=results.sort_values('accuracy',ascending=False).iloc[0]
    best=results.iloc[0];current=results.loc[results.model.eq('current_elastic_C')].iloc[0];down=results.loc[results.model.eq('always_down')].iloc[0]
    market_ar=ts.loc[ts.entity.eq('market_Top50')&ts.period.eq('all_history')]
    shadow=list(root.glob('shadow*/*/*/metadata.json'))
    report=f'''# Phase 3 Financial Statistical Analysis — {data.cfg['experiment_id']}

本研究已執行金融統計診斷、訓練期特徵篩選、三個 chronological inner windows、三個既有 outer folds 的完整模型比較。正式模型、11/17 原始輸出與 submission 的 SHA-256 均維持不變。

**這些 outer dates 已在先前研究曝光，只是 development diagnostics；不是新的獨立 Final Test。** 最高歷史分數不能據此部署。候選、失敗 fits、全部 inner trials、每日分數與每折結果均保留。未使用 11/17 真實標籤，未強制方向比例。

## 資料、切分與推論範圍

- 固定 C Freshness feature cache：`{data.source.relative_to(ROOT)}`；SHA-256 `{digest(data.source)}`。
- {len(data.dates)} 個日期、{len(data.meta)} 個股票日期輸入、100 股；{len(data.names)} 個候選數值 Features。目標為原始 adjusted close/open 的 intraday return，沒有填補 Labels。
- 沿用 2024、2025、2026 至 11/16 三個 outer folds，評分共同 {len(data.validation_dates)} 個完整交易日、{len(data.validation_dates)*50} 筆 Top50。每年起點訓練一次，infer 時只能取得已公布歷史 Labels。新增候選必須完成三個 inner windows 才能選參數。Current ElasticNet C是先前凍結control，保留原本2 trials/單一60日inner的結果，不事後重選或偽裝成新三窗口程序。內層為截止前最後三段各40個候選交易日，缺標籤日期不評分；實際起迄和筆數在 inner_trials CSV。
- 預設504交易日訓練；另以同一 Ridge 比較126/252/504/756/expanding與半衰期126 recency。不做全模型全窗口笛卡兒積。
- imputation、scaling、variance filtering、dedup、statistical selection、PCA、spline knots、quantile cutpoints 在每個訓練區間重新 fit。全歷史 EDA 僅供描述，沒有用其全期 q-value 直接選 inner Features。
- 日期為推論單位：每日先將同日股票合成 Score；HAC lag10、95% moving-block bootstrap（block10、1000 replicates、seed42），保留同日橫截面相依性。每日相等50股，因此 mean daily score 等於 pooled official score。ICIR=每日 rank IC 的平均/樣本標準差，不年化。全域共同特徵的市場檢定只用日期，不把100份重複值當獨立樣本。
- 數值cache為float32以控制RAM，目標與Score計算float64；fit dtype由library與preprocessing決定，Ridge+onehot為float64，market Ridge/OLS等可能為float32。原manifest的「所有fitters都float64」描述已以precision_manifest_correction.json更正，原檔保留。model_numeric_dtypes.csv列出實際係數dtype；沒有做完整精度敏感度實驗，不能將數值差異當成已證實的表現原因。
- 配對差分同一日期；模型多重比較另給 HAC p、BH/BY q。本階段block10與先前診斷block5不同，因此CI端點可能不同，Score本身保持一致。Bootstrap CI 不是 search-adjusted CI；即使 q 顯著，也不能消除資料已曝光造成的選模偏誤。
- 固定當前 Top50/Top100，沒有歷史成分名單，**無法排除 survivorship bias**。企業行動調整版本與 bootstrap 前實際發布時點未知；沿用保守延遲，不能聲稱已還原真正歷史 PIT。原始期間缺失與交易日曆估計限制見既有 protocol。

## 1. Target、時間序列與 Top100 適用性

{table(target,['universe','rows','mean','median','std','skew','excess_kurtosis','positive_ratio','zero_ratio','daily_mean_ci_low','daily_mean_ci_high'])}

Top50 全期平均偏負，但其日期 bootstrap CI 是否跨零須依上表判讀，不能將負均值直接當永久結構。額外50股相對Top50的配對每日平均差：

{table(pd.read_csv(root/'universe_comparison.csv'))}

額外股票有不同報酬與風險分布，不能默認可交換；`ridge_top50_only` 與 Top100 Ridge 比較提供模型層面的證據，尚無歷史成分清單或產業資料來識別成因。極端值保留，未刪除或事後 winsorize；heavy tails 表現為上表正的 excess kurtosis。

市場 AR(1)、ARCH（不同檢定可能使用不同有效樣本）：

{table(market_ar,['period','ar1_effect','ar1_low','ar1_high','ar1_p','arch_aux_r2','arch_p','contiguous_n'])}

AR1 effect 使用所有相鄰且都有有效值的日期對；ACF/PACF、ADF/KPSS、Ljung-Box/ARCH 使用最長連續有效區段（all-history market僅上表 contiguous_n），沒有填補 Labels。完整每股/每年結果在 time_series_tests.csv，不能把長期平均負報酬、波動叢聚或 ARCH 顯著當成可預測方向。ADF/KPSS 與可預測性也不是等價命題。AR1 CI 跨零顯示單一均值回復訊號不穩健，實用價值由共同 OOS 模型比較判斷。

## 2. 哪些 Features 有訊號，哪些是冗餘？

以日期 HAC/FDR 檢定，全期 time-series BY q<0.05 有 {int(fs.ts_q_by.lt(.05).sum())} 個，market daily BY q<0.05 有 {int(fs.market_q_by.lt(.05).sum())} 個。橫截面 IC 排序如下；全期描述顯著不代表是獨立驗證後的可交易訊號：

{table(features,['feature','mean_ic','ic_std','icir','n_dates','ci_low','ci_high','q_by'])}

同日r與epsilon的橫截面排序完全相同，因此CS IC本身不能證明可預測共同市場方向。波動率/ATR 類的負 rank IC 相對突出；可能包含個股持續風險差異或靜態股票效果，不能直接解讀成因果。feature_stability.csv 保留逐年正負與 BY 顯著年份；feature_statistics.csv 同時列 within-stock Pearson/Spearman、residual correlation、日期市場相關與 MI。MI 只用第一個 outer train 的日期平衡子樣本，沒有可用的 cluster-valid p-value，不以 MI 大小宣稱顯著。

Freshness metadata {len(freshness)} 欄，其中 reference train constant {int(meta_red.constant.sum())}、near-constant {int(meta_red.near_constant.sum())}。全部 {len(red)} 欄中 constant {int(red.constant.sum())}。reference train nonconstant={int(pca.nonconstant_features.iloc[0])}、相關去重後={int(pca.dedup_features.iloc[0])}、effective rank={pca.effective_rank_full.iloc[0]:.4f}。高度冗餘不表示可忽略監控；新型 missingness 在 historical bootstrap 缺乏變化，歷史評估無法確認其未來預測力。freshness_distribution_shift.csv另外對照各年度與11/17實際early snapshot的age/missingness；train的保守延遲與當前已取得版本可能形成資訊年齡的分布差異，不能默認訓練常數會在未來保持常數。

五種 feature profiles（各 outer train 欄數，inner 仍獨立重 fit）：

{table(sets.groupby(['fold','profile']).size().reset_index(name='features'))}

Statistical profile 使用各自 training 的日期clustered pooled association BY≤0.10 且2/3段同號（這個screen不是純within-stock TS，不能與上面的TS diagnostic混稱），或 CS rank-IC BY≤0.10 且3/3段同號，最多40欄；沒有候選時明確 fallback 至預先定義 finance。不是使用全歷史 EDA q-value。PCA比較用 train去重數值的10 components。VIF只對金融精簡集合估計，未對奇異完整矩陣謊稱可識別的 VIF。

分位數結果在 feature_quantile_results.csv：每折訓練切點與 direction、各 bin 的未知後續平均 return、上漲率、絕對 return、bucket score、日期 bootstrap CI、對全折 score 的加總 contribution。quantile_shapes.csv 僅描述訓練 bin曲率/斜率變化；沒有將視覺 U型或 threshold 宣稱成正式顯著。

## 3. 為何原 ElasticNet 只剩四個係數？

直接重建原模型同一訓練矩陣：alpha_max={current_diag['alpha_max']:.12f}，現有alpha/alpha_max={current_diag['alpha_ratio']:.4f}（約65.3%），n={current_diag['training_rows']}，label cutoff={current_diag['label_cutoff']}。原模型 alpha=0.001570297088、l1_ratio=0.588792635777，作用於約百分點尺度 Target；標準化後 X 與微弱 Target covariance 尺度接近懲罰門檻。高共線性、原始 Target 尺度與 L1 soft thresholding 一起造成稀疏，四個非零不是程式壞掉的證據。原診斷的 raw predictions 有50個不同負值，非字面常數。

新實驗每個 training fit 依 alpha_max=max(abs(X_centered.T@y_centered))/n/l1_ratio，測試1、0.1、0.01倍，l1_ratio=0.2/0.6/1（1=Lasso）。alpha_max 所在全零解有自動化測試。原尺度、scaled-y及完整feature舊式stock encoding各自是獨立候選，scaled-y最後逆轉成return；不能把相同數字alpha當跨尺度同等懲罰。nonzero增加或方向較平均不是選模目標。

regularization_path.csv 含每折 train/inner/OOS Score、alpha_max、實際alpha、nonzero、prediction std、all-up/down、dual gap與迭代數。regularization_all_trials.csv保留內層與外層路徑；coefficient_paths.csv及圖保留係數。max_iter/tolerance與 convergence warnings 在 checkpoint/inner-trial logs，未掩蓋不收斂結果。

## 4. 模型比較：完整共同日期結果

{len(results)} 個完整模型/策略（含5 baselines、原Current C、inner-selected policy）；outer失敗 {len(failed)} 筆，完整失敗記錄保留。最高點估計 `{best.model}` Score={best.score:.9f}，Accuracy={best.accuracy:.4%}，Daily SD={best.daily_std:.6f}。這是已曝光歷史排序，**不是部署選擇**。Accuracy最高值為{best_accuracy.accuracy:.4%}，Always-Down與alpha_max全零ElasticNet等多個候選平手；Score最高的Ridge Accuracy較低。不能由Accuracy高低推論Score優劣。

{table(results,['model','score','accuracy','daily_std','positive_day_ratio','all_down_ratio','all_up_ratio','max_drawdown','excess_over_always_down','excess_over_current_elastic_C'])}

Current ElasticNet C Score={current.score:.9f}；Always-Down={down.score:.9f}。完整 CSV 亦含平均每日分數、累積分數、bootstrap CI、日期數；所有683日分數與20/60/120日 rolling score 在 daily_scores.csv。累積曲線是每日官方分數加總，最大回撤也在此線性 Score 曲線上，**不是可交易組合複利淨值**。

僅依每折 inner score 在候選之間選擇的策略如下，該策略不讀 outer 分數選winner：

{table(chosen)}

實際inner-selected策略Score={results.loc[results.model.eq("inner_selected_phase3"),"score"].iloc[0]:.9f}，低於Current C，說明本輪增加候選與調參並沒有轉化為可靠的選模增益。策略仍受既有資料與候選設計曝光限制，列入 `inner_selected_phase3` 供診斷，不能宣稱獨立 Final Test。

## 5. 市場方向、個股相對報酬與分解

{table(market,['model','score','accuracy','daily_std','excess_over_always_down','excess_over_current_elastic_C'])}

{table(stock,['model','score','accuracy','daily_std','excess_over_always_down','excess_over_current_elastic_C'])}

市場模型每交易日一筆 Top50等權m_t，residual target一律 r_i,t−m50,t，即使訓練用Top100也不改基準。infer只使用已知X與已公布市場Labels，從未使用當天realized m_t或time fixed effect。Two-stage先預測market及stock residual，再用當天**預測**Top50 residual均值做零均值投影，沒有讀當日Target。固定效果用within-stock去均值Ridge；partial pooling是method-of-moments empirical Bayes收縮，**不是完整ML/REML mixed-effects估計**。Factor residual為train-only PCA+Ridge。無可信產業分類，Sector model未執行。

本輪所有market-only候選的Score點估計都低於Always-Down，市場共同方向沒有呈現可靠增益；股票橫截面排序關係較清楚，但不能據此認定市場方向已被學會。Two-stage Ridge相對direct finance Ridge的點估計提高，仍低於Current C；GARCH的額外改善很小。各項配對CI在specific_model_pairs.csv，不能從單一年度推論分解必然有效。Market-only、direct、two-stage以同一Score比較，市場模型忽略個股異質性，residual IC顯著也不保證能跨越市場方向門檻。VAR僅3維、lag1，對尚未公布日做多步forecast；GARCH(1,1)只作條件尺度與market feature，不單獨以波動率決定漲跌。

## 6. Weighted Classification 與傳統/非線性方法

{table(weighted,['model','score','accuracy','daily_std','excess_over_always_down','excess_over_current_elastic_C'])}

官方Score=mean(abs(r))−2×mean(abs(r)×方向錯誤)，零報酬貢獻0。樣本權重直接為 abs(original return)，只在fit使用，未clipping、未normalization、未加floor。Weighted classifier的數值不是一般上漲機率；分類門檻0.5，return regression門檻0。Market logistic以訓練正負報酬幅度轉成expected-return單位，再用0門檻，避免誤用0.5。C值需獨立inner選擇，未把權重比例與正則化互動忽略。

本輪三種raw-weighted分類器的整體Score點估計均低於其unweighted版本，未呈現提高官方Score的證據；這不等於已證明加權方法必然有害，配對CI亦須考慮。

{table(specific.loc[specific.model.str.contains("return_raw")])}

一般/weighted Logistic、LightGBM、CPU XGBoost，以及 Ridge、Lasso/ElasticNet、Bayesian、OLS、Huber、GAM spline、LGB regression 均按共同日期列入完整表。GAM為訓練分位數knots的加性B-splines+Ridge，沒有宣稱使用未執行的專用GAM套件。模型有效與否依Score/CI，不由傳統或ML名稱決定。

## 7. 訓練窗口、資訊限制與可確認的超額分數

{table(windows,['model','score','accuracy','daily_std','excess_over_always_down','excess_over_current_elastic_C'])}

每年結果 model_year_results.csv、各模型regime結果 model_regime_results.csv；regime用當時已知lagged市場Features：pre2024用截至前一日的expanding median（至少60筆），2024以後固定pre2024門檻，未知值明確保留unknown；年度/月度target及rolling分布完整保留。短窗口 vs長窗口/recency結果可提示漂移，但同時混雜估計誤差與股票組成，不能只憑表現識別因果。

同時對兩個baseline「配對95% MBB下限>0且BY q<0.05」的歷史候選：{', '.join(robust) if robust else '無'}。此為未完全修正研究設計曝光的探索性證據；實際部署仍需新的prospective日期。完整每個候選對兩個baseline的差、CI、HAC p與BH/BY q見 paired_score_differences.csv。

Accuracy限制不能歸因單一因素：正則化確實收縮但降低懲罰不必然提高Score；TS/market顯著訊號少顯示可辨識資訊弱；Top50/額外50分布不同、逐年Score與lagged regime顯示潛在漂移。歷史下載快照與provider發布定義缺失，無法將資訊不足、非平穩性、未校準模型或資料版本效果分開識別。

## 8. Early vs final snapshot 與 provider date

已存 {len(snap)} 次實際預測輸入，時段統計：{snap.period.value_counts().to_dict() if len(snap) else {}}。去重snapshot_id後才代表不同input版本；重複跑相同檔案不等於美股更新。沒有06:00/08:30實際版本就沒有early/final配對Score，**沒有補造任何歷史時間快照**。

重要可用性疑點：早期input的 ^GSPC/__ret_1 source_date=2026-11-16，但取得時間在台北11/17約02:37–03:18。如果provider date代表美東交易日的**最終收盤值**，11/16 16:00 ET=台北11/17 05:00，早期當下尚未完成；若它是台北日期、即時行情或其他供應商定義則需來源規格確認。這是條件性風險，不能直接斷言某筆是已公布最終收盤或資料錯誤。NYSE一般核心交易時間至16:00 ET，當日非其列示假日，依[NYSE官方交易時間](https://www.nyse.com/trade/hours-calendars)及zoneinfo時區換算。

provider_date_audit.csv保留input值、source date、實際as_of與條件假設。**first_seen證明檔案已取得，不保證provider欄位真實發布定義。** 目前相關research shadows deployment_eligible=false；正式原模型不動，不能把這批資料當已通過完整可用性認證。

## 9. Shadow、部署條件、Ensemble及H200後續

已保存research shadow metadata {len(shadow)} 份（原始預定5模型，以及看過development diagnostics後才提出的2個探索候選分開保存）；沒有新標籤時沒有prospective評估結果。協定receipt在11/17收盤後實際記錄，future evidence最早自11/18起；不可把本次18點之後訓練的模型說成凌晨已完成的預測。候選固定為 Ridge finance、較弱正則化EN、raw-weighted Logistic、market ARX、two-stage partial pooling，參數只由當前可用的三個inner windows選擇。11/17 shadow是回溯pipeline檢查，不是新的未曝光測試。額外Ridge statistical與GAM cohort明確標記post-hoc discovery，沒有將它們偽裝成原始預註冊候選；另凍結prospective_protocol_exploratory.json與實際timestamp receipt，未來BY比較須同時涵蓋全部7模型。

預先凍結 prospective_protocol.json：從協定實際記錄後下一交易日起，收集early/post-US/final實際配對快照；至少120個完整配對日期一次性分析，10日block bootstrap、10000replicates、BY修正；要求對Always-Down與凍結Current C的超額下限均>0、兩個60日半段均為正、品質與可重現性檢查通過、provider定義確認，再人工審核，不自動部署。失敗快照與漏日也要完整報告，不能只刪掉不利日。

最值得觀察的歷史候選為 **Ridge statistical**：30–40個訓練期篩選Features，Score={best.score:.9f}、daily SD={best.daily_std:.6f}，相對Current C的較低波動與較高點估計值得追蹤，但兩個配對CI仍跨零；GAM為第二個探索候選。不能因為歷史排序較高就取代目前模型。研究建議是保留這兩個明確標記探索性的候選，以及**原先內層選擇候選**做shadow，以完整paired excess證據決定是否值得部署，並先補可驗證的盤前資料。下一步ensemble可預先固定market+residual模型與direct模型的return平均，或以training-only nested stacking學權重；本輪沒有選取outer表現最好的混合比例，也未實際訓練ensemble，避免增加選模偏誤。

H200優先順序：先同資料/切分重現CPU baseline；確認timestamp與新增真實snapshot後，小型GPU XGBoost；再比較有明確lag/availability mask的多股joint與小型時序網路。只在inner score有可重現增益時增加預算。目前安裝的是CPU wheel；H200需在獨立環境改裝GPU支援的XGBoost並另存環境鎖，單改device不足，見[XGBoost官方安裝文件](https://xgboost.readthedocs.io/en/stable/install.html)。PyTorch、深度神經網路、GPU HPO與H200速度測試**尚未執行**，不宣稱GPU天然改善可預測性。

## 10. 可重現、運算與GitHub

見 [執行與遷移文件](../../../docs/STATISTICAL_RESEARCH.md)。命令：`.venv/bin/python -m src.statistical_research --stage A` 至 `G`；獨立config、來源hash、原碼archive、每fit checkpoint保留。runtime_summary.csv記錄實際時間（含中斷事件），experiment_metadata.json記錄版本/RAM/production hashes。Stage D曾因rowwise baseline效能中斷，Stage E亦先中斷以將重複的Top50 membership計算移至日期迴圈外（逐值等價測試），自動串接曾啟動Stage F後立即中斷，待E完整完成才重跑F。所有中斷事件與重用清單均保留；與NumPy等價實作有逐值測試；checkpoint_equivalence_reuse.json列出只重用未改估計器的inner fits，原始checkpoint仍保留。外層重新運算，沒有用分數更改方向。最後亦修正新EDA中pre2024 regime不可使用整段參考期門檻的問題，並加入未來變動不影響過去regime的測試；重跑EDA，不改任何模型分數。修正時Pandas read-only array錯誤的失敗事件亦如實保留。

Git audit：已有 {audit['tracked_sensitive_or_bulk_files']} 個dataset/submission等敏感或大型檔被Git追蹤、約{audit['tracked_bytes']/1024/1024:.1f} MiB。新增ignore無法移除既有history，**不要直接push目前repository**。未刪除、untrack或改寫history；應建立經審核的source-only export並私下搬資料。報告本身也可能含競賽摘要/機器路徑，公開前須審核授權。

本輪沒有可信產業分類、沒有真正歷史下載快照、沒有06/08:30配對、沒有未曝光final labels、未做完整MixedLM、未做所有模型×窗口×參數笛卡兒積、未執行大型深度學習。這些是明確限制，未用空白結果冒充完成。

## 圖表與完整輸出

![Target distribution](return_distribution.png)
![ACF PACF](acf_pacf.png)
![Correlation and PCA](redundancy_pca.png)
![Rolling IC and quantile](ic_quantile.png)
![ElasticNet path](elastic_coefficient_path.png)
![All model scores](model_score_comparison.png)
![Daily and cumulative score](cumulative_daily_score.png)
![Rolling score](rolling_score_comparison.png)

所有指定CSV均在本目錄。inner_trials_D/E/F.csv保留全部搜尋結果；fold_results.csv保留所有outer folds及失敗；完整OOF逐股預測在isolated artifacts `oof_predictions.pkl`，不放Git。測試結果另存 `test_results.txt` / `tests.xml`。Production hash核對見production_integrity.json；verify_statistical_research.py核對全部共同日期、828 inner fits與177 outer fits。另以 `.venv/bin/python -m src.statistical_research.replay` 對七個已保存native模型做不重訓的實際snapshot重播，結果見shadow_replay_verification.json（native重複逐值一致、CSV容差1e-12與方向/順序完全一致）。
'''
    (root/'REPORT.md').write_text(report)
    json_write(root/'production_integrity.json',dict(status='unchanged',checked_files=md['production_hashes']))
    return dict(complete_models=len(results),fold_rows=len(folds),historically_robust=robust,best_point_estimate=best.model,report=str(root/'REPORT.md'),shadow_metadata_files=len(shadow))
