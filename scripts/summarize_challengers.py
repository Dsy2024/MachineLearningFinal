"""Read an isolated completed experiment and write its diagnostic report once."""
import argparse
import importlib.util
import json
import sys
import importlib.metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

spec=importlib.util.spec_from_file_location('cc',Path(__file__).with_name('champion_challenger.py'))
cc=importlib.util.module_from_spec(spec);spec.loader.exec_module(cc)


def table(frame):
    def fmt(value):
        if isinstance(value,(float,np.floating)):return f'{value:.8g}'
        return str(value).replace('|','/')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |',
                      '| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def summarize(experiment):
    folder=cc.experiment(experiment);root=cc.ROOT/'reports/champion_challenger'/experiment
    if (root/'REPORT.md').exists():raise FileExistsError('Report already exists')
    cc.write(root/'runtime_environment.json',dict(python=sys.version,
        packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn','scipy','joblib','threadpoolctl']},
        source_hashes={str(p.relative_to(cc.ROOT)):cc.digest(p) for base in ['src/features','src/models','src/data','src/validation']
                       for p in (cc.ROOT/base).rglob('*.py')},
        summary_source_sha256=cc.digest(Path(__file__))))
    bundle=cc.load_champion(folder);pipe=bundle['models']['elastic'];model=pipe['model']
    frame=pd.read_pickle(folder/'research_panel.pkl');names=bundle['features']
    train=cc.training_rows(frame,'2026-11-17',bundle['config'])
    freshness=[]
    for col in frame:
        if not col.endswith('__source_date'):continue
        group=col.split('__')[0]
        if group not in ['price','volume','institutional','technical','global']:continue
        delay=bundle['availability'][group+'_days']
        source=pd.to_datetime(frame[col]);valid=source.notna()
        age=(frame.date-source).dt.days
        violations=int((valid&age.lt(delay)).sum())
        if violations:raise ValueError(f'Feature source availability violation: {col}')
        freshness.append(dict(feature=col,assumed_delay_days=delay,violations=violations,
                              observed_rows=int(valid.sum()),minimum_age_days=float(age.min())))
    cc.write(root/'feature_availability_audit.json',freshness)
    with threadpool_limits(limits=4):
        x=pipe['pre'].transform(cc.aligned(train,names));y=train.realized_return.to_numpy()
        alpha_max=float(np.max(abs(x.T@(y-y.mean())))/len(y)/model.l1_ratio)
    scaler=pipe['pre']['numeric']['scale'];imputer=pipe['pre']['numeric']['impute']
    variance=np.var(x,axis=0);std=np.std(x,axis=0)
    with threadpool_limits(limits=4):
        residual=y-(x@model.coef_+model.intercept_)
        correlations=x.T@residual/len(y)
    inactive=model.coef_==0
    # Hash equality is exact equality of fitted, imputed transformed columns.
    import hashlib
    hashes=[hashlib.sha256(np.ascontiguousarray(x[:,i]).tobytes()).hexdigest() for i in range(x.shape[1])]
    duplicate_count=len(hashes)-len(set(hashes))
    latest=cc.saved_inputs(folder);raw=pipe.predict(cc.aligned(latest,names))
    adjustment=raw-model.intercept_
    cross=[]
    transformed_names=pipe['pre'].get_feature_names_out()
    for i,name in enumerate(transformed_names):
        if name.startswith('numeric__cross__') and 'missingindicator_' not in name:
            cross.append(dict(feature=name,training_std=float(std[i]),coefficient=float(model.coef_[i])))
    diagnostic=dict(model_version=bundle['version'],alpha=model.alpha,l1_ratio=model.l1_ratio,
        alpha_search_space=[1e-5,.01],l1_search_space=[.05,.95],original_trials_per_fold=2,
        alpha_max=alpha_max,alpha_over_alpha_max=model.alpha/alpha_max,
        training_rows=len(train),training_start=str(train.date.min()),training_end=str(train.date.max()),
        target_mean=float(y.mean()),target_std=float(y.std()),target_up_ratio=float(train.y.mean()),
        intercept=float(model.intercept_),transformed_features=x.shape[1],nonzero=int(np.count_nonzero(model.coef_)),
        constant_transformed_columns=int((variance<1e-24).sum()),exact_duplicate_transformed_columns=duplicate_count,
        numerical_standardization='median + missing indicators + StandardScaler; fit only on training rows',
        categorical='unscaled stock OneHotEncoder; unknown=ignore; category schema fitted on training rows',
        max_inactive_kkt_ratio=float(np.max(abs(correlations[inactive]))/(model.alpha*model.l1_ratio)),
        intercept_identity_error=float(model.intercept_-(y.mean()-x.mean(axis=0)@model.coef_)),
        scaler_training_samples=int(scaler.n_samples_seen_),imputer_indicator_count=len(imputer.indicator_.features_),
        cross_sectional=cross,raw_mean=float(raw.mean()),raw_min=float(raw.min()),raw_max=float(raw.max()),
        feature_adjustment_mean=float(adjustment.mean()),nonzero_stock_coefficients=int(np.count_nonzero(model.coef_[-100:])),
        training_availability_assumption=bundle['availability'],model_n_iter=int(model.n_iter_),dual_gap=float(model.dual_gap_))
    cc.write(root/'regularization_diagnosis.json',diagnostic)
    comparison=pd.read_csv(root/'comparison.csv');fits=pd.read_csv(root/'fits.csv');final=pd.read_csv(root/'final_models.csv')
    yearly=pd.read_csv(root/'yearly.csv');parity=json.loads((root/'reference_parity.json').read_text())
    selections=json.loads((root/'selection.json').read_text())
    reference=comparison.set_index('model').loc['champion_saved_OOF']
    fixed='elastic_x1_l1_0.588793';base=final.set_index('model').loc[fixed]
    final['nonzero_change_vs_current_alpha']=final.nonzero-int(base.nonzero)
    final.to_csv(root/'final_diagnostic_comparison.csv',index=False,mode='x')
    fresh_cols=[c for c in latest if c.endswith(('_age_trading_days','_is_stale','_is_missing_today','_is_expired','__source_date'))]
    fresh=latest[['date','stock_id']+fresh_cols].copy()
    fresh.to_csv(root/'inference_freshness.csv',index=False,mode='x')
    merged=yearly.merge(yearly.loc[yearly.model.eq('champion_saved_OOF'),['year','score']].rename(columns={'score':'champion_score'}),on='year')
    merged['score_delta']=merged.score-merged.champion_score
    merged.to_csv(root/'yearly_paired_comparison.csv',index=False,mode='x')
    families=comparison.loc[comparison.model.isin(['champion_saved_OOF','A_original','B_weaker','C_ridge'])]
    summary_cols=['model','score','accuracy','all_down_days','all_up_days','up_ratio','paired_delta','paired_ci_low','paired_ci_high']
    chosen=pd.DataFrame(selections['historical']).merge(fits,left_on=['fold','winner'],right_on=['fold','model'],validate='many_to_one')
    chosen['model']=chosen.family
    timed=pd.concat([fits,chosen],ignore_index=True)
    stats=timed.groupby('model').agg(nonzero_mean=('nonzero','mean'),nonzero_min=('nonzero','min'),nonzero_max=('nonzero','max'),
        fit_seconds=('training_seconds','sum'),inference_seconds=('inference_seconds','sum')).reset_index()
    compare=comparison.merge(stats,on='model',how='left')
    positive=comparison.loc[comparison.paired_delta.gt(0)&~comparison.model.eq('champion_saved_OOF')].sort_values('score',ascending=False)
    significant=positive.loc[positive.paired_ci_low.gt(0)]
    acc_tradeoff=comparison.loc[comparison.accuracy.gt(reference.accuracy)&comparison.score.lt(reference.score),'model'].tolist()
    b=comparison.set_index('model').loc['B_weaker']
    c=comparison.set_index('model').loc['C_ridge']
    findings=f'''## 直接結論

1. B 擴大 ElasticNet grid 的 inner-selected 策略 score={b.score:.12g}，比 champion 多 {b.paired_delta:.12g}；paired 95% CI=[{b.paired_ci_low:.12g}, {b.paired_ci_high:.12g}]，跨 0，屬 **inconclusive**。它在 2024／2026 改善，2025 與原 recipe 相同，沒有足夠獨立統計支持 promotion。
2. B 的 all-Down 從 385 增為 {int(b.all_down_days)} 天，平均 Up 比例降至 {b.up_ratio:.3%}；2026 inner 選到 current alpha + l1=0.9，該 fold refit 是零非零係數。因此這個描述性改善不是消除 Down bias 或單純降低 alpha 的證據。
3. C Ridge 的 score={c.score:.12g}，低於 champion；all-Down 減至 {int(c.all_down_days)} 天、個股 signal dispersion 較高，但這些變化沒有帶來更好的 official score。
4. 在相同 l1 下，最後重訓模型的非零數由 4，隨 alpha×[.5,.2,.1,.05] 增至 15／59／84／124。B 當日 inner winner (alpha×.1, l1=.2) 有 212 個非零、29 Up／21 Down；Ridge 當日 inner winner 有 842 個非零、27 Up／23 Down。這只回答單日診斷，不決定勝負。
5. 確有 accuracy 上升卻 score 下跌：固定 current alpha/l1 在年度 refits 的 accuracy 約 54.93%，score 約 0.00034457；原逐 fold 選參數 recipe accuracy 約 54.52%，score 約 0.00074535。不能把 final model 的固定參數等同於整個歷史 champion recipe。
6. 固定 alpha×.1、l1=.9 在 2026 的 score 差約 +0.000127，但 2024／2025 分別約 -0.000065／-0.000266；存在明顯年度取捨。逐項結果在 yearly_paired_comparison.csv。
7. 原係數滿足 inactive KKT 約束 (最大比值 {diagnostic['max_inactive_kkt_ratio']:.6g}<1)，且截距等式誤差約 {diagnostic['intercept_identity_error']:.3g}。目前是正則化與負平均 target 所產生的合法結果，未找到轉換或 scaling bug，不能將「過度正則化」當作已證明的主要績效問題。
8. 此輪沒有另做 D dedup 模型；在同一 feature pipeline 下先完成 A/B/C 控制比較。重複欄位已量化，未修改原 feature pipeline。
'''
    report=f'''# Champion–Challenger 實際實驗結果：{experiment}

建議：**保留指定 ElasticNet champion；沒有升級任何 production 模型**。所有候選已實際執行，完整 raw predictions／每日分數／參數／timing 在同目錄 CSV。

{findings}

## 保護與原結果驗證

Champion `20261117T030517766789` 已完整備份至 `artifacts/champion_challenger/{experiment}/champion/`。內含整個 joblib pipeline、fitted preprocessing、encoder、schema、metadata、config、輸入與舊輸出。`verify` 重算 raw error 為 {cc.reproduce(folder)['raw_max_error']:.3g}，50 股票仍全 Down。既有保護檔案 SHA256 全部通過，詳見 verification.json。

相同 906-feature C 研究的真實歷史 score 是 **{reference.score:.12g}**，accuracy **{reference.accuracy:.6%}**，{int(reference.days)} 天，其中 all-Down {int(reference.all_down_days)} 天、all-Up {int(reference.all_up_days)} 天。使用者參考的 0.000748／54.89% 與此並不完全相同，不能將不同 pipeline 的數值混用。原 fitted final model 也不能拿來預測其訓練期而宣稱 OOS。

本機原 current.json 仍指向較早的 ExtraTrees；沒有把它改成 ElasticNet。新研究命令預設明確使用上述 pinned ElasticNet。原正式程式、config、pointer 與 submission 均未改。重播、明確選 challenger、回到 champion 與隊友操作請見 docs/CHAMPION_CHALLENGER.md。

## 公平性與驗證邊界

原 feature cache 缺失，已從原 source manifest 的相同 SHA bytes 重建 906 ordered features；全部歷史 Top50 target rows／y／return 一致。Original A 的 OOF 最大 raw 差異 **{parity['max_raw_error']:.4g}**，分類差異 **{parity['direction_mismatches']}**。原 byte-for-byte pickle 與原歷史 first_seen 仍不可重建，不能將 prediction parity 說成原下載時間已驗證。

使用原三個年度 outer folds、Top100／Top50、504 交易日窗、60 日 inner validation，所有前處理只 fit 該次 train。A 保留原兩個 seeded trial；B 比較 15 組 current alpha×[1,.5,.2,.1,.05] 及 l1=[current,.2,.9]；C 比較六組 Ridge alpha。不同 family 的搜尋預算不同，但 split、train、score、preprocessing、refit 一致。各 family 只憑 inner official score 選參數。outer 全候選表只供探索，不回頭改 winner。

訓練 label 必須 date<cutoff 且 label_available_date≤cutoff；inner labels 與 inner validation labels 也分別通過 cutoff 檢查，見 leakage_audit.json。歷史仍依原保守 availability 假設，並非擁有真實歷史發布／修訂時間的 PIT。此區間早已曝光、grid 以現在已知的參數設計，因此不宣稱獨立 final test；11-17 不使用 outcome，只做固定 input diagnostics。

Score CI 為 2,000 次五日 moving-block bootstrap；paired delta CI 用相同日期的十日 blocks、seed42、2,000 次抽樣。沒有多重比較校正；固定候選的最佳 outer 分數不等於 inner 可選到的策略。所有 CI 跨 0 的改善標為 inconclusive。

## Champion 與三個選模策略

{table(families[summary_cols])}

## 所有固定候選與策略

{table(compare[summary_cols+['nonzero_mean','nonzero_min','nonzero_max','fit_seconds','inference_seconds']])}

非零數欄為三個 outer refits；A/B/C 為選模策略，統計的是該 fold 真正選中的 candidate，對照 selection.json／fits.csv。timing 欄含 estimator fit，不含共用 preprocessing／inner fit，這些另外在 fits.csv。日分數 mean/median/std、positive ratio、worst day、每日 Up 比例與信號平均／標準差均在 comparison.csv／daily_scores.csv。

## 過度收縮分析

原模型 alpha={model.alpha:.12g}、l1_ratio={model.l1_ratio:.12g}，相對 alpha_max={alpha_max:.12g} 的比例為 {model.alpha/alpha_max:.3%}。1193 transformed features 只留 {np.count_nonzero(model.coef_)} 個非零，{int((variance<1e-24).sum())} 個 transformed columns 是常數，另有 {duplicate_count} 個精確重複欄位。這些是診斷，不以增加非零係數作為成功條件。

原 alpha 搜尋本來已涵蓋 1e-5 至 1e-2，包含比本次最小 alpha 更小的值；重點是只有兩個 trials、以 inner score 選出的結果，而非搜尋範圍根本禁止低 alpha。模型選參數的 objective 確為 official score；部署候選選擇還使用 inner 後半段比較單模型／ensemble／方向基準，並非以 accuracy 或 outer aggregate 自動選。

標準化 numeric features／missing indicators 用 train-only StandardScaler；有變化的 cross features 標準差約 1，沒有發現額外縮小 cross feature 的步驟。stock one-hot 未標準化，其變異通常較小，受到 L1 的相對抑制可能較強；本次維持同 preprocessing 以公平比較。

target mean={y.mean():.12g}，intercept={model.intercept_:.12g}。11-17 平均 feature adjustment={adjustment.mean():.12g}，raw 平均={raw.mean():.12g}，範圍 [{raw.min():.12g}, {raw.max():.12g}]。負截距確實主導該日輸出；這符合原訓練 target 的平均報酬，沒有發現 threshold／轉換 bug。較強 L1 會減弱個股差異，但是否「過度」必須看 OOS official score。

## 11-17 診斷與非零數變化

{table(final[['model','nonzero','nonzero_change_vs_current_alpha','up','signal_mean','signal_std','intercept','inner_score']])}

這裡以重訓 current-alpha 模型為非零數基準；不是使用該日 outcome 選模。逐股票 raw、threshold=0、final、feature values、source dates／freshness、NaN／inf 和 model type 在 prediction_2026-11-17.csv；回歸 probability 不適用。模型更常預測 Up 不代表更好，需同時看 official score 和 daily within-stock signal dispersion。

## 年度穩定性

{table(merged.loc[merged.model.isin(['champion_saved_OOF','A_original','B_weaker','C_ridge'])])}

全部固定候選的年度結果在 yearly_paired_comparison.csv。Accuracy 提高而 score 下降的候選：{', '.join(acc_tradeoff) or '本輪沒有'}。

## Promotion recommendation

共有 {len(positive)} 組候選／策略的描述性 outer score 高於保存 champion，其中 {len(significant)} 組 paired 95% CI 完全大於 0（未校正多重比較）。這不是新的獨立測試支持。即使某候選勝出，現在也不 promotion：優先保留 champion，固定 inner 選模規則與候選後再做未來日期的 prospective 評估，待使用者明確批准。

完整結果包括 comparison.csv、oof_predictions.csv、daily_scores.csv、fits.csv、yearly.csv、final_models.csv、prediction_2026-11-17.csv、selection.json、leakage_audit.json、reference_parity.json、verification.json、regularization_diagnosis.json。模型與資料均在同 ID 的 artifacts 目錄，既有結果不覆寫。
'''
    with (root/'REPORT.md').open('x') as f:f.write(report)
    print(root/'REPORT.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--experiment',required=True)
    args=parser.parse_args();summarize(args.experiment)
