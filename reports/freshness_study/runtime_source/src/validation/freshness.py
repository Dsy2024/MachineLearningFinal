"""Matched A/B/C study using the existing nested walk-forward implementation."""
import copy
import json

import pandas as pd

from src.common import json_write,path,provenance
from src.data.versioned import load_versioned
from src.validation.backtest import run as backtest
from src.validation.metrics import bootstrap


def run(cfg):
    cfg=copy.deepcopy(cfg)
    _,_,audit,_=load_versioned(cfg)
    cfg['_snapshot_id']=audit['snapshot_id'];cfg['_skip_scan']=True
    # Pre-specified representative families isolate policy effects without
    # changing or reimplementing the project's model estimators/search procedure.
    cfg['models']=cfg.get('freshness_models',['ridge','elastic','lgb_regressor'])
    root=path(cfg,'reports')/'freshness_study';root.mkdir(parents=True,exist_ok=True)
    from src.common import ROOT,digest
    import importlib.metadata
    sources={}
    for source in sorted((ROOT/'src').rglob('*.py')):
        target=root/'runtime_source'/source.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=source.read_bytes():
            raise ValueError('Study code changed; archive this report directory before a new protocol')
        if not target.exists(): target.write_bytes(source.read_bytes())
        sources[str(source.relative_to(ROOT))]=digest(source)
    json_write(root/'runtime_source/manifest.json',sources)
    json_write(root/'runtime_versions.json',{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','lightgbm','joblib','optuna']})
    json_write(root/'protocol.json',dict(**provenance(cfg),snapshot_id=audit['snapshot_id'],
        variants={'A':'No carry across missing dates','B':'Bounded per-feature carry','C':'Bounded carry plus age/missingness/expiration features'},
        historical_limitation=audit['warnings'],selection='Daily policy C fixed for instrumentation; outer results do not auto-select policy or change hyperparameters.'))
    comparisons,dailies,folds=[],[],[]
    reference=None
    for variant in ['A','B','C']:
        local=copy.deepcopy(cfg);local['feature_freshness']['variant']=variant
        local['reports']=str(root/variant)
        backtest(local)
        folder=root/variant/'backtest'
        summary=pd.read_csv(folder/'model_comparison.csv').assign(variant=variant)
        comparisons.append(summary)
        daily=pd.read_csv(folder/'daily_scores.csv',parse_dates=['date']).assign(variant=variant)
        dailies.append(daily)
        folds.append(pd.read_csv(folder/'fold_results.csv').assign(variant=variant))
        keys=daily.loc[daily.model==cfg['models'][0],'date'].tolist()
        if reference is None: reference=keys
        if keys!=reference: raise ValueError('A/B/C validation dates differ')
        for name,x in daily.groupby('model'):
            if x.date.tolist()!=reference: raise ValueError(f'Model coverage differs: {name}')
    comparison=pd.concat(comparisons,ignore_index=True);daily=pd.concat(dailies,ignore_index=True)
    fold=pd.concat(folds,ignore_index=True)
    comparison.to_csv(root/'model_comparison.csv',index=False)
    daily.to_csv(root/'daily_scores.csv',index=False);fold.to_csv(root/'fold_results.csv',index=False)
    paired=[]
    for name in comparison.model.unique():
        pivot=daily.loc[daily.model==name].pivot(index='date',columns='variant',values='score')
        for left,right in [('B','A'),('C','A'),('C','B')]:
            delta=pivot[left]-pivot[right];lo,hi=bootstrap(delta,cfg['bootstrap_samples'],cfg['seed'])
            paired.append(dict(model=name,comparison=f'{left}-{right}',score_delta=delta.mean(),ci_low=lo,ci_high=hi))
    paired=pd.DataFrame(paired);paired.to_csv(root/'paired_policy_differences.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(cfg['models']),2,figsize=(14,3*len(cfg['models'])),squeeze=False)
    for i,name in enumerate(cfg['models']):
        for variant in ['A','B','C']:
            d=daily.loc[(daily.model==name)&(daily.variant==variant)].sort_values('date')
            axes[i,0].plot(d.date,d.score.rolling(20).mean()*10000,label=variant,linewidth=1)
            axes[i,1].plot(d.date,d.cumulative_score*10000,label=variant,linewidth=1)
        axes[i,0].set_title(name+': 20-day mean daily score (bps)')
        axes[i,1].set_title(name+': sum of daily scores (bps, not compounded)')
        for ax in axes[i]: ax.axhline(0,color='black',linewidth=.5);ax.legend()
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=130);plt.close(fig)
    from src.validation.score_study import table
    model_rows=comparison.loc[comparison.model.isin(cfg['models'])]
    (root/'REPORT.md').write_text('''# Feature Freshness A/B/C 實際比較

所有政策使用同一不可變輸入快照、Top100 訓練／Top50 評分、原三個年度 outer folds、504 個交易日訓練窗、60 日 inner validation、每模型每 fold 2 個 inner Score trials。Ridge、ElasticNet、LightGBM 回歸在本次實驗前指定為代表性控制模型；不是宣稱對所有其他模型均適用。Imputer／Scaler／OneHot 只 fit 各次訓練列，缺值仍由該模型訓練時的 median imputer 處理。

A：不跨缺值日期回退，只讀延遲後最近對應資料日；B：每個 feature 獨立有限期回退；C：與 B 相同的值，加上交易日年齡、stale、missing_today、expired 候選特徵。A/B 的模型欄位排除 freshness metadata，但原模型的 imputer missing indicators 在各組均維持相同策略。新鮮度監控仍可用於 A/B 的安全檢查。

歷史沒有當時下載快照，不能重建真正發布狀態。首次完整匯入的 bootstrap 永久固定；其之前的 features/回測 targets 使用此固定版本及原 2/3/4 日保守延遲。之後每個預測日只讀該日 09:00 前實際 first_seen 的版本，不能用後來下載的修訂改寫過去 features。已保存 input snapshot 的回測可完整重播。這份歷史比較仍是 retrospective delay-assumption research，不能當成已證明的歷史 PIT 或獨立 final test。

''' + f'固定快照：`{audit["snapshot_id"]}`；每政策涵蓋 {len(reference)} 個完整交易日。\n\n'
        +table(model_rows[['variant','model','score','accuracy','mean_daily_score','daily_std','positive_day_ratio','ci_low','ci_high','days']])
        +'\n\n## 全部 outer folds\n\n'+table(fold[['variant','model','fold','score','accuracy','daily_std','positive_day_ratio']])
        +'\n\n## 日期配對政策差異\n\n'+table(paired.loc[paired.model.isin(cfg['models'])])
        +'\n\n五日 moving-block bootstrap CI 未修正多模型比較。Forward Fill 不保證提升；應同時看均分、最差 fold、每日波動與配對 CI。C 是本次事先固定的運作規則，用於保存新鮮度與品質檢查，沒有依 outer 排名回頭改政策。未對先前已曝光的歷史 holdout 宣稱獨立驗證。當日原始 y、Target Return、Open/Close 沒有跨日期填補；歷史價格衍生特徵保留其來源日期。\n')
    json_write(root/'verification.json',dict(all_variants_same_dates=True,days=len(reference),model_folds=len(fold),inner_trials=len(fold)*cfg['trials'],snapshot_id=audit['snapshot_id'],historical_publication_verified=False))
    print(model_rows.to_string(index=False),flush=True)
    return comparison
