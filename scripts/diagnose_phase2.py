"""Read-only diagnosis of a saved Phase 2 forecast. Never fit or deploy models."""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.common import config,digest,json_write
from src.models.registry import CLASSIFIERS,directions,signal,training_rows
from src.features.freshness import META_SUFFIXES
from src.validation.metrics import bootstrap
from src.validation.score_study import table
from src.data.versions import VersionStore


def distribution(values):
    a=np.asarray(values,dtype=float)
    if not np.isfinite(a).all(): raise ValueError('Nonfinite raw prediction')
    return dict(n=len(a),minimum=float(a.min()),maximum=float(a.max()),mean=float(a.mean()),median=float(np.median(a)),
        std_ddof1=float(a.std(ddof=1)),std_ddof0=float(a.std(ddof=0)),positive=int((a>0).sum()),
        negative=int((a<0).sum()),zero=int((a==0).sum()),unique=int(len(np.unique(a))))


def find_training_cache(bundle):
    """Reconstruct the exact keys used by the original training invocation."""
    cfg=bundle['config']
    with zipfile.ZipFile(bundle['source_archive']) as z:
        code=''.join(hashlib.sha256(z.read(f)).hexdigest() for f in
            ['src/submission/pipeline.py','src/models/registry.py','src/validation/backtest.py'])
    matches=[]
    for sidecar in (ROOT/'artifacts/feature_cache').glob('*.json'):
        detail=json.loads(sidecar.read_text())
        if detail.get('snapshot_id')!=bundle['input_snapshot_id']: continue
        paths={}
        for name in ['elastic','ridge','lgb_regressor']:
            spec=dict(cache=sidecar.stem,date=str(pd.Timestamp(bundle['trained_for'])),name=name,features=bundle['features'],
                seed=cfg['seed'],trials=cfg['trials'],window=cfg['training_days'],inner_days=cfg['inner_days'],jobs=cfg['n_jobs'],code=code)
            key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
            paths[name]=ROOT/'artifacts/train_cache'/f'{key}.joblib'
        if all(p.exists() for p in paths.values()): matches.append((sidecar.with_suffix('.pkl'),paths))
    if len(matches)!=1: raise ValueError(f'Expected one exact original training cache; found {len(matches)}. Refusing approximate model substitution.')
    return matches[0]


def plot_results(folder,summary,predictions,active,daily):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    names=['elastic','ridge','lgb_regressor']
    arrays=[predictions[n].to_numpy()*10000 for n in names]
    axes[0,0].boxplot(arrays,orientation='horizontal',tick_labels=names,showfliers=False)
    rng=np.random.default_rng(42)
    for i,(name,a) in enumerate(zip(names,arrays),1):
        axes[0,0].scatter(a,i+rng.uniform(-.08,.08,len(a)),s=8,alpha=.65)
    axes[0,0].axvline(0,color='black',linewidth=.8)
    axes[0,0].set(title='Same saved input: predicted returns',xlabel='bps (not probabilities)')
    means=pd.concat([pd.Series({'intercept':active.attrs['intercept']}),active.set_index('feature').contribution_mean,
                     pd.Series({'mean prediction':predictions.elastic.mean()})])*10000
    axes[0,1].barh(np.arange(len(means)),means.to_numpy(),color=['#a94442' if x<0 else '#31865d' for x in means])
    labels=[n.replace('numeric__','').replace('interaction__','') for n in means.index]
    axes[0,1].set_yticks(np.arange(len(means)),labels,fontsize=7)
    axes[0,1].axvline(0,color='black',linewidth=.8)
    axes[0,1].set(title='ElasticNet: mean additive contributions',xlabel='bps')
    a=np.sort(predictions.elastic.to_numpy())*10000
    axes[1,0].plot(np.arange(1,len(a)+1),a,marker='.',linewidth=1)
    axes[1,0].axhline(0,color='black',linewidth=.8)
    axes[1,0].set(title='ElasticNet: 50 distinct returns, all negative',xlabel='Stock rank by predicted return',ylabel='Predicted return (bps)')
    counts=daily.up.value_counts().reindex(range(51),fill_value=0)
    axes[1,1].bar(counts.index,counts.values,width=.85)
    axes[1,1].set(title='All 683 OOS dates: number of up predictions',xlabel='Up predictions among 50 stocks',ylabel='Trading days')
    fig.tight_layout();fig.savefig(folder/'prediction_diagnosis.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    axes[0].plot(daily.date,daily.elastic_score.cumsum()*10000,label='ElasticNet recipe (fold-specific fits)')
    axes[0].plot(daily.date,daily.baseline_score.cumsum()*10000,label='Always down')
    axes[0].set(title='Matched OOS cumulative official scores (not compounded)',ylabel='Sum of daily scores (bps)');axes[0].legend()
    axes[1].plot(daily.date,daily.excess.cumsum()*10000,label='ElasticNet minus always down')
    axes[1].axhline(0,color='black',linewidth=.8);axes[1].set(ylabel='Cumulative excess score (bps)');axes[1].legend()
    for ax in axes:
        for boundary in ['2025-01-01','2026-01-01']: ax.axvline(pd.Timestamp(boundary),color='grey',linestyle=':',linewidth=.7)
    fig.tight_layout();fig.savefig(folder/'historical_baseline.png',dpi=140);plt.close(fig)


def run(date,metadata_path=None):
    date=pd.Timestamp(date)
    metadata_path=metadata_path or ROOT/'submissions'/f'submission_{date:%Y-%m-%d}.json'
    meta=json.loads(Path(metadata_path).read_text())
    if meta['prediction_date']!=str(date.date()): raise ValueError('Prediction date mismatch')
    snapshot=Path(meta['snapshot']);model_file=Path(meta['model_file'])
    folder=ROOT/'reports/diagnostics'/str(date.date())/snapshot.name
    folder.mkdir(parents=True,exist_ok=True)
    evidence=folder/'original_evidence';evidence.mkdir(exist_ok=True)
    source_files=[model_file,model_file.with_suffix('.json'),model_file.parent/'current.json',
        snapshot/'features.csv',snapshot/'signals.csv',snapshot/'metadata.json',snapshot/f'submission_{date:%Y-%m-%d}.csv',
        ROOT/'submissions'/f'submission_{date:%Y-%m-%d}.csv',Path(metadata_path)]
    protected={str(p):digest(p) for p in source_files}
    assert digest(model_file)==meta['model_sha256']
    for i,p in enumerate(source_files):
        target=evidence/f'{i:02}_{p.name}'
        if target.exists(): assert digest(target)==protected[str(p)]
        else: shutil.copyfile(p,target)
    bundle=joblib.load(model_file)
    assert bundle['choice']=='elastic'
    assert digest(bundle['source_archive'])==bundle['source_archive_sha256']
    feature_file,cache_paths=find_training_cache(bundle)
    models={};cache_manifest=[]
    selection=json.loads(model_file.with_name(bundle['version']+'_selection.json').read_text())
    for name,p in cache_paths.items():
        model,params,inner_score,inner_predictions,detail=joblib.load(p)
        assert params==bundle['params'][name]
        np.testing.assert_allclose(inner_score,selection['details'][name]['score'],atol=1e-15)
        assert pd.Timestamp(inner_predictions.date.max())<date
        models[name]=model
        cache_manifest.append(dict(model=name,file=str(p),sha256=digest(p),params=params,inner_score=inner_score,
            inner_validation_end=str(inner_predictions.date.max()),training_feature_cache=str(feature_file)))
    x=pd.read_csv(snapshot/'features.csv',dtype={'stock_id':str},parse_dates=['date'])
    names=bundle['features'];inputs=x[names+['stock_id']]
    assert len(x)==50 and x.stock_id.nunique()==50
    saved=pd.read_csv(snapshot/'signals.csv',dtype={'stock_id':str})
    assert saved.stock_id.tolist()==x.stock_id.tolist()
    p=bundle['models']['elastic'];e=p['model'];z=p['pre'].transform(inputs)
    transformed_names=p['pre'].get_feature_names_out()
    predicted=pd.DataFrame({'stock_id':x.stock_id})
    summaries=[]
    for name,model in models.items():
        assert model.feature_names_in_.tolist()==p.feature_names_in_.tolist()
        assert model['pre'].get_feature_names_out().tolist()==transformed_names.tolist()
        np.testing.assert_array_equal(model['pre']['numeric']['scale'].mean_,p['pre']['numeric']['scale'].mean_)
        np.testing.assert_array_equal(model['pre']['numeric']['impute'].statistics_,p['pre']['numeric']['impute'].statistics_)
        values=signal(model,name,x,names)
        predicted[name]=values;predicted[name+'_direction']=directions(name,values)
        summaries.append(dict(model=name,**distribution(values)))
    summary=pd.DataFrame(summaries)
    native=p.predict(inputs)
    np.testing.assert_allclose(predicted.elastic,native,atol=1e-15)
    np.testing.assert_allclose(predicted.elastic,saved.signal,atol=1e-15)
    np.testing.assert_array_equal(predicted.elastic_direction,saved.prediction)
    submitted=pd.read_csv(snapshot/f'submission_{date:%Y-%m-%d}.csv',dtype={'id':str})
    assert submitted.id.tolist()==x.stock_id.tolist()
    np.testing.assert_array_equal(predicted.elastic_direction,submitted.iloc[:,1].to_numpy())
    for name in ['elastic','ridge','lgb_regressor']:
        assert name not in CLASSIFIERS
        np.testing.assert_array_equal(directions(name,[-.01,0.,.01]),[0,0,1])
    predicted.to_csv(folder/'per_stock_predictions.csv',index=False)
    summary.to_csv(folder/'prediction_distribution.csv',index=False)
    # Current inputs and imputation, using the already fitted preprocessor only.
    imp=p['pre']['numeric']['impute'];scaled=p['pre']['numeric']['scale']
    imputed=imp.transform(x[names])
    train_frame=pd.read_pickle(feature_file)
    # Discard date 11/17 before inspecting training outcomes. No fit, tuning,
    # scoring or model choice ever receives the current day's label.
    kept=['date','stock_id','y','realized_return','label_available_date']+names
    prior=train_frame.loc[train_frame.date<date,kept].copy()
    del train_frame
    train=training_rows(prior,date,bundle['config']);del prior
    assert train.date.max()<date and train.label_available_date.max()<=date
    assert str(train.date.max().date())==bundle['training_end']
    quality=[]
    for i,name in enumerate(names):
        v=x[name];is_meta=name.endswith(META_SUFFIXES+('__stale','__missing_fraction','__age_days'))
        quality.append(dict(feature=name,category='freshness_metadata' if is_meta else ('shared_global' if name.startswith('global__') else 'stock_or_interaction'),
            unique_nonmissing=int(v.nunique()),missing_count=int(v.isna().sum()),missing_ratio=float(v.isna().mean()),
            raw_min=float(v.min()),raw_max=float(v.max()),training_min=float(train[name].min()),training_max=float(train[name].max()),
            outside_training_range_count=int((v.lt(train[name].min()) | v.gt(train[name].max())).sum()),
            raw_std_ddof1=float(v.std(ddof=1)),imputed_unique=int(len(np.unique(imputed[:,i]))),
            imputer_training_statistic=float(imp.statistics_[i]),training_missing_ratio=float(train[name].isna().mean()),
            training_unique_nonmissing=int(train[name].nunique()),all_missing_when_fit=bool(train[name].isna().all())))
    quality=pd.DataFrame(quality);quality.to_csv(folder/'feature_input_quality.csv',index=False)
    gain=models['lgb_regressor']['model'].booster_.feature_importance(importance_type='gain')
    lgb_importance=pd.DataFrame({'feature':transformed_names,'training_gain':gain})
    lgb_importance['current_input_unique']=[len(np.unique(z[:,j])) for j in range(z.shape[1])]
    lgb_importance.sort_values('training_gain',ascending=False).to_csv(folder/'lightgbm_training_importance.csv',index=False)
    coefficients=pd.DataFrame(dict(feature=transformed_names,coefficient=e.coef_,input_mean=z.mean(axis=0),
        input_std_ddof1=z.std(axis=0,ddof=1),input_unique=[len(np.unique(z[:,j])) for j in range(z.shape[1])],
        contribution_mean=(z*e.coef_).mean(axis=0),contribution_std_ddof1=(z*e.coef_).std(axis=0,ddof=1)))
    coefficients['nonzero']=coefficients.coefficient.ne(0)
    coefficients.to_csv(folder/'coefficients.csv',index=False)
    active=coefficients.loc[coefficients.nonzero].copy()
    active.attrs['intercept']=float(e.intercept_)
    active_inputs=[]
    for _,a in active.iterrows():
        feature=a.feature.removeprefix('numeric__')
        if feature not in names: continue
        idx=names.index(feature);j=int(np.flatnonzero(transformed_names==a.feature)[0])
        for row in range(len(x)):
            active_inputs.append(dict(stock_id=x.stock_id.iloc[row],feature=feature,raw_value=x[feature].iloc[row],
                was_imputed=bool(pd.isna(x[feature].iloc[row])),imputed_value=imputed[row,idx],scaled_value=z[row,j],
                coefficient=a.coefficient,contribution=z[row,j]*a.coefficient,
                source_date=str(x[feature+'__source_date'].iloc[row]) if feature+'__source_date' in x else 'Derived from lagged inputs; see feature snapshot'))
    pd.DataFrame(active_inputs).to_csv(folder/'active_feature_inputs.csv',index=False)
    np.testing.assert_allclose(float(e.intercept_)+(z*e.coef_).sum(axis=1),predicted.elastic,atol=1e-15)
    # Training-only distribution and KKT diagnostics; use batches to avoid a
    # second full dense training matrix. No refitting or hyperparameter trials.
    n=len(train);y=train.realized_return.to_numpy();ym=y.mean()
    gradient=np.zeros(len(e.coef_));gradient_at_zero=gradient.copy();train_predictions=[]
    for start in range(0,n,2048):
        part=train.iloc[start:start+2048]
        zz=p['pre'].transform(part[names+['stock_id']]);yy=part.realized_return.to_numpy();pp=e.predict(zz)
        gradient+=zz.T@(yy-pp)/n;gradient_at_zero+=zz.T@(yy-ym)/n
        train_predictions.append(pp)
    tp=np.concatenate(train_predictions)
    l1=e.alpha*e.l1_ratio;l2=e.alpha*(1-e.l1_ratio);nonzero=e.coef_!=0
    kkt_active=float(np.max(np.abs(gradient[nonzero]-l2*e.coef_[nonzero]-l1*np.sign(e.coef_[nonzero]))))
    kkt_inactive=float(np.max(np.maximum(np.abs(gradient[~nonzero])-l1,0)))
    training=dict(rows=n,stocks=int(train.stock_id.nunique()),days=int(train.date.nunique()),start=str(train.date.min()),end=str(train.date.max()),
        label_cutoff=str(train.label_available_date.max()),target_mean=float(ym),target_std_ddof1=float(y.std(ddof=1)),
        prediction_mean=float(tp.mean()),prediction_std_ddof1=float(tp.std(ddof=1)),
        prediction_to_target_std_ratio=float(tp.std(ddof=1)/y.std(ddof=1)),in_sample_r2=float(1-np.square(y-tp).sum()/np.square(y-ym).sum()),
        l1_threshold=float(l1),l2_penalty=float(l2),initial_gradient_above_l1=int((np.abs(gradient_at_zero)>l1).sum()),
        kkt_active_max_error=kkt_active,kkt_inactive_violation=kkt_inactive)
    del train
    # Actual feature freshness for this exact prediction snapshot.
    fresh=pd.read_csv(snapshot/'feature_freshness.csv',dtype={'stock_id':str})
    fresh.to_csv(folder/'feature_freshness.csv',index=False)
    per_stock=quality[['feature']].copy()
    base=quality.loc[quality.category!='freshness_metadata','feature'].tolist()
    stock_quality=[]
    for i in range(len(x)):
        ff=fresh.loc[fresh.stock_id==x.stock_id.iloc[i]]
        stock_quality.append(dict(stock_id=x.stock_id.iloc[i],missing_model_features=int(x[names].iloc[i].isna().sum()),
            missing_value_features=int(x[base].iloc[i].isna().sum()),value_features=len(base),
            expired_features=int(ff.is_expired.sum()),freshness_values=len(ff),historical_features=int(ff.status.eq('historical').sum())))
    pd.DataFrame(stock_quality).to_csv(folder/'per_stock_input_quality.csv',index=False)
    # Immutable raw-version validity (not labels), with explicit denominators.
    cfg=config();store=VersionStore(cfg)
    body=json.loads((store.root/'snapshots'/f"{meta['input_snapshot_id']}.json").read_text())
    allowed=set(body['versions']);records=[r for r in store.records(body['as_of']) if r['version'] in allowed]
    validity=[];ambiguous=[]
    for record in records:
        if record['kind'] not in ['market','global','panel']: continue
        raw,_,states,_=store.read_version(record)
        cols=[c for c in states if c not in ['y','realized_return','target_return','actual_intraday_return']]
        for period,mask in [('historical_before_11_17',raw.date<date),('prediction_date_features_only',raw.date==date)]:
            q=states.loc[mask,cols]
            if not q.size: continue
            for status in ['valid','missing','ambiguous','invalid']:
                validity.append(dict(kind=record['kind'],period=period,status=status,cells=int(q.eq(status).sum().sum()),denominator=q.size))
            for col in cols:
                count=int(q[col].eq('ambiguous').sum())
                if count: ambiguous.append(dict(kind=record['kind'],period=period,field=col,cells=count))
    store.db.close()
    v=pd.DataFrame(validity)
    # Denominator appears once per status, so use one status's total per group.
    denom=v.loc[v.status=='valid'].groupby(['kind','period']).denominator.sum()
    v=v.groupby(['kind','period','status']).cells.sum().reset_index()
    v['denominator']=[denom.loc[(r.kind,r.period)] for r in v.itertuples()]
    v['ratio']=v.cells/v.denominator;v.to_csv(folder/'raw_version_validity.csv',index=False)
    amb=pd.DataFrame(ambiguous)
    if len(amb): amb=amb.groupby(['kind','period','field']).cells.sum().reset_index()
    amb.to_csv(folder/'ambiguous_by_field.csv',index=False)
    # OOS evaluation is the existing C-policy fold-specific recipe, not applying
    # November's fitted model backwards into 2024/2025.
    hist_folder=ROOT/'reports/freshness_study/C/backtest'
    oof=pd.read_csv(hist_folder/'oof_predictions.csv',dtype={'stock_id':str},parse_dates=['date'])
    eh=oof.loc[oof.model=='elastic'].copy();bh=oof.loc[oof.model=='always_down'].copy()
    assert eh.date.max()<date and not (eh.date==date).any()
    keys=['date','stock_id'];pair=eh.merge(bh[keys+['realized_return','pred']],on=keys,suffixes=('','_baseline'),validate='one_to_one')
    np.testing.assert_allclose(pair.realized_return,pair.realized_return_baseline,atol=0)
    assert pair.groupby('date').stock_id.nunique().eq(50).all()
    assert (pair.pred_baseline==0).all()
    assert (pair.pred==directions('elastic',pair.signal)).all()
    pair['elastic_score']=(2*pair.pred-1)*pair.realized_return
    pair['baseline_score']=-pair.realized_return
    daily=pair.groupby(['fold','date']).agg(up=('pred','sum'),elastic_score=('elastic_score','mean'),baseline_score=('baseline_score','mean'),
        prediction_min=('signal','min'),prediction_max=('signal','max'),prediction_std_ddof1=('signal','std'),prediction_unique=('signal','nunique')).reset_index().sort_values('date')
    daily['down']=50-daily.up;daily['all_down']=daily.up.eq(0);daily['all_up']=daily.up.eq(50)
    daily['mixed']=daily.up.between(1,49);daily['excess']=daily.elastic_score-daily.baseline_score
    daily['near_constant_cross_section']=(daily.prediction_max-daily.prediction_min).abs().le(1e-12)
    np.testing.assert_allclose(daily.loc[daily.all_down,'excess'],0,atol=1e-15)
    daily.to_csv(folder/'historical_daily_directions.csv',index=False)
    daily.nlargest(10,'excess')[['date','fold','up','elastic_score','baseline_score','excess']].to_csv(folder/'largest_historical_excess_days.csv',index=False)
    history=[]
    for fold,d in [(str(f),g) for f,g in daily.groupby('fold')]+[('pooled',daily)]:
        lo,hi=bootstrap(d.excess,bundle['config']['bootstrap_samples'],bundle['config']['seed'])
        history.append(dict(fold=fold,days=len(d),all_down_days=int(d.all_down.sum()),all_down_ratio=float(d.all_down.mean()),
            all_up_days=int(d.all_up.sum()),mixed_days=int(d.mixed.sum()),near_constant_days=int(d.near_constant_cross_section.sum()),
            elastic_score=float(d.elastic_score.mean()),always_down_score=float(d.baseline_score.mean()),excess_score=float(d.excess.mean()),
            paired_ci_low=lo,paired_ci_high=hi,positive_excess_day_ratio=float(d.excess.gt(0).mean())))
    history=pd.DataFrame(history);history.to_csv(folder/'historical_fold_comparison.csv',index=False)
    # All existing state changes, if any, are detected rather than silently accepted.
    assert all(digest(Path(file))==sha for file,sha in protected.items()),'An original artifact changed during diagnosis'
    elastic=summary.loc[summary.model=='elastic'].iloc[0];pooled=history.loc[history.fold=='pooled'].iloc[0]
    audit=dict(prediction_date=str(date.date()),model_version=bundle['version'],input_snapshot_id=meta['input_snapshot_id'],
        input_as_of=meta['input_as_of'],original_artifact_hashes=protected,original_artifacts_unchanged=True,
        model_or_threshold_changed=False,model_fit_called=False,current_day_label_used=False,current_day_score_computed=False,
        training_cache_models=cache_manifest,exact_training_feature_cache=str(feature_file),source_archive_sha256=digest(bundle['source_archive']),
        train=training,elastic_parameters=e.get_params(),intercept=float(e.intercept_),coefficient_count=len(e.coef_),
        nonzero_coefficients=int(nonzero.sum()),n_iter=int(e.n_iter_),dual_gap=float(e.dual_gap_),
        numeric_input_features=len(names),transformed_features=z.shape[1],numeric_only_unique_rows=int(len(x[names].drop_duplicates())),
        active_transformed_unique_rows=int(len(np.unique(z[:,nonzero],axis=0))),raw_unique_stock_rows=int(len(inputs.drop_duplicates())),
        transformed_unique_stock_rows=int(len(np.unique(z,axis=0))),variable_input_features=int(quality.unique_nonmissing.gt(1).sum()),
        constant_input_features=int(quality.unique_nonmissing.le(1).sum()),missing_input_cells=int(x[names].isna().sum().sum()),
        imputed_input_cells=int(x[names].isna().sum().sum()),freshness_status=fresh.status.value_counts().to_dict(),
        thresholds_verified=True,saved_signal_and_native_prediction_match=True,coefficient_reconstruction_matches=True,
        exact_same_preprocessing_for_comparison_models=True)
    json_write(folder/'audit.json',audit)
    plot_results(folder,summary,predicted,active,daily)
    active_table=active[['feature','coefficient','input_unique','contribution_mean','contribution_std_ddof1']]
    category=quality.groupby('category').agg(features=('feature','size'),variable=('unique_nonmissing',lambda a:int((a>1).sum())),missing_cells=('missing_count','sum')).reset_index()
    current_stats=summary.copy()
    status=fresh.status.value_counts().to_dict()
    text=f'''# 2026-11-17 Phase 2 全部預測下跌：診斷報告

結論：沒有發現這次 50 筆輸出為 0 是符號、閾值、載入錯誤或當日所有輸入被相同補值造成。這是已保存 ElasticNet 模型的結果：強正則化後僅 {int(nonzero.sum())}/{len(e.coef_)} 個非零係數，負的 intercept／訓練平均報酬占重要影響，當日每支股票的條件預測仍全部負值。50 個預測均不同，因此不是完全常數模型；其收縮程度與跨期大量 all-down 行為仍需正視。保留原模型與所有原始預測，不改方向比例，不更換部署模型，不讀取或評分 11/17 的真實 Label。

## 固定證據與範圍

模型版本 `{bundle['version']}`，模型 SHA256 `{meta['model_sha256']}`。輸入 snapshot `{meta['input_snapshot_id']}`，台北截止 `{pd.Timestamp(meta['input_as_of']).tz_convert('Asia/Taipei')}`。以 `{snapshot}` 的 features.csv／signals.csv／metadata.json／官方輸出為準；原始 artifact 副本與 SHA256 在 original_evidence/、audit.json。診斷沒有呼叫 fit、train 或 run-daily，也沒有移動 current.json。

Ridge／ElasticNet／LightGBM 從該次原始訓練 checkpoint 的精確雜湊 key 取出，key 使用原訓練 feature-cache、參數、cutoff 與 source ZIP 中的程式 hash 重建；不是挑其他日期或重新調參的模型。三模型的 numeric median／scaler／feature names 完全相同。比較只用同一個 50 列 input，11/17 沒有真實分數或勝負判定。

## 1. 原始 predicted return 分布

全部是報酬小數，不是機率；乘 10,000 為 bps。標準差使用 ddof=1，另附 ddof=0 CSV。

{table(current_stats)}

ElasticNet 的範圍為 {elastic.minimum*10000:.6f}～{elastic.maximum*10000:.6f} bps，平均 {elastic['mean']*10000:.6f} bps、中位數 {elastic['median']*10000:.6f} bps、樣本標準差 {elastic.std_ddof1*10000:.6f} bps。0 正、50 負、0 精確零，50 個不同值。per_stock_predictions.csv 列出每支股票、每個模型的原始報酬與 0/1。

## 2. ElasticNet intercept、係數與正則化

- intercept={float(e.intercept_):.12f}（{float(e.intercept_)*10000:.6f} bps）。訓練 target mean={training['target_mean']:.12f}；numeric scaler 的訓練均值已居中，stock dummy 係數全零，因此 intercept 接近訓練平均屬預期結果。
- alpha={e.alpha:.12f}、l1_ratio={e.l1_ratio:.12f}、fit_intercept={e.fit_intercept}、max_iter={e.max_iter}、tol={e.tol}；target 使用原始報酬小數，未標準化 y。
- 損失為 SSE/(2n)+alpha*l1_ratio*L1+alpha*(1-l1_ratio)*L2/2。L1 門檻={l1:.12f}；係數零值率={(~nonzero).mean():.4%}，強稀疏收縮有明確證據。
- n_iter={int(e.n_iter_)}、dual_gap={float(e.dual_gap_):.4g}；KKT active 誤差={kkt_active:.4g}、inactive 違反={kkt_inactive:.4g}，沒有本次未收斂的證據。
- 訓練 {n} 筆、{training['stocks']} 支股票、{training['days']} 日期，最晚標籤 cutoff={training['label_cutoff']}。訓練預測 std={training['prediction_std_ddof1']:.8f}，target std={training['target_std_ddof1']:.8f}，比例={training['prediction_to_target_std_ratio']:.4%}；in-sample R²={training['in_sample_r2']:.6f}，僅供擬合診斷，不是 OOS 能力證明。

{table(active_table)}

所有 1,193 個係數在 coefficients.csv；四個作用特徵的每股 raw／imputed／scaled 值、來源日及乘積在 active_feature_inputs.csv。`intercept + Σ(coef × transformed_input)` 已逐股重建並核對原始 signal。負向截距比平均 feature 調整更大，故當前所有條件預測仍小於零；不是把原始報酬先取絕對值或切錯符號。

## 3. Input 差異與補值

共有 {len(names)} 個 numeric candidates，含 freshness metadata；one-hot stock 與 training-fitted missing indicators 後為 {z.shape[1]} 維。排除 stock_id／one-hot，只看 numeric input 或四個作用欄位，仍各有 50 個不同的股票列；{int(quality.unique_nonmissing.gt(1).sum())} 個 numeric 欄位在當日跨股票變動。

{table(category)}

當日 {len(x)*len(names):,} 個 numeric input cells 中 missing=0、觸發 imputation=0。這不代表模型沒有 imputer；它表示該次保存的輸入已完整。四個非零係數對應欄位也均未補值。全球變數本來就同日共用一個值；age／stale／missingness 同值是狀態相同，不等於被錯誤填成同一筆股票。S&P return 在四個作用欄位中同日共用，其餘作用欄位有股票差異。stock dummy 的 50 種輸入不同，但該模型 stock 係數全零，故不產生額外股票固定效果。

feature_input_quality.csv 與 per_stock_input_quality.csv 列出每欄 unique、缺值／補值、訓練 median、訓練缺值率、相對訓練 min/max 是否越界與每股票狀態；lightgbm_training_importance.csv 另列固定訓練 gain 與當日 input unique，未使用當日 label 計算 importance。建議區分『缺值補成相同 median』、『全球共用值』與『freshness flags 常數』，不能只看常數欄位總數。

## 4. Missing／ambiguous／expired

保存的 {len(fresh)} 個 feature freshness cells：{json.dumps(status,ensure_ascii=False)}；expired={int(fresh.is_expired.sum())}，實際模型 numeric input 缺值比例=0%。歷史來源不等於過期：本次 RSI 等來源是 11/16，age=1、stale=1、missing_today=1，仍在上限內。

原始觀測狀態如下（raw_version_validity.csv）；ambiguous_by_field.csv 另列 signed -1 欄位分布。

{table(v)}

這些統計針對此 input snapshot 中的原始版本觀測，排除 y/Return；比例分母為各 period 的原始 feature cells。這包含重疊版本，不能誤當 50 股票 input 缺值率。prediction_date_features_only 只診斷當日 feature 可用狀態，不讀該日 Label。原始 signed -1 的 ambiguous 狀態保留；它先被排除、再依規則選舊的有效值或轉 NaN。這次沒有 NaN 進 imputer，也沒有 expired 值傳給模型。四個作用特徵的 raw 依賴是價格、SMA、正值美股指數與 VIX，沒有直接使用 ambiguous signed -1；其他零係數欄位在固定此模型時不會直接改變線性預測，但不能據此宣稱其訓練期間或其他模型完全不受缺值策略影響。

## 5. 0/1 轉換與同 Snapshot 模型比較

`src/models/registry.py::signal` 對三個 regressor 都呼叫 predict，`directions` 使用 `(predicted_return > 0).astype(int)`；負值／精確零為 0，正值為 1。分類器才使用 0.5，這三個模型不在 CLASSIFIERS。daily pipeline 的單模型分支及 research.py 都呼叫同一 directions；ensemble 是預測報酬平均後 >0；歷史 backtest 同樣使用 directions。獨立檢查 [-0.01,0,0.01]→[0,0,1] 通過，native predict、保存 signal、保存 prediction、官方 CSV 逐筆一致。

Ridge 有正有負、LightGBM 此日全部正值，並不表示應換成較多上漲的模型。它們都是固定歷史訓練快取、同一輸入的診斷對照；LightGBM 的 50 個正值同樣可能受共同市場因子主導。沒有使用 11/17 真實回報比較誰對，沒有更換部署模型。

## 6. 歷史 Walk-Forward 是否經常 all-down

使用與目前 C pipeline 對應的既有三個 outer folds，683 個完整 Top50 日期，最後為 {eh.date.max().date()}。這是每 fold 在更早資料 fit 的 ElasticNet recipe；不是把 11/17 的已擬合模型拿回 2024 年做假 OOS。

{table(history)}

all-down={int(pooled.all_down_days)}/{int(pooled.days)}（{pooled.all_down_ratio:.4%}），all-up={int(pooled.all_up_days)}，混合方向={int(pooled.mixed_days)}。near_constant_days 定義同日 max-min≤1e-12；其與『全部負但有不同報酬』分開列出。historical_daily_directions.csv 含每一天 50 檔的上漲數、預測範圍、是否接近常數與官方 Score。

## 7. 相同 OOS 日期的官方 Competition Score

Score=mean((2*prediction-1)*actual_intraday_return)，所有模型每天 50 檔，日期權重與樣本權重等價。ElasticNet={pooled.elastic_score:.10f}；Always-Down={pooled.always_down_score:.10f}；平均增分={pooled.excess_score:.10f}（{pooled.excess_score*10000:.6f} bps）。五日 moving-block bootstrap、{bundle['config']['bootstrap_samples']} 次、seed={bundle['config']['seed']} 的配對 95% CI=[{pooled.paired_ci_low:.10f},{pooled.paired_ci_high:.10f}]。

平均較高，但 CI 跨零，不能認定已穩定優於簡單 Baseline。每個 all-down 日期的分數都與 Always-Down 完全相同，只有其他日期能產生增減分；不能把大量相同方向日當作模型獨立優勢。各 fold 也完整列出，沒有只取最佳 fold。歷史資料仍有 bootstrap／延遲假設，且曾經被探索，不是未接觸的 final test；CI 沒有修正模型比較選擇偏誤。

## 8. 主要問題與修正建議（不在本次更改模型）

1. **主要是負訓練均值與強稀疏正則化。** 四個係數提供有限的股票／市場調整，這次無法把任何股票推過零。50 個值仍不同，不能稱完全常數；較適切是『高度收縮且具有共同負向基準』。
2. **資料補值不是這次 all-down 的直接原因。** current input 的 imputation／expired 都為零，作用欄位有差異；metadata 與全球值的共用需保留其語意。維持來源／missingness 稽核，避免為了改方向而納入當日實際 outcome。
3. **Baseline 改善尚未被統計證實。** 維持 Always-Down 基準、配對日期 CI、全部 folds 與每期 all-down frequency；不能只因平均增分或 Accuracy 判勝。
4. 未來可預先登記更完整的 inner-only alpha／l1_ratio 搜尋、檢查 target 單位與 alpha 尺度是否匹配、stock dummy 與 numeric 的縮放差異、模型收縮程度與內層 subperiod 穩定性。只有 2 trials 的結果不代表最佳正則化。這些是後續研究建議，不能因 11/17 的輸出或未來 Label 回頭調參。
5. 若研究 threshold／calibration／constant-model fallback，必須先定義規則，僅在內層資料評估並在獨立未看過期間一次檢驗。禁止為了產生固定上漲比例改閾值、排名切半或強制翻轉方向；也不因 LightGBM 50 漲就選它。

本次沒有發現需修改生產程式的錯誤，沒有 fit、沒有調參、沒有修改模型／閾值／current.json／原始預測。所有原 artifact SHA256 在診斷前後一致；模型與原始預測副本另存 original_evidence/。audit.json 記錄精確 checkpoint、日期與驗證結果。圖片 prediction_diagnosis.png、historical_baseline.png 及全部 CSV 提供可重算證據。
'''
    policy_summary=pd.read_csv(hist_folder/'model_comparison.csv')
    policy_excess=pd.read_csv(hist_folder/'paired_excess_ci.csv')
    policy=policy_summary.loc[policy_summary.model.isin(['elastic','inner_selected','always_down']),['model','score','accuracy']].merge(
        policy_excess[['model','excess_score','ci_low','ci_high']],on='model',validate='one_to_one')
    policy.to_csv(folder/'historical_policy_comparison.csv',index=False)
    trials=[]
    for name,detail in selection['details'].items():
        trials.extend(dict(model=name,**r) for r in detail['trials'])
    pd.DataFrame(trials).to_csv(folder/'original_inner_trials.csv',index=False)
    late=selection['selection_scores']
    text+=f"""

## 補充：原來為何選 ElasticNet，以及研究 recipe 與選模政策的區別

原訓練設定每家族只有 2 個超參數 trials。ElasticNet 整個 60 日 inner 最佳 Score 為 {selection['details']['elastic']['score']:.10f}；既有 ensemble_inner 政策再在內層後半段比較單模型／基準，該段 ElasticNet={late['elastic']:.10f}、Ridge={late['ridge']:.10f}、LightGBM={late['lgb_regressor']:.10f}、Always-Down={late['always_down']:.10f}。因此選為 ElasticNet，並非因 11/17 的結果自動切到 Always-Down。整段 inner 仍負分、較短選擇段卻正分，也說明選擇穩定性值得後續研究；不能只拿其中一段勝利當成可靠優勢。原始 trials 在 original_inner_trials.csv。

下表區分固定家族 recipe 與每 fold 僅讀 inner、可切換家族的完整 inner_selected 政策。兩者都不是將 11/17 的 fitted 模型拿回過去測試；不可把家族事後平均較高直接說成當日部署選模流程已證實成功。

{table(policy)}

額外檢查：四個作用欄位的當日 50 筆值全在各自原訓練 min/max 內，沒有超出範圍或補值。其他模型可有不同重要欄位，詳見全欄品質及 LightGBM gain 表；不以此保證無分布漂移或有未來優勢。
"""
    (folder/'REPORT.md').write_text(text)
    parent=ROOT/'reports/diagnostics'/str(date.date())
    (parent/'REPORT.md').write_text(text.replace('original_evidence/',snapshot.name+'/original_evidence/'))
    json_write(parent/'latest.json',dict(folder=str(folder),model_version=bundle['version'],input_snapshot_id=meta['input_snapshot_id']))
    print(table(summary));print(table(history));print(json.dumps(training,indent=2));print('Report: '+str(folder/'REPORT.md'))
    return folder


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',required=True)
    parser.add_argument('--metadata',type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=8): run(args.date,args.metadata)
