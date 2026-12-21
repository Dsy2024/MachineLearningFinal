"""Limited predefined selector-only rolling study over causal annual OOF pools."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.common import digest
from src.shadow import adaptive_jointa as a
from src.validation.metrics import bootstrap

SOURCE=ROOT/'reports/jointa_selector/20261119_selector_v2/predictions.csv'
PANEL=ROOT/'artifacts/champion_challenger/20261118T030000Z/research_panel.pkl'
SOURCE_NAMES=dict(original='original_reference',expanded='expanded_reference',weighted_residual='weighted_residual_score_reference',strict='jointA_strict',soft_blend='jointA_soft_blend')
PROTOCOL=dict(version=1,configs=a.CONFIGS,strategies=a.STRATEGIES,
    mode='selector-only; model parameters, hyperparameters, calibration and candidate ensemble weights fixed within each annual epoch',
    validation='previous predictions of exactly the current annual candidate pool, complete 50-stock outcomes, labels legally available before current 09:00 cutoff',
    calibration='upstream annual inner early half, unchanged',training_window=504,
    minimum_history='full requested 20/40/60/120 days; original until sufficient; reset history at model epoch changes',
    margin='1 x standard error of 5-day block mean paired validation score differences; no outer tuning',
    hysteresis='two consecutive scheduled reviews require same challenger exceeding the margin',
    regime='current last-20 legally released market returns volatility, threshold median of earlier known rolling20 volatility; matching regime within last60 validation dates if >=20 else pooled',
    bootstrap=dict(block=10,samples=5000,seed=42),switch_diagnostic_horizon=10,
    schedule='fold trading index 0, interval, 2*interval; not calendar days',
    selection_uses_previous_outer_outcomes='only previously published OOF outcomes, as sequential forward validation; current/future outcomes excluded',
    historical_limitations='exposed 683 days; conservative historical feature/label availability assumptions, not verified historical publication vintages',
    promoted=False,production_changed=False)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)


def initialize(root):
    root.mkdir(parents=True,exist_ok=False)
    protected={str(p.relative_to(ROOT)):digest(p)
        for base in ['artifacts','reports','submissions','configs','src','scripts','tests','docs']
        for p in (ROOT/base).rglob('*') if p.is_file() and root not in p.parents and '__pycache__' not in p.parts}
    for name in ['README.md','SUBMISSION.md','sample_submission.csv','uv.lock']:protected[name]=digest(ROOT/name)
    write(root/'protected.json',protected);write(root/'protocol.json',PROTOCOL)
    for p in [Path(__file__),ROOT/'src/shadow/adaptive_jointa.py']:
        target=root/'runtime_source'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    write(root/'input_receipts.json',{str(p.relative_to(ROOT)):digest(p) for p in [SOURCE,PANEL,
        ROOT/'reports/direction_strategy/20261118T030233540312Z/leakage_audit.json',
        ROOT/'reports/return_weighted/20261118T081447049429Z/leakage_audit.json']})


def verify_guard(root):
    protected=json.loads((root/'protected.json').read_text())
    changed=[p for p,h in protected.items() if not (ROOT/p).exists() or digest(ROOT/p)!=h]
    if changed:raise ValueError('Preexisting files changed: '+repr(changed))
    return len(protected)


def table(x):
    def fmt(v):return f'{v:.8g}' if isinstance(v,(float,np.floating)) else str(v)
    return '\n'.join(['| '+' | '.join(x.columns)+' |','| '+' | '.join(['---']*len(x.columns))+' |']+
        ['| '+' | '.join(fmt(v) for v in row)+' |' for row in x.itertuples(index=False,name=None)])


def load_pool():
    ref=json.loads((ROOT/'artifacts/return_weighted/20261118T081447049429Z/data_reference.json').read_text())
    if digest(PANEL)!=ref['sha256']:raise ValueError('Frozen feature panel changed')
    x=pd.read_csv(SOURCE,dtype={'stock_id':str},parse_dates=['date'])
    pool={s:x.loc[x.model.eq(old)].sort_values(['date','stock_id']).reset_index(drop=True) for s,old in SOURCE_NAMES.items()}
    base=pool['strict']
    for s,p in pool.items():
        np.testing.assert_array_equal(p[['date','stock_id','fold']],base[['date','stock_id','fold']])
        np.testing.assert_allclose(p.realized_return,base.realized_return,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(p.pred,(p.signal>0).astype(int))
        if p.duplicated(['date','stock_id']).any() or not p.groupby('date').size().eq(50).all():raise ValueError('Incomplete pool')
    data=pd.read_pickle(PANEL)
    keys=base[['date','stock_id']].merge(data[['date','stock_id','label_available_date']],on=['date','stock_id'],validate='one_to_one')
    if keys.label_available_date.isna().any():raise ValueError('Missing label release assumptions')
    release=keys.groupby('date').label_available_date.max()
    audits=json.loads((ROOT/'reports/direction_strategy/20261118T030233540312Z/leakage_audit.json').read_text())
    weighted=json.loads((ROOT/'reports/return_weighted/20261118T081447049429Z/leakage_audit.json').read_text())
    for old,w in zip(audits,weighted):
        cut=pd.Timestamp(old['outer_start'])
        if pd.Timestamp(old['train_end'])>=cut or pd.Timestamp(old['max_train_label_available'])>cut:
            raise ValueError('Illegal upstream training cutoff')
        if pd.Timestamp(w['cutoff'])!=cut or pd.Timestamp(w['train_end'])!=pd.Timestamp(old['train_end']):
            raise ValueError('Candidate training cutoffs differ')
        if pd.Timestamp(w['max_validation_label_available'])>cut or pd.Timestamp(old['max_inner_validation_label_available'])>cut:
            raise ValueError('Upstream validation uses unavailable labels')
    return pool,release,audits


def run(root):
    start=time.perf_counter();pool,releases,audits=load_pool()
    models=list(a.CONFIGS)+['annual_'+s for s in a.STRATEGIES]
    states={name:a.AdaptiveSelector(config) for name,config in a.CONFIGS.items()}
    selector_seconds={name:0. for name in a.CONFIGS}
    routing_seconds={name:0. for name in models}
    previous_history=[];decisions=[];outputs=[];pool_perf=[]
    sources=[]
    for fold in range(3):
        audit=audits[fold]
        epoch=f"annual_fold{fold}_cutoff_{audit['outer_start']}"
        dates=pool['strict'].loc[pool['strict'].fold.eq(fold),'date'].drop_duplicates().tolist()
        frames={s:p.loc[p.fold.eq(fold)].set_index(['date','stock_id']) for s,p in pool.items()}
        for index,date in enumerate(dates):
            history=pd.DataFrame(previous_history)
            known=a.available_history(history,date,epoch)
            regime,vol,threshold=a.market_regime(known)
            choices={}
            for name,state in states.items():
                tick=time.perf_counter()
                choices[name]=state.decide(date,epoch,index,history)
                selector_seconds[name]+=time.perf_counter()-tick
            # Up to this point no target-day realized return was read.
            slices={s:p.loc[date].sort_index() for s,p in frames.items()}
            ids=slices['strict'].index.tolist()
            for s,p in slices.items():
                if p.index.tolist()!=ids:raise ValueError('Stock alignment changed')
            for name in models:
                tick=time.perf_counter()
                strategy=choices[name]['selected_strategy'] if name in choices else name.removeprefix('annual_')
                p=slices[strategy]
                signals=p.signal.to_numpy()
                fallback=strategy=='original' or (strategy=='strict' and bool(p.fallback.iloc[0]))
                routing_seconds[name]+=time.perf_counter()-tick
                if name in choices:
                    decision=choices[name]
                    scores=decision.pop('validation_scores');down=decision.pop('validation_all_down')
                    decision.update(model=name,model_version=epoch+'_'+strategy,model_training_cutoff=audit['outer_start'],
                        model_training_end=audit['train_end'],max_training_label_available=audit['max_train_label_available'],
                        calibration_window='annual upstream 30/30/29 days',
                        inner_validation_score=decision['selected_validation_score'],
                        prediction_up=int((signals>0).sum()),prediction_down=int((signals<=0).sum()),
                        fallback=fallback,selector_validation_scores=json.dumps(scores,sort_keys=True),
                        selector_validation_all_down=json.dumps(down,sort_keys=True),
                        fold=fold,fold_trading_index=index)
                    decisions.append(decision)
                out=pd.DataFrame(dict(date=date,stock_id=ids,model=name,signal=signals,pred=(signals>0).astype(int),
                    selected_strategy=strategy,epoch=epoch,fold=fold,fallback=fallback,regime=regime))
                # Outcomes are attached only after today's selection and signals.
                out['realized_return']=p.realized_return.to_numpy();out['y']=p.y.to_numpy()
                outputs.append(out)
            perf=dict(date=date,epoch=epoch,available_at=releases.loc[date].tz_localize('Asia/Taipei').isoformat(),
                market_return=float(slices['strict'].realized_return.mean()),regime=regime,volatility=vol,regime_threshold=threshold)
            for s,p in slices.items():
                perf[s+'__score']=float(((2*p.pred-1)*p.realized_return).mean())
                perf[s+'__all_down']=int(p.pred.eq(0).all())
            previous_history.append(perf);pool_perf.append(perf)
        sources.append(dict(fold=fold,epoch=epoch,training_cutoff=audit['outer_start'],training_end=audit['train_end'],
            max_train_label_available=audit['max_train_label_available'],training_rows=audit['train_rows'],
            models_have_same_cutoff=True,refit_inside_outer=False,parameter_updates=1,hyperparameter_updates=1,
            candidate_ensemble_updates=1,upstream_source_sha256=digest(SOURCE)))
        print('Completed causal replay fold',fold,'dates',len(dates),flush=True)
    prediction=pd.concat(outputs,ignore_index=True)
    report=ROOT/'reports/adaptive_jointa'/root.name;report.mkdir(parents=True,exist_ok=False)
    prediction.to_csv(report/'predictions.csv',index=False)
    pd.DataFrame(pool_perf).to_csv(report/'candidate_performance_ledger.csv',index=False)
    write(report/'model_epochs.json',sources)
    diagnostics=pd.DataFrame(decisions)
    diagnostics['date']=pd.to_datetime(diagnostics.date)
    for col in ['validation_available_at_max']:
        time_values=pd.to_datetime(diagnostics[col],utc=True)
        cutoffs=pd.to_datetime(diagnostics.available_data_cutoff,utc=True)
        if not (time_values.isna()|time_values.lt(cutoffs)).all():raise ValueError('Selection uses unreleased labels')
    metrics,dailies,yearly,monthly,regimes=[],[],[],[],[]
    for name,p in prediction.groupby('model'):
        p=p.copy();p['contribution']=(2*p.pred-1)*p.realized_return;p['correct']=p.pred.eq(p.y)
        day=p.groupby('date').agg(score=('contribution','mean'),accuracy=('correct','mean'),up=('pred','sum'),
            fallback=('fallback','first'),strategy=('selected_strategy','first'),epoch=('epoch','first'),regime=('regime','first'),
            raw_dispersion=('signal',lambda v:float(np.std(v))))
        day['model']=name;dailies.append(day.reset_index())
        events=day.strategy.ne(day.strategy.shift());events.iloc[0]=True
        holdings=day.groupby(events.cumsum()).size()
        if name in a.CONFIGS:
            logs=diagnostics.loc[diagnostics.model.eq(name)]
            n_switch=int(logs.switched.sum())
            review_count=int(logs.review.sum());scheduled_switches=int(logs.scheduled_switch.sum())
        else:n_switch=int(events.sum()-1);review_count=3;scheduled_switches=0
        metrics.append(dict(model=name,score=float(day.score.mean()),accuracy=float(day.accuracy.mean()),
            all_down_days=int(day.up.eq(0).sum()),all_down_ratio=float(day.up.eq(0).mean()),all_up_days=int(day.up.eq(50).sum()),
            all_up_ratio=float(day.up.eq(50).mean()),mean_up=float(day.up.mean()),fallback_days=int(day.fallback.sum()),
            fallback_ratio=float(day.fallback.mean()),switches=n_switch,scheduled_switches=scheduled_switches,
            reviews=review_count,mean_holding_days=float(holdings.mean()),daily_std=float(day.score.std()),worst_day=float(day.score.min()),
            mean_raw_dispersion=float(day.raw_dispersion.mean()),new_training_seconds=0.,
            new_model_inference_seconds=0.,selector_seconds=selector_seconds.get(name,0.),
            cached_signal_routing_seconds=routing_seconds[name]))
        def stats(part):
            return dict(score=float(part.score.mean()),accuracy=float(part.accuracy.mean()),days=len(part),
                all_down_days=int(part.up.eq(0).sum()),all_down_ratio=float(part.up.eq(0).mean()),
                fallback_days=int(part.fallback.sum()))
        for year,g in day.groupby(day.index.year):yearly.append(dict(model=name,year=year,**stats(g)))
        for month,g in day.groupby(day.index.to_period('M')):monthly.append(dict(model=name,month=str(month),**stats(g)))
        for regime,g in day.groupby('regime'):regimes.append(dict(model=name,regime=regime,**stats(g)))
    daily=pd.concat(dailies,ignore_index=True)
    pivot=daily.pivot(index='date',columns='model',values='score')
    if len(pivot)!=683 or pivot.isna().any().any():raise ValueError('Different evaluation dates')
    comparison=pd.DataFrame(metrics)
    for i,row in comparison.iterrows():
        delta=pivot[row.model]-pivot.annual_strict
        lo,hi=bootstrap(delta,5000,42,block=10)
        comparison.loc[i,'paired_delta_strict']=float(delta.mean())
        comparison.loc[i,'paired_ci_low']=lo;comparison.loc[i,'paired_ci_high']=hi
    baseline=comparison.loc[comparison.model.eq('annual_strict')].iloc[0]
    comparison['improves_both']=(comparison.score>baseline.score+1e-12)&(comparison.all_down_days<baseline.all_down_days)
    annual=pd.DataFrame(yearly)
    base_year=annual.loc[annual.model.eq('annual_strict')].set_index('year').score
    comparison['no_yearly_score_decline']=[bool((annual.loc[annual.model.eq(n)].set_index('year').score-base_year).ge(-1e-12).all()) for n in comparison.model]
    comparison['supported_historical_candidate']=comparison.improves_both & comparison.paired_ci_low.gt(0) & comparison.no_yearly_score_decline
    comparison['pareto']=[not ((comparison.score>=r.score-1e-12)&(comparison.all_down_days<=r.all_down_days)&
        ((comparison.score>r.score+1e-12)|(comparison.all_down_days<r.all_down_days))).any() for r in comparison.itertuples()]
    comparison.to_csv(report/'comparison.csv',index=False)
    comparison.loc[comparison.pareto].to_csv(report/'pareto.csv',index=False)
    daily.to_csv(report/'daily_scores.csv',index=False);annual.to_csv(report/'yearly.csv',index=False)
    pd.DataFrame(monthly).to_csv(report/'monthly.csv',index=False);pd.DataFrame(regimes).to_csv(report/'regimes.csv',index=False)
    # Append outer evaluation only after all strategy decisions are complete.
    evaluated=diagnostics.merge(daily[['date','model','score']],on=['date','model'],validate='one_to_one')
    evaluated.rename(columns={'score':'subsequent_actual_daily_score'}).to_csv(report/'decision_log.csv',index=False)
    switches=[]
    for event in evaluated.loc[evaluated.scheduled_switch].itertuples():
        dates=pivot.index[(pivot.index>=event.date)&(pivot.index.year==event.date.year)][:10]
        candidate=pd.DataFrame(pool_perf).set_index('date')
        after=candidate.loc[dates,event.selected_strategy+'__score']
        old=candidate.loc[dates,event.previous_strategy+'__score']
        before_dates=pivot.index[(pivot.index<event.date)&(pivot.index.year==event.date.year)][-10:]
        before=candidate.loc[before_dates,event.previous_strategy+'__score']
        switches.append(dict(model=event.model,date=event.date,previous_strategy=event.previous_strategy,
            selected_strategy=event.selected_strategy,validation_advantage=event.advantage,validation_margin=event.margin,
            next_days=len(dates),previous_10day_score=float(before.mean()) if len(before) else None,
            next_10day_selected_score=float(after.mean()),next_10day_previous_score=float(old.mean()),
            subsequent_paired_delta=float((after-old).mean()),hindsight_worse_switch=bool((after-old).mean()<0)))
    switch=pd.DataFrame(switches);switch.to_csv(report/'switch_diagnostics.csv',index=False)
    summary=switch.groupby('model').agg(switches=('date','size'),worse_switches=('hindsight_worse_switch','sum'),
        worse_switch_ratio=('hindsight_worse_switch','mean'),mean_post_switch_paired_delta=('subsequent_paired_delta','mean')).reset_index()
    summary.to_csv(report/'switch_summary.csv',index=False)
    conditional=[]
    for (name,state),g in daily.groupby(['model','fallback']):conditional.append(dict(model=name,fallback=state,days=len(g),score=float(g.score.mean()),accuracy=float(g.accuracy.mean())))
    pd.DataFrame(conditional).to_csv(report/'fallback_conditional.csv',index=False)
    # Exact annual baseline parity protects both binary decisions and raw output.
    parity=[]
    for strategy,old in SOURCE_NAMES.items():
        new=prediction.loc[prediction.model.eq('annual_'+strategy)].sort_values(['date','stock_id'])
        previous=pool[strategy]
        np.testing.assert_array_equal(new.pred.to_numpy(),previous.pred.to_numpy())
        np.testing.assert_array_equal(new.signal.to_numpy(),previous.signal.to_numpy())
        parity.append(dict(strategy=strategy,direction_mismatches=0,max_raw_error=0.))
    elapsed=time.perf_counter()-start
    write(report/'verification.json',dict(protected_files_unchanged=verify_guard(root),baseline_parity=parity,
        full_rolling_retraining_performed=False,new_training_seconds=0.,replay_wall_seconds=elapsed,
        availability='frozen conservative label_available_date and feature source assumptions; not actual historical publication proof',
        latest_outer_used_for_selection='only previously predicted rows with available_at < current cutoff; no current or future rows',
        prospective_predictions_created=0,promotion=False))
    make_report(root,report,comparison,annual,summary)
    print(comparison.to_string(index=False),flush=True);print(report,flush=True)


def make_report(root,report,x,annual,switches):
    configs=pd.DataFrame([dict(model=n,**c) for n,c in a.CONFIGS.items()]).fillna('—')
    promising=x.loc[x.improves_both & x.model.isin(a.CONFIGS)]
    write(report/'recommendation.json',dict(status='KEEP_PRODUCTION_AND_FROZEN_JOINTA',
        promising_point_estimates=promising.model.tolist(),prospective_required=True,
        independent_test=False,promotion=False,full_retraining_study_still_needed=True))
    text='''# Adaptive JointA：嚴格時間因果的 selector-only rolling 研究

Production champion、Frozen JointA、Soft Blend、Weighted Residual、舊config／模型／submission／reports全部保留。沒有切換正式模型，也沒有新增任何聲稱是prospective的歷史預測。先固定10個設定，再執行相同683日期；沒有以outer分數回調window、interval或margin。

## 選模頻率 audit

舊歷史模型在2024／2025／2026年度fold起點各訓練一次；parameters、hyperparameters、calibration與候選ensemble weights在整個fold固定。Strict透過年度inner前30/30/29日calibration、後30/30/29日decision選residual weight；沒有可行候選則original refit。Weighted residual最大化inner score；Soft Blend另選第二層lambda，亦在年度起點固定。Prospective每次成功prepare則重新training／tuning／選weights，predict只載入bundle：歷史annual與prospective daily prepare不一致。

本輪 **只更新五個已存在策略之間的selector**，不重新fit模型、scaler或classifier，不更新候選內部weights。策略包括Original EN、Expanded EN、Weighted Residual、Strict與Soft Blend；同一epoch使用相同training cutoff、Top50、feature規則與合法inner cache。每10/20/40個交易日review；策略是否真的切換由當時legal rolling validation決定。這不等同每10/20/40日完整rolling model retraining。

## 時間邊界

每個預測日：先從先前已產生的五策略共同50股預測，取label_available_date在當日09:00之前的完整ground truth；只用同一model epoch的最近W日績效作forward validation，決定策略，再選當日已生成的raw signals，最後才附當日actual return評分。當日或未公布的歷史labels不能進入選擇。資料不足時完整fallback original；換年度模型epoch時重設validation，不能拿不同版本或訓練內預測冒充當前模型的OOF成績。

這個rolling performance window是已發生且已公布的過去OOF預測成績，不是重新fit候選的inner calibration window。使用先前outer日期已公布的結果作未來selector的forward validation是本研究的適應機制，不是利用同日outer outcome選方向。Source candidate fitting/calibration仍只用年度cutoff前的資料。歷史發布時點不可還原，沿用原研究的保守availability assumptions，沒有聲稱驗證真實歷史download vintages。

## 預先定義的比較矩陣

'''+table(configs)+'''

Margin只由當時validation的paired差異估算：1×五日block mean的standard error。Hysteresis要求同候選連續兩次scheduled review通過margin。Conservative要求勝過original及margin，否則original。Regime使用已公布的最近20日market return volatility，門檻是當時更早rolling20 volatility的expanding median；同regime樣本在60日window至少20日才分組選擇，不足則pooled。完全不用當日market return或全期分位點。

## 相同683日結果

'''+table(x[['model','score','accuracy','all_down_days','all_down_ratio','all_up_days','mean_up','fallback_days','switches','mean_holding_days','paired_delta_strict','paired_ci_low','paired_ci_high','improves_both']])+'''

## 年度

'''+table(annual)+'''

## Switching

'''+table(switches)+'''

switches總數包含跨年度reset造成的策略名稱變更；scheduled_switches另列真正review切換，model epoch更新也另存。holding period是策略名稱連續持有日期；同名策略跨年度仍可能更換底層模型。Fallback日包含直接選original及選中Strict而其當年度已fallback original，並非全部代表資料不足。固定annual Original在表中也視為使用original的100%日期，不能把它解讀為selector錯誤。

switch_diagnostics的10日後續差異只作事後報告，跨年度與期末截短標明實際天數；不參與當時selection。candidate aliases可能有相同directions，因此切換策略名稱不一定改變股票方向。validation不允許拿下一日labels或future-fitted preprocessors補資料。

## Pareto frontier

'''+table(x.loc[x.pareto,['model','score','all_down_days','all_down_ratio']])+'''

## 統計與成本

配對daily score差異以10日moving block bootstrap、5000次seed42給95% CI，未做多重比較校正；不能只因point estimate好就宣稱可靠優勢。683天已反覆研究，所有結果exploratory，需要新的prospective observation。No-yearly-decline僅作保守描述性診斷，不作回調參數的搜尋目標。

本輪new training time=0，候選training／inference已在舊研究完成，實測replay wall time見verification.json；selector計算和bootstrap不等同完整ML retraining成本。完整rolling retraining仍需在每個新cutoff重新fit scaler、候選模型與inner search，並生成當時合法、版本一致的validation，不能把這份cache-only結果當作已做完該工作。Monthly、regime、raw dispersion、worst day及switch/fallback詳表均另存CSV。

## 產出與重現

decision_log.csv逐日保存available cutoff、validation dates／scores、selected model version、previous strategy、switch reason、training cutoff、prediction分布與事後附加actual score。candidate_performance_ledger.csv保存原始合法release時間；model_epochs.json保存共同cutoff稽核。

`.venv/bin/python scripts/adaptive_jointa_study.py --experiment NEW_UNIQUE_ID`

已存在ID拒絕覆寫，初始化先保存protocol、全部既有檔案SHA、input receipts及source snapshots。詳見docs/ADAPTIVE_JOINTA.md。即使有改善也只能列為獨立shadow候選，不能自動promote；本輪沒有產生或回填prospective日期。
'''
    with (report/'REPORT.md').open('x') as f:f.write(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);v=p.parse_args()
    if Path(v.experiment).name!=v.experiment or v.experiment in ['.','..']:raise ValueError('Invalid experiment ID')
    root=ROOT/'artifacts/adaptive_jointa'/v.experiment
    initialize(root);run(root)
