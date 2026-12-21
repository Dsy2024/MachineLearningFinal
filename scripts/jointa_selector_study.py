"""Predefined cached walk-forward selector experiments; never promotes a model."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.common import digest
from src.shadow import selector_challenger as sel
from src.shadow import jointa
from src.validation.metrics import bootstrap

W = ROOT / 'artifacts/return_weighted/20261118T081447049429Z'
D = ROOT / 'artifacts/direction_strategy/20261118T030233540312Z'
OLD = ROOT / 'reports/return_weighted/20261118T081447049429Z/oof_predictions.csv'
PROTOCOL = dict(version=1, configs=sel.CONFIGS, epsilons=sel.EPSILONS,
    seed=42, bootstrap_samples=5000, bootstrap_block=10,
    folds=['2024', '2025', '2026'], training_days=504, inner_days=60,
    cached_base_models=True, base_trials_per_classifier=2, feature_set='frozen C / F',
    thresholds=dict(regression=0., native_classifier=.5),
    calibration='early chronological inner returns to centered class probability, slope clipped [0,.1], return units',
    longer_decision='same existing 60/58 complete dates: first third calibration, remaining two thirds decision; not a new 90-day refit',
    blocks='three chronological decision blocks; upstream base hyperparameters still use full inner, as original',
    epsilon='0 or .00005; earlier two decision blocks choose a candidate for each epsilon; last block chooses epsilon; final selector uses all decision blocks',
    soft='separate lambda in [0,.25,.5,.75,1] mixes original return and calibrated expanded+stock residual return; all parameters chosen only in inner',
    frequency='annual fold decisions expanded to daily frequency; not 683 independent selector fits',
    outer_use='descriptive evaluation only, no feedback to configs; exposed historical 683 dates are exploratory',
    production_changed=False, promotion=False)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def table(frame):
    def fmt(x):
        return f'{x:.8g}' if isinstance(x, (float, np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(frame.columns)+' |', '| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False, name=None)])


def verify_guard(root):
    protected = json.loads((root/'protected.json').read_text())
    changed = [p for p, h in protected.items() if not (ROOT/p).exists() or digest(ROOT/p) != h]
    if changed:
        raise ValueError('Protected preexisting files changed: '+repr(changed))
    return len(protected)


def initialize(root):
    root.mkdir(parents=True, exist_ok=False)
    protected = {str(p.relative_to(ROOT)): digest(p)
        for base in ['artifacts', 'reports', 'submissions', 'configs', 'src', 'scripts', 'tests']
        for p in (ROOT/base).rglob('*') if p.is_file() and root not in p.parents and '__pycache__' not in p.parts}
    for p in ['README.md', 'SUBMISSION.md', 'uv.lock', 'sample_submission.csv']:
        protected[p] = digest(ROOT/p)
    write(root/'protected.json', protected)
    write(root/'protocol.json', PROTOCOL)  # sealed before inspecting outer outcomes
    for p in [Path(__file__), ROOT/'src/shadow/selector_challenger.py']:
        target = root/'runtime_source'/p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    write(root/'runtime_hashes.json', {str(p.relative_to(ROOT)): digest(p) for p in
        [Path(__file__), ROOT/'src/shadow/selector_challenger.py']})


def load_fold(fold):
    frames = []
    for stage in ['inner', 'outer']:
        p = pd.read_csv(W/f'fold_{fold}/{stage}_probabilities.csv', dtype={'stock_id': str}, parse_dates=['date'])
        e = pd.read_csv(D/f'fold_{fold}/{stage}_signals.csv', dtype={'stock_id': str}, parse_dates=['date'])
        np.testing.assert_array_equal(p[['date','stock_id']], e[['date','stock_id']])
        np.testing.assert_allclose(p.realized_return, e.realized_return, atol=1e-12, rtol=0)
        if p.duplicated(['date','stock_id']).any() or not p.groupby('date').size().eq(50).all():
            raise ValueError('Incomplete/duplicate cache')
        if not np.array_equal(p.y, (p.realized_return > 0).astype(int)):
            raise ValueError('Cache target mismatch')
        probabilities = {n: p[n].to_numpy(dtype=np.float32 if n.startswith('xgb_') else float) for n in sel.SLOTS}
        frames.append((p, e, probabilities))
    if frames[0][0].date.max() >= frames[1][0].date.min():
        raise ValueError('Inner/outer chronology overlap')
    return frames


def model_timing(fold, source):
    old = json.loads((D/f'fold_{fold}/base_fits.json').read_text())
    fits = json.loads((ROOT/'reports/return_weighted'/W.name/'fits.json').read_text())
    # Shared model pool cost is allocated once per policy, not multiplied by days.
    needed = ['original'] if source == 'original_refit' else ['original','expanded']
    training = sum(old[n]['inner_fit_seconds']+old[n]['historical_outer_fit_seconds'] for n in needed)
    inference = sum(old[n]['historical_inference_seconds'] for n in needed)
    if source not in ['reference', 'original_refit']:
        f = next(x for x in fits if x['fold'] == fold and x['model'] == source)
        h = f.get('historical_timing') or {}
        training += f['inner_fit_seconds']+f['training_seconds']+h.get('inner_fit_seconds',0)+h.get('full_fit_seconds',0)
        inference += f['inference_seconds']+h.get('inference_seconds',0)
    return training, inference


def run(root):
    outputs, selections, daily_records, instability = [], [], [], []
    started = time.perf_counter()
    for fold in range(3):
        (ip, ei, pi), (op, eo, po) = load_fold(fold)
        original, expanded, returns = sel.arrays(ei.original), sel.arrays(ei.expanded), sel.arrays(ip.realized_return)
        oo, oe = sel.arrays(eo.original), sel.arrays(eo.expanded)
        choices = {}
        for name, config in sel.CONFIGS.items():
            start = time.perf_counter()
            choice, candidates = sel.select(original, expanded, pi, returns, config)
            select_seconds = time.perf_counter()-start
            choices[name] = choice
            write(root/f'fold_{fold}'/f'{name}_selection.json', choice)
            write(root/f'fold_{fold}'/f'{name}_inner_candidates.json', candidates)
            # Selection is complete before any outer return is used below.
            start = time.perf_counter()
            raw = sel.apply(choice, oo, oe, po)
            infer_seconds = time.perf_counter()-start
            if name == 'jointA_strict':
                old = jointa.select(ip, ei.original.to_numpy(), ei.expanded.to_numpy(), pi)
                old_raw = jointa.apply(old, eo.original.to_numpy(), eo.expanded.to_numpy(), po)
                np.testing.assert_allclose(raw.ravel(), old_raw, atol=1e-10, rtol=0)
                np.testing.assert_array_equal(raw.ravel()>0, old_raw>0)
            summary = dict(fold=fold, model=name, choice=choice, selection_seconds=select_seconds,
                inference_seconds=infer_seconds, **dict(zip(['cached_selected_model_train_seconds','cached_selected_model_inference_seconds'], model_timing(fold,choice['source']))))
            selections.append(summary)
            out = op[['date','stock_id','y','realized_return']].copy()
            out['signal'], out['pred'] = raw.ravel(), (raw.ravel()>0).astype(int)
            out['model'], out['fold'], out['fallback'] = name, fold, choice['fallback']
            outputs.append(out)
            # Offline diagnostic oracle is never a selector input.
            chosen_daily = sel.daily(raw, op.realized_return)
            base_daily = sel.daily(oo, op.realized_return)
            all_daily = np.stack([sel.daily(sel.apply(q,oo,oe,po), op.realized_return) for q in candidates])
            oracle = all_daily.max(axis=0)
            inner_mask = slice(choice['calibration_days'],None)
            inner_selected = sel.daily(sel.apply(choice,original,expanded,pi)[inner_mask], returns[inner_mask])
            inner_base = sel.daily(original[inner_mask], returns[inner_mask])
            delta = inner_selected-inner_base
            leave_one = (delta.sum()-delta)/(len(delta)-1)
            instability.append(dict(fold=fold,model=name,inner_mean_delta=float(delta.mean()),
                min_leave_one_date_delta=float(leave_one.min()),max_leave_one_date_delta=float(leave_one.max()),
                largest_absolute_delta_share=float(abs(delta).max()/abs(delta).sum()) if abs(delta).sum() else 0.,
                selected_positive_delta_days=int((delta>0).sum()),decision_days=len(delta)))
            for k, date in enumerate(op.date.drop_duplicates()):
                daily_records.append(dict(date=date,fold=fold,model=name,
                    original_validation_score=choice['original_validation_score'],
                    challenger_validation_score=choice['best_challenger_validation_score'],
                    selected_validation_score=choice['score'],
                    original_inner_all_down=choice['original_all_down'],
                    challenger_inner_all_down=choice['best_challenger_all_down'],
                    selected_inner_all_down=choice['all_down'],
                    source=choice['source'],residual_weight=choice['weight'],soft_lambda=choice['lambda'],
                    epsilon=choice['epsilon'],fallback=choice['fallback'],fallback_reason=choice['fallback_reason'],
                    outer_score=chosen_daily[k],outer_original_score=base_daily[k],
                    subsequent_outer_delta=chosen_daily[k]-base_daily[k],
                    diagnostic_oracle_score=oracle[k],diagnostic_oracle_regret=oracle[k]-chosen_daily[k],
                    fallback_hindsight_missed_opportunity=bool(choice['fallback'] and oracle[k]>base_daily[k]+1e-12),
                    nonfallback_hindsight_harm=bool(not choice['fallback'] and chosen_daily[k]<base_daily[k]-1e-12)))
        for name, signal in [('original_reference',oo), ('expanded_reference',oe)]:
            out = op[['date','stock_id','y','realized_return']].copy()
            out['signal'],out['pred'],out['model'],out['fold'],out['fallback'] = signal.ravel(),(signal.ravel()>0).astype(int),name,fold,False
            outputs.append(out)
        print('Completed fold',fold,[(n,c['source'],c['weight'],c['lambda'],c['fallback']) for n,c in choices.items()],flush=True)
    pred = pd.concat(outputs,ignore_index=True)
    # Baseline parity against independently saved historical predictions.
    previous = pd.read_csv(OLD,dtype={'stock_id':str},parse_dates=['date'])
    parity = []
    for new,old in [('jointA_strict','expanded_blend_jointA'),('original_reference','original_reference'),('expanded_reference','expanded_reference')]:
        a=pred.loc[pred.model.eq(new)].sort_values(['date','stock_id'])
        b=previous.loc[previous.model.eq(old)].sort_values(['date','stock_id'])
        np.testing.assert_array_equal(a[['date','stock_id']],b[['date','stock_id']])
        np.testing.assert_array_equal(a.pred,b.pred)
        np.testing.assert_allclose(a.signal,b.signal,atol=1e-10,rtol=0)
        parity.append(dict(model=new,direction_mismatches=0,max_raw_error=float(abs(a.signal.to_numpy()-b.signal.to_numpy()).max())))
    weighted = previous.loc[previous.model.eq('expanded_blend_score')].copy()
    weighted['fallback'] = False
    weighted['model'] = 'weighted_residual_score_reference'
    pred = pd.concat([pred,weighted[pred.columns]],ignore_index=True)
    report = ROOT/'reports/jointa_selector'/root.name
    report.mkdir(parents=True,exist_ok=False)
    pred.to_csv(report/'predictions.csv',index=False)
    diag = pd.DataFrame(daily_records)
    diag.to_csv(report/'fallback_diagnostics.csv',index=False)
    pd.DataFrame(instability).to_csv(report/'inner_instability.csv',index=False)
    write(report/'selections.json',selections)
    write(report/'baseline_parity.json',parity)
    rows, years, daily_frames, conditional = [], [], [], []
    for name,p in pred.groupby('model'):
        p = p.copy();p['contribution']=(2*p.pred-1)*p.realized_return
        g=p.groupby('date');day=g.agg(score=('contribution','mean'),accuracy=('pred',lambda x:0),up=('pred','sum'),fallback=('fallback','first'),dispersion=('signal',lambda x:float(np.std(x))))
        day['accuracy']=p.assign(correct=p.pred.eq(p.y)).groupby('date').correct.mean()
        day['model']=name;daily_frames.append(day.reset_index())
        selected = [s for s in selections if s['model']==name]
        rows.append(dict(model=name,score=float(day.score.mean()),accuracy=float(day.accuracy.mean()),
            all_down_days=int(day.up.eq(0).sum()),all_down_ratio=float(day.up.eq(0).mean()),
            all_up_days=int(day.up.eq(50).sum()),all_up_ratio=float(day.up.eq(50).mean()),mean_up=float(day.up.mean()),
            fallback_days=int(day.fallback.sum()) if selected else None,
            fallback_ratio=float(day.fallback.mean()) if selected else None,
            fallback_folds=sum(s['choice']['fallback'] for s in selected) if selected else None,
            raw_dispersion=float(day.dispersion.mean()),daily_std=float(day.score.std()),worst_day=float(day.score.min()),
            selector_seconds=sum(s['selection_seconds'] for s in selected) if selected else None,
            combination_inference_seconds=sum(s['inference_seconds'] for s in selected) if selected else None,
            cached_selected_model_train_seconds=sum(s['cached_selected_model_train_seconds'] for s in selected) if selected else None,
            cached_selected_model_inference_seconds=sum(s['cached_selected_model_inference_seconds'] for s in selected) if selected else None))
        for year, part in day.groupby(day.index.year):
            years.append(dict(model=name,year=year,score=float(part.score.mean()),accuracy=float(part.accuracy.mean()),
                all_down_days=int(part.up.eq(0).sum()),fallback_days=int(part.fallback.sum()) if selected else None,days=len(part)))
        if selected:
            for state, part in day.groupby('fallback'):
                conditional.append(dict(model=name,fallback=bool(state),days=len(part),score=float(part.score.mean()),accuracy=float(part.accuracy.mean())))
    daily=pd.concat(daily_frames,ignore_index=True)
    pivot=daily.pivot(index='date',columns='model',values='score')
    if pivot.isna().any().any() or len(pivot)!=683:
        raise ValueError('Evaluation dates differ')
    comparison=pd.DataFrame(rows)
    for i,row in comparison.iterrows():
        delta=pivot[row.model]-pivot.jointA_strict
        low,high=bootstrap(delta,PROTOCOL['bootstrap_samples'],42,block=PROTOCOL['bootstrap_block'])
        comparison.loc[i,'paired_delta_strict']=float(delta.mean())
        comparison.loc[i,'paired_ci_low']=low;comparison.loc[i,'paired_ci_high']=high
    base=comparison.loc[comparison.model.eq('jointA_strict')].iloc[0]
    comparison['improves_both']=(comparison.score>base.score+1e-12)&(comparison.all_down_days<base.all_down_days)
    comparison['statistically_supported']=comparison.improves_both & comparison.paired_ci_low.gt(0)
    comparison['pareto']= [not ((comparison.score>=q.score-1e-12)&(comparison.all_down_days<=q.all_down_days)&
        ((comparison.score>q.score+1e-12)|(comparison.all_down_days<q.all_down_days))).any() for q in comparison.itertuples()]
    comparison.to_csv(report/'comparison.csv',index=False)
    comparison.loc[comparison.pareto].to_csv(report/'pareto.csv',index=False)
    pd.DataFrame(years).to_csv(report/'yearly.csv',index=False)
    pd.DataFrame(conditional).to_csv(report/'fallback_conditional.csv',index=False)
    daily.to_csv(report/'daily_scores.csv',index=False)
    write(report/'verification.json',dict(protected_files_unchanged=verify_guard(root),
        baseline_parity=parity,days=len(pivot),new_training_seconds=0.,
        elapsed_seconds=time.perf_counter()-started,promotion=False,
        runtime_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'src/shadow/selector_challenger.py']}))
    make_report(report,root)
    print(comparison.to_string(index=False),flush=True)
    print(report,flush=True)


def make_report(report,root):
    x=pd.read_csv(report/'comparison.csv');y=pd.read_csv(report/'yearly.csv')
    choices=json.loads((report/'selections.json').read_text())
    short=pd.DataFrame([dict(fold=s['fold'],model=s['model'],source=s['choice']['source'],
        weight=s['choice']['weight'],soft_lambda=s['choice']['lambda'],epsilon=s['choice']['epsilon'],fallback=s['choice']['fallback'],
        calibration_days=s['choice']['calibration_days'],decision_days=s['choice']['decision_days']) for s in choices])
    short.to_csv(report/'selection_summary.csv',index=False)
    promising=x.loc[x.improves_both & x.model.isin(sel.CONFIGS)]
    # No auto promotion; this is a research recommendation, not a registry update.
    recommendation='CONTINUE_EXISTING_SHADOW; NO_PROMOTION'
    write(report/'recommendation.json',dict(status=recommendation,promising=promising.model.tolist(),
        prospective_required=True,independent_test=False,production_changed=False))
    text='''# JointA selector：探索性 walk-forward 比較

Production champion、兩份 Frozen JointA（原版與 new_v2）、所有舊模型、預測、提交及研究輸出保持本輪開始時的原狀。未修正或重新 seal 現存 workflow。預先固定少量設定，沒有看到本輪 outer 結果後再調參。683 日已多次研究，不能視為獨立 test。

## 現有 selector audit

`src/shadow/jointa.py` 的 strict 選擇要求 candidate score > original score + 1e-12，且 all-Down days < original；可行候選按 score、再 all-Down 決勝，沒有候選則 original refit。官方 score 為每股 (2*prediction−1)*realized_return 的平均；每日完整50股再等權平均。all-Down 是同日50股全部 signal <= 0，不是 raw mean < 0。

每個 annual fold 使用最近504個合法訓練日期、inner60日期（完整Top50實際60/60/58）。上游參數由全部inner選擇，再把前30/30/29日期用作 calibration，後30/30/29日期選 residual weight 0/.25/.5/.75/1。概率透過早期inner cross-sectional return calibration（slope clipped [0,.1]）轉成報酬單位，threshold始終0；沒有額外threshold搜尋。這兩半不是獨立於上游調參的新測試。原版 `fit()` 不論是否fallback都fit original和expanded，並且只在選到非零stock weight時fit完整classifier；fallback使用該cutoff重新fit的original，而非固定production artifact。歷史只在每個年度fold決策一次，fallback天數不是每天重新決策的次數。

11/17–19 的 validation score original=0.000237604746，expanded=-0.001190163230，decision=9/30–11/13；沒有混合候選同時通過原本雙條件。這不代表程式異常。開始本輪時 original frozen workflow 的current source已被改過ensure_ontime日期判斷，舊seal會拒絕它；new_v2是另一份既有recipe。此次不變更兩者，歷史 strict 以cached predictions重現。

## 統一結果

'''+table(x[['model','score','accuracy','all_down_days','all_down_ratio','all_up_days','mean_up','fallback_ratio','paired_delta_strict','paired_ci_low','paired_ci_high','improves_both']])+'''

## 預先定義的 inner 變體

- strict：原本一半calibration、一半decision，雙條件。
- longer_decision：同一60/58日內改為20/19日calibration、40/39日decision；不宣稱是額外90日訓練或更早資料refit。
- multiblock：同longer_decision，再要求三個chronological blocks中至少兩個paired score delta>0。
- score_first：original也是候選，Score優先；在best−epsilon內選all-Down較少者。epsilon只取0或0.00005；先用前兩decision blocks選每種epsilon的候選，最後一block決定epsilon，最後在全部decision日期套用。epsilon的選擇與上游參數共享inner，外層不參與。
- stability：原30/29decision拆三blocks，要求mean paired delta>0、至少兩block改善，最大化mean delta−0.5*std(block delta)；original始終可fallback。
- soft_blend：原35個expanded+calibrated-stock候選，再以獨立第二層lambda=0/.25/.5/.75/1與original predicted return混合，依inner Score、再all-Down決勝。兩邊均為小數報酬單位，概率不直接混入報酬。lambda=0明確保留完整fallback。

'''+table(short)+'''

## 年度

'''+table(y)+'''

## Pareto frontier

'''+table(x.loc[x.pareto,['model','score','all_down_days','all_down_ratio']])+'''

## Fallback、穩定性及限制

`fallback_conditional.csv`分開fallback/nonfallback日期的分數；`fallback_diagnostics.csv`列每日當時validation原版／候選／選中score、all-Down、source、residual weight、第二層lambda、epsilon、原因與之後outer差異。oracle regret是事後每日最佳候選的上界，只作診斷，不可拿來調參或宣稱可實現績效；hindsight missed opportunity不代表當時fallback不合理。`inner_instability.csv`列所選策略相對original的block／leave-one-date-out集中度；不是重訓所有模型後的新獨立結果。

fallback下降或switch增加本身不是改善；只標記Score增加且all-Down下降的promising point estimate。CI為配對daily差異的moving10-day block bootstrap，5000次seed42，未做多重比較校正。只有三個年度選擇、且年份不同，不能由683 daily rows推斷有683次獨立選模證據。需要 prospective evaluation，沒有任何自動promotion。

## 計時與可重現

本輪不重訓base models，new training time=0；`comparison.csv`分開實測selector／組合inference時間與舊logs的selected model training／inference時間。舊logs不是本輪重測，且只屬selected serving models，不包括搜尋全部候選pool的共同成本。資料cache保留原訓練時scaler、encoding和feature alignment；outer訊號讀回時XGBoost概率恢復float32以重現舊calibration。`baseline_parity.json`確認三個基準逐股directions與raw signal重現，`verification.json`確認全部本輪前既有檔案雜湊不變。

建議：'''+recommendation+'''。候選若兩項改善仍僅是探索性point estimate；不得自動替換現有champion或Frozen JointA。原prospective workflow優先保留，第三策略先獨立凍結設定；不能事後補寫已截止的預測。詳見docs/JOINTA_SELECTOR_STUDY.md。

重現：`.venv/bin/python scripts/jointa_selector_study.py --experiment NEW_UNIQUE_ID`。已存在ID會拒絕覆寫。
'''
    with (report/'REPORT.md').open('x') as f:f.write(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);a=p.parse_args()
    if Path(a.experiment).name!=a.experiment or a.experiment in ['.','..']:
        raise ValueError('Invalid experiment ID')
    root=ROOT/'artifacts/jointa_selector'/a.experiment
    initialize(root)
    run(root)
