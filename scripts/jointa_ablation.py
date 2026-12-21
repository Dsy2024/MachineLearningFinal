"""Matched sample-weight ablation on cached, legal OOF; not a new test set."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.shadow import jointa
from src.validation.metrics import score_rows,summarize,bootstrap

W=ROOT/'artifacts/return_weighted/20261118T081447049429Z'
D=ROOT/'artifacts/direction_strategy/20261118T030233540312Z'


def run(root,run_id=None):
    jointa.w.ds.verify(root)
    if (root/'recipe.json').exists():
        from src.shadow.workflow import verify
        verify(root)
    run_id=run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if Path(run_id).name!=run_id or run_id in ['.','..']:raise ValueError('Invalid run ID')
    report=ROOT/'reports/jointa_shadow'/root.name/'ablation'/run_id;report.mkdir(parents=True,exist_ok=False)
    outputs=[];choices=[]
    main=[('A_expanded_only',None,None),('B_unweighted_blend',False,False),('C_weighted_blend',True,False),
          ('D_frozen_weighted_jointA',True,True),('E_unweighted_jointA',False,True),('original_reference',None,None)]
    for fold in range(3):
        ip=pd.read_csv(W/f'fold_{fold}/inner_probabilities.csv',dtype={'stock_id':str},parse_dates=['date'])
        op=pd.read_csv(W/f'fold_{fold}/outer_probabilities.csv',dtype={'stock_id':str},parse_dates=['date'])
        # CSV serialized float32 XGBoost outputs with float32 precision. Restore
        # their original dtype before return calibration; do not perturb signals.
        for frame in [ip,op]:
            for name in frame:
                if name.startswith('xgb_'):frame[name]=frame[name].astype(np.float32)
        ei=pd.read_csv(D/f'fold_{fold}/inner_signals.csv',dtype={'stock_id':str},parse_dates=['date'])
        eo=pd.read_csv(D/f'fold_{fold}/outer_signals.csv',dtype={'stock_id':str},parse_dates=['date'])
        np.testing.assert_array_equal(ip[['date','stock_id']],ei[['date','stock_id']]);np.testing.assert_array_equal(op[['date','stock_id']],eo[['date','stock_id']])
        np.testing.assert_allclose(ip.realized_return,ei.realized_return,atol=1e-12,rtol=0)
        np.testing.assert_allclose(op.realized_return,eo.realized_return,atol=1e-12,rtol=0)
        configurations=[(name,weighted,joint,None) for name,weighted,joint in main]
        for slot in jointa.SLOTS:
            for weighted in [False,True]:
                for joint in [False,True]:configurations.append((f'slot_{slot}_{"weighted" if weighted else "unweighted"}_{"jointA" if joint else "score"}',weighted,joint,[slot]))
        for name,weighted,joint,slots in configurations:
            if weighted is None:
                signal=eo['original' if name=='original_reference' else 'expanded'].to_numpy();choice=dict(source='reference',fallback=False)
            else:
                choice=jointa.select(ip,ei.original.to_numpy(),ei.expanded.to_numpy(),{c:ip[c].to_numpy() for c in ip if c not in ['date','stock_id','y','realized_return']},weighted,joint,slots)
                signal=jointa.apply(choice,eo.original.to_numpy(),eo.expanded.to_numpy(),{c:op[c].to_numpy() for c in op if c not in ['date','stock_id','y','realized_return']})
            out=op[['date','stock_id','y','realized_return']].copy();out['signal']=signal;out['pred']=(signal>0).astype(int);out['model']=name;out['fold']=fold;outputs.append(out)
            choices.append(dict(fold=fold,policy=name,choice=choice))
    pred=pd.concat(outputs,ignore_index=True);summaries=[];dailies=[];yearly=[]
    for name,p in pred.groupby('model'):
        rows,daily=score_rows(p,sorted(p.stock_id.unique()));stats=summarize(rows,daily,2000,42);up=p.pred.eq(1);count=p.groupby('date').pred.sum()
        stats.update(model=name,all_down_days=int(count.eq(0).sum()),all_down_ratio=float(count.eq(0).mean()),all_up_days=int(count.eq(50).sum()),mean_up=float(count.mean()),
            up_precision=float(p.loc[up,'realized_return'].gt(0).mean()) if up.any() else np.nan,up_mean_return=float(p.loc[up,'realized_return'].mean()) if up.any() else np.nan,
            down_mean_return=float(p.loc[~up,'realized_return'].mean()) if (~up).any() else np.nan)
        summaries.append(stats);dailies.append(daily.reset_index().assign(model=name))
        for y,g in p.groupby(p.date.dt.year):yearly.append(dict(model=name,year=int(y),score=float(((2*g.pred-1)*g.realized_return).mean()),accuracy=float(g.pred.eq(g.y).mean()),all_down_days=int(g.groupby('date').pred.sum().eq(0).sum())))
    daily=pd.concat(dailies,ignore_index=True);pivot=daily.pivot(index='date',columns='model',values='score');assert not pivot.isna().any().any()
    for row in summaries:
        for base,label in [('original_reference','champion_recipe'),('D_frozen_weighted_jointA','frozen_jointA')]:
            delta=pivot[row['model']]-pivot[base];row['delta_'+label]=float(delta.mean());row[label+'_ci_low'],row[label+'_ci_high']=bootstrap(delta,2000,42,block=10)
    comparison=pd.DataFrame(summaries);pairs=[]
    for a,b in [('C_weighted_blend','B_unweighted_blend'),('D_frozen_weighted_jointA','E_unweighted_jointA')]:
        delta=pivot[a]-pivot[b];lo,hi=bootstrap(delta,2000,42,block=10);pairs.append(dict(weighted=a,unweighted=b,delta=float(delta.mean()),ci_low=lo,ci_high=hi))
    for slot in jointa.SLOTS:
        for mode in ['score','jointA']:
            a=f'slot_{slot}_weighted_{mode}';b=f'slot_{slot}_unweighted_{mode}';delta=pivot[a]-pivot[b];lo,hi=bootstrap(delta,2000,42,block=10)
            pairs.append(dict(weighted=a,unweighted=b,delta=float(delta.mean()),ci_low=lo,ci_high=hi))
    previous=pd.read_csv(ROOT/'reports/return_weighted/20261118T081447049429Z/oof_predictions.csv',dtype={'stock_id':str},parse_dates=['date'])
    parity=[]
    for current,old in [('C_weighted_blend','expanded_blend_score'),('D_frozen_weighted_jointA','expanded_blend_jointA')]:
        a=pred.loc[pred.model.eq(current)].sort_values(['date','stock_id']);b=previous.loc[previous.model.eq(old)].sort_values(['date','stock_id'])
        np.testing.assert_array_equal(a[['date','stock_id']],b[['date','stock_id']]);np.testing.assert_array_equal(a.pred,b.pred)
        np.testing.assert_allclose(a.signal,b.signal,atol=1e-10,rtol=0)
        parity.append(dict(policy=current,direction_mismatches=0,max_raw_error=float(np.max(abs(a.signal.to_numpy()-b.signal.to_numpy())))))
    comparison.to_csv(report/'comparison.csv',index=False);pd.DataFrame(pairs).to_csv(report/'paired_weighting.csv',index=False)
    daily.to_csv(report/'daily_scores.csv',index=False);pd.DataFrame(yearly).to_csv(report/'yearly.csv',index=False);pred.to_csv(report/'predictions.csv',index=False)
    jointa.w.write(report/'selection.json',choices);jointa.w.write(report/'parity.json',parity)
    jointa.w.write(report/'protocol.json',dict(major_difference='training sample weights; identical caches, families, 2-trial budget, schema, dates, calibration, lambda grid and selector',
        slots_weighted=jointa.SLOTS,slots_unweighted=[jointa.source_slot(s,False) for s in jointa.SLOTS],
        nominal_slots_each=7,unique_classifier_variants=dict(weighted=7,unweighted=3),
        limitation='unweighted duplicate aliases are intentional; matched per-slot comparisons separate variant-diversity advantage',
        independent_test=False,production_changed=False))
    print(comparison.loc[comparison.model.isin([v[0] for v in main])].to_string(index=False))
    print(pd.DataFrame(pairs).head(2).to_string(index=False));print(report)
    write_report(report)


def write_report(folder):
    def table(frame):
        def fmt(v):return f'{v:.8g}' if isinstance(v,(float,np.floating)) else str(v)
        return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
                         ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])
    comparison=pd.read_csv(folder/'comparison.csv');pairs=pd.read_csv(folder/'paired_weighting.csv');annual=pd.read_csv(folder/'yearly.csv')
    names=['A_expanded_only','B_unweighted_blend','C_weighted_blend','D_frozen_weighted_jointA','E_unweighted_jointA','original_reference']
    text='''# JointA matched unweighted-stock ablation

Frozen JointA未改，沒有再搜索新模型或threshold。Production champion、舊artifacts和reports不變。相同683天已被反覆研究，此對照是探索性研究，不是新的independent test。

'''+table(comparison.loc[comparison.model.isin(names),['model','score','accuracy','all_down_days','all_down_ratio','all_up_days','mean_up','up_precision','up_mean_return']])+'''

## Weighting本身的差異

'''+table(pairs)+'''

Weighted JointA比unweighted JointA多約0.00007145 score、少74個all-Down，但paired 95% CI跨0，未確認可靠增益。Unweighted相同架構本身也比Expanded EN有較高score及更少all-Down，說明不能將先前所有提升歸因return weighting。

Weighted LR abs／clip95的matched-slot點估計甚至略差；sqrt LR與部分tree weighting點估計較好，但所有slot的配對CI跨0。Architecture／stock calibration／inner selection與weighting應分開解讀。

## 年度穩定性

'''+table(annual.loc[annual.model.isin(names)])+'''

## 一致性與限制

相同資料、股票、features、dates、availability、preprocessing、model families、每slot兩個seed42 hyperparameter trials、calibration split、lambda grid及selector。唯一干預是把training sample weights改為1；不能讀outer labels挑規則。Weighted有7個slot，unweighted保持7個同family slot（實際只有3種不同model，其他是alias）；另列每slot對照，避免把variant-diversity優勢當作單一weighting的效果。

XGBoost cache讀回時恢復原float32 dtype，避免CSV roundtrip改變return calibration。Frozen C／D raw score與binary predictions完全重現，見parity.json。最初精度檢查失敗紀錄保留，沒有修改模型或放寬threshold。

目前建議CONTINUE_SHADOW_EVALUATION，不promotion。Prospective結果與本表完全分開，操作及預先記錄的criteria見docs/JOINTA_SHADOW.md。
'''
    with (folder/'REPORT.md').open('x') as f:f.write(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',required=True);p.add_argument('--run-id');p.add_argument('--report-only',action='store_true');a=p.parse_args()
    if Path(a.study).name!=a.study or a.study in ['.','..']:raise ValueError('Invalid study ID')
    if a.report_only:
        if not a.run_id or Path(a.run_id).name!=a.run_id:raise ValueError('Valid run ID required')
        write_report(ROOT/'reports/jointa_shadow'/a.study/'ablation'/a.run_id)
    else:run(ROOT/'artifacts/jointa_shadow'/a.study,a.run_id)
