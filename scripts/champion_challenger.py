"""Isolated retrospective research; never writes a production pointer or submission.

Run: python scripts/champion_challenger.py run --experiment ID
Predict: ... predict --experiment ID [--candidate NAME] --output NEW.csv
"""
import argparse
import copy
import hashlib
import json
import sys
import time
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from src.common import ROOT, digest
from src.models.registry import make_model, training_rows
from src.validation.metrics import complete_dates, score_rows, summarize, bootstrap

EXPERIMENT_ROOT = ROOT / 'artifacts/champion_challenger'


def initialize(folder):
    """Snapshot champion evidence before creating any experimental output."""
    folder.mkdir(parents=True, exist_ok=False)
    protected = {str(p.relative_to(ROOT)): digest(p)
                 for base in ['artifacts', 'reports', 'submissions', 'configs']
                 for p in (ROOT/base).rglob('*') if p.is_file() and folder not in p.parents}
    for name in ['README.md', 'uv.lock', 'sample_submission.csv']:
        protected[name] = digest(ROOT/name)
    source = ROOT/'reports/diagnostics/2026-11-17/20261117T031845818283/original_evidence'
    champion = folder/'champion';champion.mkdir()
    for p in source.iterdir():
        shutil.copy2(p, champion/p.name)
    model = champion/'00_20261117T030517766789.joblib'
    sha = digest(model)
    if sha != '60a4dc44e17de06f737cc498044e67d333391906f10928c6f4f714113299355b':
        raise ValueError('Unexpected pinned champion bytes')
    write(folder/'protected.json', protected)
    write(folder/'registry.json', dict(experiment_id=folder.name, default='champion',
        production_pointer_changed=False, champion=dict(version='20261117T030517766789',
        file=str(model.relative_to(folder)), sha256=sha), challengers={},
        promotion='requires explicit user approval'))
    print(folder.name)


def write(path, value):
    """Exclusive creation: repeated experiment IDs and outputs cannot overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, default=str)


def experiment(value):
    if Path(value).name != value or value in ('.', '..'):
        raise ValueError('Experiment must be a single directory name')
    return EXPERIMENT_ROOT / value


def verify_guard(folder):
    before = json.loads((folder / 'protected.json').read_text())
    authorization = folder/'authorized_pointer_change.json'
    change = json.loads(authorization.read_text()) if authorization.exists() else None
    for name, sha in before.items():
        if digest(ROOT / name) != sha:
            if name == 'artifacts/models/current.json' and change and change['before_sha256'] == sha and change['after_sha256'] == digest(ROOT/name):
                from src.artifacts.paths import model_path
                model, pointer = model_path(ROOT/name)
                champion = json.loads((folder/'registry.json').read_text())['champion']
                if pointer['version'] == champion['version'] and digest(model) == champion['sha256']:
                    continue
            raise ValueError(f'Protected file changed: {name}')
    return len(before)


def load_champion(folder):
    reg = json.loads((folder / 'registry.json').read_text())
    ref = reg['champion']
    file = folder / ref['file']
    if digest(file) != ref['sha256']:
        raise ValueError('Champion hash mismatch')
    bundle = joblib.load(file)
    if bundle['version'] != ref['version']:
        raise ValueError('Champion version mismatch')
    return bundle


def aligned(frame, names):
    if frame.columns.duplicated().any() or len(names) != len(set(names)):
        raise ValueError('Duplicate feature columns')
    missing = set(names + ['stock_id']) - set(frame)
    if missing:
        raise ValueError(f'Missing features: {sorted(missing)}')
    out = frame[names + ['stock_id']]
    if np.isinf(out[names].to_numpy(float)).any():
        raise ValueError('Infinite feature value')
    return out


def saved_inputs(folder):
    return pd.read_csv(folder/'champion/03_features.csv', dtype={'stock_id': str}, parse_dates=['date'])


def reproduce(folder):
    bundle = load_champion(folder)
    inputs = saved_inputs(folder)
    raw = bundle['models']['elastic'].predict(aligned(inputs, bundle['features']))
    saved = pd.read_csv(folder/'champion/04_signals.csv', dtype={'stock_id': str})
    if inputs.stock_id.tolist() != saved.stock_id.tolist():
        raise ValueError('Saved input order mismatch')
    np.testing.assert_allclose(raw, saved.signal, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(raw > 0, saved.prediction)
    return dict(version=bundle['version'], raw_max_error=float(np.max(abs(raw-saved.signal))),
                rows=len(raw), up=int((raw>0).sum()), down=int((raw<=0).sum()))


def freeze_data(folder, bundle):
    """Reconstruct frozen baseline with current first_seen, never backdate imports.

    Only bytes listed in the saved 11/17 source manifest are eligible. Historical
    availability remains the original conservative delay ASSUMPTION, not proof.
    The missing original cache is explicitly recorded; OOF parity is checked later.
    """
    from src.data.versions import VersionStore, timestamp
    from src.data.versioned import load_versioned
    from src.features.pipeline import build, columns
    cfg = copy.deepcopy(bundle['config'])
    cfg['artifacts'] = str(folder/'reconstructed')
    cfg['_skip_scan'] = True
    cfg.pop('_snapshot_id', None)
    cfg.pop('_as_of', None)
    metadata = json.loads((folder/'champion/08_submission_2026-11-17.json').read_text())
    files = {}
    for base in ['data', 'fin_pred_data']:
        for p in (ROOT/base).rglob('*'):
            if p.is_file() and p.suffix in ['.csv', '.json']:
                files.setdefault(digest(p), p)
    store = VersionStore(cfg)
    sources = []; seen = set(); now = timestamp()
    try:
        for item in metadata['source_files']:
            # Submission templates are not training or feature sources. The
            # original daily template was later updated; use saved stock IDs.
            if Path(item['path']).name.startswith('sample_submission'):
                continue
            sha = item['sha256']
            if sha in seen:
                continue
            p = files.get(sha)
            if p is None:
                raise FileNotFoundError(f'Missing hash-pinned source {sha}: {item["path"]}')
            seen.add(sha)
            # register in saved order; mtime is merely an ordering key here.
            store.register(p.read_bytes(), str(p), now, len(seen), None)
            sources.append(dict(file=str(p.relative_to(ROOT)), sha256=sha))
    finally:
        store.db.close()
    stocks, glob, audit, info = load_versioned(cfg)
    frame = build(stocks, glob, cfg, '2026-11-16')
    names = columns(frame, 'F')
    if names != bundle['features']:
        raise ValueError('Reconstructed feature schema/order differs from champion')
    frame.to_pickle(folder/'research_panel.pkl')
    write(folder/'data_provenance.json', dict(sources=sources, snapshot=audit['snapshot_id'],
        rows=len(frame), features=len(names), historical_publication_verified=False,
        original_cache_available=False, reconstruction='hash-pinned raw bytes; conservative 2/3/4 calendar-day delays; actual current first_seen',
        maximum_evaluation_date='2026-11-16', inference='exact saved 11/17 inference features; no 11/17 outcomes'))
    return frame, cfg, info


def candidates(bundle):
    alpha = bundle['params']['elastic']['alpha']
    l1 = bundle['params']['elastic']['l1_ratio']
    out = {'original_trial0': ('elastic', dict(alpha=0.0001329291894316216, l1_ratio=0.9056428757689244))}
    for factor in [1, .5, .2, .1, .05]:
        for ratio in [l1, .2, .9]:
            key = f'elastic_x{factor:g}_l1_{ratio:.6f}'
            out[key] = ('elastic', dict(alpha=alpha*factor, l1_ratio=ratio))
    for a in [1., 31.489116479568608, 100., 1000., 6351.221010640702, 10000.]:
        out[f'ridge_{a:g}'] = ('ridge', dict(alpha=a))
    return out


def splits(frame, cutoff, cfg, ids):
    train = training_rows(frame, cutoff, cfg)
    days = sorted(train.date.unique())
    start = pd.Timestamp(days[-cfg['inner_days']])
    inner = training_rows(frame, start, cfg)
    eligible = complete_dates(train, ids, start, pd.Timestamp(cutoff)-pd.Timedelta(days=1))
    val = train.loc[train.date.isin(eligible)&train.stock_id.isin(ids)]
    assert inner.date.max() < val.date.min()
    assert inner.label_available_date.max() <= start
    assert val.label_available_date.max() <= pd.Timestamp(cutoff)
    assert train.date.max() < pd.Timestamp(cutoff)
    assert train.label_available_date.max() <= pd.Timestamp(cutoff)
    return train, inner, val, start


def prepared(train, test, names, cfg):
    start = time.perf_counter()
    pre = make_model('elastic', names, cfg)['pre']
    x = pre.fit_transform(aligned(train, names))
    z = pre.transform(aligned(test, names))
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError('Preprocessing generated nonfinite values')
    return pre, np.asfortranarray(x), z, time.perf_counter()-start


def fit_estimator(kind, params, x, y, cfg):
    from src.models.registry import estimator
    model = estimator(kind, cfg, params)
    start = time.perf_counter(); model.fit(x, y)
    elapsed = time.perf_counter()-start
    if getattr(model, 'n_iter_', None) is not None and getattr(model, 'max_iter', None) is not None and np.max(model.n_iter_) >= model.max_iter:
        raise ValueError('Candidate did not converge')
    return model, elapsed


def run(folder, reuse_data_from=None):
    if (folder/'RUN_STARTED.json').exists():
        raise FileExistsError('Experiment already started; use a new protected experiment ID')
    verify_guard(folder)
    bundle = load_champion(folder)
    write(folder/'champion_reproduction.json', reproduce(folder))
    grid = candidates(bundle)
    write(folder/'RUN_STARTED.json', dict(candidates=grid, seed=42,
        selection='same 60-day inner official score for all families; original uses original two trials',
        outer='original three annual folds; 504-day train; train-only preprocessing',
        interpretation='exploratory previously exposed historical folds; no independent final-test claim',
        promotion='never automatic', source_sha256=digest(Path(__file__)), lock_sha256=digest(ROOT/'uv.lock')))
    shutil.copy2(__file__, folder/'runtime_source.py')
    if reuse_data_from:
        source = experiment(reuse_data_from)
        # Reuse only an already frozen panel from the same pinned champion.
        old = load_champion(source)
        if old['version'] != bundle['version'] or old['features'] != bundle['features'] or old['config'] != bundle['config']:
            raise ValueError('Cached experiment contract differs')
        file = source/'research_panel.pkl'
        panel_sha = digest(file)
        shutil.copy2(file,folder/'research_panel.pkl')
        if digest(folder/'research_panel.pkl') != panel_sha:raise ValueError('Panel copy failed')
        provenance=json.loads((source/'data_provenance.json').read_text())
        provenance.update(reused_panel_from=source.name,reused_panel_sha256=panel_sha)
        write(folder/'data_provenance.json',provenance)
        data=pd.read_pickle(folder/'research_panel.pkl');cfg=copy.deepcopy(bundle['config'])
        info_source=next(x for x in provenance['sources'] if Path(x['file']).name=='info.json')
        if digest(ROOT/info_source['file'])!=info_source['sha256']:raise ValueError('Universe source changed')
        from src.data.versions import validate_info
        info=validate_info(json.loads((ROOT/info_source['file']).read_text()))
    else:
        data, cfg, info = freeze_data(folder, bundle)
    names = bundle['features']; ids = info['Top50@Y']
    report = ROOT/'reports/champion_challenger'/folder.name
    report.mkdir(parents=True, exist_ok=False)
    reference = pd.read_csv(ROOT/'reports/freshness_study/C/backtest/oof_predictions.csv',
                            dtype={'stock_id': str}, parse_dates=['date'])
    reference = reference.loc[reference.model.eq('elastic')].copy()
    # Require identical target rows and outcomes BEFORE any comparison.
    check = reference.merge(data[['date','stock_id','y','realized_return']], on=['date','stock_id'],
                            suffixes=('_ref','_new'), how='left', validate='one_to_one')
    np.testing.assert_allclose(check.realized_return_ref, check.realized_return_new, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(check.y_ref, check.y_new)
    original_names = ['original_trial0', 'elastic_x1_l1_0.588793']
    families = {'A_original': original_names,
                'B_weaker': [n for n in grid if n.startswith('elastic_')],
                'C_ridge': [n for n in grid if n.startswith('ridge_')]}
    outputs=[]; fits=[]; selections=[]; leakage=[]
    with threadpool_limits(limits=4):
        for fold, bounds in enumerate(cfg['folds']):
            cutoff = bounds['start']
            train, inner, val, start = splits(data, cutoff, cfg, ids)
            test = data.loc[data.date.isin(reference.loc[reference.fold.eq(fold), 'date'])&data.stock_id.isin(ids)]
            prei, xi, zi, prep_i = prepared(inner, val, names, cfg)
            pre, x, z, prep = prepared(train, test, names, cfg)
            inner_scores={}; fold_predictions={}
            leakage.append(dict(fold=fold, cutoff=cutoff, train_end=str(train.date.max()),
                max_train_label_available=str(train.label_available_date.max()), inner_cutoff=str(start),
                inner_train_end=str(inner.date.max()), inner_label_available=str(inner.label_available_date.max()),
                validation_start=str(val.date.min()), validation_end=str(val.date.max()),
                validation_label_available=str(val.label_available_date.max()), test_start=str(test.date.min()),
                test_end=str(test.date.max()), train_rows=len(train), inner_train_rows=len(inner),
                transformed_features=x.shape[1], preprocessing_fit='training rows only'))
            for name, (kind, params) in grid.items():
                mi, ti = fit_estimator(kind, params, xi, inner.realized_return.to_numpy(), cfg)
                vi = val[['date','stock_id','y','realized_return']].copy()
                vi['pred'] = (mi.predict(zi)>0).astype(int)
                inner_scores[name] = float(score_rows(vi, ids)[1].score.mean())
                model, elapsed = fit_estimator(kind, params, x, train.realized_return.to_numpy(), cfg)
                t = time.perf_counter(); raw = model.predict(z); inference = time.perf_counter()-t
                out = test[['date','stock_id','y','realized_return']].copy()
                out['signal']=raw; out['pred']=(raw>0).astype(int); out['model']=name;out['fold']=fold
                fold_predictions[name]=out; outputs.append(out)
                fits.append(dict(model=name,fold=fold,kind=kind,params=params,inner_score=inner_scores[name],
                    nonzero=int(np.count_nonzero(model.coef_)), intercept=float(model.intercept_),
                    target_mean=float(train.realized_return.mean()), training_seconds=elapsed,
                    inner_training_seconds=ti, preprocessing_seconds=prep, inner_preprocessing_seconds=prep_i,
                    inference_seconds=inference, n_iter=getattr(model,'n_iter_',None)))
                checkpoint = folder/'checkpoints'/f'fold{fold}_{name}.pkl'
                checkpoint.parent.mkdir(exist_ok=True)
                with checkpoint.open('xb') as f:
                    joblib.dump(dict(prediction=out,fit=fits[-1]),f)
                print(f'fold {fold}: {name} inner={inner_scores[name]:.8f} nz={np.count_nonzero(model.coef_)}',flush=True)
            for family, members in families.items():
                winner = max(members, key=inner_scores.get)
                out = fold_predictions[winner].copy();out['model']=family; outputs.append(out)
                selections.append(dict(fold=fold,family=family,winner=winner,inner_score=inner_scores[winner]))
            del xi, zi, x, z
        # Only after all historical selections, train final versions for saved-day diagnostics.
        train, inner, val, start = splits(data, '2026-11-17', cfg, ids)
        latest = saved_inputs(folder)
        prei, xi, zi, _ = prepared(inner, val, names, cfg)
        pre, x, z, prep = prepared(train, latest, names, cfg)
        final_scores={}; model_registry={}; debug=[]; final_fits=[]
        for name,(kind,params) in grid.items():
            mi, _ = fit_estimator(kind,params,xi,inner.realized_return.to_numpy(),cfg)
            v=val[['date','stock_id','y','realized_return']].copy();v['pred']=(mi.predict(zi)>0).astype(int)
            final_scores[name]=float(score_rows(v,ids)[1].score.mean())
            model, seconds=fit_estimator(kind,params,x,train.realized_return.to_numpy(),cfg)
            from sklearn.pipeline import Pipeline
            pipe=Pipeline([('pre',pre),('model',model)])
            dest=folder/'challengers'/f'{name}.joblib';dest.parent.mkdir(exist_ok=True)
            with dest.open('xb') as f:joblib.dump(dict(pipeline=pipe,features=names,version=folder.name+'_'+name,params=params),f)
            model_registry[name]=dict(file=str(dest.relative_to(folder)),sha256=digest(dest))
            raw=model.predict(z)
            rows=latest[['date','stock_id']].copy();rows['model']=name;rows['model_type']=kind
            rows['raw_prediction']=raw;rows['threshold']=0.;rows['final_prediction']=(raw>0).astype(int)
            rows['probability']=np.nan;rows['has_nan']=latest[names].isna().any(axis=1)
            rows['has_inf']=np.isinf(latest[names].to_numpy(float)).any(axis=1)
            for col in ['price__momentum_5','price__volatility_40','technical__SMA_latest_valid',
                        'global__^GSPC__ret_1','interaction__vix_momentum']:
                rows[col]=latest[col].to_numpy()
            for col in latest:
                if col.endswith('__source_date') or col.endswith('__age_days'):
                    rows[col]=latest[col].to_numpy()
            debug.append(rows)
            final_fits.append(dict(model=name, nonzero=int(np.count_nonzero(model.coef_)),
                intercept=float(model.intercept_),target_mean=float(train.realized_return.mean()),
                up=int((raw>0).sum()),signal_mean=float(raw.mean()),signal_std=float(raw.std()),
                training_seconds=seconds,inner_score=final_scores[name]))
        final_choices={family:max(members,key=final_scores.get) for family,members in families.items()}
    pred=pd.concat(outputs,ignore_index=True)
    actual=pred.loc[pred.model.eq('A_original')].sort_values(['date','stock_id'])
    ref=reference.sort_values(['date','stock_id'])
    np.testing.assert_array_equal(actual[['date','stock_id']].to_numpy(),ref[['date','stock_id']].to_numpy())
    parity=dict(max_raw_error=float(np.max(abs(actual.signal.to_numpy()-ref.signal.to_numpy()))),
                direction_mismatches=int(np.sum(actual.pred.to_numpy()!=ref.pred.to_numpy())))
    # Saved champion-recipe OOF remains the primary reference, even if reconstruction differs.
    r=reference.copy();r['model']='champion_saved_OOF';pred=pd.concat([pred,r],ignore_index=True)
    summaries=[];dailies=[];years=[]
    for name,part in pred.groupby('model'):
        rows,daily=score_rows(part,ids)
        daily['up_ratio']=part.groupby('date').pred.mean()
        daily['signal_std']=part.groupby('date').signal.std()
        stats=summarize(rows,daily,2000,42)
        stats.update(model=name,all_down_days=int(daily.up_ratio.eq(0).sum()),
            all_up_days=int(daily.up_ratio.eq(1).sum()),all_down_ratio=float(daily.up_ratio.eq(0).mean()),
            all_up_ratio=float(daily.up_ratio.eq(1).mean()),up_ratio=float(daily.up_ratio.mean()),
            signal_mean=float(part.signal.mean()),signal_std=float(part.signal.std()),
            within_day_signal_std=float(daily.signal_std.mean()))
        summaries.append(stats);dailies.append(daily.reset_index().assign(model=name))
        for year, group in rows.groupby(rows.date.dt.year):
            years.append(dict(model=name,year=int(year),score=float(group.contribution.mean()),accuracy=float(group.correct.mean())))
    daily=pd.concat(dailies,ignore_index=True)
    pivot=daily.pivot(index='date',columns='model',values='score');assert not pivot.isna().any().any()
    for stats in summaries:
        diff=pivot[stats['model']]-pivot.champion_saved_OOF
        stats['paired_delta']=float(diff.mean())
        stats['paired_ci_low'],stats['paired_ci_high']=bootstrap(diff,2000,42,block=10)
    pred.to_csv(report/'oof_predictions.csv',index=False)
    daily.to_csv(report/'daily_scores.csv',index=False)
    pd.DataFrame(summaries).to_csv(report/'comparison.csv',index=False)
    pd.DataFrame(fits).to_csv(report/'fits.csv',index=False)
    pd.DataFrame(years).to_csv(report/'yearly.csv',index=False)
    pd.concat(debug,ignore_index=True).to_csv(report/'prediction_2026-11-17.csv',index=False)
    pd.DataFrame(final_fits).to_csv(report/'final_models.csv',index=False)
    write(report/'selection.json',dict(historical=selections,final_diagnostic=final_choices))
    write(report/'leakage_audit.json',leakage)
    write(report/'reference_parity.json',parity)
    write(folder/'challengers.json',dict(candidates=model_registry,selected=final_choices,default='champion'))
    write(report/'verification.json',dict(protected_files=verify_guard(folder),champion_reproduction=reproduce(folder),
        original_recipe_parity=parity,promotion=False,default='champion',
        recommendation='retain champion; retrospective evidence requires review and prospective confirmation'))
    print(pd.DataFrame(summaries)[['model','score','accuracy','all_down_days','paired_delta','paired_ci_low','paired_ci_high']].to_string(index=False))


def predict(folder, candidate, output):
    """Explicit saved-snapshot inference only. Default champion; no promotion API."""
    output=Path(output).resolve()
    if not output.is_relative_to(folder.resolve()):
        raise ValueError('Research outputs must stay inside this experiment directory')
    frame=saved_inputs(folder)
    if candidate == 'champion':
        bundle=load_champion(folder);pipe=bundle['models']['elastic'];names=bundle['features']
    else:
        manifest=json.loads((folder/'challengers.json').read_text())
        candidate=manifest['selected'].get(candidate,candidate)
        registry=manifest['candidates']
        item=registry[candidate];file=folder/item['file']
        if digest(file)!=item['sha256']:raise ValueError('Challenger hash mismatch')
        bundle=joblib.load(file);pipe=bundle['pipeline'];names=bundle['features']
    raw=pipe.predict(aligned(frame,names))
    result=frame[['date','stock_id']].copy();result['raw_prediction']=raw;result['threshold']=0
    result['final_prediction']=(raw>0).astype(int);result['model']=candidate
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:result.to_csv(f,index=False)
    verify_guard(folder)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['init','run','predict','verify'])
    parser.add_argument('--experiment',required=True)
    parser.add_argument('--candidate',default='champion')
    parser.add_argument('--output')
    parser.add_argument('--reuse-data-from',help='Copy an existing frozen panel with identical champion/config; new fits still run')
    args=parser.parse_args();folder=experiment(args.experiment)
    if args.action=='init':initialize(folder)
    elif args.action=='run':run(folder,args.reuse_data_from)
    elif args.action=='predict':
        if not args.output:parser.error('--output required')
        print(predict(folder,args.candidate,args.output).to_string(index=False))
    else:print(dict(protected_files=verify_guard(folder),reproduction=reproduce(folder)))
