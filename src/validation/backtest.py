"""Nested chronological model selection; outer folds never set parameters."""
import json
import time
import hashlib

import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from src.common import digest, json_write, path, provenance
from src.features.pipeline import cached, columns
from src.models.registry import WEIGHTED_CLASSIFIERS, CLASSIFIERS, directions, fit, make_model, parameters, signal, training_rows
from src.validation.metrics import complete_dates, score_rows, summarize

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune(name, data, cutoff, features, cfg, ids):
    cutoff = pd.Timestamp(cutoff)
    train = training_rows(data, cutoff, cfg)
    days = sorted(train.date.unique())
    if len(days) < cfg['inner_days']+100:
        raise ValueError('Need at least 100 training dates plus inner validation dates')
    inner_cutoff = pd.Timestamp(days[-cfg['inner_days']])
    inner = training_rows(data, inner_cutoff, cfg)
    eligible = complete_dates(train, ids, inner_cutoff, cutoff-pd.Timedelta(days=1))
    val = train.loc[train.date.isin(eligible) & train.stock_id.isin(ids)]
    if val.empty:
        raise ValueError('No complete Top50 dates in inner validation')
    records, outputs = [], {}

    def objective(trial):
        params = parameters(name, trial)
        model = fit(make_model(name, features, cfg, params), name, inner, features)
        values = signal(model, name, val, features)
        out = val[['date', 'stock_id', 'y', 'realized_return']].copy()
        out['signal'], out['pred'] = values, directions(name, values)
        _, daily = score_rows(out, ids)
        value = float(daily.score.mean())
        records.append(dict(trial=trial.number, params=params, score=value))
        outputs[trial.number] = out
        return value
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=cfg['seed']))
    study.optimize(objective, n_trials=cfg['trials'])
    params = study.best_params
    out = outputs[study.best_trial.number]
    return params, study.best_value, out, dict(
        inner_train_end=inner.date.max(), inner_label_cutoff=inner.label_available_date.max(),
        validation_start=val.date.min(), validation_end=val.date.max(), trials=records)


def ensemble_inner(inner_outputs, ids):
    """Calibrate each member to expected return using a separate earlier segment.

    Earliest half estimates magnitude of wins/losses (classifiers) or return
    scale (regressors); last half selects single model vs equal-return average.
    No outer validation labels enter calibration or selection.
    """
    first = next(iter(inner_outputs.values()))
    dates = sorted(first.date.unique())
    cut = dates[len(dates)//2]
    keys = ['date', 'stock_id']
    aligned, calibrations = None, {}
    for name, out in inner_outputs.items():
        a = out.loc[out.date < cut]
        if name in CLASSIFIERS:
            up = float(a.loc[a.y == 1, 'realized_return'].mean())
            down = float(a.loc[a.y == 0, 'realized_return'].mean())
            # Magnitude-weighted probability already measures expected direction
            # under magnitude weighting; center it before assigning return units.
            if name in WEIGHTED_CLASSIFIERS:
                scale = float(a.realized_return.abs().mean())
                offset, slope = -scale, 2*scale
            else:
                offset, slope = down, up-down
        else:
            offset, slope = 0.0, 1.0
        calibrations[name] = dict(offset=offset, slope=slope)
        b = out.loc[out.date >= cut, keys+['y', 'realized_return', 'signal']].copy()
        b[name] = offset+slope*b.signal
        b = b.drop(columns='signal')
        aligned = b if aligned is None else aligned.merge(b[keys+[name]], on=keys, validate='one_to_one')
    names = list(inner_outputs)
    blend = aligned[names].mean(axis=1)
    # Compare decisions using native single-model thresholds, not the calibrated
    # classifier's expected-return threshold, to keep the selected recipe exact.
    choices = {}
    for name in names:
        out = inner_outputs[name]
        selected = out.loc[out.date >= cut].copy()
        _, daily = score_rows(selected, ids)
        choices[name] = float(daily.score.mean())
    e = aligned[keys+['y', 'realized_return']].copy()
    e['signal'], e['pred'] = blend, (blend > 0).astype(int)
    _, d = score_rows(e, ids)
    choices['ensemble'] = float(d.score.mean())
    single_outputs = {n: x.loc[x.date >= cut].copy() for n, x in inner_outputs.items()}
    for name, pred in [('always_down', 0), ('always_up', 1)]:
        b = e.copy()
        b['pred'] = pred
        b['signal'] = float(pred)
        single_outputs[name] = b
        _, bd = score_rows(b, ids)
        choices[name] = float(bd.score.mean())
    winner = max(single_outputs, key=choices.get)
    # Blend must improve on the selected single recipe in BOTH chronological
    # halves of the selection segment. A one-segment aggregate win is insufficient.
    _, single_daily = score_rows(single_outputs[winner], ids)
    dates = sorted(d.index)
    boundary = dates[len(dates)//2]
    improvement = d.score-single_daily.score
    stable = bool((improvement.loc[improvement.index < boundary].mean() > 0)
                  and (improvement.loc[improvement.index >= boundary].mean() > 0))
    if stable and choices['ensemble'] > choices[winner]:
        winner = 'ensemble'
    choices['ensemble_eligible'] = stable
    return winner, calibrations, choices


def evaluate_predictions(output, info, cfg, folder):
    folder.mkdir(parents=True, exist_ok=True)
    output.to_csv(folder/'oof_predictions.csv', index=False)
    summaries, daily_frames = [], []
    for name, x in output.groupby('model'):
        rows, daily = score_rows(x, info['Top50@Y'])
        s = summarize(rows, daily, cfg['bootstrap_samples'], cfg['seed'], name in CLASSIFIERS)
        summaries.append(dict(model=name, **s))
        d = daily.reset_index()
        d['model'] = name
        daily_frames.append(d)
    summary = pd.DataFrame(summaries).sort_values('score', ascending=False)
    daily = pd.concat(daily_frames)
    summary.to_csv(folder/'model_comparison.csv', index=False)
    daily.to_csv(folder/'daily_scores.csv', index=False)
    monthly = daily.assign(month=daily.date.dt.to_period('M').astype(str)).groupby(['model', 'month']).score.agg(['mean', 'sum', 'std', 'count'])
    monthly.to_csv(folder/'monthly_scores.csv')
    output['contribution'] = (2*output.pred-1)*output.realized_return
    output.groupby(['model', 'stock_id']).contribution.agg(['mean', 'std', 'count']).to_csv(folder/'stock_scores.csv')
    # Regime is ex-ante lagged Top100 return, not realized test-day regime.
    if 'regime' in output:
        output.groupby(['model', 'regime']).contribution.agg(['mean', 'std', 'count']).to_csv(folder/'regime_scores.csv')
    baseline = daily.loc[daily.model == 'always_down', ['date', 'score']].rename(columns={'score': 'baseline'})
    from src.validation.metrics import bootstrap
    differences = []
    for name, d in daily.groupby('model'):
        paired = d.merge(baseline, on='date')
        low, high = bootstrap(paired.score-paired.baseline, cfg['bootstrap_samples'], cfg['seed'])
        differences.append(dict(model=name, excess_score=float((paired.score-paired.baseline).mean()), ci_low=low, ci_high=high))
    pd.DataFrame(differences).to_csv(folder/'paired_excess_ci.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in ['daily_score', 'score', 'cumulative_score']:
        fig, ax = plt.subplots(figsize=(12, 5))
        for name, d in daily.groupby('model'):
            ax.plot(d.date, d.score if metric == 'daily_score' else (d.score.rolling(20).mean() if metric == 'score' else d[metric]), label=name, linewidth=1)
        ax.set(title='20-day mean daily score' if metric == 'score' else ('Daily official score' if metric == 'daily_score' else 'Cumulative official score'), ylabel=metric)
        ax.legend(fontsize=6, ncol=3)
        fig.tight_layout(); fig.savefig(folder/f'{metric}.png'); plt.close(fig)
    return summary


def run(cfg):
    data, audit, info = cached(cfg)
    features = columns(data, cfg['feature_set'])
    folder = path(cfg, 'reports')/'backtest'
    folder.mkdir(parents=True, exist_ok=True)
    all_outputs, fold_results, selections, search = [], [], [], []
    import inspect
    implementation_hash = hashlib.sha256(inspect.getsource(tune).encode()).hexdigest()+digest(__import__('src.models.registry', fromlist=['']).__file__)
    with threadpool_limits(limits=cfg['n_jobs']):
        for i, fold in enumerate(cfg['folds']):
            cutoff = pd.Timestamp(fold['start'])
            dates = complete_dates(data, info['Top50@Y'], cutoff, pd.Timestamp(fold['end']))
            test = data.loc[data.date.isin(dates) & data.stock_id.isin(info['Top50@Y'])].copy()
            if test.empty:
                raise ValueError(f'Empty fold {fold}')
            train = training_rows(data, cutoff, cfg)
            inner_outputs, models, tuned = {}, {}, {}
            fold_out = {}
            for name in cfg['models']:
                spec = dict(dataset=audit['cache_key'], features=features, name=name, fold=fold,
                            training_days=cfg['training_days'], inner_days=cfg['inner_days'], trials=cfg['trials'],
                            seed=cfg['seed'], jobs=cfg['n_jobs'], code=implementation_hash)
                key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
                checkpoint = path(cfg, 'artifacts')/'backtest_cache'/f'{key}.pkl'
                if checkpoint.exists():
                    params, inner_score, inner_out, detail, out, result = pd.read_pickle(checkpoint)
                    model = None
                    elapsed = result['seconds']
                else:
                    started = time.perf_counter()
                    params, inner_score, inner_out, detail = tune(name, data, cutoff, features, cfg, info['Top50@Y'])
                    model = fit(make_model(name, features, cfg, params), name, train, features)
                    values = signal(model, name, test, features)
                    out = test[['date', 'stock_id', 'y', 'realized_return']].copy()
                    out['signal'], out['pred'] = values, directions(name, values)
                    out['regime'] = np.where(test['cross__market_mean'] >= 0, 'prior_up', 'prior_down')
                    out['model'], out['fold'] = name, i
                    rows, daily = score_rows(out, info['Top50@Y'])
                    elapsed = time.perf_counter()-started
                    result = dict(model=name, fold=i, train_start=train.date.min(), train_end=train.date.max(),
                                  train_label_cutoff=train.label_available_date.max(),
                                  validation_start=test.date.min(), validation_end=test.date.max(),
                                  inner_score=inner_score, seconds=elapsed, params=json.dumps(params),
                                  **summarize(rows, daily, cfg['bootstrap_samples'], cfg['seed'], name in CLASSIFIERS))
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    pd.to_pickle((params, inner_score, inner_out, detail, out, result), checkpoint)
                fold_results.append(result)
                search.append(dict(model=name, fold=i, **detail))
                inner_outputs[name], models[name], tuned[name], fold_out[name] = inner_out, model, params, out
                print(f'fold={i} {name} inner={inner_score:.7f} outer={result["score"]:.7f} {elapsed:.1f}s', flush=True)
                # Persist work after each family in case a later native library fails.
                pd.DataFrame(fold_results).to_csv(folder/'fold_results.csv', index=False)
                json_write(folder/'search_trials.json', search)
            choice, calibration, selection_scores = ensemble_inner(inner_outputs, info['Top50@Y'])
            selections.append(dict(fold=i, choice=choice, calibration=calibration, selection_scores=selection_scores))
            ensemble = next(iter(fold_out.values())).copy()
            ensemble['signal'] = np.mean([calibration[n]['offset']+calibration[n]['slope']*fold_out[n].signal.to_numpy() for n in models], axis=0)
            ensemble['pred'], ensemble['model'] = (ensemble.signal > 0).astype(int), 'ensemble'
            if choice in ['always_down', 'always_up']:
                selected = ensemble.copy()
                selected['pred'] = int(choice == 'always_up')
                selected['signal'] = float(choice == 'always_up')
            else:
                selected = ensemble.copy() if choice == 'ensemble' else fold_out[choice].copy()
            selected['model'] = 'inner_selected'
            outs = list(fold_out.values()) + [ensemble, selected]
            for name, pred in [('always_down', 0), ('always_up', 1)]:
                out = ensemble.copy()
                out['model'], out['signal'], out['pred'] = name, float(pred), pred
                outs.append(out)
            all_outputs.extend(outs)
            json_write(folder/'inner_selection.json', selections)
            # Save true inner out-of-time predictions, independently of outer OOF.
            pd.concat([x.assign(model=n, fold=i) for n, x in inner_outputs.items()]).to_csv(folder/f'inner_predictions_{i}.csv', index=False)
    output = pd.concat(all_outputs, ignore_index=True)
    summary = evaluate_predictions(output, info, cfg, folder)
    json_write(folder/'manifest.json', dict(**provenance(cfg), features=features,
        dataset_fingerprint=audit['fingerprint'], feature_cache_key=audit['cache_key'], warnings=audit['warnings'],
        interpretation='Retrospective research. Previously explored data; no untouched final test. Outer aggregate winners are descriptive and never deployed automatically.'))
    (folder/'REPORT.md').write_text(
        '# Conservative walk-forward research\n\n'
        'All 3 outer folds and 50 target stocks are included. Models train on Top100, using only labels passing availability cutoff. '
        'Hyperparameters use an earlier 60-day inner split. Daily/cumulative scores follow the official linear return objective. '
        'The inner_selected policy chooses the deployable recipe using only inner data. Outer leaderboard winners are descriptive.\n\n'
        + summary.to_string(index=False) + '\n\n'
        '95% confidence intervals use moving blocks of 5 trading dates. Paired excess CIs compare always-down on identical dates. '
        'Historical publication times and adjusted-price vintages are absent; delays are assumptions, not proof of historical availability. '
        'Earlier work inspected these periods, so this report cannot establish independent future superiority. '
        'A positive average alone does not prove a stable edge. External data is disabled.\n')
    print(summary.to_string(index=False), flush=True)
    return summary
