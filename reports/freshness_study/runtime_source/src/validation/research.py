"""Predeclared ablations, training policies, diagnostics and explanations.

These are research outputs; no winner is silently used to change daily models.
"""
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.common import json_write, path, provenance
from src.features.pipeline import GROUPS, cached, columns
from src.models.registry import directions, fit, make_model, signal, training_rows
from src.monitoring.drift import drift_table
from src.validation.metrics import complete_dates, score_rows, summarize


def evaluate(name, model, data, features, ids, cfg):
    out = data[['date', 'stock_id', 'y', 'realized_return']].copy()
    values = signal(model, name, data, features)
    out['signal'], out['pred'] = values, directions(name, values)
    rows, daily = score_rows(out, ids)
    return summarize(rows, daily, cfg['bootstrap_samples'], cfg['seed']), out


def importance(model, name, train, test, features, ids, cfg, folder):
    base, _ = evaluate(name, model, test, features, ids, cfg)
    rng = np.random.default_rng(cfg['seed'])
    records = []
    # Permute one whole trading-date block at a time, preserving within-day
    # cross-sectional structure. Each feature gets the same seeded permutation.
    days = sorted(test.date.unique())
    permutation = dict(zip(days, rng.permutation(days)))
    grid = test.set_index(['date', 'stock_id'])
    for feature in features:
        disturbed = test.copy()
        idx = pd.MultiIndex.from_arrays([test.date.map(permutation), test.stock_id], names=['date', 'stock_id'])
        disturbed[feature] = grid[feature].reindex(idx).to_numpy()
        metrics, _ = evaluate(name, model, disturbed, features, ids, cfg)
        records.append(dict(feature=feature, score_drop=base['score']-metrics['score']))
    imp = pd.DataFrame(records).sort_values('score_drop', ascending=False)
    imp.to_csv(folder/'permutation_importance.csv', index=False)
    pre, est = model.named_steps['pre'], model.named_steps['model']
    names = pre.get_feature_names_out()
    native = getattr(est, 'feature_importances_', None)
    if native is None and hasattr(est, 'coef_'):
        native = np.abs(est.coef_).reshape(-1)
    if native is not None:
        pd.DataFrame({'feature': names, 'importance': native}).sort_values('importance', ascending=False).to_csv(folder/'native_importance.csv', index=False)
    # LightGBM native TreeSHAP includes the intercept in its last column.
    if name.startswith('lgb_'):
        transformed = pre.transform(test[features+['stock_id']].iloc[:500])
        contributions = est.booster_.predict(transformed, pred_contrib=True)
        pd.DataFrame({'feature': names, 'mean_abs_shap': np.abs(contributions[:, :-1]).mean(axis=0)}).sort_values('mean_abs_shap', ascending=False).to_csv(folder/'shap_importance.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 7))
    imp.head(20).iloc[::-1].plot.barh(x='feature', y='score_drop', ax=ax, legend=False)
    ax.set_title('Held-out score drop: trading-date block permutation')
    fig.tight_layout(); fig.savefig(folder/'feature_importance.png'); plt.close(fig)


def run(cfg):
    data, audit, info = cached(cfg)
    ids = info['Top50@Y']
    folder = path(cfg, 'reports')/'research'
    folder.mkdir(parents=True, exist_ok=True)
    records, prediction_records, policy_records, sensitivity = [], [], [], []
    with threadpool_limits(limits=cfg['n_jobs']):
        # Fixed Ridge recipe isolates feature contributions; all groups have
        # identical outer folds and no feature selection using outer outcomes.
        for i, fold in enumerate(cfg['folds']):
            cutoff = pd.Timestamp(fold['start'])
            days = complete_dates(data, ids, cutoff, pd.Timestamp(fold['end']))
            test = data.loc[data.date.isin(days) & data.stock_id.isin(ids)]
            train = training_rows(data, cutoff, cfg)
            for feature_set in GROUPS:
                features = columns(data, feature_set)
                started = time.perf_counter()
                model = fit(make_model('ridge', features, cfg, {'alpha': 100}), 'ridge', train, features)
                metrics, out = evaluate('ridge', model, test, features, ids, cfg)
                records.append(dict(fold=i, feature_set=feature_set, features=len(features),
                                    seconds=time.perf_counter()-started, **metrics))
                prediction_records.append(out.assign(fold=i, feature_set=feature_set))
                print(f'ablation fold={i} set={feature_set} score={metrics["score"]:.7f}', flush=True)
            features = columns(data, 'F')
            # Diagnostic model is predeclared LightGBM, not picked by outer score.
            diagnostic = fit(make_model('lgb_regressor', features, cfg,
                {'max_depth': 3, 'learning_rate': 0.05, 'reg_lambda': 10}), 'lgb_regressor', train, features)
            drift_table(train, test, features).to_csv(folder/f'fold_{i}_drift.csv', index=False)
            if i == len(cfg['folds'])-1:
                importance(diagnostic, 'lgb_regressor', train, test, features, ids, cfg, folder)
            # Sensitivity is descriptive; fixed grid does not alter deployment.
            for alpha in [1, 100, 10000]:
                model = fit(make_model('ridge', features, cfg, {'alpha': alpha}), 'ridge', train, features)
                metrics, _ = evaluate('ridge', model, test, features, ids, cfg)
                sensitivity.append(dict(fold=i, alpha=alpha, **metrics))
            # Compare exactly the same last 20 eligible dates for costly policies.
            # Ridge is fixed before evaluation; only retraining schedule changes.
            compare_days = days[-20:]
            for policy, rolling, frequency in [('fixed_rolling', 504, None), ('weekly_rolling', 504, 5),
                                                ('daily_rolling', 504, 1), ('daily_expanding', 0, 1)]:
                outs, current, last_fit = [], None, None
                started = time.perf_counter()
                for j, date in enumerate(compare_days):
                    if current is None or (frequency and j % frequency == 0):
                        # Fixed policy fits at fold start; others fit before the
                        # current prediction date, with explicit label delay.
                        last_fit = cutoff if frequency is None else date
                        tr = training_rows(data, last_fit, cfg, window=rolling)
                        current = fit(make_model('ridge', features, cfg, {'alpha': 100}), 'ridge', tr, features)
                    target = test.loc[test.date == date]
                    _, out = evaluate('ridge', current, target, features, ids, cfg)
                    outs.append(out.assign(fitted_before=last_fit))
                out = pd.concat(outs)
                rows, daily = score_rows(out, ids)
                metrics = summarize(rows, daily, cfg['bootstrap_samples'], cfg['seed'])
                policy_records.append(dict(fold=i, policy=policy, evaluation_days=len(compare_days),
                                           seconds=time.perf_counter()-started, **metrics))
                out.to_csv(folder/f'retraining_{i}_{policy}.csv', index=False)
    results = pd.DataFrame(records)
    results.to_csv(folder/'ablation_folds.csv', index=False)
    pd.concat(prediction_records).to_csv(folder/'ablation_predictions.csv', index=False)
    result = results.groupby('feature_set').agg(mean_score=('score', 'mean'), worst_fold=('score', 'min'),
                                               fold_std=('score', 'std'), seconds=('seconds', 'sum'))
    result['increment_vs_previous'] = result.mean_score.diff()
    result.to_csv(folder/'ablation_summary.csv')
    pd.DataFrame(sensitivity).to_csv(folder/'hyperparameter_sensitivity.csv', index=False)
    pd.DataFrame(policy_records).to_csv(folder/'retraining_policies.csv', index=False)
    json_write(folder/'manifest.json', dict(**provenance(cfg), dataset=audit['fingerprint'],
        ablation_model='Ridge alpha=100 fixed', diagnostics_model='LightGBM return, fixed',
        retraining_scope='Ridge fixed params; identical last 20 eligible days of each fold; weekly means every 5 observed trading sessions',
        external_data='Disabled: no verified reproducible external release-time source supplied',
        deployment='No changes from these outer research results are automatically deployed'))
    print(result.to_string())
