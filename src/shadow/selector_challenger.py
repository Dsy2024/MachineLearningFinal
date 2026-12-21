"""Independent selector research. Frozen JointA and production are not imported here."""
import numpy as np

SLOTS = ['lr_abs', 'lr_clip95', 'lr_sqrt', 'lgb_abs', 'lgb_clip95', 'xgb_abs', 'xgb_clip95']
WEIGHTS = [0., .25, .5, .75, 1.]
EPSILONS = [0., .00005]
CONFIGS = {
    'jointA_strict': dict(calibration_fraction=.5, rule='strict'),
    'jointA_longer_decision': dict(calibration_fraction=1/3, rule='strict'),
    'jointA_multiblock': dict(calibration_fraction=1/3, rule='multiblock'),
    'jointA_score_first': dict(calibration_fraction=.5, rule='score_first', epsilon='inner_selected'),
    'jointA_stability': dict(calibration_fraction=.5, rule='stability', variability_penalty=.5),
    'jointA_soft_blend': dict(calibration_fraction=.5, rule='soft', lambdas=WEIGHTS),
}


def arrays(signal):
    x = np.asarray(signal, float).reshape(-1, 50)
    if not np.isfinite(x).all():
        raise ValueError('Expected finite predictions on complete 50-stock dates')
    return x


def daily(signal, returns):
    x, r = arrays(signal), arrays(returns)
    if x.shape != r.shape:
        raise ValueError('Signal/return alignment mismatch')
    return ((2 * (x > 0) - 1) * r).mean(axis=1)


def stats(signal, returns):
    x = arrays(signal)
    d = daily(x, returns)
    return dict(score=float(d.mean()), all_down=int(((x > 0).sum(axis=1) == 0).sum()),
                daily=d)


def calibration(probability, returns):
    # Restore float32 XGBoost arithmetic exactly as in the original recipe.
    p = np.asarray(probability, float).reshape(-1, 50)
    r = arrays(returns)
    if p.shape != r.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid calibration probability')
    pc, rc = p - p.mean(axis=1, keepdims=True), r - r.mean(axis=1, keepdims=True)
    variance = float(np.mean(pc * pc))
    return float(np.clip(np.mean(pc * rc) / variance, 0, .1)) if variance > 1e-16 else 0.


def blend(expanded, probability, slope, weight):
    e = arrays(expanded)
    p = np.asarray(probability, float).reshape(e.shape)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid inference probability')
    residual = slope * (p - p.mean(axis=1, keepdims=True))
    mean = e.mean(axis=1, keepdims=True)
    return mean + (1-weight) * (e-mean) + weight * residual


def apply(choice, original, expanded, probabilities):
    """Inference receives signals only, never realized outcomes."""
    original = arrays(original)
    if choice['fallback']:
        return original
    signal = blend(expanded, probabilities[choice['source']], choice['slope'], choice['weight'])
    return (1-choice['lambda']) * original + choice['lambda'] * signal


def choose_score(records, epsilon=0.):
    best = max(r['score'] for r in records)
    feasible = [r for r in records if r['score'] >= best-epsilon-1e-12]
    # Original first, fewer all-Down next, then highest score: deterministic.
    return min(feasible, key=lambda r: (r['all_down'], -r['score'], r['index']))


def select(original, expanded, probabilities, returns, config):
    """Only chronological INNER arrays are accepted; no outer interface exists."""
    original, expanded, r = arrays(original), arrays(expanded), arrays(returns)
    if len(r) < 18 or original.shape != r.shape or expanded.shape != r.shape:
        raise ValueError('Insufficient/misaligned chronological inner data')
    ncal = int(len(r) * config['calibration_fraction'])
    decision = slice(ncal, None)
    base = stats(original[decision], r[decision])
    records = []
    baseline = dict(index=0, source='original_refit', weight=0., slope=0.,
                    **{'lambda': 0.}, fallback=True, **base)
    records.append(baseline)
    for slot in SLOTS:
        p = np.asarray(probabilities[slot]).reshape(r.shape)
        slope = calibration(p[:ncal], r[:ncal])
        for weight in WEIGHTS:
            signal = blend(expanded[decision], p[decision], slope, weight)
            for lam in (config.get('lambdas', [1.])):
                if lam == 0:
                    continue  # The explicit baseline already represents full fallback.
                raw = (1-lam)*original[decision] + lam*signal
                records.append(dict(index=len(records), source=slot, weight=weight, slope=slope,
                    **{'lambda': lam}, fallback=False, **stats(raw, r[decision])))
    blocks = np.array_split(np.arange(len(r)-ncal), 3)
    for rec in records:
        delta = rec['daily'] - base['daily']
        rec['block_scores'] = [float(rec['daily'][b].mean()) for b in blocks]
        rec['block_deltas'] = [float(delta[b].mean()) for b in blocks]
        rec['daily_median'] = float(np.median(rec['daily']))
        rec['worst_daily'] = float(rec['daily'].min())
        rec['daily_std'] = float(rec['daily'].std())
        rec['stability_objective'] = float(delta.mean() - config.get('variability_penalty', .5)*np.std(rec['block_deltas']))
    rule = config['rule']
    epsilon, epsilon_trials = 0., []
    if rule in ['strict', 'multiblock']:
        feasible = [q for q in records[1:] if q['score'] > base['score']+1e-12 and q['all_down'] < base['all_down']]
        if rule == 'multiblock':
            feasible = [q for q in feasible if sum(v > 0 for v in q['block_deltas']) >= 2]
        chosen = choose_score(feasible) if feasible else baseline
    elif rule == 'stability':
        feasible = [q for q in records[1:] if q['score'] > base['score']+1e-12
                    and sum(v > 0 for v in q['block_deltas']) >= 2 and q['stability_objective'] > 0]
        chosen = max(feasible, key=lambda q: (q['stability_objective'], q['score'], -q['all_down'], -q['index'])) if feasible else baseline
    elif rule == 'score_first':
        # Select epsilon using earlier decision blocks, evaluate it only on the
        # last decision block, then apply the selected policy to all inner rows.
        early = np.concatenate(blocks[:2])
        for value in EPSILONS:
            earlier = [dict(q, score=float(q['daily'][early].mean()),
                all_down=int(((apply(q, original[decision][early], expanded[decision][early],
                    {k: np.asarray(v).reshape(r.shape)[decision][early] for k,v in probabilities.items()}) > 0).sum(axis=1) == 0).sum())) for q in records]
            winner = choose_score(earlier, value)
            epsilon_trials.append(dict(epsilon=value, score=float(winner['daily'][blocks[-1]].mean()),
                winner=winner['index']))
        epsilon = max(epsilon_trials, key=lambda q: (q['score'], -q['epsilon']))['epsilon']
        chosen = choose_score(records, epsilon)
    elif rule == 'soft':
        chosen = choose_score(records)
    else:
        raise ValueError('Unknown selector')
    selected = {k:v for k,v in chosen.items() if k != 'daily'}
    selected.update(epsilon=epsilon, epsilon_trials=epsilon_trials,
        calibration_days=ncal, decision_days=len(r)-ncal,
        original_validation_score=base['score'], original_all_down=base['all_down'],
        best_challenger_validation_score=max(q['score'] for q in records[1:]),
        best_challenger_all_down=max(records[1:], key=lambda q:q['score'])['all_down'],
        fallback_reason=('no candidate satisfies score/all-Down joint conditions' if rule == 'strict' else
            'no candidate satisfies multi-block joint conditions' if rule == 'multiblock' else
            'no positive stable paired advantage across blocks' if rule == 'stability' else
            'original selected by inner score/secondary all-Down objective') if chosen['fallback'] else 'candidate selected by inner validation',
        config=config)
    audit = [{k:v for k,v in q.items() if k != 'daily'} for q in records]
    return selected, audit
