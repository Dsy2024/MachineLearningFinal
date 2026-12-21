"""Recompute a frozen JointA replay, without writing production or shadow ledgers."""
import argparse
import copy
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import joblib
import numpy as np
import pandas as pd

import replay_jointa_dates as replay
from src.common import digest
from src.shadow import jointa

_spec = importlib.util.spec_from_file_location('frozen_replay_workflow',
    replay.STUDY / 'frozen_code/src/shadow/workflow.py')
workflow = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(workflow)


def verify_replay_contract():
    """Use the sealed workflow snapshot; verify every other runtime dependency."""
    recipe = json.loads((replay.STUDY / 'recipe.json').read_text())
    seal = json.loads((replay.STUDY / 'seal.json').read_text())
    if workflow.canonical(recipe) != seal['config_hash']:
        raise ValueError('Frozen recipe changed')
    for name, sha in recipe['code_contract'].items():
        file = (replay.STUDY / 'frozen_code' / name
                if name == 'src/shadow/workflow.py' else ROOT / name)
        if digest(file) != sha:
            raise ValueError('Replay runtime differs from frozen contract: ' + name)
    for file, key in [('artifacts/models/current.json', 'production_pointer_sha256'),
                      ('configs/default.json', 'production_config_sha256')]:
        if digest(ROOT / file) != recipe[key]:
            raise ValueError('Production comparator changed')
    if digest(replay.STUDY / 'champion/model.joblib') != recipe['champion_sha256']:
        raise ValueError('Frozen champion changed')
    for name, version in recipe['packages'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError('Runtime package changed: ' + name)
    return recipe, seal


def compare(prediction, submitted, date):
    if submitted.columns.tolist() != ['id', date]:
        raise ValueError('Submission header/date mismatch')
    if submitted.id.duplicated().any() or set(submitted.id) != set(prediction.stock_id):
        raise ValueError('Submission stock universe mismatch')
    values = pd.to_numeric(submitted[date], errors='raise')
    if not values.isin([0, 1]).all():
        raise ValueError('Submission predictions must be binary')
    submitted = submitted.assign(submitted_prediction=values.astype(int))
    result = prediction.merge(submitted[['id', 'submitted_prediction']],
                              left_on='stock_id', right_on='id', validate='one_to_one')
    result['matches'] = result.prediction.eq(result.submitted_prediction)
    return result.drop(columns='id')


def run(date, submission, output, saved_bundle=None, raw_cache=None):
    recipe, seal = verify_replay_contract()
    output.mkdir(parents=True, exist_ok=False)
    protected = {str(p.relative_to(ROOT)): digest(p)
                 for base in ['artifacts', 'reports', 'submissions', 'configs', 'src']
                 for p in (ROOT / base).rglob('*')
                 if p.is_file() and output not in p.parents and '__pycache__' not in p.parts}
    workflow.write(output / 'protected.json', protected)
    panel = pd.read_pickle(replay.PANEL)
    reference = json.loads((ROOT / 'artifacts/return_weighted/20261118T081447049429Z/data_reference.json').read_text())
    if digest(replay.PANEL) != reference['sha256']:
        raise ValueError('Frozen training panel changed')
    names, ids = recipe['feature_schema'], recipe['stock_ids']
    cfg = copy.deepcopy(recipe['base_config'])
    cfg['artifacts'] = str(output / 'raw')
    for key in ['_snapshot_id', '_skip_scan', '_as_of']:
        cfg.pop(key, None)
    from src.data.versioned import load_versioned
    print('Scanning latest local data into isolated store', flush=True)
    if raw_cache:
        stocks, glob, audit = pd.read_pickle(raw_cache)
        info = {'Top50@Y': ids}
        workflow.write(output / 'reused_raw_cache.json', dict(file=str(raw_cache), sha256=digest(raw_cache)))
    else:
        stocks, glob, audit, info = load_versioned(cfg)
    workflow.write(output / 'data_audit.json', audit)
    if set(info['Top50@Y']) != set(ids):
        raise ValueError('Top50 universe changed')
    # Frozen protocol uses four calendar days of label availability. Confirm the
    # frozen panel includes every potentially eligible trading date in latest raw.
    eligible = pd.concat([x.loc[(x.date < pd.Timestamp(date)) &
        (x.date + pd.Timedelta(days=cfg['availability']['label_days']) <= pd.Timestamp(date)) &
        x.realized_return.notna(), ['date']] for x in stocks.values()])
    if eligible.date.max() > panel.date.max():
        raise ValueError('Frozen training panel omits newly eligible dates; rebuild training first')
    parts = jointa.w.cc.splits(panel, date, cfg, ids)[:3]
    fingerprints = [replay.fingerprint(f, names) for f in parts]
    # Reuse only when complete train/inner/validation rows are identical.
    previous_date = '2026-11-18'
    previous = ROOT / 'artifacts/jointa_replay/20261118_replay_1116_1118_aligned_v2' / previous_date / 'bundle.joblib'
    old_parts = jointa.w.cc.splits(panel, previous_date, cfg, ids)[:3]
    if saved_bundle:
        model_meta = json.loads(saved_bundle.with_name('metadata.json').read_text())
        model_study = saved_bundle.parents[3]
        model_recipe = json.loads((model_study / 'recipe.json').read_text())
        model_seal = json.loads((model_study / 'seal.json').read_text())
        if workflow.canonical(model_recipe) != model_seal['config_hash']:
            raise ValueError('Saved model recipe seal mismatch')
        if digest(saved_bundle) != model_meta['bundle_sha256']:
            raise ValueError('Saved model hash mismatch')
        bundle = joblib.load(saved_bundle)
        if bundle['recipe_hash'] != model_seal['config_hash'] or bundle['trained_for'] != date:
            raise ValueError('Saved model date/recipe mismatch')
        if bundle['features'] != names:
            raise ValueError('Saved model feature schema differs')
        if pd.Timestamp(bundle['max_training_label_available']) > pd.Timestamp(date):
            raise ValueError('Saved model uses unavailable labels')
        reused = dict(file=str(saved_bundle.relative_to(ROOT)), sha256=digest(saved_bundle))
        recipe, seal = model_recipe, model_seal
        print('Using saved session model', bundle['version'], flush=True)
    elif fingerprints == [replay.fingerprint(f, names) for f in old_parts]:
        print('Eligible training/inner rows identical to verified 11/18 fit; reusing estimators', flush=True)
        old_meta = json.loads((previous.parent / 'metadata.json').read_text())
        if old_meta['recipe_hash'] != seal['config_hash']:
            raise ValueError('Reused recipe mismatch')
        bundle = joblib.load(previous)
        if pd.Timestamp(bundle['max_training_label_available']) != parts[0].label_available_date.max():
            raise ValueError('Reused label cutoff mismatch')
        bundle = copy.copy(bundle)
        bundle['training_cutoff'] = str(pd.Timestamp(date))
        reused = dict(file=str(previous.relative_to(ROOT)), sha256=digest(previous))
    else:
        print('Fitting frozen recipe at requested cutoff', flush=True)
        cfg['_top50'] = ids
        bundle = jointa.fit(panel, date, cfg, names)
        reused = None
    bundle.update(version='jointa_replay_' + output.name, replay_only=True,
                  valid_prospective=False, recipe_hash=seal['config_hash'])
    with (output / 'bundle.joblib').open('xb') as f:
        joblib.dump(bundle, f)
    xs, xg = replay.before_date(stocks, glob, date)
    local = copy.deepcopy(cfg)
    local.update(_observed_replay=True, _build_recent_only=True)
    from src.features.pipeline import build, columns
    print('Building latest strictly prior-date inference features', flush=True)
    matrix = build(xs, xg, local, date)
    if set(names) - set(matrix):
        raise ValueError('Missing frozen feature columns')
    target = matrix.loc[matrix.date.eq(pd.Timestamp(date))].set_index('stock_id').loc[ids].reset_index()
    workflow.check_ids(target, ids, binary=None)
    if np.isinf(target[names].to_numpy(float)).any():
        raise ValueError('Infinite feature value')
    source_cols = [c for c in target if c.endswith('__source_date')]
    for col in source_cols:
        if pd.to_datetime(target[col]).dropna().ge(pd.Timestamp(date)).any():
            raise ValueError('Target-day or future source date')
    raw, components = jointa.predict(bundle, target)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite raw prediction')
    prediction = pd.DataFrame(dict(stock_id=ids, raw_prediction=raw, threshold=0., prediction=(raw > 0).astype(int)))
    submitted = pd.read_csv(submission, dtype={'id': str}, encoding='utf-8-sig')
    comparison = compare(prediction, submitted, date)
    workflow.csv(output / 'comparison.csv', comparison)
    workflow.csv(output / 'inference_features.csv', target[['date', 'stock_id'] + names + source_cols])
    workflow.csv(output / 'components.csv', pd.DataFrame(dict(stock_id=ids, **components)))
    workflow.csv(output / 'recomputed_submission.csv', pd.DataFrame({'id': ids, date: prediction.prediction}))
    workflow.csv(output / 'differences.csv', comparison.loc[~comparison.matches])
    from src.features.freshness import summarize_freshness
    workflow.csv(output / 'freshness.csv', summarize_freshness(target))
    metadata = dict(date=date, recipe_version=recipe['version'], recipe_hash=seal['config_hash'],
        submission=str(submission), submission_sha256=digest(submission),
        matched=int(comparison.matches.sum()), total=len(comparison),
        recomputed_up=int(prediction.prediction.sum()), submitted_up=int(comparison.submitted_prediction.sum()),
        choice=bundle['choice'], training_end=bundle['training_end'],
        training_cutoff=bundle['training_cutoff'], max_training_label_available=bundle['max_training_label_available'],
        training_panel_sha256=digest(replay.PANEL) if not saved_bundle else None,
        eligible_row_fingerprints=fingerprints if not saved_bundle else None,
        reused_fit=reused, input_snapshot=audit['snapshot_id'],
        ignored_extra_candidates=sorted(set(columns(matrix, 'F')) - set(names)),
        valid_prospective=False, source_dates_strictly_before=date,
        caveat='Retrospective reconstruction from current local versions, not archived pre-deadline inputs. Saved session model is used when supplied; otherwise training uses frozen research panel.',
        created_at=workflow.now().isoformat(), script_sha256=digest(__file__))
    verify_replay_contract()
    changed = [p for p, sha in protected.items() if not (ROOT / p).exists() or digest(ROOT / p) != sha]
    if changed:
        raise ValueError('Existing files changed: ' + repr(changed))
    metadata['protected_files_unchanged'] = len(protected)
    workflow.write(output / 'metadata.json', metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    print(comparison.loc[~comparison.matches].to_string(index=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--date', required=True)
    p.add_argument('--submission', type=Path, required=True)
    p.add_argument('--bundle', type=Path)
    p.add_argument('--raw-cache', type=Path)
    a = p.parse_args()
    date = pd.Timestamp(a.date).strftime('%Y-%m-%d')
    output = ROOT / 'artifacts/jointa_submission_check' / (date + '_' + workflow.stamp())
    run(date, a.submission.resolve(), output,
        a.bundle.resolve() if a.bundle else None,
        a.raw_cache.resolve() if a.raw_cache else None)
