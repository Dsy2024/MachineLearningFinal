"""Fit the locked inner-only policy once and save initial prospective predictions.

Does not read the outer leaderboard or future returns. Repeated invocation refuses
an existing final artifact rather than silently replacing the frozen policy.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import config, digest, json_write, path
from src.submission.pipeline import train, predict

cfg = config(ROOT/'configs/score_study.json')
lock = json.loads((ROOT/'reports/score_study/study_lock.json').read_text())
cfg = lock['config']
folder = ROOT/'reports/score_study/prospective'
manifest = folder/'manifest.json'
if manifest.exists():
    raise SystemExit('Final policy already frozen; see prospective/manifest.json')
cfg['artifacts'] = str(ROOT/'artifacts/score_study_final')
cfg['reports'] = str(folder)
cfg['submission_dir'] = str(folder/'predictions')
model = train(cfg, lock['final_test_start'])
prediction = predict(cfg, lock['final_test_start'])
json_write(manifest, dict(final_test_start=lock['final_test_start'],final_test_end=lock['final_test_end'],
    policy='inner_selected, frozen at start; no re-selection during final test',
    model=str(model), model_sha256=digest(model), initial_predictions=str(prediction),
    prediction_sha256=digest(prediction), study_lock_sha256=digest(ROOT/'reports/score_study/study_lock.json'),
    test_scored=False, note='Local saved prediction timestamp is not independent evidence of pre-open submission.',
    config=cfg))
