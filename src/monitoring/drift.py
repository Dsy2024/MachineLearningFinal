"""Training-referenced feature drift without test-label feedback."""
import numpy as np
import pandas as pd

from src.common import json_write, path
from src.features.pipeline import cached
from src.models.registry import training_rows


def drift_table(train, current, features):
    rows = []
    for c in features:
        a, b = train[c].dropna(), current[c].dropna()
        psi = None
        if len(a) and len(b) and a.nunique() > 1:
            edges = np.unique(a.quantile(np.linspace(0, 1, 11)))
            edges[0], edges[-1] = -np.inf, np.inf
            pa, pb = [np.histogram(v, bins=edges)[0].astype(float) for v in [a, b]]
            pa = (pa+0.5)/(pa.sum()+0.5*len(pa))
            pb = (pb+0.5)/(pb.sum()+0.5*len(pb))
            psi = float(((pb-pa)*np.log(pb/pa)).sum())
        rows.append(dict(feature=c, psi=psi, train_missing=float(train[c].isna().mean()),
                         current_missing=float(current[c].isna().mean()),
                         train_mean=float(a.mean()) if len(a) else None,
                         current_mean=float(b.mean()) if len(b) else None))
    return pd.DataFrame(rows).sort_values('psi', ascending=False)


def reference_statistics(train, features):
    result = {}
    for c in features:
        a = train[c].dropna()
        edges = np.unique(a.quantile(np.linspace(0, 1, 11))) if len(a) else np.array([])
        if len(edges) > 1:
            edges[0], edges[-1] = -np.inf, np.inf
            counts = np.histogram(a, bins=edges)[0].tolist()
        else:
            edges, counts = np.array([]), []
        result[c] = dict(edges=edges.tolist(), counts=counts, missing=float(train[c].isna().mean()),
                         mean=float(a.mean()) if len(a) else None)
    return result


def drift_from_reference(reference, current):
    rows = []
    for c, stat in reference.items():
        b = current[c].dropna()
        psi = None
        if stat['counts'] and len(b):
            pa = np.asarray(stat['counts'], dtype=float)
            pb = np.histogram(b, bins=stat['edges'])[0].astype(float)
            pa = (pa+0.5)/(pa.sum()+0.5*len(pa))
            pb = (pb+0.5)/(pb.sum()+0.5*len(pb))
            psi = float(((pb-pa)*np.log(pb/pa)).sum())
        rows.append(dict(feature=c, psi=psi, train_missing=stat['missing'],
                         current_missing=float(current[c].isna().mean()), train_mean=stat['mean'],
                         current_mean=float(b.mean()) if len(b) else None))
    return pd.DataFrame(rows).sort_values('psi', ascending=False)


def run(cfg, date):
    from src.submission.pipeline import load_bundle
    bundle, _ = load_bundle(cfg)
    data, _, _ = cached(cfg, date)
    latest = data.loc[(data.date <= pd.Timestamp(date)) & (data.date >= pd.Timestamp(date)-pd.Timedelta(days=30))]
    table = drift_from_reference(bundle['training_reference'], latest)
    folder = path(cfg, 'reports')/'monitoring'
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder/f'drift_{date}.csv', index=False)
    json_write(folder/f'drift_{date}.json', dict(model_version=bundle['version'],
        psi_over_025=int((table.psi > 0.25).sum()),
        note='PSI is descriptive; no automatic tuning or retraining from monitored test labels.'))
    print(table.head(10).to_string(index=False))
