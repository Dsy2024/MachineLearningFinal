"""Seeded model families and bounded inner-only hyperparameter searches."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_CLASSIFIERS = {'logistic', 'rf_classifier', 'extra_classifier',
                    'xgb_classifier', 'lgb_classifier', 'cat_classifier'}
WEIGHTED_CLASSIFIERS = {'weighted_' + name for name in BASE_CLASSIFIERS}
CLASSIFIERS = BASE_CLASSIFIERS | WEIGHTED_CLASSIFIERS


def base_name(name):
    return name.removeprefix('weighted_')


def parameters(name, trial):
    name = base_name(name)
    if name in ['logistic', 'weighted_logistic']:
        return {'C': trial.suggest_float('C', 0.01, 10, log=True)}
    if name == 'ridge':
        return {'alpha': trial.suggest_float('alpha', 1, 10000, log=True)}
    if name == 'elastic':
        return {'alpha': trial.suggest_float('alpha', 1e-5, 0.01, log=True),
                'l1_ratio': trial.suggest_float('l1_ratio', 0.05, 0.95)}
    if name == 'huber':
        return {'alpha': trial.suggest_float('alpha', 0.01, 100, log=True),
                'epsilon': trial.suggest_float('epsilon', 1.1, 1.9)}
    if name.startswith(('rf_', 'extra_')):
        return {'max_depth': trial.suggest_categorical('max_depth', [4, 8, 12]),
                'min_samples_leaf': trial.suggest_categorical('min_samples_leaf', [50, 100, 200]),
                'max_features': trial.suggest_categorical('max_features', [0.5, 0.8])}
    if name.startswith(('xgb_', 'lgb_')):
        return {'max_depth': trial.suggest_int('max_depth', 2, 5),
                'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.1, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1, 30, log=True)}
    if name.startswith('cat_'):
        return {'depth': trial.suggest_int('depth', 3, 6),
                'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.1, log=True),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 3, 30, log=True)}
    raise ValueError(f'Unknown model: {name}')


def estimator(name, cfg, params=None):
    name = base_name(name)
    p = dict(params or {})
    seed, jobs = cfg['seed'], cfg['n_jobs']
    if name in ['logistic', 'weighted_logistic']:
        return LogisticRegression(solver="lbfgs", max_iter=2000, tol=1e-3, random_state=seed, **p)
    if name == 'ridge':
        return Ridge(**p)
    if name == 'elastic':
        return ElasticNet(max_iter=3000, random_state=seed, **p)
    if name == 'huber':
        return HuberRegressor(max_iter=300, **p)
    if name.startswith(('rf_', 'extra_')):
        cls = {'rf_classifier': RandomForestClassifier, 'extra_classifier': ExtraTreesClassifier,
               'rf_regressor': RandomForestRegressor, 'extra_regressor': ExtraTreesRegressor}[name]
        return cls(n_estimators=80, random_state=seed, n_jobs=jobs, **p)
    if name.startswith('xgb_'):
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBClassifier if name in CLASSIFIERS else XGBRegressor
        return cls(n_estimators=80, tree_method='hist', random_state=seed, n_jobs=jobs, **p)
    if name.startswith('lgb_'):
        from lightgbm import LGBMClassifier, LGBMRegressor
        cls = LGBMClassifier if name in CLASSIFIERS else LGBMRegressor
        return cls(n_estimators=80, num_leaves=15, min_child_samples=100, verbosity=-1,
                   random_state=seed, n_jobs=jobs, deterministic=True, force_col_wise=True, **p)
    if name.startswith('cat_'):
        from catboost import CatBoostClassifier, CatBoostRegressor
        cls = CatBoostClassifier if name in CLASSIFIERS else CatBoostRegressor
        return cls(iterations=80, random_seed=seed, thread_count=jobs, verbose=False,
                   allow_writing_files=False, **p)
    raise ValueError(name)


def make_model(name, features, cfg, params=None):
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
                        ('scale', StandardScaler())])
    pre = ColumnTransformer([('numeric', numeric, features),
                             ('stock', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['stock_id'])],
                            sparse_threshold=0)
    return Pipeline([('pre', pre), ('model', estimator(name, cfg, params))])


def fit(model, name, train, features):
    y = train.y if name in CLASSIFIERS else train.realized_return
    kw = {}
    if name in WEIGHTED_CLASSIFIERS:
        # Weighted Bernoulli loss targets magnitude-aware direction; mean-normalized.
        w = train.realized_return.abs().to_numpy()
        kw['model__sample_weight'] = w / max(w.mean(), 1e-12)
    model.fit(train[features+['stock_id']], y, **kw)
    return model


def signal(model, name, frame, features):
    x = frame[features+['stock_id']]
    return model.predict_proba(x)[:, 1] if name in CLASSIFIERS else model.predict(x)


def directions(name, values):
    return (np.asarray(values) > (0.5 if name in CLASSIFIERS else 0)).astype(int)


def training_rows(data, cutoff, cfg, window=None):
    import pandas as pd
    cutoff = pd.Timestamp(cutoff)
    train = data.loc[(data.date < cutoff) & (data.label_available_date <= cutoff)
                     & data.y.isin([0, 1]) & data.realized_return.notna()].copy()
    n = cfg['training_days'] if window is None else window
    if n:
        days = sorted(train.date.unique())
        if len(days) > n:
            train = train.loc[train.date >= days[-n]]
    if train.empty or train.y.nunique() < 2:
        raise ValueError(f'Insufficient available labeled training history before {cutoff}')
    return train
