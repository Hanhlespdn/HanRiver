"""Year-specific land/water models with nested buffered spatial validation.

This module consumes already audited, same-year samples. It does not read imagery,
invent labels, estimate landscape prevalence, or interpret training scores as
independent validation. Buffer exclusion is measured from held-out BLOCK
RECTANGLES, including their unsampled portions.

Public entry points: ``check_spatial_design``, ``fit_year``, ``load_year_result``
and ``predict_methods``.
Optional model packages are imported only when requested. Checkpoints are private files produced by this
module; do not load joblib files from an untrusted source.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import pickle
from pathlib import Path
import uuid

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, cohen_kappa_score, confusion_matrix, f1_score,
    log_loss, matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits


PREDICTORS = [
    'Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2',
    'MNDWI', 'NDVI', 'NDBI', 'Elevation', 'Slope',
]
CODE_VERSION = 'hanriver_ml_2026_11_24_v2'
DEFAULTS = {
    'model_names': ['LightGBM', 'CatBoost', 'HistGB'],
    'block_m': 1500.0, 'buffer_m': 300.0,
    'outer_folds': 4, 'inner_folds': 3,
    'origin_shifts': [(0.0, 0.0), (0.5, 0.5)],
    'n_candidates': 3, 'seed': 42, 'n_jobs': 2,
    'min_train_class': 10, 'min_test_class': 3,
    'stack_ridge': 0.02,
    # Only for a deliberately smaller/larger candidate budget; does not alter CV.
    'candidate_iterations': 160,
}


class SpatialCVError(ValueError):
    """A requested spatial design is infeasible, without a random-CV fallback."""
    def __init__(self, message, audit=None):
        super().__init__(message)
        self.audit = pd.DataFrame() if audit is None else pd.DataFrame(audit)


def _normalise_config(config):
    c = dict(DEFAULTS)
    c.update(config or {})
    c['model_names'] = list(c['model_names'])
    names = c['model_names']
    if not names or len(set(names)) != len(names):
        raise ValueError('model_names must be nonempty and contain no duplicates.')
    unknown = set(names) - {'LightGBM', 'CatBoost', 'HistGB'}
    if unknown:
        raise ValueError(f'Unsupported model_names: {sorted(unknown)}')
    for k in ['outer_folds', 'inner_folds', 'n_candidates', 'seed', 'n_jobs',
              'min_train_class', 'min_test_class', 'candidate_iterations']:
        if int(c[k]) != c[k]:
            raise ValueError(f'{k} must be an integer.')
        c[k] = int(c[k])
    if min(c['outer_folds'], c['inner_folds']) < 2:
        raise ValueError('Both outer_folds and inner_folds must be at least two.')
    if min(c['n_candidates'], c['n_jobs'], c['min_train_class'],
           c['min_test_class'], c['candidate_iterations']) < 1:
        raise ValueError('Counts, CPU threads and candidate_iterations must be positive.')
    c['block_m'], c['buffer_m'] = float(c['block_m']), float(c['buffer_m'])
    if not np.isfinite([c['block_m'], c['buffer_m']]).all():
        raise ValueError('Spatial dimensions must be finite.')
    if c['block_m'] <= 0 or c['buffer_m'] < 0:
        raise ValueError('block_m must be positive and buffer_m nonnegative.')
    c['stack_ridge'] = float(c['stack_ridge'])
    if not np.isfinite(c['stack_ridge']) or c['stack_ridge'] < 0:
        raise ValueError('stack_ridge must be finite and nonnegative.')
    shifts = [tuple(map(float, s)) for s in c['origin_shifts']]
    if not shifts or any(len(s) != 2 or not np.isfinite(s).all() for s in shifts):
        raise ValueError('origin_shifts must contain finite (x_fraction,y_fraction) pairs.')
    if len(set(shifts)) != len(shifts):
        raise ValueError('Repeated identical origin_shifts would duplicate evaluations.')
    c['origin_shifts'] = shifts
    return c


def _validate_data(df):
    required = ['sample_id', 'year', 'label', 'x_m', 'y_m'] + PREDICTORS
    missing = [k for k in required if k not in df]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    d = df.loc[:, required].copy()
    if d.empty or d['sample_id'].isna().any():
        raise ValueError('Training data must be nonempty with nonmissing sample_id.')
    d['sample_id'] = d['sample_id'].astype(str)
    if d['sample_id'].duplicated().any():
        raise ValueError('sample_id must be unique within a year.')
    for k in required[1:]:
        d[k] = pd.to_numeric(d[k], errors='raise')
    if not np.isfinite(d.loc[:, required[1:]].to_numpy(dtype=float)).all():
        raise ValueError('Features, labels, years and coordinates must all be finite.')
    years = d['year'].unique()
    if len(years) != 1 or int(years[0]) != years[0]:
        raise ValueError('fit_year accepts exactly one integer year.')
    if set(d['label'].unique()) != {0, 1}:
        raise ValueError('The year must contain both label=0 and label=1.')
    d['year'] = d['year'].astype(int)
    d['label'] = d['label'].astype(int)
    # Stable ordering makes cache fingerprints independent of CSV row ordering.
    return d.sort_values('sample_id', kind='stable').reset_index(drop=True)


def _require_models(names):
    versions = {'numpy': np.__version__, 'pandas': pd.__version__}
    for module in ['sklearn', 'scipy', 'joblib']:
        versions[module] = getattr(importlib.import_module(module), '__version__', 'unknown')
    for name, module in [('LightGBM', 'lightgbm'), ('CatBoost', 'catboost')]:
        if name in names:
            try:
                package = importlib.import_module(module)
            except ImportError as exc:
                raise ImportError(
                    f'{name} is explicitly requested but package {module!r} is unavailable. '
                    f'Install it, or explicitly change model_names. No model was silently dropped.'
                ) from exc
            versions[module] = getattr(package, '__version__', 'unknown')
    return versions


def _fingerprint(df, config, versions):
    try:
        code_bytes = Path(__file__).read_bytes()
    except (NameError, OSError):
        code_bytes = CODE_VERSION.encode()
    h = hashlib.sha256(code_bytes)
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    h.update(json.dumps(config, sort_keys=True, default=str).encode())
    h.update(json.dumps(versions, sort_keys=True).encode())
    h.update(CODE_VERSION.encode())
    return h.hexdigest()


def _atomic_joblib(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        joblib.dump(value, temp, compress=3)
        checksum = _file_sha256(temp)
        size = temp.stat().st_size
        os.replace(temp, path)
        # Check identity BEFORE unpickling on resume. This also avoids trying to
        # import models from an obsolete checkpoint with different dependencies.
        _atomic_json({'fingerprint': value.get('fingerprint'),
                      'sha256': checksum, 'bytes': size, 'code_version': CODE_VERSION},
                     path.with_name(path.name + '.meta.json'))
    finally:
        if temp.exists():
            temp.unlink()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(value, path):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(value, sort_keys=True), encoding='utf-8')
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _atomic_csv(frame, path):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        frame.to_csv(temp, index=False, encoding='utf-8-sig')
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _load_matching(path, fingerprint):
    path = Path(path)
    metadata_path = path.with_name(path.name + '.meta.json')
    if not path.exists() or not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if not isinstance(metadata, dict) or metadata.get('fingerprint') != fingerprint:
            return None
        if metadata.get('bytes') != path.stat().st_size or metadata.get('sha256') != _file_sha256(path):
            return None
        data = joblib.load(path)
    except (EOFError, OSError, ValueError, pickle.UnpicklingError):
        return None
    return data if isinstance(data, dict) and data.get('fingerprint') == fingerprint else None


def _block_ids(xy, block_m, shift):
    xy = np.asarray(xy, dtype=float)
    ij = np.floor(xy / block_m - np.asarray(shift)).astype(np.int64)
    groups = np.array([f'{i}:{j}' for i, j in ij], dtype=object)
    return groups, ij


def _distance_to_blocks(xy, blocks, block_m, shift):
    """Euclidean distance to the closed rectangular footprint of any test block."""
    xy = np.asarray(xy, dtype=float)
    best_squared = np.full(len(xy), np.inf)
    offset = np.asarray(shift, dtype=float)
    for ij in np.unique(blocks, axis=0):
        lo = (ij.astype(float) + offset) * block_m
        hi = lo + block_m
        delta = np.maximum(np.maximum(lo - xy, xy - hi), 0.0)
        best_squared = np.minimum(best_squared, np.einsum('ij,ij->i', delta, delta))
    return np.sqrt(best_squared)


def _spatial_splits(df, config, requested, shift, seed, context):
    """Keep complete partitions only; reduce k if necessary, never spatial distances."""
    y = df['label'].to_numpy(dtype=int)
    xy = df[['x_m', 'y_m']].to_numpy(dtype=float)
    groups, ij = _block_ids(xy, config['block_m'], shift)
    ng = len(np.unique(groups))
    audit = []
    if ng < 2:
        raise SpatialCVError(f'{context}: fewer than two spatial blocks.', [{
            **context, 'status': 'rejected_design', 'reason': 'fewer_than_two_groups',
            'n_groups': ng, 'requested_folds': requested,
        }])
    failed_attempts = []
    for k in range(min(requested, ng), 1, -1):
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        trials, attempt_rows = [], []
        try:
            partition = list(splitter.split(np.zeros(len(y)), y, groups))
        except ValueError as exc:
            failed_attempts.append(f'k={k}: {exc}')
            audit.append({**context, 'status': 'rejected_design', 'n_splits': k,
                          'requested_folds': requested, 'reason': str(exc), 'n_groups': ng})
            continue
        for fold, (before, test) in enumerate(partition, start=1):
            distances = _distance_to_blocks(xy[before], ij[test], config['block_m'], shift)
            train = before[distances >= config['buffer_m']]
            train_counts = np.bincount(y[train], minlength=2)
            test_counts = np.bincount(y[test], minlength=2)
            reasons = []
            if train_counts.min() < config['min_train_class']:
                reasons.append(f'train_class_counts={train_counts.tolist()}')
            if test_counts.min() < config['min_test_class']:
                reasons.append(f'test_class_counts={test_counts.tolist()}')
            retained_distance = distances[distances >= config['buffer_m']]
            row = {
                **context, 'fold': fold, 'requested_folds': requested, 'n_splits': k,
                'n_groups': ng, 'n_train_before_buffer': len(before), 'n_train': len(train),
                'n_test': len(test), 'removed_by_buffer': len(before) - len(train),
                'train_n0': int(train_counts[0]), 'train_n1': int(train_counts[1]),
                'test_n0': int(test_counts[0]), 'test_n1': int(test_counts[1]),
                'block_m': config['block_m'], 'buffer_m': config['buffer_m'],
                'shift_x': shift[0], 'shift_y': shift[1],
                'min_train_to_test_block_m': float(retained_distance.min()) if len(retained_distance) else np.nan,
                'reason': '; '.join(reasons),
            }
            attempt_rows.append(row)
            trials.append({'train': train, 'test': test, 'fold': fold, 'groups': groups})
        okay = all(not r['reason'] for r in attempt_rows)
        for row in attempt_rows:
            row['status'] = 'accepted_design' if okay else 'rejected_design'
            if okay:
                row['reason'] = ('requested_design' if k == requested else
                                 f'reduced_folds_{requested}_to_{k}; ' + ' | '.join(failed_attempts))
        audit.extend(attempt_rows)
        if okay:
            all_tests = np.concatenate([s['test'] for s in trials])
            if not np.array_equal(np.sort(all_tests), np.arange(len(df))):
                raise AssertionError('Accepted folds must test every sample exactly once per origin.')
            for split in trials:
                if set(groups[split['train']]) & set(groups[split['test']]):
                    raise AssertionError('A spatial group entered both train and test.')
            return trials, pd.DataFrame(audit)
        failed_attempts.append(f'k={k}: ' + '; '.join(r['reason'] for r in attempt_rows if r['reason']))
    raise SpatialCVError(
        f"No complete spatial CV partition with k=2..{requested} for {context}. "
        f"block_m={config['block_m']}, buffer_m={config['buffer_m']}; "
        + ' | '.join(failed_attempts), audit,
    )


def _candidates(name, config, seed):
    rng = np.random.default_rng(seed)
    budget = config['candidate_iterations']
    options = []
    for i in range(config['n_candidates']):
        depth = [4, 6, 3][i] if i < 3 else int(rng.integers(3, 8))
        rate = [0.05, 0.035, 0.08][i] if i < 3 else float(rng.uniform(0.025, 0.10))
        iterations = max(1, int(round(budget * ([1.0, 1.3, 0.8][i] if i < 3 else rng.uniform(.8, 1.4)))))
        if name == 'LightGBM':
            options.append(dict(n_estimators=iterations, learning_rate=rate,
                                max_depth=depth, num_leaves=min(2 ** depth, 31),
                                min_child_samples=[12, 20, 8][i % 3],
                                reg_lambda=[2.0, 5.0, 1.0][i % 3]))
        elif name == 'CatBoost':
            options.append(dict(iterations=iterations, learning_rate=rate, depth=depth,
                                l2_leaf_reg=[3.0, 6.0, 2.0][i % 3], random_strength=0.5))
        else:
            options.append(dict(max_iter=iterations, learning_rate=rate, max_depth=depth,
                                min_samples_leaf=[12, 20, 8][i % 3],
                                l2_regularization=[1.0, 3.0, .1][i % 3]))
    return options


def _make_model(name, parameters, config, seed):
    if name == 'LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**parameters, objective='binary', random_state=seed,
                              n_jobs=config['n_jobs'], verbosity=-1,
                              deterministic=True, force_col_wise=True)
    if name == 'CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**parameters, loss_function='Logloss',
                                  random_seed=seed, thread_count=config['n_jobs'],
                                  task_type='CPU', verbose=False, allow_writing_files=False)
    return HistGradientBoostingClassifier(**parameters, random_state=seed, early_stopping=False)


def _fit_model(model, X, y, n_jobs):
    with threadpool_limits(limits=n_jobs):
        model.fit(X, y)
    if set(np.asarray(model.classes_).tolist()) != {0, 1}:
        raise AssertionError('A fitted classifier must contain both target classes.')
    return model


def _raw_probability(model, X, n_jobs):
    positive = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(positive) != 1:
        raise ValueError('Cannot identify the positive water class in model.classes_.')
    with threadpool_limits(limits=n_jobs):
        p = np.asarray(model.predict_proba(X), dtype=float)[:, positive[0]]
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Classifier returned invalid probabilities.')
    return p


def _fit_sigmoid(y, raw):
    z = logit(np.clip(raw, 1e-6, 1 - 1e-6))
    y = np.asarray(y, dtype=float)
    def objective(theta):
        eta = theta[0] * z + theta[1]
        p = expit(eta)
        loss = np.mean(np.logaddexp(0, eta) - y * eta) + 1e-5 * np.dot(theta, theta)
        grad = np.array([np.mean((p - y) * z), np.mean(p - y)]) + 2e-5 * theta
        return loss, grad
    opt = minimize(objective, [1.0, 0.0], jac=True, method='L-BFGS-B',
                   bounds=[(1e-4, 100.0), (-40.0, 40.0)], options={'maxiter': 500})
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError(f'Sigmoid calibration did not converge: {opt.message}')
    return {'kind': 'positive_sigmoid_logit', 'slope': float(opt.x[0]),
            'intercept': float(opt.x[1]), 'n_fit': len(y),
            'fit_loss': float(opt.fun), 'sample_prevalence': float(y.mean())}


def _apply_sigmoid(calibrator, raw):
    return expit(calibrator['slope'] * logit(np.clip(raw, 1e-6, 1 - 1e-6))
                 + calibrator['intercept'])


def _threshold(y, p):
    """Maximise development balanced accuracy; ties favour the threshold closest to 0.5."""
    unique = np.unique(np.asarray(p, dtype=float))
    mids = (unique[:-1] + unique[1:]) / 2
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], mids)))
    scores = np.array([balanced_accuracy_score(y, p >= t) for t in candidates])
    best = np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-12, rtol=0))
    return float(candidates[best[np.argmin(np.abs(candidates[best] - 0.5))]])


def _simplex_weights(y, probability, ridge):
    n_models = probability.shape[1]
    uniform = np.full(n_models, 1 / n_models)
    if n_models == 1:
        return uniform
    def objective(w):
        residual = probability @ w - y
        loss = np.mean(residual ** 2) + ridge * np.sum((w - uniform) ** 2)
        grad = 2 * probability.T @ residual / len(y) + 2 * ridge * (w - uniform)
        return loss, grad
    opt = minimize(objective, uniform, jac=True, method='SLSQP',
                   bounds=[(0.0, 1.0)] * n_models,
                   constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1,
                                 'jac': lambda w: np.ones_like(w)}],
                   options={'maxiter': 500, 'ftol': 1e-10})
    if not opt.success or not np.isfinite(opt.x).all() or abs(opt.x.sum() - 1) > 1e-6:
        raise RuntimeError(f'Simplex ensemble optimisation failed: {opt.message}')
    weights = np.maximum(opt.x, 0)
    return weights / weights.sum()


def _metrics(y, probability, threshold):
    p = np.asarray(probability, float)
    predicted = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        'roc_auc': float(roc_auc_score(y, p)),
        'average_precision': float(average_precision_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'log_loss': float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9), labels=[0, 1])),
        'accuracy': float(accuracy_score(y, predicted)),
        'balanced_accuracy': float(balanced_accuracy_score(y, predicted)),
        'precision': float(precision_score(y, predicted, zero_division=0)),
        'recall': float(recall_score(y, predicted, zero_division=0)),
        'specificity': float(tn / (tn + fp)),
        'f1': float(f1_score(y, predicted, zero_division=0)),
        'mcc': float(matthews_corrcoef(y, predicted)),
        'kappa': float(cohen_kappa_score(y, predicted)),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'threshold': float(threshold), 'n_test': len(y),
    }


def _fit_layer(df, config, shift, seed, context):
    """Tune/calibrate/select thresholds using only the supplied training dataframe."""
    df = df.reset_index(drop=True)
    X = df[PREDICTORS].astype(float)
    y = df['label'].to_numpy(dtype=int)
    inner_context = dict(context, scope='inner')
    splits, audit = _spatial_splits(df, config, config['inner_folds'], shift, seed, inner_context)
    models, calibrators, parameters, thresholds = {}, {}, {}, {}
    tuning, development = [], {}
    for mi, name in enumerate(config['model_names']):
        candidates = _candidates(name, config, seed + 1009 * mi)
        best_key, best_params, best_raw, best_index = None, None, None, None
        candidate_rows = []
        for ci, candidate in enumerate(candidates):
            raw = np.full(len(df), np.nan)
            fold_auc, fold_brier = [], []
            for split in splits:
                train, test = split['train'], split['test']
                model = _make_model(name, candidate, config, seed + mi * 1009 + split['fold'])
                _fit_model(model, X.iloc[train], y[train], config['n_jobs'])
                raw[test] = _raw_probability(model, X.iloc[test], config['n_jobs'])
                fold_auc.append(roc_auc_score(y[test], raw[test]))
                fold_brier.append(brier_score_loss(y[test], raw[test]))
            if not np.isfinite(raw).all():
                raise AssertionError('Every training sample must receive an inner OOF prediction.')
            key = (float(np.mean(fold_auc)), -float(np.mean(fold_brier)), -ci)
            candidate_rows.append({
                **context, 'model': name, 'candidate': ci + 1,
                'mean_inner_roc_auc': key[0], 'mean_inner_brier': -key[1],
                'n_inner_folds': len(splits), 'inner_oof_coverage': 1.0,
                'parameters_json': json.dumps(candidate, sort_keys=True),
            })
            if best_key is None or key > best_key:
                best_key, best_params, best_raw, best_index = key, candidate, raw.copy(), ci
        for ci, row in enumerate(candidate_rows):
            row['selected'] = ci == best_index
        tuning.extend(candidate_rows)
        calibrator = _fit_sigmoid(y, best_raw)
        calibrated = _apply_sigmoid(calibrator, best_raw)
        development[name] = calibrated
        thresholds[name] = _threshold(y, calibrated)
        parameters[name], calibrators[name] = best_params, calibrator
        fitted = _make_model(name, best_params, config, seed + 50021 + mi)
        models[name] = _fit_model(fitted, X, y, config['n_jobs'])
    matrix = np.column_stack([development[n] for n in config['model_names']])
    weights = _simplex_weights(y, matrix, config['stack_ridge'])
    development['SpatialStack'] = matrix @ weights
    development['Uniform'] = matrix.mean(axis=1)
    for name in ['SpatialStack', 'Uniform']:
        thresholds[name] = _threshold(y, development[name])
    layer = {
        'features': list(PREDICTORS), 'model_names': list(config['model_names']),
        'models': models, 'calibrators': calibrators, 'params': parameters,
        'thresholds': thresholds,
        'weights': dict(zip(config['model_names'], map(float, weights))),
        'ensemble_weights': {
            'SpatialStack': dict(zip(config['model_names'], map(float, weights))),
            'Uniform': {n: 1 / len(config['model_names']) for n in config['model_names']},
        },
        'config': config,
        'development_metrics': pd.DataFrame([
            {'model': name, 'status': 'internal_development_not_independent',
             **_metrics(y, p, thresholds[name])} for name, p in development.items()
        ]),
    }
    return layer, pd.DataFrame(tuning), audit


def _prediction_input(bundle, X):
    features = list(bundle['features'])
    if isinstance(X, pd.DataFrame):
        missing = [f for f in features if f not in X]
        if missing:
            raise ValueError(f'Prediction data lack features: {missing}')
        frame = X.loc[:, features].astype(float)
    else:
        a = np.asarray(X, dtype=float)
        if a.ndim != 2 or a.shape[1] != len(features):
            raise ValueError(f'Prediction data must have shape (n, {len(features)}).')
        frame = pd.DataFrame(a, columns=features)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('predict_methods requires finite predictors; mask NoData before calling.')
    return frame


def _predict_with_raw(bundle, X):
    frame = _prediction_input(bundle, X)
    if frame.empty:
        names = list(bundle['model_names']) + ['SpatialStack', 'Uniform']
        return {n: np.empty(0) for n in names}, {n: np.empty(0) for n in names}
    raw, calibrated = {}, {}
    for name in bundle['model_names']:
        raw[name] = _raw_probability(bundle['models'][name], frame, bundle['config']['n_jobs'])
        calibrated[name] = _apply_sigmoid(bundle['calibrators'][name], raw[name])
    matrix = np.column_stack([calibrated[n] for n in bundle['model_names']])
    weights = np.array([bundle['weights'][n] for n in bundle['model_names']])
    calibrated['SpatialStack'] = matrix @ weights
    calibrated['Uniform'] = matrix.mean(axis=1)
    for name in ['SpatialStack', 'Uniform']:
        raw[name] = calibrated[name]
    return calibrated, raw


def predict_methods(bundle, X):
    """Return calibrated water-class probabilities for bases, SpatialStack and Uniform.

    ``score`` in exported OOF is the uncalibrated positive-class probability for
    base models. Ensembles have score equal to their combined probability.
    All probabilities refer to the labelled-sample distribution; no correction
    to landscape water prevalence is made.
    """
    return _predict_with_raw(bundle, X)[0]


def _build_spatial_design(d, c):
    """Build and audit the entire nested geometry before any model is fitted."""
    year = int(d['year'].iloc[0])
    design_plan, preflight_audits = [], []
    try:
        for repeat, shift in enumerate(c['origin_shifts'], start=1):
            outer_context = {'year': year, 'scope': 'outer', 'stage': 'evaluation', 'repeat': repeat}
            splits, outer_audit = _spatial_splits(
                d, c, c['outer_folds'], shift, c['seed'] + repeat * 100003, outer_context)
            preflight_audits.append(outer_audit)
            for split in splits:
                context = {'year': year, 'scope': 'inner', 'stage': 'outer_training',
                           'repeat': repeat, 'outer_fold': split['fold']}
                _, inner_audit = _spatial_splits(
                    d.iloc[split['train']].reset_index(drop=True), c, c['inner_folds'], shift,
                    c['seed'] + repeat * 100003 + split['fold'] * 1009, context)
                preflight_audits.append(inner_audit)
            design_plan.append((repeat, shift, splits, outer_audit))
        _, final_audit = _spatial_splits(
            d, c, c['inner_folds'], c['origin_shifts'][0], c['seed'] + 900001,
            {'year': year, 'scope': 'inner', 'stage': 'final_development', 'repeat': 0, 'outer_fold': 0})
        preflight_audits.append(final_audit)
    except SpatialCVError as exc:
        combined = pd.concat(preflight_audits + [exc.audit], ignore_index=True, sort=False)
        raise SpatialCVError(f'{year}: {exc}', combined) from exc
    return design_plan, pd.concat(preflight_audits, ignore_index=True, sort=False)


def check_spatial_design(df, config=None):
    """Return nested split audit without fitting or importing optional model libraries.

    The accepted design is exactly the design used by ``fit_year``. All outer,
    outer-training inner, and final-development folds are checked using geometry
    and class counts only. ``requested_folds`` and ``n_splits`` record adaptation.
    An infeasible design raises ``SpatialCVError`` whose ``audit`` retains all
    accepted and rejected designs examined up to the failure. It neither changes
    the requested block/buffer nor silently removes an origin.
    """
    c = _normalise_config(config)
    d = _validate_data(df)
    return _build_spatial_design(d, c)[1]


def load_year_result(df, config, out_dir):
    """Load a complete matching fit for postprocessing; never train a model.

    Input data, settings, dependency versions and module contents must match the
    saved fingerprint. The serialized-file SHA256 is checked before loading.
    Missing, incomplete, changed or corrupted results raise an explicit error.
    """
    c = _normalise_config(config)
    d = _validate_data(df)
    versions = _require_models(c['model_names'])
    fingerprint = _fingerprint(d, c, versions)
    path = Path(out_dir) / 'fit_result.joblib'
    if not path.is_file():
        raise FileNotFoundError(f'No completed year result at {path}; POSTPROCESS does not fit models.')
    completed = _load_matching(path, fingerprint)
    if completed is None:
        raise ValueError(f'Cannot reuse {path}: missing metadata, changed data/config/code/dependencies, '
                         'or failed file checksum. POSTPROCESS does not fit models.')
    result = completed.get('result')
    required = {'bundle', 'oof', 'fold_metrics', 'split_audit', 'tuning'}
    if not isinstance(result, dict) or not required.issubset(result):
        raise ValueError(f'Incomplete completed-year result at {path}; POSTPROCESS does not fit models.')
    if result['bundle'].get('fingerprint') != fingerprint:
        raise ValueError(f'Bundle fingerprint differs from its completed result at {path}.')
    return result


def fit_year(df, config, out_dir):
    """Fit a separate year and return bundle, long OOF, fold_metrics, split_audit, tuning.

    Outer metrics are untouched-test estimates. Final development metrics include
    parameter/calibration/threshold fitting and are explicitly not independent.
    Each accepted origin tests every sample once. An infeasible spatial design
    raises SpatialCVError and writes split_audit_failed.csv, without relaxing
    the buffer/block size or falling back to a random split.
    """
    c = _normalise_config(config)
    d = _validate_data(df)
    year = int(d['year'].iloc[0])
    versions = _require_models(c['model_names'])
    fingerprint = _fingerprint(d, c, versions)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    completed = _load_matching(out_dir / 'fit_result.joblib', fingerprint)
    if completed is not None:
        print(f'{year}: reused complete fit with matching data/config/code fingerprint.', flush=True)
        return completed['result']
    # Check the whole nested geometry before fitting any candidate. This avoids
    # discovering an impossible late inner fold after lengthy completed fits.
    try:
        design_plan, preflight_audit = _build_spatial_design(d, c)
    except SpatialCVError as exc:
        _atomic_csv(exc.audit, out_dir / 'split_audit_failed.csv')
        raise
    _atomic_csv(preflight_audit, out_dir / 'spatial_design_preflight.csv')
    oof_frames, metric_rows, audits, tuning_frames = [], [], [], []
    try:
        for repeat, shift, splits, split_audit in design_plan:
            audits.append(split_audit)
            for split in splits:
                fold = split['fold']
                checkpoint = checkpoint_dir / f'outer_r{repeat:02d}_f{fold:02d}.joblib'
                cached = _load_matching(checkpoint, fingerprint)
                if cached is not None:
                    fold_result = cached['fold_result']
                    print(f'{year}: reused outer repeat {repeat}, fold {fold}.', flush=True)
                else:
                    train, test = split['train'], split['test']
                    context = {'year': year, 'stage': 'outer_training',
                               'repeat': repeat, 'outer_fold': fold}
                    layer, tune, inner_audit = _fit_layer(
                        d.iloc[train], c, shift,
                        c['seed'] + repeat * 100003 + fold * 1009, context)
                    probabilities, raw = _predict_with_raw(layer, d.iloc[test][PREDICTORS])
                    frames, metrics = [], []
                    truth = d.iloc[test]['label'].to_numpy(dtype=int)
                    for name, prob in probabilities.items():
                        threshold = float(layer['thresholds'][name])
                        frame = d.iloc[test][['sample_id', 'year', 'label', 'x_m', 'y_m']].copy()
                        frame['group'] = split['groups'][test]
                        frame['repeat'], frame['fold'], frame['model'] = repeat, fold, name
                        frame['probability'], frame['score'] = prob, raw[name]
                        frame['prediction'] = (prob >= threshold).astype(int)
                        frame['threshold'] = threshold
                        frames.append(frame.reset_index(drop=True))
                        metrics.append({
                            'year': year, 'repeat': repeat, 'fold': fold, 'model': name,
                            'n_train': len(train), 'status': 'untouched_outer_test',
                            **_metrics(truth, prob, threshold),
                        })
                    fold_result = {'oof': pd.concat(frames, ignore_index=True),
                                   'metrics': metrics, 'tuning': tune, 'audit': inner_audit,
                                   'thresholds': layer['thresholds'], 'weights': layer['weights']}
                    _atomic_joblib({'fingerprint': fingerprint, 'fold_result': fold_result}, checkpoint)
                    print(f'{year}: saved outer repeat {repeat}, fold {fold}; '
                          f'train={len(train)}, test={len(test)}.', flush=True)
                    del layer
                oof_frames.append(fold_result['oof'])
                metric_rows.extend(fold_result['metrics'])
                tuning_frames.append(fold_result['tuning'])
                audits.append(fold_result['audit'])
        final_path = checkpoint_dir / 'final_fit.joblib'
        cached = _load_matching(final_path, fingerprint)
        if cached is not None:
            bundle, tune, audit = cached['bundle'], cached['tuning'], cached['audit']
        else:
            bundle, tune, audit = _fit_layer(
                d, c, c['origin_shifts'][0], c['seed'] + 900001,
                {'year': year, 'stage': 'final_development', 'repeat': 0, 'outer_fold': 0})
            bundle.update({
                'year': year, 'code_version': CODE_VERSION, 'fingerprint': fingerprint,
                'library_versions': versions, 'n_samples': len(d),
                'class_counts': {str(k): int(v) for k, v in d['label'].value_counts().items()},
                'sample_ids': d['sample_id'].tolist(),
                'probability_interpretation': 'calibrated to labelled sample distribution; landscape prevalence unknown',
                'selection': 'prespecified candidates; inner ROC-AUC tuning; no outer-test model selection',
                'threshold_criterion': 'balanced_accuracy_on_training_only_spatial_oof',
                'buffer_definition': 'distance_to_held_out_grid_block_rectangles',
            })
            _atomic_joblib({'fingerprint': fingerprint, 'bundle': bundle,
                           'tuning': tune, 'audit': audit}, final_path)
        tuning_frames.append(tune)
        audits.append(audit)
    except SpatialCVError as exc:
        combined = pd.concat(audits + [exc.audit], ignore_index=True, sort=False)
        _atomic_csv(combined, out_dir / 'split_audit_failed.csv')
        raise SpatialCVError(f'{year}: {exc}', combined) from exc
    result = {
        'bundle': bundle,
        'oof': pd.concat(oof_frames, ignore_index=True).sort_values(
            ['repeat', 'fold', 'model', 'sample_id']).reset_index(drop=True),
        'fold_metrics': pd.DataFrame(metric_rows),
        'split_audit': pd.concat(audits, ignore_index=True, sort=False),
        'tuning': pd.concat(tuning_frames, ignore_index=True, sort=False),
    }
    if result['oof'].duplicated(['sample_id', 'repeat', 'model']).any():
        raise AssertionError('More than one OOF prediction per sample/origin/model.')
    expected = len(d) * len(c['origin_shifts']) * (len(c['model_names']) + 2)
    if len(result['oof']) != expected:
        raise AssertionError('Incomplete outer OOF coverage.')
    _atomic_joblib(bundle, out_dir / 'model_bundle.joblib')
    for name in ['oof', 'fold_metrics', 'split_audit', 'tuning']:
        _atomic_csv(result[name], out_dir / f'{name}.csv')
    _atomic_joblib({'fingerprint': fingerprint, 'result': result}, out_dir / 'fit_result.joblib')
    return result


__all__ = ['PREDICTORS', 'DEFAULTS', 'SpatialCVError', 'check_spatial_design',
           'fit_year', 'load_year_result', 'predict_methods']
