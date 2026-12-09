"""Honest, paired reporting of repeated spatial out-of-fold Han River predictions.

All accuracy inputs must be predictions for untouched outer test folds. Repeated
predictions are averaged per sample, never counted as independent observations.
Annual models are compared on the same samples. A macro summary weights years
equally; pooled metrics are explicitly descriptive. Confidence intervals are a
conditional spatial-cluster bootstrap of saved OOF predictions, not uncertainty
from refitting the entire pipeline. Native CatBoost SHAP explains raw margin.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import uuid

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from hanriver_legend import add_legend, add_shared_legend, place_legends


CODE_VERSION = 'hanriver_reports_2026_11_24_v1'
MODEL_ORDER = ['SpatialStack', 'CatBoost', 'LightGBM', 'HistGB', 'Uniform', 'NDWI', 'MNDWI']
COLORS = {'SpatialStack': '#0072B2', 'CatBoost': '#D55E00', 'LightGBM': '#009E73',
          'HistGB': '#CC79A7', 'Uniform': '#666666', 'NDWI': '#E69F00', 'MNDWI': '#56B4E9'}
RATE_METRICS = ['OA', 'BA', 'Precision_water', 'Recall_water', 'Specificity_land',
                'F1_water', 'IoU_water', 'Kappa', 'MCC', 'ROC_AUC', 'Average_Precision',
                'Brier', 'LogLoss', 'ECE_5bins', 'Water_prevalence']
CI_METRICS = [m for m in RATE_METRICS if m != 'Water_prevalence']
DEFAULTS = {'bootstrap_reps': 300, 'min_bootstrap_groups': 6, 'seed': 42,
            'report_dpi': 300, 'make_plots': True, 'spatial_plot_model': 'SpatialStack',
            'shap_max_samples': 500, 'n_jobs': 2,
            'nonprobabilistic_models': [], 'nonprobabilistic_thresholds': {}}


def _safe_name(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value))


def _atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        frame.to_csv(temp, index=False, encoding='utf-8-sig')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return str(path)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(_json_safe(value), indent=2, ensure_ascii=False,
                                   allow_nan=False), encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return str(path)


def _style():
    return {'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 10,
            'axes.titlesize': 11, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
            'legend.fontsize': 8, 'axes.spines.top': False,
            'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42}


def _save_figure(fig, stem, dpi):
    import matplotlib.pyplot as plt
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    try:
        place_legends(fig)
        for suffix in ['.png', '.pdf']:
            path = stem.with_suffix(suffix)
            temp = path.with_name(path.stem + '.' + uuid.uuid4().hex + suffix)
            try:
                fig.savefig(temp, dpi=dpi, bbox_inches='tight', facecolor='white')
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
            paths.append(str(path))
    finally:
        plt.close(fig)
    return paths


def aggregate_oof(oof_long):
    """One row per (year,sample_id,model), using each spatial repeat exactly once.

    The averaged classification is mean(probability) >= mean(training-only
    threshold). It is an ensemble of repeated outer-test predictions. ``group``
    is from the smallest repeat number (the first, unshifted grid in ML defaults).
    It is never inferred from a deployment-map prediction.
    """
    d = pd.DataFrame(oof_long).copy()
    required = ['year', 'sample_id', 'model', 'repeat', 'label', 'x_m', 'y_m',
                'group', 'probability', 'threshold']
    missing = [k for k in required if k not in d]
    if missing:
        raise ValueError(f'OOF input lacks columns: {missing}')
    if d.empty:
        raise ValueError('Cannot report an empty OOF table.')
    if d[required].isna().any().any():
        raise ValueError('OOF identifiers, groups, coordinates and predictions must not be missing.')
    for col in ['sample_id', 'model', 'group']:
        d[col] = d[col].astype(str)
    for col in ['year', 'repeat', 'label', 'x_m', 'y_m', 'probability', 'threshold']:
        d[col] = pd.to_numeric(d[col], errors='raise')
        if not np.isfinite(d[col]).all():
            raise ValueError(f'Non-finite OOF column: {col}')
    for col in ['year', 'repeat', 'label']:
        if not np.equal(d[col], np.floor(d[col])).all():
            raise ValueError(f'OOF {col} must contain integers.')
        d[col] = d[col].astype(int)
    if not d['label'].isin([0, 1]).all():
        raise ValueError('OOF labels must be 0=land, 1=water.')
    for col in ['probability', 'threshold']:
        if not d[col].between(0, 1).all():
            raise ValueError(f'{col} must lie within [0,1].')
    keys = ['year', 'sample_id', 'model']
    if d.duplicated(keys + ['repeat']).any():
        raise ValueError('A sample has more than one OOF prediction for a model/repeat.')
    invariants = d.groupby(['year', 'sample_id'], sort=False)[['label', 'x_m', 'y_m']].nunique()
    if (invariants > 1).any().any():
        raise ValueError('The same year/sample has inconsistent truth or coordinates across models/repeats.')
    # Unequal repeat coverage would compare different validation ensembles.
    expected_repeats = d.groupby('year')['repeat'].nunique()
    coverage = d.groupby(keys)['repeat'].nunique().reset_index(name='n_repeats')
    if not (coverage['n_repeats'].to_numpy() == coverage['year'].map(expected_repeats).to_numpy()).all():
        raise ValueError('Incomplete OOF repeat coverage for at least one sample/model; finish all folds first.')
    d = d.sort_values(keys + ['repeat'], kind='mergesort')
    aggregations = {'label': 'first', 'x_m': 'first', 'y_m': 'first', 'group': 'first',
                    'probability': 'mean', 'threshold': 'mean', 'repeat': 'nunique'}
    if 'score' in d:
        d['score'] = pd.to_numeric(d['score'], errors='raise')
        if not np.isfinite(d['score']).all():
            raise ValueError('Non-finite raw OOF score.')
        aggregations['score'] = 'mean'
    out = d.groupby(keys, sort=True, as_index=False).agg(aggregations)
    out = out.rename(columns={'repeat': 'n_repeats'})
    out['canonical_repeat'] = out['year'].map(d.groupby('year')['repeat'].min()).astype(int)
    out['prediction'] = (out['probability'] >= out['threshold']).astype(np.uint8)
    out['evaluation'] = 'mean_of_repeated_spatial_outer_test_predictions'
    group_check = out.groupby(['year', 'sample_id'])['group'].nunique()
    if (group_check > 1).any():
        raise ValueError('Canonical spatial groups differ among models at the same sample.')
    return out.sort_values(['year', 'model', 'sample_id']).reset_index(drop=True)


def _binary_metrics(y, p, prediction, score=None, probabilistic=True):
    y, p, prediction = np.asarray(y, int), np.asarray(p, float), np.asarray(prediction, int)
    if not len(y):
        raise ValueError('Metrics require nonempty arrays.')
    tn, fp, fn, tp = np.bincount(y * 2 + prediction, minlength=4).astype(int)
    n = len(y)
    both = (tp + fn > 0) and (tn + fp > 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    rank_score = p if score is None else np.asarray(score, float)
    if not np.isfinite(rank_score).all():
        raise ValueError('Ranking scores must be finite.')
    if probabilistic:
        clipped = np.clip(p, 1e-15, 1 - 1e-15)
        calibration = _calibration_rows(y, p)
        ece = sum(row['n'] / n * abs(row['mean_probability'] - row['observed_water_fraction'])
                  for row in calibration)
        brier = float(np.mean((y - p) ** 2))
        logloss = float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))
    else:
        ece, brier, logloss = np.nan, np.nan, np.nan
    return {'n': n, 'n_land': int((y == 0).sum()), 'n_water': int((y == 1).sum()),
            'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
            'OA': po, 'BA': 0.5 * (recall + specificity) if both else np.nan,
            'Precision_water': precision, 'Recall_water': recall,
            'Specificity_land': specificity, 'F1_water': f1, 'IoU_water': iou,
            'Kappa': (po - pe) / (1 - pe) if pe < 1 - 1e-15 else np.nan,
            'MCC': mcc, 'ROC_AUC': float(roc_auc_score(y, rank_score)) if both else np.nan,
            'Average_Precision': float(average_precision_score(y, rank_score)) if both else np.nan,
            'Brier': brier, 'LogLoss': logloss,
            'ECE_5bins': float(ece), 'Water_prevalence': float(y.mean()),
            'status': 'both_classes' if both else 'one_reference_class'}


def _calibration_rows(y, p):
    y, p = np.asarray(y, int), np.asarray(p, float)
    assigned = np.minimum((p * 5).astype(int), 4)
    rows = []
    for b in range(5):
        take = assigned == b
        if take.any():
            rows.append({'bin': b, 'lower': b / 5, 'upper': (b + 1) / 5,
                         'n': int(take.sum()), 'mean_probability': float(p[take].mean()),
                         'observed_water_fraction': float(y[take].mean())})
    return rows


def _ordered_models(values):
    values = list(dict.fromkeys(map(str, values)))
    return [m for m in MODEL_ORDER if m in values] + sorted(set(values) - set(MODEL_ORDER))


def _common_support(aggregated, models):
    d = aggregated[aggregated['model'].isin(models)].copy()
    support_rows, pieces = [], []
    for year, yearly in d.groupby('year', sort=True):
        counts = yearly.groupby('sample_id')['model'].nunique()
        common = set(counts.index[counts == len(models)])
        for model in models:
            n = int((yearly['model'] == model).sum())
            support_rows.append({'year': int(year), 'model': model, 'n_available': n,
                                 'n_common': len(common), 'n_excluded_noncommon': n - len(common)})
        if not common:
            missing = set(models) - set(yearly['model'])
            raise ValueError(f'No common validation samples for {year}; missing methods={sorted(missing)}.')
        pieces.append(yearly[yearly['sample_id'].isin(common)])
    if not pieces:
        raise ValueError('No requested method is present in OOF predictions.')
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(support_rows)


def _cluster_ci(yearly, models, config):
    first = yearly[yearly['model'] == models[0]].sort_values('sample_id').reset_index(drop=True)
    year = int(first['year'].iloc[0])
    groups = first['group'].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    reps = int(config['bootstrap_reps'])
    minimum_groups = int(config['min_bootstrap_groups'])
    base = {'year': year, 'n_groups': len(unique_groups), 'n_requested': reps,
            'level': 0.95, 'method': 'conditional_canonical_spatial_group_percentile_bootstrap'}
    nonprobabilistic = set(config.get('nonprobabilistic_models', []))
    probability_metrics = {'Brier', 'LogLoss', 'ECE_5bins'}
    reason = ('disabled' if reps == 0 else
              'insufficient_spatial_groups' if len(unique_groups) < minimum_groups else None)
    if reason:
        return [{**base, 'model': model, 'metric': metric, 'ci_low': np.nan, 'ci_high': np.nan,
                 'n_valid': 0, 'status': ('not_applicable_to_index' if model in nonprobabilistic
                   and metric in probability_metrics else reason)} for model in models for metric in CI_METRICS]
    partitions = [np.flatnonzero(groups == g) for g in unique_groups]
    data = {}
    for model in models:
        d = yearly[yearly['model'] == model].sort_values('sample_id').reset_index(drop=True)
        if not d['sample_id'].equals(first['sample_id']) or not d['label'].equals(first['label']):
            raise AssertionError('Bootstrap methods do not have identical labelled sample support.')
        scores = d['score'] if model in nonprobabilistic else d['probability']
        data[model] = (d['label'].to_numpy(int), d['probability'].to_numpy(float),
                       d['prediction'].to_numpy(int), scores.to_numpy(float))
    rng = np.random.default_rng(int(config['seed']) + year * 1009)
    values = {m: {k: [] for k in CI_METRICS} for m in models}
    for _ in range(reps):
        selected = rng.integers(0, len(partitions), len(partitions))
        idx = np.concatenate([partitions[i] for i in selected])
        # Every method uses the exact same cluster resample; retain both classes.
        if np.unique(data[models[0]][0][idx]).size < 2:
            continue
        for model, (y, p, pred, score) in data.items():
            metrics = _binary_metrics(y[idx], p[idx], pred[idx], score=score[idx],
                                      probabilistic=model not in nonprobabilistic)
            for key in CI_METRICS:
                if np.isfinite(metrics[key]):
                    values[model][key].append(metrics[key])
    minimum_valid = max(10, int(math.ceil(0.8 * reps)))
    rows = []
    for model in models:
        for metric in CI_METRICS:
            vals = values[model][metric]
            enough = len(vals) >= minimum_valid
            lo, hi = np.quantile(vals, [0.025, 0.975]) if enough else (np.nan, np.nan)
            status = 'ok_conditional' if enough else 'too_few_valid_draws'
            if model in nonprobabilistic and metric in probability_metrics:
                status = 'not_applicable_to_index'
            rows.append({**base, 'model': model, 'metric': metric, 'ci_low': lo,
                         'ci_high': hi, 'n_valid': len(vals),
                         'status': status})
    return rows


def _annual_plots(yearly, models, out_dir, config):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    paths = []
    year = int(yearly['year'].iloc[0])
    dpi = int(config['report_dpi'])
    nonprobabilistic = set(config.get('nonprobabilistic_models', []))
    with mpl.rc_context(_style()):
        # ROC and PR are annual: no pooling of different annual models here.
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
        any_curves = False
        for model in models:
            d = yearly[yearly['model'] == model]
            y = d['label'].to_numpy(int)
            p = d['score' if model in nonprobabilistic else 'probability'].to_numpy(float)
            if np.unique(y).size < 2:
                continue
            color = COLORS.get(model)
            fpr, tpr, _ = roc_curve(y, p)
            pre, rec, _ = precision_recall_curve(y, p)
            axes[0].plot(fpr, tpr, lw=1.4, color=color,
                         label=f'{model} (AUC={roc_auc_score(y,p):.3f})')
            axes[1].plot(rec, pre, lw=1.4, color=color,
                         label=f'{model} (AP={average_precision_score(y,p):.3f})')
            any_curves = True
        if any_curves:
            prevalence = float(yearly[yearly['model'] == models[0]]['label'].mean())
            axes[0].plot([0, 1], [0, 1], '--', color='#999999', lw=0.8)
            axes[1].axhline(prevalence, ls='--', color='#999999', lw=0.8,
                           label=f'Sample prevalence ({prevalence:.2f})')
            for ax in axes:
                ax.set(xlim=(0, 1), ylim=(0, 1.02))
                ax.grid(alpha=0.15)
                add_legend(ax, preferred='lower right' if ax is axes[0] else 'lower left',
                           dock_title='ROC curves' if ax is axes[0] else 'Precision–recall curves')
            axes[0].set(xlabel='False-positive rate', ylabel='True-positive rate')
            axes[1].set(xlabel='Recall (water)', ylabel='Precision (water)')
            fig.suptitle(f'{year}: repeated spatial out-of-fold predictions', y=1.02)
            fig.tight_layout()
            paths += _save_figure(fig, out_dir / f'ROC_PR_{year}', dpi)
        else:
            plt.close(fig)
        # Confusion matrices show counts plus within-reference-class fractions.
        ncols = min(3, len(models))
        nrows = int(math.ceil(len(models) / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.7 * nrows), squeeze=False)
        for ax, model in zip(axs.flat, models):
            d = yearly[yearly['model'] == model]
            y, pred = d['label'].to_numpy(int), d['prediction'].to_numpy(int)
            cm = np.bincount(y * 2 + pred, minlength=4).reshape(2, 2)
            rates = np.divide(cm, cm.sum(axis=1, keepdims=True),
                              out=np.zeros((2, 2), float), where=cm.sum(axis=1, keepdims=True) != 0)
            ax.imshow(rates, vmin=0, vmax=1, cmap='Blues')
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f'{cm[i,j]}\n({rates[i,j]:.1%})', ha='center', va='center',
                            color='white' if rates[i,j] > 0.55 else 'black', fontsize=10)
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Land', 'Water'],
                   yticklabels=['Land', 'Water'], xlabel='Outer-test prediction',
                   ylabel='Reference', title=model)
        for ax in list(axs.flat)[len(models):]:
            ax.set_visible(False)
        fig.suptitle(f'{year}: common-support confusion matrices', y=1.01)
        fig.tight_layout()
        paths += _save_figure(fig, out_dir / f'Confusion_{year}', dpi)
        # Equal-width, five-bin reliability plot matches the reported ECE.
        fig, ax = plt.subplots(figsize=(4.8, 4.1))
        ax.plot([0, 1], [0, 1], '--', color='#999999', lw=0.9, label='Perfect calibration')
        for model in models:
            if model in nonprobabilistic:
                continue
            d = yearly[yearly['model'] == model]
            cal = pd.DataFrame(_calibration_rows(d['label'], d['probability']))
            ax.plot(cal['mean_probability'], cal['observed_water_fraction'], 'o-', ms=4,
                    lw=1.2, color=COLORS.get(model), label=model)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean predicted water probability',
               ylabel='Observed water fraction in labelled samples', title=f'{year}: five-bin calibration')
        ax.grid(alpha=0.15)
        add_legend(ax)
        fig.tight_layout()
        if set(models) - nonprobabilistic:
            paths += _save_figure(fig, out_dir / f'Calibration_{year}', dpi)
        else:
            plt.close(fig)
        # Descriptive locations of untouched-test errors in metric coordinates.
        model = config.get('spatial_plot_model', 'SpatialStack')
        if model not in models:
            model = models[0]
        d = yearly[yearly['model'] == model]
        fig, ax = plt.subplots(figsize=(4.5, 6.4))
        for truth, pred, label, color, marker in [
                (0, 0, 'Correct land', '#999999', '.'),
                (1, 1, 'Correct water', '#0072B2', '.'),
                (0, 1, 'Land classified as water', '#D55E00', 'x'),
                (1, 0, 'Water classified as land', '#E69F00', '+')]:
            take = (d['label'] == truth) & (d['prediction'] == pred)
            ax.scatter(d.loc[take, 'x_m'], d.loc[take, 'y_m'], color=color,
                       marker=marker, s=18 if marker in ['x', '+'] else 10,
                       alpha=0.8, linewidths=0.8, label=f'{label} (n={int(take.sum())})')
        ax.set(xlabel='Easting (m; EPSG:32649)', ylabel='Northing (m; EPSG:32649)',
               title=f'{year}: {model} spatial OOF errors')
        ax.set_aspect('equal', adjustable='datalim')
        ax.ticklabel_format(style='plain', useOffset=False)
        ax.tick_params(axis='x', rotation=30)
        add_legend(ax)
        ax.grid(alpha=0.15)
        fig.tight_layout()
        paths += _save_figure(fig, out_dir / f'Spatial_OOF_{year}_{_safe_name(model)}', dpi)
    return paths


def _summary_plot(metrics, models, out_dir, config):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    with mpl.rc_context(_style()):
        fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.2), sharex=True)
        for ax, key, label in zip(axs.flat, ['ROC_AUC', 'BA', 'F1_water', 'Brier'],
                                  ['ROC AUC', 'Balanced accuracy', 'Water F1', 'Brier score (lower is better)']):
            for model in models:
                d = metrics[metrics['model'] == model].sort_values('year')
                ax.plot(d['year'], d[key], marker='o', ms=3, lw=1.2,
                        color=COLORS.get(model), label=model)
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
            ax.tick_params(axis='x', rotation=45)
            if key != 'Brier':
                ax.set_ylim(0, 1.02)
            else:
                ax.set_ylim(bottom=0)
        for ax in axs[-1]:
            ax.set_xlabel('Reference and image year')
        years = sorted(metrics['year'].unique())
        for ax in axs.flat:
            ax.set_xticks(years[::max(1, int(math.ceil(len(years) / 9)))])
            ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        handles, labels = axs[0, 0].get_legend_handles_labels()
        add_shared_legend(fig, handles, labels, ncol=min(5, len(models)))
        fig.suptitle('Annual repeated spatial out-of-fold performance', y=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        return _save_figure(fig, out_dir / 'Annual_OOF_performance', int(config['report_dpi']))


def build_accuracy(oof, out_dir, config=None):
    """Save annual paired accuracy tables and figures; return frames and paths.

    ``oof`` must be the long, repeat-level output of hanriver_ml.fit_year.
    Config keys: bootstrap_reps (0 disables; otherwise >=10),
    min_bootstrap_groups>=2 (default6), report_dpi, make_plots,
    report_models (optional exact list), spatial_plot_model, seed.
    For fixed spectral indices supply nonprobabilistic_models and optionally
    nonprobabilistic_thresholds (default raw index cutoff 0). Their score column
    is required; a bounded placeholder in input probability is not treated as
    a probability, and is renamed bounded_score in reported aggregated tables.
    """
    c = dict(DEFAULTS)
    c.update(config or {})
    for key in ['bootstrap_reps', 'min_bootstrap_groups', 'report_dpi', 'seed']:
        if int(c[key]) != c[key]:
            raise ValueError(f'{key} must be an integer.')
        c[key] = int(c[key])
    if c['bootstrap_reps'] != 0 and c['bootstrap_reps'] < 10:
        raise ValueError('bootstrap_reps must be 0 or at least 10.')
    if c['min_bootstrap_groups'] < 2 or c['report_dpi'] < 72:
        raise ValueError('min_bootstrap_groups>=2 and report_dpi>=72 are required.')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    aggregated = aggregate_oof(oof)
    nonprobabilistic = set(c.get('nonprobabilistic_models', []))
    index_cutoffs = c.get('nonprobabilistic_thresholds') or {}
    aggregated['decision_scale'] = 'calibrated_probability'
    for model in nonprobabilistic:
        take = aggregated['model'].eq(model)
        if not take.any():
            continue
        if 'score' not in aggregated or not np.isfinite(aggregated.loc[take, 'score']).all():
            raise ValueError(f'Nonprobabilistic method {model} needs finite raw index scores.')
        cutoff = float(index_cutoffs.get(model, 0.0))
        if not np.isfinite(cutoff):
            raise ValueError(f'Index cutoff is not finite for {model}.')
        aggregated.loc[take, 'bounded_score'] = aggregated.loc[take, 'probability']
        aggregated.loc[take, 'probability'] = np.nan
        aggregated.loc[take, 'threshold'] = cutoff
        aggregated.loc[take, 'prediction'] = (
            aggregated.loc[take, 'score'] >= cutoff).astype(np.uint8)
        aggregated.loc[take, 'decision_scale'] = 'raw_index'
    models = list(c.get('report_models') or _ordered_models(aggregated['model']))
    if not models or len(set(models)) != len(models):
        raise ValueError('report_models must be a nonempty list without duplicates.')
    unknown = set(models) - set(aggregated['model'])
    if unknown:
        raise ValueError(f'Requested reporting methods are absent: {sorted(unknown)}')
    common, support = _common_support(aggregated, models)
    rows, calibrations, ci_rows, figure_paths = [], [], [], []
    for year, yearly in common.groupby('year', sort=True):
        for model in models:
            d = yearly[yearly['model'] == model]
            is_probability = model not in nonprobabilistic
            rank_score = d['probability'] if is_probability else d['score']
            metrics = _binary_metrics(d['label'], d['probability'], d['prediction'],
                                      score=rank_score, probabilistic=is_probability)
            rows.append({'year': int(year), 'model': model,
                         'decision_scale': 'calibrated_probability' if is_probability else 'raw_index',
                         'n_groups': int(d['group'].nunique()),
                         'n_repeats': int(d['n_repeats'].iloc[0]),
                         'threshold_mean': float(d['threshold'].mean()),
                         'threshold_min': float(d['threshold'].min()),
                         'threshold_max': float(d['threshold'].max()), **metrics})
            if is_probability:
                for row in _calibration_rows(d['label'], d['probability']):
                    calibrations.append({'year': int(year), 'model': model, **row})
        ci_rows.extend(_cluster_ci(yearly, models, c))
        if c['make_plots']:
            figure_paths.extend(_annual_plots(yearly, models, out_dir / 'figures', c))
    metrics = pd.DataFrame(rows)
    macro_rows = []
    for model in models:
        sub = metrics[metrics['model'] == model]
        row = {'model': model, 'n_years': len(sub), 'n_unique_year_samples': int(sub['n'].sum()),
               'aggregation': 'unweighted_mean_of_annual_common_support_metrics'}
        for key in RATE_METRICS:
            row[key] = float(sub[key].mean()) if sub[key].notna().any() else np.nan
            row[key + '_n_years'] = int(sub[key].notna().sum())
        macro_rows.append(row)
    macro = pd.DataFrame(macro_rows)
    pooled = []
    for model in models:
        d = common[common['model'] == model]
        is_probability = model not in nonprobabilistic
        rank_score = d['probability'] if is_probability else d['score']
        pooled.append({'model': model, 'interpretation': 'descriptive_only_pooled_annual_models',
                       **_binary_metrics(d['label'], d['probability'], d['prediction'],
                                         score=rank_score, probabilistic=is_probability)})
    pooled = pd.DataFrame(pooled)
    cis = pd.DataFrame(ci_rows)
    calibration = pd.DataFrame(calibrations)
    if c['make_plots']:
        figure_paths.extend(_summary_plot(metrics, models, out_dir / 'figures', c))
    paths = {
        'oof_unique': _atomic_csv(aggregated, out_dir / 'OOF_unique_samples.csv'),
        'oof_common_support': _atomic_csv(common, out_dir / 'OOF_common_support.csv'),
        'support_audit': _atomic_csv(support, out_dir / 'Common_support_audit.csv'),
        'yearly_metrics': _atomic_csv(metrics, out_dir / 'Accuracy_by_year.csv'),
        'macro_metrics': _atomic_csv(macro, out_dir / 'Accuracy_macro_equal_years.csv'),
        'pooled_descriptive_metrics': _atomic_csv(pooled, out_dir / 'Accuracy_pooled_DESCRIPTIVE.csv'),
        'conditional_ci': _atomic_csv(cis, out_dir / 'Accuracy_conditional_cluster_CI.csv'),
        'calibration_bins': _atomic_csv(calibration, out_dir / 'Calibration_bins_by_year.csv'),
        'figures': figure_paths,
    }
    notes = {
        'code_version': CODE_VERSION, 'methods': models, 'years': sorted(map(int, common['year'].unique())),
        'accuracy_source': 'untouched spatial outer-test predictions, not final deployment maps',
        'repeat_aggregation': 'one row per year/sample/model; average probabilities and training-only thresholds',
        'class_definition': {'0': 'land', '1': 'water'},
        'comparison_support': 'same labelled samples for all listed methods within each year',
        'macro': 'each available year receives equal weight; metric-specific year count is reported',
        'pooled': 'descriptive only; repeated sites across years and different annual models are not independent',
        'thresholds': 'chosen inside outer training data; never retuned on reported outer-test labels',
        'spectral_index_baselines': {'models': sorted(nonprobabilistic),
            'cutoffs': {m: float(index_cutoffs.get(m, 0.0)) for m in nonprobabilistic},
            'interpretation': 'fixed raw index cutoff; AUC/AP from raw index; no probability, Brier, LogLoss, ECE or calibration claim; bounded placeholders retained only as bounded_score'},
        'confidence_intervals': '95% percentile bootstrap of canonical spatial groups, conditional on saved OOF predictions; does not refit models, represent full training uncertainty, or correct label error',
        'bootstrap_config': {k: c[k] for k in ['bootstrap_reps', 'min_bootstrap_groups', 'seed']},
        'canonical_groups': 'groups from smallest repeat number, which is the unshifted grid under ML defaults',
        'ECE': 'five equal-width probability bins; exploratory and dependent on labelled sample distribution',
        'probability_scope': 'calibration is to the labelled sample distribution; sampling design does not establish landscape water prevalence',
        'undefined_metrics': 'AUC/AP/BA absent with one true class; kappa absent if expected agreement=1; zero predicted positives gives water precision=0',
        'claim_limit': 'These point metrics are not design-based estimates of map-wide accuracy or area-adjusted water extent.',
    }
    paths['method_notes'] = _atomic_json(notes, out_dir / 'Accuracy_method_notes.json')
    return {'metrics': metrics, 'macro_metrics': macro, 'pooled_metrics': pooled,
            'conditional_ci': cis, 'calibration': calibration, 'oof_unique': aggregated,
            'oof_common': common, 'support_audit': support, 'paths': paths}


def _swarm_offsets(values, rng, bins=35):
    """Compact symmetric bin packing for a signed-value beeswarm."""
    values = np.asarray(values, float)
    if np.ptp(values) <= 1e-15:
        group = np.zeros(len(values), int)
    else:
        group = np.minimum(((values - values.min()) / np.ptp(values) * bins).astype(int), bins - 1)
    offset = np.zeros(len(values), float)
    biggest = max(np.bincount(group).max(), 1)
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        rng.shuffle(idx)
        ranks = np.arange(len(idx))
        packed = np.where(ranks % 2, (ranks + 1) // 2, -(ranks // 2))
        offset[idx] = packed / max(biggest / 2, 1) * 0.31
    return offset


def shap_year(bundle, train_df, out_dir, config=None):
    """Native CatBoost signed SHAP for <=500 labelled samples by default.

    Explains the final refitted CatBoost raw margin for water, before sigmoid
    calibration. This is descriptive interpretation of the deployment model;
    it does not measure held-out accuracy and does not explain the stack or all
    pixels. Returns status, importance/per-sample frames and saved-file paths.
    """
    c = dict(DEFAULTS)
    c.update(config or {})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if 'CatBoost' not in bundle.get('models', {}):
        note = {'status': 'skipped', 'reason': 'CatBoost is not an enabled fitted model.'}
        path = _atomic_json(note, out_dir / 'SHAP_status.json')
        return {**note, 'paths': {'status': path}}
    from catboost import Pool
    model = bundle['models']['CatBoost']
    features = list(bundle['features'])
    d = pd.DataFrame(train_df).copy()
    missing = [f for f in features + ['sample_id', 'label'] if f not in d]
    if missing or d.empty:
        raise ValueError(f'SHAP input is empty or missing columns: {missing}')
    if d['sample_id'].isna().any() or d['sample_id'].astype(str).duplicated().any():
        raise ValueError('SHAP sample_id must be present and unique within the year.')
    if not d['label'].isin([0, 1]).all():
        raise ValueError('SHAP labels must be 0=land,1=water.')
    if list(model.classes_) != [0, 1]:
        raise ValueError('Native SHAP requires CatBoost classes [0,1], class 1=water.')
    if list(model.feature_names_) != features:
        raise ValueError('CatBoost model feature names/order differ from bundle features.')
    Xall = d.loc[:, features].astype(float)
    if not np.isfinite(Xall.to_numpy()).all():
        raise ValueError('SHAP predictors contain non-finite values.')
    if int(c['shap_max_samples']) != c['shap_max_samples']:
        raise ValueError('shap_max_samples must be an integer.')
    max_samples = int(c['shap_max_samples'])
    if max_samples < 1:
        raise ValueError('shap_max_samples must be positive.')
    year = int(bundle.get('year', d['year'].iloc[0] if 'year' in d else 0))
    if 'year' in d and not pd.to_numeric(d['year'], errors='raise').eq(year).all():
        raise ValueError('SHAP input points and fitted bundle must refer to the same year.')
    if bundle.get('sample_ids') is not None and not set(d['sample_id'].astype(str)).issubset(
            set(map(str, bundle['sample_ids']))):
        raise ValueError('SHAP input contains points outside the bundle training sample IDs.')
    selected = np.random.default_rng(int(c['seed']) + year).choice(
        len(d), size=min(max_samples, len(d)), replace=False)
    selected.sort()
    sample = d.iloc[selected].reset_index(drop=True)
    X = Xall.iloc[selected].reset_index(drop=True)
    threads = int(c['n_jobs'])
    if threads < 1 or threads != c['n_jobs']:
        raise ValueError('n_jobs must be a positive integer.')
    native = np.asarray(model.get_feature_importance(
        Pool(X), type='ShapValues', thread_count=threads), dtype=float)
    if native.shape != (len(X), len(features) + 1) or not np.isfinite(native).all():
        raise ValueError(f'Unexpected or non-finite native SHAP shape: {native.shape}')
    sv, base = native[:, :-1], native[:, -1]
    raw = np.asarray(model.predict(X, prediction_type='RawFormulaVal',
                                   thread_count=threads), dtype=float).reshape(-1)
    reconstructed = base + sv.sum(axis=1)
    np.testing.assert_allclose(reconstructed, raw, rtol=1e-6, atol=1e-6,
                               err_msg='Native SHAP additivity failed on CatBoost raw-margin scale.')
    keep = [k for k in ['sample_id', 'year', 'label', 'x_m', 'y_m'] if k in sample]
    per_sample = sample[keep].copy()
    per_sample['base_raw_margin'] = base
    per_sample['model_raw_margin'] = raw
    per_sample['shap_sum'] = sv.sum(axis=1)
    per_sample['additivity_residual'] = reconstructed - raw
    for j, feature in enumerate(features):
        per_sample['Value__' + feature] = X[feature].to_numpy()
        per_sample['SHAP__' + feature] = sv[:, j]
    mean_abs = np.abs(sv).mean(axis=0)
    importance = pd.DataFrame({
        'year': year, 'model': 'CatBoost', 'feature': features, 'n_explained': len(X),
        'mean_abs_SHAP_raw_margin': mean_abs,
        'normalized_mean_abs_SHAP': mean_abs / max(float(mean_abs.sum()), 1e-15),
        'mean_signed_SHAP': sv.mean(axis=0), 'median_signed_SHAP': np.median(sv, axis=0),
        'q05_signed_SHAP': np.quantile(sv, 0.05, axis=0),
        'q95_signed_SHAP': np.quantile(sv, 0.95, axis=0),
        'positive_SHAP_fraction': (sv > 0).mean(axis=0),
        'negative_SHAP_fraction': (sv < 0).mean(axis=0),
        'scale': 'CatBoost raw margin for water; before calibration'
    }).sort_values('mean_abs_SHAP_raw_margin', ascending=False).reset_index(drop=True)
    qc = {
        'year': year, 'model': 'CatBoost', 'n_training': len(d), 'n_explained': len(X),
        'n_features': len(features), 'feature_order': features,
        'n_land_explained': int((sample['label'] == 0).sum()),
        'n_water_explained': int((sample['label'] == 1).sum()),
        'method': 'CatBoost native TreeSHAP; no external reference_data',
        'scope': 'sampled labelled locations; final refitted model; descriptive explanation',
        'scale': 'RawFormulaVal for water, before probability calibration',
        'explains_calibrated_probability': False, 'explains_spatial_stack': False,
        'explains_all_pixels': False, 'model_refitted_by_this_function': False,
        'additivity_passed': True,
        'max_abs_additivity_residual': float(np.max(np.abs(reconstructed - raw))),
        'model_fingerprint': bundle.get('fingerprint'), 'seed': int(c['seed']) + year,
    }
    paths = {'per_sample': _atomic_csv(per_sample, out_dir / f'SHAP_CatBoost_signed_{year}.csv'),
             'importance': _atomic_csv(importance, out_dir / f'SHAP_CatBoost_importance_{year}.csv'),
             'quality': _atomic_json(qc, out_dir / f'SHAP_CatBoost_QA_{year}.json')}
    if c['make_plots']:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        order = np.argsort(mean_abs)
        rng = np.random.default_rng(int(c['seed']) + year)
        with mpl.rc_context(_style()):
            fig, ax = plt.subplots(figsize=(7.8, max(4.5, 0.36 * len(features) + 1.3)))
            artist = None
            for row, j in enumerate(order):
                values = X.iloc[:, j].to_numpy(float)
                low, high = np.quantile(values, [0.05, 0.95])
                color = np.clip((values - low) / (high - low), 0, 1) if high > low else np.full(len(X), 0.5)
                artist = ax.scatter(sv[:, j], row + _swarm_offsets(sv[:, j], rng),
                                    c=color, cmap='coolwarm', vmin=0, vmax=1,
                                    s=9, alpha=0.7, edgecolors='none', rasterized=True)
                ax.axhline(row, color='#DDDDDD', lw=0.4, zorder=0)
            ax.axvline(0, color='#777777', lw=0.8, zorder=0)
            ax.set(yticks=range(len(features)), yticklabels=[features[j] for j in order],
                   xlabel='SHAP value (CatBoost raw margin for water)',
                   title=f'{year}: native TreeSHAP at {len(X)} labelled locations')
            cb = fig.colorbar(artist, ax=ax, pad=0.025, fraction=0.03)
            cb.set_ticks([0, 1], labels=['Low', 'High'])
            cb.set_label('Predictor value (within feature)')
            fig.tight_layout()
            paths['beeswarm'] = _save_figure(fig, out_dir / f'SHAP_CatBoost_beeswarm_{year}', int(c['report_dpi']))
            fig, ax = plt.subplots(figsize=(6.3, max(4.0, 0.31 * len(features) + 1.0)))
            ax.barh([features[j] for j in order], mean_abs[order], color=COLORS['CatBoost'])
            ax.set(xlabel='Mean absolute SHAP value (raw margin)', title=f'{year}: CatBoost feature importance')
            ax.grid(axis='x', alpha=0.2)
            fig.tight_layout()
            paths['importance_figure'] = _save_figure(fig, out_dir / f'SHAP_CatBoost_mean_absolute_{year}', int(c['report_dpi']))
    return {'status': 'ok', 'year': year, 'importance': importance,
            'per_sample': per_sample, 'quality': qc, 'paths': paths}


__all__ = ['CODE_VERSION', 'DEFAULTS', 'aggregate_oof', 'build_accuracy', 'shap_year']
