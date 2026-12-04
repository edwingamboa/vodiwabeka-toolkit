# Ported unchanged from the research code of "Reading the Signals of Aeration"
# (pdm_aeration_wwtps/evaluation.py, commit c84de0c).
"""Evaluate frozen recursive forecasts on a complete, explicitly aligned timeline."""
import numpy as np
import pandas as pd

MODEL_COLUMNS = {
    'single_stage': 'pred_regressor', 'two_stage_default': 'pred_default',
    'two_stage_tuned': 'pred_tuned', 'oracle': 'pred_oracle',
    'persistence': 'pred_persistence', 'seasonal_naive': 'pred_seasonal_naive',
}


def transition_mask(state, radius=4):
    """Mark ±radius samples around switches, using the full observed timeline.

    A switch is located at the first sample in its new state. The first observed
    sample is not a switch. These retrospective labels are evaluation-only.
    """
    changed = state.ne(state.shift())
    changed.iloc[0] = False
    return changed.rolling(2 * radius + 1, center=True, min_periods=1).max().astype(bool)


def build_evaluation_frame(data, regression, probabilities, *, test_after,
                           threshold, steps=8, seasonal_lag=96,
                           observed_targets=None, observed_states=None):
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError('Data index must be unique and sorted.')
    if not (data.index.to_series().diff().dropna() == pd.Timedelta(minutes=15)).all():
        raise ValueError('Data timeline must be regular at 15 minutes.')
    cols = sorted(c for c in data if c.startswith('compressor_') and c.endswith('_power_proxy'))
    expected = data.index[data.index > pd.Timestamp(test_after)]
    if not cols or expected.empty:
        raise ValueError('No compressor targets or test timestamps.')
    if set(regression['level']) != set(cols):
        raise ValueError('Unexpected or missing regressor levels.')
    if set(probabilities['level']) != {c.replace('_power_proxy', '_is_on') for c in cols}:
        raise ValueError('Unexpected or missing classifier levels.')
    positions = data.index.get_indexer(expected)
    first = positions[0]
    origins = first + ((positions - first) // steps) * steps - 1
    if origins.min() < 0 or (positions - seasonal_lag).min() < 0:
        raise ValueError('Insufficient observed history for naive forecasts.')
    horizons = positions - origins
    folds = (positions - first) // steps
    if ((positions - seasonal_lag) > origins).any():
        raise ValueError('Seasonal reference is not available at forecast origin.')
    frames = []
    for col in cols:
        state_col = col.replace('_power_proxy', '_is_on')
        reg = regression.loc[regression['level'] == col].sort_index()
        prob = probabilities.loc[probabilities['level'] == state_col].sort_index()
        for name, frame in [('regressor', reg), ('classifier', prob)]:
            if not frame.index.is_unique or not frame.index.equals(expected):
                raise ValueError(f'{name} coverage differs for {col}; no intersections allowed.')
            if not np.array_equal(frame['fold'].to_numpy(), folds):
                raise ValueError(f'{name} fold schedule differs for {col}.')
        state = data[state_col]
        if not state.isin([0, 1]).all():
            raise ValueError(f'Invalid state labels for {col}.')
        y = data.loc[expected, col].to_numpy()
        s = state.loc[expected].to_numpy(dtype=int)
        raw = reg['pred_power'].to_numpy()
        p = prob['pred_on_prob'].to_numpy()
        if not np.isfinite(np.concatenate([y, raw, p, data[col].to_numpy()])).all():
            raise ValueError(f'Nonfinite target or prediction for {col}.')
        if (y < 0).any() or (y[s == 0] != 0).any() or ((p < 0) | (p > 1)).any():
            raise ValueError(f'Invalid proxy/state/probability for {col}.')
        r = np.maximum(raw, 0)
        pred_state = (p >= threshold).astype(int)
        def observation_flags(mask, label):
            if mask is None:
                return np.ones(len(expected), dtype=bool)
            flags = mask[label].reindex(expected)
            if flags.isna().any() or not flags.isin([True, False]).all():
                raise ValueError(f'Incomplete observation mask for {label}.')
            return flags.to_numpy(dtype=bool)
        target_known = observation_flags(observed_targets, col)
        state_known = observation_flags(observed_states, state_col)
        on_mean = float(y[(s == 1) & target_known].mean()) if ((s == 1) & target_known).any() else np.nan
        out = pd.DataFrame({
            'compressor': col, 'origin': data.index[origins], 'timestamp': expected,
            'horizon': horizons, 'fold': folds, 'true_state': s, 'target': y,
            'pred_regressor_raw': raw, 'pred_regressor': r, 'probability_on': p,
            'pred_state': pred_state, 'pred_default': r * (p >= 0.5),
            'pred_tuned': r * pred_state, 'pred_oracle': r * s,
            'pred_persistence': data[col].iloc[origins].to_numpy(),
            'pred_seasonal_naive': data[col].iloc[positions - seasonal_lag].to_numpy(),
            'mean_on_test': on_mean, 'target_observed': target_known, 'state_observed': state_known,
        })
        for radius in (4, 8):
            transition = transition_mask(state, radius).loc[expected].to_numpy()
            out[f'regime_{radius}'] = np.where(transition, 'transition', np.where(s == 1, 'steady_on', 'steady_off'))
        out['false_positive'] = (s == 0) & (pred_state == 1)
        out['false_negative'] = (s == 1) & (pred_state == 0)
        out['oracle_error_difference'] = np.abs(y - out['pred_tuned']) - np.abs(y - out['pred_oracle'])
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def metrics(frame, prediction):
    frame = frame.loc[frame.target_observed] if 'target_observed' in frame else frame
    y = frame['target'].to_numpy()
    error = y - frame[prediction].to_numpy()
    denominator = np.square(y - y.mean()).sum()
    on = frame.loc[frame['true_state'] == 1, 'target']
    scale = float(on.mean()) if len(on) else np.nan
    mae = float(np.abs(error).mean())
    pers = float(np.abs(y - frame['pred_persistence'].to_numpy()).mean())
    return {'n': len(frame), 'on_count': len(on), 'mean_on_test': scale,
            'mae': mae, 'rmse': float(np.sqrt(np.square(error).mean())),
            'r2': float(1 - np.square(error).sum() / denominator) if denominator > 0 else np.nan,
            'nmae_pct': 100 * mae / scale if scale > 0 else np.nan,
            'skill_vs_persistence': 1 - mae / pers if pers > 0 else np.nan}


def metric_tables(frame):
    rows, horizons = [], []
    groups = [('pooled', frame), *frame.groupby('compressor', sort=True)]
    for label, group in groups:
        for model, prediction in MODEL_COLUMNS.items():
            rows.append({'compressor': label, 'model': model, **metrics(group, prediction)})
    for h, group in frame.groupby('horizon'):
        for model, prediction in MODEL_COLUMNS.items():
            horizons.append({'horizon': int(h), 'model': model, **metrics(group, prediction)})
    table = pd.DataFrame(rows)
    # Macro metrics are means of per-unit metrics, explicitly separate from pooled.
    macro = table.loc[table.compressor != 'pooled'].groupby('model')[['mae', 'rmse', 'r2', 'nmae_pct', 'skill_vs_persistence']].mean().reset_index()
    macro.insert(0, 'aggregation', 'macro_mean_of_per_compressor_metrics')
    return table, macro, pd.DataFrame(horizons)


def regime_table(frame):
    if 'target_observed' in frame:
        frame = frame.loc[frame.target_observed & frame.state_observed]
    rows = []
    for radius in (4, 8):
        for unit, population in [('pooled', frame), *frame.groupby('compressor', sort=True)]:
            total_error = np.abs(population.target - population.pred_tuned).sum()
            total_gap = population.oracle_error_difference.sum()
            for regime, group in population.groupby(f'regime_{radius}'):
                rows.append({
                    'radius_steps': radius, 'compressor': unit, 'regime': regime, 'n': len(group),
                    'share_pct': 100 * len(group) / len(population),
                    **{f'mae_{model}': float(np.abs(group.target - group[prediction]).mean())
                       for model, prediction in MODEL_COLUMNS.items()},
                    'pipeline_absolute_error_sum': float(np.abs(group.target - group.pred_tuned).sum()),
                    'error_share_pct': 100 * np.abs(group.target - group.pred_tuned).sum() / total_error if total_error else np.nan,
                    'false_positives': int(group.false_positive.sum()), 'false_negatives': int(group.false_negative.sum()),
                    'oracle_gap_sum': float(group.oracle_error_difference.sum()),
                    'gap_share_pct': 100 * group.oracle_error_difference.sum() / total_gap if total_gap else np.nan,
                })
    return pd.DataFrame(rows)


def oracle_table(frame):
    if 'target_observed' in frame:
        frame = frame.loc[frame.target_observed & frame.state_observed]
    rows = []
    for unit, group in [('pooled', frame), *frame.groupby('compressor', sort=True)]:
        gap_sum = group.oracle_error_difference.sum()
        for name in ('false_positive', 'false_negative'):
            subset = group.loc[group[name]]
            contribution = subset.oracle_error_difference.sum()
            rows.append({'compressor': unit, 'event': name, 'n': len(subset),
                         'mean_target': float(subset.target.mean()),
                         'mean_regressor_prediction': float(subset.pred_regressor.mean()),
                         'mean_absolute_pipeline_error': float(np.abs(subset.target - subset.pred_tuned).mean()),
                         'mean_increment_vs_oracle': float(subset.oracle_error_difference.mean()),
                         'increment_sum': float(contribution),
                         'gap_share_pct': 100 * contribution / gap_sum if gap_sum else np.nan,
                         'negative_increment_count': int((subset.oracle_error_difference < 0).sum()),
                         'events_in_transition_4': int(subset.regime_4.eq('transition').sum())})
    return pd.DataFrame(rows)


def classification_table(frame):
    rows = []
    for unit, group in [('pooled', frame), *frame.groupby('compressor', sort=True)]:
        if 'state_observed' in group:
            group = group.loc[group.state_observed]
        for model, predicted in [('two_stage_default', group.probability_on.ge(0.5)),
                                 ('two_stage_tuned', group.pred_state.eq(1))]:
            true = group.true_state.eq(1)
            tp, tn = int((true & predicted).sum()), int((~true & ~predicted).sum())
            fp, fn = int((~true & predicted).sum()), int((true & ~predicted).sum())
            rows.append({'compressor': unit, 'model': model, 'true_positives': tp, 'true_negatives': tn,
                         'false_positives': fp, 'false_negatives': fn,
                         'precision': tp / (tp + fp) if tp + fp else 0.0,
                         'recall': tp / (tp + fn) if tp + fn else 0.0,
                         'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0})
    return pd.DataFrame(rows)
