"""Compare MELD-CNN, Hoque (Delta), and Hoque (Raw) on the shared scenarios.

Window metrics exclude windows whose centres are within 0.5 s of the onset.
Windows without a decision count as normal in all-cohort metrics, while
decided-only rates (`false_alarm_decided`, `recall_decided`) and
`decision_coverage` are exported alongside them. Event metrics require runs
of three contiguous fault predictions (reset across sample-index gaps),
reject pre-onset false alarms that remain latched across the onset, and
measure confirmation delay to the third confirming window (plus first-flag
delay to the first window in the confirming run) from the later of onset
and crop start.
Run: python compare.py  ->  outputs/mmd_no_warmup/comparison/
"""
from pathlib import Path

import numpy as np
import pandas as pd

from make_scenarios import FAULT_CROPS

HERE = Path(__file__).resolve().parent
RUN_DIR = HERE / 'outputs' / 'mmd_no_warmup'
MODELS = {
    'MELD-CNN': RUN_DIR / 'MELD-CNN/scenarios',
    'Hoque (Delta)': RUN_DIR / 'Hoque/binary_delta/scenarios',
    'Hoque (Raw)': RUN_DIR / 'Hoque/binary_raw/scenarios',
}
OUTPUT = RUN_DIR / 'comparison'
K = 3
WINDOW_STRIDE = 200
EARLY = tuple(FAULT_CROPS)


def model_paths(run_dir):
    paths = {name: run_dir / path.relative_to(RUN_DIR) for name, path in MODELS.items()}
    legacy = run_dir / 'E1/scenarios'
    if not paths['MELD-CNN'].is_dir() and legacy.is_dir():
        paths['MELD-CNN'] = legacy
    return paths


def load(models=None):
    models = model_paths(RUN_DIR) if models is None else models
    frames = []
    for model, root in models.items():
        paths = sorted(root.glob('*/seed_*.csv.gz'))
        if not paths:
            raise FileNotFoundError(f'{model}: no scenario predictions in {root}. See main-detection/README.md.')
        for path in paths:
            f = pd.read_csv(path, usecols=['piece', 'scenario', 'recording', 'right_sample_index', 'time_since_start',
                                           'onset_since_start', 'label', 'near_onset', 'decided', 'p_fault'])
            frames.append(f.assign(model=model, direction=path.parent.name, seed=int(path.stem.split('_')[1].split('.')[0])))
    w = pd.concat(frames, ignore_index=True)
    w['pred'] = (w.decided & (w.p_fault >= .5)).astype(int)
    runs = w[['model', 'direction', 'seed']].drop_duplicates()
    coverage = runs.groupby(['direction', 'seed']).model.nunique()
    if not coverage.eq(len(models)).all():
        raise ValueError('Scenario predictions must cover the same directions and seeds for all models.')
    # Compare the same windows, labels, and onset exclusions for every model.
    keys = ['direction', 'piece', 'right_sample_index']
    ref = None
    for (model, seed), g in w.groupby(['model', 'seed']):
        cohort = g[keys + ['label', 'near_onset']].sort_values(keys).reset_index(drop=True)
        if ref is None:
            ref = cohort
        pd.testing.assert_frame_equal(cohort, ref, check_dtype=False)
    return w.sort_values(['model', 'direction', 'seed', 'piece', 'right_sample_index']).reset_index(drop=True)


def confirmations(mask, right_indices, k=K, stride=WINDOW_STRIDE):
    """Indices of the k-th confirming windows, resetting runs across sample-index gaps."""
    mask = np.asarray(mask, dtype=bool)
    right = np.asarray(right_indices, dtype=np.int64)
    if k <= 0:
        raise ValueError('k must be positive.')
    if len(mask) < k:
        return np.empty(0, dtype=np.intp)
    confirmed = mask.copy()
    for lag in range(1, k):
        confirmed[lag:] &= mask[:-lag] & (right[lag:] - right[:-lag] == lag * stride)
    confirmed[:k - 1] = False
    return np.flatnonzero(confirmed)


def straddles_pre_onset_alarm(first_confirm_idx, normal_mask, pred_mask, right_indices, k=K, stride=WINDOW_STRIDE):
    """Return True iff the confirming post-onset run continues a contiguous >=k pre-onset false alarm."""
    normal = np.asarray(normal_mask, dtype=bool)
    pred = np.asarray(pred_mask, dtype=bool)
    right = np.asarray(right_indices, dtype=np.int64)
    run_start = int(first_confirm_idx) - (k - 1)
    if run_start <= 0:
        return False
    streak = 0
    j = run_start
    while j > 0:
        if right[j] - right[j - 1] != stride:
            break
        if not (normal[j - 1] and pred[j - 1]):
            break
        streak += 1
        if streak >= k:
            return True
        j -= 1
    return False


def events(w):
    rows = []
    for (model, direction, seed, piece), g in w.groupby(['model', 'direction', 'seed', 'piece'], sort=False):
        if not g.right_sample_index.is_monotonic_increasing:
            g = g.sort_values('right_sample_index')
        time = g.time_since_start.to_numpy(dtype=float)
        right = g.right_sample_index.to_numpy(dtype=np.int64)
        pred = g.pred.to_numpy(dtype=bool)
        onset = g.onset_since_start.iloc[0]
        healthy = bool(np.isnan(onset))
        ref = 0.0 if healthy else max(float(onset), 0.0)
        normal = np.ones(len(time), dtype=bool) if healthy else (time < ref)
        fault = ~normal
        normal_alarms = confirmations(normal & pred, right)
        false_alarm = bool(normal_alarms.size)
        row = dict(
            model=model,
            direction=direction,
            seed=seed,
            piece=piece,
            scenario=g.scenario.iloc[0],
            recording=g.recording.iloc[0],
            false_alarm=false_alarm,
            has_before=bool(normal.any()),
        )
        if not healthy:
            fault_alarms = confirmations(fault & pred, right)
            straddled = bool(
                fault_alarms.size
                and straddles_pre_onset_alarm(int(fault_alarms[0]), normal, pred, right)
            )
            detected = bool(fault_alarms.size and not straddled)
            confirm_delay = float(time[fault_alarms[0]] - ref) if detected else np.nan
            first_flag_delay = float(time[fault_alarms[0] - (K - 1)] - ref) if detected else np.nan
            row.update(
                detected=detected,
                straddled_false_alarm=straddled,
                clean_detected=bool(detected and not false_alarm),
                confirmation_delay_s=confirm_delay,
                first_flag_delay_s=first_flag_delay,
            )
        else:
            row.update(
                detected=None,
                straddled_false_alarm=None,
                clean_detected=None,
                confirmation_delay_s=np.nan,
                first_flag_delay_s=np.nan,
            )
        rows.append(row)
    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev
    return ev.astype({
        'detected': 'boolean',
        'straddled_false_alarm': 'boolean',
        'clean_detected': 'boolean',
    })


def window_metrics(w):
    v = w[~w.near_onset]
    rows = []
    for (model, direction, seed, scenario), g in v.groupby(['model', 'direction', 'seed', 'scenario']):
        y = g.label.to_numpy()
        p = g.pred.to_numpy()
        dec = g.decided.to_numpy(dtype=bool)
        tp = int(((y == 1) & (p == 1)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        fn = int(((y == 1) & (p == 0)).sum())
        normal_mask = y == 0
        fault_mask = y == 1
        dec_normal = normal_mask & dec
        dec_fault = fault_mask & dec
        rows.append(dict(
            model=model,
            direction=direction,
            seed=seed,
            scenario=scenario,
            f1=2 * tp / max(2 * tp + fp + fn, 1) if fault_mask.any() else np.nan,
            precision=tp / max(tp + fp, 1) if fault_mask.any() else np.nan,
            recall=float(p[fault_mask].mean()) if fault_mask.any() else np.nan,
            recall_decided=float(p[dec_fault].mean()) if dec_fault.any() else np.nan,
            false_alarm=float(p[normal_mask].mean()) if normal_mask.any() else np.nan,
            false_alarm_decided=float(p[dec_normal].mean()) if dec_normal.any() else np.nan,
            decision_coverage=float(dec.mean()) if len(dec) else np.nan,
        ))
    return pd.DataFrame(rows)


def write_healthy_window_metrics(w, out):
    normal = w.loc[w.scenario.eq('original') & w.label.eq(0)].copy()
    normal['decided_fp'] = normal.decided.astype(bool) & normal.pred.astype(bool)
    normal = pd.concat([
        normal.assign(scope='all_pre_onset'),
        normal.loc[~normal.near_onset].assign(scope='guard_0.5s'),
    ], ignore_index=True)
    normal['cohort'] = np.where(normal.recording.str.startswith('F0'), 'F0', 'prefault_F1_F2_F3_F5_F6_F7')
    by_seed = normal.groupby(['scope', 'direction', 'model', 'seed', 'cohort', 'recording'], as_index=False).agg(
        healthy_windows=('label', 'size'),
        decided_windows=('decided', 'sum'),
        false_positives=('pred', 'sum'),
        decided_false_positives=('decided_fp', 'sum'),
    )
    by_seed['false_positive_rate'] = by_seed.false_positives / by_seed.healthy_windows
    by_seed['false_alarm'] = by_seed.false_positive_rate
    by_seed['false_alarm_decided'] = (
        by_seed.decided_false_positives / by_seed.decided_windows.where(by_seed.decided_windows > 0)
    )
    by_seed['decision_coverage'] = by_seed.decided_windows / by_seed.healthy_windows
    by_seed.drop(columns=['decided_false_positives']).to_csv(
        out / 'healthy_fp_by_recording_and_seed.csv', index=False, float_format='%.8f'
    )

    combined = pd.concat([by_seed, by_seed.assign(cohort='all_healthy')], ignore_index=True)
    combined = pd.concat([combined, combined.assign(direction='both')], ignore_index=True)
    keys = ['scope', 'direction', 'model', 'cohort']
    count_columns = ['healthy_windows', 'decided_windows', 'false_positives', 'decided_false_positives']
    for file, groups in (
        ('healthy_fp_by_recording.csv', by_seed.groupby([*keys, 'recording'])),
        ('healthy_fp_summary.csv', combined.groupby(keys)),
    ):
        counts = groups[count_columns].sum()
        fpr = counts.false_positives / counts.healthy_windows
        fpr_decided = counts.decided_false_positives / counts.decided_windows.where(counts.decided_windows > 0)
        counts.drop(columns=['decided_false_positives']).assign(
            false_positive_rate=fpr,
            false_alarm=fpr,
            false_alarm_decided=fpr_decided,
            decision_coverage=counts.decided_windows / counts.healthy_windows,
            false_positives_per_seed=counts.false_positives / groups.seed.nunique(),
        ).to_csv(out / file, float_format='%.8f')


def main():
    w = load()
    ev = events(w)
    win = window_metrics(w)
    out = OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / 'events.csv', index=False)
    win.to_csv(out / 'windows_per_seed.csv', index=False)
    write_healthy_window_metrics(w, out)

    faults = ev[ev.detected.notna()]
    det = faults.groupby(['direction', 'scenario', 'model']).agg(
        detected=('detected', 'mean'),
        clean_detected=('clean_detected', 'mean'),
        straddled_false_alarm=('straddled_false_alarm', 'mean'),
        median_confirmation_delay_s=('confirmation_delay_s', 'median'),
        mean_confirmation_delay_s=('confirmation_delay_s', 'mean'),
        median_first_flag_delay_s=('first_flag_delay_s', 'median'),
    )
    fa = ev[ev.has_before].groupby(['direction', 'scenario', 'model']).false_alarm.mean().rename('false_alarm_events')
    event_summary = det.join(fa, how='outer').round(3)
    event_summary.to_csv(out / 'event_summary.csv')
    early_summary = faults[faults.scenario.isin(EARLY)].groupby(['direction', 'model']).agg(
        piece_seed_runs=('detected', 'size'),
        missed_fraction=('detected', lambda x: 1 - x.mean()),
        clean_detected_fraction=('clean_detected', 'mean'),
        straddled_false_alarm_fraction=('straddled_false_alarm', 'mean'),
        median_confirmation_delay_s=('confirmation_delay_s', 'median'),
        median_first_flag_delay_s=('first_flag_delay_s', 'median'),
        false_alarm_fraction=('false_alarm', 'mean'),
    )
    early_summary.round(6).to_csv(out / 'early_summary.csv')
    window_summary = win.groupby(['direction', 'scenario', 'model'])[
        ['f1', 'precision', 'recall', 'recall_decided', 'false_alarm', 'false_alarm_decided', 'decision_coverage']
    ].mean().round(3)
    window_summary.to_csv(out / 'window_summary.csv')

    pd.set_option('display.width', 250)
    print('cohort check: all models scored on identical windows and labels\n')
    print(event_summary.to_string(), '\n')
    print(window_summary.to_string(), '\n')


if __name__ == '__main__':
    main()
