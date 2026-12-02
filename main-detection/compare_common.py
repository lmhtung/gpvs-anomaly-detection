"""Score saved predictions on windows all three detectors can decide after 3 s.

Run python compare_common.py from main-detection. Outputs are written alongside
the monitoring-from-start results in outputs/mmd_no_warmup/comparison/, with a
common_ prefix. Event delay is measured to the centre of the third confirming
window (with first_flag_delay_s to the first confirming window) from the later
of the estimated onset and the common comparison start, rejecting pre-onset
false alarms that remain latched across the onset. The onset guard band applies
only to window metrics. Scenario early_le_2s pools the three early cuts.
"""

import numpy as np
import pandas as pd

import compare
from compare import WINDOW_STRIDE, confirmations, straddles_pre_onset_alarm

START = 3.0
WINDOW_KEYS = ['direction', 'seed', 'piece', 'right_sample_index']
SUMMARY_KEYS = ['direction', 'scenario', 'model']


def common_windows(predictions):
    if predictions.duplicated(['model', *WINDOW_KEYS]).any():
        raise ValueError('Each model must have one prediction row per window.')
    eligible = (
        predictions.time_since_start.ge(START)
        & predictions.decided
        & predictions.p_fault.notna()
    )
    keys = [predictions[column] for column in WINDOW_KEYS]
    shared = eligible.groupby(keys, sort=False).transform('all')
    return predictions.loc[shared]


def early_pool(frame):
    early = frame.loc[frame.scenario.isin(compare.EARLY)].assign(scenario='early_le_2s')
    return pd.concat([frame, early], ignore_index=True)


def common_events(common):
    rows = []
    for keys, part in common.groupby(['model', 'direction', 'seed', 'scenario', 'piece'], sort=False):
        model, direction, seed, scenario, piece = keys
        if not part.right_sample_index.is_monotonic_increasing:
            part = part.sort_values('right_sample_index')
        time = part.time_since_start.to_numpy(dtype=float)
        right = part.right_sample_index.to_numpy(dtype=np.int64)
        predicted_fault = part.pred.to_numpy(dtype=bool)
        onset = part.onset_since_start.iloc[0]
        healthy = bool(np.isnan(onset))
        ref = START if healthy else max(START, float(onset))
        normal = np.ones(len(time), dtype=bool) if healthy else time < onset
        fault = ~normal
        fault_alarms = confirmations(fault & predicted_fault, right)
        normal_alarms = confirmations(normal & predicted_fault, right)
        can_detect = confirmations(fault, right).size > 0
        can_false_alarm = confirmations(normal, right).size > 0
        straddled = bool(
            fault_alarms.size
            and straddles_pre_onset_alarm(int(fault_alarms[0]), normal, predicted_fault, right)
        )
        detected = bool(fault_alarms.size and not straddled) if can_detect else None
        false_alarm = bool(normal_alarms.size) if can_false_alarm else None
        clean_detected = bool(detected and not bool(normal_alarms.size)) if can_detect else None
        confirm_delay = float(time[fault_alarms[0]] - ref) if detected else np.nan
        first_flag_delay = float(time[fault_alarms[0] - (compare.K - 1)] - ref) if detected else np.nan
        rows.append(dict(
            model=model,
            direction=direction,
            seed=seed,
            scenario=scenario,
            piece=piece,
            recording=part.recording.iloc[0],
            n_windows=len(time),
            detected=detected,
            straddled_false_alarm=straddled if can_detect else None,
            false_alarm=false_alarm,
            clean_detected=clean_detected,
            confirmation_delay_s=confirm_delay,
            first_flag_delay_s=first_flag_delay,
        ))
    events = pd.DataFrame(rows)
    if events.empty:
        return events
    return events.astype({
        'detected': 'boolean',
        'straddled_false_alarm': 'boolean',
        'false_alarm': 'boolean',
        'clean_detected': 'boolean',
    })


def coverage(frame):
    # The input and common cohort each have the same window keys for every model.
    cohort = frame.drop_duplicates([*WINDOW_KEYS, 'scenario']).copy()
    cohort['normal_windows_scored'] = ~cohort.near_onset & cohort.label.eq(0)
    cohort['fault_windows_scored'] = ~cohort.near_onset & cohort.label.eq(1)
    return cohort.groupby(['direction', 'seed', 'scenario']).agg(
        pieces=('piece', 'nunique'), windows=('piece', 'size'),
        normal_windows_scored=('normal_windows_scored', 'sum'), fault_windows_scored=('fault_windows_scored', 'sum'),
    )


def main():
    predictions = compare.load()
    common = early_pool(common_windows(predictions))
    if common.empty:
        raise ValueError('No windows with a prediction from all models after the common start.')

    availability = coverage(early_pool(predictions)).add_prefix('input_').join(coverage(common).add_prefix('common_'))
    availability = availability.fillna(0).astype(int)
    windows = compare.window_metrics(common).groupby(SUMMARY_KEYS)[
        ['f1', 'precision', 'recall', 'recall_decided', 'false_alarm', 'false_alarm_decided', 'decision_coverage']
    ].mean()
    events = common_events(common)
    event_summary = events.groupby(SUMMARY_KEYS).agg(
        eligible_fault_runs=('detected', 'count'),
        detected_fraction=('detected', 'mean'),
        clean_detected_fraction=('clean_detected', 'mean'),
        straddled_false_alarm_fraction=('straddled_false_alarm', 'mean'),
        median_confirmation_delay_s=('confirmation_delay_s', 'median'),
        median_first_flag_delay_s=('first_flag_delay_s', 'median'),
        eligible_normal_runs=('false_alarm', 'count'),
        false_alarm_fraction=('false_alarm', 'mean'),
    )
    event_summary['missed_fraction'] = 1 - event_summary.detected_fraction

    out = compare.OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    availability.to_csv(out / 'common_coverage.csv')
    windows.round(6).to_csv(out / 'common_window_summary.csv')
    events.to_csv(out / 'common_events.csv', index=False)
    event_summary.round(6).to_csv(out / 'common_event_summary.csv')
    print(f'Common-window results written to {out}')


if __name__ == '__main__':
    main()
