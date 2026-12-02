"""Scientific invariants for G: raw support, paired splits and calibration isolation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

LEAKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEAKAGE / 'core'))
sys.path.insert(0, str(LEAKAGE.parent))
import e_b
from e_b import CH, feats
from g import (make_windows, masks, read_onset, split_indices, sensitivity,
                           prefixes, parse_args, run)
from g_calibration import BRANCHES, split_f0, thresholds, apply_thresholds, calibration
from mmd_onset.data import Recording
from mmd_onset.configuration import load_config


def recording(name='F1L', n=550, dt=.01, gap_at=None):
    elapsed = .5 + np.arange(n) * dt
    segments = np.zeros(n, int)
    if gap_at is not None:
        elapsed[gap_at:] += 1.
        segments[gap_at:] = 1
    rng = np.random.default_rng(72 + int(name[1]))
    values = pd.DataFrame({c: 2. + i + .1 * np.sin(2 * np.pi * 50 * elapsed + i)
                           + .01 * rng.normal(size=n) for i, c in enumerate(CH)})
    return Recording(name, values, elapsed + 10., elapsed, np.arange(n) + 50, segments, dt)


def test_window_features_match_e_b_and_no_window_bridges_a_gap():
    source = recording(n=2500, dt=.0001)
    windows = make_windows(source)
    np.testing.assert_allclose(windows.x, feats(source.values[CH].to_numpy()))
    source = recording(n=45, gap_at=25)
    windows = make_windows(source)
    assert len(windows.rows) == 4
    for row in windows.rows.itertuples():
        original = np.arange(row.sample_start, row.sample_stop) - 50
        assert len(set(source.segment_id[original])) == 1
        assert len(original) == 10


def test_masks_use_whole_windows_and_report_missing_or_impossible_onsets():
    w = make_windows(recording(), onset=2.)
    pre, post, status = masks(w, 0., .5, .2)
    assert status == 'estimated_onset'
    assert (w.rows.loc[pre, 'elapsed_last'] < 1.5).all()
    assert (w.rows.loc[post, 'elapsed_start'] >= 2.2).all()
    assert not (pre & post).any()
    assert not masks(w, 10., .5, .2)[0].any()
    assert masks(w, 10., .5, .2)[2] == 'shifted_onset_outside_record'
    w.onset = None
    assert masks(w, 0., .5, .2)[2] == 'no_confirmed_onset'


def test_random_assignment_of_a_raw_window_does_not_change_with_the_cutoff():
    rows = make_windows(recording()).rows
    a, b = split_indices(rows, 3, 'random')
    shorter = rows.iloc[4:35]
    c, d = split_indices(shorter, 3, 'random')
    assert set(shorter.iloc[c].window_index) <= set(rows.iloc[a].window_index)
    assert set(shorter.iloc[d].window_index) <= set(rows.iloc[b].window_index)
    assert not set(rows.iloc[a].sample_start) & set(rows.iloc[b].sample_start)


def test_onset_requires_matching_original_sample_and_clock(tmp_path):
    source = recording()
    row = dict(sample_index=int(source.sample_index[100]), Time=source.time[100], elapsed=source.elapsed[100])
    path = tmp_path / 'onset.csv'
    pd.DataFrame([row]).to_csv(path, index=False)
    assert read_onset(path, source) == source.elapsed[100]
    pd.DataFrame([{**row, 'Time': row['Time'] + .001}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match='does not match'):
        read_onset(path, source)


def experiment_args():
    return SimpleNamespace(modes=['L'], shifts=[-.2, 0., .2], pre_guards=[.2, .5],
                           post_guards=[.2], f0_end=8., seeds=[0], feature_sets=['all'],
                           control_feature_sets=['all'], trees=5, jobs=1, prefix_ends=[2., 3.])


def test_sensitivity_keeps_cohort_fixed_and_preserves_unavailable_cases(tmp_path):
    records = {f'F{k}L': make_windows(recording(f'F{k}L'), onset=onset)
               for k, onset in [(0, None), (1, 2.3), (2, 2.9), (3, 5.75), (4, None)]}
    sensitivity(records, experiment_args(), tmp_path)
    cohorts = pd.read_csv(tmp_path / 'G_cohorts.csv').set_index('recording')
    assert cohorts.loc['F3L', 'identity_common']
    assert not cohorts.loc['F3L', 'detection_common']
    assert not cohorts.loc['F4L', 'identity_common']
    coverage = pd.read_csv(tmp_path / 'G_coverage.csv')
    assert coverage.loc[coverage.recording == 'F3L', 'detection_available'].nunique() == 2
    controls = pd.read_csv(tmp_path / 'G_detection.csv')
    assert all(set(g.recording) == {'F1L', 'F2L'} for _, g in controls.groupby('scenario'))
    assert (controls.loc[controls.is_reference, 'delta_bal_acc'] == 0.).all()
    identity = pd.read_csv(tmp_path / 'G_identity.csv')
    assert identity.n_records.unique().tolist() == [4]
    assert (identity.loc[identity.is_reference, 'delta_recall'] == 0.).all()


def test_prefix_does_not_need_onsets_and_matches_window_counts(tmp_path):
    records = {f'F{k}L': make_windows(recording(f'F{k}L', n=350 + k * 10)) for k in range(5)}
    args = experiment_args()
    prefixes(records, args, tmp_path)
    coverage = pd.read_csv(tmp_path / 'G_prefix_coverage.csv')
    assert (coverage.groupby(['mode', 'cohort', 'prefix_end']).matched_windows.nunique() == 1).all()
    identity = pd.read_csv(tmp_path / 'G_prefix_identity.csv')
    assert 'F4L' in set(identity.loc[identity.cohort == 'including_F4', 'recording'])
    assert 'F4L' not in set(identity.loc[identity.cohort == 'eb_records', 'recording'])


def test_insufficient_support_exports_readable_empty_tables(tmp_path):
    records = {f'F{k}L': make_windows(recording(f'F{k}L'), onset=None if k == 0 else 2.3)
               for k in (0, 1)}
    args = experiment_args()
    sensitivity(records, args, tmp_path)
    controls = pd.read_csv(tmp_path / 'G_detection.csv')
    assert controls.empty
    assert {'recording', 'bal_acc', 'delta_bal_acc'} <= set(controls.columns)
    args.prefix_ends = [.52]
    prefixes(records, args, tmp_path)
    assert pd.read_csv(tmp_path / 'G_prefix_identity.csv').empty
    assert 'recall_mean' in pd.read_csv(tmp_path / 'G_prefix_summary.csv').columns


def test_f0_blocks_have_disjoint_samples_and_embargo():
    source = recording('F0L', n=1400)
    blocks = split_f0(source, .1)
    for left, right in zip(blocks, blocks[1:]):
        assert not set(left.sample_index) & set(right.sample_index)
        assert right.elapsed[0] - left.elapsed[-1] >= .1 - 1e-10


def score_table(scores):
    data = {}
    for prefix in BRANCHES.values():
        data.update({f'{prefix}score': scores, f'{prefix}valid': np.ones(len(scores), bool)})
    return pd.DataFrame(data)


def test_calibration_thresholds_do_not_use_test_and_leaky_control_is_bounded():
    config = {'threshold_multiplier': 1.2, 'min_threshold': 1.}
    train, cal = score_table([.3, .9]), score_table([1., 2.])
    legitimate = thresholds(train, cal, config)
    test = score_table([3., 12.])
    tuned = thresholds(train, test, config)
    assert legitimate == {branch: 2.4 for branch in BRANCHES}
    assert thresholds(train, cal, config) == legitimate
    assert apply_thresholds(test, legitimate)['ratio'].max() > 1.
    assert apply_thresholds(test, tuned)['ratio'].max() <= 1 / 1.2 + 1e-12
    with pytest.raises(ValueError, match='no valid'):
        thresholds(train.assign(valid=False), cal, config)


def test_real_mmd_calibration_audit_exports_the_same_test_scores_for_each_protocol(tmp_path):
    config = load_config(LEAKAGE.parent / 'mmd_onset/config.yaml')
    config = deepcopy(config)
    config['contexts_seconds'] = [.04, .08, .16]
    config['joint_confirmation']['contexts_seconds'] = [.04, .08, .16]
    config['kernel']['max_reference_points'] = 64
    args = SimpleNamespace(f0_embargo_seconds=.1, rotate_f0_blocks=False)
    calibration({'F0L': recording('F0L', n=6000, dt=.001)}, config, args, tmp_path)
    result = pd.read_csv(tmp_path / 'G_f0_calibration.csv')
    leaky = result[result.protocol == 'test_tuned_negative_control']
    assert (leaky.peak_ratio <= 1 / config['threshold_multiplier'] + 1e-10).all()
    assert not leaky.any_false_onset.any()
    assert not leaky.independent_test.any()
    proper = result[result.protocol == 'heldout_calibration']
    assert proper.independent_test.all()
    folder = tmp_path / 'f0_evidence'
    a = pd.read_csv(folder / 'F0L_fold0_fit_only_test.csv')
    b = pd.read_csv(folder / 'F0L_fold0_heldout_calibration_test.csv')
    for prefix in BRANCHES.values():
        np.testing.assert_array_equal(a[f'{prefix}score'], b[f'{prefix}score'])


def test_cli_rejects_unsafe_output_and_invalid_sweep():
    with pytest.raises(SystemExit):
        parse_args(['--run-name', '../raw'])
    with pytest.raises(SystemExit):
        parse_args(['--pre-guards', '-1'])
    with pytest.raises(SystemExit):
        parse_args(['--shifts', 'nan'])


def test_prefix_cli_runs_without_an_onset_directory_and_versions_output(tmp_path):
    data = tmp_path / 'data'; data.mkdir()
    for k in range(8):
        rec = recording(f'F{k}L', n=4000, dt=.001)
        # Raw clocks intentionally start away from zero; loader uses elapsed time.
        rec.values.assign(Time=rec.time).to_csv(data / f'F{k}L.csv', index=False)
    options = ['--sections', 'prefix', '--modes', 'L', '--data-dir', str(data),
               '--onset-run', str(tmp_path / 'missing'), '--output-root', str(tmp_path / 'runs'),
               '--prefix-ends', '2', '--feature-sets', 'all', '--seeds', '0', '--trees', '3', '--jobs', '1']
    first = run(parse_args(options))
    second = run(parse_args(options))
    assert first != second
    assert (first / 'manifest.json').is_file()
    assert (second / 'G_prefix_summary.csv').is_file()


def test_default_paths_point_to_data_and_outputs():
    root = LEAKAGE.parent
    assert e_b.CSV == root / 'data' / 'CSV_Files'
    assert e_b.ONSET == root / 'outputs' / 'mmd_onset' / 'gpvs_13ch_no_warmup' / 'onsets'
    assert parse_args([]).onset_run == root / 'outputs' / 'mmd_onset' / 'gpvs_13ch_no_warmup'


def test_e_b_load_handles_zero_onset(tmp_path):
    csv_dir = tmp_path / 'csv'; csv_dir.mkdir()
    onset_dir = tmp_path / 'onsets'; onset_dir.mkdir()
    dt = 1e-4
    t = np.arange(12000) * dt  # 0.0 .. 1.1999 s
    frame = pd.DataFrame({'Time': t, **{c: np.full(len(t), 2.0) for c in CH}})
    for mode in 'LM':
        frame.to_csv(csv_dir / f'F0{mode}.csv', index=False)
        frame.to_csv(csv_dir / f'F1{mode}.csv', index=False)
        pd.DataFrame([{'Time': 0.0}]).to_csv(onset_dir / f'F1{mode}.csv', index=False)

    orig_csv, orig_onset, orig_recs = e_b.CSV, e_b.ONSET, e_b.RECS
    try:
        e_b.CSV, e_b.ONSET, e_b.RECS = csv_dir, onset_dir, [0, 1]
        data = e_b.load()
    finally:
        e_b.CSV, e_b.ONSET, e_b.RECS = orig_csv, orig_onset, orig_recs

    for mode in 'LM':
        assert data[mode][1]['onset'] == 0.0
        assert len(data[mode][1]['pre']) == 0
        # t >= 0.0 + POST_BUF (0.2) has 10000 samples -> 10 windows (not 0 due to falsy 0.0)
        assert len(data[mode][1]['post']) == 10


def test_e_b_load_does_not_bridge_time_gaps(tmp_path):
    csv_dir = tmp_path / 'csv'; csv_dir.mkdir()
    onset_dir = tmp_path / 'onsets'; onset_dir.mkdir()
    dt = 1e-4

    def write_gapped(path, n0, n1, gap, v0, v1):
        t0 = np.arange(n0) * dt
        t1 = t0[-1] + gap + np.arange(n1) * dt
        t = np.r_[t0, t1]
        vals = np.r_[np.full(n0, v0), np.full(n1, v1)]
        pd.DataFrame({'Time': t, **{c: vals for c in CH}}).to_csv(path, index=False)

    for mode in 'LM':
        # F0: 7500 rows in [0.5, 1.25) + 0.5s gap + 7500 rows in [1.75, 2.50) -> 7 + 7 = 14 windows (not 15)
        write_gapped(csv_dir / f'F0{mode}.csv', 12500, 7500, 0.5, 1.0, 100.0)
        # F1 with onset=0.0: post (t >= 0.2) has 7500 rows + 0.5s gap + 7500 rows -> 7 + 7 = 14 windows
        write_gapped(csv_dir / f'F1{mode}.csv', 9500, 7500, 0.5, 2.0, 200.0)
        pd.DataFrame([{'Time': 0.0}]).to_csv(onset_dir / f'F1{mode}.csv', index=False)

    orig_csv, orig_onset, orig_recs = e_b.CSV, e_b.ONSET, e_b.RECS
    try:
        e_b.CSV, e_b.ONSET, e_b.RECS = csv_dir, onset_dir, [0, 1]
        data = e_b.load()
    finally:
        e_b.CSV, e_b.ONSET, e_b.RECS = orig_csv, orig_onset, orig_recs

    mean_ipv_idx = e_b.NAMES.index('mean_Ipv')
    for mode in 'LM':
        f0_pre = data[mode][0]['pre']
        assert len(f0_pre) == 14
        assert set(np.round(f0_pre[:, mean_ipv_idx], 6)) == {1.0, 100.0}
        f1_post = data[mode][1]['post']
        assert len(f1_post) == 14
        assert set(np.round(f1_post[:, mean_ipv_idx], 6)) == {2.0, 200.0}
