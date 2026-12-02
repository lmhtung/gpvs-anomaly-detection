"""Regression tests for main-detection/compare.py, compare_common.py, and compare_starts.py."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

MAIN_DETECTION = Path(__file__).resolve().parents[1]
if str(MAIN_DETECTION) not in sys.path:
    sys.path.insert(0, str(MAIN_DETECTION))

import compare  # noqa: E402
import compare_common  # noqa: E402
import compare_starts  # noqa: E402


def _make_piece_df(
    times,
    preds,
    *,
    right_indices=None,
    onset=5.0,
    decided=None,
    near_onset=None,
    model='MELD-CNN',
    direction='L_to_M',
    seed=0,
    scenario='original',
    piece='F1M__original',
    recording='F1M',
):
    n = len(times)
    times = np.asarray(times, dtype=float)
    preds = np.asarray(preds, dtype=int)
    if right_indices is None:
        right_indices = np.arange(n, dtype=np.int64) * 200 + 199
    else:
        right_indices = np.asarray(right_indices, dtype=np.int64)
    if decided is None:
        decided = np.ones(n, dtype=bool)
    else:
        decided = np.asarray(decided, dtype=bool)
    if near_onset is None:
        near_onset = np.zeros(n, dtype=bool)
    else:
        near_onset = np.asarray(near_onset, dtype=bool)
    if np.isnan(onset):
        label = np.zeros(n, dtype=int)
    else:
        label = (times >= onset).astype(int)
    p_fault = np.where(decided, preds.astype(float), np.nan)
    return pd.DataFrame({
        'model': model,
        'direction': direction,
        'seed': seed,
        'scenario': scenario,
        'piece': piece,
        'recording': recording,
        'right_sample_index': right_indices,
        'time_since_start': times,
        'onset_since_start': np.full(n, onset, dtype=float),
        'label': label,
        'near_onset': near_onset,
        'decided': decided,
        'p_fault': p_fault,
        'pred': (decided & (preds > 0)).astype(int),
    })


class TestCompareEvaluation(unittest.TestCase):
    def test_delay_consistency_40ms_fixed(self):
        """Test 1: compare.events() and compare_common.common_events() agree on confirmation_delay_s = 0.05."""
        times = [4.95, 4.97, 4.99, 5.01, 5.03, 5.05, 5.07]
        preds = [0, 0, 0, 1, 1, 1, 1]
        df = _make_piece_df(times, preds, onset=5.0)

        ev = compare.events(df)
        cev = compare_common.common_events(df)

        self.assertEqual(len(ev), 1)
        self.assertEqual(len(cev), 1)
        r_ev = ev.iloc[0]
        r_cev = cev.iloc[0]

        self.assertIn('confirmation_delay_s', ev.columns)
        self.assertIn('first_flag_delay_s', ev.columns)
        self.assertIn('confirmation_delay_s', cev.columns)

        self.assertTrue(bool(r_ev['detected']))
        self.assertTrue(bool(r_cev['detected']))
        self.assertFalse(bool(r_ev['false_alarm']))
        self.assertFalse(bool(r_cev['false_alarm']))
        self.assertFalse(bool(r_ev['straddled_false_alarm']))
        self.assertFalse(bool(r_cev['straddled_false_alarm']))
        self.assertTrue(bool(r_ev['clean_detected']))
        self.assertTrue(bool(r_cev['clean_detected']))

        self.assertAlmostEqual(float(r_ev['confirmation_delay_s']), 0.05, places=9)
        self.assertAlmostEqual(float(r_cev['confirmation_delay_s']), 0.05, places=9)
        self.assertAlmostEqual(float(r_ev['first_flag_delay_s']), 0.01, places=9)
        self.assertAlmostEqual(
            float(r_ev['confirmation_delay_s']) - float(r_ev['first_flag_delay_s']),
            0.04,
            places=9,
        )

    def test_straddling_false_alarm_rejected(self):
        """Test 2: Always-predict-1 with >= K pre-onset windows is straddled FA, never a detection."""
        times = [4.93, 4.95, 4.97, 4.99, 5.01, 5.03, 5.05, 5.07]
        preds = [1, 1, 1, 1, 1, 1, 1, 1]
        df = _make_piece_df(times, preds, onset=5.0)

        ev = compare.events(df)
        cev = compare_common.common_events(df)

        for label, row in (('compare.events', ev.iloc[0]), ('compare_common.common_events', cev.iloc[0])):
            with self.subTest(source=label):
                self.assertTrue(bool(row['false_alarm']))
                self.assertTrue(bool(row['straddled_false_alarm']))
                self.assertFalse(bool(row['detected']))
                self.assertFalse(bool(row['clean_detected']))
                self.assertTrue(np.isnan(row['confirmation_delay_s']))
                self.assertTrue(np.isnan(row['first_flag_delay_s']))

    def test_cleared_pre_onset_false_alarm_not_straddled(self):
        """A pre-onset false alarm that clears before onset is false_alarm=True, straddled=False, detected=True."""
        times = [4.91, 4.93, 4.95, 4.97, 4.99, 5.01, 5.03, 5.05]
        preds = [1, 1, 1, 0, 0, 1, 1, 1]
        df = _make_piece_df(times, preds, onset=5.0)

        ev = compare.events(df)
        cev = compare_common.common_events(df)

        for label, row in (('compare.events', ev.iloc[0]), ('compare_common.common_events', cev.iloc[0])):
            with self.subTest(source=label):
                self.assertTrue(bool(row['false_alarm']))
                self.assertFalse(bool(row['straddled_false_alarm']))
                self.assertTrue(bool(row['detected']))
                self.assertFalse(bool(row['clean_detected']))
                self.assertAlmostEqual(float(row['confirmation_delay_s']), 0.05, places=9)

    def test_early_onset_edge_not_falsely_rejected(self):
        """Test 3: 1 or 2 pre-onset 1s immediately before onset followed by >= 3 fault 1s MUST count as detected."""
        times = [4.91, 4.93, 4.95, 4.97, 4.99, 5.01, 5.03, 5.05]
        for n_pre, preds in (
            (1, [0, 0, 0, 0, 1, 1, 1, 1]),
            (2, [0, 0, 0, 1, 1, 1, 1, 1]),
        ):
            df = _make_piece_df(times, preds, onset=5.0)
            ev = compare.events(df)
            cev = compare_common.common_events(df)
            for label, row in (('compare.events', ev.iloc[0]), ('compare_common.common_events', cev.iloc[0])):
                with self.subTest(n_pre=n_pre, source=label):
                    self.assertFalse(bool(row['false_alarm']))
                    self.assertFalse(bool(row['straddled_false_alarm']))
                    self.assertTrue(bool(row['detected']))
                    self.assertTrue(bool(row['clean_detected']))
                    self.assertAlmostEqual(float(row['confirmation_delay_s']), 0.05, places=9)
                    self.assertAlmostEqual(float(row['first_flag_delay_s']), 0.01, places=9)

    def test_gap_safety_blocks_confirmation(self):
        """Test 4: 3 predicted fault windows bridging a right_sample_index gap [199, 399, 10599] are NOT confirmed."""
        df_3 = _make_piece_df(
            times=[5.01, 5.03, 6.05],
            preds=[1, 1, 1],
            right_indices=[199, 399, 10599],
            onset=5.0,
        )
        ev_3 = compare.events(df_3)
        cev_3 = compare_common.common_events(df_3)

        self.assertEqual(len(compare.confirmations(np.array([True, True, True]), np.array([199, 399, 10599]))), 0)
        self.assertFalse(bool(ev_3.iloc[0]['detected']))
        self.assertTrue(np.isnan(ev_3.iloc[0]['confirmation_delay_s']))
        self.assertTrue(pd.isna(cev_3.iloc[0]['detected']))
        self.assertTrue(np.isnan(cev_3.iloc[0]['confirmation_delay_s']))

        df_5 = _make_piece_df(
            times=[5.01, 5.03, 6.05, 6.07, 6.09],
            preds=[1, 1, 1, 0, 0],
            right_indices=[199, 399, 10599, 10799, 10999],
            onset=5.0,
        )
        ev_5 = compare.events(df_5)
        cev_5 = compare_common.common_events(df_5)

        self.assertFalse(bool(ev_5.iloc[0]['detected']))
        self.assertTrue(np.isnan(ev_5.iloc[0]['confirmation_delay_s']))
        self.assertFalse(bool(cev_5.iloc[0]['detected']))
        self.assertTrue(np.isnan(cev_5.iloc[0]['confirmation_delay_s']))

        df_gap_onset = _make_piece_df(
            times=[4.95, 4.97, 4.99, 6.01, 6.03, 6.05],
            preds=[1, 1, 1, 1, 1, 1],
            right_indices=[199, 399, 599, 10799, 10999, 11199],
            onset=5.0,
        )
        ev_gap = compare.events(df_gap_onset)
        cev_gap = compare_common.common_events(df_gap_onset)
        for label, row in (('compare.events', ev_gap.iloc[0]), ('compare_common.common_events', cev_gap.iloc[0])):
            with self.subTest(source=label):
                self.assertTrue(bool(row['false_alarm']))
                self.assertFalse(bool(row['straddled_false_alarm']))
                self.assertTrue(bool(row['detected']))

    def test_undecided_tn_fpr_dilution_transparency(self):
        """Test 5: window_metrics() and write_healthy_window_metrics() export false_alarm, false_alarm_decided, decision_coverage."""
        times = np.concatenate([
            np.arange(10) * 0.02 + 0.01,  # < 5.0 (normal)
            np.arange(10) * 0.02 + 6.01,  # >= 5.0 (fault)
        ])
        decided = np.array([False] * 5 + [True] * 5 + [False] * 2 + [True] * 8, dtype=bool)
        preds = np.array([0] * 5 + [1, 0, 0, 0, 0] + [0] * 2 + [1] * 6 + [0] * 2, dtype=int)
        df = _make_piece_df(
            times, preds, onset=5.0, decided=decided, scenario='original', piece='F1M__original', recording='F1M'
        )
        df_undec = _make_piece_df(
            times=[0.01, 0.03, 0.05, 0.07],
            preds=[0, 0, 0, 0],
            onset=np.nan,
            decided=[False, False, False, False],
            scenario='original',
            piece='F0M__original',
            recording='F0M',
            seed=1,
        )
        both = pd.concat([df, df_undec], ignore_index=True)

        wm = compare.window_metrics(both)
        row0 = wm.loc[wm.seed.eq(0)].iloc[0]
        row1 = wm.loc[wm.seed.eq(1)].iloc[0]

        for col in ('false_alarm', 'false_alarm_decided', 'recall', 'recall_decided', 'decision_coverage'):
            self.assertIn(col, wm.columns)

        self.assertAlmostEqual(float(row0['false_alarm']), 1.0 / 10.0, places=9)
        self.assertAlmostEqual(float(row0['false_alarm_decided']), 1.0 / 5.0, places=9)
        self.assertAlmostEqual(float(row0['recall']), 6.0 / 10.0, places=9)
        self.assertAlmostEqual(float(row0['recall_decided']), 6.0 / 8.0, places=9)
        self.assertAlmostEqual(float(row0['decision_coverage']), 13.0 / 20.0, places=9)

        self.assertAlmostEqual(float(row1['false_alarm']), 0.0, places=9)
        self.assertTrue(np.isnan(row1['false_alarm_decided']))
        self.assertAlmostEqual(float(row1['decision_coverage']), 0.0, places=9)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            compare.write_healthy_window_metrics(both, out)
            for fname in (
                'healthy_fp_by_recording_and_seed.csv',
                'healthy_fp_by_recording.csv',
                'healthy_fp_summary.csv',
            ):
                table = pd.read_csv(out / fname)
                for col in ('false_alarm', 'false_alarm_decided', 'decision_coverage'):
                    self.assertIn(col, table.columns, msg=f'{fname} missing {col}')

            by_seed = pd.read_csv(out / 'healthy_fp_by_recording_and_seed.csv')
            f1_row = by_seed.loc[(by_seed.scope == 'all_pre_onset') & (by_seed.recording == 'F1M')].iloc[0]
            self.assertAlmostEqual(float(f1_row['false_alarm']), 0.1, places=7)
            self.assertAlmostEqual(float(f1_row['false_alarm_decided']), 0.2, places=7)
            self.assertAlmostEqual(float(f1_row['decision_coverage']), 0.5, places=7)

            f0_row = by_seed.loc[(by_seed.scope == 'all_pre_onset') & (by_seed.recording == 'F0M')].iloc[0]
            self.assertAlmostEqual(float(f0_row['false_alarm']), 0.0, places=7)
            self.assertTrue(np.isnan(f0_row['false_alarm_decided']))
            self.assertAlmostEqual(float(f0_row['decision_coverage']), 0.0, places=7)

            summary = pd.read_csv(out / 'healthy_fp_summary.csv')
            prefault = summary.loc[
                (summary.scope == 'all_pre_onset')
                & (summary.direction == 'L_to_M')
                & (summary.cohort == 'prefault_F1_F2_F3_F5_F6_F7')
            ].iloc[0]
            self.assertAlmostEqual(float(prefault['false_alarm']), 0.1, places=7)
            self.assertAlmostEqual(float(prefault['false_alarm_decided']), 0.2, places=7)
            self.assertAlmostEqual(float(prefault['decision_coverage']), 0.5, places=7)

    def test_model_keys_and_single_source_of_truth(self):
        """Test 6: Model keys use 'Hoque (Delta)' and 'Hoque (Raw)', RUN_DIR is outputs/mmd_no_warmup, zero 'Houqe'."""
        self.assertEqual(set(compare.MODELS.keys()), {'MELD-CNN', 'Hoque (Delta)', 'Hoque (Raw)'})
        for key in compare.MODELS:
            self.assertNotIn('Houqe', key)
        self.assertEqual(compare.RUN_DIR, MAIN_DETECTION / 'outputs' / 'mmd_no_warmup')
        self.assertEqual(compare.EARLY, ('onset_after_1', 'onset_after_1.5', 'onset_after_2'))
        self.assertIs(compare_common.confirmations, compare.confirmations)
        self.assertEqual(compare_common.WINDOW_STRIDE, compare.WINDOW_STRIDE)
        self.assertEqual(compare.WINDOW_STRIDE, 200)

        for src_name in ('compare.py', 'compare_common.py', 'compare_starts.py'):
            text = (MAIN_DETECTION / src_name).read_text(encoding='utf-8')
            self.assertNotIn('Houqe', text, msg=f'{src_name} still contains Houqe typo')

    def test_end_to_end_main_and_compare_starts_pipelines(self):
        """End-to-end smoke test of compare.main(), compare_common.main(), and compare_starts.write_comparison()."""
        times = np.round(np.arange(300) * 0.02 + 0.01, 6)  # 0.01 s .. 5.99 s
        right = np.arange(300, dtype=np.int64) * 200 + 199
        scenarios_spec = [
            ('original', 0, 'F0', np.nan),
            ('original', 1, 'F1', 4.5),
            ('healthy_start', 2, 'F0', np.nan),
            ('healthy_start', 3, 'F1', np.nan),
            ('onset_after_1', 4, 'F1', 1.0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_map = {
                'MELD-CNN': root / 'MELD-CNN/scenarios',
                'Hoque (Delta)': root / 'Hoque/binary_delta/scenarios',
                'Hoque (Raw)': root / 'Hoque/binary_raw/scenarios',
            }
            out_dir = root / 'comparison'
            for model_name, model_dir in models_map.items():
                for direction, target in (('L_to_M', 'M'), ('M_to_L', 'L')):
                    dir_path = model_dir / direction
                    dir_path.mkdir(parents=True, exist_ok=True)
                    parts = []
                    for scen, piece, rec_prefix, onset in scenarios_spec:
                        rec = f'{rec_prefix}{target}'
                        if model_name == 'Hoque (Delta)':
                            decided = times >= 3.0
                        elif model_name == 'MELD-CNN':
                            decided = times >= 0.33
                        else:
                            decided = np.ones(len(times), dtype=bool)
                        if np.isnan(onset):
                            label = np.zeros(len(times), dtype=int)
                            near = np.zeros(len(times), dtype=bool)
                            p_fault = np.where(decided, 0.0, np.nan)
                        else:
                            label = (times >= onset).astype(int)
                            near = np.abs(times - onset) < 0.5
                            p_fault = np.where(decided, np.where(times >= onset, 0.9, 0.1), np.nan)
                        parts.append(pd.DataFrame({
                            'piece': piece,
                            'scenario': scen,
                            'recording': rec,
                            'right_sample_index': right,
                            'time_since_start': times,
                            'onset_since_start': onset,
                            'label': label,
                            'near_onset': near,
                            'decided': decided,
                            'p_fault': p_fault,
                        }))
                    pd.concat(parts, ignore_index=True).to_csv(dir_path / 'seed_0.csv.gz', index=False)

            orig_run_dir, orig_models, orig_output = compare.RUN_DIR, compare.MODELS, compare.OUTPUT
            try:
                compare.RUN_DIR = root
                compare.MODELS = models_map
                compare.OUTPUT = out_dir
                compare.main()
                compare_common.main()
            finally:
                compare.RUN_DIR = orig_run_dir
                compare.MODELS = orig_models
                compare.OUTPUT = orig_output

            # Also verify compare_starts.write_comparison works seamlessly on the same run directory
            compare_starts.write_comparison(root)

            expected_files = (
                'events.csv',
                'windows_per_seed.csv',
                'event_summary.csv',
                'early_summary.csv',
                'window_summary.csv',
                'healthy_fp_by_recording_and_seed.csv',
                'healthy_fp_by_recording.csv',
                'healthy_fp_summary.csv',
                'common_coverage.csv',
                'common_window_summary.csv',
                'common_events.csv',
                'common_event_summary.csv',
                'model_start_window_summary.csv',
                'from_3s_window_summary.csv',
            )
            for fname in expected_files:
                self.assertTrue((out_dir / fname).is_file(), msg=f'Missing output {fname}')
            self.assertTrue((root / 'RESULTS.md').is_file())

            ev_sum = pd.read_csv(out_dir / 'event_summary.csv')
            self.assertIn('median_confirmation_delay_s', ev_sum.columns)
            self.assertIn('median_first_flag_delay_s', ev_sum.columns)
            self.assertIn('straddled_false_alarm', ev_sum.columns)

            win_sum = pd.read_csv(out_dir / 'window_summary.csv')
            for col in ('false_alarm', 'false_alarm_decided', 'recall_decided', 'decision_coverage'):
                self.assertIn(col, win_sum.columns)

            cev_sum = pd.read_csv(out_dir / 'common_event_summary.csv')
            self.assertIn('early_le_2s', set(cev_sum['scenario']))
            self.assertIn('straddled_false_alarm_fraction', cev_sum.columns)


if __name__ == '__main__':
    unittest.main()
