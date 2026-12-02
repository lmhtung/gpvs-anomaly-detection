"""Regression tests for MELD-CNN features/config, Hoque binary_delta, and make_scenarios."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_DIR = REPO_ROOT / 'main-detection'
MELD_DIR = MAIN_DIR / 'MELD-CNN'
HOQUE_DIR = MAIN_DIR / 'Hoque'

for _p in (str(MELD_DIR), str(HOQUE_DIR), str(MAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import binary_delta as BD  # noqa: E402
import features as F  # noqa: E402
import make_scenarios as MS  # noqa: E402


def _small_cfg(warmup=0.0, startup=0.8, start=0.0):
    return {
        'sample_rate_hz': 10000,
        'warmup_seconds': warmup,
        'startup_seconds': startup,
        'start_seconds': start,
        'onset_guard_seconds': 0.5,
        'evaluation_window_samples': 200,
        'evaluation_stride_samples': 200,
        'lags': [[0.08, 0.16], [0.08, 0.24], [0.08, 0.32]],
        'features': {
            'descriptor_samples': 200,
            'hop_samples': 100,
            'sequence_length': 32,
            'gaussian_contexts_seconds': [0.04, 0.08, 0.12, 0.16],
            'energy_contexts_seconds': [0.04, 0.08, 0.12],
            'bandwidth_factors': [0.5, 1.0, 2.0],
            'max_reference_points': 64,
            'bandwidth_floor': 0.1,
            'absolute_floor': 0.01,
            'voltage_floor': 0.1,
            'relative_floor': 0.001,
            'mmd_floor': 1e-6,
            'std_floor': 0.1,
            'clip': 10.0,
        },
    }


def _make_synthetic_recording(name='SYN', n_samples=22000, t0=0.0, dt=1e-4, gap_at=None, seed=42):
    rng = np.random.default_rng(seed)
    steps = np.full(n_samples - 1, dt, dtype=np.float64)
    if gap_at is not None:
        for idx, jump in gap_at:
            steps[idx] = jump
    times = np.concatenate([[t0], t0 + np.cumsum(steps)])
    phase = 2.0 * np.pi * 60.0 * times
    values = np.empty((n_samples, len(F.VARIABLES)), dtype=np.float64)
    for j in range(len(F.VARIABLES)):
        values[:, j] = (
            (10.0 + j)
            + 0.5 * np.sin(phase + 0.3 * j)
            + 0.15 * rng.standard_normal(n_samples)
        )
    # Inject a shift in the second half so MMD^2 scores are non-trivial.
    values[n_samples // 2:, 0] += 1.5
    values[n_samples // 2:, 3] *= 1.4
    period = 1.0 / 10000.0
    segments = np.r_[0, np.cumsum(np.diff(times) > 2.0 * period)].astype(np.int64)
    return F.Recording(name, values, times, segments)


def _bruteforce_mmd2(kernel, a, b, c, d, valid):
    out = np.zeros(len(valid), dtype=np.float64)
    for i in np.flatnonzero(valid):
        ai, bi, ci, di = int(a[i]), int(b[i]), int(c[i]), int(d[i])
        k_ll = kernel[ai:bi, ai:bi].mean()
        k_rr = kernel[ci:di, ci:di].mean()
        k_lr = kernel[ai:bi, ci:di].mean()
        out[i] = max(float(k_ll + k_rr - 2.0 * k_lr), 0.0)
    return out


def _bruteforce_all_profiles(rec, ends, desc, seg, bank, cfg, start_seconds):
    opts = cfg['features']
    fs = cfg['sample_rate_hz']
    width = opts['descriptor_samples']
    contexts = opts['gaussian_contexts_seconds'] + opts['energy_contexts_seconds']
    center = np.asarray(bank['center'])
    scale = np.asarray(bank['scale'])
    bands = np.asarray(bank['bandwidth'])
    elapsed = rec.times - rec.times[0]
    first_allowed = int(np.searchsorted(elapsed, start_seconds))

    raw = np.zeros((len(ends), 91), dtype=np.float64)
    masks = np.zeros((len(ends), 7), dtype=bool)
    lraw = np.zeros((len(ends), 13 * len(cfg['lags'])), dtype=np.float64)
    lmask = np.zeros((len(ends), len(cfg['lags'])), dtype=bool)

    for segment in np.unique(seg):
        sel = np.flatnonzero(seg == segment)
        e = ends[sel]
        base_bounds = [F._bounds(e, width, int(round(h * fs))) for h in contexts]
        masks[sel] = np.column_stack([bd[-1] for bd in base_bounds])
        lag_bounds = []
        for h_s, lag_s in cfg['lags']:
            h_n, lag_n = int(round(h_s * fs)), int(round(lag_s * fs))
            a, b, c, d, valid = F._lag_bounds(e, width, h_n, lag_n)
            lag_bounds.append((a, b, c, d, valid & (e - lag_n - h_n >= first_allowed)))
        lmask[sel] = np.column_stack([bd[-1] for bd in lag_bounds])

        for j in range(13):
            x = (desc[sel, j] - center[j]) / scale[j]
            gk = F.gaussian_kernel(x, bands[j], opts['bandwidth_factors'])
            ek = F.energy_kernel(x)
            for k in range(4):
                raw[sel, j * 4 + k] = _bruteforce_mmd2(gk, *base_bounds[k])
            for k in range(3):
                raw[sel, 52 + j * 3 + k] = _bruteforce_mmd2(ek, *base_bounds[4 + k])
            for k, bd in enumerate(lag_bounds):
                lraw[sel, j * len(cfg['lags']) + k] = _bruteforce_mmd2(gk, *bd)
    return raw, masks, lraw, lmask


class TestMeldCnnConfigAndFeatures(unittest.TestCase):
    def test_config_yaml_canonical_paths_and_no_warmup(self):
        cfg_path = MELD_DIR / 'config.yaml'
        cfg = yaml.safe_load(cfg_path.read_text())
        self.assertEqual(cfg['warmup_seconds'], 0.0)
        self.assertEqual(cfg['start_seconds'], 0.0)
        self.assertEqual(cfg['startup_seconds'], 3.0)
        self.assertEqual(
            (cfg_path.parent / cfg['onset_dir']).resolve(),
            (REPO_ROOT / 'outputs' / 'mmd_onset' / 'gpvs_13ch_no_warmup' / 'onsets').resolve(),
        )
        self.assertEqual(
            (cfg_path.parent / cfg['scenario_file']).resolve(),
            (MAIN_DIR / 'outputs' / 'mmd_no_warmup' / 'scenarios.csv').resolve(),
        )
        self.assertEqual(
            (cfg_path.parent / cfg['output_dir']).resolve(),
            (MAIN_DIR / 'outputs' / 'mmd_no_warmup' / 'MELD-CNN').resolve(),
        )

    def test_shared_single_pass_matches_bruteforce_and_is_strictly_causal(self):
        self.assertTrue(
            hasattr(F, '_all_profiles'),
            'MELD-CNN/features.py must expose shared single-pass _all_profiles',
        )
        cfg = _small_cfg(warmup=0.0, startup=0.8, start=0.0)
        ref = _make_synthetic_recording('F0_SYN', n_samples=22000, seed=1)
        rec = _make_synthetic_recording('F2_SYN', n_samples=22000, gap_at=[(14050, 0.05)], seed=2)

        bank = F.fit_bank(ref, cfg)

        # Verify _all_profiles matches brute-force MMD^2 to atol=1e-10 (both ref and multi-segment rec)
        ref_ends, ref_desc, ref_seg = F.descriptors(ref, cfg, cfg['startup_seconds'])
        bf_ref_raw, bf_ref_m, bf_ref_lraw, bf_ref_lm = _bruteforce_all_profiles(
            ref, ref_ends, ref_desc, ref_seg, bank, cfg, cfg['startup_seconds']
        )
        ref_valid = F.expanded_masks(bf_ref_m)
        expected_maxima = np.maximum([bf_ref_raw[ref_valid[:, j], j].max() for j in range(91)], cfg['features']['mmd_floor'])
        ref_lvalid = np.tile(bf_ref_lm, (1, 13))
        expected_lmax = np.maximum([bf_ref_lraw[ref_lvalid[:, c], c].max() for c in range(39)], cfg['features']['mmd_floor'])
        np.testing.assert_allclose(bank['maxima'], expected_maxima, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(bank['lag_maxima'], expected_lmax, rtol=0.0, atol=1e-10)

        ends, desc, seg = F.descriptors(rec, cfg)
        raw, masks, lraw, lmask = F._all_profiles(rec, ends, desc, seg, bank, cfg, cfg['start_seconds'])
        bf_raw, bf_masks, bf_lraw, bf_lmask = _bruteforce_all_profiles(
            rec, ends, desc, seg, bank, cfg, cfg['start_seconds']
        )
        np.testing.assert_array_equal(masks, bf_masks)
        np.testing.assert_array_equal(lmask, bf_lmask)
        np.testing.assert_allclose(raw, bf_raw, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(lraw, bf_lraw, rtol=0.0, atol=1e-10)

        # Backward-compatible public raw_profiles and lag_raw match _all_profiles
        pub_raw, pub_masks = F.raw_profiles(ends, desc, seg, bank, cfg)
        pub_ends, pub_lraw, pub_lmask, pub_seg = F.lag_raw(rec, bank, cfg, cfg['start_seconds'])
        np.testing.assert_array_equal(pub_ends, ends)
        np.testing.assert_array_equal(pub_seg, seg)
        np.testing.assert_array_equal(pub_masks, masks)
        np.testing.assert_array_equal(pub_lmask, lmask)
        np.testing.assert_allclose(pub_raw, raw, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(pub_lraw, lraw, rtol=0.0, atol=1e-12)

        # Strict causality: perturbing all raw samples > right_sample_index with N(0, 1e4) gives exact 0.0 diff
        base, lag, meta = F.raw_sequences(rec, bank, cfg, onset=1.4)
        self.assertGreater(len(meta), 5)
        rng = np.random.default_rng(123)
        for idx in (0, len(meta) // 2, len(meta) - 2):
            right = int(meta.loc[idx, 'right_sample_index'])
            perturbed_vals = rec.values.copy()
            perturbed_vals[right + 1:] += rng.normal(0.0, 1e4, size=perturbed_vals[right + 1:].shape)
            perturbed = F.Recording(rec.name, perturbed_vals, rec.times.copy(), rec.segments.copy())
            base_p, lag_p, meta_p = F.raw_sequences(perturbed, bank, cfg, onset=1.4)
            np.testing.assert_array_equal(meta_p['right_sample_index'].to_numpy(), meta['right_sample_index'].to_numpy())
            self.assertEqual(float(np.max(np.abs(base_p[idx] - base[idx]))), 0.0)
            self.assertEqual(float(np.max(np.abs(lag_p[idx] - lag[idx]))), 0.0)

    def test_crop_end_and_empty_crop_guard(self):
        rec = _make_synthetic_recording('CROP_SYN', n_samples=10000, t0=0.0, dt=1e-4, seed=9)
        part = F.crop(rec, 0.2, 0.6)
        self.assertEqual(len(part.times), 4000)
        self.assertEqual(float(part.times[0]), 0.0)
        self.assertLess(float(part.times[-1]), 0.4)
        with self.assertRaises(ValueError):
            F.crop(rec, 2.0, 3.0)

    def test_kernel_scores_rejects_non_psd_and_non_finite(self):
        # Non-PSD symmetric kernel: K_ll=0, K_rr=0, K_lr=2 -> MMD^2 = -4.0 < -tolerance
        non_psd = np.array([
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 0.0, 2.0, 2.0],
            [2.0, 2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0, 0.0],
        ], dtype=np.float64)
        bounds = (
            np.array([0]),
            np.array([2]),
            np.array([2]),
            np.array([4]),
            np.array([True]),
        )
        with self.assertRaises(ValueError):
            F._kernel_scores(non_psd, bounds)

        # Tiny negative round-off within tolerance must clamp cleanly to 0.0
        tiny_neg = np.array([
            [1.0, 1.0, 1.0 + 1e-12, 1.0 + 1e-12],
            [1.0, 1.0, 1.0 + 1e-12, 1.0 + 1e-12],
            [1.0 + 1e-12, 1.0 + 1e-12, 1.0, 1.0],
            [1.0 + 1e-12, 1.0 + 1e-12, 1.0, 1.0],
        ], dtype=np.float64)
        score = F._kernel_scores(tiny_neg, bounds)
        self.assertEqual(float(score[0]), 0.0)

        # Non-finite kernel must raise ValueError
        bad = np.ones((4, 4), dtype=np.float64)
        bad[0, 1] = np.nan
        with self.assertRaises(ValueError):
            F._kernel_scores(bad, bounds)

    def test_elapsed_time_consistency_nonzero_t0_vs_crop0(self):
        # Realistic GPVS clock rate slightly below 10 kHz with t0 = 0.00008
        dt = 0.0000999969
        n_samples = 16000
        rec_raw = _make_synthetic_recording('T0_TEST', n_samples=n_samples, t0=0.00008, dt=dt, seed=7)

        cfg_lag = _small_cfg(warmup=0.0, startup=0.8, start=0.5)
        cfg_meta = _small_cfg(warmup=0.0, startup=0.8, start=0.51)

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / 'T0_TEST.csv'
            df = pd.DataFrame(rec_raw.values, columns=F.VARIABLES)
            df.insert(0, 'Time', rec_raw.times)
            df.to_csv(csv_path, index=False)
            rec = F.read_recording(csv_path, cfg_meta)

        cropped = F.crop(rec, 0.0)

        # 1) window_metadata counts and right_sample_index must be identical
        m_rec = F.window_metadata(rec, cfg_meta)
        m_crop = F.window_metadata(cropped, cfg_meta)
        self.assertEqual(len(m_rec), len(m_crop))
        np.testing.assert_array_equal(
            m_rec['right_sample_index'].to_numpy(),
            m_crop['right_sample_index'].to_numpy(),
        )

        # Verify label & near_onset still compare rec.times[centers] against onset
        first_center_idx = int(m_rec['right_sample_index'].iloc[0]) - cfg_meta['evaluation_window_samples'] // 2 + 1
        onset_between = float(rec.times[first_center_idx] - 3e-5)
        m_onset = F.window_metadata(rec, cfg_meta, onset=onset_between)
        self.assertEqual(int(m_onset['label'].iloc[0]), 1)

        # 2) lag_raw validity masks must be identical between rec and crop(rec, 0.0)
        bank = F.fit_bank(rec, cfg_lag)
        ends_r, _, lmask_r, _ = F.lag_raw(rec, bank, cfg_lag, cfg_lag['start_seconds'])
        ends_c, _, lmask_c, _ = F.lag_raw(cropped, bank, cfg_lag, cfg_lag['start_seconds'])
        np.testing.assert_array_equal(ends_r, ends_c)
        np.testing.assert_array_equal(lmask_r, lmask_c)


class TestHoqueBinaryDelta(unittest.TestCase):
    def test_constants_and_canonical_paths(self):
        self.assertEqual(BD.WARMUP, 0.0)
        self.assertEqual(BD.BASE_LEN, 3.0)
        self.assertEqual(BD.GUARD, 0.5)
        self.assertEqual(BD.COHORT_START, 0.0)
        self.assertEqual(BD.RUN_DIR.resolve(), (MAIN_DIR / 'outputs' / 'mmd_no_warmup').resolve())
        self.assertEqual(
            BD.ONSETS.resolve(),
            (REPO_ROOT / 'outputs' / 'mmd_onset' / 'gpvs_13ch_no_warmup' / 'onsets').resolve(),
        )
        self.assertEqual(BD.SCENARIOS.resolve(), (MAIN_DIR / 'outputs' / 'mmd_no_warmup' / 'scenarios.csv').resolve())
        self.assertEqual(BD.OUT.resolve(), (MAIN_DIR / 'outputs' / 'mmd_no_warmup' / 'Hoque' / 'binary_delta').resolve())

    def test_raw_from_start_and_delta_empty_base_safe(self):
        rec = _make_synthetic_recording('H_SYN', n_samples=55000, t0=0.0, dt=1e-4, seed=11)
        vals = rec.values.astype(np.float32)

        # input_kind='raw' with raw_from_start=True decides every cohort window from COHORT_START onward
        x_raw, meta_raw = BD.windows(rec.times, vals, crop_start=0.0, onset=4.0,
                                     input_kind='raw', raw_from_start=True)
        self.assertGreater(len(meta_raw), 0)
        self.assertTrue(bool(meta_raw['decided'].all()))
        self.assertLess(float(meta_raw['center_time'].min()), 0.05)
        self.assertTrue(np.isfinite(x_raw).all())

        # input_kind='raw' with raw_from_start=False preserves the 3.0s common start
        _, meta_raw3 = BD.windows(rec.times, vals, crop_start=0.0, onset=4.0,
                                  input_kind='raw', raw_from_start=False)
        np.testing.assert_array_equal(
            meta_raw3['decided'].to_numpy(),
            meta_raw3['center_time'].to_numpy() >= (BD.WARMUP + BD.BASE_LEN),
        )

        # input_kind='delta' decides only from WARMUP + BASE_LEN onward
        x_delta, meta_delta = BD.windows(rec.times, vals, crop_start=0.0, onset=4.0, input_kind='delta')
        expected_decided = meta_delta['center_time'].to_numpy() >= (BD.WARMUP + BD.BASE_LEN)
        np.testing.assert_array_equal(meta_delta['decided'].to_numpy(), expected_decided)
        self.assertTrue(np.isfinite(x_delta).all())

        # crop_end restricts window range cleanly
        _, meta_cut = BD.windows(rec.times, vals, crop_start=0.0, crop_end=2.0,
                                 onset=None, input_kind='raw', raw_from_start=True)
        self.assertEqual(len(meta_cut), 100)
        self.assertLess(float(meta_cut['center_time'].max()), 2.0)

        # Piece with empty base_rows (gap skipping [0.005, 3.5] s) must not produce NaN
        rec_empty_base = _make_synthetic_recording(
            'H_EMPTY_BASE', n_samples=15000, t0=0.0, dt=1e-4, gap_at=[(50, 3.5)], seed=12
        )
        x_eb, meta_eb = BD.windows(
            rec_empty_base.times, rec_empty_base.values.astype(np.float32),
            crop_start=0.0, onset=None, input_kind='delta',
        )
        self.assertGreater(len(meta_eb), 0)
        self.assertTrue(np.isfinite(x_eb).all())
        self.assertFalse(bool(meta_eb['decided'].any()))

    def test_gap_safety_matches_meld_window_metadata_bit_for_bit(self):
        # Gap 1 inside window [10000, 10200), Gap 2 cleanly on boundary between 19999 and 20000
        rec = _make_synthetic_recording(
            'GAP_SYN', n_samples=35000, t0=0.00004, dt=1e-4,
            gap_at=[(10050, 0.05), (19999, 0.05)], seed=19,
        )
        cfg = _small_cfg(warmup=0.0, startup=0.8, start=0.0)
        vals = rec.values.astype(np.float32)

        for crop_start, crop_end, onset in ((0.0, None, 2.2), (0.3, 2.5, 1.9)):
            _, meta_bd = BD.windows(rec.times, vals, crop_start=crop_start, crop_end=crop_end,
                                    onset=onset, input_kind='raw', raw_from_start=True)
            meta_meld = F.window_metadata(F.crop(rec, crop_start, crop_end), cfg, onset=onset)
            if crop_start == 0.0:
                self.assertNotIn(10199, set(meta_bd['right_sample_index'].to_numpy()))
                self.assertIn(19999, set(meta_bd['right_sample_index'].to_numpy()))
                self.assertIn(20199, set(meta_bd['right_sample_index'].to_numpy()))
            pd.testing.assert_frame_equal(
                meta_bd[['right_sample_index', 'label', 'near_onset']].reset_index(drop=True),
                meta_meld[['right_sample_index', 'label', 'near_onset']].reset_index(drop=True),
                check_dtype=False,
            )
            np.testing.assert_array_equal(
                meta_bd['center_time'].to_numpy(),
                meta_meld['center_time'].to_numpy(),
            )

        # Non-finite values and non-increasing timestamps must raise ValueError
        bad_vals = vals.copy()
        bad_vals[100, 0] = np.nan
        with self.assertRaises(ValueError):
            BD.waveform_windows(rec.times, bad_vals)

        bad_times = rec.times.copy()
        bad_times[50] = bad_times[49]
        with self.assertRaises(ValueError):
            BD.waveform_windows(bad_times, vals)

    def test_zero_houqe_typos(self):
        for rel in ('binary_delta.py', 'binary_delta_healthy_probe.py'):
            text = (HOQUE_DIR / rel).read_text(encoding='utf-8')
            self.assertNotIn('houqe', text.lower(), f'Found "Houqe" typo in {rel}')


class TestMakeScenarios(unittest.TestCase):
    def test_paths_and_negative_start_or_short_piece_guards(self):
        self.assertEqual(
            MS.ONSETS.resolve(),
            (REPO_ROOT / 'outputs' / 'mmd_onset' / 'gpvs_13ch_no_warmup' / 'onsets').resolve(),
        )
        self.assertEqual(
            MS.OUTPUT.resolve(),
            (MAIN_DIR / 'outputs' / 'mmd_no_warmup' / 'scenarios.csv').resolve(),
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            data_dir = td_path / 'data'
            onset_dir = td_path / 'onsets'
            out_csv = td_path / 'scenarios.csv'
            data_dir.mkdir()
            onset_dir.mkdir()

            # F0L: end=9.0 -> original(0.0), healthy_start(2.0, 5.0, 8.0) all >= 1.0 s
            # F0M: end=8.9 -> healthy_start(8.0) has 0.9 < 1.0 -> dropped
            # F1L: end=4.2, onset=1.6 -> onset_after_2 (start=-0.4 < 0) dropped; onset_after_1/1.5 kept;
            #      healthy_start [0, 1.1) kept (1.1 >= 1.0)
            # F2L: end=4.2, onset=1.4 -> healthy_start [0, 0.9) dropped (< 1.0); onset_after_1.5/2 dropped (< 0)
            specs = {
                'F0L': (9.0, None),
                'F0M': (8.9, None),
                'F1L': (4.2, 1.6),
                'F2L': (4.2, 1.4),
            }
            for name, (end_t, onset_t) in specs.items():
                times = np.linspace(0.0, end_t, int(round(end_t * 100)) + 1)
                pd.DataFrame({'Time': times}).to_csv(data_dir / f'{name}.csv', index=False)
                if onset_t is None:
                    pd.DataFrame({'Time': []}).to_csv(onset_dir / f'{name}.csv', index=False)
                else:
                    pd.DataFrame({'Time': [onset_t]}).to_csv(onset_dir / f'{name}.csv', index=False)

            orig = (MS.DATA, MS.ONSETS, MS.OUTPUT, MS.RECORDINGS)
            try:
                MS.DATA = data_dir
                MS.ONSETS = onset_dir
                MS.OUTPUT = out_csv
                MS.RECORDINGS = list(specs.keys())
                MS.main(out_csv)
            finally:
                MS.DATA, MS.ONSETS, MS.OUTPUT, MS.RECORDINGS = orig

            df = pd.read_csv(out_csv)
            self.assertTrue((df['crop_start'] >= 0.0).all(), 'Found negative crop_start')
            for row in df.itertuples(index=False):
                end_t = specs[row.recording][0] if pd.isna(row.crop_end) else float(row.crop_end)
                self.assertGreaterEqual(end_t - float(row.crop_start), 1.0 - 1e-9)

            got = {(r.recording, r.scenario, round(r.crop_start, 6)) for r in df.itertuples(index=False)}
            self.assertIn(('F0L', 'healthy_start', 8.0), got)
            self.assertNotIn(('F0M', 'healthy_start', 8.0), got)
            self.assertIn(('F1L', 'onset_after_1.5', 0.1), got)
            self.assertNotIn(('F1L', 'onset_after_2', -0.4), got)
            self.assertIn(('F1L', 'healthy_start', 0.0), got)
            self.assertNotIn(('F2L', 'healthy_start', 0.0), got)


class TestCLIDeviceSupport(unittest.TestCase):
    def test_scripts_expose_device_cli_flag(self):
        scripts = [
            MELD_DIR / 'train.py',
            MELD_DIR / 'scenarios.py',
            HOQUE_DIR / 'binary_delta.py',
            HOQUE_DIR / 'binary_delta_healthy_probe.py',
        ]
        for script in scripts:
            proc = subprocess.run(
                [sys.executable, str(script), '--help'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f'{script.name} --help failed: {proc.stderr}')
            self.assertIn('--device', proc.stdout, f'{script.name} missing --device CLI option')


if __name__ == '__main__':
    unittest.main()
