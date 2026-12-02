# Audit Bug Fixes & Verification Changelog

Rebased cleanly onto `lmhtung/gpvs-anomaly-detection@6b68a4e` while **preserving upstream's `warmup_seconds: 0.0` protocol, `main-detection/MELD-CNN/` layout, 68-piece scenario suite, `retrain.py`, `compare_starts.py`, and bilingual documentation**, and fixing all remaining verified algorithmic, evaluation, safety, performance, and path defects.

## Summary of Fixes

### 1. `mmd_onset/` — Eliminate `224×–244×` Startup-Transient Contamination in F0 Calibration (P0)
- **Root cause:** With `warmup_seconds: 0.0` (the default in `6b68a4e`), `mmd_onset/detector.py:_reference_max()` and `mmd_onset/joint.py:_columns()` took the maximum over *all* valid splits including `[0.0, 0.5 s)` outside `search_start_seconds`, inflating `short_reference_max` on PMU channels by up to **`224×` (L) / `244×` (M)** on `Vabc`, **`45.8×`** on `Vf`, and **`11.4×`** on `Iabc`.
- **Fix:** Added `_search_window(recording, frames, config)` in `mmd_onset/detector.py` and applied it consistently in `aggregate()`, `_reference_max()`, and `mmd_onset/joint.py:_columns()`.
- **Impact:** All 12 GPVS confirmed onsets match upstream `gpvs_13ch_no_warmup` to **`0.0000 ms`**, while eliminating the `224×–244×` PMU startup desensitization.
- **Tests:** 3 regression tests added to `mmd_onset/tests/test_mmd.py` (15 total).

### 2. `main-detection/compare.py` & `compare_common.py` — Unify Event Semantics & FPR Transparency (P0/P1)
- **Root causes:**
  1. `compare.py:first_run()` returned `i - K + 1` (1st window) while `compare_common.py:confirmations()` returned `i` (3rd confirming window), causing a **`40 ms` delay discrepancy** on identical predictions.
  2. `compare.py:first_run()` did not verify `right_sample_index` contiguity (`WINDOW_STRIDE = 200`), allowing a confirmation run to bridge a timestamp gap.
  3. Both scripts rewarded a detector already latched in a pre-onset false alarm (`≥ K` consecutive pre-onset flags extending across the onset) as `detected = True, delay = 0`.
  4. `compare.py:window_metrics()` and `write_healthy_window_metrics()` reported only all-cohort `false_alarm` (counting undecided windows as normal), without exporting decided-only rates alongside it.
- **Fix:** Unified gap-safe `confirmations()` and `straddles_pre_onset_alarm()` in `compare.py` (reused by `compare_common.py`), aligned both scripts on `confirmation_delay_s` + `first_flag_delay_s`, added `straddled_false_alarm` and `clean_detected`, and exported `false_alarm_decided`, `recall_decided`, and `decision_coverage` alongside all-cohort metrics (fully compatible with `compare_starts.py`).
- **Tests:** 8 regression & end-to-end tests in `main-detection/tests/test_compare.py` (covering `compare.py`, `compare_common.py`, and `compare_starts.py`).

### 3. `main-detection/MELD-CNN/` — Bit-Exact Single-Pass Speedup, Numerical Guards & CLI (P1/P2)
- **Fix in `MELD-CNN/features.py`:**
  - Added single-pass `_all_profiles()` sharing pairwise distances and 2D kernel integral images across adjacent + lagged MMD contexts (eliminating duplicate `descriptors()` and duplicate `[N, N]` `gaussian_kernel` / `cumsum` passes -> ~3× faster, numerically equivalent).
  - Added `_kernel_integral()` / `_integral_scores()` negative-tolerance and finiteness guard (`1e-8 * max(1, max|K|)`) matching `mmd_onset/detector.py`.
  - Standardized elapsed-time bounds (`rec.times - rec.times[0]`) in `descriptors()`, `_all_profiles()`, `lag_raw()`, `fit_bank()`, and `window_metadata()` while keeping `onset` comparisons in original `rec.times` coordinates; added finite-timestamp validation and empty-crop `ValueError` guard.
- **Fix in `MELD-CNN/train.py` & `scenarios.py`:** Added optional `--device {cpu,cuda}` CLI override (defaulting to `config.yaml`'s `cpu`).

### 4. `main-detection/Hoque/` & `make_scenarios.py` — Validation, Gap Safety & Empty-Base Guard (P1)
- **Fix in `Hoque/binary_delta.py`:** Added `_validate_and_segment()` matching `MELD-CNN/features.py` (finite/10 kHz/monotonic validation + gap-free windowing), guarded empty `base_rows` in delta mode (no silent `NaN` propagation), guarded empty crops and single-class `roc_auc_score`, and added `--device {cpu,cuda}` CLI option (also in `binary_delta_healthy_probe.py`).
- **Fix in `make_scenarios.py`:** Added defensive `start < 0` guard alongside `end - start < 1.0`.
- **Tests:** 11 regression tests in `main-detection/tests/test_features_and_hoque.py`.

### 5. `leakage/` — Repair Broken Default Paths, Zero-Onset & Gap-Safe Windowing (P2)
- **Fix in `leakage/core/e_b.py` & `g.py`:** Fixed default paths (`data/CSV_Files` and `outputs/mmd_onset/gpvs_13ch_no_warmup`), replaced falsy `if on:` with `if on is not None:`, and added gap-safe `_feats_segmented()`.
- **Tests:** 3 regression tests added to `leakage/tests/test_g.py` (15 total).

### 6. Automated Test Runner & Lean 4.16.0 Formal Proofs
- Added zero-dependency `run_tests.py` covering all 49 unit/regression tests across all 4 modules (`15` mmd_onset + `15` leakage + `11` features/Hoque + `8` compare/compare_common/compare_starts).
- Added `formal_verification/` with 60 machine-checked Lean 4.16.0 theorems (`28` pre-fix counterexamples + `32` post-fix proofs, 0 warnings, 0 `sorryAx`, 0 `native_decide`).
