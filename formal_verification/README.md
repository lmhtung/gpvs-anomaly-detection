# Formal Verification Suite (Pre-Fix Counterexamples & Post-Fix Proofs)

Zero-dependency Lean 4.16.0 formal verification suite for `gpvs-anomaly-detection`, organized as a paired **Before / After** formal audit:

1. **`FormalAudit_PreFix_2b244ba.lean` (28 theorems — Pre-Fix Audit of historical base `2b244ba`):**
   Formalizes the unpatched repository and provides **machine-checked constructive counterexamples** proving every P0/P1 defect (all of which except `--raw-from-start` persisted in upstream `6b68a4e`):
   - `mmd_warmup_zero_refmax_contamination_bug` — proves `_reference_max` without `_search_window` strictly attenuates target ratios whenever a startup transient exceeds `mSteady` (triggered by default in `6b68a4e` because `mmd_onset/config.yaml` uses `warmup_seconds: 0.0`, inflating `Vabc` `short_reference_max` by `224×–244×`!).
   - `compare_vs_compare_common_delay_40ms_mismatch` — constructive witness of the exact `40 ms` delay discrepancy between `compare.py` (`i - K + 1`) and `compare_common.py` (`i`).
   - `compare_straddling_false_alarm_gives_zero_delay` — constructive witness that an always-alarm detector gets `detected = True` and `delay = 0` in unpatched `compare.py` / `compare_common.py`.
   - `compare_first_run_bridges_gap_unlike_compare_common` — constructive witness that `compare.py:first_run` accepts a gap-bridging run `[199, 399, 10599]` rejected by `compare_common.py`.
   - `hoque_raw_blindfold_caps_recall` — proves the unnecessary 3 s blindfold on `Hoque (Raw)` strictly caps attainable recall whenever post-onset windows fall in `[0, 3 s)` (resolved via `--raw-from-start`).
   - `compare_undecided_dilutes_fpr` — proves counting undecided healthy windows as `pred = 0` strictly dilutes reported FPR.
2. **`FormalAudit_Fixed.lean` (32 theorems — Post-Fix Verification of this branch on top of `6b68a4e`):**
   Carries forward all sound mathematical invariants (including `warmup_seconds = 0.0` default behavior and optional `warmup_seconds = 0.5`) and proves universally that every P0/P1 defect above is eliminated in the patched codebase.

All **60 theorems** (`28 + 32`) compile with **0 warnings**, **0 `sorryAx`**, and **0 `native_decide`** (`Lean.ofReduceBool` / `Lean.trustCompiler`), using only standard Lean 4 core axioms (`propext`, `Classical.choice`, `Quot.sound`, or none).

## Verification Commands

From the repository root (with Lean 4.16.0 on `PATH`, or substituting the full path to `lean.exe`):

```bash
lean formal_verification/FormalAudit_PreFix_2b244ba.lean
lean formal_verification/FormalAudit_Fixed.lean
```

Expected result for BOTH files:
- Exit code `0`
- `0` warnings / `0` errors
- All `#print axioms` lines (`28` in `FormalAudit_PreFix_2b244ba.lean`, `32` in `FormalAudit_Fixed.lean`) contain only subsets of `[propext, Classical.choice, Quot.sound]` (or `does not depend on any axioms`) — zero `sorryAx` and zero compiler-trust axioms.

## Post-Fix Theorem Inventory (`FormalAudit_Fixed.lean`, 32 Theorems)

### Part A — `mmd_onset/` (`detector.py`, `joint.py`, `refinement.py`, `selection.py`)

| Theorem | Status | Property Verified |
|---|---|---|
| `mmd_window_disjoint_support` | Invariant | Left and right context descriptors around split `s` have strictly disjoint raw sample indices (`< s` vs `≥ s`). |
| `rangeSum1_eq_directSum1` | Invariant | 1D prefix-sum range query equals exact direct summation. |
| `sum1_sub` | Invariant | Linearity of 1D prefix sums under subtraction. |
| `rect2D_eq_double_rangeSum` | Invariant | 2D integral-image rectangle query equals exact double sum over `[a, b) × [c, d)`. |
| `mmd_vstat_rank1_nonneg` | Invariant | Rank-1 PSD V-statistic MMD² is algebraically `≥ 0`, justifying the negative-value tolerance guard. |
| `mean_shift_sse_identity` | Invariant | Exact algebraic equivalence of two-segment least-squares SSE reduction and mean-shift gain. |
| **`mmd_fixed_refmax_immune_to_pre_search_transient`** | **Post-fix (P0)** | Universal proof that restricting `_reference_max` and `joint._columns` to `_search_window` (`[searchStart, searchEnd]`) makes the F0 reference maximum invariant to arbitrary pre-search startup transients under `warmup_seconds = 0.0` and bounded by `mSteady`. |
| `mmd_refinement_bracket_safety` | Invariant | Cycle-residual refinement bracket never underflows or crosses segment start. |
| `mmd_f0_insample_cannot_exceed_threshold` | Invariant | In-sample F0 scores lie strictly below `mult * max(inSamplePeak, minThresh, holdout)` when `mult > 1`. |

### Part B — `main-detection/MELD-CNN/` (`config.yaml`, `features.py`, `model.py`, `train.py`)

| Theorem | Status | Property Verified |
|---|---|---|
| `meld_bounds_strict_causality_and_disjointness` | Invariant | Adjacent left/right contexts are strictly disjoint and access only samples `< e`. |
| `meld_lag_bounds_strict_causality_and_disjointness` | Invariant | Lagged older/recent contexts respect `firstAllowed`, are disjoint, and access only samples `< e`. |
| `meld_sequence_strict_causality` | Invariant | Every step `s ∈ 0..31` of the `[140, 32]` sequence uses only samples `≤ right_sample_index`. |
| **`meld_first_decided_window`** | **Default (`warmup = 0.0`)** | Exact first decided evaluation window under `warmup_seconds = 0.0`: `m = 16` (`evalEnd = 3400 = 0.34 s`, `right = 3399`, `center = 0.33 s`). |
| `meld_warmup_05_first_decided_window` | Optional (`warmup = 0.5`) | Exact first decided evaluation window when `warmup_seconds = 0.5` (`m = 41`, `right = 8399`, `center = 0.83 s`, `16` undecided cohort windows, zero samples `< 5000`). |
| `meld_channel_mask_and_dropout_alignment` | Invariant | Exact bijection between 13-variable × scale channel layout, `expanded_masks` tiling, and `feature_dropout` grouping. |
| `meld_pre_onset_training_zero_contamination` | Invariant | `0.5 s` guard ensures every `label = 0` training window ends strictly before `onset`. |
| `meld_post_7s_all_contrasts_inside_fault` | Structural bound | Once `e ≥ onset + 7.0 s`, both halves of every adjacent/lagged contrast lie inside the post-onset regime. |

### Part C — `main-detection/Hoque/`, `compare.py`, `compare_common.py`

| Theorem | Status | Property Verified |
|---|---|---|
| `hoque_delta_faulty_start_cancels_step` | Structural bound | `Hoque (Delta)` 3 s reference cancels a constant step fault identically to `0` on `faulty_start`. |
| `hoque_delta_early_fault_attenuation` | Structural bound | Step fault at window `m < B` inside the reference shrinks post-fault delta by `m / B`. |
| `compare_undecided_dilutes_fpr` | Invariant | Counting `u > 0` undecided normal windows as `pred = 0` strictly dilutes all-cohort FPR, justifying exporting `false_alarm_decided` and `decision_coverage`. |
| **`hoque_raw_fixed_full_decision_coverage`** | **Post-fix (P1)** | `Hoque (Raw)` with `--raw-from-start` has `decided = n` and `undecided = 0` on any cohort of length `n` — 100% decision coverage, zero undecided-TN FPR dilution, and zero blindfold recall cap. |
| **`compare_and_compare_common_delay_exact_agreement`** | **Post-fix (P0)** | Universal exact agreement of `compare.events()` and `compare_common.common_events()` whenever `onset ≥ START` (same `confirmDelay`, `firstFlagDelay`, `detected`, `straddled`, `falseAlarm`, `cleanDetected`), eliminating the `40 ms` mismatch. |
| **`compare_fixed_straddling_fa_never_counts_as_detection`** | **Post-fix (P0)** | Universal proof that a detector latched `true` across `[onsetIdx - k, onsetIdx + k)` outputs `falseAlarm = true`, `straddled = true`, `detected = false`, `cleanDetected = false`, and `confirmDelay = none`. |
| **`compare_fixed_early_onset_edge_still_detected`** | **Post-fix (P0)** | Universal proof that `e < k` early pre-onset alarm windows (`e ∈ {0, 1, 2}` for `k = 3`) preceded by quiet operation and followed by `k` post-onset alarm windows still count as `detected = true`, `cleanDetected = true`. |
| **`compare_fixed_resets_across_gap`** | **Post-fix (P1)** | Universal proof that no `k`-window run crossing a sample-index gap (`right g + stride ≠ right (g + 1)`) can confirm in either `compare.py` or `compare_common.py`, plus constructive witness on `[199, 399, 10599]`. |

### Part D — `leakage/` Module Invariants & Exact Parameter Counts

| Theorem | Status | Property Verified |
|---|---|---|
| `leakage_f0_embargo_disjointness` | Invariant | Adjacent F0 calibration blocks are strictly separated by `> embargo`. |
| `leakage_g_masks_disjoint_and_separated` | Invariant | Pre-onset and post-onset window masks in `leakage/core/g.py` are disjoint. |
| `leakage_g_pre_post_gap` | Invariant | Every pre-onset window ends strictly before every post-onset window by `> preGuard + postGuard`. |
| `leakage_blocked_split_disjoint` | Invariant | 60% train / 5% embargo / 35% test blocked split has strictly disjoint indices. |
| `leakage_random_split_partition` | Invariant | Boolean random-split assignment and its negation form an exact partition. |
| `meld_cnn_exact_parameter_count` | Invariant | Layer-by-layer verification that `MELD-CNN` has exactly `230,018` trainable parameters. |
| `hoque_binary_cnn_exact_parameter_count` | Invariant | Layer-by-layer verification that `Hoque` binary CNN has exactly `26,050` trainable parameters. |
