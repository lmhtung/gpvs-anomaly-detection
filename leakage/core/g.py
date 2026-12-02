"""G: onset sensitivity, onset-independent prefixes and F0 calibration audit.

Engine for the G checks; run through the entry scripts in replication/, extension/ and archive/.
All labels based on an estimated onset are proxy labels, not physical ground truth.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]  # anomaly-detection/
sys.path.insert(0, str(ROOT))
from mmd_onset.configuration import load_config
from mmd_onset.data import Recording, read_recording
from e_b import CH, NAMES, SETS

FEATURE_SETS = ("all", "Vpv_mean_only", "drop_Vpv_Ipv_mean", "drop_all_DC_mean", "AC_rms_only")
CONTROL_SETS = ("all", "drop_Vpv_Ipv_mean", "drop_all_DC_mean")


@dataclass
class Windows:
    recording: Recording
    x: np.ndarray
    rows: pd.DataFrame
    onset: float | None


def make_windows(recording, seconds=.1, onset=None):
    """One fixed grid per segment, shared by ALL onset/guard-band scenarios.

    Store the first/last raw sample of each window. A scenario may select a
    complete window, but cannot move it or join samples across a timestamp gap.
    """
    width = int(round(seconds / recording.dt))
    if width < 2:
        raise ValueError("Classification windows need at least two samples")
    values, rows = [], []
    for segment in np.unique(recording.segment_id):
        positions = np.flatnonzero(recording.segment_id == segment)
        for start in range(int(positions[0]), int(positions[-1]) + 2 - width, width):
            stop = start + width
            raw = recording.values.iloc[start:stop][CH].to_numpy(float)
            # Same 20 descriptors as E/B, allowing sampling rates other than 10 kHz.
            dc, ac = raw[:, [0, 1, 2, 9, 10, 11, 12]], raw[:, [3, 4, 5, 6, 7, 8]]
            values.append(np.r_[dc.mean(0), dc.std(0), np.sqrt((ac * ac).mean(0))])
            rows.append(dict(window_index=len(rows), recording=recording.name,
                             segment_id=int(segment),
                             sample_start=int(recording.sample_index[start]),
                             sample_stop=int(recording.sample_index[stop - 1]) + 1,
                             elapsed_start=float(recording.elapsed[start]),
                             elapsed_last=float(recording.elapsed[stop - 1])))
    if not rows:
        raise ValueError(f"{recording.name}: no complete classification windows")
    return Windows(recording, np.asarray(values), pd.DataFrame(rows), onset)


def read_onset(path, recording):
    """Read an optional onset and check its coordinates against the source CSV."""
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.empty:
        return None
    if len(frame) != 1:
        raise ValueError(f"{path}: expected at most one onset")
    row = frame.iloc[0]
    sample = float(row.sample_index)
    if not np.isfinite(sample) or not sample.is_integer():
        raise ValueError(f"{path}: invalid sample_index")
    at = int(np.searchsorted(recording.sample_index, int(sample)))
    if (at >= len(recording.time) or recording.sample_index[at] != int(sample)
            or not np.isclose(recording.time[at], row.Time, rtol=0, atol=1e-10)):
        raise ValueError(f"{path}: onset does not match the source CSV")
    elapsed = float(recording.elapsed[at])
    if "elapsed" in frame and not np.isclose(elapsed, row.elapsed, rtol=0, atol=1e-10):
        raise ValueError(f"{path}: elapsed does not match the source CSV")
    if recording.name.startswith("F0"):
        raise ValueError(f"{path}: healthy reference has a saved onset")
    return elapsed


def masks(windows, shift, pre_guard, post_guard, f0_end=8.):
    rows = windows.rows
    empty = np.zeros(len(rows), bool)
    if windows.recording.name.startswith("F0"):
        return rows.elapsed_last.to_numpy() < f0_end, empty, "healthy_reference"
    if windows.onset is None:
        return empty, empty.copy(), "no_confirmed_onset"
    onset = windows.onset + shift
    if not windows.recording.elapsed[0] <= onset <= windows.recording.elapsed[-1]:
        return empty, empty.copy(), "shifted_onset_outside_record"
    return (rows.elapsed_last.to_numpy() < onset - pre_guard,
            rows.elapsed_start.to_numpy() >= onset + post_guard, "estimated_onset")


def split_indices(rows, seed, kind):
    """Random assignments stay fixed for a raw window across all scenarios."""
    n = len(rows)
    if kind == "blocked":
        return np.arange(int(.6 * n)), np.arange(int(.65 * n), n)
    if kind != "random":
        raise ValueError(f"Unknown split {kind}")
    name = rows.recording.iloc[0]
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(name[1]), ord(name[-1])]))
    assignments = rng.random(int(rows.window_index.max()) + 1)[rows.window_index.to_numpy()] < .5
    return np.flatnonzero(assignments), np.flatnonzero(~assignments)


def can_split(rows, seeds):
    return len(rows) >= 4 and all(
        len(a) > 0 and len(b) > 0
        for kind in ("random", "blocked") for seed in seeds
        for a, b in [split_indices(rows, seed, kind)])


def forest(seed, args, balanced=False):
    return RandomForestClassifier(n_estimators=args.trees, random_state=seed, n_jobs=args.jobs,
                                  class_weight="balanced" if balanced else None)


def identity(records, selected, names, meta, args):
    result = []
    if len(names) < 2:
        return result
    for feature_set in args.feature_sets:
        cols = SETS[feature_set]
        for kind in ("random", "blocked"):
            for seed in args.seeds:
                train_x, train_y, tests = [], [], []
                for i, name in enumerate(names):
                    w = records[name]
                    chosen = np.flatnonzero(selected[name])
                    a, b = split_indices(w.rows.iloc[chosen], seed, kind)
                    train_x.append(w.x[chosen[a]][:, cols])
                    train_y.extend([i] * len(a))
                    tests.append((name, chosen[b], len(a), i))
                model = forest(seed, args).fit(np.vstack(train_x), train_y)
                for name, test, n_train, label in tests:
                    recall = float(np.mean(model.predict(records[name].x[test][:, cols]) == label))
                    result.append(dict(**meta, feature_set=feature_set, split=kind, seed=seed,
                                       recording=name, n_records=len(names), chance=1 / len(names),
                                       n_train=n_train, n_test=len(test), recall=recall))
    return result


def detection(records, selections, normals, faults, meta, args):
    """LORO proxy-state detection; target also represents an unseen fault type.

    Normal-source and positive-source cohorts are held fixed across the grid.
    No threshold is selected using the held-out record; the RF cut is fixed at .5.
    """
    result = []
    if len(faults) < 2:
        return result
    for feature_set in args.control_feature_sets:
        cols = SETS[feature_set]
        for seed in args.seeds:
            for held in faults:
                x, y = [], []
                for name in normals:
                    if name == held:
                        continue
                    pre, post = selections[name]
                    x.append(records[name].x[pre][:, cols]); y.extend([0] * int(pre.sum()))
                    if name in faults:
                        x.append(records[name].x[post][:, cols]); y.extend([1] * int(post.sum()))
                model = forest(seed, args, balanced=True).fit(np.vstack(x), y)
                pre, post = selections[held]
                test = np.r_[np.flatnonzero(pre), np.flatnonzero(post)]
                labels = np.r_[np.zeros(pre.sum(), int), np.ones(post.sum(), int)]
                probability = model.predict_proba(records[held].x[test][:, cols])[:, 1]
                prediction = probability > .5  # Match the original E control.
                fpr = float(prediction[labels == 0].mean())
                tpr = float(prediction[labels == 1].mean())
                result.append(dict(**meta, feature_set=feature_set, seed=seed, recording=held,
                                   n_records=len(faults), n_normal_sources=len(normals) - 1,
                                   n_fault_sources=len(faults) - 1,
                                   n_pre=int(pre.sum()), n_post=int(post.sum()), fpr=fpr, tpr=tpr,
                                   bal_acc=(1 - fpr + tpr) / 2,
                                   auc=roc_auc_score(labels, probability)))
    return result


def add_reference_delta(frame, keys, metrics):
    if frame.empty:
        return frame.assign(**{name: pd.Series(dtype=float) for metric in metrics
                               for name in (f'reference_{metric}', f'delta_{metric}')})
    reference = frame.loc[frame.is_reference, [*keys, *metrics]].rename(
        columns={metric: f"reference_{metric}" for metric in metrics})
    result = frame.merge(reference, on=keys, how="left", validate="many_to_one")
    for metric in metrics:
        result[f"delta_{metric}"] = result[metric] - result[f"reference_{metric}"]
    return result


def sensitivity(records, args, output):
    grid = list(itertools.product(args.shifts, args.pre_guards, args.post_guards))
    reference = (0., .5, .2)  # Original E/B setting; always included.
    grid = list(dict.fromkeys([reference, *grid]))
    selections, coverage, metadata = {}, [], {}
    for number, (shift, pre_guard, post_guard) in enumerate(grid):
        scenario = f"s{number:03d}"
        metadata[scenario] = dict(scenario=scenario, shift_seconds=shift,
                                  pre_guard_seconds=pre_guard, post_guard_seconds=post_guard,
                                  is_reference=(shift, pre_guard, post_guard) == reference)
        selections[scenario] = {}
        for name, w in records.items():
            pre, post, status = masks(w, shift, pre_guard, post_guard, args.f0_end)
            selections[scenario][name] = (pre, post)
            baseline_pre, baseline_post, _ = masks(w, *reference, args.f0_end)
            labels = np.where(pre, 0, np.where(post, 1, -1))
            baseline = np.where(baseline_pre, 0, np.where(baseline_post, 1, -1))
            coverage.append(dict(**metadata[scenario], recording=name, mode=name[-1], status=status,
                                 n_pre=int(pre.sum()), n_post=int(post.sum()),
                                 changed_window_fraction=float(np.mean(labels != baseline)),
                                 identity_available=can_split(w.rows.loc[pre], args.seeds),
                                 detection_available=bool(pre.any() and post.any())))
    coverage = pd.DataFrame(coverage)
    identity_rows, detection_rows, cohorts = [], [], []
    for mode in args.modes:
        names = sorted(name for name in records if name[-1] == mode)
        view = coverage[coverage['mode'] == mode]
        normals = [name for name in names if view.loc[view.recording == name, 'identity_available'].all()]
        faults = [name for name in normals if view.loc[view.recording == name, 'detection_available'].all()]
        for name in names:
            cohorts.append(dict(mode=mode, recording=name, identity_common=name in normals,
                                detection_common=name in faults,
                                normal_training_common=name in normals,
                                reason=("common_cohort" if name in faults else
                                        "normal_only_or_insufficient_post" if name in normals else
                                        "missing_onset_or_insufficient_pre_in_grid")))
        if len(normals) < 2:
            raise ValueError(f"{mode}: fewer than two common identity records; inspect the grid")
        print(f"[G sensitivity] {mode}: identity={normals}; detection={faults}", flush=True)
        for scenario, chosen in selections.items():
            meta = dict(mode=mode, **metadata[scenario])
            identity_rows.extend(identity(records, {n: chosen[n][0] for n in normals}, normals, meta, args))
            detection_rows.extend(detection(records, chosen, normals, faults, meta, args))
            print(f"[G sensitivity] {mode}/{scenario} complete", flush=True)
    pd.DataFrame(cohorts).to_csv(output / "G_cohorts.csv", index=False)
    coverage.to_csv(output / "G_coverage.csv", index=False)
    meta_columns = ['mode', *metadata['s000']]
    id_columns = [*meta_columns, 'feature_set', 'split', 'seed', 'recording', 'n_records',
                  'chance', 'n_train', 'n_test', 'recall']
    control_columns = [*meta_columns, 'feature_set', 'seed', 'recording', 'n_records',
                       'n_normal_sources', 'n_fault_sources', 'n_pre', 'n_post',
                       'fpr', 'tpr', 'bal_acc', 'auc']
    ids = add_reference_delta(pd.DataFrame(identity_rows, columns=id_columns),
                              ['mode', 'feature_set', 'split', 'seed', 'recording'], ['recall'])
    controls = add_reference_delta(pd.DataFrame(detection_rows, columns=control_columns),
                                  ['mode', 'feature_set', 'seed', 'recording'], ['bal_acc', 'auc', 'fpr', 'tpr'])
    ids.to_csv(output / "G_identity.csv", index=False)
    controls.to_csv(output / "G_detection.csv", index=False)
    summary(ids, ['mode', 'scenario', 'shift_seconds', 'pre_guard_seconds', 'post_guard_seconds',
                  'is_reference', 'feature_set', 'split', 'n_records', 'chance'],
            ['recall', 'delta_recall']).to_csv(output / "G_identity_summary.csv", index=False)
    summary(controls, ['mode', 'scenario', 'shift_seconds', 'pre_guard_seconds', 'post_guard_seconds',
                       'is_reference', 'feature_set', 'n_records'],
            ['bal_acc', 'auc', 'fpr', 'tpr', 'delta_bal_acc']).to_csv(
                output / "G_detection_summary.csv", index=False)


def summary(frame, keys, metrics):
    """Macro-average records within a seed, then summarize seeds (NOT a CI)."""
    if frame.empty:
        return pd.DataFrame(columns=[*keys, *[f'{m}_{s}' for m in metrics
                                              for s in ('mean', 'std', 'min', 'max')], 'n_seeds'])
    seed_means = frame.groupby([*keys, 'seed'], dropna=False)[metrics].mean().reset_index()
    result = seed_means.groupby(keys, dropna=False)[metrics].agg(['mean', 'std', 'min', 'max'])
    result.columns = ['_'.join(c) for c in result.columns]
    counts = seed_means.groupby(keys, dropna=False).size().rename('n_seeds')
    return result.join(counts).reset_index()


def prefixes(records, args, output):
    coverage, results = [], []
    for end in args.prefix_ends:
        for mode in args.modes:
            for cohort in ('eb_records', 'including_F4'):
                names = sorted(n for n in records if n[-1] == mode and
                               (cohort == 'including_F4' or not n.startswith('F4')))
                selected = {n: records[n].rows.elapsed_last.to_numpy() < end for n in names}
                # Match the number of windows across records; retain the earliest ones.
                # No onset is consulted, including for F4.
                count = min(int(mask.sum()) for mask in selected.values())
                for name in names:
                    original = int(selected[name].sum())
                    keep = np.flatnonzero(selected[name])[:count]
                    mask = np.zeros(len(records[name].rows), bool); mask[keep] = True
                    selected[name] = mask
                    coverage.append(dict(mode=mode, cohort=cohort, prefix_end=end, recording=name,
                                         available_windows=original, matched_windows=count,
                                         split_available=can_split(records[name].rows.loc[mask], args.seeds)))
                eligible = all(can_split(records[n].rows.loc[selected[n]], args.seeds) for n in names)
                if eligible:
                    results.extend(identity(records, selected, names,
                                            dict(mode=mode, cohort=cohort, prefix_end=end), args))
                print(f"[G prefix] {mode}/{cohort}, end={end:g}s, n={count}, eligible={eligible}", flush=True)
    pd.DataFrame(coverage).to_csv(output / "G_prefix_coverage.csv", index=False)
    frame = pd.DataFrame(results, columns=['mode', 'cohort', 'prefix_end', 'feature_set',
                                          'split', 'seed', 'recording', 'n_records', 'chance',
                                          'n_train', 'n_test', 'recall'])
    frame.to_csv(output / "G_prefix_identity.csv", index=False)
    summary(frame, ['mode', 'cohort', 'prefix_end', 'feature_set', 'split', 'n_records', 'chance'],
            ['recall']).to_csv(output / "G_prefix_summary.csv", index=False)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=ROOT / 'mmd_onset/config.yaml')
    parser.add_argument('--data-dir', type=Path, help='Override data_dir from the MMD config')
    parser.add_argument('--onset-run', type=Path, default=ROOT / 'outputs/mmd_onset/gpvs_13ch_no_warmup')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'leakage/results/G')  # entry scripts override this
    parser.add_argument('--run-name', default='gpvs_g')
    parser.add_argument('--sections', nargs='+', choices=['sensitivity', 'prefix', 'calibration'],
                        default=['sensitivity', 'prefix', 'calibration'])
    parser.add_argument('--modes', nargs='+', choices=['L', 'M'], default=['L', 'M'])
    parser.add_argument('--shifts', nargs='+', type=float, default=[-.25, -.1, 0., .1, .25])
    parser.add_argument('--pre-guards', nargs='+', type=float, default=[.2, .5, 1.])
    parser.add_argument('--post-guards', nargs='+', type=float, default=[.2])
    parser.add_argument('--prefix-ends', nargs='+', type=float, default=[2., 3., 4.])
    parser.add_argument('--f0-end', type=float, default=8.)
    parser.add_argument('--window-seconds', type=float, default=.1)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--trees', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--feature-sets', nargs='+', choices=list(SETS), default=list(FEATURE_SETS))
    parser.add_argument('--control-feature-sets', nargs='+', choices=list(SETS), default=list(CONTROL_SETS))
    parser.add_argument('--f0-embargo-seconds', type=float, default=.1)
    parser.add_argument('--rotate-f0-blocks', action='store_true',
                        help='Add two retrospective cyclic role assignments; default is chronological')
    args = parser.parse_args(argv)
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_name):
        parser.error('run-name must be a single safe directory name')
    for key in ('shifts', 'pre_guards', 'post_guards', 'prefix_ends', 'seeds', 'sections', 'modes',
                'feature_sets', 'control_feature_sets'):
        setattr(args, key, list(dict.fromkeys(getattr(args, key))))
    numeric = [*args.shifts, *args.pre_guards, *args.post_guards, *args.prefix_ends,
               args.f0_end, args.window_seconds, args.f0_embargo_seconds]
    if not np.isfinite(numeric).all():
        parser.error('numeric arguments must be finite')
    if (min([*args.pre_guards, *args.post_guards, args.f0_embargo_seconds]) < 0
            or min([*args.prefix_ends, args.f0_end, args.window_seconds]) <= 0
            or min(args.seeds) < 0 or args.trees < 1 or args.jobs == 0):
        parser.error('invalid guard, duration, seed, tree count or jobs')
    return args


def run(args):
    config = load_config(args.config)
    if args.data_dir is not None:
        config['data_dir'] = str(args.data_dir.resolve())
    if min(args.prefix_ends) <= config['warmup_seconds']:
        raise ValueError('prefix-ends must be later than warmup_seconds')
    records, inputs = {}, {}
    for mode in args.modes:
        for k in range(8):
            name = f'F{k}{mode}'
            path = Path(config['data_dir']) / f'{name}.csv'
            if args.sections == ['calibration'] and k != 0:
                continue
            recording = read_recording(path, config['warmup_seconds'], config['gap_factor'], CH)
            onset = None
            if 'sensitivity' in args.sections:
                onset_path = args.onset_run / 'onsets' / f'{name}.csv'
                onset = read_onset(onset_path, recording)
                inputs[str(onset_path.resolve())] = sha256(onset_path)
            records[name] = make_windows(recording, args.window_seconds, onset)
            inputs[str(path.resolve())] = sha256(path)
    output = args.output_root / args.run_name
    for protected in (Path(config['data_dir']), args.onset_run):
        a, b = output.resolve(), protected.resolve()
        if a == b or a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError('G output must not overlap raw CSVs or the source onset run')
    output.parent.mkdir(parents=True, exist_ok=True)
    version = 1
    while output.exists():
        version += 1
        output = args.output_root / f'{args.run_name}_v{version}'
    output.mkdir()
    snapshots = output / 'source_snapshot'; snapshots.mkdir()
    for folder in (Path(__file__).parent, ROOT / 'mmd_onset'):
        target = snapshots / folder.name; target.mkdir()
        for path in folder.iterdir():
            if path.is_file() and path.suffix in ('.py', '.yaml'):
                shutil.copyfile(path, target / path.name)
    inputs[str(args.config.resolve())] = sha256(args.config)
    onset_config = args.onset_run / 'config_used.yaml'
    if 'sensitivity' in args.sections and onset_config.is_file():
        inputs[str(onset_config.resolve())] = sha256(onset_config)
        shutil.copyfile(onset_config, output / 'onset_config_used.yaml')
    manifest = dict(status='running', arguments={k: str(v) if isinstance(v, Path) else v
                                                for k, v in vars(args).items()},
                    mmd_config=config, input_sha256=inputs,
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  pandas=pd.__version__, sklearn=sklearn.__version__),
                    label_status='estimated_onset_proxy; fixed prefixes are not independently verified healthy',
                    classification_grid='fixed nonoverlapping grid per timestamp segment',
                    detection_threshold=.5, uncertainty='seed variability, not a population confidence interval')
    manifest_path = output / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    pd.concat([w.rows.assign(**{n: w.x[:, i] for i, n in enumerate(NAMES)})
               for w in records.values()], ignore_index=True).to_csv(output / 'windows.csv', index=False)
    try:
        if 'sensitivity' in args.sections:
            sensitivity(records, args, output)
        if 'prefix' in args.sections:
            prefixes(records, args, output)
        if 'calibration' in args.sections:
            from g_calibration import calibration
            calibration({n: w.recording for n, w in records.items() if n.startswith('F0')},
                        config, args, output)
    except Exception as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        raise
    manifest['status'] = 'complete'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Output: {output.resolve()}', flush=True)
    return output


if __name__ == '__main__':
    run(parse_args())
