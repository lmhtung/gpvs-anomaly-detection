"""Score pre-fault windows with the same recording's early-fault Delta reference."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from binary_delta import (
    BASE_LEN, GUARD, ONSETS, OUT, RAW, SCENARIOS, SEEDS, WARMUP, WIN,
    read, read_onsets, reference_rows, resolve_device, source_training_data, waveform_windows,
)
from repo_cnn import fit, predict_proba

EARLY_SCENARIOS = ('onset_after_1', 'onset_after_1.5', 'onset_after_2')
DIRECTIONS = ('L_to_M', 'M_to_L')
WORKSPACE_RAW = RAW.parents[2] / 'GPVS-Faults' / 'CSV_Files'
WINDOW_SECONDS = 0.02


def prepare_probes(pieces, onset, raw_dir, probe_windows):
    probes, skipped = [], []
    for recording, group in pieces.groupby('recording', sort=False):
        times, values = read(recording, raw_dir)
        fault_onset = float(onset[recording])
        references = []
        for piece in group.itertuples(index=False):
            raw, starts, centers = waveform_windows(times, values, piece.crop_start)
            case = dict(recording=recording, piece=piece.piece, scenario=piece.scenario)
            mask = reference_rows(centers)
            if not mask.any() or not (centers >= WARMUP + BASE_LEN).any():
                skipped.append(dict(case, reason='no_decision_after_reference'))
                continue
            crop_index = np.searchsorted(times, piece.crop_start)
            first = crop_index + starts[mask][0]
            last = crop_index + starts[mask][-1] + WIN - 1
            reference = raw[mask].mean(axis=(0, 2), keepdims=True)
            metadata = dict(case, onset_s=fault_onset, reference_samples=int(mask.sum()) * WIN,
                            reference_start_s=times[first], reference_end_s=times[last])
            references.append((metadata, reference))

        if not references:
            continue
        # Use the same healthy windows for all available references from this recording.
        stop = min(fault_onset - GUARD, min(meta['reference_start_s'] for meta, _ in references))
        raw, starts, _ = waveform_windows(times, values)
        ends = starts + WIN - 1
        eligible = np.flatnonzero((times[starts] >= times[0] + WARMUP) & (times[ends] < stop))
        if len(eligible) < probe_windows:
            skipped.extend(dict(meta, reason='insufficient_healthy_windows') for meta, _ in references)
            continue
        selected = eligible[-probe_windows:]
        healthy = pd.DataFrame(dict(start_sample_index=starts[selected], end_sample_index=ends[selected],
                                    start_s=times[starts[selected]], end_s=times[ends[selected]]))
        for metadata, reference in references:
            probes.append((metadata, healthy, raw[selected] - reference))
    return probes, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=RAW if RAW.is_dir() else WORKSPACE_RAW)
    parser.add_argument('--output-dir', type=Path, default=OUT / 'healthy_probe')
    parser.add_argument('--direction', choices=DIRECTIONS, nargs='+', default=DIRECTIONS)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--healthy-seconds', type=float, default=1.0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    if not np.isfinite(args.healthy_seconds) or args.healthy_seconds < WINDOW_SECONDS:
        parser.error('--healthy-seconds must be at least 0.02')
    if not args.raw_dir.is_dir():
        parser.error(f'CSV directory not found: {args.raw_dir}')

    probe_windows = int(np.floor(args.healthy_seconds / WINDOW_SECONDS + 1e-9))
    onset = read_onsets(ONSETS)
    pieces = pd.read_csv(SCENARIOS)
    early = pieces[pieces.scenario.isin(EARLY_SCENARIOS)]
    all_metrics, all_skipped = [], []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for direction in args.direction:
        source, target = direction.split('_to_')
        probes, skipped = prepare_probes(early[early['mode'].eq(target)], onset, args.raw_dir, probe_windows)
        all_skipped.extend(dict(row, direction=direction) for row in skipped)
        if not probes:
            continue
        x_train, train = source_training_data(source, onset, args.raw_dir)
        for seed in args.seeds:
            print(f'{direction} seed={seed}: fitting Hoque (Delta) on mode {source}', flush=True)
            model, mu, sd, classes = fit(x_train, train.label.to_numpy(), seed, device)
            if list(classes) != [0, 1]:
                raise ValueError(f'Expected healthy and fault classes in source mode {source}')
            predictions, metrics = [], []
            for meta, healthy, delta in probes:
                prob = predict_proba(model, mu, sd, delta, device)[:, 1]
                flagged = prob >= 0.5
                count = int(flagged.sum())
                predictions.append(healthy.assign(**meta, label=0, p_fault=prob, predicted=flagged.astype(int)))
                metrics.append(dict(meta, healthy_start_s=healthy.start_s.iloc[0],
                                    healthy_end_s=healthy.end_s.iloc[-1],
                                    healthy_windows=len(flagged), false_positive_windows=count,
                                    healthy_samples=len(flagged) * WIN, samples_in_flagged_windows=count * WIN,
                                    false_positive_rate=count / len(flagged)))
            output = args.output_dir / direction / f'seed_{seed}'
            output.mkdir(parents=True, exist_ok=True)
            pd.concat(predictions, ignore_index=True).to_csv(output / 'predictions.csv', index=False)
            detail = pd.DataFrame(metrics)
            detail.to_csv(output / 'metrics.csv', index=False)
            all_metrics.append(detail.assign(direction=direction, seed=seed))

    skipped_frame = pd.DataFrame(all_skipped, columns=['direction', 'recording', 'piece', 'scenario', 'reason'])
    skipped_frame.to_csv(args.output_dir / 'skipped.csv', index=False)
    if not all_metrics:
        parser.exit(1, f'No eligible probes. See {args.output_dir / "skipped.csv"}\n')
    summary = pd.concat(all_metrics, ignore_index=True).groupby(['direction', 'scenario']).agg(
        recording_count=('recording', 'nunique'), seed_count=('seed', 'nunique'),
        healthy_windows=('healthy_windows', 'sum'), false_positive_windows=('false_positive_windows', 'sum'),
        healthy_samples=('healthy_samples', 'sum'), samples_in_flagged_windows=('samples_in_flagged_windows', 'sum'),
    )
    summary['false_positive_rate'] = summary.false_positive_windows / summary.healthy_windows
    summary.to_csv(args.output_dir / 'summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
