"""Score the shared target-side pieces with every trained MELD-CNN seed.

The cohort contains every complete 200-sample window from the crop start.
Windows with fewer than 32 descriptors are written with decided = False and p_fault = NaN.
Run: python scenarios.py [--output-dir DIR] [--scenario-file CSV]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import features as F
from model import BinaryCNN1D, predict_proba
from train import load_config, other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--scenario-file', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=None, help='override config train.device')
    args = parser.parse_args()
    cfg = load_config()
    requested = args.device or cfg['train']['device']
    if requested == 'cuda' and not torch.cuda.is_available():
        print('WARNING: CUDA requested but not available; falling back to cpu', flush=True)
        requested = 'cpu'
    device = torch.device(requested)
    output = args.output_dir or Path(cfg['output_dir'])
    pieces = pd.read_csv(args.scenario_file or cfg['scenario_file'])
    cohort_cfg = dict(cfg, start_seconds=0.0)
    for source in ('L', 'M'):
        direction = f'{source}_to_{other(source)}'
        paths = sorted((output / direction).glob('seed_*/checkpoint.pt'))
        if not paths:
            continue
        bundles = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
        bank, scaler = bundles[0]['bank'], bundles[0]['scaler']  # source-only and identical across seeds
        models = []
        for b in bundles:
            assert b['bank'] == bank and b['scaler'] == scaler
            settings = b['config']['model']
            m = BinaryCNN1D(b['in_channels'], settings['hidden_features'], settings['dropout'])
            m.load_state_dict(b['model_state'])
            models.append((b['seed'], m.to(device)))
        frames = {seed: [] for seed, _ in models}
        recs = {}
        for row in pieces[pieces['mode'] == other(source)].itertuples():
            if row.recording not in recs:
                recs[row.recording] = F.read_recording(Path(cfg['data_dir']) / f'{row.recording}.csv', cfg)
            end = getattr(row, 'crop_end', np.nan)
            piece = F.crop(recs[row.recording], row.crop_start, None if np.isnan(end) else end)
            onset = None if np.isnan(row.onset_in_crop) else row.onset_in_crop
            cohort = F.window_metadata(piece, cohort_cfg, onset)
            base, lag, meta = F.raw_sequences(piece, bank, cfg)  # label-free
            x = F.assemble(base, lag, scaler, cfg)
            for seed, model in models:
                p = meta[['right_sample_index']].assign(p_fault=predict_proba(model, x, device))
                f = cohort.merge(p, on='right_sample_index', how='left')
                frames[seed].append(f.assign(piece=row.piece, scenario=row.scenario, decided=f.p_fault.notna(),
                                             time_since_start=f.center_time - cfg['warmup_seconds'],
                                             onset_since_start=np.nan if onset is None else onset - cfg['warmup_seconds']))
        out = output / 'scenarios' / direction
        out.mkdir(parents=True, exist_ok=True)
        for seed, parts in frames.items():
            pd.concat(parts, ignore_index=True).to_csv(out / f'seed_{seed}.csv.gz', index=False)
        print(f'{direction}: {len(frames)} seeds, {sum(len(p) for p in parts)} windows per seed', flush=True)


if __name__ == '__main__':
    main()
