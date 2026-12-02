"""Generate the shared target-side test pieces for the no-warm-up run.

crop_start and the optional exclusive crop_end use the original file time.
onset_in_crop is the fault onset relative to the first retained sample.
Healthy pieces have no onset label. A piece needs at least one second of data.
Fault crops place onset 1, 1.5, or 2 seconds after the start.
Run: python make_scenarios.py [--output CSV]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'CSV_Files'
RUN_DIR = HERE / 'outputs' / 'mmd_no_warmup'
ONSETS = HERE.parent / 'outputs/mmd_onset/gpvs_13ch_no_warmup/onsets'
OUTPUT = RUN_DIR / 'scenarios.csv'
RECORDINGS = [f'F{f}{m}' for m in 'LM' for f in (0, 1, 2, 3, 5, 6, 7)]  # F4 has no onset
FAULT_CROPS = {f'onset_after_{delay:g}': delay for delay in (1.0, 1.5, 2.0)}
ONSET_GUARD = 0.5


def read_onsets(folder):
    """Recording -> estimated boundary (original file time, column Time); F0/F4 files are empty."""
    out = {}
    for path in sorted(Path(folder).glob('*.csv')):
        time = pd.read_csv(path).Time
        if len(time):
            out[path.stem] = float(time.iloc[0])
    return out


def main(output=None):
    output = OUTPUT if output is None else output
    onset = read_onsets(ONSETS)
    rows = []
    for name in RECORDINGS:
        times = pd.read_csv(DATA / f'{name}.csv', usecols=['Time']).Time.to_numpy()
        healthy = name.startswith('F0')
        pieces = [('original', 0.0, None)]
        if healthy:
            pieces.extend(('healthy_start', s, None) for s in (2.0, 5.0, 8.0))
        else:
            t = float(onset[name])
            pieces.extend((scenario, t - delay, None) for scenario, delay in FAULT_CROPS.items())
            pieces.append(('healthy_start', 0.0, t - ONSET_GUARD))
        for scenario, start, crop_end in pieces:
            end = times[-1] if crop_end is None else crop_end
            if start < 0 or end - start < 1.0:
                continue
            crop_start = round(start, 6)
            first_time = times[np.searchsorted(times, crop_start)]
            rows.append(dict(scenario=scenario, recording=name, mode=name[2], crop_start=crop_start,
                             crop_end=crop_end,
                             onset_in_crop=np.nan if healthy or scenario == 'healthy_start'
                             else float(onset[name]) - first_time))
    table = pd.DataFrame(rows)
    table.insert(0, 'piece', range(len(table)))
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(table.groupby(['mode', 'scenario']).size().unstack(0).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    main(parser.parse_args().output)
