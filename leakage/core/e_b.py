"""Experiments E (shortcut localisation) and B (record-partition null) on GPVS-Faults.

Pre-onset windows (physically normal for every record) come from onsets produced
by mmd_onset. F4 has no onset and is excluded everywhere.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]  # anomaly-detection/
CSV = ROOT / "data" / "CSV_Files"
ONSET = ROOT / "outputs/mmd_onset/gpvs_13ch_no_warmup/onsets"
OUT = ROOT / "leakage/results"

CH = ["Ipv", "Vpv", "Vdc", "ia", "ib", "ic", "va", "vb", "vc", "Iabc", "If", "Vabc", "Vf"]
DC = [0, 1, 2, 9, 10, 11, 12]
AC = [3, 4, 5, 6, 7, 8]
NAMES = ([f"mean_{CH[i]}" for i in DC] + [f"std_{CH[i]}" for i in DC]
         + [f"rms_{CH[i]}" for i in AC])
W = 1000                    # 0.1 s at 10 kHz
WARMUP, PRE_BUF, POST_BUF, F0_END = 0.5, 0.5, 0.2, 8.0
RECS = [0, 1, 2, 3, 5, 6, 7]
SEEDS = 10
NJ = 4


def feats(x):
    n = len(x) // W
    if n == 0:
        return np.empty((0, len(NAMES)))
    x = x[: n * W].reshape(n, W, -1)
    return np.hstack([x[:, :, DC].mean(1), x[:, :, DC].std(1),
                      np.sqrt((x[:, :, AC] ** 2).mean(1))])


def _feats_segmented(x, seg_id, mask):
    if not mask.any():
        return np.empty((0, len(NAMES)))
    x_sel, s_sel = x[mask], seg_id[mask]
    blocks = [feats(x_sel[s_sel == s]) for s in np.unique(s_sel)]
    blocks = [b for b in blocks if len(b)]
    return np.vstack(blocks) if blocks else np.empty((0, len(NAMES)))


def load():
    data = {}
    for mode in "LM":
        data[mode] = {}
        for k in RECS:
            rec = f"F{k}{mode}"
            d = pd.read_csv(CSV / f"{rec}.csv")
            t, x = d.Time.values, d[CH].values
            dt = np.diff(t)
            med_dt = float(np.median(dt)) if len(dt) else 0.0
            gaps = dt > 5.0 * med_dt if med_dt > 0 else np.zeros(len(dt), dtype=bool)
            if gaps.any():
                print(f"WARN {rec}: time gap", file=sys.stderr)
            seg_id = np.r_[0, np.cumsum(gaps)] if len(t) else np.empty(0, dtype=int)
            if k == 0:
                on, hi = None, F0_END
            else:
                on = pd.read_csv(ONSET / f"{rec}.csv").Time.iloc[0]
                hi = on - PRE_BUF
            pre = _feats_segmented(x, seg_id, (t >= WARMUP) & (t < hi))
            post = _feats_segmented(x, seg_id, t >= on + POST_BUF) if on is not None else np.empty((0, len(NAMES)))
            data[mode][k] = dict(pre=pre, post=post, onset=on)
    return data


def rf(seed, n=200):
    return RandomForestClassifier(n, random_state=seed, n_jobs=NJ)


def boot_ci(v, n=4000, seed=0):
    r = np.random.default_rng(seed)
    m = [r.choice(v, len(v)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def rid_eval(X, cols, kind="random", seeds=SEEDS):
    """Record-identity classification; returns per-record recall (n_records,)."""
    keys = list(X)
    rec = np.zeros(len(keys))
    runs = seeds if kind == "random" else 1
    for s in range(runs):
        r = np.random.default_rng(s)
        A, ya, B, yb = [], [], [], []
        for i, k in enumerate(keys):
            v = X[k][:, cols]; n = len(v)
            if kind == "random":
                p = r.permutation(n); h = n // 2
                A.append(v[p[:h]]); ya += [i] * h; B.append(v[p[h:]]); yb += [i] * (n - h)
            else:  # blocked: first 60% train, 5% gap, last 35% test
                a, b = int(.6 * n), int(.65 * n)
                A.append(v[:a]); ya += [i] * a; B.append(v[b:]); yb += [i] * (n - b)
        m = rf(s).fit(np.vstack(A), ya)
        pred, yb = m.predict(np.vstack(B)), np.array(yb)
        rec += np.array([(pred[yb == i] == i).mean() for i in range(len(keys))])
    return rec / runs


def idx(pred):
    return [i for i, n in enumerate(NAMES) if pred(n)]


SETS = {
    "all": idx(lambda n: True),
    "Vpv_mean_only": idx(lambda n: n == "mean_Vpv"),
    "drop_Vpv_Ipv_mean": idx(lambda n: n not in ("mean_Vpv", "mean_Ipv")),
    "drop_all_DC_mean": idx(lambda n: not n.startswith("mean_")),
    "DC_mean_only": idx(lambda n: n.startswith("mean_")),
    "DC_std_only": idx(lambda n: n.startswith("std_")),
    "AC_rms_only": idx(lambda n: n.startswith("rms_")),
}


def exp_E_identity(data, sets=None, single_features=True):
    """Identity rows for the feature sets in `sets` (default: all of SETS) and, optionally, every single feature."""
    sets = SETS if sets is None else sets
    rows = []
    for mode in "LM":
        X = {k: v["pre"] for k, v in data[mode].items()}
        for name, cols in sets.items():
            for kind in ("random", "blocked"):
                rec = rid_eval(X, cols, kind)
                lo, hi = boot_ci(rec)
                rows.append(dict(mode=mode, feature_set=name, split=kind, n_feat=len(cols),
                                 acc=rec.mean(), ci_lo=lo, ci_hi=hi, min_record_recall=rec.min()))
        for j, n in enumerate(NAMES if single_features else []):  # single-feature
            rec = rid_eval(X, [j], "random", seeds=3)
            lo, hi = boot_ci(rec)
            rows.append(dict(mode=mode, feature_set=f"single:{n}", split="random", n_feat=1,
                             acc=rec.mean(), ci_lo=lo, ci_hi=hi, min_record_recall=rec.min()))
    return pd.DataFrame(rows)


def exp_E_control(data):
    """Leave-one-record-out normal(pre) vs fault(post) detection with/without DC means."""
    rows = []
    for mode in "LM":
        D = data[mode]
        for name in ("all", "drop_Vpv_Ipv_mean", "drop_all_DC_mean"):
            cols = SETS[name]
            for k in RECS:
                if k == 0 or len(D[k]["post"]) == 0:
                    continue
                Xtr, ytr = [], []
                for j in RECS:
                    if j == k:
                        continue
                    Xtr.append(D[j]["pre"][:, cols]); ytr += [0] * len(D[j]["pre"])
                    if len(D[j]["post"]):
                        Xtr.append(D[j]["post"][:, cols]); ytr += [1] * len(D[j]["post"])
                m = RandomForestClassifier(200, random_state=0, n_jobs=NJ,
                                           class_weight="balanced").fit(np.vstack(Xtr), ytr)
                Xte = np.vstack([D[k]["pre"][:, cols], D[k]["post"][:, cols]])
                yte = np.array([0] * len(D[k]["pre"]) + [1] * len(D[k]["post"]))
                pr = m.predict_proba(Xte)[:, 1]
                rows.append(dict(mode=mode, feature_set=name, held_out=f"F{k}{mode}",
                                 n_pre=len(D[k]["pre"]), n_post=len(D[k]["post"]),
                                 bal_acc=balanced_accuracy_score(yte, pr > .5),
                                 auc=roc_auc_score(yte, pr)))
    return pd.DataFrame(rows)


def part_eval(D, label, seeds=5, loro_eval=True):
    """Binary record-level partition. Returns (random-split bal.acc, LORO acc or NaN when loro_eval=False)."""
    Xs = {k: D[k]["pre"] for k in RECS}
    bal = []
    for s in range(seeds):
        r = np.random.default_rng(s); A, ya, B, yb = [], [], [], []
        for k in RECS:
            n = len(Xs[k]); p = r.permutation(n); h = n // 2
            A.append(Xs[k][p[:h]]); ya += [label[k]] * h
            B.append(Xs[k][p[h:]]); yb += [label[k]] * (n - h)
        m = rf(s, 100).fit(np.vstack(A), ya)
        bal.append(balanced_accuracy_score(yb, m.predict(np.vstack(B))))
    if not loro_eval:
        return np.mean(bal), float('nan')
    loro = []
    for k in RECS:
        tr = [j for j in RECS if j != k]
        ytr = np.concatenate([[label[j]] * len(Xs[j]) for j in tr])
        if len(set(ytr)) == 1:
            pred = np.full(len(Xs[k]), ytr[0])
        else:
            pred = rf(0, 100).fit(np.vstack([Xs[j] for j in tr]), ytr).predict(Xs[k])
        loro.append((pred == label[k]).mean())
    return np.mean(bal), np.mean(loro)


def exp_B(data, loro_eval=True):
    rows = []
    for mode in "LM":
        D = data[mode]
        parts = [("1v6", (k,)) for k in RECS] + \
                [("3v4", c) for c in itertools.combinations(RECS, 3)]
        for kind, grp in parts:
            # real file-label binary partition: F0 = normal(0), all fault records = 1
            real = kind == "1v6" and grp == (0,)
            label = {k: int(k != 0) for k in RECS} if real else {k: int(k in grp) for k in RECS}
            bal, loro = part_eval(D, label, loro_eval=loro_eval)
            rows.append(dict(mode=mode, kind=kind, group=",".join(f"F{k}" for k in grp),
                             real=real, random_split_bal_acc=bal, loro_acc=loro))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    for mode in "LM":
        print(mode, {k: (len(v["pre"]), len(v["post"])) for k, v in data[mode].items()})
    exp_E_identity(data).to_csv(OUT / "E_identity.csv", index=False)
    exp_E_control(data).to_csv(OUT / "E_control.csv", index=False)
    exp_B(data).to_csv(OUT / "B_partitions.csv", index=False)
    print("done")
