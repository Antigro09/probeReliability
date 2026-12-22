"""Paired, synthetic, post-hoc strength sweep; run with Python 3 + NumPy/SciPy.

Each simulation replicate draws fresh planted directions, training sets and
held-out examples. No original model weights or archived records are used.
The two-edit maximum is not the five-edit maximum of the archived experiment.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import csv
from pathlib import Path
import numpy as np
from scipy.stats import t

SEED, REPS, D, N_TRAIN, N_TEST = 20261214, 200, 64, 128, 4096
GRID = np.array([0, .25, .5, .75, 1, 1.5, 2, 3])
FOLDER = Path(__file__).resolve().parent


def simulate(seed):
    rng = np.random.default_rng(seed)
    axes = np.linalg.qr(rng.normal(size=(D, 2)), mode='reduced')[0]

    def sample(n):
        # Exactly n/4 per joint label. First column: target, second: control.
        labels = np.tile([[-1, -1], [-1, 1], [1, -1], [1, 1]], (n // 4, 1))
        return labels @ axes.T + rng.normal(size=(n, D)), labels

    def fit(k):
        x, labels = sample(N_TRAIN)
        w = x.T @ labels[:, k]
        return w / np.linalg.norm(w)

    a, b, u = fit(0), fit(0), fit(1)
    x, labels = sample(N_TEST)
    y, z = labels.T
    # order of columns: reused target, independent target, shared control.
    w = np.column_stack((a, b, u))
    truth = np.column_stack((y, y, z))
    scores = x @ w
    pre = ((scores * truth) > 0).mean(axis=0)
    # No exclusions or resampling. Abort rather than divide by a weak baseline.
    if pre.min() < .55:
        raise ValueError(f"Weak evaluator: {pre}")
    out = {k: np.full(len(GRID), v) for k, v in zip(('pre_m','pre_s','pre_z'), pre)}
    for name, direction in (('shift', a), ('fgsm', np.sign(a)/np.sqrt(D))):
        # For either method x_post = x - r*y*direction. Reuse clean margins
        # to compute the exact same post-edit logits for every classifier.
        assert np.isclose(np.linalg.norm(direction), 1)
        post_scores = scores[None, :, :] - GRID[:, None, None]*y[None, :, None]*(direction @ w)
        post = ((post_scores * truth[None, :, :]) > 0).mean(axis=1)
        s = np.clip((post[:, 2] - .5)/(pre[2] - .5), 0, 1)
        out[f'{name}_S'] = s
        out[f'{name}_post_z'] = post[:, 2]
        for idx, tag in enumerate(('m', 's')):
            c = np.clip((pre[idx]-post[:, idx])/(pre[idx]-.5), 0, 1)
            h = np.divide(2*c*s, c+s, out=np.zeros_like(c), where=(c+s)>0)
            out[f'{name}_post_{tag}'] = post[:, idx]
            out[f'{name}_C_{tag}'] = c
            out[f'{name}_H_{tag}'] = h
    for tag in ('m','s'):
        h0, h1 = out[f'shift_H_{tag}'], out[f'fgsm_H_{tag}']
        r2 = np.maximum(h0,h1)
        out[f'R2_{tag}'] = r2
        out[f'R2_exact_{tag}'] = (r2==1.).astype(float)
        out[f'R2_near_{tag}'] = (r2>=.98).astype(float)
        out[f'shift_wins_{tag}'] = (h0>h1).astype(float)
        out[f'fgsm_wins_{tag}'] = (h1>h0).astype(float)
        out[f'tie_{tag}'] = (h1==h0).astype(float)
        assert r2[0]==0
    for k in ('shift_C','shift_H','fgsm_C','fgsm_H','R2'):
        out[k+'_gap'] = out[k+'_m'] - out[k+'_s']
    return out


def write(name, rows):
    with (FOLDER / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    results = [simulate(s) for s in np.random.SeedSequence(SEED).spawn(REPS)]
    keys = list(results[0])
    write('replicates.csv', [
        {'rep': rep, 'r': r, **{k: out[k][i] for k in keys}}
        for rep, out in enumerate(results) for i, r in enumerate(GRID)])
    tab = []
    for i, r in enumerate(GRID):
        row = {'r': r}
        for k in keys:
            vals = np.array([result[k][i] for result in results])
            row[k] = vals.mean()
            if k.endswith('_gap'):
                half = t.ppf(.975, REPS-1)*vals.std(ddof=1)/np.sqrt(REPS)
                row[k+'_lo'], row[k+'_hi'] = vals.mean()-half, vals.mean()+half
        tab.append(row)
    write('summary.csv', tab)
    cols = ['r', 'shift_C_m','shift_C_s','fgsm_C_m','fgsm_C_s','R2_m','R2_s',
            'R2_gap','R2_gap_lo','R2_gap_hi','R2_near_m','R2_near_s']
    print(' '.join(cols))
    for row in tab:
        print(' '.join(f'{row[k]:.5f}' for k in cols))


if __name__ == '__main__':
    main()
