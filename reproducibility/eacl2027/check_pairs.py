"""Recompute the paper's post hoc comparisons from the stored scores."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import spearmanr

root = Path(__file__).resolve().parent / 'data'


def read_files(paths):
    return [json.loads(line) for path in sorted(paths)
            for line in path.read_text(encoding='utf-8').splitlines()]


def group(rows, *columns):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in columns)].append(row)
    return result


def differences(rows, columns):
    """Each unordered pair contributes once. Retain full saved precision."""
    return np.array([abs(x['R_cand'] - y['R_cand'])
                     for cell in group(rows, *columns).values()
                     for x, y in combinations(cell, 2)])


def stats(gaps):
    return (len(gaps), *(int((gaps > t).sum()) for t in (0, .001, .01, .05)),
            float(gaps.max()))


def architecture_medians(rows, fields):
    return {k: tuple(median(row[field] for row in arch) for field in fields)
            for (k,), arch in group(rows, 'arch').items()}


keys = ('model', 'task', 'layer')
p1 = read_files((root / 'phase1/records').glob('*.jsonl'))
p2 = read_files((root / 'phase2').glob('*.jsonl'))
ws = root / 'reported_code/results/ws5'
xor = [row for row in read_files([ws / 'ws5_nonlinear.jsonl']) if row['control'] == 'none']
xor.sort(key=lambda row: row['rho_rec'], reverse=True)
top = xor[:len(xor) // 3]
assert len(xor) == 540 and xor[179]['rho_rec'] > xor[180]['rho_rec']
assert len(p1) == 5400 and len(p2) == 3360


def phase_checks(phase, rows):
    changed = 0
    cells = group(rows, *keys)
    for cell in cells.values():
        assert len(cell) == 60
        for row in cell:
            if phase == 1:
                methods = {k: v['R'] for k, v in row['per_method'].items()}
                recorded = row['R']
            else:
                methods = {k: v for k, v in row['R_rep_per_method'].items() if k != 'cand'}
                recorded = row['R_v1_max']
            assert abs(max(methods.values()) - recorded) < 1e-12
            del methods['RLACE']
            if max(methods.values()) != recorded:
                changed += 1
                break
    print('Phase', phase, 'cells', len(cells), 'altered maxima after removing RLACE', changed)
    assert changed == 0
    print('Per-fit wall time (hours)', sum(r['wallclock_s'] for r in rows) / 3600)
    print('Parameter counts', sorted({r['num_params'] for r in rows}))
    equal = 0
    for group_rows in group(rows, *keys, 'seed').values():
        fits = {r['arch']: r for r in group_rows}
        equal += all(fits['mlp'][k] == fits['mka'][k] for k in ('A', 'accuracy', 'lambda_max'))
    print('Seed-matched MLPs with identical summaries', equal)
    if phase == 1:
        linear_first = 0
        for cell in cells.values():
            assert len({r['R'] for r in cell}) == 1
            values = architecture_medians(cell, ('A',))
            linear_first += values['linear'] == max(values.values())
        print('Tied cells with linear first by alignment', linear_first)
        assert linear_first == 69
    else:
        example = cells[('openai-community/gpt2', 'sva', 6)]
        fields = ('accuracy', 'A', 'R_v1_max', 'R_cand')
        print('GPT-2 SVA block 6', fields, architecture_medians(example, fields))


def task_checks():
    total = 0
    for (task,), rows in group(p2, 'task').items():
        cells = group(rows, *keys)
        values, hits = [], 0
        for cell in cells.values():
            arch = list(architecture_medians(cell, ('A', 'R_cand')).values())
            assert all(len(set(col)) == 3 for col in zip(*arch))
            values.extend(arch)
            a, b = np.argmax(arch, axis=0)
            hits += int(a == b)
        print(task, 'cells', len(cells), 'Spearman', spearmanr(*np.array(values).T).statistic,
              'hits', hits)
        total += hits
    print('Total hits', total)
    assert total == 21


if __name__ == '__main__':
    print('Columns: pairs, separated at 0, .001, .01, .05, largest gap')
    a = differences(p2, keys)
    b = differences(p2, keys + ('arch',))
    print('Retained', stats(a), 'same architecture', stats(b))
    assert stats(a)[:5] == (99120, 98771, 95859, 72898, 34328)
    assert stats(b)[:5] == (31920, 31573, 29542, 14780, 614)
    print('Cross architecture >.05:', int((a > .05).sum() - (b > .05).sum()))
    conditions = ('replicate', 'alpha_train')
    for rows in (xor, top):
        print('XOR', len(rows), 'agreement counts', Counter(r['alpha_train'] for r in rows),
              'groups', len(group(rows, *conditions)), stats(differences(rows, conditions)),
              'same architecture', stats(differences(rows, conditions + ('arch',))))
    print('Upper third at least .98', sum(r['R_cand'] >= .98 for r in top))
    print('Upper third exact 1', sum(r['R_cand'] == 1 for r in top))
    assert stats(differences(top, conditions))[:2] == (801, 801)
    assert stats(differences(top, conditions))[3] == 0
    cutoff = np.percentile([r['A'] for r in xor], 75)
    flagged = Counter(r['arch'] for r in xor if r['A'] >= cutoff and r['R_cand'] <= .1)
    print('High alignment, low score', flagged)
    assert flagged == {'linear': 112}
    phase_checks(1, p1)
    phase_checks(2, p2)
    task_checks()
