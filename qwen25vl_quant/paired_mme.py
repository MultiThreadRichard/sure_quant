"""Stratified paired bootstrap over MME question pairs, conditional on a fixed run."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np

from .eval_w4a4 import mme_scores


def paired(folder, method, baseline, draws=10000):
    def read(key):
        rows = [json.loads(line) for line in (folder / f'{key}.jsonl').read_text().splitlines()]
        summary = json.loads((folder / f'{key}.json').read_text())
        scores = mme_scores(rows)
        if (len(rows) != 2374 or scores['categories'] != summary['mme']['categories']
                or not all(np.isclose(scores[k], summary['mme'][k], rtol=0, atol=1e-9)
                           for k in ('perception', 'cognition', 'total'))):
            raise ValueError(f'{key}: incomplete or inconsistent summary')
        return rows, summary

    new, a = read(method)
    old, b = read(baseline)
    for key in ('tokens', 'counts', 'steps', 'context', 'seed', 'model', 'max_pixels'):
        if a[key] != b[key]:
            raise ValueError(f'Inconsistent {key}')
    pairs = defaultdict(lambda: defaultdict(list))
    for x, y in zip(new, old, strict=True):
        if any(x[k] != y[k] for k in ('question_id', 'question', 'category', 'answer')):
            raise ValueError('MME examples do not match')
        pairs[x['category']][x['question_id']].append((x, y))
    rng = np.random.default_rng(0)
    samples = np.zeros(draws)
    deltas = {}
    for cat, group in sorted(pairs.items()):
        values = np.array([mme_scores(first)['total'] - mme_scores(second)['total']
                           for first, second in (zip(*pair) for pair in group.values())])
        deltas[cat] = values.mean()
        samples += rng.choice(values, size=(draws, len(values))).mean(axis=1)
    total = sum(deltas.values())
    if not np.isclose(total, a['mme']['total'] - b['mme']['total']):
        raise ValueError('Mismatch between paired and aggregate scores')
    return dict(method=method, baseline=baseline, mme_delta=total, delta_by_category=deltas,
                paired_ci95=np.quantile(samples, [.025, .975]).tolist(), draws=draws,
                ppl_change_percent=100 * (a['ppl']/b['ppl'] - 1))


if __name__ == '__main__':
    print(json.dumps(paired(Path(sys.argv[1]), sys.argv[2], sys.argv[3]), indent=2))
