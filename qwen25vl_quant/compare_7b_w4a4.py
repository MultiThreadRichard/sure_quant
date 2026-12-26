"""Verify paired 7B predictions and aggregate full runs without loading weights."""
import json
import sys
from itertools import combinations
from pathlib import Path

from .paired_mme import paired
from .w4a4_protocol import COUNTS_7B as COUNTS
from .w4a4_protocol import METHODS_7B as METHODS
from .w4a4_protocol import comparison_row


def summarize(folder):
    rows = {}
    protocol = None
    for method in METHODS:
        item = json.loads((folder / f'{method}.json').read_text())
        if (item['method'] != method or item['smoke'] or item['counts'] != COUNTS
                or 'mme' not in item):
            raise ValueError(f'Not a complete 7B result: {method}')
        if not item.get('calibration_sha256') or not item.get('wiki_ids_sha256'):
            raise ValueError(f'Missing six-method protocol metadata: rerun {method}')
        current = {key: item[key] for key in ('cal_images', 'capacity', 'flickr_dir', 'wiki', 'mme_dir',
                                               'calibration_sha256', 'wiki_ids_sha256', 'rows', 'learning_rate')}
        if protocol is not None and protocol != current:
            raise ValueError('Calibration or evaluation data mismatch')
        protocol = current
        rows[method] = comparison_row(item, rows.get("legacy"))
    for baseline, method in combinations(METHODS, 2):
        report = paired(folder, method, baseline)
        (folder / f'{method}_vs_{baseline}.json').write_text(json.dumps(report, indent=2))
    (folder / 'comparison.json').write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
