"""Opt-in server-only integration check. Never run real models on macOS."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != 'linux' or os.getenv('RUN_QWEN7B_SMOKE') != '1',
                    reason='Requires explicit opt-in on a Linux CUDA server')
def test_real_7b_w4a4_smoke(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(['bash', 'qwen25vl_quant/run_7b_w4a4.sh', 'smoke'], cwd=root,
                   env={**os.environ, 'OUTPUT': str(tmp_path)}, check=True)
    fingerprints = set()
    for method in ('legacy', 'grid_crest', 'grid_crest_ls', 'B', 'P', 'P+grid_crest'):
        result = json.loads((tmp_path/'smoke'/f'{method}.json').read_text())
        assert result['smoke'] and result['method'] == method
        assert result['counts'] == {'language': 196, 'vision': 160, 'merger': 2}
        assert result['tokens'] > 0 and math.isfinite(result['ppl'])
        assert result['smoke_prediction'].strip() and 'mme' not in result
        assert min(result['rows']['language']) > 0
        fingerprints.add(result['calibration_sha256'])
    assert len(fingerprints) == 1
