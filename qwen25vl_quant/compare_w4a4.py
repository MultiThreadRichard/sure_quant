"""Wait for verified local inputs, then run all three methods in fresh processes."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from .w4a4_protocol import comparison_row

# Qwen/Qwen2.5-VL-3B-Instruct, HF LFS metadata.
SHARDS = (
    (3982649232, '41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8'),
    (3526688744, '365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4'),
)
METHODS = ('legacy', 'grid_crest_ls', 'grid_crest')


def check_inputs(folder, verified):
    import pyarrow.parquet as pq
    for i, (size, expected) in enumerate(SHARDS, 1):
        path = folder / f'model-{i:05}-of-00002.safetensors'
        if not path.exists() or path.stat().st_size != size:
            return f'waiting for {path.name}'
        if path not in verified:
            if any(folder.glob(f'{path.name}.*.part')):
                return f'waiting for ranges of {path.name}'
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(2**20), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                return f'SHA256 mismatch on {path.name}'
            verified.add(path)
    files = sorted(folder.glob('test-*.parquet'))
    try:
        if pq.ParquetFile(folder/'wiki.parquet').metadata.num_rows != 4358:
            return 'incomplete WikiText-2 raw test'
        if len(files) != 4 or sum(pq.ParquetFile(p).metadata.num_rows for p in files) != 2374:
            return 'incomplete MME test'
    except (OSError, ValueError):
        return 'waiting for Parquet files'
    return None


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--wait-hours', type=float, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    end = time.monotonic() + 3600 * args.wait_hours
    verified = set()
    while reason := check_inputs(args.folder, verified):
        print(time.ctime(), reason, flush=True)
        if time.monotonic() >= end:
            raise RuntimeError(reason)
        time.sleep(60)
    results = {}
    for method in METHODS:
        cmd = [sys.executable, '-m', 'qwen25vl_quant.eval_w4a4', str(args.folder),
               method, '--device', args.device, '--output', str(args.output)]
        subprocess.run(cmd, check=True)
        result = json.loads((args.output / f'{method}.json').read_text())
        results[method] = comparison_row(result, results.get("legacy"))
        (args.output/'comparison.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    run()
