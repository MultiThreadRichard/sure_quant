"""CUDA entry point for one Qwen2.5-VL-7B W4A4 run or a reduced-data smoke test."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

from explore_learn import common, rot

from .calibration_7b import LR, capture, pad_inputs, quantize_joint
from .config import build_surequant_config
from .eval_w4a4 import finish_evaluation, perplexity, predict_batch, quantize
from .invariants import assert_vision_mlp_pads_zero
from .modeling import find_vision_root
from .w4a4_protocol import COUNTS_7B as COUNTS
from .w4a4_protocol import JOINT, P_REFINEMENTS, wiki_tokens
from .w4a4_protocol import METHODS_7B as METHODS


def add_calibration_args(parser, methods=METHODS):
    parser.add_argument('method', choices=methods)
    parser.add_argument('--model-dir', type=Path, default=Path(common.MODEL_DIR))
    parser.add_argument('--flickr-dir', type=Path, default=common.FLICKR_DIR)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--cal-images', type=int)
    parser.add_argument('--capacity', type=int)


def parse_calibration_args(parser, argv=None):
    args = parser.parse_args(argv)
    for field, full, smoke in [('steps', 25, 1), ('cal_images', 128, 1), ('capacity', 128, 16)]:
        if getattr(args, field) is None:
            setattr(args, field, smoke if args.smoke else full)
        if getattr(args, field) <= 0:
            parser.error(f'{field} must be positive')
    _, lo, hi = common.CALIB_SPLIT
    if args.capacity < 2:
        parser.error('capacity must be >= 2 to retain both modalities')
    if args.cal_images > hi - lo:
        parser.error('Calibration cannot use the Flickr30k holdout')
    if args.smoke:
        args.output = args.output / 'smoke'
    return args


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_calibration_args(parser)
    parser.add_argument('--wiki', type=Path, required=True)
    parser.add_argument('--mme-dir', type=Path, required=True)
    return parse_calibration_args(parser, argv)


def check_calibration_inputs(args):
    config = json.loads((args.model_dir / 'config.json').read_text())
    text = config.get('text_config', config)
    if (config.get('model_type'), text.get('hidden_size'), text.get('num_hidden_layers'),
            config.get('vision_config', {}).get('depth')) != ('qwen2_5_vl', 3584, 28, 32):
        raise ValueError('Expected Qwen2.5-VL-7B (3584, 28 language layers, 32 vision blocks)')
    index = args.model_dir / 'model.safetensors.index.json'
    shards = (set(json.loads(index.read_text())['weight_map'].values())
              if index.is_file() else {'model.safetensors'})
    if not shards or any(not (args.model_dir / name).is_file() for name in shards):
        raise FileNotFoundError('Incomplete 7B safetensors checkpoint')
    name, lo, _ = common.CALIB_SPLIT
    flickr = pq.ParquetFile(args.flickr_dir / name)
    if flickr.metadata.num_rows < lo + args.cal_images or not {'image', 'caption'} <= set(flickr.schema_arrow.names):
        raise ValueError('Incomplete Flickr30k calibration split')


def check_inputs(args):
    check_calibration_inputs(args)
    wiki = pq.ParquetFile(args.wiki)
    if 'text' not in wiki.schema_arrow.names or (not args.smoke and wiki.metadata.num_rows != 4358):
        raise ValueError('Expected WikiText-2 raw test split')
    files = sorted(args.mme_dir.glob('test-*.parquet'))
    total = 0
    for path in files:
        data = pq.ParquetFile(path)
        if not {'image', 'question', 'question_id', 'category', 'answer'} <= set(data.schema_arrow.names):
            raise ValueError(f'Invalid MME schema: {path}')
        total += data.metadata.num_rows
    if not total or (not args.smoke and total != 2374):
        raise ValueError('Incomplete MME test split')
    return files


def calibration_inputs(processor, args):
    name, lo, _ = common.CALIB_SPLIT
    for index, image, captions in common.load_images(
            (name, lo, lo + args.cal_images), flickr_dir=args.flickr_dir):
        if not captions or not isinstance(captions, list) or not captions[0].strip():
            raise ValueError(f'Missing Flickr30k caption at row {index}')
        inputs, _ = common.build_inputs(processor, image, captions[0], args.device)
        yield inputs


def require_cuda(args):
    if sys.platform != 'linux' or torch.device(args.device).type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('7B runs and smoke tests require a Linux CUDA server')


def prepare_w4a4(args):
    """Load and calibrate all three towers identically for each 7B benchmark."""
    torch.cuda.set_device(torch.device(args.device).index or 0)
    torch.manual_seed(0)
    model, processor = common.load_model_fp16(args.device, model_dir=args.model_dir,
                                               local_files_only=True)
    row_seed = getattr(args, "row_seed", 0)
    targets, acts, labels, fingerprint = capture(
        model, calibration_inputs(processor, args), args.capacity, row_seed=row_seed)
    if args.method in P_REFINEMENTS:
        diagnostics = {}
        counts = quantize_joint(model, targets, acts, labels, args, diagnostics=diagnostics)
    elif args.method in JOINT:
        counts = quantize_joint(model, targets, acts, labels, args)
    else:
        cfg = build_surequant_config(device=args.device, dk_loss_type=args.method,
                                     calibration_steps=args.steps, calibration_lr=LR,
                                     calibration_batch_size=min(128, args.capacity))
        for target in targets:
            acts[target.name] = pad_inputs(target, acts[target.name])
        counts = quantize(model, processor, cfg, None, args.capacity,
                          activations=acts, expected_counts=COUNTS)
        assert_vision_mlp_pads_zero(find_vision_root(model).blocks)
    del targets, acts
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(method=args.method, model=str(args.model_dir), steps=args.steps,
                    cal_images=args.cal_images, capacity=args.capacity, flickr_dir=str(args.flickr_dir),
                    smoke=args.smoke, calibration_sha256=fingerprint, learning_rate=LR,
                    rows={g: torch.bincount(y, minlength=2).tolist() for g, y in labels.items()},
                    counts=counts, seed=row_seed, device=args.device, max_pixels=448**2)
    if args.method in ("P", "P-AdaptiveLS"):
        metadata["sign_seed"] = rot.SIGN_SEED
        print(f"row_seed={row_seed} sign_seed={rot.SIGN_SEED} calibration_sha256={fingerprint}", flush=True)
    if args.method in P_REFINEMENTS:
        metadata["refinement"] = P_REFINEMENTS[args.method]
        args.output.joinpath(f"{args.method}.calibration.json").write_text(
            json.dumps(diagnostics, indent=2, allow_nan=False))
    return model, processor, metadata


def run(args):
    require_cuda(args)
    paths = check_inputs(args)
    model, processor, metadata = prepare_w4a4(args)
    ids = wiki_tokens(processor, args.wiki)
    result = dict(**metadata, wiki=str(args.wiki), mme_dir=str(args.mme_dir),
                  wiki_ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                  **perplexity(model, ids[:64] if args.smoke else ids))
    summary = args.output / f'{args.method}.json'
    if args.smoke:
        row = next(pq.ParquetFile(paths[0]).iter_batches(batch_size=1)).to_pylist()[0]
        with Image.open(io.BytesIO(row['image']['bytes'])) as img:
            answers = predict_batch(model, processor, [img.convert('RGB')],
                                    [row['question']], result['max_pixels'])
        if len(answers) != 1 or not answers[0].strip():
            raise ValueError('Empty smoke prediction')
        result['smoke_prediction'] = answers[0]
        summary.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
    else:
        finish_evaluation(model, processor, paths, args.output, result)


if __name__ == '__main__':
    run(parse_args())
