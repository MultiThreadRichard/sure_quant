"""Paired W4A4 evaluation. Run each method in a fresh process."""
import argparse
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .calibration import calibrate_layer
from .config import Qwen25VLQuantScope, build_surequant_config
from .data import collect_qwen25vl_calibration
from .modeling import prepare_qwen25vl_for_quantization, zero_vision_mlp_pads
from .w4a4_protocol import INDEPENDENT, wiki_tokens

PERCEPTION = {'existence', 'count', 'position', 'color', 'posters', 'celebrity',
              'scene', 'landmark', 'artwork', 'OCR'}
COGNITION = {'commonsense_reasoning', 'numerical_calculation', 'text_translation', 'code_reasoning'}


def mme_scores(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        category = r['category']
        if category not in PERCEPTION | COGNITION:
            raise ValueError(category)
        match = re.match(r'^\s*(yes|no|y|n)\b', r['prediction'], re.I)
        ans = r['answer'].strip().lower().rstrip('.')
        if ans not in ('yes', 'no'):
            raise ValueError(ans)
        correct = bool(match and match[1].lower()[0] == ans[0])
        groups[category][r['question_id']].append(correct)
    scores = {}
    for cat, pairs in groups.items():
        if any(len(p) != 2 for p in pairs.values()):
            raise ValueError(f'Incomplete MME pairs in {cat}')
        scores[cat] = 100 * sum(sum(p) / 2 + all(p) for p in pairs.values()) / len(pairs)
    return dict(categories=scores, perception=sum(scores.get(k, 0) for k in PERCEPTION),
                cognition=sum(scores.get(k, 0) for k in COGNITION), total=sum(scores.values()))


@torch.inference_mode()
def perplexity(model, ids, context=512):
    """Non-overlapping windows including the final short window."""
    total = count = 0
    for start in range(0, ids.numel() - 1, context):
        seq = ids[start:start+context].to(model.device)
        hidden = model.model(input_ids=seq[None], use_cache=False).last_hidden_state[0]
        for pos in range(0, seq.numel()-1, 64):
            labels = seq[pos+1:pos+65]
            logits = model.lm_head(hidden[pos:pos+len(labels)]).float()
            total += F.cross_entropy(logits, labels, reduction='sum').item()
            count += len(labels)
        if not math.isfinite(total):
            raise ValueError('Nonfinite PPL')
    return dict(ppl=math.exp(total/count), tokens=count, context=context)


@torch.inference_mode()
def predict_batch(model, processor, images, questions, pixels):
    texts = []
    for question in questions:
        messages = [dict(role='user', content=[dict(type='image'), dict(type='text', text=question)])]
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    processor.tokenizer.padding_side = 'left'
    inputs = processor(text=texts, images=images, max_pixels=pixels, padding=True,
                       min_pixels=4*28**2, return_tensors='pt').to(model.device)
    ids = model.generate(**inputs, max_new_tokens=8, do_sample=False, num_beams=1,
                         pad_token_id=processor.tokenizer.pad_token_id)
    return processor.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def evaluate_mme(model, processor, paths, output, pixels):
    import pyarrow.parquet as pq
    from PIL import Image
    rows = []
    with output.open('w') as stream:
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
                entries = batch.to_pylist()
                images = []
                for row in entries:
                    with Image.open(io.BytesIO(row.pop('image')['bytes'])) as im:
                        images.append(im.convert('RGB'))
                answers = predict_batch(model, processor, images, [r['question'] for r in entries], pixels)
                for row, answer in zip(entries, answers, strict=True):
                    row['prediction'] = answer
                    rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                if len(rows) % 100 < len(entries):
                    print(f'MME {len(rows)}/2374', flush=True)
    scores = mme_scores(rows)
    if len(rows) != 2374 or set(scores['categories']) != PERCEPTION | COGNITION:
        raise ValueError('Expected the full 2374-question MME split')
    return scores


class FrozenRotation(torch.nn.Module):
    """Collapse Hadamard and Givens stages into one matrix per activation group."""

    @torch.no_grad()
    def __init__(self, q):
        super().__init__()
        eye = torch.eye(q.block_size, device=next(q.parameters()).device)
        rows = eye[:, None, :].expand(-1, q.num_blocks, -1)
        self.register_buffer("matrix", q.rotation(rows).transpose(0, 1).contiguous())

    def forward(self, x):
        return torch.bmm(x.transpose(0, 1), self.matrix).transpose(0, 1)

    def inverse(self, z):
        return torch.bmm(z.transpose(0, 1), self.matrix.transpose(1, 2)).transpose(0, 1)


def quantize(model, processor, cfg, samples, capacity, *, prepared_inputs=False, expected_counts=None, activations=None):
    report = prepare_qwen25vl_for_quantization(model, Qwen25VLQuantScope(), cfg,
                                              quantize_activation=True, quantize_weight=True)
    if any(t.shape is not None for t in report.skipped) or set(report.counts_by_group()) != {'vision', 'merger', 'language'}:
        raise ValueError(f'Incomplete coverage: {report.skipped}')
    if expected_counts is not None and report.counts_by_group() != expected_counts:
        raise ValueError(f'Unexpected W4A4 coverage: {report.counts_by_group()}')
    # Use identical unquantized calibration activations across methods.
    wrappers = {t.name: model.get_submodule(t.name) for t in report.targets}
    acts = activations
    if acts is None:
        quantizers = {name: layer.activation_quantizer for name, layer in wrappers.items()}
        for layer in wrappers.values():
            layer.activation_quantizer = None
        try:
            acts = collect_qwen25vl_calibration(model, processor, samples, target_names=set(wrappers),
                                                max_vectors_per_layer=capacity, prepared_inputs=prepared_inputs)
        finally:
            for name, layer in wrappers.items():
                layer.activation_quantizer = quantizers[name]
    if set(acts) != set(wrappers):
        raise ValueError(f'Missing calibration activations: {set(wrappers)-set(acts)}')
    for i, (name, layer) in enumerate(wrappers.items()):
        weight = layer.linear.weight.detach().T
        for q, data in [(layer.activation_quantizer, acts.pop(name).clone()),
                        (layer.weight_quantizer, weight.float())]:
            # Wrappers are created on CPU, even when the base model is on CUDA.
            q.to(weight.device)
            logs, _ = calibrate_layer(q, data.to(weight.device), cfg, patience=cfg.calibration_steps)
            if not logs or logs[-1].get('diverged'):
                raise ValueError(f'Calibration failed: {name}')
        # Bound peak memory. Per-vector scales make these chunks independent.
        with torch.no_grad():
            for chunk in weight.split(128):
                chunk.copy_(layer.weight_quantizer(chunk.float())['x_hat'])
        layer.weight_quantizer = None
        layer.activation_quantizer.rotation = FrozenRotation(layer.activation_quantizer)
        print(f'W4A4 {i+1}/{len(wrappers)} {name}', flush=True)
    zero_vision_mlp_pads(model)
    return report.counts_by_group()


def finish_evaluation(model, processor, paths, output, result):
    """Save PPL before the longer MME pass and persist predictions alongside the final summary."""
    method = result["method"]
    summary = output / f"{method}.json"
    summary.write_text(json.dumps(result, indent=2))
    print(result, flush=True)
    result["mme"] = evaluate_mme(model, processor, paths, output / f"{method}.jsonl", result["max_pixels"])
    summary.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


def main():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('method', choices=INDEPENDENT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    folder = args.folder
    args.output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        folder, local_files_only=True, dtype=torch.float16).eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    cfg = build_surequant_config(device='cpu', dk_loss_type=args.method, calibration_steps=args.steps)
    samples = [dict(prompt='Describe the main objects and their spatial relationships.',
                    image_path=str(p), max_pixels=224**2)
               for p in sorted((Path(__file__).resolve().parents[1]/'sample_img').glob('*'))
               if p.suffix.lower() in {'.jpg', '.png'}]
    samples.append(dict(prompt='Explain how evaporation and condensation contribute to rainfall.'))
    counts = quantize(model, processor, cfg, samples, 128)
    model.eval().to(args.device)
    if args.device == "mps":
        torch.mps.empty_cache()
    ids = wiki_tokens(processor, folder / "wiki.parquet")
    result = dict(method=args.method, model=str(folder), steps=args.steps, counts=counts,
                  device=args.device, seed=0, max_pixels=448**2, **perplexity(model, ids))
    finish_evaluation(model, processor, sorted(folder.glob("test-*.parquet")), args.output, result)


if __name__ == '__main__':
    main()
