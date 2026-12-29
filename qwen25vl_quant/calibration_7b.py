"""Common FP16 row selection and explore_learn joint calibration for the 7B comparison."""
import hashlib
import json
import math
import random
from collections import Counter

import torch
import torch.nn.functional as F

from explore_learn import calibrate, fakequant

from .config import Qwen25VLQuantScope
from .modeling import iter_linear_targets
from .w4a4_protocol import COUNTS_7B as COUNTS
from .adaptive_ls import apply_scale_budget, assess_layer
from .w4a4_protocol import JOINT, P_REFINEMENTS

LR = 0.005


def select_rows(token_ids, capacity, seed=0):
    """Select identical rows per tower across all layers, independently of training RNG."""
    if capacity < 2:
        raise ValueError('Need at least two rows for language modality balance')
    rng = random.Random(seed)
    pools = {k: [] for k in ('image', 'text', 'vision', 'merger')}
    plan = [dict(language=[], vision=[], merger=[]) for _ in token_ids]
    for i, ids in enumerate(token_ids):
        visual, text = calibrate.token_roles(ids)
        if not visual or not text:
            raise ValueError('Missing visual or text content')
        # Vision blocks see window-ordered patches, merger sees four patches per unit.
        for key, positions in [('image', visual), ('text', text),
                               ('vision', range(4 * len(visual))), ('merger', range(len(visual)))]:
            pools[key].extend((i, pos) for pos in positions)
    for k, pool in pools.items():
        limit = {'image': capacity // 2, 'text': capacity - capacity // 2}.get(k, capacity)
        group = 'language' if k in ('image', 'text') else k
        for i, pos in rng.sample(pool, min(len(pool), limit)):
            plan[i][group].append((pos, int(k == 'text')))
    for sample in plan:
        for entries in sample.values():
            entries.sort()
    return plan


@torch.no_grad()
def capture(model, inputs, capacity, *, row_seed=0):
    """Capture only the selected rows before installing any W4A4 wrappers."""
    targets = list(iter_linear_targets(model, Qwen25VLQuantScope()))
    counts = Counter(t.group for t in targets)
    if counts != COUNTS:
        raise ValueError(f'Unexpected 7B coverage: {counts}')
    samples = [{k: v.cpu() for k, v in sample.items() if isinstance(v, torch.Tensor)}
               for sample in inputs]
    if not samples:
        raise ValueError('No calibration samples')
    plan = select_rows([s['input_ids'][0].tolist() for s in samples], capacity, seed=row_seed)
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode())
    for sample in samples:
        for k in sorted(sample):
            digest.update(k.encode())
            digest.update(sample[k].contiguous().view(torch.uint8).numpy().tobytes())
    labels = {g: torch.tensor([lab for item in plan for _, lab in item[g]], dtype=torch.long)
              for g in COUNTS}
    parts = {t.name: [] for t in targets}
    indices = {}

    def hook(target):
        def save(_module, args):
            ix = indices.get(target.group)
            if ix is not None:
                rows = args[0].reshape(-1, args[0].shape[-1])
                parts[target.name].append(rows.index_select(0, ix).cpu())
        return save

    handles = [t.module.register_forward_pre_hook(hook(t)) for t in targets]
    try:
        for sample, item in zip(samples, plan, strict=True):
            indices = {g: torch.tensor([pos for pos, _ in entries], device=model.device)
                       for g, entries in item.items() if entries}
            if not indices:
                continue
            batch = {k: v.to(model.device) for k, v in sample.items()}
            batch['pixel_values'] = batch['pixel_values'].to(model.dtype)
            model(**batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    acts = {}
    for t in targets:
        rows = parts.pop(t.name)
        if not rows or sum(len(x) for x in rows) != len(labels[t.group]):
            raise ValueError(f'Calibration row mismatch: {t.name}')
        acts[t.name] = torch.cat(rows).float()
    return targets, acts, labels, digest.hexdigest()


def joint_config(method, labels, group):
    if method in P_REFINEMENTS:
        method = P_REFINEMENTS[method]["base"]
    if method not in JOINT:
        raise ValueError(method)
    vis = int((labels == 0).sum())
    txt = int((labels == 1).sum())
    language = group == 'language'
    if not vis or bool(txt) != language or vis + txt != len(labels):
        raise ValueError(f'Invalid modality labels for {group}')
    grid = method == 'P+grid_crest'
    return dict(calibrate.VARIANTS['P' if grid else method], n_vis=vis, n_txt=max(txt, 1),
                w=[0.5, 0.5] if language else [1., 0.],
                reg_type='grid_crest' if grid else 'none', reg_lambda=0.5 if grid else 0.,
                reg_beta=4.)


def pad_inputs(target, x):
    if target.group == 'vision' and target.name.endswith('.mlp.down_proj'):
        if x.shape[-1] != 3420:
            raise ValueError('Expected unpadded vision MLP inputs')
        return F.pad(x, (0, calibrate.PAD_IN - x.shape[-1]))
    return x


def quantize_joint(model, targets, acts, labels, args, *, diagnostics=None):
    """Shared input-axis rotations. Pad vision down_proj only, as in explore_learn."""
    state = {}
    if diagnostics is None:
        diagnostics = {}
    for i, t in enumerate(targets, 1):
        x = pad_inputs(t, acts.pop(t.name))
        weight = t.module.weight.detach().float()
        pad = x.shape[-1] - weight.shape[-1]
        if pad:
            weight = F.pad(weight, (0, pad))
        lab = labels[t.group]
        cfg = joint_config(args.method, lab, t.group)
        rotation, info = calibrate.optimize_linear(weight, x, lab, None, None, cfg, args.device,
                                                   steps=args.steps, lr=LR)
        if not math.isfinite(info['loss_last']) or not torch.isfinite(rotation['theta']).all():
            raise ValueError(f'Nonfinite calibration: {t.name}')
        if pad:
            rotation['pad'] = x.shape[-1]
        if args.method == "P-AdaptiveLS":
            diagnostics[t.name] = assess_layer(weight, x, lab, rotation)
        state[t.name] = rotation
        print(f'{args.method} {i}/{len(targets)} {t.name}', flush=True)
    if args.method == "P-AdaptiveLS":
        selected = apply_scale_budget(state, diagnostics, P_REFINEMENTS[args.method]["max_fraction"])
        print(f"Adaptive final grid_ls={selected} absmax={len(state) - selected}", flush=True)
    applied = fakequant.apply_rotations(model, state, args.device, {t.name: t.module for t in targets})
    if applied != sum(COUNTS.values()):
        raise ValueError(f'Applied only {applied} shared rotations')
    return dict(COUNTS)
