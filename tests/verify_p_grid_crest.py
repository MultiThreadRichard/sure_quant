"""Run from repo root with PYTHONPATH=.:explore_learn python3 tests/verify_p_grid_crest.py /tmp/sq3b."""
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

import calibrate
from qwen25vl_quant.data import build_inputs


@torch.no_grad()
def features(folder):
    # First language layer inputs require only vision tower, embedding table, RMSNorm.
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    with torch.device('meta'):
        vision = Qwen2_5_VisionTransformerPretrainedModel(config.vision_config)
    params = {}
    for path in folder.glob('model-*.safetensors'):
        with safe_open(path, framework='pt') as f:
            for name in f.keys():
                if name.startswith('visual.') or name == 'model.embed_tokens.weight' or name.startswith('model.layers.0.'):
                    params[name] = f.get_tensor(name)
    vision.load_state_dict({k[7:]: v for k, v in params.items() if k.startswith('visual.')}, assign=True)
    vcfg = config.vision_config
    vision.rotary_pos_emb = type(vision.rotary_pos_emb)(vcfg.hidden_size // vcfg.num_heads // 2)
    vision.eval()
    prompts = ['Describe the outdoor space.', 'What object is parked here?',
               'Describe the appearance of this animal.', 'What is the animal doing?',
               'Describe the people and their surroundings.', 'How many dogs are visible?']
    items = []
    for path, prompt in zip(sorted(Path('sample_img').glob('*')), prompts, strict=True):
        inputs = build_inputs(processor, dict(image_path=str(path), prompt=prompt, max_pixels=224**2))
        v = vision(inputs['pixel_values'].bfloat16(), grid_thw=inputs['image_grid_thw']).pooler_output.float()
        ids = processor.tokenizer(prompt, add_special_tokens=False).input_ids
        text = params['model.embed_tokens.weight'][ids].float()
        x = torch.cat([v, text])
        x = torch.nn.functional.rms_norm(x, (x.shape[-1],),
            params['model.layers.0.input_layernorm.weight'].float(), config.text_config.rms_norm_eps)
        labels = torch.arange(len(x)).ge(len(v)).long()
        items.append((x, labels))
    return items, {k: params[f'model.layers.0.self_attn.{k}_proj.weight'].float() for k in 'qkv'}


def compare(root):
    torch.set_num_threads(2)
    items, weights = features(root)
    for fold in range(3):
        def split(hold):
            return tuple(torch.cat(t) for t in zip(*[v for i, v in enumerate(items) if (i % 3 == fold) == hold]))
        x, y = split(False)
        xt, yt = split(True)
        for key, weight in weights.items():
            for mode, lam in [('none', 0.), ('lse_crest', .0025), ('grid_crest', .5)]:
                cfg = dict(calibrate.VARIANTS['P'], reg_type=mode, reg_lambda=lam, w=[.5,.5],
                           n_vis=int((y == 0).sum()), n_txt=int(y.sum()))
                _, info = calibrate.optimize_linear(weight, x, y, xt, yt, cfg, 'cpu', steps=25)
                metrics = info['hold_after']
                metrics['balanced'] = (metrics['rec_vis'] + metrics['rec_txt']) / 2
                print(json.dumps(dict(fold=fold, projection=key, reg=mode, **metrics)), flush=True)


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
