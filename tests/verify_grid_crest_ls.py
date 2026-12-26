"""Evaluate real Qwen slices in deployment orientation using independent input rows."""
import sys
import torch
from qwen25vl_quant.calibration import calibrate_layer
from qwen25vl_quant.config import build_surequant_config
from qwen25vl_quant.modeling import build_quantizer


def compare(prefix):
    torch.set_num_threads(1)
    for i, width in enumerate((2048, 1280, 5120)):
        w = torch.from_file(prefix + str(i), size=512 * width,
                            dtype=torch.bfloat16).reshape(512, width).float().T.contiguous()
        for seed in range(3):
            order = torch.randperm(width, generator=torch.Generator().manual_seed(seed))
            train, test = w[order[:512]], w[order[512:]]
            for mode in ('legacy', 'grid_crest', 'grid_crest_ls'):
                torch.manual_seed(seed)
                cfg = build_surequant_config(device='cpu', calibration_steps=25, dk_loss_type=mode)
                q = build_quantizer(512, cfg, block_size=128)
                calibrate_layer(q, train, cfg, patience=25)
                with torch.no_grad():
                    options = {'legacy': [(0, False)], 'grid_crest': [(0, False), (2, False), (2, True)],
                               'grid_crest_ls': [(2, True)]}
                    for steps, search in options[mode]:
                        q.quantizer.search_grid = search
                        q.quantizer.refine_steps = steps
                        pred = q(test)['x_hat']
                        nmse = (pred - test).square().sum() / test.square().sum()
                        print(i, seed, mode, steps, int(search), float(nmse), flush=True)


if __name__ == '__main__':
    compare(sys.argv[1])
