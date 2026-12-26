"""Run with PYTHONPATH=. python3 tests/verify_grid_crest.py /tmp/sqvl"""
import sys
import torch
from model.sure_quantizer import SureQuantizer
from qwen25vl_quant.calibration import calibrate_layer
from qwen25vl_quant.config import build_surequant_config


def compare(prefix, production=False):
    torch.set_num_threads(1)
    for i, width in enumerate((2048, 1280, 5120)):
        weights = torch.from_file(prefix + str(i), size=128 * width,
                                  dtype=torch.bfloat16).reshape(128, width).float()
        if production:
            weights = torch.from_file(prefix + str(i), size=512 * width,
                                      dtype=torch.bfloat16).reshape(512, width).float()
        for seed in range(1 if production else 3):
            for mode, coefficient in [('legacy', 0), ('crest', 0),
                                      ('grid_crest', 0), ('grid_crest', .005)]:
                if production and mode == 'grid_crest' and not coefficient:
                    continue
                torch.manual_seed(seed)
                q = SureQuantizer(width, 128, 4, clip_ratio=.9,
                                  scale_granularity='per_vector_block')
                cfg = build_surequant_config(device='cpu', calibration_steps=25,
                                             dk_loss_type=mode, lambda_range=.01 if production else 0)
                cfg.dk_grid_crest_weight = coefficient
                calibrate_layer(q, weights, cfg, patience=25)
                with torch.no_grad():
                    out = q(weights)
                    mse = (out['x_blk'] - out['x_hat_blk']).square().mean()
                    print(i, seed, mode, coefficient, float(mse / weights.square().mean()), flush=True)


if __name__ == '__main__':
    compare(sys.argv[1], "--batch" in sys.argv)
