# sure_quant

基于 PyTorch 的旋转量化框架，支持两种可插拔策略：
- `rotation`：Hadamard + Givens
- `stiefel`：基于stiefel流形约束的Householder（k 反射子）

项目目标是在低比特量化下，同时优化重建误差（MSE）与分布质量（如 KL）。

---

## 核心流程

```text
x [N, D]
  -> blockify
x_blk [N, M, g]
  -> rotation strategy (rotation / stiefel)
z [N, M, g]
  -> BlockUniformQuantizer (STE)
z_hat [N, M, g]
  -> inverse rotation
x_hat_blk [N, M, g]
  -> deblockify
x_hat [N, D]
```

其中 `M = D / g`。

---

## 目录结构

```text
sure_quant/
├── config/
│   └── default_config.py          # SureQuantConfig
├── ops/
│   ├── block_ops.py               # blockify / deblockify
│   ├── hadamard.py                # Hadamard + FWHT
│   └── givens.py                  # Givens 旋转
├── quant/
│   └── fake_quant.py              # BlockUniformQuantizer (STE)
├── model/
│   ├── wrappers.py                # CompositeBlockRotation / StiefelHouseholderRotation
│   ├── sure_quantizer.py          # SureQuantizer（策略注入）
│   └── sure_quant_linear.py       # SureQuantLinear（推理包装）
├── loss/
│   ├── reconstruction.py
│   ├── dkoleo.py
│   ├── balance.py
│   ├── range_loss.py
│   ├── total_loss.py
│   └── joint_objective.py         # stiefel 联合目标
├── train/
│   ├── calibrate_rotations.py     # calibrate_rotation
│   ├── calibrate_stiefel.py
│   ├── stiefel_optimizer.py
│   └── high_level_api.py          # SureQuantCalibrator
├── export/
│   ├── export_rotation_params.py
│   └── checkpoint_io.py
├── llava_quant/                 # 单层校准、LLaVA 校准与网格搜索
├── qwen25vl_quant/              # Qwen2.5-VL 3B / 7B 量化与评测
├── explore_learn/               # B、P 等研究方法和独立实验
├── bench_eval/                  # LLaVA 基准评测
├── docs/                        # 方法与实验说明
├── tests/
├── requirements.txt
└── README.md
```

---

## 环境要求

- Python >= 3.10
- torch==2.11.0
- pytest==7.4.4

安装：

```bash
pip install -r requirements.txt
```

---

## 实验入口

以下命令从仓库根目录启动。Bash 脚本可用 `PY` 指定 Python 解释器路径。传入数据和输出路径时推荐使用绝对路径。

| 实验 | 入口 | 说明 |
| --- | --- | --- |
| LLaVA | `bash llava_quant/run_experiment.sh best` | 也可选 `grid-all` 或 `grid-llm`，后续参数原样传给 Python |
| Qwen 3B W4A4 | `python -m qwen25vl_quant.compare_w4a4 MODEL_DIR --output OUTPUT_DIR` | 模型目录需包含 wiki.parquet 和 MME 分片 |
| Qwen 7B W4A4 | `bash qwen25vl_quant/run_7b_w4a4.sh smoke` | Linux CUDA，设定 `WIKI` 和 `MME_DIR`，完整六方法对比使用 `full` |
| Qwen 7B W4A4 MMBench | `bash qwen25vl_quant/run_7b_mmbench.sh smoke --all-rounds` | Linux CUDA，设定 `MMBENCH_TSV`，详见 [六方法评测说明](qwen25vl_quant/README.md#mmbench-7b) |
| B / P 独立校准 | `bash explore_learn/run_calib.sh P P_all` | 产物在 `explore_learn/runs/P_all/` |
| B / P 独立评测 | `bash explore_learn/run_eval.sh P_all` | lmms-eval 五任务，与整模型 PPL / MME 对比分开统计 |

- LLaVA 新入口默认前台运行，原有三个脚本保留后台默认值。用 `OUTPUT` 指定模型输出目录，`BACKGROUND=1` 时可用 `LOG` 指定日志。可通过 `PATH_PREFIX` 覆盖默认路径前缀。
- 7B 与 B / P 脚本支持 `DEVICE`，独立 B / P 脚本兼容 `DEV`。7B 的 PPL / MME 默认输出到 `output/qwen7b_w4a4`，MMBench 默认输出到 `output/qwen7b_mmbench`。
- 单独运行 `explore_learn/grid_search_calibrate_reg.py` 的相关搜索与验证需要外部模块 `scripts.validate_koleo_alternatives` 和 `scripts.validate_blindspot_fixes`。将包含该 `scripts/` 目录的父目录加入 `PYTHONPATH`。

## 快速开始

### 1) CLI 单层校准

```bash
python -m llava_quant.run_single_layer_calibration \
  --dim 4096 \
  --block-size 16 \
  --num-bits 4 \
  --steps 500 \
  --lr 1e-2 \
  --lambda-dk 0.05 \
  --output layer_sure_quant.pt
```

### 2) Python API（rotation）

```python
import torch
from config.default_config import SureQuantConfig
from model.sure_quantizer import SureQuantizer
from train.calibrate_rotations import calibrate_rotation

cfg = SureQuantConfig()
rq = SureQuantizer(
    dim=4096,
    block_size=cfg.block_size,
    num_bits=cfg.num_bits,
    order=cfg.order,
    rotation_strategy="rotation",
)

x = torch.randn(2048, 4096)
logs = calibrate_rotation(rq, x, cfg)
out = rq(x)
print(out["x_hat"].shape)
```

### 3) Python API（stiefel）

```python
import torch
from config.default_config import SureQuantConfig
from train.calibrate_stiefel import calibrate_stiefel

cfg = SureQuantConfig()
cfg.stiefel_num_reflectors = 8
x = torch.randn(2048, 4096)

result = calibrate_stiefel(x, cfg)
rq_stiefel = result["quantizer"]
out = rq_stiefel(x)
print(out["x_hat"].shape)
```

### 4) 推理包装线性层

```python
import torch
from model.sure_quant_linear import SureQuantLinear

linear = torch.nn.Linear(512, 256)
wrapped = SureQuantLinear(linear, rq_stiefel)
y = wrapped(torch.randn(32, 512))
```

---

## 配置说明（SureQuantConfig）

关键字段（`config/default_config.py`）：

- 量化：`block_size`, `num_bits`
- rotation：`givens_pairs_strategy`, `num_givens_layers`, `num_pairs_per_layer`, `order`
- 损失权重：`lambda_rec`, `lambda_dk`, `lambda_bal`, `lambda_range`
- 训练：`calibration_steps`, `calibration_lr`, `calibration_batch_size`, `dk_sample_size`
- stiefel：`stiefel_num_reflectors`
- 设备：`device`, `dtype`

---

## 测试

```bash
python -m pytest tests/ -v
```

当前测试覆盖：
- 基础算子：`block/hadamard/givens/quant/dkoleo`
- 训练与策略：`calibrate_stiefel`, `stiefel_joint`
- 端到端：`test_pipeline.py`（含 rotation vs stiefel 的 MSE / KL / 网格调参对比）

---

## 设计要点

1. **策略模式**：`SureQuantizer` 支持 `rotation` 与 `stiefel` 可插拔注入。  
2. **STE 可导量化**：前向离散、反向近似恒等，保证训练可行。  
3. **DKoleo 作为关键正则**：除重建外，优化旋转后分布的均匀性与量化友好性。  
4. **可导出/可加载**：导出按策略保存参数，加载自动重建对应量化器。

---

## License

MIT
