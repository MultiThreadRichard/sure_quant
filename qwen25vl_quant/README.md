# qwen25vl_quant

SureQuant rotation quantization for Qwen2.5-VL, implementing
[`docs/qwen2_5_vl_7b_quant_design.md`](../docs/qwen2_5_vl_7b_quant_design.md).

The package name is `qwen25vl_quant`, not `qwen2.5_quant`: a dot is not legal in
a Python package name (`import qwen2.5_quant` is a syntax error).

## Layout

| Module | Role |
| --- | --- |
| `config.py` | Scope/mode config; pins `block_size=128`; derives structure from the live HF config |
| `modeling.py` | Root resolution, target discovery, vision-MLP padding, Linear wrapping |
| `invariants.py` | The vision-MLP pad invariant and its assertion |
| `calibration.py` | Per-layer Givens calibration, `WeightRecord` capture, baking |
| `kv.py` | `Qwen25VLKVController` + the delegating `DynamicCache` subclass |
| `persistence.py` | INT4 packing, manifest, restore |
| `data.py` | Processor adaptation and activation collection (W4A4 / metrics only) |
| `run_quant.py` | CLI |

## Usage

Weight-only is the deployment path and needs **no calibration images**: weight
calibration's input is the layer's own transposed weight.

```bash
python -m qwen25vl_quant.run_quant \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --output outputs/qwen25vl_7b_w4a16 \
  --mode weight_only
```

W4A4 simulation does need data:

```bash
python -m qwen25vl_quant.run_quant --mode wa \
  --calibration-data data/qwen25vl_calib.jsonl ...
```

As a library:

```python
from qwen25vl_quant import Qwen25VLQuantScope, prepare_qwen25vl_for_quantization
from qwen25vl_quant.calibration import calibrate_qwen25vl
from qwen25vl_quant.config import build_surequant_config
from qwen25vl_quant.invariants import assert_vision_mlp_pads_zero
from qwen25vl_quant.modeling import find_vision_root

cfg = build_surequant_config()                 # block_size=128, fp32 calibration
report = prepare_qwen25vl_for_quantization(model, Qwen25VLQuantScope(), cfg,
                                           quantize_weight=True)
records = calibrate_qwen25vl(model, cfg, targets=report.targets)
assert_vision_mlp_pads_zero(find_vision_root(model).blocks)
```

## The pad invariant

The single most load-bearing detail. Padding the vision MLP from 3420 to 3456 is
only output-equivalent **while the pad coordinates stay zero**, and weight
quantization breaks that: the rotation block covering output coordinates
`[3328, 3456)` mixes 92 real coordinates with the 36 pads, so quantization
residue lands on the pad rows (measured `max|w| ~ 1.0e-2`, the same order as the
real weights).

* In `weight_only` this is harmless by luck: `down_proj`'s pad columns do stay
  exactly zero and cancel the junk channel.
* In `wa` (W4A4) it is not: `down_proj`'s activation quantizer rotates along the
  padded input dimension, mixing pad junk into real coordinates. Measured
  leakage 0.208 against a real activation magnitude of 0.4.

So `zero_vision_mlp_pads()` runs after every weight write (padding, each bake,
end of calibration, INT4 restore) and `assert_vision_mlp_pads_zero()` guards
every exit point. `tests/test_qwen25vl_quant.py::test_u10_quantization_breaks_the_pad_invariant`
asserts the defect is *real*, so the fix cannot be quietly dropped.

## Deviations from the design document

Found while implementing and testing; the code is right and the doc lags.

1. **Module paths.** The doc says `model.model.visual.blocks` and
   `model.model.language_model.layers`. On transformers 5.17 a
   `Qwen2_5_VLForConditionalGeneration` actually exposes `model.visual.blocks`
   and `model.language_model.layers` — the outer `.model` *is* the
   `Qwen2_5_VLModel`. Rather than swap one hardcoded string for another,
   `find_vision_root` / `find_language_root` try the known layouts and fall back
   to a structural search, so both work.

2. **Padding widths are not hardcoded.** `pad_vision_mlp_intermediate` rounds up
   to the next multiple of 128 and records the original width on each MLP as
   `_surequant_pad_original`. This gives 3420 -> 3456 on the real model while
   keeping small test models usable, and the manifest reports the widths that
   were actually used instead of always claiming 3420/3456.

3. **KV block size is derived.** `attach_kv_quantization` resolves the largest
   power of two up to 128 dividing `head_dim`, giving 128 on the real model
   (`head_dim=128`) without failing on smaller configurations.

4. **KV quantization runs under `no_grad` in eval mode.** The cache is written on
   every decode step; keeping the straight-through-estimator graph alive there
   would retain the whole decode history. `train()` restores gradients for
   calibration.

5. **Early stopping restores the best angles.** The design specifies patience-20
   early stopping; `calibrate_layer` additionally snapshots the best-by-
   reconstruction-loss `theta` and restores it, so a late divergence cannot
   leave a layer worse than its best checkpoint. It also bails out on a
   non-finite loss.

6. **Preparation is idempotent.** `SureQuantLinear` wraps an `nn.Linear` without
   subclassing it, so `named_modules()` reports the inner `.linear` as an
   ordinary Linear. `iter_linear_targets` therefore checks the *parent* for a
   wrapper rather than testing the child with `isinstance`; the naive version
   double-wraps every layer on a second call, which matters because the
   documented load order (`from_pretrained` → `prepare` → load state → restore
   INT4) can call `prepare` on an already-wrapped model.

## Tests

```bash
python -m pytest tests/test_qwen25vl_quant.py tests/test_qwen25vl_integration.py
```

CPU-only. `test_qwen25vl_quant.py` covers the unit cases (U1–U16);
`test_qwen25vl_integration.py` runs a tiny randomly initialised Qwen2.5-VL
through prepare → calibrate → save → restore, and additionally checks the real
7B geometry on the `meta` device (no weights allocated) — confirming exactly
358 discovered layers, all kernel constraints satisfied after padding, and the
rotation-state totals of 6,388,480 angles plus 1,825,280 Hadamard signs.

### Environment note

This repo pins `torch==2.11.0`. In an environment where `torchvision` was built
against a different torch, importing transformers can fail with
`operator torchvision::nms does not exist` before any of this code runs. That is
an environment problem, not a package one; the tests were validated with a
minimal `torchvision` stub on `PYTHONPATH`.

## Qwen2.5-VL-7B-Instruct 六组 W4A4 对照

在仓库根目录使用 Linux 单卡 CUDA 服务器。依赖 Python 3.10+、CUDA 版 PyTorch、torchvision、含 Qwen2.5-VL 的 Transformers、Pillow、PyArrow、NumPy 和 pytest。只读本地模型与数据。脚本会拒绝在 macOS 上启动。

### 输入与运行

以下示例中 WikiText-2 和 MME 路径需对应服务器实际文件。模型和 Flickr30k 默认读取 `explore_learn/common.py` 的路径，也可以通过环境变量覆盖。MME 目录应仅包含该测试集的 `test-*.parquet` 分片，和 Flickr30k 分开存放。

```bash
export MODEL_DIR=/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct
export FLICKR_DIR=/home/ecnu01/workspace/data/flickr30k/data
export WIKI=/path/to/wikitext-2-raw-v1/test-00000-of-00001.parquet
export MME_DIR=/path/to/MME/data
export DEVICE=cuda:0
export OUTPUT=output/qwen7b_w4a4_six

# 真实 GPU 冒烟测试，下面的 pytest 和 smoke 命令二选一即可
RUN_QWEN7B_SMOKE=1 python3 -m pytest -q tests/test_qwen25vl_7b_smoke.py
# bash qwen25vl_quant/run_7b_w4a4.sh smoke

# 每种方法独立进程重新加载 FP16 模型，最后复算并比较六组结果
bash qwen25vl_quant/run_7b_w4a4.sh full
```

不加载模型的单元测试用 `python3 -m pytest -q tests/test_qwen25vl_7b_w4a4.py`。直接运行 shell 冒烟测试时，六个方法各使用一张校准图、每层最多 16 个向量、一步校准、最多 64 个文本 token 和一条 MME 生成，仍覆盖 358 层。输出位于 `$OUTPUT/smoke/`，不计算 MME 总分。pytest 入口使用临时输出目录。

单独重跑某组和重新汇总：

```bash
python3 -m qwen25vl_quant.eval_7b_w4a4 grid_crest_ls \
  --model-dir "$MODEL_DIR" --flickr-dir "$FLICKR_DIR" --device "$DEVICE" \
  --wiki "$WIKI" --mme-dir "$MME_DIR" --output "$OUTPUT" \
  --steps 25 --cal-images 128 --capacity 128
python3 -m qwen25vl_quant.compare_7b_w4a4 "$OUTPUT"
```

### 实验口径

- 复用 `explore_learn.common.load_model_fp16` 的 FP16、SDPA、eval 和冻结底座逻辑，调用 `load_images` 和 `build_inputs`。Flickr30k 第一分片第 0–127 行，RGB 双三次缩放到 448×448，使用图片描述提示词和首条 caption。第 128–227 行保留，未用于校准。与 3B 的六张本地图片方案不同，跨尺寸比较有校准集差异。
- 在未量化、未填充的 FP16 模型上采集校准行。六组均从上述图片形成的候选池中按种子 0 无放回抽取。语言层最多 64 个视觉 token 和 64 个提示词或 caption 内容 token，排除聊天标记。视觉块和融合层各自最多 128 行，同一组的每层使用相同行号。样本不足时不重复。该协议替换了旧版全行蓄水池和 explore_learn 独立实验的 O1 采样，旧结果需要重跑。
- 默认 Adam 25 步，学习率 0.005，128 维分组，FP32 校准。独立旋转方法分别训练激活、转置权重的角度，共享旋转方法联合训练一套角度。保留方法自身的定标和旋转初始化，比较的是完整方法。P 与 P+grid_crest 之间仅改变正则项。

|命令行方法名|目标和定标|
|---|---|
|legacy|原始 DKoleo，裁剪比例 0.9|
|grid_crest|相对格点残差和平滑峰值项，裁剪比例 0.9|
|grid_crest_ls|grid_crest 再加候选步长搜索和两轮最小二乘更新|
|B|共享旋转，V0 聚合输出相对误差，无裁剪|
|P|共享旋转，逐 token 相对误差 + 0.1 × 前向 KL，语言层视觉和文本权重各 0.5，无裁剪|
|P+grid_crest|P 加权重侧和激活侧的 grid_crest 正则，各系数 0.5，内部峰值系数 0.005，β=4，不开启 LS|

- 单组命令中的方法名可换成表中任意一项。B/P 系列沿用 explore_learn 的符号种子 42 和 absmax/7 量化器。视觉与融合层仅使用视觉行。所有方法检查 196 个语言层、160 个视觉层、2 个融合层。独立旋转填充视觉 MLP 并重新清零，共享旋转只对 down_proj 输入和权重列补零到 3456，量化旋转后不再清零。嵌入、卷积、输出头、KV 保持浮点。均为 W4A4 伪量化，不生成打包推理权重。
- 六组沿用 3B 的 WikiText-2 raw 测试集 512 token 非重叠窗口及 MME 14 类 2374 题，最大像素 448²，贪心解码最多 8 个新 token。同一计分器按图像题对计算单题准确率和两题全对率。每组写入 JSON、JSONL 和日志。汇总时校验校准输入与采样计划摘要、模态行数、WikiText token 摘要、模型及评测设置、逐题对齐和分数，输出 comparison.json 与 15 份配对 bootstrap 报告。使用新的输出目录，避免和旧三组结果混用。

<a id="mmbench-7b"></a>
## Qwen2.5-VL-7B-Instruct W4A4 的 MMBench 六方法对比

在 Linux CUDA 服务器从仓库根目录运行。依赖与 7B PPL / MME 相同，数据只需本地模型、Flickr30k 和带答案的 MMBench dev 英文 TSV。无需 WikiText、MME 数据或外部判题服务。

```bash
export MODEL_DIR=/path/to/Qwen2.5-VL-7B-Instruct
export FLICKR_DIR=/path/to/flickr30k/data
export MMBENCH_TSV=/path/to/mmbench_dev_20230712.tsv
export DEVICE=cuda:0
export OUTPUT=output/qwen7b_mmbench

# 六方法真实冒烟测试，每组一张校准图、最多 16 行、1 步，评第一题的全部轮次
bash qwen25vl_quant/run_7b_mmbench.sh smoke --all-rounds

# 正式 CircularEval，推荐作为主报指标
bash qwen25vl_quant/run_7b_mmbench.sh full --all-rounds

# 可选的单轮对照，另行校准并评测
bash qwen25vl_quant/run_7b_mmbench.sh full --no-all-rounds
```

脚本按 `legacy`、`grid_crest`、`grid_crest_ls`、`B`、`P`、`P+grid_crest` 启动六个独立进程。默认关闭 CircularEval。设置 `CIRCULAR_EVAL=1` 等同于传入 `--all-rounds`，显式命令行开关优先。可用 `PY` 指定解释器。

- **校准**沿用上文 7B 六组流程。使用 Flickr30k 第一分片前 128 张图及首条 caption，种子 0，语言塔最多 64 行视觉和 64 行文本，视觉与融合各最多 128 行。Adam 25 步，学习率 0.005。每组覆盖语言 196、视觉 160、融合 2，共 358 个线性层。仅模拟 W4A4，保留各方法自身的目标、初始化和定标。
- **题目**需要 `index`、`image`、`question`、连续的 2–4 个选项列（A 至 D）及 `answer` 字母。支持可选的 `hint`、`category`、`l2-category` 和图片索引引用。若 TSV 已包含相对原题编号加百万整数倍的轮换副本，检查其题干、图像和选项答案映射后只使用原题。无标签 test 文件不能用于本地准确率对比。
- **生成**使用 Qwen 聊天模板，按提示、题干、选项和单字母回答指令组装输入。每题单独组批，图像最大像素数 448²，贪心解码最多 8 个新 token。CircularEval 将 N 个选项依次左移 0 至 N−1 位，按展示位置重新标注正确字母。每题只有全部轮次正确才得分。采用与仓库 LLaVA 共用的本地启发式字母解析，无法解析计错，结果可能与官方服务器判分有差异。
- **输出**保存在 `$OUTPUT/single/` 或 `$OUTPUT/circular/`，冒烟测试额外隔离在 `$OUTPUT/smoke/` 下。每组输出逐轮 JSONL、指标 JSON、运行日志。汇总时核对校准指纹、分组行数、TSV SHA-256、模型和生成设置，再逐题复算。正式 `comparison.json` 包含总体、类别和二级类别准确率（0–1）、解析失败轮数、相对 legacy 和 P+grid_crest 相对 P 的变化（百分点）。冒烟测试只生成 `smoke_check.json` 作为汇总。请为不同版本的实验使用独立输出目录。

单独重跑某组或只复算已有六组 CircularEval 结果：

```bash
python3 -m qwen25vl_quant.eval_mmbench P+grid_crest --all-rounds \
  --model-dir "$MODEL_DIR" --flickr-dir "$FLICKR_DIR" --device "$DEVICE" \
  --question-file "$MMBENCH_TSV" --output "$OUTPUT"
python3 -m qwen25vl_quant.compare_7b_mmbench "$OUTPUT/circular" --question-file "$MMBENCH_TSV"
```

无权重单元测试使用 `python3 -m pytest -q tests/test_qwen25vl_7b_mmbench.py`。Linux CUDA 上也可用 `RUN_QWEN7B_MMBENCH_SMOKE=1 python3 -m pytest -q tests/test_qwen25vl_7b_mmbench_smoke.py` 启动六组真实冒烟测试，该测试使用临时输出目录。未显式开启或非 Linux 环境自动跳过。

### P-AdaptiveLS 与 P 的配对评测

`P-AdaptiveLS` 复用 P 训练的共享旋转。每层固定旋转，分别用 AbsMax 和 GridLS 同时量化权重、激活。在相同校准行上比较逐 token 相对输出平方误差，语言层对视觉和文本均值等权，视觉与融合层只用视觉行。GridLS 以 absmax/7 为基准，在 1、0.88、1.10 倍步长中逐组选择误差最小者，再交替更新整数码和最小二乘步长两次。

相对降幅超过 1% 的层按降幅降序排列，最多 50% 的线性层使用 GridLS（358 层中最多 179 层）。其余层保留 AbsMax。两个超参位于 `w4a4_protocol.py` 的 `P_REFINEMENTS`。选择结果写入 `P-AdaptiveLS.calibration.json`，包含每层的两种误差和最终定标方法。原有六组 PPL、MME 和 MMBench 启动脚本保持原方法列表。

在 Linux CUDA 服务器仓库根目录设置上文的 `MODEL_DIR`、`FLICKR_DIR` 和 `MMBENCH_TSV`。每个种子只改变 Flickr30k 校准行的采样，图片及其首条 caption 保持固定。PyTorch 种子为 0，旋转符号种子为 42。配对脚本固定开启 CircularEval，每对在同一张卡上串行评测。双卡时设 `GPU_IDS=0,1` 可并行运行种子 1 和 2。

```bash
export RUN_DATE=$(date +%F) LOG_ROOT=logs GPU_IDS=0
# 默认从头运行种子 0、1、2。若要复用种子 0，同时设置下列两个目录。
# export P_ZERO=output/qwen7b_mmbench
# export ADAPTIVE_ZERO=logs/P-AdaptiveLS_2026-12-29

python -m pytest -q tests/test_qwen25vl_7b_{adaptive_ls,paired_seeds}.py
RUN_PAIRED_SMOKE=1 python -m pytest -q tests/test_qwen25vl_7b_paired_seeds.py
bash qwen25vl_quant/run_7b_mmbench_paired.sh full
# 保持原 RUN_DATE 和目录设置，仅复算分数
bash qwen25vl_quant/run_7b_mmbench_paired.sh full compare
```

复用种子 0 时，两个来源目录须分别包含正式的 `circular/` 或冒烟的 `smoke/circular/`。旧种子 0 结果没有记录 sign_seed 时按原始配置 42 处理。新结果写入 `logs/<方法>_<日期>/seed_<种子>/circular/`，汇总在 `logs/P-AdaptiveLS_<日期>/paired/circular/comparison.json`。冒烟时使用 `smoke/circular/`。同日重跑请使用独立 LOG_ROOT 以保留旧预测。

汇总根据原始 TSV 和逐轮回答重新计分，核验层数、选层排名、评测协议和采样指纹。每对指纹相同，三组指纹互异。正式报告给出准确率均值、样本标准差、胜场、选层 Jaccard 相似度及配对差的 95% t 区间。只有三个种子，区间依赖分布假设，只反映校准行采样的变化。
