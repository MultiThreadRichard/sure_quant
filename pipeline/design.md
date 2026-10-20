# LLaVA-1.5-7B W4A16 (cuda_op/opt2) 校准量化与推理流水线设计

## 0. 范围与约束

- 所有开发、构建产物与测试仅位于 `pipeline/`。仓库内其它目录只做只读复用（`config`、`model`、`ops`、`quant`、`loss`、`train`），并通过 `sys.dont_write_bytecode = True` 避免写入 `__pycache__`。
- CUDA 源码 `cuda_op/opt2/w4a16_sm120_ops_opt2.cu` 只读，编译产物写入 `pipeline/build/`，不使用 `cuda_op/opt2/build_sm120_ops_opt2`。
- 目标设备：sm_120（RTX 6000D，`cuda:3`；`cuda:1` 被其它进程占用约 77GB，不使用）。

## 1. 参考实现要点（只读）

| 项 | 参考实现 (`llava_quant/llava_wa`) | 本流水线处理 |
|---|---|---|
| 网格 | 24 组超参，每组整模型重新量化+校准，按 **全层平均激活验证 MSE** 选 1 组 | 同一网格，改为 **逐层、逐量化器** 选择（见 §2） |
| 校准 | `train.calibrate_rotation`（Adam 只优化 Givens θ） | 直接复用该函数 |
| 激活统计 | 原始 FP 模型一次性前向 hook 收集，按 `max_vectors_per_layer` 子采样 | 同样方式，各层独立 |
| 权重落盘 | `_compress_int4_weights` 对已伪量化权重再次旋转并重算 scale | **直接保存校准时的 codes 与 scale**（修复 `clip_ratio<1` 时的二次量化误差） |
| 推理 | 仅伪量化（fp16 权重回写） | 真 INT4 打包 + opt2 CUDA 算子 |

## 2. 阶段一：校准量化，网格超参是否保留

### 2.1 结论

网格超参**保留为搜索空间，但不固定为单组**。理由：

1. 激活量化器与权重量化器彼此独立，且每层的激活统计只来自 FP 模型一次前向，因此参考实现的目标
   `mean_l MSE_l(cfg)` 是按层可加的：`mean_l min_c MSE_l(c) <= min_c mean_l MSE_l(c)`。
   逐层选择在相同网格上**不差于**全局单组，且无需额外学习。
2. 对每个 (层, 量化器) 候选，学习到的 θ 已在网格搜索中得到，选中即为最终参数，无需“固定一组再重新学习”。
3. 同一次运行同时输出“全局单组”的结果（`--selection global`：选使各层 MSE 之和最小的那一组，直接取其已学习的 θ），便于对比。报告中给出两者的平均 MSE 与逐层选中分布，作为保留/固定的依据。

### 2.2 流程

1. 加载 FP 模型（fp16，`cuda:3`）与 processor。
2. 选择待量化线性层：vision_tower、multi_modal_projector、language_model 中满足 `in_features % 128 == 0 and out_features % 128 == 0` 的 `nn.Linear`，排除 `lm_head`。其余层保持 fp16（报告中列出）。
3. 从 flickr30k parquet 读取前 `calibration_samples`（默认 128）张图，用 `processor.apply_chat_template` 构造与参考一致的 prompt，forward hook 收集输入（每层子采样至 `max_vectors_per_layer=512`，`seed=42`）。
4. 按 `validation_fraction=0.2` 划分每层激活为 train/val（固定 seed）。
5. 对每个层，固定一个随机 Hadamard 符号（由 seed+层序号决定），同一层所有网格组共享该符号，保证组间可比。
6. 对网格中每组 cfg（24 组）：
   - 激活：以 train 激活调用 `calibrate_rotation`，val 上计算 `mean((x_blk - x_hat_blk)^2)`。
   - 权重：以 `W^T` 调用 `calibrate_rotation`，在 `W^T` 上计算重建 MSE（与参考 `weight_reconstruction_score` 一致）。
   - 保存该组学习到的 state（signs + θ，CPU 缓存，体量很小）。
7. 每层、每量化器取 MSE 最小的组（`selection=per_layer`，默认）。
8. 由选中的权重量化器直接生成 INT4 codes（见 §3）。

### 2.3 成本估计

网格计算量与参考实现相同（24 组 × ~370 层 × 2 量化器 × 200 步）。`calibrate_rotation` 内部小算子较多，预计数小时量级；可通过 `--calibration-lr`、`--lambda-*-grid` 等参数缩减网格。

## 3. 量化产物格式（阶段一输出）

输出目录 `pipeline/runs/<name>/`：

- `config.json`、processor 文件（`save_pretrained`）。
- `llava_{mode}.pt`，mode 为 `w4a4` 或 `w4a16`（`torch.save`，仅含 tensor/基本类型，`weights_only=True` 可加载）：
  - `format`: `"llava_w4a16"`，`version`: 1
  - `base_checkpoint`、`quant`（block_size、num_bits、clip_ratio、rotation_order 等）
  - `layers[name]`：
    - `in_features`、`out_features`
    - `packed_weight`: uint8 `[in, out/2]`，有符号 INT4 两补码，低 nibble 为偶数列
    - `weight_scale`: fp32 `[in, out/128]`（per_vector_block）
    - `out_signs`: fp32 `[out/128, 128]`，`out_theta`: fp32 `[out/128, 448]`（内核输出域逆旋转参数）
    - `act`: `{dim, block_size, num_bits, clip_ratio, scale_granularity, order, state_dict}`（激活量化器的 Hadamard 符号与 Givens θ，运行时前处理使用）
  - `dense_state`：其余所有 fp16 参数/缓冲（embedding、norm、lm_head、所有偏置、视觉 patch 等）。
- `calibration_report.json`：每层每组的激活/权重 MSE 表、逐层选中组、全局单组结果与平均 MSE。

### 3.1 INT4 codes 的生成（修复参考实现的 round-trip 问题）

对选中的权重量化器 `Q`，以校准后的 `Q.rotation` 直接计算：

```
Wt   = W.T                                  # [in, out]
z    = Q.rotation(blockify(Wt, 128))         # [in, out/128, 128]，旋转域
z_hat, scale = Q.quantizer(z)               # scale: [in, out/128]
codes = round(z / broadcast(scale)).clamp(-8, 7)   # 与 z_hat 一致，不再对已伪量化权重重算
packed = pack_signed_int4(codes.reshape(in, out))   # [in, out/2]
```

`scale` 直接来自旋转域 `z` 的 absmax×clip_ratio，因此 `clip_ratio<1` 时不会产生参考实现中的二次量化偏差。测试中验证 `codes*scale == z_hat`。

## 4. 阶段二：推理

### 4.1 是否需要重新实现 LlavaForConditionalGeneration 的前向

**不需要。** 结论与依据：

- LLaVA 中所有权重相乘都经由 `nn.Linear`：CLIP 视觉塔的 q/k/v/out_proj 与 fc1/fc2，projector 的 linear_1/linear_2，Llama 解码器的 q/k/v/o_proj 与 gate/up/down_proj。`lm_head`、embedding、RMSNorm、LayerNorm、RoPE、注意力（SDPA）、KV cache、`generate` 全部保持 transformers 原实现。
- 因此只需把上述 `nn.Linear` 替换为 `W4A16Linear`，其 `forward(x)` 与 `nn.Linear` 语义相同（输入 `[..., in]`，输出 `[..., out]`）。HF 的整个前向、缓存与 `generate` 原样复用。
- 需要重新实现的情形（本次不做）：融合 QKV 或融合 gate/up 以减少 kernel 启动、量化 KV cache、将激活量化融入 GEMM 内核。

### 4.2 W4A16Linear 的前向

```
x2   = x.reshape(-1, in)
a    = ActQuantizer(x2.float())["x_hat"].half()     # 原始输入域的伪量化激活（repo SureQuantizer）
z    = w4a16_gemv_sm120(a, B, S) if M <= 8 else w4a16_gemm_sm120(a, B, S)   # 旋转输出域
y    = inverse_rotate_sm120(z, out_signs, out_theta)  # 每 128 列块的 Givens^-1 + Hadamard^-1
y    = y + bias
```

- 正确性依据：`W_hat^T` 的每个输出块为 `R^-1` 作用于 `Wrot_hat`，而 `R^-1` 对每行是线性的，因此 `x_hat @ W_hat^T = R^-1_blk(x_hat @ Wrot_hat)`。
- 激活量化仍在 PyTorch 中完成（内核接收 fp16 A）。这是当前版本的主要开销，记为后续优化项。
- 激活量化器依赖 repo 的 `model.sure_quantizer.SureQuantizer` 实现（只读复用），推理时需要 `REPO_ROOT` 在 `sys.path` 中。

### 4.3 加载流程

1. `LlavaForConditionalGeneration._from_config(config, torch_dtype=fp16)` 在目标设备上构建模型（不使用 meta 设备，避免非持久缓冲区如 RoPE `inv_freq` 未初始化）。
2. 用 `W4A16Linear` 替换 `layers` 中的每个 `nn.Linear`（构造时加载 packed 权重、scale、旋转参数与激活量化器状态）。
3. `load_state_dict(dense_state, strict=False)`，断言缺失键全部属于 `W4A16Linear` 模块。
4. `eval()`，`AutoProcessor` 从产物目录加载。

## 5. 代码结构（pipeline/）

```
pipeline/
  design.md
  component/
    __init__.py
    paths.py        # REPO_ROOT、sys.path 注入、默认路径、bytecode 关闭
    cuda_ext.py     # 编译 opt2 .cu 到 pipeline/build，暴露 gemm/gemv/inverse_rotate
    int4.py         # pack/unpack 有符号 INT4
    rotation.py     # SureQuantizer 旋转 → 内核格式 (signs, theta)；INT4 codes 生成
    grid.py         # 网格展开、逐层选择
    data.py         # 校准图像读取、激活收集、train/val 划分
    calibrate.py    # 阶段一主流程（逐层网格 + 导出）
    artifact.py     # 产物保存/读取
    qlinear.py      # W4A16Linear
    inference.py    # 阶段二：加载与生成
  stage1_calibrate.py
  stage2_infer.py
  tests/
    conftest.py
    test_int4.py
    test_kernels.py
    test_qlinear.py
    test_artifact_pipeline.py   # 小型随机 LLaVA：阶段一 → 产物 → 阶段二
```

## 6. 测试计划

1. `test_int4.py`（CPU）：pack/unpack 往返覆盖 [-8,7] 全部取值；与参考 `_pack_signed_int4` 结果一致。
2. `test_kernels.py`（cuda:3）：
   - `w4a16_gemm_sm120`、`w4a16_gemv_sm120` 与 `A @ (code*scale)` 的 torch 参考对比（M=1,4,8,33）。
   - `inverse_rotate_sm120` 与 repo `CompositeBlockRotation.inverse` 对比（随机 θ、随机符号）。
3. `test_qlinear.py`（cuda:3）：随机线性层经 SureQuantizer 校准后，`W4A16Linear` 输出与伪量化参考（`SureQuantLinear` 的激活路径 + 伪量化权重）对比。
   同时验证 `codes*scale == z_hat`（修复 round-trip 问题的回归测试），以及 `clip_ratio=0.9` 时的情形。
4. `test_artifact_pipeline.py`（cuda:3，小模型）：随机初始化的小型 LLaVA（hidden=256，vision image_size=336 以匹配 processor），
   用合成图像运行阶段一（小网格、少量步数）→ 保存产物 → 阶段二加载 → 比较 logits 与伪量化参考模型，并跑通 `generate`。

运行方式：`CUDA_VISIBLE_DEVICES=3 python -m pytest pipeline/tests -q`（仓库外路径不写入）。
