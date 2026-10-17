# 学习得到的 Givens 旋转：保存、加载与 *_opt 算子的唯一方案

范围：`run_grid_search` 产出的 `best_quantized_model`（`model_saved/llava_7b_surequant_w4a16/best_quantized_model`），加载与推理代码为 `tests/test_remotesensing_sample_qusu.py`。本文只给出一种经过验证的方案。原始代码未修改；验证脚本位于 `/tmp/analysis_check/`。

## 1. 结论

学习得到的 θ 已经正确保存到磁盘，加载链路也能恢复出同一个旋转。但现有保存路径存在一个缺陷：导出 INT4 码时会对已烘焙（baked）的权重重新拟合 scale，当 `clip_ratio < 1`（当前检查点为 0.9）时，加载后的权重与校准时的权重不一致。

唯一方案：**在校准烘焙时缓存 INT4 码和 scale，保存时直接使用缓存，不再重新拟合；推理时用 θ/signs 驱动 `w4a16_gemm_rot_sm120`，并为其增加 bias 支持。**

## 2. 现状核验

### 2.1 保存内容

- `persistence.py:138` 的 `state_dict` 包含 θ 与 signs。验证：`pytorch_model.bin` 中 `givens.theta` 与 `hadamard.signs` 各 370 个，θ 均值绝对值约 0.14，说明已学习，不是初始零值。
- 370 个被打包的层的 `linear.weight` 已从 `pytorch_model.bin` 删除，只保留在 `surequant_int4_weights.pt` 中。
- 146 个打包层带 `linear.bias`（CLIP 视觉塔与投影器），其余 224 个语言模型层无偏置。偏置保留在 `pytorch_model.bin`。

### 2.2 加载链路

`load_quantized_model`（`persistence.py:197-264`）的流程：
1. 按 `surequant_config.json` 重建 `SureQuantLinear` 包装，量化器结构与保存时一致；
2. `load_state_dict(strict=False)`（`persistence.py:243`、`:250`）加载 θ、signs、bias；
3. `_restore_int4_weights`（`persistence.py:261`）解包 → 乘 scale → `rotation.inverse` → 写回 fp16 权重。

测试脚本调用的是这条链路，推理时使用的是 fp16 `nn.Linear`（`SureQuantLinear.forward` 的 weight-only 分支，`model/sure_quant_linear.py:71-72`）。

### 2.3 缺陷：保存时重新拟合 scale

`_compress_int4_weights`（`persistence.py:71-74`）对已烘焙权重 `Ŵ` 重新执行：
```
rotated = rotation(blockify(Ŵᵀ))
_, scale = quantizer(rotated)            # scale 由 Ŵ 的 absmax 重新计算
codes = round(rotated / scale).clamp(-8, 7)
```

设校准时 `scale₀ = clip·absmax(z)/7`，`q₀ = round(z/scale₀)` 且 `|q₀|` 最大为 7（`clip < 1` 时饱和到 7）。烘焙后 `Ŵ` 的块内最大绝对码为 `M = max|q₀| = 7`，重新拟合得到：
`scale₁ = clip·M·scale₀/7 = 0.9·scale₀`。

此时 `q₀·scale₀ / scale₁ = q₀/0.9`，再次量化后：
- 每个块的最大元素 `7·scale₀` 变为 `round(7/0.9)=8` 再饱和为 7，解码结果为 `7·0.9·scale₀ = 6.3·scale₀`，缩小 10%；
- 其余元素也会额外产生最多 `scale₁/2` 的舍入误差。

`clip = 1.0` 时 `M·clip/7 = 1`，`scale₁ = scale₀`，因此不受影响。

验证（`/tmp/analysis_check/roundtrip_check.py`，CPU，`SureQuantLinear` 256×256，θ~N(0,0.15²)，使用仓库中的 `_compress_int4_weights` 与 `_restore_int4_weights`）：

| clip_ratio | 加载后权重 vs 烘焙权重 | 结论 |
|---|---|---|
| 0.9 | 平均相对误差 5.3%，最大 8.4% | 不一致 |
| 1.0 | 0 | 一致 |

θ 在两种情况下都正确恢复（`theta_loaded_equal=True`），`load_state_dict` 的 missing 仅为 `layer.linear.weight`（符合预期）。

注意：网格搜索的评分（`weight_reconstruction_score`，`calibration.py:87`）是在烘焙权重上计算的，所以不会发现这个误差。

## 3. 唯一方案

### 步骤 1：烘焙时缓存码与 scale

修改 `SureQuantLinear.quantize_weight`（`model/sure_quant_linear.py:40-57`）：
- 对 `weight_t` 计算 `rotated = rotation(blockify(weight_t))`；
- `_, scale = quantizer(rotated)`；
- `codes = round(rotated / scale_bc).clamp(-8, 7)`（与 `quant/fake_quant.py:131-133` 完全相同的公式）；
- 烘焙权重 `= deblockify(rotation.inverse(codes * scale_bc))` 写回 `linear.weight`，保证与缓存一致；
- 把 `codes` 按 `[K, N]` 行优先打包为 uint8 `[K, N/2]`，把 `scale` 存为 fp32 `[K, N/128]`，作为模块属性（CPU，不进入 GPU 显存）。

验证：`/tmp/analysis_check/bake_cache_check.py`（CPU）中，缓存码恢复与烘焙权重完全一致（clip 0.9 与 1.0 均为 0 误差）。

### 步骤 2：保存直接使用缓存

修改 `_compress_int4_weights`（`persistence.py:52-93`）：删除第 71-74 行的重新拟合，直接读取步骤 1 的缓存；若某个 `SureQuantLinear` 没有缓存，报错。artifact 格式保持 `INT4_FORMAT_VERSION = 1` 不变，旧格式仍可加载。

### 步骤 3：加载与校验

`load_quantized_model`（`persistence.py:250`）保持 `strict=False`，但增加校验：missing 键只允许是被打包层的 `*.linear.weight`，unexpected 键必须为空，任何 `rotation.` 键缺失都报错。这样 θ 或 signs 名称不匹配时不会静默退化为恒等旋转。

`_restore_int4_weights`（`persistence.py:95-124`）保持不变，它已经使用加载的 θ/signs 做逆旋转，并验证为与烘焙权重一致。

### 步骤 4：推理走 *_opt 算子

仅针对 weight-only 检查点（`quantize_activation=false`，即当前 `surequant_config.json` 的配置）。在 `SureQuantLinear` 中注册 buffer：
- `int4_packed`：uint8 `[K=in, N/2]`（来自步骤 1，已是算子需要的布局）；
- `int4_scale`：fp32 `[K, N/128]`；
- `signs`、`theta`：直接引用 `weight_quantizer.rotation.hadamard.signs` 与 `.givens.theta`（不复制，保证与学习结果同一份）；
- `bias`：来自 `linear.bias`（可为空）。

`forward` 的 weight-only 分支（`model/sure_quant_linear.py:71-72`）改为：
`y = w4a16_gemm_rot_sm120(x2d, int4_packed, int4_scale, signs, theta, bias)`，再 reshape。

## 4. *_opt 算子需要的修改

已验证不需要修改的部分（不用改）：
- θ 的符号与布局：`[N/128, 448]`，配对顺序与 `build_butterfly_pairs(128)` 一致，`inverse` 的角度取负与逆序已在随机 θ 下验证（相对误差 2.4e-4，负对照 1.5）；
- signs 布局 `[N/128, 128]` 与 1/√128 归一化；
- 打包布局（低 nibble = 偶数列，有符号补码）与 scale 布局 `[K, N/128]`；
- 约束：LLaVA 检查点中 K ∈ {1024, 4096, 11008}，N ∈ {1024, 4096, 11008}，均满足 `N % 128 == 0`、`K % 32 == 0`。`w4a16_gemm_rot_sm120` 还要求 `K % c.bk == 0`（`fused_opt.cu:822`），需要逐个核对各 cfg 的 BK 与 K=11008 是否整除（尚未核对）。

必须修改的部分（缺失 bias）：

| 文件 | 位置 | 修改 |
|---|---|---|
| `cuda_op/w4a16_sm120_fused_opt.cu` | `gemm_rot_fused_kernel` 写回（第 382 行） | 写回前加 `bias[n]`（fp32，`n = blockIdx.y*128 + lane + 32r`），再统一转 fp16 |
| `cuda_op/w4a16_sm120_fused_opt.cu` | `reduce_rot_kernel` 写回（第 500 行） | 同上；split-K 与 M≤8 流式路径都经过它，只需改这一处 |
| `cuda_op/w4a16_sm120_fused_opt.cu` | `w4a16_gemm_rot_sm120`（第 747 行起） | 新增可选参数 `c10::optional<Tensor> bias`，检查为 fp16、`[N]`、contiguous |
| `cuda_op/w4a16_sm120_fused_opt.py` | `w4a16_gemm_rot_sm120`（第 32-47 行） | 增加 `bias=None` 并传入 `_ext` |
| `cuda_op/w4a16_sm120_ops_opt.cu` | `inverse_rotate_sm120` 写回（第 1057 行） | 同样加 bias，保持 "与 `inverse_rotate(gemm())` 结果一致" 的契约 |

说明：加 bias 应放在逆旋转之后（`y = R⁻¹(·) + b`），不能先加到旋转前的域里。

## 5. 验证计划

1. **保存/加载（CPU）**：重复 `bake_cache_check.py` 与 `roundtrip_check.py`，要求 clip 0.9 与 1.0 的加载权重与烘焙权重完全一致。
2. **检查点重生成（必需）**：当前 `best_quantized_model` 是用有缺陷的保存路径生成的，必须用修复后的代码重新保存（`--mode best` 使用保存的最优配置重新校准一次，或重新跑网格搜索）。当前检查点不应作为基线。
3. **算子 vs Python（GPU 3）**：对真实层（如 `vision_tower...k_proj`，`[1024,1024]`，以及 `language_model...down_proj`，`[4096,11008]`），比较 `w4a16_gemm_rot_sm120(x, ..., bias)` 与 `F.linear(x, restored_weight, bias)`，覆盖 M=1 与 M>8。预期相对误差约 4e-4（fp16 scale 与 fp16 输出舍入）。
4. **端到端**：`tests/test_remotesensing_sample_qusu.py` 的 KL、cos、PCC 与 FP 基线比较，对比重生成前后的结果。当前测试中的 `compare_with_full_model` 只比较输出 token，不能覆盖权重级误差，应在第 1、3 步中验证。

## 6. 限制

- 本方案仅覆盖 weight-only 检查点。`quantize_activation=true` 需要额外的激活前处理算子（前向旋转→量化→逆旋转），不在本方案内。
- 未在真实 LLaVA 7B 上加载重新保存的模型，也未运行 `test_remotesensing_sample_qusu.py`，上述 1–4 步是待执行的验证。
- `_restore_int4_weights` 的解码结果是 fp32 再转 fp16，算子路径中 scale 会先转 fp16，两者存在 fp16 量级（约 5e-4）的差异，属于预期误差。
