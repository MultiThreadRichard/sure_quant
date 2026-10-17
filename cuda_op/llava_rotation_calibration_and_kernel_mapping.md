# LLaVA W4A16 旋转量化：校准学习范围与 *_opt 逆旋转算子映射

分析范围：`llava_quant/` 与 `model/`、`ops/`、`train/` 下的 Python 实现（只读），以及 `cuda_op/*_opt` 的 CUDA 实现。未修改任何原始代码；唯一的新增是本文件和 `/tmp/analysis_check/check_inverse.py`（数值校验脚本，不在仓库内）。

## 1. 校准学习范围（问题 1）

结论：**是。** 在 `run_grid_search` 的算法下，只有 Givens 角度 θ 通过校准学习；Hadamard 部分（随机符号 + FWHT）不学习。Givens 的逆没有独立参数，它是同一组 θ 的转置（θ → −θ，逐级逆序）。

证据链：

| 环节 | 位置 | 作用 |
|---|---|---|
| 搜索主流程 | `llava_quant/llava_wa/search.py:186-330` | 每个 trial 新建模型 → `quantize_llava_model` → `calibrate_all_quantizers` → 评分 |
| 量化器构造 | `llava_quant/llava_wa/modeling.py:9-41` | 激活量化器仅在 `quantize_activation=True` 时创建（:22）；权重量化器在 `out_features % block_size == 0` 时创建（:32） |
| 逐层校准 | `llava_quant/llava_wa/calibration.py:42-80` | 激活：:60-68 调 `calibrate_rotation`；权重：:73-75 调 `calibrate_rotation`，:79 `quantize_weight()` 烘焙 |
| 只训练 θ | `train/calibrate_rotations.py:84-92` | `hasattr(rotation, "givens")` 检查；`Adam(rotation.givens.parameters())`，优化器中没有其他参数 |
| 损失 | `train/calibrate_rotations.py:127-136` | `loss_rec = MSE(x_blk, x_hat_blk)`，另加 DKoleo/Balance/Range（作用于旋转后的 z） |
| Hadamard 符号 | `ops/hadamard.py:144-146` | `register_buffer("signs", ...)`，随机 ±1，不是 Parameter，不进入优化器 |
| θ 的定义 | `ops/givens.py`，`BlockGivensRotation.__init__` | `nn.Parameter(zeros(num_blocks, num_pairs))`，零初始化（恒等变换起点） |
| 逆旋转 | `ops/givens.py:285`（inverse），`ops/hadamard.py:166-183`（inverse），`model/wrappers.py:39-46` | Givens 逆：逆序 + 角度取负；Hadamard 逆：FWHT 后乘 signs |
| 逆旋转在损失里 | `model/sure_quantizer.py:168-186` | `x_hat_blk = rotation.inverse(z_hat)`，梯度经逆旋转回到同一个 θ |
| 超参约束 | `llava_quant/llava_wa/config.py:31-38` | `calibration_steps`、`calibration_lr`、`clip_ratio` 必须为正，所以 θ 在网格搜索中一定会被训练（不存在 steps=0 的仅 Hadamard 路径） |
| 默认网格 | `llava_quant/llava_wa/config.py`（parser）；`search.py:31-43` | CLI 默认 `calibration-steps=[200]`，`calibration-lr=[0.001, 0.005]`；`BEST_TRIAL_FALLBACK` 为 steps=100、lr=0.005 |
| 可选旋转策略 | `config.py`（`--rotation-strategy`） | `choices=("rotation",)`，因此 CLI 只能走 Hadamard+Givens；Stiefel 分支无 `givens`，不能被 `calibrate_rotation` 训练 |

需要注意的表述：
- 严格来说，“Givens 逆旋转是学习得到的”应表述为：**逆旋转没有自己的参数，它复用前向的 θ**。训练时逆旋转参与重建损失，所以 θ 通过逆旋转也接收梯度。
- Hadamard 的正向和逆向都由固定的随机符号和 FWHT 决定，既不学习也不更新。

数据路径（本次网格配置）：`llava_quant/grid_search/grid_search_all_w4a16.sh` 传入 `--no-quantize-activation`，所以 `activation_quantizer = None`，只有**权重**侧的旋转被学习（`modeling.py:22`，`calibration.py:60`）。`search.py:246` 也因此走 `weight_reconstruction_score`。

权重侧旋转的方向：`quantize_weight` 取 `weight.T`，形状 `[K=in, N=out]`，沿 **out（N）** 方向按 128 分块，因此逆旋转作用在输出通道块上。这一点是问题 2 的关键。

## 2. *_opt 逆旋转算子的正确性（问题 2a）

结论：**`inverse_rotate_sm120` 与 `w4a16_gemm_rot_sm120` 的 epilogue 在数学上正确地实现了 `CompositeBlockRotation.inverse`（G⁻¹ 后 H⁻¹）**，对任意（非零）θ 和随机符号均成立；但它们只覆盖**权重侧（N 方向）**的逆旋转，不覆盖激活侧（K 方向）。

### 2.1 实现对照

| 项目 | Python | CUDA（`w4a16_sm120_ops_opt.cu` / `w4a16_sm120_fused_opt.cu`） |
|---|---|---|
| 逆序 | `CompositeBlockRotation.inverse`：先 `givens.inverse`，再 `hadamard.inverse`（`wrappers.py:41-42`） | `rotate128_inverse`：先 `givens_step<6>..<0>`，再 `fwht_step<1>..<64>`（fused_opt.cu:135-150） |
| Givens 逆 | 角度取负，逆序（`givens.py` `_apply_pair_groups(inverse=True)`） | 表 `(cos(−θ), sin(−θ))`，`stage_rotation_tables`（fused_opt.cu:155-165） |
| 配对 | `build_butterfly_pairs`：步长 1, 2, …, g/2，同步长内按下标升序 | `givens_j<L>` 与之一致，`ang[L*64 + j]`；共 448 对 |
| Hadamard 逆 | `fwht_lastdim(x) * signs`，FWHT 带 1/√g | 未归一化 FWHT，`s_sign = signs / √128`（`0.08838834764831845`） |
| θ 布局 | `[num_blocks, 448]` | `theta [N/128, 448]` |
| 符号布局 | `[num_blocks, 128]` | `signs [N/128, 128]` |
| 权重打包 | `_pack_signed_int4`：行优先，低 nibble 为偶数下标（`persistence.py:27-35`） | `B_packed [K, N/2]` uint8，低 nibble 为偶数列，LUT 解码为有符号（fused_opt.cu:83-90） |
| 缩放 | `per_vector_block`，`scale [K, N/128]`（`persistence.py:52-93`） | `scale [K, N/128]` fp32 |

### 2.2 数值验证

脚本：`/tmp/analysis_check/check_inverse.py`，使用随机 θ（N(0, 0.5²)）、随机符号、随机 int4 码与缩放；在 GPU 3（`CUDA_VISIBLE_DEVICES=3`）上运行；日志在 `/tmp/analysis_check/run.log`。

| 检查项 | 相对误差（最大绝对误差 / 参考最大值） | 说明 |
|---|---|---|
| Python 自身往返 `R.inverse(R.forward(x))` | 9.5e-7（绝对值） | 环境基线 |
| `inverse_rotate_sm120` vs Python `inverse` | 2.4e-4 | fp16 输出的舍入量级 |
| 负对照：`inverse_rotate_sm120` vs Python `forward` | 1.53 | 方向错误时误差显著，检验有效 |
| `w4a16_gemm_rot_sm120` vs `R^{-1}(A @ W_deq)`，M=37 | 3.9e-4 | 融合 epilogue |
| 同上，与 `inverse_rotate(gemm(...))` 未融合路径比较 | 3.9e-4（两者完全一致） | 与未融合契约一致 |
| `w4a16_gemm_rot_sm120`，M=1（streaming 路径） | 3.8e-4 | |
| 负对照：θ 取负 | 1.26 | |

### 2.3 正确性成立的条件

1. **输出侧 epilogue 对权重量化器成立**。设权重量化器按 N 方向分块，Ŵ 的第 k 行第 b 块为 R⁻¹(ẑ_{k,b})。由 R⁻¹ 的线性性：
   `y_b = Σ_k x_k · R⁻¹(ẑ_{k,b}) = R⁻¹( Σ_k x_k · ẑ_{k,b} ) = R⁻¹( (x · Ẑ)_b )`，
   所以在累加器的每个 128 列块上做 R⁻¹ 与先 GEMM 再逆旋转等价。
2. **split-K 时逆旋转在归约之后做**（`reduce_rot_kernel`，fused_opt.cu:458-500），这是正确的，因为 R⁻¹ 是线性的，且归约先于 R⁻¹ 完成。
3. **精度契约**：epilogue 先把累加器舍入到 fp16 再旋转（fused_opt.cu:355-378 的 `zt` 暂存区），与未融合路径（GEMM 输出 fp16 后进入 `inverse_rotate_sm120`）一致，是上述 3.9e-4 误差的主要来源之一。
4. 要求：`out_features % 128 == 0`（与 `modeling.py:32` 的条件一致），`K` 为偶数（打包要求）。

### 2.4 未覆盖或需注意的事项

- **激活侧（K 方向）未覆盖。** 激活量化器的 dim 是 `in_features`（`modeling.py:23`），旋转沿 K 分块。此时 `y = R_K⁻¹(ẑ) · W`，而 `R_K⁻¹` 不能移到输出侧：`R_K⁻¹(ẑ) · W ≠ R_K⁻¹(ẑ · W)`。因此激活侧需要在 GEMM 之前完成 `forward rotate → quantize → inverse rotate`，cuda_op 中没有前向旋转和量化内核。`inverse_rotate_sm120` 可以作为输入侧逆旋转的前处理复用（沿 K 分块也是 128 列），但需要先把反量化后的激活物化为 fp16 `[M, K]`。
- **偏置未支持。** `SureQuantLinear.forward` 调用的是 `self.linear(x)`，会带上 `bias`；cuda_op 的接口没有偏置参数。LLaVA 的 CLIP 视觉塔线性层和投影器通常带偏置，应在加载的模型上确认（`linear.bias is not None`）。
- **拓扑与块大小被硬编码。** 内核要求 `theta.size(1) == 448`，即 g=128 的 butterfly 拓扑。`SureQuantConfig` 中的 `num_givens_layers`、`num_pairs_per_layer`、`givens_pairs_strategy` 在 `BlockGivensRotation` 路径中没有被使用（已搜索确认），θ 的形状只由 `build_butterfly_pairs(g)` 决定。
- **顺序只支持 `hadamard_givens`。** `SureQuantConfig.order` 还允许 `givens_hadamard`，内核对此不适用。
- **`persistence` 的 artifact 是否包含 θ 和 signs 未核实。** `_compress_int4_weights` 只写入 packed 码和 scale。若要脱离 Python 运行，需要确认 `save_quantized_model` 是否保存了 quantizer 的 `theta` 与 `signs`。

## 3. 应替换的 nn.Module 前向代码（问题 2b）

在 `run_grid_search` 算法不变的前提下，列出调用链与替换位置。

| # | 位置 | 当前行为 | 替换为 | 说明 |
|---|---|---|---|---|
| A | `model/sure_quant_linear.py:71-72`（`SureQuantLinear.forward`，weight-only 分支） | `return self.linear(x)`，权重已烘焙为 fp16 | `w4a16_gemm_rot_sm120(x, B_packed, scale, signs_N, theta_N)`（+ 偏置） | **本次网格配置的推理主路径**，与内核接口一一对应，无需激活侧算子 |
| B | `model/sure_quant_linear.py:40-57`（`quantize_weight`） | 把 `R⁻¹(Q(R·W))` 烘焙为 fp16 写回 `linear.weight` | 不再烘焙，改为产出 packed 码与 scale（或直接调用 `persistence._compress_int4_weights`） | 由 `calibration.py:79` 调用 |
| C | `llava_quant/llava_wa/persistence.py:52-93`（`_compress_int4_weights`） | 产出旋转域的 codes 与 scale | 格式已与内核对齐，可直接作为导出器 | 不需替换，属于上游 |
| D | `llava_quant/llava_wa/persistence.py:95-124`（`_restore_int4_weights`，第 117 行 `rotation.inverse`） | 解包 → 逆旋转 → fp16 权重 | 保留 packed 格式，运行时由内核消费 | 加载路径替换 |
| E | `model/sure_quant_linear.py:77-84`（激活分支） | `activation_quantizer(x2d)` → `self.linear(x_hat)` | 新算子：K 方向 forward rotate → quantize → inverse rotate（输出 fp16 `x_hat`），再接 A | 仅 `quantize_activation=True` 时需要，当前 cuda_op 缺失 |
| F | `model/sure_quantizer.py:168-186`（`SureQuantizer.forward`） | 旋转 → 量化 → 逆旋转（fp） | 与 E 合并为同一个激活前处理内核 | |
| G | `model/wrappers.py:39-46`（`CompositeBlockRotation.inverse`） | 逆旋转（G⁻¹，H⁻¹） | `inverse_rotate_sm120` 或 `gemm_rot` epilogue（已验证等价） | 对应关系见第 2 节 |
| H | `ops/givens.py:285`、`ops/hadamard.py:166-183` | 逐对 Givens 与 FWHT 的 torch 实现 | `rotate128_inverse`（fused_opt.cu:135-150，ops_opt.cu 中为同名函数） | 对应关系 |

不替换：`calibration.py:42-80` 与 `train/calibrate_rotations.py` 的校准训练路径。它们依赖 autograd，而 cuda_op 只有前向。

## 4. 本文件的局限

- 数值验证使用随机 θ 与随机码，不是真实 checkpoint 的权重；它检验的是内核与 Python 公式的一致性，不检验量化后的模型质量。
- 未运行 `test_w4a16_sm120_ops.py` 回归，也未在 LLaVA 真实层上做端到端比对。
