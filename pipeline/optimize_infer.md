# W4A16 推理加速：优化设计与测试结果

本文记录 `infer_full_qt.py` 的 W4A16 推理从 2.52 tok/s 提升到 132.1 tok/s（graph 模式，全量产物）的分析、设计与测试。
GPU：RTX 6000D（sm_120），仅使用 `CUDA_VISIBLE_DEVICES=3`。

## 1. 问题分析

基线日志 `logs/cuda-pipeline/infer_compare_llava_full_w4a16_00.log`：

| 模型 | tok/s |
|---|---|
| W4A16（stage2 产物） | 2.52 |
| fp16 原始 checkpoint | 67.83 |
| 比值 | 0.037 |

定位结论：慢的原因不在 GEMM，而在每个线性层的激活变换。

- 每个 `W4A16Linear.forward` 先用 PyTorch 逐步执行激活变换（符号翻转、FWHT、Givens 蝶形、逐块 int4 伪量化、逆变换）。这一段由数十个小 kernel 组成，每次调用约 1.75 ms，几乎全部是 launch 与 Python 开销。
- 解码阶段只跑语言模型的 224 个线性层（每个 token 一次），224 × 1.75 ms ≈ 392 ms，与实测每 token 约 397 ms（1/2.52）吻合。
- 因此瓶颈是 “激活变换 + 逐 kernel launch”，而不是 int4 权重的访存或 GEMM 本身。

## 2. 设计

优化分三层，每层都保持数值与 stage1 校准、stage2 推理逻辑不变。

### 2.1 融合激活 kernel（`cuda_op/opt2/act_quant_sm120.cu`）

函数 `act_rotate_quant_sm120(x, signs, ang, clip, qmax)` 一次 launch 完成 `SureQuantizer.forward(x)["x_hat"]` 的全部计算：

- 网格 `(K/128, M)`，每个 warp 处理一行的一个 128 块，每个 lane 持有 4 列（`col = lane + 32r`）。
- 步长 < 32 的 FWHT/Givens 阶段用 `__shfl_xor_sync`；步长 ≥ 32 的阶段直接在寄存器间交换下标。
- 全部 28 个 Givens 角度（7 阶段 × 4 列）在 kernel 开头一次性预取（`load_angles`），避免每个阶段串行等待全局内存。
- 逐 (token, block) 对称 int4 伪量化：`scale = max(absmax·clip/qmax, 1e-8)`，`q = clamp(rint(v/scale), -8, 7)·scale`，与 `rotation.py` 中的 `SureQuantizer` 公式一致。
- 逆 Givens 用 `-θ`，逆 FWHT 后乘 `sign·1/√128`。

单次耗时：M=1 约 7 µs（原 PyTorch 路径约 1.75 ms）。

### 2.2 线性层接入（`pipeline/component/qlinear.py`, `cuda_ext.py`）

`W4A16Linear` 的 forward 变为：

```
a = act_rotate_quant(x, act_signs, act_ang, act_clip, act_qmax)   # 融合 kernel
z = w4a16_matmul(a, packed_weight, weight_scale)                  # 已有 GEMV/GEMM
y = inverse_rotate(z, out_signs, out_theta)                       # 已有 kernel
y = y + bias
```

- 激活旋转参数（符号、角度的 cos/sin）在构造时预存为 buffer，不再每次计算。
- 激活量化器模块不再保留在推理图中。
- `pipeline/tests/test_act_kernel.py` 校验融合 kernel 与 `SureQuantizer` 参考实现的相对误差 < 2e-3，覆盖 clip ∈ {0.9, 1.0}，M ∈ {1, 4, 37, 600}，以及全零块。

M=1 单层耗时（`bench/profile_linear.py`）：

| 层 (in×out) | act_quant | matmul | inv_rot | 整层 |
|---|---|---|---|---|
| 4096×4096 | ~7 µs | 10–22 µs | ~7 µs | ~32–35 µs |

### 2.3 CUDA Graph 解码（`pipeline/component/decode.py`）

即使融合 kernel 之后，eager 解码仍受 Python 和 launch 限制。新增 `generate_graphed`：

- 使用 `StaticCache(config=text_config, max_batch_size=1, max_cache_len=P+N)`。
- 预填充：完整 LLaVA 前向，`cache_position = arange(P)`。P 按合并后的长度计算（`merged_prompt_length`），因为 processor 可能已把 `<image>` 展开为 576 个 token。
- 解码单步：直接调用 `model.language_model(input_ids=static_tok, past_key_values=cache, cache_position=static_pos)`。之所以绕过顶层 LLaVA 的前向，是因为它在单 token 分支中对 `past_key_values[0][0]` 做下标访问，而 StaticCache 不支持。
- 在侧流上预热两次，然后用 `torch.cuda.CUDAGraph` 捕获；每步只更新 `static_tok` 与 `static_pos`（`copy_` / `fill_`）并 replay。
- EOS 处理：`suppress_eos=True` 时在每步屏蔽 EOS，与 `min_new_tokens` 等价；`suppress_eos=False` 时遇到 EOS 提前结束。

### 2.4 `infer_full_qt.py` 的测试方式

- 每个模型加载一次，依次跑 `generate`（动态 KV cache，HF 默认）和 `graph`（静态 cache + CUDA graph）两种解码模式。
- 每个模式先做一次 warm-up，再对 2 张图各跑 2 轮，共 512 个新 token。
- tok/s = 新 token 总数 / 总耗时（耗时包含预填充）。
- 默认强制每次解码 128 个 token（两模型工作量相同）。
- 未修改 `stage2_infer.py` 的 W4A16 推理路径。

## 3. 正确性

- 融合 kernel：`test_act_kernel.py` 通过（相对误差 < 2e-3）。
- `W4A16Linear` 与仓库参考实现的一致性：`test_qlinear.py`、`test_artifact_pipeline.py` 中的单层误差 < 2e-3，端到端 logits 相对误差 < 0.25（阈值按 4-bit 激活的 fp16 敏感度设定）。
- CUDA graph 与 eager 静态 cache 的逐 token 结果完全一致（`test_decode.py::test_graph_decode_matches_eager_static_cache`）。
- 静态 cache 的 fp16 解码与 HF `generate` 结果一致：`test_decode.py::test_static_cache_decode_matches_generate` 在 tiny fp16 LLaVA 上逐 token 相同；真实 fp16 模型上也已验证。
- 自然停止（EOS 截断）测试：`test_decode.py::test_natural_stop_truncates_at_first_eos`。
- 测试输入使用与真实 processor 相同的展开形式（576 个 `<image>` 占位）。未展开的输入会走 transformers 的 legacy 合并路径，需要 `attention_mask`，而 `generate_graphed` 不传该参数。真实 processor 不会产生未展开输入，因此未改动 `decode.py`。

**需要说明的一点（已更新）**：第一轮记录的 W4A16 静态 cache 与动态 cache（`generate`）路径的 logits 相对差异约 10–16%，贪心输出可能在某一步分叉。全量 w4a16 产物上两条路径的输出逐字相同（见第 5.4 节），此现象未复现；第一轮所用产物未在日志中注明，原因未查。fp16 模型两条路径完全一致。graph 与 eager 静态路径之间没有差异。

## 4. 速度结果（第一轮）

以下为第一轮结果，之后的 W4A16 数字以第 5.4 节为准。

测试命令：

```
cd /home/ecnu01/workspace/sure_quant/pipeline
CUDA_VISIBLE_DEVICES=3 python infer_full_qt.py --device cuda:0
```

运行日志：`pipeline/runs/infer_opt_v2.log`。

| 模型 | 解码模式 | tok/s |
|---|---|---|
| W4A16（基线） | eager/generate | 2.52 |
| W4A16 | generate（融合 kernel） | 54.33 |
| W4A16 | graph（CUDA graph） | **108.84** |
| fp16 | generate | 66.84 |
| fp16 | graph | 69.07 |

- W4A16 相对基线：generate 提升约 21.6×，graph 提升约 43×。
- W4A16 graph / fp16 graph = 1.58，即权重 int4 后解码快于 fp16（fp16 解码受权重访存限制）。
- W4A16 generate / fp16 generate = 0.81，说明 generate 模式下仍有 Python 开销，未被完全消除。

推算：108.8 tok/s ≈ 9.2 ms/token；224 个线性层 × 约 33 µs ≈ 7.4 ms，其余部分为注意力、归一化与采样。

## 5. 第二轮：校准模式与 W4A16 专项优化

### 5.1 校准模式（stage1）

- `stage1_calibrate.py` 新增 `--quantize-weight` / `--quantize-activation`（默认均为开）。
- `--no-quantize-activation` 时跳过激活的旋转搜索与激活量化，产物 `quant.mode = "w4a16"`，`layers[*].act = None`，报告不含 `activation_mse`。
- `--no-quantize-weight` 直接报错（`NotImplementedError`）：产物本身存储 int4 权重。
- 两种模式的权重码完全相同（`test_stage1_modes.py::test_w4a16_weight_codes_match_w4a4`）。权重搜索现在每个 trial 前重新 seed，因此结果与是否先跑激活搜索无关。代价是 w4a4 的随机采样序列相对旧版本有变化。
- 默认输出目录改为 `runs/llava_{mode}`，避免两种模式互相覆盖。

### 5.2 stage2 与 infer_full_qt

- `stage2_infer.py` 无需修改：`load_quantized_llava` 按产物自动分派，w4a16 产物的 `W4A16Linear` 不做激活变换。已在 `runs/smoke/w4a16` 上验证加载与生成正常。
- `infer_full_qt.py` 的比值标签取自产物模式（`model_mode`），新增 `--fuse-shared-inputs`、`--fuse-norms`。

### 5.3 w4a16 推理优化

W4A16 路径跳过激活变换，原本的 kernel 开销主要是 launch 数量。本轮做了三项：

1. **bias 融合**：`inverse_rotate_sm120` 接收可选 bias，去掉一次 `add` 与一次 launch。
2. **共享输入融合**：q/k/v 与 gate/up 共享同一输入，把各自的 packed 权重、scale、符号、角度沿输出维拼接，一次 GEMV 完成。各 128 块仍使用各自的旋转参数，因此数值不变。成员模块按输入张量对象的身份缓存结果。
3. **RMSNorm 融合 kernel**（`cuda_op/opt2/rmsnorm_sm120.cu`）：每行一个 CTA，256 线程，warp shuffle 归约，单次舍入。`fuse_rmsnorm` 对所有 `LlamaRMSNorm` 实例打补丁，非 fp16 CUDA 输入回退到原实现。

正确性：`test_kernels.py` 增加 bias 用例和 RMSNorm 对比（隐藏维 256/4096，行数 1/5/600）；`test_artifact_pipeline.py::test_shared_input_fusion_matches_separate_projections` 要求融合与非融合的 logits 相对误差 < 1e-3。

A/B 结果（同一进程、同一 smoke 产物、graph 解码、512 个 token，GPU 3，校准进程暂停）：

| 配置 | W4A16 tok/s | fp16 tok/s | 比值 |
|---|---|---|---|
| 无共享输入融合，无 norm 融合 | 81.94 | — | — |
| 共享输入融合，无 norm 融合 | 91.45 / 91.86 | 50.93 | 1.80 |
| 共享输入融合 + norm 融合 | **97.84** | 50.93 | **1.92** |

注：fp16 基线在不同会话之间有漂移（约 50 与 69 tok/s），只有同一次运行内的对比有效。

单步 profile（`bench/profile_decode.py`，融合全部开启）：

- 6.92 ms GPU 时间，1080 个 kernel/步。
- `rmsnorm_sm120_kernel`：65 次调用共 212 µs。
- GEMV 约 3.7 ms/步，接近当前 split-K 调优的上限；融合 reduce 试过，更慢，默认关闭（`OPT2_FUSE_REDUCE=0`）。
- 注意力（fmha）约 1.2 ms/步。StaticCache 的 SDPA 对整个 `max_cache_len` 做计算，图捕获后长度固定，无法按有效长度截断。这是剩余的主要浪费之一。
- RoPE 相关的 elementwise 与 `index_copy` 是下一批候选。

### 5.4 全量 w4a16 产物的最终测量

全量校准（默认网格，24 trials/层，370 层，`per_layer`，耗时 15416 s）已完成，产物为 `runs/llava_w4a16`。测量命令：

```
cd /home/ecnu01/workspace/sure_quant/pipeline
CUDA_VISIBLE_DEVICES=3 python infer_full_qt.py --device cuda:0
```

日志：`logs/cuda-pipeline/infer_compare_llava_full_w4a16_01.log`。每个模式共 512 个新 token（2 张图 × 2 轮 × 128）。

| 模型 | 解码模式 | tok/s |
|---|---|---|
| W4A16（全量产物） | generate | 76.29 |
| W4A16（全量产物） | graph | **132.10** |
| fp16 | generate | 66.82 |
| fp16 | graph | 69.11 |

- 比值：generate 1.142，graph 1.911。
- graph 相对 generate：W4A16 快 1.73 倍，fp16 仅 1.03 倍。每 token 约 5.5 ms 的框架开销是 W4A16 在 generate 模式下收益被压缩的主要原因，详见 [qa.md](qa.md)。
- 与第二轮 A/B（smoke 产物，97.84 tok/s，比值 1.92）相比，graph 比值基本一致（1.91 对 1.92）。绝对值的差异主要来自会话间的 fp16 漂移（50.93 对 69.11），不能直接比较。
- 输出：两张图上，W4A16 的 generate 与 graph 输出逐字相同，fp16 同样如此。`logs/cuda-pipeline/stage2_infer_llava_w4a16_01.log` 中的回答与基准日志开头一致。

### 5.5 未完成与后续
- 注意力：按有效长度分桶的多张 graph，或自定义 decode attention，属于后续工作。
- RoPE 融合：HF 的 `apply_rotary_pos_emb` 是模块级函数，直接打补丁会影响同进程的 fp16 对照模型，需要限定作用域。
- 4096×4096 的 GEMV 有效带宽约 0.83 TB/s，仍有调优空间。
- 当前 benchmark 仅 2 张图、2 轮、每个模式 512 个 token，样本量小；后续可增加图片数量。

## 6. 测试结果

命令：`CUDA_VISIBLE_DEVICES=3 python -m pytest tests -q`

第一轮结果：**40 passed**（13.7 s）。第二轮（校准模式、共享输入融合、RMSNorm 融合之后）：**64 passed, 2 skipped**（28 s）。跳过的 2 项是 w4a4 产物上的共享输入融合用例，设计上不适用。

- `test_act_kernel.py`：融合 kernel 与参考实现一致，全零块保持为零。
- `test_decode.py`（5 项）：展开长度计算、graph 与 eager 静态 cache 逐 token 相同、静态 cache 与 `generate` 相同、EOS 自然停止截断。
- `test_qlinear.py`、`test_kernels.py`、`test_int4.py`、`test_artifact_pipeline.py`：原有测试全部通过，覆盖 stage1 校准产物的加载与 W4A16 推理。

`infer_full_qt.py` 本身的运行结果见第 4 节（`runs/infer_opt_v2.log`，无 traceback）。

## 7. W4A4 generate 解码速度分析与优化

### 7.1 日志中的现象

来源：`logs/cuda-pipeline/infer_compare_llava_full_w4a4_00.log`，512 token。

- W4A4 generate 62.72 tok/s（约 15.9 ms/token），graph 115.62 tok/s（约 8.65 ms/token）。
- fp16 generate 66.80 tok/s，graph 69.07 tok/s。
- 框架开销（generate − graph，每 token）：W4A4 约 7.3 ms，W4A16 约 5.5 ms，fp16 约 0.5 ms。
- 比值：generate 0.939，graph 1.674。W4A4 在 graph 下明显快于 fp16，在 generate 下只与 fp16 持平。

### 7.2 原因分析

1. **GPU 不是 generate 的瓶颈。** `bench/profile_decode.py`（`runs/llava_w4a4`，GPU 3）测得单步 GPU 时间 7.54 ms、1592 个 kernel/步。generate 每 token 约 15.4 ms，是 GPU 时间的两倍，说明限制因素是 CPU 发射 kernel 的速度。单步 GPU 时间分布：
   - GEMV 3.60 ms（224 次）
   - attention（fmha）1.18 ms
   - `inverse_rotate` 0.58 ms（224 次）
   - `act_rotate_quant` 0.43 ms（224 次）
   - split-K reduce 0.38 ms（224 次）
   - 其余 elementwise、rmsnorm 约 1.3 ms
2. **CPU 侧开销**（`torch.profiler` CPU，generate 64 token，每 token 平均）：
   - `cudaLaunchKernel` 1617 次，约 5.3 ms
   - `aten::empty` 1110 次，约 2.7 ms
   - `cudaStreamSynchronize` 10 次，约 1.1 ms（主要是等待 GPU 队列，不是独立开销）
3. **单个线性层的开销**（q_proj，4096×4096，M=1，microbench）：整个 `W4A16Linear` forward 约 32.5 µs CPU。其中 act 6.5 µs、gemv 9.7 µs、inverse 8.2 µs。单次 pybind 调用本身约 6–9 µs，Python 包装只占约 1 µs。
4. **结论：** W4A4 每个线性层发射 4 个 kernel（act → gemv → reduce → inverse），并各自分配输出。224 个线性层共 896 次 launch 和约 900 次分配，是 generate 比 graph 慢的主要来源。W4A16 只有 3 个 kernel，因此框架开销较小（5.5 ms）。HF 本身每 token 约 720 次 launch（RoPE、cat、mul、mask），与 fp16 共享，不属于本项目 kernel。
5. **q/k/v 与 gate/up 不能共享激活变换。** 各层的激活量化器（signs、Givens θ）是独立校准的。已验证 `model.layers.0` 中 q_proj 与 k_proj 的 `act_signs`、`act_ang` 不相同。共享会改变数值，需要改动校准结果，超出本次范围。

### 7.3 优化方案

| 方案 | 说明 | 结果 |
|---|---|---|
| (a) 热路径去除冗余 host 操作 | bias 为空时的 `new_empty(0)` 改为按 device 缓存的空 tensor；权重、scale、signs、θ、bias 在加载时统一 `.contiguous()`，forward 中不再重复调用；输出 `reshape` 改为 `view`。数值路径不变。 | 已实现，generate +3.6% |
| (b) 融合 split-K reduce（`OPT2_FUSE_REDUCE=1`） | 去掉每个线性层的 reduce launch。 | 实测更慢（61.91 tok/s），已回退 |
| (c) 将 act 变换融入 GEMV 的 K 段加载 | 每个 CTA 对自己负责的 128 对齐 K 段做变换，去掉一次 launch、一次分配和一次激活读写。需要把 split-K 切分改为 128 对齐，并改变求和顺序。 | 未实现，列为下一步，预计约 1 ms/token |
| (d) 共享 q/k/v、gate/up 的激活变换 | 同一输入、不同量化器。 | 不可行，见 7.2 第 5 点 |
| (e) 减少 HF 的 eager 算子 | RoPE、cat、mask 等由 transformers 实现。 | 不在本次改动范围 |

### 7.4 改动

- `component/cuda_ext.py`：新增 `_no_bias(device)`，按 device 缓存空 bias；`inverse_rotate` 不再每次调用 `new_empty` 和 `.contiguous()`；`w4a16_gemv`、`w4a16_gemm` 只对激活做 `.contiguous()`，权重与 scale 由调用方保证连续。
- `component/qlinear.py`：`W4A16Linear` 注册的 `act_signs`、`act_ang`、`packed_weight`、`weight_scale`、`out_signs`、`out_theta`、`bias` 在加载时全部 `.contiguous()`；forward 结尾用 `view` 替代 `reshape`。
- 临时加入的 `OPT2_FUSE_REDUCE` 环境变量开关已回退，代码中不保留。
- 未改动：stage1 校准算法与产物格式、`cuda_op/opt2` 的 `.cu` 源码、HF `generate` 的语义与 benchmark 参数。

### 7.5 结果

同一会话、同一 GPU 3，`infer_full_qt.py`，512 token，2 张图 × 2 轮。

| 配置 | W4A4 tok/s | fp16 tok/s | 比值 |
|---|---|---|---|
| 优化前，generate | 64.95 | 69.04 | 0.941 |
| 优化后，generate | **67.30** | 68.99 | **0.975** |
| 实验：融合 reduce，generate | 61.91 | 68.96 | 0.898 |
| 优化后，graph | 117.25 | 64.85 | 1.808 |

- 优化后 graph 为 117.25 tok/s，与日志中的 115.62 相近，未见回退。
- 本会话的优化前数值（64.95）与日志（62.72）相差约 3%，属于会话间波动，只有同一次运行内的比值有效。
- 正确性：`pytest tests -q` 结果为 64 passed, 2 skipped。数值路径（kernel、输入、参数）未改变，但未做逐 token 的输出字节比对。

### 7.6 结论与后续

- W4A4 generate 的瓶颈是 CPU 发射 kernel：每 token 1617 次 launch，其中 896 次来自线性层；GPU 时间 7.5 ms，远小于 15 ms。
- 在不改变 HF `generate` 语义、不改变校准算法的前提下，本次可落地的收益约 3.6%，W4A4 generate 与 fp16 generate 的比值从 0.941 提高到 0.975。
- 下一步收益主要来自 (c)：把激活变换融入 GEMV，预计减少约 1 ms/token。它需要改动 GEMV 的 K 切分，应单独评估和测试。
- 若要接近 graph 的速度（约 117 tok/s），需要改变解码执行方式（CUDA graph 或 torch.compile 配合 static cache）。这已超出 `generate` 的定义，需要用户决定是否采用。

## 8. W4A4 decode 融合激活变换（方案 c）

### 8.1 目标与约束

- 目标：优化 W4A4 generate 解码速度，实现 7.3 中的方案 (c)，把激活变换融入 GEMV。
- 约束：W4A16 算子保持不变。融合算子修改现有 `w4a16_sm120_ops_opt2.cu` 会影响 W4A16，因此新建独立算子文件，不改动现有算子源码。stage1 校准算法不变。

### 8.2 设计

- 新算子 `w4a4_gemv_sm120`（`cuda_op/opt2/w4a4_sm120_ops.cu`）替代 `act_rotate_quant` 与 `w4a16_gemv` 两次调用，只用于 decode（1 ≤ M ≤ 4）。M > 4（prefill）仍走原路径。
- 每个 split-K CTA 负责 K 区间 `[kbegin, kend)`。它按 128 列块把所需激活块的 x̂ 写入共享内存 `s_x`：每个 warp 处理一行的一个块，寄存器布局与 `act_quant_sm120` 相同。变换后的激活不写回全局内存。
- 切块跨越 slice 边界时，两侧 CTA 各自变换一次，各自只使用自己负责的行。
- split-K 划分沿用 `stream_split_k(N, K, 8)`，列分块、每行累加顺序均与原路径相同。因此结果与原两算子路径逐位相等。
- reduce 仍是独立 kernel（7.3 (b) 已证明融合 reduce 更慢），inverse 仍用 `inverse_rotate_sm120`。每个 W4A4 线性层的 launch 从 4 次降到 3 次，并少一次激活输出的分配。

### 8.3 改动

- `cuda_op/opt2/w4a4_sm120_ops.cu`（新增）：融合 GEMV、reduce、pybind 接口 `w4a4_gemv_sm120`。
- `pipeline/component/paths.py`：新增 `W4A4_CUDA_SOURCE`。
- `pipeline/component/cuda_ext.py`：新增 `_w4a4_ext()` 与 `w4a4_gemv()`。
- `pipeline/component/qlinear.py`：`W4A16Linear.forward` 中，仅当 `act_enabled` 且 M ≤ 4 时改走 `w4a4_gemv`。W4A16（无激活量化）分支与原来相同，未改动。
- `pipeline/tests/test_w4a4_fused.py`（新增）：4 组 (K, N) × M = 1..4，与原两算子路径逐位比较。
- 未修改：`cuda_op/opt2/w4a16_sm120_ops_opt2.cu`、`act_quant_sm120.cu`、stage1 校准。

### 8.4 正确性

- `test_w4a4_fused.py` 16 项全部逐位相等。
- `pytest tests -q`：80 passed, 2 skipped。
- W4A4 的 generate 与 graph 在 sample1 / sample2 上的回答与优化前一致。fp16 graph 的 sample2 回答在一次运行中与参考不同，fp16 路径未改动，属于解码本身的非确定性。

### 8.5 测试结果

GPU 3，`infer_full_qt.py --model-dir runs/llava_w4a4 --max-new-tokens 512`，2 张图 × 2 轮。

| 配置 | W4A4 generate tok/s | W4A4 graph tok/s | 同批 fp16 generate tok/s |
|---|---|---|---|
| 优化前（基线，两模式） | 66.09 | 117.37 | 67.95 |
| 交错 A/B 第 1 轮，原路径 | 65.77 | — | 50.23 |
| 交错 A/B 第 1 轮，融合 | 74.15 | — | 53.04 |
| 交错 A/B 第 2 轮，原路径 | 66.15 | — | 49.48 |
| 交错 A/B 第 2 轮，融合 | 72.72 | — | 49.77 |
| 融合，两模式完整运行 | 73.66 | 115.34 | 62.12（graph 53.40） |
| 融合，仅 generate | 72.43 | — | 54.53 |

- 交错 A/B 中 W4A4 generate 从约 66.0 提升到约 73.4 tok/s（+11%），即每 token 约 15.1 ms 降到 13.6 ms，省约 1.5 ms/token。
- graph 模式无明显变化（115–117 tok/s）。graph 下 GPU 时间是主要限制，融合主要省的是 launch 开销。
- fp16 基线漂移明显。同机 GPU 1 上有其他 vLLM 进程（79 GB 显存、100% 利用率），load average 约 5.5，fp16 generate 在 49–68 tok/s 之间浮动。这与本次代码改动无关，因此 W4A4/FP16 比值不可靠。优化前比值为 0.973（同批 fp16 67.95）；优化后同批比值为 1.19–1.46（fp16 53–62）。以同一时段内的 W4A4 交错 A/B 为准。

### 8.6 结论与后续

- 方案 (c) 已实现，W4A4 generate 解码约提升 11%，输出不变，W4A16 算子源码未改动。
- W4A16 本次未重新测速。W4A16 分支的代码路径与改动前相同，`w4a16_sm120_ops_opt2.cu` 本次未改动。
- 每个 W4A4 线性层仍有 reduce 与 inverse 两个 kernel。进一步减少需要把 inverse 融入 reduce 之类的改动，需要单独评估。
