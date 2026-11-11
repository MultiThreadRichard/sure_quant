# w4a4_v2 算子设计与 v1 对比

日期：2026-11-03。范围：布局 `k128_int4_v2` 的产物 `pipeline/runs/llava_w4a4_v2_asym_02`（非对称权重，共享旋转），以及对比对象 v1 产物 `pipeline/runs/llava_w4a4_v1`。

数值结论只引用实测结果，每项标注来源。未测量的项明确标注。

---

## 0. 摘要

- v2 用整数内核替代 v1 的伪量化路径：激活保留 int8 码和块 scale，权重为 int4 码加 fp16 块 scale，GEMM 使用 s8 MMA，输出不再逆旋转。
- 旋转改为共享：激活与权重使用同一组 Hadamard 符号与 Givens 角（`T_w = T_a`）。v1 的权重沿 N 旋转，输出端再做逆旋转。
- decode 路径：v2 对 eager 与 CUDA graph 都有收益。同一天、同一脚本的端到端测量中，graph 模式 decode 速度从 112.9 tok/s 提升到 137.9 tok/s（+22%）。
- 显存：权重分配量下降约 2%，device-wide 峰值反而高约 50 MiB（见第 6 节）。

---

## 1. 产物格式

每个线性层在 `llava_*/` 的 artifact 中保存的张量如下。

**v2（`k128_int4_v2`，`component/w4a4_calibrate.py` 的 `export_layer`）**

| 张量 | 形状 | dtype | 说明 |
|---|---|---|---|
| `packed_weight` | `[N, K/2]` | uint8 | 偏移二进制 nibble，存 `q+8`（取值 0–15），低 nibble 为偶数列 |
| `weight_scale` | `[N, K/128]` | fp16 | 权重块 scale，块沿 K 划分 |
| `weight_zero` | `[N, K/128]` | int8 | 仅非对称（`weight_quant=asym`）存在，存 `zu+QMIN` |
| `act_signs` | `[K/128, 128]` | fp32 | Hadamard 符号，激活与权重共用 |
| `act_ang` | `[K/128, 448]` | fp32 | Givens 角，由 `theta_to_ang` 转换后供内核读取 |
| `act_clip` | 标量 | float | 激活 clip |
| `weight_clip` | 标量 | float | 记录用，权重 scale 中已包含 |

header 中 `quant.layout = "k128_int4_v2"`，加载器据此选择 v2 路径。

**v1（`llava_w4a4_v1`，`component/calibrate.py` 的 `_export_layer` 与 `component/rotation.py` 的 `weight_int4_codes`）**

| 张量 | 形状 | dtype | 说明 |
|---|---|---|---|
| `packed_weight` | `[K, N/2]` | uint8 | 有符号 int4 码（`pack_signed_int4`），沿 K 排列 |
| `weight_scale` | `[K, N/128]` | fp32 | 沿 N 每 128 个输出通道一个 scale，scale 随 K 变化 |
| `act_signs` / `act_ang` | 激活块参数 | fp32 | 激活沿 K 的旋转 |
| `out_signs` / `out_theta` | 输出块参数 | fp32 | 输出端沿 N 的逆旋转（`kernel_rotation_params`） |

两者的核心区别：v1 的 `weight_scale` 沿 K 变化，无法在整数 K 归约中提取为常数，这是 v2 重新设计布局的原因（`optimize-w4a4-pipe.md` 第 3.1 节）。

---

## 2. 量化格式

**激活（运行时，动态）** — `component/w4a4_int_ref.py` 的 `quantize_activation`，内核 `act_quant_int4_sm120`。

1. 对每行 `x` 做 `z = G(H(x))`（每 128 列一块，见第 3 节）。
2. 每 (row, 128-K 块)：`scale = max(amax · clip / 7, 1e-8)`（fp32），`q = clamp(round(z / scale), -8, 7)`（int8 容器）。
3. 每 32 列窗口求和得到 `WS`（int16），用于非对称修正（见 4.3 与第 8 节）。

输出：`Q int8 [M, K]`、`S fp32 [M, K/128]`、`WS int16 [M, K/32]`（`component/w4a4_int_ops.py` 文档字符串）。

**权重（离线）** — `component/w4a4_int_ref.py` 的 `quantize_weight` / `quantize_weight_asym`。

- 对称：`scale = clamp_min(amax · clip / 7, 1e-4)` 并转为 fp16，`q = clamp(round(z / scale), -8, 7)`。
- 非对称：块内范围（含 0）映射到 16 级，零点 `zu` 按块保存为 int8（`weight_zero`）。内核中修正项为 `dot − (8 + zw) · wsum`。

**整数内积。** 对每个 (m, n)：

```
Y[m,n] = Σ_kb  Sa[m,kb] · Sw[n,kb] · (Σ_{k∈kb} Qa[m,k] · Qw[n,k])
```

非对称时，每块的 `Σ Qa` 乘以 `(8 + zw[n,kb])` 后从 dot 中减去。GEMM 由 `WS` 的 4 个窗口求和得到，GEMV 在寄存器中用 dp4a 现算。该修正在内核内完成，不需要额外的 kernel。

**v1 的对应格式。** 激活在 `act_rotate_quant_sm120` 中做伪量化，输出 fp16 且已回到原域，不保留整数码（`cuda_op/opt2/act_quant_sm120.cu`）。权重码沿 N 分块，scale 为 fp32 `[K, N/128]`。

---

## 3. 旋转

- 变换为 `G(H(x))`：Hadamard（符号 `signs[128]`，FWHT）后接 Givens 旋转（每块 448 对，即 7 级 × 64 对）。
- v2 的 `act_quant` 与 v1 的 `act_rotate_quant` 均使用同一套 FWHT 与 Givens 的 warp shuffle 实现。
- **共享旋转（当前采用）。** 校准只拟合一组旋转 `(signs, theta)`，权重直接用激活的参数量化：`_quantize_weight(w, fit.signs, fit.theta, ...)`（`component/w4a4_calibrate.py` 第 265 行附近）。权重沿 K 做 `G(H(w))`，因此激活与权重位于同一旋转域，`x · Wᵀ` 的失配项为零，无需输出端逆旋转。
- 旋转拟合的目标为输出感知（层输出相对 MSE，STE 伪量化，Adam 训练 Givens 角），详见 `optimize-w4a4-pipe.md` 的 “w4a4_v2 优化实践”。
- 独立旋转对照（`T_w` 单独搜索，`optimize-w4a4-pipe.md` 第 10.2 节）的误差对比结果尚未记录，因此无法量化共享旋转的代价。

**v1 的旋转轴。** 激活沿 K，权重沿 N（`weight.T` 经 `blockify`，块在最后一维，即 N，见 `ops/block_ops.py`），输出在 N 上做逆旋转。两者不在同一域，因此 v1 无法在旋转域内做整数乘加。

---

## 4. 内核

源文件：`cuda_op/opt2/w4a4_int_sm120.cu`（v2，581 行）。

### 4.1 `act_quant_int4_sm120`

- 输入 fp16 `[M, K]`，输出 `Q`、`S`、`WS`。
- 每个 warp 处理一个 (row, 128 块)，FWHT 与 Givens 使用 shuffle，不经过全局内存。
- 以 `int8` 形式保存码，供后续 dp4a 与 s8 MMA 直接读取。

### 4.2 `w4a4_gemv_stream_sm120`（decode，M ≤ 8）

- 每个 warp 负责一个输出行的完整 K 归约，不需要 split-K 的 reduce 步骤。
- 使用 dp4a，按 32 列窗口累加。窗口和用 dp4a 与 0x01010101 在寄存器中现算，不读取 `WS`（代码注释说明读取预计算的和更慢）。
- 激活在 shared memory 中分段复用（staging）。去掉 staging 的实验使 M=4、M=8 退化为 0.59x，已回退。
- 权重按流式读取：`packed_weight` 仅读一次。

### 4.3 `w4a4_gemm_tc_sm120`（prefill 与 M > 8）

- 使用 `mma.sync.m16n8k32.s8`。权重 nibble 解包为 int8 偏移码（`q + 8`，取值 0–15）后送入 MMA，偏移由反量化步骤中的 `8 + zw` 修正。
- CTA 块为 64×64，两级 shared memory 流水。
- 选择 s8 而非 s4：微基准中 s4 m16n8k64 为 198.1 TOPS，s8 为 292.5 TOPS，f16 为 144.5 TOPS（`optimize-w4a4-pipe.md` 第 10.1 节）。

### 4.4 Python 分发

- `component/w4a4_int_ops.py`：`GEMV_MAX_ROWS = 8`，`w4a4_matmul` 在 M ≤ 8 时调用 GEMV，否则调用 GEMM。
- `component/w4a4_int_linear.py` 的 `W4A4IntLinear.forward`：`act_quant_int4` → `w4a4_matmul` → 加 bias。每个线性层两个 kernel，没有输出逆旋转。
- `component/w4a4_int_inference.py`：`load_w4a4_int_llava`，不做 shared-input 融合（q/k/v、gate/up 各自调用），norm 融合可选。

### 4.5 decode 路径

- `component/decode.py` 的 `generate_graphed`：静态 KV cache（`StaticCache`），每个单 token 步骤回放一张 CUDA graph。prefill 使用 `num_logits_to_keep=1`。
- `stage2_w4a4_v2_infer.py` 默认 `--decode graph`，`--decode generate` 为 HF 动态 cache 路径。

---

## 5. v1 与 v2 对比

| 项目 | v1（`llava_w4a4_v1`） | v2（`llava_w4a4_v2_asym_02`） |
|---|---|---|
| 激活量化 | `act_rotate_quant_sm120`：fp16 伪量化，输出回原域 | `act_quant_int4_sm120`：int8 码 + fp32 块 scale + int16 窗口和 |
| 激活 scale | 不存储，由内核内重算 | 每 (row, 128 块) 一个 fp32，存入 `S` |
| 权重旋转轴 | N（输出通道） | K（与激活共享） |
| 权重码 | 有符号 int4，`[K, N/2]` | 偏移 nibble，`[N, K/2]` |
| 权重 scale | fp32，`[K, N/128]`，随 K 变化 | fp16，`[N, K/128]`，K 方向每块常数 |
| 零点 | 无 | 可选，int8 `[N, K/128]` |
| 输出逆旋转 | 有（`inverse_rotate`，沿 N） | 无 |
| decode GEMV（M ≤ 4） | `w4a4_gemv_sm120`：fp32 FMA，split-K，独立 reduce kernel，CTA 内重算激活变换 | `w4a4_gemv_stream_sm120`：dp4a，M ≤ 8，warp 完整归约，激活 staging |
| prefill（M > 4） | `w4a16_gemm`：fp16 MMA，权重已反量化 | `w4a4_gemm_tc_sm120`：s8 MMA，int4 码解包 |
| 每线性层 kernel 数（decode） | 4（act → gemv → reduce → inverse） | 2（act_quant → gemv） |
| 校准目标 | 每 trial 的张量级重建 MSE（`search_layer`） | 层输出相对 MSE，训练旋转，clip 在验证集上按层输出选择 |
| shared-input 融合 | 有（weight-only 与 v1 W4A4 的 q/k/v、gate/up） | 无 |

---

## 6. 优化效果（实测）

### 6.1 端到端推理

来源：`pipeline/runs/speed/infer_compare_llava_w4a4_v1.log` 与 `infer_compare_llava_w4a4_v2_asym_02.log`（2026-11-03，`infer_full_qt.py` 输出，每次运行 512 个 decode token）。

| 模型 | decode 模式 | tok/s | ms/token（墙钟） | 相对 v1 | 相对同次 fp16 |
|---|---|---|---|---|---|
| fp16 | generate | 67.26–67.63 | — | — | 1.00 |
| w4a4（v1） | generate | 67.95 | 14.7 | 1.00 | 1.01 |
| w4a4_v2（asym_02） | generate | 77.38 | 12.9 | 1.14x | 1.14 |
| fp16 | graph | 68.81–68.91 | — | — | 1.00 |
| w4a4（v1） | graph | 112.87 | 8.87 | 1.00 | 1.64 |
| w4a4_v2（asym_02） | graph | 137.89 | 7.25 | 1.22x | 2.00 |

- 两次运行的 fp16 结果相差约 0.5%，视为运行间噪声。
- v2 的 graph 模式比 generate 模式快约 1.78x，这一差距主要来自 CPU 启动开销（见下一条）。

### 6.2 decode 启动开销（v2，`pipeline/doc/optimize-w4a4-pipe.md` 第 11.6 节任务 4）

| 路径 | 墙钟 ms/token | CUDA ms/token | kernel 数/token | 峰值 MiB |
|---|---|---|---|---|
| eager（动态 cache） | 13.59 | 6.20 | 1181 | 4355.5 |
| graph（静态 cache + CUDA graph） | 7.13 | 6.75 | 1180 | 4441.7 |

- 图模式将墙钟时间降低 1.91x，GPU 时间基本不变，证明主要开销来自 CPU 启动。
- 图模式比 eager 的峰值高约 86 MiB，来自静态 KV cache 的预分配。
- token 与 eager 静态 cache 路径逐位一致；与动态 cache 的首次分歧出现在第 25 个 token，原因是静态 cache 的 fp16 注意力数值路径不同。
- 端到端表（6.1）与此表来自不同脚本，graph 时延分别为 7.25 与 7.13 ms/token，属正常差异。

### 6.3 GEMV 与 GEMM（仅 v2 测量）

v1 的 GEMV 与 GEMM 内核级耗时在本轮测量中**未测量**，因此以下数据都是 v2 自身的结果，无法直接与 v1 比较。

**GEMV**（中位数 µs，cold 带宽上限：qkvo 528 GB/s，gate_up/down 709.5 GB/s；`pipeline/runs/dev/w4a4_v2/probe/w4a4_gemv_graph_20261102_123459.json`，asym 见 `..._123503.json`）：

| 形状 | M | sym | asym |
|---|---|---|---|
| qkvo 4096×4096 | 1 | 20.5（80.0%） | 22.5（73.8%） |
| gate_up 11008×4096 | 1 | 39.9（82.1%） | 39.2（84.9%） |
| down 4096×11008 | 1 | 38.9（84.2%） | 40.2（82.7%） |

- 与改动前持平（0.95x–1.04x），未达到 90% 带宽目标。
- 单 token 权重访存 3.43 GB，GEMV 合计 3.46 ms，有效带宽约 0.99 TB/s，约为实测读峰值（1.34 TB/s）的 75%（`optimize-w4a4-pipe.md` 第 11.6 节）。

**GEMM vs f16**（中位数 µs；`pipeline/runs/dev/w4a4_v2/probe/w4a4_gemm_vs_f16_20261102_123142.json`，sym 为 `..._123139.json`）：

| 形状 | M | f16 | s8 sym | s8 asym | sym/f16 | asym/f16 |
|---|---|---|---|---|---|---|
| qkvo 4096×4096 | 64 | 57.3 | 52.2 | 53.6 | 1.10x | 1.05x |
| qkvo | 200 | 98.6 | 70.0 | 72.0 | 1.41x | 1.38x |
| gate_up 11008×4096 | 64 | 110.9 | 88.4 | 90.4 | 1.25x | 1.23x |
| gate_up | 200 | 239.9 | 147.7 | 156.0 | 1.62x | 1.54x |
| down 4096×11008 | 64 | 115.0 | 135.5 | 138.2 | 0.85x | 0.83x |

- down 投影在 M=64 时慢于 f16，M=200 时快于 f16。是否保留 W4A16 回退，待端到端评测确定。

### 6.4 显存

来源：`pipeline/runs/memory/memory_footprint_summary_v1_20261103_153512.txt` 与 `..._v2_20261103_153731.txt`（同一 `test_memory_footprint.py` 流程，2026-11-03；2 张图，每张最多 128 个新 token）。

| 指标（MiB） | v1 | v2（asym_02） | 差值 |
|---|---|---|---|
| 加载后 PyTorch allocated | 4064 | 3985 | −79（−1.9%） |
| 推理峰值 PyTorch peak_allocated | 4438 | 4356 | −82（−1.8%） |
| 加载后 PyTorch reserved | 4182 | 4232 | +50 |
| 加载后 nvidia-smi（device-wide） | 4755 | 4805 | +50 |
| 推理峰值 nvidia-smi | 5273 | 5323 | +50 |

- 权重常驻 3985 MiB（`e2e_w4a4_int_graph_20261102_233946.json` 中 `weights resident`）。
- device-wide 读数高于 allocated，是 reserved 池的差异。v2 的 reserved 池比 v1 多约 50 MiB，因此 nvidia-smi 峰值高于 v1，而 allocated 峰值低于 v1。
- 旧版 v2 的零点为 fp32，每层约多占 6.0% 的权重缓冲；改为 int8 零点并融合进内核后，缩减为 1.5%（`optimize-w4a4-pipe.md` 第 11.6 节）。

## 7. 实验：激活块 scale 改为 fp16（不采用，保留 fp32）

### 7.1 目标与结论

将激活块 scale S 由 fp32 改为 fp16，检验能否在精度不下降的前提下提速或降低显存。结论：精度持平，但速度无收益（prefill 略慢 0.3%–2.1%，decode 持平），显存节省不足 0.01%。按约定回退，生产内核保持 fp32。

### 7.2 方法

- 变体由生产源 `cuda_op/opt2/w4a4_int_sm120.cu` 经精确字符串替换生成，写入 `pipeline/build/w4a4_int_sm120_fp16s.cu`（`build*/` 已被 git 忽略）。每处替换都断言出现次数，因此变体与生产代码只差 scale 的 dtype 及其相关处理。生产源未改动。
- 唯一改动点：
  - 内核：S 写为 `__half`。码的计算改用 fp16 舍入后的 scale（`__float2half_rn`），保证码与存储的 scale 一致。
  - 下限与上限：clamp 下限由 `1e-8` 改为 fp16 最小正规数 `6.1035e-05`（`1e-8` 在 fp16 中会下溢为 0），上限取 `65504`。
  - GEMV/GEMM：读取 S 时转回 fp32（`__half2float`），shared memory 按 `sizeof(__half)` 分配。
  - Python 绑定：S 的 dtype 由 `at::kFloat` 改为 `at::kHalf`，检查信息同步更新。
- 数据：`runs/llava_w4a4_v2_asym_02`，一张图的 forward，抓取 3 个层的真实输入：`language_model.layers.0.mlp.down_proj`（K=11008）、`layers.0.self_attn.q_proj`（K=4096）、`vision_tower…layers.0.mlp.fc1`（K=1024）。每层各测 prefill（M 为全部 token）与 decode（M=1，最后一个 token）。
- 精度：以 fp64 `reference_gemm` 为参照，各变体使用各自的量化结果（码与 scale）计算。
- 计时：CUDA event，warmup 10，每次 50 次调用，取 5 次重复的中位数。两条路径都直接调用扩展（`act_quant_int4_sm120` 与 `w4a4_gemv_stream_sm120`/`w4a4_gemm_tc_sm120`），避免 Python 包装开销造成假差异。

首轮计时中，fp32 路径经过 `ops.*` 包装，fp16 路径直接调用扩展，decode 出现约 1 µs 的假性提速。修正为两路径同为直接调用后，该差异消失，下文只使用修正后的结果。

### 7.3 精度

| 层 | 情形 | M | 相对误差 fp32 scale | 相对误差 fp16 scale | 输出相对差（fp16 vs fp32） | cos | 码翻转比例 |
|---|---|---|---|---|---|---|---|
| down_proj | prefill | 593 | 2.13e-4 | 2.07e-4 | 2.9e-3 | 0.9999957 | 4.9e-4 |
| down_proj | decode | 1 | 1.84e-4 | 1.92e-4 | 1.5e-3 | 0.9999990 | 3.6e-4 |
| q_proj | prefill | 593 | 2.08e-4 | 2.08e-4 | 5.9e-4 | 0.9999997 | 6.2e-4 |
| q_proj | decode | 1 | 2.09e-4 | 2.10e-4 | 3.7e-4 | 0.9999999 | 4.9e-4 |
| fc1（vision） | prefill | 577 | 2.00e-4 | 2.00e-4 | 7.2e-4 | 0.9999998 | 4.8e-4 |
| fc1（vision） | decode | 1 | 1.95e-4 | 1.95e-4 | 9.9e-4 | 0.9999996 | 9.8e-4 |

- 相对误差的变化在 ±5% 之内且方向不一，可视为无可测下降。两者的输出仍有 0.04%–0.3% 的差别，来源是 0.04%–0.1% 的激活码因 scale 舍入而翻转。
- 最大 scale 相对差 4.9e-4（约 2^-11）；所选层中低于 fp16 正规下限的块数为 0。
- 相对误差衡量的是内核与累加误差，不包含量化本身相对原始 FP 权重的误差。

数据：`pipeline/runs/dev/w4a4_v2/eval/scale_fp16_precision_20261103_172843.json`

### 7.4 速度（修正后，中位数 µs）

数据：`pipeline/runs/dev/w4a4_v2/probe/scale_fp16_timing_20261103_173237.json`

| 层 | 情形 | fp32 scale | fp16 scale | 变化 |
|---|---|---|---|---|
| down_proj | prefill（M=593） | 352.46 | 357.39 | +1.4% |
| down_proj | decode（M=1） | 12.69 | 12.80 | +0.9% |
| q_proj | prefill（M=593） | 128.18 | 130.91 | +2.1% |
| q_proj | decode（M=1） | 12.51 | 12.53 | +0.2% |
| fc1 | prefill（M=577） | 36.61 | 36.71 | +0.3% |
| fc1 | decode（M=1） | 12.35 | 12.42 | +0.6% |

decode 计时为 L2 热状态：同一权重在 50 次连续调用中反复读取。down_proj decode 的 12.7 µs 对应读取 22.5 MB 权重，等效 1.77 TB/s，已超过 6.3 节记录的实测读峰值 1.34 TB/s，因此这些数值不代表 DRAM 带宽。S 仅 344 B（约 0.0015%）。因此 S 的字节减半不可能带来可测的核内收益。prefill 的 fp16 路径略慢，推测原因是 `__half2float` 转换与 scale 舍入的指令开销，而非访存。

### 7.5 显存

| 层 | 情形 | S 字节（fp32 → fp16） |
|---|---|---|
| down_proj | prefill | 203,992 → 101,996 |
| q_proj | prefill | 75,904 → 37,952 |
| fc1 | prefill | 18,464 → 9,232 |
| down_proj | decode | 344 → 172 |

- S 是每次调用的临时激活，不常驻。最大一次（down_proj prefill）节省约 100 KB，相对常驻权重 3985 MiB 不足 0.01%。
- 因此 `test_memory_footprint` 的 allocated 与 nvidia-smi 读数不会因此改变。

### 7.6 决策

- 不采用 fp16 scale。精度持平、速度不增、显存节省可忽略，不满足"精度不下降且有收益"的采用条件。
- 生产内核 `cuda_op/opt2/w4a4_int_sm120.cu` 保持 fp32，`test_w4a4_int_ops.py` 中的 `s.dtype == torch.float32` 断言保持有效。
- fp16 变体保留在测试中，作为本实验的可复现证据。若将来 K 或 M 形态变化、S 占比显著上升，可重新评估。

### 7.7 复现

- 测试：`cd pipeline && CUDA_VISIBLE_DEVICES=3 python -m pytest tests/test_w4a4_scale_fp16.py -s -q`
- 文件：`pipeline/tests/test_w4a4_scale_fp16.py`（变体生成与精度、计时两项测试）。
- 日志：`pipeline/runs/dev/w4a4_v2/smoke/scale_fp16_20261103_172839.log`（精度与首轮计时，首轮计时已作废）、`scale_fp16_timing_direct_20261103_173233.log`（修正后的计时，有效）。
- 已作废的计时 JSON：`probe/scale_fp16_timing_20261103_172843.json`、`probe/scale_fp16_timing_20261103_173041.json`（均含包装开销偏差）。

---

## 8. 计算流程

本节先给出模型级推理流程（调用链已对照代码确认），再分别给出单个线性层的算子流程。算子内部细节见 8.1–8.4，本节不展开。

### 总体推理流程（模型级）

入口与加载：

```text
stage2_w4a4_v2_infer.py main()                       --model-dir 指向 k128_int4_v2 产物
infer_full_qt.py                                     --w4a4-dir：is_w4a4_int_artifact 读取 header 的 layout 判断
  ↓
load_w4a4_v2(model_dir)                              component/w4a4_calibrate.py，读取 artifact
  ↓
load_w4a4_int_llava(model_dir, device, fuse_norms)   component/w4a4_int_inference.py
  ├→ LlavaForConditionalGeneration（stock 结构，meta 设备实例化）
  ├→ 370 个线性层 _replace_module → W4A4IntLinear(state, bias)
  │     language_model 224（32 层 × 7）、vision_tower 144（24 层 × 6）、multi_modal_projector 2
  ├→ dense_state 加载到 GPU（embedding、norm、lm_head 等未量化张量）
  └→ fuse_norms=True：fuse_rmsnorm 把 LlamaRMSNorm.forward 换为 rmsnorm kernel（CLIP 视觉塔的 LayerNorm 不受影响）
```

生成：

```text
stage2 的 --decode graph（默认）：generate_answers_graphed → component/decode.py generate_graphed
stage2 的 --decode generate：component/inference.generate_answers（HF 动态 cache）
infer_full_qt.py 的 graph 模式：同样调用 generate_graphed
  ↓
generate_graphed
  ↓
prefill（1 次，M = 合并图像 token 后的 prompt 长度）
  model(input_ids, pixel_values, StaticCache, num_logits_to_keep=1)
  ├→ vision_tower（W4A4IntLinear，M = 图像 patch 数，如 577）→ multi_modal_projector（W4A4IntLinear）
  ├→ 合并图像 token
  └→ language_model 各层 W4A4IntLinear（M > 8，GEMM 路径）
  ↓
最后一个位置的 logits → argmax → next_tok
  ↓
decode（每个新 token 一步）
  static_tok.copy_(next_tok)，static_pos.fill_(位置)
  ↓
step() = language_model(static_tok, StaticCache, static_pos)
  └→ 各层 W4A4IntLinear（M = 1，GEMV 路径）
  ↓
首次：2 次 warm-up 后捕获 CUDA graph；之后每步 graph.replay()（只含 language_model，不含视觉塔）
  ↓
logits → argmax（CPU 侧读取 next_tok 判断 EOS）→ 下一步
```

不属于本算子的部分：注意力与 RoPE、残差、lm_head（dense），沿用 transformers 原实现。

单个线性层：

```text
W4A4IntLinear.forward(x)                             component/w4a4_int_linear.py
  x → reshape [M, K] → fp16
  ↓
ops.act_quant_int4(x, act_signs, act_ang, clip, qmax=7)   component/w4a4_int_ops.py
  └→ _ext().act_quant_int4_sm120                     cuda_op/opt2/w4a4_int_sm120.cu，见 8.1
  → Q int8 [M, K]、S fp32 [M, K/128]、WS int16 [M, K/32]
  ↓
ops.w4a4_matmul(Q, S, WS, packed_weight, weight_scale, weight_zero)
  ├→ M ≤ 8：ops.w4a4_gemv → _ext().w4a4_gemv_stream_sm120，见 8.3（decode）
  └→ M > 8：ops.w4a4_gemm → _ext().w4a4_gemm_tc_sm120，见 8.4（prefill）
  → y fp16 [M, N]
  ↓
+ bias（fp16）→ .to(dtype) → reshape [..., N]
```

### 8.1 激活量化（两条路径共用）

```text
x fp16 [M, K]
  ↓
每个 warp 处理一个 (行, 128 块)：符号 D → FWHT → Givens G（shuffle，不经全局内存）
  ├→ Q int8 [M, K]，码范围 [-8, 7]
  ├→ S fp32 [M, K/128]，amax·clip/7，下限 1e-8
  └→ WS int16 [M, K/32]，每 32 列码求和
```

- 每个 lane 持有 4 个列（`lane + 32r`），FWHT 与 Givens 通过 shuffle 完成。
- `WS` 由 `__reduce_add_sync` 对 32 个码求和得到（[w4a4_int_sm120.cu:128-129](cuda_op/opt2/w4a4_int_sm120.cu#L128-L129)）。

### 8.2 权重（离线，已打包）

- `packed` uint8 `[N, K/2]`：偏移编码 nibble，`q + 8`，低 nibble 为偶数列。
- `scale` fp16 `[N, K/128]`。
- `zero` int8 `[N, K/128]`，仅非对称模式存在。

### 8.3 GEMV 路径（decode，M ≤ 8）

grid = N/16，block = 512（16 个 warp，每个 warp 负责一个输出行 n 的完整 K 归约）。

```text
CTA 启动：Q 全部写入 smem sq[M, K]；S 全部写入 smem ss[M, K/128]
  ↓
lane l 负责窗口 it·32 + l；__ldg 读 16 B = 32 个 nibble（权重流式，只读一次）
  ├→ expand_nibbles → uw[8]（每个 int32 含 4 个偏移码，值 q + 8）
  └→ 从 smem 读激活 qv[8]（一个窗口 32 个 int8）
  ↓
dp4a × 8（qv, uw）→ dot
dp4a × 8（qv, 0x01010101）→ wsum（在寄存器中计算窗口和）
  ↓
(dot − (8 + zw)·wsum) × ss[m, kb] × sw[n, kb]
  ↓
acc[m] fp32 累加（该 warp 的所有窗口）
  ↓
warp shuffle xor 归约（16 → 1），lane 0 写 y fp16
```

- GEMV 中没有 MMA 指令，整数乘加全部由 dp4a 完成（每条 dp4a 做 4 对 int8 相乘）。
- `WS` 在 GEMV 中不被读取，窗口和现算（代码注释说明：从内存读取预计算的和更慢，[w4a4_int_sm120.cu:152-155](cuda_op/opt2/w4a4_int_sm120.cu#L152-L155)）。

### 8.4 GEMM 路径（prefill 与 M > 8）

grid = (N/64, ceil(M/64))，block = 128（4 个 warp，2×2 排布，每个 warp 输出 32×32）。shared memory 为两级双缓冲：`sA[2]`、`sB[2]`（行步长 144 B）、`sS`、`sBS`、`sW`、`sZ`。循环以 128 列的 K 块为单位，共 K/128 次迭代。

```text
预取 kb+1 到寄存器（与本次 MMA 重叠）：Q 块 64×128 int8；packed 权重 64×64 B；S、WS（4 个窗口求和）、wsc、wzp
  ↓
本次迭代 kb，ks = 0..3（每段 32 列）：
  从 sA[buf] 读 A 片段 af[2]，从 sB[buf] 读 B 片段 bf[4]
  ↓
  s8 MMA mma.sync.m16n8k32 × 8：int8 × int8 → int32，累加到 dp[2][4][4]
  （ks 循环结束后，dp 为本 K 块的整数点积）
  ↓
反量化（寄存器内，逐元素）：dot = dp − (8 + zw[col])·sBS[row]；acc += S[row]·W[col]·dot（fp32）
  ↓
expand_nibbles 把预取的权重展开为偏移码 u，写入 sA[buf ^ 1]、sB[buf ^ 1]
  ↓
__syncthreads()，buf ^= 1
  ├→ kb < K/128：回到预取
  └→ 循环结束：acc → fp16，写 y[M, N]
```

- s8 MMA 位于 `ks` 循环内部，每个 kb 执行 4 × 2 × 4 = 32 条 MMA，覆盖 128 列（[w4a4_int_sm120.cu:377-400](cuda_op/opt2/w4a4_int_sm120.cu#L377-L400)）。
- 权重在 shared memory 中保存为偏移码 u = q + 8（0 到 15），因此 MMA 的整数结果含有偏移量，需在反量化步骤用 `8 + zw` 修正。
- 每个 kb 的 dp 在 fp32 中完成块 scale 与修正，因此不同 K 块使用各自的 scale。
- 整数累加只在一个 K 块（128 列）内进行，块间累加使用 fp32。

### 8.5 两条路径对比

| 项目 | GEMV（M ≤ 8） | GEMM（M > 8） |
|---|---|---|
| 整数乘加指令 | dp4a（CUDA core） | s8 MMA m16n8k32（tensor core） |
| 窗口和来源 | 寄存器现算（dp4a 与 0x01010101） | 读取 WS（4 个窗口求和为块和） |
| 激活数据 | 全部 M 行预先放入 smem | 每个 kb 的 64 行分块放入 smem |
| 权重访问 | 每个权重只读一次（流式） | 同一权重块被 ceil(M/64) 个 CTA 各自读取一次，依赖 L2 复用 |
| 归约 | 单个 warp 内 shuffle 归约 | 每个 kb 在寄存器中反量化，最后写回 |
| 分派条件 | M ≤ `GEMV_MAX_ROWS = 8` | 其余情况 |

---

## 9. 伪量化

### 9.1 定义

伪量化（fake quantization，也称模拟量化）：先把值量化到整数网格，再立即乘回 scale，结果仍是浮点数。

```text
q  = clamp(round(x / s), qmin, qmax)     取整数码（仅用于计算，不保存）
x̂ = q · s                               反量化回浮点
```

- x̂ 落在量化网格上，数值误差与真实量化相同。
- 张量仍为 fp16 或 fp32，后续矩阵乘法也是浮点运算。
- 用途是精度模拟（校准、误差评估）。不带来整数运算的速度收益，也不节省激活存储。

与真实整数量化的区别：真实量化保存整数码，用整数乘加计算，scale 在累加之后再乘；伪量化在乘法之前已还原为浮点数。

### 9.2 v1 为什么是伪量化

v1 激活量化内核 [cuda_op/opt2/act_quant_sm120.cu:115-120](cuda_op/opt2/act_quant_sm120.cu#L115-L120)：

```text
scale = max(amax·clip/qmax, eps)
q     = rintf(v / scale)  → clamp
v     = q · scale          （写回 fp16 输出）
```

- 输出是量化后乘回 scale 的 fp16 值，不保存整数码。
- 后续矩阵乘法在浮点域进行。权重同样先从 int4 还原为 fp16 再相乘。
- 因此 v1 模拟了 W4A4 的数值误差，但计算仍是 fp16 或 fp32。

**原因**：v1 的权重 scale 沿 K 变化（第 1 节），整数累加时无法把 scale 提到循环外。在这种布局下只能先把数值还原到浮点域，再做乘法。v2 改用按 K 块的 scale 布局，并把 scale 放到累加之后，才能使用整数 MMA（第 8 节）。

**附带的误差来源**：v1 的 scale 由内核每次调用重算，不存储。`q · scale` 还要舍入到 fp16，引入一次额外舍入误差。v2 的整数路径不存在这一步。
