# W4A4 算子优化设计：分块方式与 scale 计算

范围：分析 `pipeline/component` 中已实现的校准量化与自定义 linear 层，给出新建 W4A4 GEMV / GEMM 算子的设计方案。
本文档只做设计，不改动任何已有代码。拟新增的算子源文件放在 `cuda_op/opt2/` 下的新文件中。

## 0. 结论

需要为 W4A4 重新设计分块方式和 scale 计算方式。现有 W4A16 的分块与 scale 布局无法直接用于整数张量核（s8），主要有三点冲突：

1. **权重 scale 沿 K 方向变化。** 现在的 `weight_scale` 形状是 `[K, N/128]`，即每个输入通道 k、每 128 个输出通道一个 scale。整数 MMA 要求在一次 K 归约内 scale 为常数，这种布局无法在 MMA 外提取 scale。
2. **激活和权重的旋转轴不同。** 激活沿 K 做 Hadamard + Givens 旋转，权重沿 N 做旋转，输出再沿 N 做逆旋转。两边的旋转域不一致，无法在旋转域内直接做整数乘加。
3. **现有 W4A4 是伪量化。** `act_rotate_quant` 会把量化结果逆旋转回原域的 fp16 再计算，整数码没有被保留。M>4 时 `w4a16_matmul` 直接走 W4A16 的 fp16 MMA 路径，正是需求明确禁止的路径。

设计方向：分块统一为 **128 沿 K**，scale 为 **每 token/每输出通道、每 128-K 块一个**，int4 码（解包为 int8 容器）直接进入 s8 MMA，每个 K 块的整数部分和再乘以两侧 scale。旋转方式有两种，按顺序实现并比较（已确定，见第 3.2 与 10 节）：

- **独立旋转（先做）**：激活与权重在 K 上各用自己的旋转 `T_a`、`T_w`，作为对照基线。
- **共享旋转（后做）**：`T_w = T_a`，两侧旋转一致，没有失配误差。

两种方式的算子完全相同，只有离线导出的权重码不同。两者层输出误差之差即为旋转失配的代价。两种方式都不需要输出端的逆旋转。

## 1. 目标与约束

- 新建 W4A4 GEMV（decode，流式）和 GEMM（prefill / M>4，张量核）两类算子。
- GEMM 使用整数张量核 `s8 x s8 -> s32`，操作数为 int4 码（取值 [-8, 7]）解包后的 int8。原需求为 s4 张量核；微基准显示 s4 比 s8 慢 32%，已确认改用 s8（见第 10.1 节）。
- GEMV 不能与 W4A16 的 GEMV 共用矩阵乘路径。
- 激活保持为整数码，不做伪量化（不得回到 fp16 再做乘法）。
- 不修改已有代码，新增代码放在新文件中。例外：w4a4_v2 相关代码可以修改（从 w4a4_v2 优化实践起）；v1 模型的加载与推理必须保持不变。
- **所有开发与测试都在 `CUDA_VISIBLE_DEVICES=3` 下执行**，该设备为 RTX 6000D（sm_120，CUDA 12.9）。设备 0、2 为 RTX 4090（sm_89），设备 1 虽也是 RTX 6000D，但统一使用设备 3。
- **日志输出目录**：`/home/ecnu01/workspace/sure_quant/pipeline/runs/dev/w4a4_v2`（从 w4a4_v2 优化实践起，所有 w4a4_v2 的校准、探针、冒烟、评测、推理日志与 JSON 均写入此处）。按类别分子目录：
  - `calibrate/`：校准日志（`stage1_w4a4_v2_calibrate.py`）
  - `probe/`：层级探针日志与 JSON（`w4a4_v2_objective_probe.py`）
  - `smoke/`：冒烟运行日志
  - `eval/`：端到端留出评测日志与 JSON（`w4a4_int_eval.py`）
  - `infer/`：推理日志与生成结果 JSON（`stage2_w4a4_v2_infer.py`）
  - 日志文件名带时间戳（`YYYYMMDD_HHMMSS`）。
  - 2026-11-02 已将 `runs/dev` 根目录下的日志与 JSON 按上述类别迁入 `w4a4_v2/`，并删除无用的测试与实验输出（中止的运行、冒烟与被后续结果取代的早期实验）。文档中的路径已同步更新。
- **日志输出约束**：除上述 `w4a4_v2/` 分类目录外，不向任何其他目录添加日志或 JSON 文件（包括 `runs/dev` 根目录、`runs/` 下其他子目录与代码目录）。脚本的默认输出路径必须指向对应分类目录。

## 2. 现状：已实现的代码路径

### 2.1 校准（`pipeline/component/calibrate.py`）

- 激活量化器：`make_quantizer(in_features, ...)`（[calibrate.py:161](calibrate.py#L161)），沿 K 旋转并分块，分块大小 128。
- 权重量化器：`weight_t = weight.T`（[calibrate.py:155](calibrate.py#L155)），再以 `make_quantizer(out_features, ...)` 沿 N 旋转并分块（[calibrate.py:170](calibrate.py#L170)）。
- 导出时权重码由 `weight_int4_codes` 产生（[calibrate.py:200](calibrate.py#L200)），其实现见 [rotation.py:41-56](rotation.py#L41-L56)：对 `weight.T` 做 blockify，块在 N 上，scale 形状为 `[in, out/128]`，即 `[K, N/128]`。
- 激活 scale 不做静态校准，由 `BlockUniformQuantizer` 在推理时逐 (token, 块) 动态计算：`scale = clip * absmax / qmax`，`qmax = 7`（[quant/fake_quant.py](../../quant/fake_quant.py)、[sure_quantizer.py](../../model/sure_quantizer.py)）。
- 每层的校准目标是张量级重构误差：激活为 `x` 与 `x_hat` 的 MSE，权重为 `W` 与 `Ŵ` 的 MSE（[calibrate.py:105-112](calibrate.py#L105-L112)）。没有任何一项衡量层输出误差。
- `shared input` 融合只允许权重侧（W4A16）：[qlinear.py:89-90](qlinear.py#L89-L90)、[qlinear.py:162](qlinear.py#L162)。

### 2.2 推理（`qlinear.py` / `cuda_ext.py`）

- `W4A16Linear.forward`（[qlinear.py:56-69](qlinear.py#L56-L69)）：
  - `act_enabled and M<=4`：调用 `w4a4_gemv`（一次 launch，内部包含激活变换、GEMV、reduce）。
  - 其他情况：`act_rotate_quant`（激活伪量化，输出 fp16）后调用 `w4a16_matmul`。
  - 最后 `inverse_rotate`（沿 N 做逆旋转并加 bias）。
- `w4a16_matmul` 对 M>4 直接调用 `w4a16_gemm`（fp16 MMA + 反量化权重），这就是需要替换掉的路径（[cuda_ext.py:69-72](cuda_ext.py#L69-L72)）。
- 存储布局：`packed_weight [K, N/2]`、`weight_scale [K, N/128]`、`out_signs/out_theta`（输出逆旋转参数）。

### 2.3 现有 `w4a4_gemv_sm120`（`cuda_op/opt2/w4a4_sm120_ops.cu`）

- 激活变换在 CTA 内逐块重算，结果以 fp16 存入 shared memory（`rotate_block`，[w4a4_sm120_ops.cu:224](../../cuda_op/opt2/w4a4_sm120_ops.cu#L224)）。这是**伪量化**：码被立刻反量化为 fp16。
- 计算是 fp32 FMA（`accumulate`），没有使用整数点积或整数 MMA。
- 权重 scale 按 K 行读取：`scale[(kb*BLK+i)*nb128 + gb]`（[w4a4_sm120_ops.cu:231](../../cuda_op/opt2/w4a4_sm120_ops.cu#L231)），即 scale 随 k 变化。
- 激活变换在 grid.x = N/1024 个 CTA 中被重复计算（每个 CTA 都重算一遍全部 K 块）。
- 每层有 4 个 kernel：act → gemv → reduce → inverse，并且 reduce 需要额外分配 split-K 暂存。`pipeline/doc/optimize_infer.md` 第 7–8 节已测得这部分 launch 开销是 generate 慢于 graph 的主因。

## 3. 为什么需要重新设计

### 3.1 scale 沿 K 变化，无法进入整数 MMA

整数 MMA（s8 或 s4）计算的是 `sum_k qa[m,k] * qw[n,k]`，要求对每个 (m, n) 的 K 归约内 scale 为常数。

- 权重 scale 为 `s_w[k, n_blk]`：对固定的 n，它随 k 变化。这意味着 scale 必须在 MMA 之前逐元素施加，即反量化回 fp16，等同于 W4A16 路径。
- 必须改为 `s_w[n, k_blk]`：scale 沿 K 分组，每个 K 块内对固定的 n 为常数，MMA 结果可以按块整数累加后再乘以 scale。

### 3.2 旋转轴不一致

数学关系：若两侧使用同一个正交变换 `T`（K 维，块大小 128），则对行向量 `x` 和权重行 `w`：

```
(x T)(w T)^T = x T T^T w^T = x w^T
```

因此只要激活和权重都对 K 施加同一个 `T`，就能在旋转域内直接做整数乘加。现有实现中：

- 激活在 K 上施加 `T_a`（`act_signs/act_ang`）；
- 权重在 N 上施加 `T_w`（`out_signs/out_theta`）；
- 输出再在 N 上施加 `T_w^{-1}`。

这导致 `T_a` 与权重的 K 维无关，旋转域不一致，无法在整数域乘加。

新设计有两种旋转方式，按顺序实现与比较：

- **独立旋转（先做）**：权重沿 K 分块，使用自己的旋转 `T_w`（与激活侧相同的校准流程，只是作用在权重行上）。GEMM 计算 `Q(X T_a) · Q(W T_w)^T`。由于 `x T_a T_w^T w^T ≠ x w^T`，存在失配项 `x (T_a T_w^T − I) w^T`。它不是量化误差，而是两侧旋转不一致带来的误差。输出端无需逆旋转。
- **共享旋转（后做）**：`T_w = T_a`，失配项为零，只剩量化误差。权重侧不做旋转搜索。

两者层输出误差之差即为独立旋转的代价，见第 10.2 节。

### 3.3 激活伪量化

`act_rotate_quant_sm120` 的注释明确写明输出为 `x^ = H^{-1}(G^{-1}(z^))`，即量化后又逆变换回原域。W4A4 要求的是 `z^ = clamp(round(z/s), -8, 7)` 的整数码 `int4` 加上 `s`，并且直接参与整数 MMA，不再回到原域。

### 3.4 共享输入融合

q/k/v 与 gate/up 共享同一输入。在 W4A4 下，同一输入会被量化多次，并且每个成员使用各自的激活量化器状态，因此无法像现在的 W4A16 那样合并为一次 GEMM。新设计需要**组级激活量化器**：一个组共享一份激活旋转和 clip，一次激活量化，多个成员共用同一份 int4 激活码。

### 3.5 校准目标

当前目标是张量级 MSE。对 int4 x int4 的 GEMM，真正关心的是层输出误差 `||X W^T - Q(X) Q(W)^T||`。两者不完全等价，尤其是在激活和权重都被旋转之后。建议把层输出误差作为 clip 选择的目标之一。

## 4. 分块方式

| 对象 | 分块 | 形状 | 说明 |
|---|---|---|---|
| 激活 `X` | 沿 K，块 128 | 码 `[M, K]` int8（取值 [-8, 7]，未打包，供 s8 MMA 与 dp4a 直接读取）；scale `[M, K/128]` fp32；窗口和 `[M, K/32]` int32 | 每个 (token, 块) 一个 scale，与旋转块对齐。窗口和为每 32 列码之和，用于抵消权重偏移（见 6.1） |
| 权重 `W` | 沿 K，块 128 | 码 `[N, K/2]` uint8，每个 nibble 存 `q+8`（偏移二进制，取值 [0, 15]，低 nibble 为偶数列）；scale `[N, K/128]` fp16 | 与 nn.Linear 的 weight 布局一致（out 为行），K 连续。偏移编码使内核无需符号扩展 |
| 输出 `Y` | 无 | `[M, N]` fp16 | 不再做逆旋转，直接输出（加 bias） |

选择 128 的理由：
- 与现有 Hadamard / Givens 旋转块大小一致（`BLK = 128`），旋转不跨 scale 组。
- 一个 128-K 块恰好是 4 个 `m16n8k32` s8 MMA 的 K 步，块级整数累加后乘以 scale 的代价可以摊薄。
- 备选 64：精度更好，但 scale 开销翻倍（每个参数 0.125 bit 增至 0.25 bit）。以 128 为默认，64 作为精度不足时的回退。

GEMM 内部分块（建议起点，需 profiling 调整）：
- CTA 分块 `BM x BN x BK = 128 x 128 x 128`，`BK` 恰好等于一个 scale 组。
- 每个 K 迭代：加载一个激活块（码 + scale）和一个权重块（码 + scale）到 shared memory，使用 cp.async 双缓冲。
- 每个 warp 内对 `BK=128` 做 4 次 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`，得到 int32 partial；partial 先减去 `8·块内激活和`，再乘 scale。int4 码（偏移编码）在写入 shared memory 时展开为 int8，每个 K 块一次。
- 块末尾：`acc_f32[m][n] += float(partial[m][n]) * sa[m][kb] * sw[n][kb]`。scale 按 fragment 的 (row, col) 从 shared memory 读取。

GEMV（decode，1 ≤ M ≤ 4 或更大，待定）：
- 流式按行读取权重：每个 warp 负责一个输出通道；每个 lane 读取 16 字节（32 个 K 列，即一个窗口），把 nibble 展开为 8 个 dp4a 操作数（`__byte_perm`），与 int8 激活码做 `__dp4a`，窗口结束后减去 `8·WS` 修正，再乘 `sa·sw` 累加到 fp32。
- 计算量很小，目标是接近显存带宽。权重读取量为 `N*K/2` 字节，scale 为 `N*K/128*2` 字节（fp16），约多 3%。
- 激活码与 scale 只计算一次（见第 6.1 节），不在每个 CTA 内重复计算。

## 5. scale 计算方式

### 5.1 激活 scale：动态，逐 (token, 128-K 块)

```
z      = G(H(x_block))                       # 旋转后的块，与权重使用同一个 T
s_a    = max(clip_a * absmax(z) / 7, eps)    # 与 calibrate 一致的公式
q      = clamp(rint(z / s_a), -8, 7)
```

- 动态计算：保持与校准一致的 per-token-per-block 语义，避免静态 scale 在分布偏移时失效。
- `clip_a` 为每层校准值（沿用 `ACTIVATION_CLIP_GRID`）。
- `absmax` 用 warp reduction 完成，与现有 `act_quant_sm120.cu` 一致。
- 与现有实现的差别：输出的是 `q` 与 `s_a`，不再输出 `q * s_a`。

### 5.2 权重 scale：离线，逐 (output 通道, 128-K 块)

```
w_blk  = G(H(w_row_block))                   # 与激活使用同一个 T
s_w    = max(clip_w * absmax(w_blk) / 7, eps)
q_w    = clamp(rint(w_blk / s_w), -8, 7)
```

- 离线计算，可以比激活更精细地选择 clip：对每个 128 块做小网格搜索（如 `clip ∈ {0.8,...,1.0}`），以块内重构误差最小为准。成本只在导出时发生。
- scale 存为 fp16，减少显存读取量。

### 5.3 输出反量化

整数 GEMM 结果 `P[m,n] = sum_kb s_a[m,kb] * s_w[n,kb] * I[m,n,kb]`，其中 `I[m,n,kb]` 为块内整数点积。所有 scale 乘法发生在块边界，无需逐元素反量化。

## 6. 算子设计

所有算子放在 `cuda_op/opt2/` 下的新文件中（例如 `w4a4_int_sm120.cu`），不修改现有 `.cu` 文件。

### 6.1 `act_quant_int4_sm120`

- 输入 `X [M,K]` fp16；输出 `Q [M,K]` int8、`S [M,K/128]` fp32、`WS [M,K/32]` int32（每 32 列码之和）。
- 每个 warp 处理一个 (row, block)，与现有 `act_quant_sm120.cu` 的变换一致，但只写出码、scale 与窗口和。
- 偏移修正（GEMV 与 GEMM 共用）：权重存 `u = q_w + 8`，则 `sum a·q_w = sum a·u − 8·sum a`。`sum a` 即 `WS`，块内为 4 个窗口之和。
- 用途：
  - M>4（GEMM）时，单独 launch 一次；
  - decode（GEMV）时，作为 GEMV 的前置 kernel。这会增加一次 launch，但去掉了 CTA 内重复的旋转计算。是否融合进 GEMV 以 profiling 为准。

### 6.2 `w4a4_gemv_stream_sm120`（decode，流式，不使用 MMA）

- 输入 `Q`、`S`（来自 6.1），权重 `packed [N,K/2]`、`scale [N,K/128]`。
- 按 N 划分 CTA，每个线程负责若干输出通道；K 维按块循环，每块内 `__dp4a` 累加，块末乘 `sa*sw`。
- split-K：仅在 N 不足以占满 SM 时启用。推荐使用两阶段（分块 partial + reduce）或 fp32 atomicAdd，避免每次调用都分配暂存（现有实现的做法）。目标是每个线性层 ≤ 2 次 launch。
- 不使用 `mma`，因此不会与 W4A16 的 `w4a16_gemv` 共用路径。

### 6.3 `w4a4_gemm_tc_sm120`（prefill / M>4，s8 张量核，int4 码解包）

- 输入 `Q`、`S`、权重 `packed`、`scale`，输出 `[M,N]` fp16（fp32 累加，块末按 scale 合并）。
- 使用 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`。微基准实测 s8 为 292.5 TOPS（RTX 6000D，sm_120），见第 10.1 节。
- 数据布局要求：激活与权重的 K 维均连续，满足 MMA 的 `row.col` 操作数要求。
- 不调用 `w4a16_gemm` 或 `w4a16_matmul`。

### 6.4 `qlinear.py` 的新分发（新文件中的新类，不修改 `W4A16Linear`）

```
if act_enabled:
    Q, S = act_quant_int4(x)                  # 一次激活量化
    if M <= GEMV_MAX:  y = w4a4_gemv_stream(Q, S, ...)
    else:              y = w4a4_gemm_tc(Q, S, ...)
    # 无 inverse_rotate
    y += bias
```

组级融合：同一输入的成员共享一次 `act_quant_int4`，并且只做一次 launch（组内 N 拼接）。

## 7. 校准与导出的改动（放在新模块中）

依据“不修改已有代码”的约束，以下改动应放在新的模块（例如 `pipeline/component/w4a4_calibrate.py`，以及对应的 artifact 格式版本）中，而不是修改 `calibrate.py`。

1. **权重分块方向改为 K。** 不再对 `weight.T` 分块；直接对 `weight` 的行（即 out 的每一行）沿 K 分块。对应 [calibrate.py:155](calibrate.py#L155) 与 [calibrate.py:197](calibrate.py#L197) 的旋转轴需要翻转。
2. **旋转方式的两个版本。** 两者共用同一个算子与导出格式，区别只在离线权重码 `Q(W T_w)` 中的 `T_w`，因此对比不引入其他变量。
   - **独立旋转（第一步）**：权重沿 K 分块，对每个线性层的权重行执行与激活相同的校准流程（`calibrate_rotation`，输入为 `[out, K]`），得到 `T_w`，并导出权重 `w_signs/w_theta`（`[K/128,128]` 与 `[K/128,448]`）。
   - **共享旋转（第二步）**：删除权重侧的旋转搜索（对应 [calibrate.py:170-175](calibrate.py#L170-L175) 的逻辑），权重直接使用 `T_a`，不再导出 `w_signs/w_theta`。
3. **导出格式。** `packed_weight` 改为 `[N, K/2]`，`weight_scale` 改为 `[N, K/128]`（fp16），删除 `out_signs/out_theta`，新增 `act_signs/act_ang` 与 `act_clip` 的组级存储。
4. **组级激活状态。** 共享输入组只保存一份激活量化器状态。`plan_shared_input_groups` 在 W4A4 下需要放开 `act` 不为空的限制（[qlinear.py:162](qlinear.py#L162)）。
5. **clip 选择目标。** 在现有张量 MSE 之外，增加层输出误差 `||X W^T - Q(X) Q(W)^T||`。对于激活量化器的 clip，以层输出误差为主要目标。
6. **artifact 与输出目录。** `mode` 保持为 `w4a4`，不新增 mode 名称，也不新增版本号。校准量化后的模型保存到 `/home/ecnu01/workspace/sure_quant/pipeline/runs/llava_w4a4_v2`。与现有 `llava_w4a4_v1` 的区分依靠目录名。`v2` 的张量布局与 v1 不同（见第 7 节第 3 条），需要由新模块中的加载函数读取；现有 `load_quantized_llava` 不读取 `v2` 目录，不修改已有代码。

## 8. 数值正确性与验证

- **金标准（oracle）：** 对同一层，在 fp32 下计算 `dequant(Q(X)) · dequant(Q(W))^T`。新算子的输出与该参考的相对误差应接近 0（只允许 fp16 输出舍入与 int32→fp32 的舍入差异）。这是正确性的主要判据，与是否与旧 W4A4 比特一致无关（旧路径是伪量化，本来就不同）。
- **精度回归：** 与 fp16 基线比较层输出相对误差，并与现有 `analyze_w4a4_error.py` 的结果对比。量化后的精度是本设计最大的风险，需要在完整模型上做 VQA / caption 评测。
- **shape 覆盖：** 所有线性层的 (K, N) 组合，包括 K=4096 / 11008 / 1024 等，以及 M=1..4 与 M 较大的 prefill。
- **性能：**
  - GEMV：ncu 看 DRAM throughput，目标是接近显存带宽的上限；
  - GEMM：看 tensor pipe 利用率与 s8 MMA 的实测吞吐，并单独统计 int4 到 int8 解包的耗时；
  - 端到端：generate 与 graph 两种模式都要测（见 `optimize_infer.md` 第 7 节的口径）。
- **launch 数：** 每个线性层的 kernel 数从现在的 4 降到 ≤ 2（decode）与 2（prefill）。

## 9. 风险与待确认事项

1. **int4 MMA（已决定：GEMM 改用 s8）。** 微基准：`s4 m16n8k64` 实测 198.1 TOPS，`s8 m16n8k32` 为 292.5 TOPS，s4 比 s8 慢 32%。GEMM 使用 s8 MMA，int4 码以 int8 容器承载。代价：（a）s8 路径需要把 int4 解包为 int8，微基准未计入该开销，GEMM 实现后需用 profiling 确认 s8 加解包仍快于 f16 路径；（b）每个 MMA 的 shared memory 与寄存器占用更大。DRAM 读取量不变（权重仍为打包的 `N*K/2` 字节）。
2. **精度。** W4A4 对激活量化误差更敏感。128 块的动态 scale 加上 int4 激活，精度损失需要用完整评测确认。若不达标，回退方案：块大小改为 64，或在部分敏感层保留 W4A16。
3. **旋转失配的代价。** 独立旋转引入失配项，共享旋转消除该项，但共享旋转放弃了权重侧的旋转搜索。两者的净差异需要在第 10.2 节的实验中测量，并据此决定最终方案。
4. **共享输入组的激活状态。** 组级共享激活量化器后，组内成员的激活统计不同，可能影响精度。需要确认是否需要在组上联合校准。
5. **decode 阈值。** `GEMV_MAX` 取 1 还是 4 或 8，取决于 MMA 在小 M 时的效率。需要 profiling。
6. **已知的低效点（不在本设计解决，但需注意）。** 现有 decode 有 CPU 发射 kernel 的瓶颈（`optimize_infer.md` 第 7 节）。新算子减少 launch 数有帮助，但完整收益需要配合 CUDA Graph 捕获。

## 10. 实施顺序

1. **微基准（已完成，第 10.1 节）。** s4 布局正确，但 s4 吞吐低于 s8。GEMM 改用 s8 MMA（已确认）。
2. **读取核改进与形状级带宽上限（GEMV 前置，待办，第 11 节）。** 得到每个 decode 形状的 cold 带宽上限，作为 GEMV 性能目标的依据。
3. **独立旋转版本（A）的数学验证。** Python fp32 参考：沿 K 的独立旋转（激活 `T_a`、权重 `T_w`），128 块权重 scale，整数块累加（int8 容器），与 fp32 oracle 比较。该步不依赖 GEMV，可与步骤 2 并行。
4. **算子实现。** `act_quant_int4_sm120`；`w4a4_gemv_stream_sm120`（目标见第 11 节）；`w4a4_gemm_tc_sm120`（s8 MMA）。逐 shape 用 oracle 测试。
5. **校准与导出（A）。** 第 7 节的新模块与 artifact 格式，在 `pipeline/tests` 中补充测试。
6. **共享旋转版本（B）。** 只改离线权重侧（`T_w = T_a`，删除权重旋转搜索）。算子与测试复用 A。
7. **误差对比（第 10.2 节）。** 用同一批层、同一批数据比较 A、B 与对照项，决定采用哪种旋转方式。
8. **端到端评测。** 精度（VQA / caption）与性能（generate、graph 两种模式），决定是否保留 64 块或 W4A16 回退层。

### 10.1 微基准

运行环境：`CUDA_VISIBLE_DEVICES=3`（RTX 6000D，sm_120，CUDA 12.9）。

新增文件（位于 `cuda_op/opt2/`，不修改已有文件）：
- `w4a4_mma_microbench.cu`：内核与 CUDA event 计时。
- `bench_w4a4_mma_microbench.py`：编译、运行、与 CPU 参考比对，结果 JSON 写入 `pipeline/runs/microbench/`。

测试项：
1. **编译目标。** `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` 在 `sm_120` 与 `sm_120a` 下的编译结果。若只在 `sm_120a` 下可用，需要确认它与 `TORCH_CUDA_ARCH_LIST=12.0+PTX` 的关系。
2. **正确性。** 随机 int4 的 A（16×64）与 B（64×8）tile，结果与 CPU int32 参考逐元素相等。覆盖 fragment 的 nibble 顺序与行列映射。
3. **MMA 吞吐。** 操作数常驻寄存器、循环执行、不含访存，分别测 `s4`（m16n8k64）、`s8`（m16n8k32）、`f16`（m16n8k16）的实测 TOPS，给出 s4/s8 与 s4/f16 的比值。
4. **显存带宽。** 对 decode 线性层的权重字节数（`N*K/2`，取语言模型与视觉塔中的实际 (K, N)）做只读归约与拷贝，得到实测带宽。它是流式 GEMV 的时间下限。
5. **dp4a 吞吐。** `__dp4a` 循环，作为流式 GEMV 的计算上限参考。

通过标准：
- 第 2 项逐元素相等。否则停止 int4 路线，先排查 fragment 布局。
- 第 3 项 s4 吞吐高于 s8。若 s4 不可用，或不高于 s8，停止 int4 张量核实现，向用户报告，并讨论第 9 节第 1 条的 int8 备选。

**结果**（RTX 6000D，sm_120，156 SM，L2 112 MiB，理论显存带宽 1397.9 GB/s；JSON：`pipeline/runs/microbench/microbench_20261026_161804.json`）

编译：`sm_120` 与 `sm_120a` 均编译通过，运行使用 `sm_120` 版本。

| 项 | 实测 | 判定 |
|---|---|---|
| 1. 编译 | sm_120 ok，sm_120a ok | 通过 |
| 2. s4 布局 | 不匹配 0 / 524288；负控（交换 a1/a2）不匹配 523061 | 通过 |
| 3. MMA 吞吐 | s4 198.1 TOPS，s8 292.5，f16 144.5；s4/s8 = 0.677，s4/f16 = 1.370 | s4 不高于 s8，未通过；GEMM 改用 s8（已确认） |
| 5. dp4a | 187,956 GOPS（每次 dp4a 计 8 次整数运算） | 参考值 |

MMA 结果为纯 MMA 发射率，不含 int4 到 int8 的解包开销（见第 9 节第 1 条）。

**MMA 吞吐数据解读**（第二次运行，日志 `pipeline/runs/microbench/microbench_log_20261027_131408.log`，JSON `microbench_20261027_131414.json`）

```
[mma] s4_m16n8k64              198.10 TOPS  (median 66.059 ms)
[mma] s8_m16n8k32              293.05 TOPS  (median 22.327 ms)
[mma] f16_m16n8k16_f32acc      144.75 TOPS  (median 22.601 ms)
```

- **单位**：TOPS 为每秒 10¹² 次整数或浮点运算，1 次乘加记为 2 次 op。`median` 为 5 次计时的中位数，即 kernel 的执行时间。
- **工作量**：每个 kernel 共发射 7.99 亿条 MMA（624 个 block × 8 warp × 8 条链 × 20000 次迭代）。s4 每条 MMA 为 16384 ops，s8 与 f16 分别为 8192 ops 和 4096 ops。
- **每条 MMA 的耗时**：s4 为 66.059 ms / 7.99 亿 ≈ 0.083 ns，s8 为 22.327 ms / 7.99 亿 ≈ 0.028 ns，f16 为 0.028 ns。即 s4 单条 MMA 的耗时约为 s8 的 2.96 倍，而 ops 只多 1 倍。
- **比值**：s4/s8 = 0.676，s4/f16 = 1.369，s8/f16 = 2.025。s8 与 f16 的耗时几乎相同，因此 s8 的 TOPS 约为 f16 的 2 倍。
- **结论**：s4 的 MAC 吞吐低于 s8，且低于 f16 的 2 倍基准。int4 张量核在 sm_120 上没有带来算力收益，GEMM 采用 s8 MMA。选择 s8 后，MMA 本身相对 f16 有约 2 倍的余量，解包、scale 乘法和访存开销需要消耗少于这部分余量，GEMM 才能快于 f16 路径。
- **限制**：这是寄存器常驻、无访存、无解包的理想吞吐，不代表 GEMM 的实际速度。f16 的数据固定为 0.5 与 1.0，功耗与数据相关的降频可能影响结果，本次未单独测量。

DRAM 读带宽（当前读取核，未优化，**不作为上限使用**。warm 为 L2 命中，cold 为 512 MiB memset 之后的读取）：

| 形状（K×N） | 字节数 | warm GB/s | cold GB/s |
|---|---|---|---|
| lang qkvo 4096×4096 | 8,388,608 | 1515.3 | 512.0 |
| lang gate/up 4096×11008 | 22,544,384 | 2923.3 | 733.9 |
| lang down 11008×4096 | 22,544,384 | 2840.8 | 733.9 |
| vis qkvo 1024×1024 | 524,288 | 167.2 | 85.3 |
| vis fc1 1024×4096 | 2,097,152 | 580.0 | 256.0 |
| vis fc2 4096×1024 | 2,097,152 | 541.6 | 256.0 |
| peak 1 GiB | 1,073,741,824 | 1337.9 | 1242.4 |

解读：
- s4 不高于 s8，按通过标准 GEMM 改用 s8 MMA。
- 1 GiB cold 读取为 1242 GB/s，约为理论带宽的 89%，可作为参考上限。
- 小形状 cold 仅 85–734 GB/s。这主要是读取核本身的问题（每线程在途字节不足，加上 launch 开销），需先改进（第 11 节）。

### 10.2 独立旋转与共享旋转的误差对比

对比对象（同一批层、同一批激活，fp32 参考计算）：
- **A 独立旋转**：`Ŷ_A = Q(X T_a) · Q(W T_w)^T`。`T_a` 来自现有激活校准；`T_w` 对权重行（K 维分块）执行与激活相同的校准流程，独立搜索。
- **B 共享旋转**：`T_w = T_a`，`Ŷ_B = Q(X T_a) · Q(W T_a)^T`。
- **对照**：`Y_fp = X W^T`（参考）；`Y_W4A16 = X · Q(W)^T`（仅权重量化，作为误差下界参考）；`Y_cur`：现有 W4A4 伪量化路径的输出（当前实现）。

指标：
- 层输出相对误差 `||Ŷ − Y_fp|| / ||Y_fp||`，按层与模块类型汇总。
- A 的失配项范数 `||X (T_a T_w^T − I) W^T|| / ||Y_fp||`，用于解释 A 与 B 差异的来源。
- 权重 MSE 与激活 MSE（沿用 calibrate 的 report 字段，便于与现有结果对照）。

数据与层选择：
- 激活：`DEFAULT_CALIBRATION_PARQUET` 中的图像，用 `collect_linear_inputs` 采集。校准使用训练划分，误差统计使用验证划分（`split_train_validation`），避免同源。
- 层：vision、mm_proj、language 中的 q/k/v/o/gate/up/down 各取若干层，覆盖 K = 1024、4096、11008 等形状。

判定：
- B 与 A 的层输出误差相差很小（阈值待定，建议 ≤ 5%）：采用共享旋转，算子与校准更简单。
- B 明显差于 A：说明权重侧独立搜索旋转的收益大于失配代价，需要讨论保留独立旋转或做联合学习（第 9 节第 3 条）。
- A 明显差于 B：失配代价大于权重侧搜索的收益，采用共享旋转。

## 11. 当前状态与待办

### 11.1 当前状态（截至 2026-11-02）

- **产物**
  - `pipeline/runs/llava_w4a4_v2_asym_01`：非对称权重（`--weight-quant asym`），输出感知旋转目标，均匀采样。370 层，校准耗时 18608 s。
  - `pipeline/runs/llava_w4a4_v2_01`：对称权重，其余设置同上。370 层，耗时 18506 s。
  - `pipeline/runs/llava_w4a4_v2`：旧版 B（激活目标，采样有偏），仅作对照保留。
- **代码**：`w4a4_calibrate.py`、`w4a4_int_linear.py`、`w4a4_int_ref.py` 支持 `weight_quant`，默认 sym。非对称零点已融合进内核 `cuda_op/opt2/w4a4_int_sm120.cu`（见第 11.6 节）。
- **测试**：最新一轮（第 11.6 节）在 GPU 3 上运行 `test_w4a4_int_ops.py`、`test_w4a4_int_linear.py`、`test_w4a4_k_export.py`、`test_w4a4_asym_weight.py` 共 35 项，全部通过。
- **未提交**：新增文件（`w4a4_calibrate.py`、`tests/test_w4a4_asym_weight.py` 等）仍为 untracked；未收到提交请求。
- **v1 路径**：本轮未修改 v1 代码，但未对 v1 重新做加载或推理验证。

### 11.2 产物与评测结果

**校准（层输出相对 MSE，370 层，`calibration_report.json`）**

| 产物 | 权重量化 | 均值 | 最大 |
|---|---|---|---|
| `llava_w4a4_v2`（旧版 B） | 对称 | 0.0113 | 0.0460 |
| `llava_w4a4_v2_01` | 对称 | 0.01107 | 0.04648 |
| `llava_w4a4_v2_asym_01` | 非对称 | 0.01018 | 0.04083 |

非对称相对对称：均值 −8%，最大 −12%。

**端到端留出评测（flickr30k test-00001 前 128 张，greedy，max_new_tokens=32，参考 fp16）**

| 变体 | 首 token top-1 一致 | 首步 logits 余弦（均值） | 答案完全一致 | 公共前缀比例（均值） |
|---|---|---|---|---|
| `v1_fakequant`（`runs/llava_w4a4_v1`） | 128/128 | 0.99578 | 4/128 | 0.369 |
| 旧版 B（`runs/llava_w4a4_v2`） | 128/128 | 0.99582 | 1/128 | 0.325 |
| `llava_w4a4_v2_01`（对称） | 128/128 | 0.99606 | 9/128 | 0.422 |
| `llava_w4a4_v2_asym_01`（非对称） | 128/128 | 0.99652 | 11/128 | 0.447 |

- 非对称在四项指标上都略高于对称，但完全一致的答案只多 2 题，128 个样本下不显著。
- 结果文件：`pipeline/runs/dev/w4a4_v2/eval/w4a4_int_eval_w4a4_int_20261102_105447.json`，日志 `pipeline/runs/dev/w4a4_v2/eval/eval_asym_01_20261102_105446.log`。

### 11.3 推理检查（`stage2_w4a4_v2_infer.py`，非对称全量产物）

- 命令：`CUDA_VISIBLE_DEVICES=3 nohup python -u pipeline/stage2_w4a4_v2_infer.py --model-dir /home/ecnu01/workspace/sure_quant/pipeline/runs/llava_w4a4_v2_asym_01 --output-json <json> > <log> 2>&1 &`
- 日志：`pipeline/runs/dev/w4a4_v2/infer/infer_llava_w4a4_v2_asym_01_20261102_105423.log`
- 生成结果 JSON：`pipeline/runs/dev/w4a4_v2/infer/infer_llava_w4a4_v2_asym_01_20261102_105423.json`
- 结果：370 个量化线性层全部来自产物，模型加载 3.3 s；2 张样例图生成 4.7 s；输出连贯，内容与对称版本一致（小猫、两只狗）。日志中的 processor 提示为既有警告，不影响推理。
- 对照：对称版本日志 `pipeline/runs/dev/w4a4_v2/infer/stage2_infer_llava_w4a4_v2_01.log`。

### 11.4 待办（按优先级）
1. **精度判定：已通过。** 依据 11.2 的留出评测，非对称的首 token top-1 一致 128/128，答案完全一致 11/128（greedy 生成在约三分之一处分叉）。按用户确认，精度已达标。
2. **激活 clip 网格下界被选中**：激活 clip 0.8 为网格下界，非对称 303/370 层、对称 273/370 层选中该值。候选：扩展网格至 0.6–0.8（审查第 3 项）。
3. **权重 GPTQ 式取整**（审查第 1 项）：未做。权重取整误差是误差的主项（误差分解见 optimize-w4a4-261029.md）。
4. **组级激活量化器**（第 3.4 节）：未做，q/k/v 与 gate/up 仍各自量化激活。
5. **MME 全量**：非对称产物未运行。命令（仅供执行，未运行）：`CUDA_VISIBLE_DEVICES=3 nohup python -u pipeline/bench/mme_bench.py --model-dir /home/ecnu01/workspace/sure_quant/pipeline/runs/llava_w4a4_v2_asym_01 > /home/ecnu01/workspace/sure_quant/pipeline/runs/bench/mme_llava_w4a4_v2_asym_01.log 2>&1 &`
6. **GEMV 未达到 90% 目标**：融合零点与 int16 窗口和后，GEMV 与改动前持平（sym 为 0.95x–1.04x），未加速。M=1 的 cold 带宽占比为 qkvo 80%、gate_up 82%、down 84%。非对称多数点比对称慢 1–3 us。候选：增加每 SM 的并行度（每 CTA 更少行或 split-K），将零点与 scale 合并为一次加载。
7. **GEMM 优于 f16 未全部达成**：六个点中五个 s8 快于 f16，down M=64 仍慢（0.85x，见第 11.6 节）。候选：BN=32 或 split-K 提高该形状的并行度。
8. **端到端生成性能**（generate、graph 两种模式）：未测。

### 11.5 已完成

- 输出感知旋转目标（审查第 2 项），见 w4a4_v2 优化实践 §1。
- 采样偏差修正（审查第 4 项），见 §2。
- 非对称权重量化：开发、单元测试、冒烟校准、全量校准、推理检查、留出评测，见"w4a4_v2 非对称权重量化（开发与测试）"节。
- 非对称训练用权重 clip：pilot 选定 0.9，并以 0.9 全量重校准（见第 11.6 节）。
- 非对称零点融合进内核，取代 Python 侧 fp32 修正 `weight_zero_scale`；零点缓冲由 fp32 改为 int8。
- 激活窗口和 WS 改为 int16，中间张量减半；GEMM 改为双阶段共享内存流水线。
- GEMV 窗口和回归（smem 读 WS 时慢 3%–24%）已修复，改回 dp4a 现场计算。
- 日志分类目录，见 11.1 与第 1 节"日志输出目录"。

### 11.6 任务 2、3 的开发与测试（2026-11-02）

**目标**
- 任务 2：解决 11.4 原第 2 条，非对称训练用权重 clip 与导出不一致。
- 任务 3：分析 GEMV/GEMM 优化是否需要修改校准量化代码（`pipeline/component`，对称与非对称）；若不需要，优化 w4a4_v2 的推理时延与显存占用。

#### 任务 2：训练用权重 clip 的选择

**问题**：asym_01 以 0.85 训练，但导出时权重 clip 为 0.9（217 层）、0.95（143 层）、1.0（1 层），仅 9 层选中 0.85。

**方法**：`pipeline/bench/w4a4_train_clip_pilot.py` 在 LLaVA 线性层中等间隔抽取 12 层（vision 与 language 混合），对训练用 clip 0.85 / 0.9 / 0.95 各运行一次 `search_layer`。校准超参、采样与训练/验证划分与全量相同，比较导出后的层输出相对 MSE。

- 结果文件：`pipeline/runs/dev/w4a4_v2/calibrate/train_clip_pilot_20261102_122653.json`，日志 `pipeline/runs/dev/w4a4_v2/calibrate/pilot_train_clip_20261102_115640.log`。

| 训练用权重 clip | 12 层均值（层输出相对 MSE） | 相对 0.85 |
|---|---|---|
| 0.85 | 0.0091536 | — |
| 0.9 | 0.0091419 | −0.13% |
| 0.95 | 0.0092819 | +1.4% |

逐层结果：

| 层 | 0.85 | 0.9 | 0.95 | 导出选中 clip（0.85 / 0.9 / 0.95） |
|---|---|---|---|---|
| vision L0 self_attn.k_proj | 0.00161 | 0.00163 | 0.00171 | 0.95 / 0.95 / 0.95 |
| vision L5 mlp.fc1 | 0.00334 | 0.00332 | 0.00334 | 0.95 / 0.95 / 0.95 |
| vision L11 self_attn.v_proj | 0.01617 | 0.01622 | 0.01646 | 0.95 / 0.95 / 0.95 |
| vision L16 mlp.fc2 | 0.01441 | 0.01423 | 0.01469 | 0.9 / 0.9 / 0.95 |
| vision L22 self_attn.q_proj | 0.00073 | 0.00073 | 0.00075 | 0.95 / 0.95 / 1.0 |
| language L3 self_attn.k_proj | 0.00166 | 0.00164 | 0.00165 | 0.95 / 0.95 / 0.95 |
| language L7 mlp.down_proj | 0.01266 | 0.01259 | 0.01277 | 0.9 / 0.9 / 0.95 |
| language L12 mlp.up_proj | 0.01452 | 0.01455 | 0.01466 | 0.9 / 0.9 / 0.95 |
| language L17 self_attn.o_proj | 0.01588 | 0.01599 | 0.01615 | 0.9 / 0.9 / 0.95 |
| language L22 self_attn.v_proj | 0.01950 | 0.01947 | 0.01973 | 0.9 / 0.9 / 0.95 |
| language L27 self_attn.q_proj | 0.00453 | 0.00452 | 0.00454 | 0.9 / 0.95 / 0.95 |
| language L31 mlp.down_proj | 0.00484 | 0.00483 | 0.00493 | 0.9 / 0.9 / 0.95 |

- 0.9 在 7 层最优，0.85 在 4 层最优，1 层持平。0.9 与 0.85 的差距在 0.1% 量级，选择 0.9 的依据是均值略低，且与导出分布（多数层选 0.9–0.95）更一致。0.95 的均值更差。
- **已知局限**：pilot 的 0.85 列与 `calibration_report.json` 的逐层值不完全一致（约 ±1%–10%，例如 vision L0 k_proj：pilot 0.00161，报告 0.00183），原因未定位（推测与 RNG 状态或采样顺序有关，未验证）。同一 pilot 内三个 clip 的比较是成对的，结论有效；但不能把 pilot 绝对值与报告直接对比。

**全量重校准**（`--train-weight-clip 0.9`，输出 `pipeline/runs/llava_w4a4_v2_asym_02`，约 5 h）：
- 命令：`CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. setsid nohup python -u stage1_w4a4_v2_calibrate.py --weight-quant asym --train-weight-clip 0.9 --output-dir runs/llava_w4a4_v2_asym_02 > runs/dev/w4a4_v2/calibrate/calibrate_llava_w4a4_v2_asym_02_20261102_123640.log 2>&1 < /dev/null &`（工作目录 `pipeline/`）
- 结果（`runs/llava_w4a4_v2_asym_02/calibration_report.json`，370 层）：层输出相对 MSE 均值 0.0101771（asym_01 为 0.0101760，持平，+0.01%）；最大 0.04051（asym_01 为 0.04083，−0.8%）。
- 结论：pilot 中 0.9 比 0.85 低 0.13%，全量未复现（均值无变化）。按全量结果，训练用 clip 改为 0.9 的收益可忽略，但保留以与导出分布一致。
- 留出评测（128 张）未对 asym_02 运行，见 #### 任务 4 末尾的待办。

#### 任务 3：GEMV/GEMM 与校准代码

**结论：不需要修改校准或导出代码。** 内核需要的全部输入（int8 激活码、fp32 块 scale、每 32 列窗口和、偏移二进制 nibble 权重、fp16 权重 scale）都已由现有激活路径和产物给出。非对称只额外需要一个 int8 零点 [N, K/128]，产物中已存在。因此改动只限运行时：内核、`w4a4_int_ops.py`、`w4a4_int_linear.py`、bench 与测试。`w4a4_calibrate.py`、`w4a4_int_ref.py` 与导出逻辑未改动。

**代码改动**（`cuda_op/opt2/w4a4_int_sm120.cu`，Python 侧同步）
- 非对称零点融合进内核：GEMV 与 GEMM 均为 `template <bool ASYM>`，块累加时减去 (8 + zw)·S_b。取代 Python 侧 fp32 修正 `weight_zero_scale`，`W4A4IntLinear` 不再注册该缓冲。零点为可选 int8 [N, K/128]。
- 激活输出的窗口和 WS 由 int32 改为 int16，中间张量减半。
- GEMM：共享内存双阶段（sA、sB、sS、sBS、sW、sZ 各两份），寄存器预取下一 k 块，每个 k 块一次 `__syncthreads`。
- GEMV：窗口和曾改为从 smem 读取 int16 WS，性能回归（sym 为旧版的 0.76x–0.97x）。已改回 dp4a 现场计算，回到改动前水平，同时保留 ASYM 模板与融合零点。
- Python：`act_quant_int4` 返回 int16 WS；`w4a4_gemv(q, s, packed, scale, zero=None)` 不再需要 WS；`w4a4_gemm` 与 `w4a4_matmul` 保留 WS 参数。

**测试**
- `CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python -m pytest tests/test_w4a4_int_ops.py tests/test_w4a4_int_linear.py tests/test_w4a4_k_export.py tests/test_w4a4_asym_weight.py -q`：35 项全部通过（最终版本，日志 `pipeline/runs/dev/w4a4_v2/smoke/pytest_gemv_revert_20261102_123327.log`；GEMV 回退前的同组测试日志 `pytest_int_kernels_20261102_120556.log` 同为 35 项通过）。
- 新增 `test_zero_point_kernels_match_oracle`：非对称 GEMV（M=1、8）与 GEMM（M=64）对 fp64 参考的相对误差 < 2e-3。
- 覆盖：码范围与窗口和一致性、激活量化与参考的码差异（< 1e-3，且差值 ≤ 1）、GEMV 与 GEMM 在 sym/asym 下的数值正确性。

**显存**（`pipeline/bench/w4a4_memory_footprint.py`，结果 `pipeline/runs/dev/w4a4_v2/probe/memory_footprint_20261102_120800.json`，单层权重相关 buffer，含 act_signs 与 act_ang）

| 层 | sym | asym（现） | asym（旧，fp32 零点） |
|---|---|---|---|
| qkvo 4096×4096 | 8,781,824 B | 8,912,896 B（+1.5%） | 9,306,112 B（+6.0%） |
| gate_up 11008×4096 | 23,379,968 B | 23,732,224 B（+1.5%） | 24,788,992 B（+6.0%） |
| down 4096×11008 | 23,601,152 B | 23,953,408 B（+1.5%） | 25,010,176 B（+6.0%） |

- 旧布局的数值为解析计算（同一公式按 fp32 零点计入），未实际构造。
- 激活 WS 的临时张量（M=600）：qkvo 由 307,200 B 降为 153,600 B，down 由 825,600 B 降为 412,800 B。

**时延**（同一计时协议：每次计时前 512 MiB L2 刷新，CUDA Graph 回放，cudaEvent 计时，30 次取中位数；cold 带宽上限 qkvo 528 GB/s、gate_up/down 709.5 GB/s）

GEMV，中位数 us（占 cold 上限的百分比）。旧结果 `pipeline/runs/dev/w4a4_v2/probe/w4a4_gemv_graph_20261102_115607.json`，新结果 sym `..._123459.json`、asym `..._123503.json`，日志 `pipeline/runs/dev/w4a4_v2/probe/gemv_{sym,asym}_revert_20261102_123457.log`。

| 形状 | M | 旧 sym | 新 sym | 新 asym |
|---|---|---|---|---|
| qkvo 4096×4096 | 1 | 19.5（84.2%） | 20.5（80.0%） | 22.5（73.8%） |
| qkvo | 4 | 22.5（72.7%） | 22.5（72.7%） | 23.6（70.6%） |
| qkvo | 8 | 27.6（59.3%） | 26.6（61.6%） | 25.6（65.0%） |
| gate_up 11008×4096 | 1 | 38.9（84.3%） | 39.9（82.1%） | 39.2（84.9%） |
| gate_up | 4 | 44.0（74.5%） | 43.0（76.2%） | 43.3（76.8%） |
| gate_up | 8 | 51.4（63.7%） | 50.5（64.9%） | 52.2（63.7%） |
| down 4096×11008 | 1 | 38.9（84.2%） | 38.9（84.2%） | 40.2（82.7%） |
| down | 4 | 42.0（78.0%） | 42.0（78.0%） | 44.0（75.5%） |
| down | 8 | 59.6（54.9%） | 58.7（55.8%） | 61.4（54.1%） |

- GEMV 与改动前持平（sym 为 0.95x–1.04x），未达到加速目标。asym 多数点比 sym 慢约 1–3 us（qkvo M=1 为 22.5 对 20.5）。
- 90% 带宽目标未达成（见 11.4 第 6 条）。

GEMM，中位数 us。f16 为 `w4a16_f16_us`（同一形状的 f16 GEMM 基线）。旧 s8 `pipeline/runs/dev/w4a4_v2/probe/w4a4_gemm_vs_f16_20261102_115616.json`；新 sym `..._123139.json`，新 asym `..._123142.json`；日志 `pipeline/runs/dev/w4a4_v2/probe/gemm_{sym,asym}_20261102_123129.log`。

| 形状 | M | f16 | s8 旧 | s8 新 sym | s8 新 asym | 新 sym/f16 | 新 asym/f16 |
|---|---|---|---|---|---|---|---|
| qkvo 4096×4096 | 64 | 57.3 | 129.3 | 52.2 | 53.6 | 1.10x | 1.05x |
| qkvo | 200 | 98.6 | 133.3 | 70.0 | 72.0 | 1.41x | 1.38x |
| gate_up 11008×4096 | 64 | 110.9 | 143.6 | 88.4 | 90.4 | 1.25x | 1.23x |
| gate_up | 200 | 239.9 | 153.9 | 147.7 | 156.0 | 1.62x | 1.54x |
| down 4096×11008 | 64 | 115.0 | 334.0 | 135.5 | 138.2 | 0.85x | 0.83x |
| down | 200 | 224.3 | 308.2 | 152.6 | 161.8 | 1.47x | 1.39x |

- GEMM 相对旧版大幅提速（qkvo M=64 为 2.5x，down M=64 为 2.5x），六个点中五个快于 f16。down M=64 仍慢于 f16（0.85x）。
- sym 与 asym 的 GEMM 时延接近（asym 多 2%–6%）。

**总结**：显存（非对称 buffer +6.0% → +1.5%，WS 临时张量减半）与 GEMM 时延（五个形状点快于 f16）已改善。GEMV 时延未改善，是剩余的主要瓶颈。

#### 任务 4：推理时延与显存（asym_02）

**结论**：decode 改为静态 KV cache + CUDA Graph 后，每 token 墙钟时延由 13.59 ms 降到 7.13 ms（1.91x），GPU 时间基本不变（6.75 ms）。瓶颈由 CPU 启动开销转为 GEMV 的访存效率。显存峰值未降低，仍为 4442 MiB，图模式比 eager 高约 87 MiB。

**端到端（asym_02，第一张样例图，greedy，64 个新 token，GPU 3）**

计时协议同 `bench/w4a4_v2_e2e_profile.py`：decode 时延 = (T(64) − T(1)) / 63；profiler 统计为 decode 每 token 的 kernel 数与 CUDA 时间。

| 路径 | decode 墙钟 ms/token | decode CUDA ms/token | kernel 数/token | 峰值 MiB | prefill ms |
|---|---|---|---|---|---|
| eager `generate`（动态 cache） | 13.59 | 6.20 | 1181 | 4355.5 | 61.9 |
| 图模式 `generate_graphed`（静态 cache + CUDA Graph） | 7.13 | 6.75 | 1180 | 4441.7 | 64.0 |

- 结果文件：`pipeline/runs/dev/w4a4_v2/probe/e2e_w4a4_int_20261102_233100.json`（eager），`e2e_w4a4_int_graph_20261102_233946.json`（图模式，最终版，含 `tokens_check`）。另一次图模式运行（`..._233348.json`）为 7.02 ms/token，峰值 4442.1 MiB，token 与最终版一致。
- 权重驻留 3985.1 MiB，两条路径一致。

**GEMV 瓶颈分析**（图模式，每 token 的 CUDA 时间分布）

| kernel | µs/token | 次数/token |
|---|---|---|
| GEMV（w4a4 int） | 3459 | 231 |
| fmha（decode 注意力） | 1403 | 33 |
| act_rotate_quant | 482 | 231 |
| 其余小 kernel（elementwise、rmsnorm、lm_head、cat、index 等） | 约 1400 | — |

- 权重访存量：每 token 3.43 GB。GEMV 时间 3.46 ms，有效带宽约 0.99 TB/s。本机实测设备读带宽约 1.34 TB/s，拷贝约 1.28 TB/s，GEMV 约为读峰值的 75%。
- 按形状：N=4096 的 qkvo 与 down 约 860 GB/s（256 个 CTA 需两轮调度，尾部效应明显）；gate_up（N=11008）约 1057 GB/s。
- `bench/w4a4_gemv_timing.py` 的 cold 带宽上限（qkvo 528 GB/s、gate_up/down 709.5 GB/s）偏悲观：512 MiB 刷新会在 L2 留下脏行，不宜作为 GEMV 目标。
- 剩余空间：GEMV 约 0.3–0.5 ms/token（需要持久化或软件流水线内核，难度高）；decode 注意力（fmha 1.4 ms，理想约 0.3 ms）约 1 ms/token，需要 flash-decoding 式内核。

**显存分解**（峰值 4442 MiB）
- 权重 3985 MiB（运行时实测）。
- 静态 KV cache 约 328 MiB（按 prompt + 64 预分配，对应 657 个位置）。
- 其余瞬时张量约 130 MiB（由峰值减去以上两项推算）。
- `prefill` 增加 `num_logits_to_keep=1`（`component/decode.py`），峰值 4442.1 → 4441.7 MiB，prefill 64.2 → 64.0 ms，prefill 只保留最后一个位置的 logits。
- 权重已接近下限。在不改变稠密部分的前提下，只能通过量化更多层或缩短 cache 降低显存，本轮未做。

**已尝试并拒绝**
- GEMV 去掉 smem 暂存（直接 `__ldg` 读 q 与 scale）：M=1 持平，M=4/8 最慢降到 0.59x。已恢复为暂存版本，恢复后的最终测试通过（见下文测试节）。
- 批量 1 decode 改用 eager 数学注意力：快 0.46 ms，但峰值 +107 MiB，且 token 与参考不同。拒绝。
- 通过 `_from_config(attn_implementation=...)` 或修改 `config._attn_implementation` 切换注意力实现：无效，transformers 4.47.1 下注意力类在构造时固定为 `LlamaSdpaAttention`。未采用。

**数值一致性**
- 图模式与参考 static-cache eager 路径逐 bit 一致。
- static cache 的 fp16 注意力与动态 cache 的 `generate` 不同，因此 greedy token 在该图第 25 个位置分叉（属于数值差异，不是图回放错误）。
- 推理脚本 `stage2_w4a4_v2_infer.py` 新增 `--decode {graph,generate}`（默认 `graph`）。两张样例图的答案与 `generate` 在第 104 与第 172 个字符分叉。两者都连贯，内容一致，但不逐字相同。
  - 结果：`runs/dev/w4a4_v2/infer/asym_02_infer_graph.json`、`asym_02_infer_generate.json`。

**推理耗时与异常值**
- `generate` 2 张图 3.1 s，重跑 3.1 s，输出完全一致。
- 图模式首次运行的生成耗时为 77.5 s，重跑为 2.2 s，输出一致（`asym_02_infer_graph_rerun.log`）。首次的慢运行判断为一次性开销，未定位原因。端到端 profile 的数值不受影响。

**测试**
- `CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python -m pytest tests/test_w4a4_int_ops.py tests/test_w4a4_int_linear.py tests/test_w4a4_k_export.py tests/test_w4a4_asym_weight.py tests/test_decode.py -q`：39 项全部通过（日志 `runs/dev/w4a4_v2/smoke/pytest_final_20261102.log`）。

**待办**
- asym_02 的 128 张留出评测未运行。与 asym_01 的对比仍需完成，并应在本节补充结果。
- 显存与时延的其余空间（GEMV 持久化内核、flash-decoding 注意力）未做，属于后续工作。

**注意：旧段落的更正**
- 第 “非对称权重量化（开发与测试）” 节的 §1、§2 描述的内核外 fp32 修正与 `weight_zero_scale` 已被上述融合内核取代，仅作历史记录。
- 该节 §3 的测试计数（14 项）为当时数值，最新为 35 项（见上）。

**评测与推理（asym_02）**：推理已完成（见任务 4），留出评测未运行。
- 推理：`stage2_w4a4_v2_infer.py` 图模式与 generate 模式均可运行，两张样例图答案连贯（结果见任务 4）。
- 待办：`bench/w4a4_int_eval.py`（128 张留出，结果写入 `pipeline/runs/dev/w4a4_v2/eval/`），与 asym_01 对比（首 token 一致 128/128，答案完全一致 11/128，公共前缀均值 0.4473）。

**MME 全量**：未运行，仅提供命令（见第 11.4 节第 5 条）。

---

## w4a4_v2 当前超参

适用产物：

| 产物 | 权重量化 | 训练用权重 clip | 状态 |
|---|---|---|---|
| `llava_w4a4_v2_01` | 对称 int4 | 0.85 | 完成 |
| `llava_w4a4_v2_asym_01` | 非对称 int4（零点） | 0.85 | 完成，已部署 |
| `llava_w4a4_v2_asym_02` | 非对称 int4（零点） | 0.9 | 校准进行中，完成后补充分布与评测 |

除 `--weight-quant` 与 `--train-weight-clip` 外，三者参数相同（已核对 `calibration_report.json` 中的 trial 与权重 clip 网格）。

- 日志：`pipeline/runs/dev/w4a4_v2/calibrate/calibrate_llava_w4a4_v2_01.log`、`calibrate_llava_w4a4_v2_asym_01.log`、`calibrate_llava_w4a4_v2_asym_02_20261102_123640.log`
- 产物：`pipeline/runs/llava_w4a4_v2_01`、`pipeline/runs/llava_w4a4_v2_asym_01`

**数据与采样**

| 项 | 值 | 对应参数 |
|---|---|---|
| 校准图 | flickr30k test-00000，前 128 张 | `--calib-parquet`，`--calibration-samples 128` |
| 采样 | 每层 1024 个向量，跨所有图均匀采样（bottom-k） | `--max-vectors-per-layer 1024` |
| 训练/验证划分 | 验证 20%，seed 42 | `--validation-fraction 0.2`，`--seed 42` |
| prompt | `Please describe this image.` | `--prompt` |
| 量化层 | vision、mm_proj、language 全部 Linear（in/out 为 128 的倍数） | `--quantize-*` 默认 True |

**量化格式（与 v2 一致，未改）**

- 布局 `k128_int4_v2`，共享旋转，块大小 128，int4 对称（QMAX 7，QMIN −8）
- 权重 RTN 取整，激活按 token 与块动态取 scale
- `EPS` 1e-8，`WEIGHT_SCALE_MIN` 1e-4

**旋转拟合（输出感知目标，每层一次 Adam，全批量）**

| 超参 | 值 | 对应参数 |
|---|---|---|
| 目标 | 层输出相对 MSE（STE 伪量化） | `--rotation-objective output` |
| 训练用权重 clip | 01 与 asym_01 为 0.85，asym_02 为 0.9；只用于旋转拟合，导出时的权重 clip 另行搜索 | `--train-weight-clip` |
| 优化步数 | 200 | `--calibration-steps 200` |
| 学习率 | 0.005 | `--calibration-lr 0.005` |
| λ_rec（输出项） | 10.0 | `--lambda-rec-grid 10` |
| λ_dk（DKoleo） | 0.8 | `--lambda-dk-grid 0.8` |
| λ_bal（均衡） | 0.0 | `--lambda-bal-grid 0` |
| λ_range（范围） | 0.01 | `--lambda-range-grid 0.01` |
| DKoleo 采样数 | 1024 | `--dk-sample-size 1024` |
| 拟合批大小 | 128 | `--calibration-batch-size 128` |
| 初始化 | θ = 0（恒等），Hadamard 符号按 seed 随机 | — |

**搜索（`search_layer`，`component/w4a4_calibrate.py`）**

- 旋转 trial：1 个，即上表单点。
- 激活 clip：网格 `ACTIVATION_CLIP_GRID` = 0.8 / 0.85 / 0.9 / 0.95 / 1.0（`--activation-clip-grid`）。先以 clip 0.9 拟合得到基准旋转，再对其余 4 个值各重拟合一次，每层共 5 次拟合。
- 权重 clip：网格 `WEIGHT_CLIP_GRID` = 0.8 / 0.85 / 0.9 / 0.95 / 1.0。对每次拟合的结果事后枚举，不重拟合。
- 联合选择：5 次拟合 × 5 个权重 clip = 25 组组合，取验证集层输出相对 MSE 最小者；导出该组的 `act_clip` 与 `weight_clip`。
- 选择指标：验证集上的层输出相对 MSE（`output_rel_mse`）。

**权重与激活 clip：作用与设置**

clip 是量化前对每个 128 块动态范围的缩放系数，取值 (0, 1]。量化步长由块内最大绝对值乘以 clip 决定，超出该范围的元素饱和到边界码值（对称路径为 ±7 或 −8）。clip 只会缩小范围，不会放大。

- 激活 clip（`act_clip`，逐 token、逐块动态）：scale = clip × amax / 7，码值 q = clamp(round(z / scale), −8, 7)，z 为旋转后的激活。推理时作为 `act_quant_int4` 的参数传入，内核无额外开销。
- 权重 clip（`weight_clip`，逐输出行、逐块静态）：
  - 对称：scale = clip × amax / 7，以 fp16 存储。
  - 非对称：lo = min(clip × min, 0)，hi = max(clip × max, 0)，scale = (hi − lo) / 15，零点 zu = round(−lo / scale)。两端同时收缩。导出时 scale 与零点都已写入产物，推理内核只做零点修正。

clip 的作用是在两种误差之间折中：

- clip 变小：步长变小，块内主体数值的分辨率提高；但超过 clip × amax 的离群值被截断，截断误差增大。
- clip = 1.0：不截断，离群值无误差，但步长最大，主体数值分辨率最低。
- 最优值取决于分布形状，本产物中的实际选择见下表：激活偏向较小的 clip（0.8 为主），权重偏向 0.85–0.95。
- 激活 clip 影响所有下游输出，权重 clip 影响整个输出通道，因此两者以层输出误差联合选择，而不是各自最小化张量误差。

**选中的 clip 分布（每层 370 层，取自 `calibration_report.json`）**

| 产物 | 激活 clip（层数） | 权重 clip（层数） |
|---|---|---|
| `llava_w4a4_v2_01`（对称） | 0.8: 273，0.85: 88，0.9: 6，0.95: 3 | 0.8: 4，0.85: 357，0.9: 9 |
| `llava_w4a4_v2_asym_01`（非对称） | 0.8: 303，0.85: 59，0.9: 6，0.95: 1，1.0: 1 | 0.85: 9，0.9: 217，0.95: 143，1.0: 1 |

观察与问题：

- 激活 clip 在两个产物中约 74%–82% 的层落在网格下界 0.8。这说明最优值可能低于 0.8，网格下界偏高。这是第 11.4 节第 2 条"激活 clip 网格下界被选中"的依据，候选方案为扩展网格至 0.6–0.8，尚未验证。
- 对称路径的权重 clip 与训练用 0.85 基本一致（357/370），训练与导出匹配。
- 非对称 asym_01 的权重 clip 有 360/370 层位于 0.9–0.95，高于训练用的 0.85。旋转是在 0.85 的量化器下拟合的，导出时却用另一组 clip，两者不一致，这就是第 11.6 节任务 2 的问题。asym_02 将训练用权重 clip 改为 0.9，在 train-clip 试点中选定（均值最低，7 层最优）。
- 训练伪量化与导出的数值差异：对称训练路径（`_fake_quant_ste`）不做 fp16 舍入，导出做舍入；非对称训练路径做了舍入。fp16 相对误差不超过约 5×10⁻⁴，可忽略。

**旧网格（已弃用的默认值）**

steps [200]，lr [0.001, 0.005]，clip [0.9]，λ_rec [1, 2]，λ_dk [0.8, 1.2, 1.5]，λ_bal [0, 0.1]，λ_range [0.01]，共 24 个 trial。

**为何当前 trial 为 1**

- 这是默认值改为单点的直接结果，不是网格搜索被跳过。
- 改动原因：24 个 trial 乘以 5 次激活 clip 拟合，每层耗时约为现在的 24 倍。
- 依据有限：探针只比较了 lr {0.001, 0.005} 与 λ_rec {1, 10, 100}，且 λ_dk=0.8、λ_bal=0 固定。
- 探针结果（留出层输出相对 MSE，相对激活基线）：λ_rec=10 在 3 层中均优于基线（L0 −9.3%，L10 −4.2%，视觉 L3 −4.3%）；λ_rec=100 在 L10、视觉 L3 上更优（−4.9%、−6.3%），在 L0 上较差（−4.0%）。当前选择 10 偏向稳健，但未必是最优。
- 未在输出目标下测试的维度：λ_dk、λ_bal、λ_range、优化步数。这些维度的网格已从默认值中移除。

**耗时（探针实测，单层，含 5 次激活 clip 拟合）**

- vision 层约 10 s，4096 输入的 LM 层约 41 s，`down_proj`（11008 输入）约 128 s。
- 全部 370 层的估计约 5 小时（未在完整运行中测量）。

## w4a4_v2 优化实践

本节记录 w4a4_v2 校准的两项修改：（1）旋转拟合改为输出感知目标；（2）修正激活采样偏差。权重仍为 RTN，未引入 GPTQ。超参见上一节。

### 1. 校准目标函数

v2 校准分两步：每层拟合共享旋转 R（Hadamard 符号固定，Givens 角 θ 可学），再事后搜索激活 clip 与权重 clip。共享旋转下，权重码为 Q(RW)，激活为 Q(Rx)，整数 GEMM 的结果近似 xWᵀ。

**原目标**（`train/calibrate_rotations.py:calibrate_rotation`，经 `component/calibrate.py:_quiet_calibrate` 调用）

- L_old = λ_rec · mean((x_blk − x̂_blk)²) + λ_dk · DKoleo(z) + λ_bal · balance(z) + λ_range · range(z)
- 其中 x̂_blk = R⁻¹ Q(z)，z = Rx。R 为正交变换，因此重构项等价于旋转空间内的激活量化误差 mean((z − Q(z))²)。
- 该项不含权重。每步从训练集中随机抽取 128 个向量作为 mini-batch。

**输出感知目标**（`component/w4a4_calibrate.py:_output_terms`、`_fit_output`）

- L_out = mean((Q(Rx)·Q(RW)ᵀ − xWᵀ)²) / mean((xWᵀ)²)
- L = λ_rec · L_out + λ_dk · DKoleo(z) + λ_bal · balance(z) + λ_range · range(z)
- Q 为对称 int4、每 128 块动态 scale，与推理内核一致。激活 clip 取 trial 值，权重 clip 固定（01 与 asym_01 为 0.85，asym_02 为 0.9），仅用于拟合，导出时单独搜索。
- 反传采用直通估计器（STE）：round 的梯度视为恒等，scale 由 detached 的 amax 计算。
- 每步使用训练集全部向量（约 819 个），用 Adam 优化 θ，步数与学习率见上一节。
- 选择准则不变：验证集上的层输出相对 MSE（`search_layer` 中的 `consider`，两种目标共用）。

**区别**

| 项 | 原目标 | 输出感知目标 |
|---|---|---|
| 优化对象 | 旋转空间内的激活重构误差 | 层输出 xWᵀ 的误差 |
| 是否包含权重 | 否 | 是，权重按 Q(RW) 量化 |
| 误差耦合 | 激活误差与权重误差彼此独立 | 计入两者的交叉项 |
| 归一化 | 绝对 MSE，依赖激活幅值 | 除以输出能量，可跨层比较 |
| 每步数据 | 128 个向量的随机 mini-batch | 训练集全部向量 |
| 正则项 | DKoleo、balance、range（作用于 z） | 相同 |
| λ_rec 量级 | 1–2 | 10，按相对 MSE 重新标定 |

动机：共享旋转下，输出误差由激活误差与权重误差共同决定。原目标只优化激活侧，因此 θ 不感知 RTN 权重取整误差，而该误差是误差分解中的主项。输出感知目标让 θ 同时对两侧误差负责，但不改变量化格式与内核。

### 2. 采样偏差修正

- 原采样器 `collect_linear_inputs` 每张图后对缓冲区重新子采样，导致最后约 8 张图占据约 97% 的样本。
- 新采样器 `collect_linear_inputs_uniform`（`component/data.py`）为每个向量分配 i.i.d. 随机键，保留最小的 1024 个键（bottom-k），等价于跨全部校准图的均匀采样。
- 该修正属于正确性修正。对留出误差的影响较小，见第 1 节"校准代码审查结果"第 4 项。
- v1 仍使用旧采样器与旧目标，相关代码未改动。

### 3. 代码改动

- `pipeline/component/data.py`：新增 `merge_bottom_k`、`collect_linear_inputs_uniform`，已有函数未改。
- `pipeline/component/w4a4_calibrate.py`（新文件，尚未纳入 git）：新增 `_fake_quant_ste`、`_output_terms`、`_fit_output`；`_fit_activation` 按 `objective` 分派；`search_layer` 与 `run_calibration_k` 增加 `objective`、`train_weight_clip` 参数。
- `pipeline/stage1_w4a4_v2_calibrate.py`：新增 `--rotation-objective {output,activation}`（默认 output，`activation` 保留旧拟合路径用于对照）与 `--train-weight-clip`（默认 0.85）；默认网格改为单点。
- `pipeline/bench/w4a4_v2_objective_probe.py`（新文件）：层级留出探针，仅用于分析，不写产物。
- `pipeline/tests/test_w4a4_output_objective.py`（新文件）：CPU 单元测试，覆盖 STE 量化与参考实现的一致性、梯度、输出损失与参考整数 GEMM 的一致性、拟合能降低输出误差、采样覆盖与 bottom-k 语义。

### 4. 路线图对照

- 第 2 项（旋转目标与层输出无关）：已实现，即本节的输出感知目标。
- 第 4 项（采样偏差）：已修正，即本节第 2 部分。
- 第 1 项（权重 GPTQ 式取整）：未做，按要求暂不引入，仍为 RTN。
- 其余项（prompt 覆盖、逐块校准）：未做。

### 5. 运行命令

- 校准（已完成，产物 `pipeline/runs/llava_w4a4_v2_01`，耗时 18506 s）：
  `CUDA_VISIBLE_DEVICES=3 python -u pipeline/stage1_w4a4_v2_calibrate.py --output-dir /home/ecnu01/workspace/sure_quant/pipeline/runs/llava_w4a4_v2_01`，日志 `pipeline/runs/dev/w4a4_v2/calibrate/calibrate_llava_w4a4_v2_01.log`
- MME 全量（未执行，仅供参考）：
  `CUDA_VISIBLE_DEVICES=3 nohup python -u pipeline/bench/mme_bench.py --model-dir /home/ecnu01/workspace/sure_quant/pipeline/runs/llava_w4a4_v2_01 > /home/ecnu01/workspace/sure_quant/pipeline/runs/bench/mme_llava_w4a4_v2_01.log 2>&1 &`

## w4a4_v2 非对称权重量化（开发与测试）

本节记录权重非对称 int4 的扩展（第一版：零点在内核外修正）。激活、旋转与对称版本未改动，对称仍为默认。内核融合与后续改动见第 11.6 节；本节 §1、§2 的内核外修正与 `weight_zero_scale` 已被取代。

### 1. 设计

- 每 128-K 块的权重范围取 [lo, hi]，且包含 0：lo = min(min·clip, 0)，hi = max(max·clip, 0)。
- scale s = (hi − lo) / 15，按 fp16 取整；零点 zu = round(−lo / s) ∈ [0, 15]。
- 存储码 q = u − 8 ∈ [−8, 7]，零点 zw = zu − 8，反量化 ŵ = s · (q − zw)。码的存储布局与对称版本完全相同（偏移二进制 nibble，低 nibble 为偶数列）。
- 因此 CUDA 内核不变。零点项在内核之外修正：Y = Y_kernel − Σ_b sa[m,b] · sw[n,b] · zw[n,b] · S_b[m]，其中 S_b[m] 为激活块 b 的码和，等于该块 4 个窗口和之和（`ws` 已有）。
- 运行时只在产物含 `weight_zero` 时执行修正，对称产物不受影响。

### 2. 代码改动

- `pipeline/component/w4a4_int_ref.py`：新增 `UINT4_MAX`、`quantize_weight_asym`、`dequantize_weight`；`reference_gemm`、`dequant_matmul` 增加可选 `zw` 参数，默认 None 时与原行为一致。
- `pipeline/component/w4a4_calibrate.py`：新增 `WEIGHT_QUANTS = ("sym", "asym")`、`_fake_quant_asym_ste`、`_quantize_weight`；`_output_terms`、`_fit_output`、`_fit_activation`、`_output_rel_mse`、`search_layer`、`export_layer`、`run_calibration_k` 增加 `weight_quant` 参数（默认 "sym"）。非对称产物额外写入每层 `weight_zero`，并在 `quant.weight_quant` 与报告中记录。
- `pipeline/component/w4a4_int_linear.py`：若 state 含 `weight_zero`，注册 fp32 缓冲 `weight_zero_scale = zw · s`，前向在内核输出后减去修正项，再转回 fp16。
- `pipeline/stage1_w4a4_v2_calibrate.py`：新增 `--weight-quant {sym,asym}`，默认 sym；摘要行打印权重量化方式。
- `pipeline/tests/test_w4a4_asym_weight.py`（新文件）：CPU 测试 5 项，GPU 测试 2 项（batch 为 (2,5) 走 GEMM，(1,1) 走 GEMV）。

### 3. 测试结果

- 单元测试（`CUDA_VISIBLE_DEVICES=3 python -m pytest tests/test_w4a4_asym_weight.py tests/test_w4a4_output_objective.py tests/test_w4a4_int_linear.py`）：14 项全部通过，无跳过。
  - 码范围与零点范围在 [−8, 7] 内；反量化误差 ≤ s/2（容差 0.52s，覆盖 fp16 取整 scale）。
  - 伪量化 STE 与参考量化器数值一致（atol 1e-6）；梯度在区间内为 1。
  - `reference_gemm(…, zw)` 与 `dequant_matmul(…, zw)` 在 fp64 下一致。
  - 非对称拟合能降低层输出损失（相对恒等旋转）。
  - GPU：`W4A4IntLinear` 非对称产物与参考实现的相对误差 < 2e-3（GEMM 与 GEMV 两条路径）。
- 冒烟校准（`--layer-limit 2`，产物 `pipeline/runs/dev/w4a4_v2/smoke_asym_llava`，日志 `pipeline/runs/dev/w4a4_v2/smoke/smoke_asym.log`，55 s）。两层与对称全量日志对比（同一 trial、同一采样）：

| 层 | 对称（weight clip 0.85） | 非对称（weight clip 0.95） | 变化 |
|---|---|---|---|
| vision L0 k_proj | 0.002001 | 0.001778 | −11% |
| vision L0 v_proj | 0.009001 | 0.008571 | −5% |

- 冒烟产物只含 2 层，`dense_state` 不含这两层权重，因此无法通过 `load_w4a4_int_llava` 加载整模型（加载器要求所有量化层权重均来自产物）。整模型加载与推理检查放到全量产物上进行。

### 4. 全量运行

- 命令：`CUDA_VISIBLE_DEVICES=3 setsid nohup python -u pipeline/stage1_w4a4_v2_calibrate.py --weight-quant asym --output-dir /home/ecnu01/workspace/sure_quant/pipeline/runs/llava_w4a4_v2_asym_01 > pipeline/runs/dev/w4a4_v2/calibrate/calibrate_llava_w4a4_v2_asym_01.log 2>&1 < /dev/null &`
- 产物目录：`pipeline/runs/llava_w4a4_v2_asym_01`（与对称产物 `llava_w4a4_v2_01` 分开保存）。
- 其余超参与 `llava_w4a4_v2_01` 完全相同（见上一节）。训练用权重 clip 仍为 0.85，未针对非对称重新标定；该限制已在第 11.6 节解决（重选 0.9，产物 asym_02）。
- 结果（完成于 2026-11-02，耗时 18608 s）：层输出相对 MSE 均值 0.010176（对称 `_01` 为 0.011069，−8%），最大 0.040832（对称 0.046482，−12%）。
- 导出的权重 clip 分布：0.85（9 层）、0.9（217 层）、0.95（143 层）、1.0（1 层）。多数层选中的 clip 高于训练用的 0.85，见第 11.6 节。
- 推理检查：`pipeline/runs/dev/w4a4_v2/infer/infer_llava_w4a4_v2_asym_01_20261102_105423.log`，完整模型加载成功，两张样例图生成正常（见第 11.3 节）。

### 5. 端到端留出评测

- 评测集：flickr30k test-00001 前 128 张；参考为 fp16 结果 `pipeline/runs/dev/w4a4_v2/eval/w4a4_int_eval_fp16_20261029_103504.pt`。
- 命令：`CUDA_VISIBLE_DEVICES=3 python -u pipeline/bench/w4a4_int_eval.py --variant w4a4_int --model-dir <产物> --reference <fp16 参考> --count 128 --out-dir pipeline/runs/dev/w4a4_v2/eval`

| 产物 | 首 token top-1 一致率 | 首 token logits 余弦（均值） | 答案完全一致 | 答案公共前缀比例（均值） | 结果文件 |
|---|---|---|---|---|---|
| 对称 `llava_w4a4_v2_01` | 1.0 | 0.99606 | 0.0703 | 0.4219 | `runs/dev/w4a4_v2/eval/w4a4_int_eval_w4a4_int_20261101_231057.json` |
| 对称 `llava_w4a4_v2`（旧，未用于本次比较） | 1.0 | 0.99582 | 0.0078 | 0.3252 | `runs/dev/w4a4_v2/eval/w4a4_int_eval_w4a4_int_20261029_103628.json` |

- 非对称 `llava_w4a4_v2_asym_01`（同一命令，`--model-dir` 改为该产物，结果文件 `runs/dev/w4a4_v2/eval/w4a4_int_eval_w4a4_int_20261102_105447.json`）：

| 产物 | 首 token top-1 一致 | 首步 logits 余弦（均值） | 答案完全一致 | 公共前缀比例（均值） |
|---|---|---|---|---|
| 对称 `llava_w4a4_v2_01` | 1.0 | 0.99606 | 0.0703（9/128） | 0.4219 |
| 非对称 `llava_w4a4_v2_asym_01` | 1.0 | 0.99652 | 0.0859（11/128） | 0.4473 |

- 非对称在四项指标上略高于对称，但 128 个样本下差异不显著。完整对比（含 v1 与旧版 B）见第 11.2 节。
