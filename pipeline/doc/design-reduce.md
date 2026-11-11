# Split-K 规约算子设计说明

范围：`pipeline/stage2_infer.py` 的推理路径（W4A16 与 W4A4-float 模型），并对照同目录 `stage2_w4a4_v2_infer.py` 使用的 W4A4 整数路径。

涉及代码：
- `pipeline/component/qlinear.py`、`cuda_ext.py`：Python 侧分发
- `cuda_op/opt2/w4a16_sm120_ops_opt2.cu`：W4A16 GEMV / GEMM 与 split-K 规约
- `cuda_op/opt2/w4a4_sm120_ops.cu`：W4A4-float 的融合 GEMV 与规约
- `cuda_op/opt2/w4a4_int_sm120.cu`：W4A4 整数路径（无 split-K）

## 1. 结论

- `stage2_infer.py` 本身不含 split-K 代码，它经 `component/inference.py` 把每个线性层换成 `W4A16Linear`，再由 `forward` 分发到 CUDA 算子。
- 推理中用到三种规约算子，分别对应三条路径：`w4a16_gemv_reduce_kernel`（W4A16 decode 流式路径）、`w4a16_split_k_reduce_kernel`（W4A16 tensor-core GEMM）、`w4a4_reduce_kernel`（W4A4-float decode 路径）。
- 三者算法相同：每个 split-K 切片把 fp32 部分和写入 `partial[split][M][N]`，规约 kernel 按切片序号升序累加，最后一次性舍入到 fp16。
- W4A4 整数路径（`stage2_w4a4_v2_infer.py`）没有 split-K，K 方向的规约在 warp 内完成，且 CTA 之间没有依赖。

## 2. 调用链与分发

```
stage2_infer.py
 └─ component/inference.py: load_quantized_llava()
     └─ 每个线性层 -> W4A16Linear(act = None 为 W4A16；否则为 W4A4-float)
        （q/k/v、gate/up 共享输入时由 SharedInputGroup.project 调用同一分发）
         └─ qlinear.W4A16Linear.forward()
              ├─ W4A4 且 M<=4 : w4a4_gemv (cuda_ext) -> w4a4_gemv_sm120        [w4a4_sm120_ops.cu]
              └─ 其余情况
                   ├─ W4A4: act_rotate_quant_sm120 先把激活旋转量化成 fp16
                   └─ w4a16_matmul
                        ├─ M<=4        : w4a16_gemv_sm120 -> stream_gemm
                        ├─ 5<=M<=8     : w4a16_gemm_sm120 -> stream_gemm
                        └─ M>8         : w4a16_gemm_sm120 -> tensor-core GEMM
```

分界值：
- `GEMV_MAX_ROWS = 4`（`cuda_ext.py`）
- `kStreamMaxM = 8`（`w4a16_sm120_ops_opt2.cu:842`）

`stage2_w4a4_v2_infer.py` 走另一条链：`w4a4_int_inference.py` -> `W4A4IntLinear` -> `w4a4_int_ops.py` -> `w4a4_int_sm120.cu`。该路径不经过上述分发。

## 3. 规约算子清单

| 算子 | 位置 | 启动配置 | 功能 | 触发条件 |
|---|---|---|---|---|
| `w4a16_gemv_reduce_kernel` | `w4a16_sm120_ops_opt2.cu:729` | grid = ceil(M·N / 64)，64 线程 (`GEMV_RED_THREADS`) | 对 `split_k` 个切片求和，输出 fp16 | W4A16 流式路径（M<=8），每次调用都会启动（OPT2_FUSE_REDUCE=0 时） |
| `w4a16_split_k_reduce_kernel` | `w4a16_sm120_ops_opt2.cu:402` | grid = ceil(M·N / 256)，256 线程 | 同上 | W4A16 tensor-core GEMM，且 `split_k > 1` |
| `w4a4_reduce_kernel` | `w4a4_sm120_ops.cu:253` | grid = min(ceil(M·N / 64), 4096)，64 线程 | 同上 | W4A4-float decode（M<=4） |
| 融合规约尾段 | `w4a16_sm120_ops_opt2.cu:623-720` | 由 `OPT2_FUSE_REDUCE` 控制，默认编译掉 | 在 GEMV kernel 末尾用计数器选出 reducer 并自旋等待 | 默认关闭，实测比独立 kernel 慢 0.6–1.4 us（见 `cuda_op/opt2/w4a16_sm120_splitk_reduce_optimization.md`） |

## 4. 切分策略

### 4.1 流式 GEMV（W4A16 stream_gemm 与 W4A4-float 共用同一公式）

```
nb    = max(1, N / (256 * 8))
split = 1
if nb < 156:
    split = ceil(156 / nb)
    split = min(split, max(1, K / 64))
```

- 对应代码：`stream_split_k`（`w4a16_sm120_ops_opt2.cu:958`）与 `split_k_for`（`w4a4_sm120_ops.cu:279`）。两处注释都要求公式一致，否则 W4A4-float 与 "先 act_rotate_quant 再 w4a16_gemv" 的逐位相等性会被破坏。
- `8` 是按每线程 8 列计算切分，实际 kernel 每线程 4 列（BN = 1024），所以 CTA 数翻倍，但 K 切分不变。
- 下界 `K/64` 保证每个切片至少 64 行 K，避免切片过细。
- 切片 z 负责 K 区间 `[z·kper, min((z+1)·kper, K))`，其中 `kper = ceil(K / split)`。
- grid = (ceil(N/1024), split)，每 CTA 256 线程。

### 4.2 Tensor-core GEMM（W4A16，M>8）

```
bm = M<=16 ? 16 : M<=32 ? 32 : M<=64 ? 64 : 128
nb = ceil(M / bm) * (N / 128)
split = 1
if nb < 156:
    split = min(ceil(156 / nb), max(1, (K / 64) / 4))   # 每切片至少 4 个 K-tile
```

- 对应 `choose_tile`（`w4a16_sm120_ops_opt2.cu:799`）。
- 切片按 K-tile 对齐：`split_tiles = K/BK`，前 `split_tiles % split` 个切片多分一个 tile（`w4a16_gemm_sm120_kernel`，`:225-231`）。
- grid = (ceil(M/bm), N/128, split)。

### 4.3 W4A4-float GEMV（`w4a4_gemv_kernel`）

- 切片边界按行对齐，不按 128 对齐。跨边界的 128 列旋转块由相邻两个切片各自重算，每个切片只保留自己负责的行（`w4a4_sm120_ops.cu:4-7`）。
- grid = (ceil(N/1024), split)，与 4.1 相同。

### 4.4 示例（LLaVA 常见形状）

| 场景 | 形状 | 切分 | grid | scratch |
|---|---|---|---|---|
| W4A16 decode，down-proj 类 | M=1, N=4096, K=4096 | nb=2 → 78 → min(78, 64) = 64 | (4, 64) = 256 CTA | 64·1·4096·4 B = 1 MiB |
| W4A16 decode，gate/up 类 | M=1, N=11008, K=4096 | nb=5 → 32 | (11, 32) = 352 CTA | 32·11008·4 B ≈ 1.3 MiB |
| W4A16 prefill | M≈600, N=4096, K=4096 | bm=128, nb=5·32=160 ≥ 156 → 1 | 不切分，直接写 C | 无 |
| W4A16 prefill（窄 N，假设 N=1024） | M≈600, N=1024, K=4096 | bm=128, nb=5·8=40 → ceil(156/40)=4 | (5, 8, 4) = 160 CTA | 4·600·1024·4 B ≈ 9.4 MiB |

注：prefill 的 M 取决于图像 token 数。上表为估算值，未实测。

## 5. 规约算法

### 5.1 流式路径（`w4a16_gemv_sm120_kernel` + `w4a16_gemv_reduce_kernel`）

1. 切片 z 在 K 区间内逐 K-tile（256 行）处理：把 `x` 与 scale 列搬入 shared memory，每线程 4 列，int4 解包后 `acc[m][c] = fma(x[k], w·scale, acc[m][c])`，k 严格升序。
2. 结束后把 `acc` 以 fp32 写入 `partial[z·M·N + m·N + n]`。
3. 规约 kernel 每个输出元素由一个线程负责：`a = 0; for z = 0..split-1: a += P[z][idx]; Y[idx] = fp16(a)`。
4. 规约的载入按 8 个一批预取以隐藏 L2 延迟，但加法仍然按 z 升序，因此与批大小无关，结果逐位相同（代码注释：`w4a16_sm120_ops_opt2.cu:434-440`）。

### 5.2 Tensor-core GEMM（`w4a16_gemm_sm120_kernel` + `w4a16_split_k_reduce_kernel`）

1. 每个 CTA 处理 (m-tile, n-tile, z)，K 范围为切片 z 的 K-tile。
2. 片段在 shared memory 中转置后写出（`:366-396`）。`split_k == 1` 时直接写 `C`（`direct`），否则写 `partial`。
3. 规约同 5.1。

### 5.3 W4A4-float 融合 GEMV（`w4a4_gemv_kernel` + `w4a4_reduce_kernel`）

- 每个切片把自己覆盖的 128 列激活块在 shared memory 中重建：符号翻转 → FWHT（7 级，warp shuffle）→ Givens 旋转 → 按行 amax 计算 scale（`max(amax·clip/qmax, 1e-8)`）→ 取整并截断到 int4 → 逆 Givens → FWHT → 乘回 scale。逐步与 `act_quant_sm120.cu` 一致（`w4a4_sm120_ops.cu:91-141`）。
- 之后与 W4A16 GEMV 相同地累加 int4 权重，写 `partial`，规约与 5.1 相同。
- 因为激活不经过全局内存，少一次 `act_rotate_quant` 的读写。

## 6. 精度与内存

- `partial` 为 fp32，最后只在规约时舍入一次 fp16。split 改变 fp32 求和分组，会使个别元素在 fp16 舍入时出现 bit 级差异（实测见 §9）。
- 对于固定的形状与切分，结果是确定的（无原子操作，规约顺序固定）。
- scratch 大小为 `split · M · N · 4` 字节，每次调用通过 `torch::empty` 分配（走 PyTorch 缓存分配器）。decode 下 M 很小，开销可以接受；prefill 窄 N 形状的 scratch 较大。

## 7. W4A4 整数路径（`w4a4_int_sm120.cu`，无 split-K）

- GEMV（decode，M<=8）：grid = ceil(N/16)，512 线程，每个 warp 负责一个输出行，在 warp 内遍历全部 K/128 个块。lane 按 32 列窗口做 `dp4a`，用激活块 scale 与权重块 scale 缩放后累加到 fp32 寄存器，最后用 `__shfl_xor_sync` 做 16→1 的蝶形规约（`w4a4_int_sm120.cu:237-245`）。
- GEMM（prefill）：grid = (N/64, ceil(M/64))，128 线程，K 方向在 CTA 内两级流水遍历，无切分、无跨 CTA 规约。
- 没有 scratch，也不需要规约 kernel。代价是并行度受 N 限制：decode 下 N=1024 只有 64 个 CTA，远低于 156 个 SM（按公式估算，未实测）。

## 8. 维护注意

- `stream_split_k` 与 `split_k_for` 必须保持一致，两处注释都依赖这一点。
- 默认 `OPT2_FUSE_REDUCE=0`，融合规约尾段保留是为了可复现的负结果，不在 `stage2_infer.py` 的默认路径上。
- `stream_gemm` 即使 `split_k == 1` 也会启动 `w4a16_gemv_reduce_kernel`。在 LLaVA 形状下 `split_k` 不会为 1（需要 N ≥ 约 32 万），因此暂不影响性能。
- 融合实验的数据见 `cuda_op/opt2/w4a16_sm120_splitk_reduce_optimization.md`。

## 9. 规约顺序与长序列输出：测试验证

### 9.1 规约顺序

三个规约 kernel 的顺序是显式规定的：

- 每个输出元素由一个线程独占，fp32 累加，切片序号 s = 0, 1, …, split_k-1 严格升序，最后一次 `__float2half` 舍入。
- 按 8 个一批预取（`RBATCH`/`GEMV_RBATCH`）只改变访存批次，不改变加法顺序。
- 没有 atomic，没有跨线程归约，所以规约本身是确定的。

切片内部的顺序：

- W4A16 流式 GEMV 与 W4A4-float GEMV：每个线程对 K 按 k 升序做 `fmaf`，K-tile 之间也是升序。
- W4A16 tensor-core GEMM：每个 CTA 按 K-tile 顺序、每个 tile 内按 k16 mma 步顺序累加。mma 指令内部的累加顺序由硬件决定，源码没有规定，也不可观测。
- 融合尾段（`OPT2_FUSE_REDUCE=1`）注释声称与独立 kernel bit-identical，默认构建未启用，本次未测。

### 9.2 长序列输出是否变化

分两层：

- 同一配置（同一 M、N、K、同一输入）内：不变。重复调用的结果逐位一致。
- 跨序列长度：会变，但只在 tensor-core 路径（M>8）上可观测。该路径的 `split_k` 由 `ceil(M/bm)·N/128` 决定，M 变化可能改变 `split_k`，即改变 fp32 求和分组，进而使个别 fp16 输出元素发生 bit 翻转。
- 流式路径（W4A16 的 M≤8，W4A4-float 的 M≤4）的 `split_k` 只由 (N, K) 决定，同一行的输出与批内其它行数无关，实测逐位一致。

### 9.3 新增测试

目录：`pipeline/tests/op/`

- `splitk_reduce_w4a16_shim.cu`、`splitk_reduce_w4a4_shim.cu`：测试用 shim。直接 `#include` 生产源文件（生产代码未改动），用 `extern "C"` 暴露三个 reducer，以便把 fp32 partial 直接喂给规约 kernel。
- `test_splitk_reduce_order.py`：
  - bit-exact 对比：3 个 reducer × split_k ∈ {1,2,3,7,8,9,16,17,64,78,156,157} × total ∈ {1,63,1000,70001}，共 144 例。参考为 torch 逐 s 升序的 fp32 加法。torch 在 CUDA 上的 fp32 加法是逐元素的 IEEE 加法，没有 fma 融合，因此比较是精确的。
  - 确定性：同一输入重复 20 次，结果逐位一致（3 例）。
  - 顺序敏感性：逆序参考在同一数据上产生不同 bit（3 例）。
- `test_splitk_ops_determinism.py`：
  - W4A16 `w4a16_matmul`：M ∈ {1,2,3,4,5,8,9,16,64,512,600} × N ∈ {1024,4096,11008}，K=4096，共 33 例。对 fp64 参考（按内核定义反量化权重）的误差，以及 5 次重复的逐位一致性。
  - W4A16 行不变性：M∈[1,8] 的批内各行与单行调用逐位一致（3 例）。
  - W4A16 长序列：同一批 token 行在 M=512 与 M=600 下的差异（3 例）。
  - W4A4-float：12 例，`w4a4_gemv` 与 `act_rotate_quant` + `w4a16_gemv` 逐位一致（头文件注释的声明），并与 fp64 参考比较、重复一致。另有 3 例 M∈[1,4] 的行不变性。

运行：`cd pipeline && python -m pytest tests/op -q -s`

结果：204 passed（其中 reducer 150，算子 54）。首次运行约 156 s，主要是编译 shim；之后约 4 s。

### 9.4 测量结果

W4A16 与 W4A4 的相对误差（以 max|ref| 归一；阈值 5e-3）：

| 路径 | 范围 | 说明 |
|---|---|---|
| W4A16（M=1–600，N=1024–11008） | 2.1e-4 – 5.3e-4 | 流式与 tensor-core 路径合计的观测范围，与 fp16 输出舍入量级同级 |
| W4A4-float（M=1–4） | 2.1e-4 – 4.5e-4 | 参考为 fp64 的 x_hat @ W |

阈值为观测最大值的约 10 倍。它只能拦截量级性错误（如规约漏掉切片），无法验证累加顺序本身，顺序由 §9.3 的 bit-exact 测试覆盖。

长序列对比（同一输入，同一 N，K=4096）：

| N | split(M=512) | split(M=600) | 行 0–511：M=512 vs M=600 差异 bit | 行 0：M=1 vs M=512 差异 bit |
|---|---|---|---|---|
| 1024 | 5 | 4 | 3001 / 524288（0.57%） | 506 / 1024（49%） |
| 4096 | 2 | 1 | 28905 / 2097152（1.38%） | 2038 / 4096（50%） |
| 11008 | 1 | 1 | 0 / 5636096 | 5461 / 11008（50%） |

分析：

- N=11008 时两个长度的 split 都为 1，且 BM 都是 128，所以 0 差异。这说明 tensor-core 在不切分时对 BM 不敏感，K 顺序一致即结果一致。
- N=1024、4096 时 split 不同，M=512 与 M=600 的差异只来自规约分组，两者都是同一 tensor-core kernel。split 影响的规模为 0.6%–1.4% 的元素。
- M=1 与 M=512 的约 50% bit 差异：两者走不同 kernel（流式与 tensor-core），本测试未拆分其来源，不能断言仅来自规约。
- 所有差异的最大相对误差都在 fp16 舍入量级（M=512 与 M=600 的 max_rel_err 相同，见上表测试输出），与参考的精度没有变差。

结论：规约本身按固定顺序确定性地执行。长序列输出的变化是 bit 级、精度不变的，来源是路径选择与 `split_k` 随 M 的变化。这对推理精度无影响，但做逐位可复现的对比（例如 prefill 与 decode 的 token 输出比对，或不同 prompt 长度下的复现）时需要注意。


## 10. `w4a16_gemv_reduce_kernel` 的执行视角

源码：`cuda_op/opt2/w4a16_sm120_ops_opt2.cu:729-755`。启动：宿主端 `:1050-1054`，`threads = GEMV_RED_THREADS = 64`，`blocks = min(ceil(total/64), 4096)`，`total = M·N`，在同一 stream 上紧跟 GEMV 生产者 kernel 启动。输入 `P` 为 `[split_k][M][N]` 的 fp32 布局，输出 `Y` 为 `[M][N]` 的 fp16。

典型规模：

| 场景 | total | CTA 数 | 每线程元素数 |
|---|---|---|---|
| M=1, N=4096 | 4096 | 64 | 1 |
| M=1, N=11008 | 11008 | 172 | 1 |
| M=512, N=11008 | 5,636,096 | 4096（触发上限） | 约 21.5（grid-stride） |

**CTA 视角**

- 1D grid，每个 CTA 64 个线程，共同覆盖 64 个连续的输出元素。若 `total` 超过 `4096·64 = 262144`，CTA 进入 grid-stride 循环，步长为 `gridDim.x·blockDim.x`。
- kernel 体内没有 shared memory、没有 `__syncthreads()`、没有 atomic，CTA 之间与 CTA 内部都不需要同步。
- 不存在跨 CTA 累加。输出元素 `idx` 只由唯一的全局线程写入（`idx = 全局线程号 + k·步长` 是单射），两个 CTA 永远不会对同一个 `Y[idx]` 做累加。
- 需要区分两层"跨 CTA"：split-K 的切片分布在生产者的 `grid.y` 上，不同切片的 CTA 各自写 `partial`，它们之间的合并确实是跨 CTA 的，但这一合并发生在 kernel 边界（同一 stream 的顺序）上，由本 reducer 读取全部切片完成，reducer 自身并不在 CTA 之间做任何通信。

**warp 视角**

- 64 线程的 CTA 含 2 个 warp，warp `w` 覆盖 `t ∈ [32w, 32w+32)`，即连续 32 个输出元素。
- 对每个 `(s+u)` 的读取，一个 warp 发出一条 load 指令，地址是连续的 32 个 fp32，即 128 字节，最多跨两个 128B 段。访存是合并的。
- 两个 warp 之间，以及 warp 内部，没有 shuffle、没有 shared memory 中转、没有 barrier。每个 warp 独立完成自己 32 个元素的全部累加，两个 warp 不交换任何中间值。因此不存在跨 warp 累加。
- 分支发散只有两处：`s + u < split_k` 的尾批判断，它只依赖 `s` 与 `split_k`，对整个 warp 一致，不会发散；以及 `idx < total` 的越界判断，仅当 `total` 不是 32 的倍数时，最后一个 warp 会出现发散。

**单线程视角**

每个线程的状态：一个 fp32 累加器 `a`、一个 `idx`、一个 `s`，以及 8 个寄存器 `p[8]`。

1. `a = 0.0f`，`s = 0`。
2. 每轮取 8 个切片：8 条独立 load 同时发出（`P[(s+u)·total + idx]`），把访存延迟重叠，然后按 `u = 0..7` 依次执行 `a += p[u]`。
3. 尾批（`split_k` 不是 8 的倍数）：加载地址钳位到 `min(s+u, split_k-1)` 以保证合法访问，只有 `s+u < split_k` 时才真正参与加法。
4. 循环结束后 `Y[idx] = __float2half(a)`，一次 round-to-nearest。

由于 `0.0f + P[0]` 是精确的，最终 `a` 等于 `(((P₀+P₁)+P₂)+…)+P_{split_k-1}`，即严格升序、单累加器的 fp32 求和。这与 §9.1 的结论一致，也正是 §9.3 bit-exact 测试所验证的顺序。`RBATCH` 只决定 load 的分组，不改变加法的先后。

**与生产者的对比**

生产者 `w4a16_gemv_sm120_kernel`（`:518` 起）中，每个线程独占若干列（`BN = GEMV_THREADS·COLS`），沿 K 方向在本线程的寄存器 `acc[m][c]` 中顺序累加。线程之间按列划分，而非按 K 划分，所以生产者 kernel 内部同样没有跨 warp 累加。它的 `__syncthreads()` 只用于把 `X` 与 `scale` 装入 shared memory，不用于归约。

结论：`w4a16_gemv_reduce_kernel` 是纯粹的"每线程串行求和"，没有任何跨 CTA、跨 warp 的协作。split-K 的跨切片合并依赖 kernel 边界与线程独占的输出映射，不依赖 atomic 或共享内存。

## 11. `w4a16_gemv_reduce_kernel` 原理

**1. 规约算法的作用，以及为什么需要 split-K**

该 kernel 把 K 维被切成若干段后各自算出的部分和合并成完整的输出矩阵。

矩阵乘 `Y = X·W` 中，每个输出元素是对全部 K 的长内积。decode 时 M 很小（≤8），输出元素总数 `M·N` 也不多（例如 N=4096 时只有约 4096 个）。若只按输出划分并行，CTA 数不够，GPU 上大量 SM 空闲，而单个线程要串行完成 K=4096 的累加，延迟很高。decode 的主要瓶颈是流式读取权重（访存受限），需要尽可能多的 CTA 同时发出访存请求。因此把 K 切成 `split_k` 段，每段由独立 CTA 计算，并行度提高到约 156 个 CTA 量级。代价是多出一步合并。

**2. 输入与输出**

- 输入 `P`：fp32，逻辑形状 `[split_k][M][N]`，展平后 `P[s·total + idx]`。其中 `total = M·N`，`idx = m·N + n` 为输出元素下标，`s` 为切片序号。`P[s][idx]` 是切片 `s` 对其 K 子区间的部分点积，未舍入。
- 输入 `split_k`：切片数。
- 输出 `Y`：fp16，形状 `[M][N]`。`Y[idx] = fp16(Σ_s P[s][idx])`，即完整点积经过一次舍入后的结果。

`P` 由调用方每次分配，生产者的每个切片都会写满自己的 slab，reducer 读取的所有位置都已有确定的值。

**3. kernel 边界上合并了什么，为什么要合并**

合并的内容是：对同一个输出元素 `idx`，把 `split_k` 个切片的 fp32 部分和依次相加。

合并必须做，因为单个切片只覆盖 K 的一段，不是最终结果；只有把所有切片加起来，才得到完整的 `x·W`。

合并靠 kernel 边界完成，而不是 CTA 之间的同步。不同切片由不同 CTA 计算，CTA 之间没有直接通信机制，也没有可用的全局同步。同一 stream 上，第二个 kernel 只有在第一个 kernel 的全部 CTA 结束后才会启动，因此 reducer 读取 `P` 时，所有切片都已写完，不存在竞争。

合并在 fp32 下进行，只在最后一步舍入到 fp16。这样 split 的引入只改变 fp32 求和的分组，不会因为中间结果提前舍入而损失精度。

**4. 线程内 K 累加结果与完整输出的区别**

| | 线程内累加结果（切片 `s` 的 `acc`） | 完整输出 `Y` |
|---|---|---|
| 覆盖的 K 范围 | 仅该切片的 `[s·kper, min((s+1)·kper, K))` | 全部 K |
| 精度 | fp32，未舍入 | fp16，已舍入一次 |
| 语义 | 中间结果，写入 `P[s]`，是 `Y` 的一个加项 | 最终结果，可直接使用 |

线程内累加只完成了本切片的部分点积。只有经过 reducer 把所有切片相加并舍入后，才得到可以交给后续层使用的完整输出。

### 11.1 前后算子

`w4a16_gemv_reduce_kernel` 的前后都是 kernel，不是 PyTorch 算子。它的输入来自同一 stream 上紧邻的生产者，输出交给 `inverse_rotate_sm120`。

| 位置 | 算子 | 输入 | 输出 | 说明 |
|---|---|---|---|---|
| 上游 | `rmsnorm_sm120`（可选） | hidden fp16 | 归一化后的 fp16 `[M,K]` | 经 `fuse_rmsnorm` 替换 `LlamaRMSNorm.forward` 后生效 |
| 前一个 kernel | `w4a16_gemv_sm120_kernel` | X fp16 `[M,K]`，packed 权重，scale | `partial[split][M][N]` fp32 | 每个切片写自己的 slab |
| **本算子** | `w4a16_gemv_reduce_kernel` | `partial[split][M][N]`、`split_k`、`total = M·N` | `z` fp16 `[M,N]` | 沿切片维求和后舍入 |
| 后一个算子 | `inverse_rotate_sm120` | `z` fp16 `[M,N]`，`out_signs`，`out_theta`，`bias` | `y` fp16 `[M,N]` | `y = R⁻¹z + bias`，与 `z` 同在 `w4a16_sm120_ops_opt2` 扩展中 |

W4A16 路径没有输入侧旋转，`X` 直接进入生产者。W4A4 路径的 `act_rotate_quant_sm120` 只在 M>4 时单独调用；M≤4 时激活旋转与量化融合在 `w4a4_gemv_sm120` 中，其规约是 `w4a4_reduce_kernel`，不是本算子。

### 11.2 全局调用链（W4A16，M≤4 decode）

```
模型 forward
 ├─ rmsnorm_sm120                                     （可选，RMSNorm）
 ├─ W4A16Linear.forward / SharedInputGroup.project    [qlinear.py]
 │   ├─ cuda_ext.w4a16_matmul(x, packed, scale)        [cuda_ext.py:69]
 │   │   └─ M≤4 → cuda_ext.w4a16_gemv → w4a16_gemv_sm120（C++ 宿主函数，:1064）
 │   │         └─ stream_gemm（宿主函数，:995）
 │   │               ├─ w4a16_gemv_sm120_kernel<M,4>   grid=(ceil(N/1024), split_k)
 │   │               └─ w4a16_gemv_reduce_kernel       grid=ceil(M·N/64), 64 线程
 │   └─ cuda_ext.inverse_rotate → inverse_rotate_sm120（:1279）
 └─ 模型其余算子（不在本链内）
```

其它分支：

- M 为 5–8：`w4a16_matmul` → `w4a16_gemm_sm120`（`:848`）→ `stream_gemm`，中间两个 kernel 相同。
- M > 8：`w4a16_gemm_sm120` 走 tensor-core GEMM，切片多于 1 时由 `w4a16_split_k_reduce_kernel` 规约，结构与本算子相同，只是 block 大小为 256。
- W4A4-float，M≤4：`w4a4_gemv_sm120` → `w4a4_gemv_kernel` → `w4a4_reduce_kernel` → `inverse_rotate`。

### 11.3 partial 的处理线程与累加顺序保证

**用了多少线程。** reducer 不是只用一个线程。启动配置为 `min(ceil(M·N/64), 4096)` 个 CTA，每个 CTA 64 个线程（宿主端 `:1051-1053`）。线程总数与输出元素数相当：

| 场景 | total = M·N | CTA 数 | 线程数 | 每线程负责的输出元素 |
|---|---|---|---|---|
| M=1, N=4096 | 4096 | 64 | 4096 | 1 个 |
| M=1, N=11008 | 11008 | 172 | 11008 | 1 个 |
| M=512, N=11008 | 5,636,096 | 4096（达上限） | 262,144 | 约 21.5 个，grid-stride 分配 |

**是否只用一个线程。** 不是。输出元素之间没有依赖，所以可以并行。但每个输出元素的 `split_k` 个部分和，只由一个线程求和。也就是说，顺序约束是"每个元素内部串行"，跨元素不需要顺序。

**保证机制。** 严格升序由以下几点共同保证：

1. **单线程的程序顺序。** 对同一个 `idx`，`a` 是该线程的局部变量，所有 `a += p[u]` 都由该线程按源码顺序执行，`s` 从 0 递增到 `split_k-1`。没有任何其它线程写或读这个 `a`，因此不存在竞争，也不存在归约树。
2. **批量预取不改变加法顺序。** 每批 8 个切片先把 `p[0..7]` 从 global memory 读入寄存器，再按 `u = 0..7` 依次 `a += p[u]`。读的顺序可以任意，加的顺序由源码固定。
3. **尾批的钳位与屏蔽。** `split_k` 不是 8 的倍数时，读地址钳位到 `min(s+u, split_k-1)` 以保证访问合法，但只有 `s+u < split_k` 的值才参与加法（`:744-751`）。被屏蔽的项不会加入，因此实际参与求和的序列恰好是 `P[0], P[1], …, P[split_k-1]`。
4. **不允许重结合。** 构建参数只有 `-O3`，没有 `--use_fast_math`（`cuda_ext.py:23`）。在这种模式下，编译器不会把 fp32 加法重排为树形或改为其它结合方式。这一点依赖构建参数，改为 fast-math 后不再成立。
5. **没有原子操作和跨线程归约。** 不涉及 `atomicAdd`、shuffle 或 shared memory，因此没有到达顺序带来的不确定性。

**实测验证。** `test_splitk_reduce_order.py` 对 `w4a16_gemv_reduce` 与 `w4a16_split_k_reduce` 做了逐位比较：参考实现为 torch 上按 `s` 升序的 fp32 加法，覆盖 `split_k` 从 1 到 157 的多个值和多种 `total`。结果全部逐位相同，逆序对照则能产生不同结果，说明测试能检出顺序变化。
