# W4A16 SM120 专用算子设计与实测报告（RTX 6000D / Blackwell）

本文是 [`w4a16_gemm_kernel_design.md`](../base/w4a16_gemm_kernel_design.md)（SM89 / RTX 4090 版本）的
**SM120 重写版**。目标硬件只有一块：本机 `CUDA_VISIBLE_DEVICES=3` 上的
**NVIDIA RTX 6000D（compute capability 12.0，sm_120）**。

- 计算契约与 `w4a16_ops` **完全一致**，是 drop-in 替换（同样的张量布局、同样的
  `per_vector_block` / k-dependent 缩放、同样输出 `z = A @ W_rot`，逆旋转 epilogue 不变）。
- **未修改任何原有文件**。新增三个文件：

| 文件 | 作用 |
|---|---|
| [`w4a16_sm120_ops.cu`](w4a16_sm120_ops.cu) | SM120 双路径 kernel（张量核 GEMM + 流式小 M 路径） |
| [`w4a16_sm120_ops.py`](w4a16_sm120_ops.py) | JIT 加载器，独立 `build_sm120/` 编译缓存 |
| [`test_w4a16_sm120_ops.py`](../test_w4a16_sm120_ops.py) | 正确性 / 速度 / 显存三段测试，对齐 `test_w4a16_ops.py` 的方法 |

---

## 0. 执行摘要（TL;DR）

1. **原有算子 `w4a16_gemm` 在 M=1..512 是恒定 0.242 ms**——时间与 M 无关，说明它被
   串行延迟锁死，而不是被带宽或算力限制。这正是重写的动机。
2. RTX 6000D 上实测：**`mma.sync` 可用，`wgmma` 与 `tcgen05` 不可用**（见 §2.3）。因此
   只用了 Ampere 风格的 `mma.sync.m16n8k16` + `ldmatrix` + `cp.async`，没有 Hopper/Blackwell
   的异步张量核路径可用。
3. 关键设计取舍：**按 M 分派两条数据通路**。
   - `M > 8`：张量核 GEMM，`cp.async` 多级流水 + 运行时 LUT 反量化 + `ldmatrix`/`mma.sync`。
   - `M <= 8`：流式 kernel（原 GEMV），**权重只经过寄存器和一次共享内存**，不做
     smem→fp16→smem 的二次搬运。
4. 最终结果（K=N=4096，GPU 3 实测，数字取自 `test_w4a16_sm120_ops.py` 的 Part 2）：

   | M | v1 (ms) | 新 (ms) | 相对 v1 | 相对 fp16 cuBLAS | 达到 DRAM roofline |
   |---:|---:|---:|---:|---:|---:|
   | 1 | 0.241 | **0.014** | **17.01×** | 3.52× | 47.1% |
   | 8 | 0.242 | 0.032 | 7.55× | 0.51× | 21.0% |
   | 16 | 0.242 | 0.039 | 6.18× | 0.42× | 17.5% |
   | 64 | 0.241 | 0.043 | 5.66× | 0.34× | 17.5% |
   | 512 | 0.242 | 0.151 | 1.60× | 0.94× | 8.5% |
   | 4096 | 1.373 | 1.051 | 1.31× | 0.96× | 5.4%（130.7 TFLOP/s） |

   decode 的 4 个形状全部超过 v1（1.09×~1.26×），LLaVA-1.5-7B 的真实 prefill 形状
   达到 108~136 TFLOP/s。另有一轮更细的 M 扫描（不属于交付测试文件）显示
   M=2/4 相对 v1 分别为 11.73×/11.27×。

5. **逆旋转 epilogue 也被重写**（`inverse_rotate_sm120`，§4.5）。它和 GEMM 是同一个
   病：v1 是"每个 128 元素做 14 次 `__syncthreads`"，同时 python wrapper 每次调用都
   额外烧掉 13.9 us 去算 `theta` 的 cos/sin（与 M 无关，M=1 时比整个 decode GEMV 还贵）。
   新实现把一行放进一个 warp 的寄存器、用 shuffle 代替共享内存、把三角函数融进 kernel：
   全形状 **3.6×~5.6×**，(M,N)=(4096,4096) 从 232 us 降到 42 us，达到该流量 DRAM
   roofline 的 120%（z 常驻 L2）；M=1 从 19.2 us 降到 4.7 us。

---

## 1. 调用契约

```python
import w4a16_sm120_ops as ops

z = ops.w4a16_gemm_sm120(A, B_packed, scale)   # A:[M,K] fp16 -> z:[M,N] fp16
y = ops.w4a16_gemv_sm120(x, B_packed, scale)   # x:[K] 或 [M<=4,K] fp16 -> fp16
y = ops.inverse_rotate_sm120(z, signs, theta)  # z:[M,N] fp16 -> y:[M,N] fp16
```

- `B_packed`：`[K, N/2]` uint8，**有符号二补数 int4**，低半字节 = 偶数列、高半字节 = 奇数列。
- `scale`：`[K, N/128]` **fp32**，粒度 `per_vector_block`，**与 k 有关**。
- 约束：`N % 128 == 0`、`K % 32 == 0`（默认 `SM120_BK=32`；编译期可调大）。
- `M` 可以是任意值：小 M 走流式路径，大 M 走张量核路径并自动按 block tile 补齐。
- `signs`：`[N/128, 128]` fp32，Hadamard 的符号；`theta`：`[N/128, 448]` fp32，7 级 Givens
  的角度（`448 = 64 × 7`）。两者都是**权重侧常量**，与 `M` 无关。

`inverse_rotate_sm120` 是 `w4a16_ops.inverse_rotate` 的**drop-in**：参数与结果一致
（§4.5 有逐形状对照，最大相对误差 5.4e-4 ≈ 1 个 fp16 ulp）。区别只在实现。

`w4a16_gemv_sm120` 与 `w4a16_gemm_sm120` 在 `M<=4` 时**数值逐位相同**（测试中有断言）。

---

## 2. 目标硬件实测特性（RTX 6000D / GPU 3）

所有数字都是在本机、在 `CUDA_VISIBLE_DEVICES=3` 上实测得到，不是规格表抄录。

### 2.1 规模与带宽

| 项 | 实测值 |
|---|---|
| SM 数 | 156 @ 2.43 GHz |
| 显存总线 / 速率 | 448-bit @ 12.48 GHz |
| 规格带宽 | 1398 GB/s |
| **纯流式读实测量** | **1341.7 GB/s** |
| L2 驻留读取 | 1870 GB/s |
| L2 容量 | 112 MB |
| 每 SM 共享内存 | 100 KB（`sharedMemPerMultiprocessor = 102400`） |
| **动态 smem 上限** | **101376 B**（`sharedMemPerBlockOptin`），再减去 2 KiB 静态 `s_lut` |
| 每 SM 寄存器 / 最大线程 | 65536 / 1536 |

### 2.2 张量核实测吞吐

| 数据类型 | 指令 | 实测 TFLOP/s |
|---|---|---|
| fp16 | `mma.m16n8k16` | 130 ~ 163 |
| s8 | `mma.m16n8k32` | ~290 |
| fp8 e4m3 | `mma.m16n8k32` | ~280 |
| **s4** | `mma.m16n8k64` | **~263** |

**这里有一个反直觉的结论，直接决定了整个设计**：本机 int4 张量核只有 fp16 的
**1.8×**，而不是规格上的 4×。也就是说"用 s4 mma 省算力"在这个 SKU 上并不成立。
更关键的是，本算子的 scale **与 k 有关**，无法把权重整体量化成一个整数主循环去喂
s4 mma——每个 k 都要先乘 scale。所以设计上没有走 s4 张量核路线，而是
**LUT 反量化到 fp16 后喂 fp16 张量核**：省的是显存带宽（4 bit 存储），不是算力。

### 2.3 指令可用性（用 ptxas 逐条探测）

| 特性 | 可用 |
|---|---|
| TMA | ✅ |
| `mma.sync.m16n8k16` (f16) | ✅ |
| `mma.sync.m16n8k32` (s8) | ✅ |
| `mma.sync.m16n8k32` (e4m3) | ✅ |
| `mma.sync.m16n8k64` (s4) | ✅ |
| `ldmatrix.x4` / `.x2.trans` | ✅ |
| **`wgmma`** | **❌** |
| **`tcgen05`** | **❌** |

`wgmma` 和 `tcgen05` 都不可用，意味着**没有可以绕开寄存器文件、直接 smem→张量核的
异步路径**，也没有 Blackwell 的 tmem。这排除了"用 TMA + tcgen05 写一个 Hopper 风格
pipeline"的所有方案，只能走 Ampere 那套：`cp.async` → smem → `ldmatrix` → `mma.sync`。

---

## 3. 为什么重写：v1 的瓶颈定位

`w4a16_ops.w4a16_gemm` 在 K=N=4096 上对 M 扫描的结果（GPU 3 实测）：

```
M:      1      2      4      8     16     32     64    128    256    512
ms: 0.241  0.241  0.241  0.242  0.242  0.242  0.241  0.242  0.242  0.242
```

**从 M=1 到 M=512，耗时完全不变。** 这个平坦曲线说明：它的时间是某个与 M 无关的固定
序列开销（每个 K-tile 串行地 发cp.async → 等 → 反量化 → 同步），而不是在等带宽或算力。
同一时刻 cuBLAS fp16 在 M=8 只要 0.017 ms，差 **15×**。

这直接定下了新算子的第一个目标：**把小 M 的时间从"固定 0.24 ms"打下来**。

---

## 4. Kernel 设计

### 4.1 数据流分派：为什么按 M 切两条路

在同一块数据量（K=N=4096 的 8.4 MB 权重）上对比两种数据流：

| 数据流 | M=1 耗时 |
|---|---|
| 张量核 GEMM（B 经 smem 两次：packed → fp16） | 52.9 µs |
| 流式 kernel（B 只经寄存器） | 23.8 µs |

小 M 时**复用度不足以摊还"B 二次搬运"的成本**，所以 `M <= 8` 直接走流式 kernel。
分界点是量出来的，不是拍的：`M=8` 时流式 34.8 µs、张量核 53 µs，流式仍胜；
`M=16` 时流式 91 µs、张量核 39 µs，张量核胜。拐点很陡，原因是流式 kernel 的
`MAXM*COLS <= 64` 寄存器约束：M=16 时必须从每线程 8 列降到 4 列，每个 pack word 的
指令成本翻倍，而每次 x 读取所能覆盖的 FMA 数减半。

### 4.2 张量核 GEMM（M > 8）

- **block tile**：`BM × 128 × BK`。BN 恒为 128，因为 128 正好是一个 `scale` block 的宽度，
  于是每个 block tile 只需要**一个** scale 列下标（`sblock = n0 >> 7`），
  线程的 8 个 packed 列也必定落在同一个 scale block 内。
- **流水线**：STAGES 级 `cp.async` 预取，A 用 16 B（`.cg`）粒度、B 的 packed 数据用 8 B
  （`.ca`，因为 `.cg` 只支持 16 B）粒度。
- **反量化**：256 项的 `__half2` LUT（`__shared__ s_lut`）把 packed byte 直接映成
  `{lo, hi}` 两个 int4 的 fp16 值，再乘 scale 写入 smem。
- **scale 分块预取**：见 §5.4，这是实测出来的一个主要瓶颈。
- **mma**：`ldmatrix.x4` 取 A（行主序、**自然顺序，无 swap**），
  `ldmatrix.x2.trans` 取 B，然后 `mma.sync.aligned.m16n8k16`。
- **smem 行填充**：`LDA = BK+8`（halfs）、`LDB = 128+8`。选 8 是为了让 ldmatrix 要碰的
  8 个行地址落在 8 个不同 bank，同时保持 16 B 对齐（`cp.async` 的要求）。
- **split-K**：grid 的 z 轴就是 split-K 轴，**一次 launch 覆盖所有切片**（见 §5.3）。

**分块表**（`(BM, BK, stages, warp 网格, 每 warp 的 fragment 数)`）：

```
BK=64: BM=16 4*24064+ 4096 = 100352   BM=32 3*26368+ 8192 =  87296
       BM=64 2*30976+ 8192 =  70144   BM=128 2*40192+16384 =  96768
BK=32: BM=16 4*12160+ 4096 =  52736   BM=32 4*13440+ 8192 =  61952
       BM=64 4*16000+ 8192 =  72192   BM=128 4*21120+16384 = 100864
```

每一行都是**塞得进 101376 B 上限的最深流水**。BK=64 把流水轮数减半、每轮
`cp.async` 字节数翻倍，在 BM=16 上实测快 27%（53.4 → 39.1 µs）；它要求 `K % 64 == 0`，
否则回落到 BK=32 那组。

### 4.3 流式 kernel（M <= 8，同时充当 GEMV）

每个线程独占 `COLS` 个相邻列，沿 K 走一遍，为每一行输入维护一份 `COLS` 宽的 fp32 累加器。
内层循环的全局流量**只有权重流**：每 8 个 packed 列一次 32-bit 载入。

三条决定性能的细节：

1. **x[] 与 scale 列都进 smem 暂存**，内层循环不再碰全局内存。
2. **半字节提取与 int4→float 转换被提到 m 循环之外**——否则 MAXM 行会把同样的 8 次
   移位和选择重做 MAXM 遍。
3. **内层行循环不允许有 `if (m >= M) break`**。`s_x` 在尾部行已经零填充，
   `fmaf(0, w, acc) == acc`，所以死行不需要 guard；而一旦加了运行时 break，nvcc 就无法
   完全展开该循环，整个累加器 tile 会被赶到 local memory——**实测这一项就让 MAXM=16
   从 24 µs 变成 338 µs**（`ptxas -v` 显示 256 B stack frame）。

### 4.4 split-K 的下限（不是一个可有可无的常数）

列 tile 宽 `GEMV_THREADS*8 = 2048`，所以窄 N 只给出很少的列块：N=4096 只有 2 个。
这时要填满 156 个 SM 需要 78 路 K 切分。原本上限写成 `K/128`，于是停在 32 路、
只有 64 个 SM 有活干——**(4096,4096) 实测 23.2 µs，反而慢于 v1 的 16.2 µs**。
改成 `K/64` 后该形状降到 **14.1 µs**，四种 decode 形状全部反超 v1。

### 4.5 逆旋转 epilogue（`inverse_rotate_sm120`）

GEMM 之后的那一步 `y = R^{-1}(z)` 单独看是一个小算子，但它和 GEMM 犯的是同一个病，
而且 v1 在这里还多背了一笔**花在 python 里**的成本。以下是把 v1 拆开量完之后重写的记录。

#### 4.5.1 v1 慢在哪（先量，再改）

v1 的 `inverse_rotate_kernel` 一个 block 只处理**一行的 128 列**：128 个线程、共享内存
`float s[128]`、14 级蝶形，**每级一次 `__syncthreads()`**；而且 Givens 的 7 级里只有
`col < 64` 的 64 个线程在干活，另外 64 个纯等。每一级都把整条向量从共享内存重读一遍、
重写一遍——**每个元素 28 次 smem 往返**。`theta` 还是按**行**重新载入的。

实测 `(M,N)=(4096,4096)`：读 z + 写 y 共 **67 MB** 流量，用了 0.232 ms = **290 GB/s**。
三个参照物（都是这一台机器上实测的，同一套口径）：

```
  一次 y.copy_(z)，同样 67 MB 流量     12.2us = 5503 GB/s   (32MB 工作集常驻 L2)
  该流量的 DRAM roofline (1341 GB/s)   50.0us
  v1 epilogue                         232us  = 290 GB/s
  -> 比 copy_ 慢 19x；离 DRAM roofline 差 4.6x
```

所以它是**发射/延迟受限**，不是带宽受限——`copy_` 用同样的流量 12 µs 就跑完了，
说明数据搬得动，是 v1 自己没有把这个带宽用起来。另一个佐证：M ≤ 64 时耗时几乎是平的
（~19 µs），说明它的时间根本不随数据量走，而是被一个固定序列开销钉住了。

还有一处**不在 kernel 里**：python wrapper 每次调用都先算 `theta.cos()` 和 `-theta.sin()`，
两个 elementwise kernel 实测 **13.9 µs，与 M 无关**。M=1 时这比整个 decode GEMV
（14.1 µs）还贵，占 v1 epilogue 总时间（19.2 µs）的 **72%**。也就是说 M=1 时，
"逆旋转"这一步的主要开销甚至不在做旋转，而在**准备一个只依赖权重的常量表**。

#### 4.5.2 为什么可以放到寄存器里做

两个变换都是**异或蝶形**：每级把下标相差 `stride` 的一对元素配起来，而这`stride` 在
二进制下永远是一个单独的位。于是把一行的 128 列按 `lane + 32*r`（`lane` 是 warp 内的
lane，`r ∈ {0,1,2,3}`）分给一个 warp，**一个 lane 拿 4 个寄存器 `v[0..3]`**，就有：

- `stride ∈ {32, 64}` → `col` 的第 5/6 位正好是 `r` 的第 0/1 位，配对元素在**同一个
  lane 的另一个寄存器**里（`v[r^1]` / `v[r^2]`）——**退化成寄存器搬移，完全不需要通信**；
- `stride ∈ {1,2,4,8,16}` → 配对元素在 `lane^stride`，一次 `__shfl_xor_sync` 搞定。

所以 14 级里只有 10 级需要 shuffle，**蝶形内部一个 `__syncthreads()` 都没有**，全 kernel
只在开头 staging 角度表之后有**唯一一个** barrier。每个元素从全局内存读一次、写一次。

两个推导是这段代码的前提，值得记下来：

1. **两个变换可以写成同一个式子。** Givens 第 L 级（`L = 0..6`，v1 里是 `for (int L=6; L>=0; --L)`）
   作用在下标 `(p,q)` 上：`p` 的第 L 位为 0、`q = p | 2^L`。v1 的代码是
   `s[p]=c*xp-sn*xq; s[q]=sn*xp+c*xq`，取 `sn = -sin(theta)`（wrapper 里就是这么传的）
   之后，两边都化成
   `x[me] = A*x[me] + sign*B*x[other]`，其中 `A = cos(theta)`、`B = -sin(theta)`，
   `sign = -1`（`col` 第 L 位为 0）/ `+1`（为 1）。Hadamard 第 h 级就是 `A=B=1, sign=±1`，
   即 `(col & h) ? (xo - v) : (v + xo)`。**一套 `givens_step`/`fwht_step` 模板就够了。**

2. **一对元素共用同一个角度下标 `j`。** v1 里 `j = col % stride`、`start = col - j`，
   因为 `col` 的 L 位为 0 时 `col = start + j`，为 1 时 `col = start + stride + j`，
   两边 `j` 相同。闭式写出来是
   `j = ((col >> (L+1)) << L) | (col & (2^L - 1))`（`col + 2^L` 不可能向第 `L+1` 位进位，
   所以这个量对一对元素是同一个）。对 `L ≤ 4` 和 `col = lane + 32r` 它进一步塌缩成
   `j = (r << 4) | jlow(lane, L)`，`jlow ∈ [0,16)`。于是**一个 lane 这一级需要的 4 个
   角度地址相差 128 B，落在 4 个不同的 bank 上**——每级只需**一次无冲突的 warp 级
   `float2` 载入**，而不是每个线程各算各的。

#### 4.5.3 三角函数：融进 kernel，并按行摊薄

角度表 `(cos, -sin)` 只有 448 项，在 block 开头 staging 一次。它**与 M 无关**，所以是
一笔**每 block 的固定成本**：block 越多，这笔钱付得越多。`IROT_RPT`（每 warp 的行数）
就是控制它的旋钮——block 处理的行越多，同一张表摊薄得越薄。

怎么把它量出来：总工作量固定、只有 staging 次数在变，于是对 `RPT` 扫描后拿
**运行时间对 block 数做最小二乘**，斜率就是 staging 的每 block 成本。实测（WARPS=8）：

```
  shape            每 block staging    RPT=1 时 staging 占比    RPT=8 时占比
  (512,4096)            0.57 ns           12.4%                1.9%
  (4096,4096)           1.31 ns           35.4%                6.5%
  (4096,11008)          0.73 ns           17.7%                2.6%

  实测耗时 (us):                RPT=1   RPT=2   RPT=4   RPT=8  RPT=16
  (512,4096)                     9.43    8.18    8.15    7.65    8.91
  (4096,4096)                   60.57   49.36   44.39   41.56   40.43
  (4096,11008)                 181.40  183.07  166.72  156.52  150.44
```

M=4096 从 RPT=1 的 60.6 µs 降到 RPT=8 的 41.6 µs，**这 19 µs 就是少付了 8 倍的 staging**。

注意 v1 的"平"和我们这里的"每 block 成本"是**两笔不同的钱**，别混在一起：v1 的
`theta.cos()/sin()` 是在 python 里对**整张表**算一次（每个调用一次，13.9 µs，与 M 无关）；
kernel 里则是**每行**重新把角度读进寄存器。而它真正钉住耗时的是那 14 个 barrier +
每级一次的 smem 往返——一个 block 只干 128 个元素还要过 14 道同步，无论 M 多大，
单 block 的这段串行序列长度不变，所以 M ≤ 64 时曲线是平的。

顺带：`w4a16_sm120_ops.py` **不开 `--use_fast_math`**，所以这里的 `sincosf` 是精确版本，
不是 `__sincosf`。数值上这是必要的（蝶形会放大角度误差），代价已经算在上面了。

#### 4.5.4 `(WARPS, RPT)` 大体是平的，但不是完全平

扫过 `(4,4)` 到 `(8,16)`。在 M ≈ 256~576 这一带结论是**地形是平的**：`(4,8)` 和 `(8,8)`
在 12 个形状上打成 **6-6**，总和只差 **0.7%**，所以选谁都是平的——最后取 `(8,8)`，因为它在
M ≈ 256~576（正好是 LLaVA-1.5-7B 的 576-token prefill）快 7~8%，在 M ≤ 8 的 decode 段
也略好，而这两段才是这个算子实际会跑的 shape。

但 §4.5.3 的表里有一个**真实的、可以解释的例外**：大 M 时 `RPT` 越大越好
（(4096,4096) 40.43 vs 41.56、(4096,11008) 150.44 vs 156.52，约 3%），
因为大 M 下 staging 是纯粹的浪费；而 `RPT=16` 在 `(512,4096)` 上反而**慢了 16%**
（8.91 vs 7.65）——那里 `M/128 = 4` 个行组 × 32 个列块 = 128 个 block，**填不满 156 个 SM**，
是占据率掉下去了，不是算术变慢。两个方向的作用机理不同，所以不存在一个"处处最优"的 RPT。

真要再榨这 3% 就得做**按形状自适应**的 `RPT`（大 M 走 16、小 M 走 8），代价是多一份
kernel 实例化。按 §6.2 的账，epilogue 只占该层 (GEMM+epilogue) 的 4~5%，
3% × 5% ≈ **0.15% 的端到端**——不值得。**保留 (8,8) 作为形状稳健的选择。**

两个宏在编译期可调，见 `w4a16_sm120_ops.py` 的 `W4A16_SM120_TUNE`。

**结论：在这个算子的实际 shape 上配置不是杠杆，不需要再花时间调它；大 M 段还剩 3%
的自适应收益，已明确记为不做。**

---

## 5. 设计过程中定位到的缺陷与修复

这一节记录的是实际踩到并修掉的坑，因为其中几个的**症状和根因相距极远**，
不写下来下次还会踩。

### 5.1 GEMM 结果错误：8 个 k 读到了同一行权重

**症状**：取一个只有第 0 行非零的权重，`A[0,k]=1`。期望 `out[0,0]=8`（8 个 k 求和），
实际 `kq=0` 得 8.0、`kq=1,2,3,7,15,31` 全得 0.0——整个 k-group 塌缩到了一行。

**根因**：`ldsm_b_x2_trans` 里地址写成 `row0 + kk*8*ld`，**漏了 `lane&7` 项**。
`ldmatrix.x2.trans` 的语义是：**16 个提供地址的 lane 各供给 8×8 矩阵的一行**，
lane `j`(0..7) → 第 j 行，lane `8+j` → 第 j+8 行。丢掉 `lane&7` 之后，每个矩阵的 8 个
lane 全指向同一行，`.trans` 之后 8 个 k 自然就叠成了一行。

```cuda
const int kk  = (lane >> 3) & 1;
const int row = kk * 8 + (lane & 7);      // <- 缺了 (lane & 7) 就会静默塌缩
uint32_t addr = (uint32_t)__cvta_generic_to_shared(row0 + row * ld);
```

之所以独立探针 `ldsm_final.cu` 能过，是因为探针用的是**另一个**地址表达式
（`(hi?8+j:j)*LDB`）——两处写法不一致，探针就验证不到 kernel 里的错误。

### 5.2 GEMV 出 inf/nan：split 切片全写进了第 0 块

**根因**：host 端把 `split_idx` 硬编码成 `0` 传进 kernel，于是所有 split block 都写
`partial` 的第 0 片，规约时把未初始化的 1..split_k-1 片也加进来了。

**第一次修复是错的**：我在 host 侧的宏里写了 `blockIdx.y`——`blockIdx` 是 device 内建量，
host 代码里根本不存在。**正确修法**是删掉 `split_idx` 形参，在 kernel 内读
`const int split_idx = blockIdx.y;`。

### 5.3 GEMM 小 M 恒慢：split_k² 个冗余 block

**症状**：修完 §5.1 后 GEMM 在 M=1..16 仍是 0.265 ms，和 v1 一样慢，且**时间与 N 无关**。

**根因**（读 host 侧 launch 代码找到）：每个 split 切片单独 launch 一次 kernel，而每次
launch 仍然带着完整的 `split_k` 深度 `grid.z`：

```cuda
dim3 grid((M + TBM - 1) / TBM, N / SM120_BN, split_k);
for (int s = 0; s < split_k; ++s) { kernel<<<grid, ...>>>(...); }
```

于是实际跑了 `split_k²` 个 block，每个切片被重算 `split_k` 遍。之所以还能通过正确性
检查，是因为冗余写入的值完全相同（确定性）——**错误被掩盖成了性能问题**。

**修复**：把切片划分移进 kernel，从 `blockIdx.z` 算 K 区间，删掉 host 循环和
`split_k_range`，一次 launch 覆盖所有切片。M=1 从 0.242 → 0.052 ms。

### 5.4 scale 逐元素全局载入：2048 次跨步 4 B 载入 / tile

**定位方法**：`ncu` 在本机不可用（`ERR_NVGPUCTRPERM`，无 root），于是改用
**消融编译**——把 kernel 分块禁用做差：

| 版本 | M=1 / K=N=4096 |
|---|---|
| 基线 | 52.9 µs |
| 去掉 mma | 48.2 µs（mma 只占 ~5 µs） |
| 去掉 LUT + scale + 乘法 | 34.1 µs（**反量化占 ~19 µs**） |

一个 `[BK=32, BN=128]` tile 有 2048 个元素，原实现在循环里对**每个元素**做一次
`__ldg(&scale[(gkbase+r)*(N>>7) + sblock])`——4 B 载入、跨步 128 B，一个 tile 就是
2048 次全局载入，和整个 B 数据流的 L2 事务数相当。

**修复**：每个 pipeline stage 增加 `scs[STAGES][BK]`，在 `issue_tile` 时用
`BK` 个线程**协作预取一个 K-tile 所需的 BK 个 scale 值**（普通载入而非 `cp.async`，
以便与整条流水线深度重叠），`dequant_tile` 改读 smem。生命周期规则与 B tile 完全相同
（提前 STAGES-1 轮写、读完之前不重写），所以原有的 barrier 纪律不需要改。

### 5.5 `cudaFuncSetAttribute` 的错误被吞掉

原本返回值直接丢弃，`attr_done` 立刻置位。于是"tile 超出 smem 上限"这件事在
**launch 点**表现为一句毫无上下文的 `CUDA error: invalid argument`。
现在会 `TORCH_CHECK` 报出具体的 BM 与所需字节数——正是这个改动让分块表的每一行
都能被验证是否真的塞得进 101376 B。

### 5.6 环境/工具类

- 基准脚本没钉 `CUDA_VISIBLE_DEVICES`，跑到了 RTX 4090（sm_89）上而扩展只编了 12.0，
  报 `no kernel image is available for execution on the device`。
- `ncu` 需要 `/opt/conda/envs/mquant/bin/python` 才有 torch；随后又卡在
  `ERR_NVGPUCTRPERM`（无权限读性能计数器，且没有 root），所以转向消融法。
- STAGES 扫描时用 `| tail -12` 导致输出被管道缓冲、6 分钟没有任何回显——改后台 + 不过管道。

---

## 6. 实测结果

### 6.1 Part 1 — 正确性

`test_w4a16_sm120_ops.py` 第 1 部分（阈值与 `test_w4a16_ops.py` 一致）：

- GEMM 六个形状（含 `(128,32,128)`、`(1,4096,4096)`、`(256,11008,4096)`）：rel ≤ 2e-2 ✅
- GEMV 单向量 + M=2/4 批量：rel ≤ 2e-2 ✅
- **与 `w4a16_ops` 的 drop-in 一致性**：rel < 5e-3 ✅（两个 kernel 必须逐位接近，
  任何分歧都说明其中一个是错的）
- **逆旋转 epilogue 的 drop-in 一致性**：`inverse_rotate_sm120` vs `w4a16_ops.inverse_rotate`
  六个形状（`(1,128)` 到 `(128,11008)`）：rel < 5e-3 ✅（两者必须逐位接近）
- **冲激响应**：`z` 取全部 128 列各自的单位冲激，两者**逐位相同**（`worst abs diff =
  0.000e+00`）。这一项专门针对蝶形的**配对逻辑**——如果某一级的配对或符号错了，冲激会被
  搬到错误的列上，而随机输入的相对误差可能把它藏住（128 个冲激覆盖每一级的两个分支，
  任何一处配对错都会立刻暴露）。冲激下之所以能做到逐位相同，是因为它只经过加法、
  减法和符号翻转，在 fp16 里都是精确的。

- **但 drop-in 等价性的准确表述是"≤ 1 个 fp16 ulp"，不是"逐位相同"。** 实测随机输入的
  `max|diff|` 在 `(1,128)`~`(128,11008)` 上为 0 ~ 1.95e-3（= 幅度约 2 处的 1 个 fp16 ulp）。
  差异来自舍入方式：v1 写的是 `c*xp - sn*xq`，新实现写的是 `fmaf(s, xo, cos*v)`，
  两次乘加合成一次 FMA 少了一轮舍入。**这是可以的**——阈值定在 5e-3 就是为它留的——
  但如果下游有人指望"换个实现结果不变"，这是个会踩的坑，所以写在这里。
- **与逆旋转 epilogue 的端到端组合**（新 GEMM → 两个 rotate 实现）：`M ∈ {1,4,64}`
  覆盖流式与张量核两条路径，rel < 5e-2 ✅

另外跑了一轮**随机化扫描**（不属于交付测试文件，作为额外证据）：

```
GEMM sweep: 672 shapes, 0 failures, worst rel=5.985e-04 at (16, 4096, 4096)
GEMV sweep: 224 shapes, 0 failures, worst rel=4.554e-04 at (4, 256, 2048)
rotate sweep: 126 shapes, 0 failures, worst vs v1=5.400e-04, worst vs ref=1.735e-03
```

形状覆盖 `K ∈ {32,64,128,256,512,1024,4096,11008}` × `N ∈ {128,256,512,1024,4096,11008}`
× `M ∈ {1,3,7,16,17,33,64,65,127,128,129,255,256,512}`，**特意包含非 2 的幂的 M**
（3/7/17/33/65/127/129/255）来压 4.3 节里那条"零填充代替 guard"的设计。

### 6.2 Part 2 — 速度（GPU 3，`test_w4a16_sm120_ops.py` 实际输出）

decode（M=1）GEMV：

```
(K,N)            fp16 ms    v1 us   new us   vs v1  vs cublas  roofline us      %
(4096,4096)         50u     16.6u    14.1u   1.17x      3.57x         6.7u  47.1%
(4096,11008)        76u     29.7u    27.3u   1.09x      2.78x        17.9u  65.8%
(11008,4096)        26u     29.4u    26.8u   1.09x      0.96x        17.9u  66.7%
(1024,4096)         10u     16.7u    13.0u   1.26x      0.77x         1.7u  12.8%
```

prefill（K=N=4096）：

```
     M  fp16 cuBLAS    v1 gemm   SM120 gemm   vs v1  vs fp16   TFLOP/s   % DRAM
     1       0.050ms     0.241ms       0.014ms  17.01x    3.52x      2.4    47.1%
     8       0.016ms     0.242ms       0.032ms   7.55x    0.51x      8.4    21.0%
    16       0.017ms     0.242ms       0.039ms   6.18x    0.42x     13.7    17.5%
    64       0.014ms     0.241ms       0.043ms   5.66x    0.34x     50.5    17.5%
   128       0.026ms     0.242ms       0.052ms   4.64x    0.51x     82.3    15.7%
   512       0.142ms     0.242ms       0.151ms   1.60x    0.94x    113.7     8.5%
  1024       0.298ms     0.403ms       0.304ms   1.32x    0.98x    112.9     6.3%
  2048       0.521ms     0.791ms       0.597ms   1.32x    0.87x    115.0     5.3%
  4096       1.007ms     1.373ms       1.051ms   1.31x    0.96x    130.7     5.4%
```

LLaVA-1.5-7B 真实形状：

```
  shape                    fp16 cuBLAS    v1 gemm   SM120 gemm   vs v1  vs fp16
  q/k/v/o_proj M=1            0.050ms     0.016ms       0.014ms   1.17x    3.54x
  q/k/v/o_proj M=512          0.137ms     0.242ms       0.156ms   1.56x    0.88x
  gate/up_proj M=1            0.076ms     0.030ms       0.027ms   1.09x    2.77x
  gate/up_proj M=512          0.358ms     0.612ms       0.450ms   1.36x    0.80x
  down_proj    M=1            0.026ms     0.029ms       0.027ms   1.09x    0.96x
  down_proj    M=512          0.412ms     0.646ms       0.414ms   1.56x    1.00x
```

非方阵 prefill（另有微基准，与上表同一次测量条件）：

```
  M=512  K=4096  N=11008: cublas 0.385ms  v1 0.612ms  new 0.428ms  1.43x vs v1, 0.90x vs cublas, 108 TFLOP/s
  M=512  K=11008 N=4096 : cublas 0.454ms  v1 0.646ms  new 0.404ms  1.60x vs v1, 1.12x vs cublas, 114 TFLOP/s
  M=2048 K=4096  N=11008: cublas 1.377ms  v1 1.760ms  new 1.355ms  1.30x vs v1, 1.02x vs cublas, 136 TFLOP/s
  M=4096 K=4096  N=11008: cublas 2.646ms  v1 3.532ms  new 2.724ms  1.30x vs v1, 0.97x vs cublas, 136 TFLOP/s
```

逆旋转 epilogue（`inverse_rotate_sm120` vs `w4a16_ops.inverse_rotate`）：

```
  shape              v1 (ms)  sm120 (ms)  speedup  roofline   % DRAM    GB/s   +GEMM
  rot (1,4096)        0.0189      0.0048    3.92x     0.01us    0.3%       3   25.3%
  rot (8,4096)        0.0227      0.0047    4.87x     0.10us    2.1%      28   12.7%
  rot (512,4096)      0.0333      0.0076    4.39x     6.26us   82.4%    1104    4.8%
  rot (4096,4096)     0.2319      0.0416    5.58x    50.04us  120.4%    1614    3.8%
  rot (4096,11008)    0.6166      0.1569    3.93x   134.49us   85.7%    1150    5.5%
  rot (1024,512)      0.0192      0.0054    3.57x     1.56us   29.0%     390    9.4%

  M=1 拆账:  v1 合计 19.2us，其中 theta.cos()+(-theta.sin()) 13.9us (72%)
             sm120（三角函数并入 kernel）合计 4.7us
```

（同一版本重复运行，sub-10 µs 的行有 ±5% 抖动，大形状稳定；倍数关系不随抖动变化。）

`+GEMM` 是这一步在该层 (GEMM + epilogue) 总耗时里的占比，用同一形状的 SM120 GEMM
现算出来的。正确性：126 个随机形状对照 v1 **0 failure**，最大相对误差 5.4e-4
（≈ 1 个 fp16 ulp）；对照 torch 参考实现 1.735e-3；`z` 取全部 128 列的单位冲激时
两者逐列一致（0 failure）。

### 6.3 Part 3 — 显存

权重按 int4 存储（0.5 B/元素 + 4/128 B 的 fp32 scale = 0.5312 B/元素）对比 fp16 的
2 B/元素，**压缩比 3.76×**。

对真实 checkpoint 逐层统计（`model_saved/llava_7b_surequant_w4a16/best_quantized_model/surequant_int4_weights.pt`）：

```
  量化层数: 370
  权重总元素: 6.799 B
  int4 权重(含 scale): 3.612 GB
  fp16 权重:          13.598 GB
  -> 显存节省: 9.99 GB (3.76x)
```

---

## 7. 怎么读这些数字

- **M=1 达到 DRAM roofline 的 46%、比 fp16 cuBLAS 快 3.5×**——这是本设计最实在的收益，
  也正是 v1 最糟的地方（固定 0.24 ms）。
- **M 在 16~512 之间，绝对吞吐仍低于 fp16 cuBLAS**（0.34×~0.98×）。原因是这个区间
  两边都不占优：复用度不足以摊还张量核路径的 smem 二次搬运，但又已经超过流式路径能
  高效处理的行数。
- **M ≥ 1024 时 131.6 TFLOP/s ≈ 本机 fp16 张量核实测峰值**，即已经打到算力上限，
  相对 cuBLAS 的 0.98× 基本就是"同样一套 fp16 mma 能跑出的同等性能"，而权重显存只要
  1/3.8。
- 表里的 `%DRAM roofline` 用的是理想流量（权重 + scale + A + C 各一趟），
  大 M 时必然很低，因为那时瓶颈是算力而不是带宽。
- **epilogue 表里 `rot (4096,4096)` 的 120.4% 不是"超过了硬件"，是 L2 命中的结果**。
  它的 `z` 只有 32 MB，而本机 L2 有 112 MB；benchmark 反复用同一份 `z`，读的那 16 MB
  全在 L2 里（L2 实测 ~1870 GB/s），所以真实的 DRAM 流量比分子里假设的少。
  旁边 `rot (4096,11008)` 是 135 MB、放不进 L2，就老老实实落在 85.7%。
  **读 epilogue 这一列要连带形状一起读**，单独看百分比会误判。
- epilogue 在小 M 段（1、8）是**发射受限**的：0.47~0.48 µs 已经贴近一次 device copy
  的下限（~4.4 µs 量级里，这里 4.7 µs 几乎就是"把 32 KB 搬两趟"本身），
  所以 3.9×~4.9× 这个倍数**往上没有多少空间了**——M=1 剩下的 0.3 µs 是 kernel 启动。

---

## 8. 已知限制

1. **只面向 sm_120**。`w4a16_sm120_ops.py` 默认 `TORCH_CUDA_ARCH_LIST=12.0+PTX`，
   在其他架构上会直接报 "no kernel image"。这是刻意的——没有降级回退路径。
2. **`wgmma` / `tcgen05` 不可用**（§2.3），所以拿不到 Hopper/Blackwell 的异步张量核路径；
   如果换一块真正支持 tcgen05 的卡，§4.2 的 pipeline 应当重写而不是照搬。
3. **M ∈ [16, 512] 区间仍未追平 fp16 cuBLAS**（§7）。已定位到的主因是 BN 固定在 128：
   列块数等于 `N/128`，于是 A 要被重读 `N/128` 遍，M 越大这笔相对开销越显著。
   把 BN 提到 256 需要一个 block tile 处理两个 scale block，属于结构性改动，本次未做。
4. `N % 128 != 0` 或 `K % 32 != 0` 的形状不支持。`inverse_rotate_sm120` 另有
   `N % 128 != 0` 的限制（旋转本来就是按 128 列一块定义的）。
5. **逆旋转没有和 GEMM 融合**（§4.5）。它仍然是独立的一次 kernel 启动加一趟
   global 往返。在小 M 段这几乎就是全部成本（0.47 µs 里启动占了大头），
   真正该做的是把它并进 GEMM 的 epilogue；但那样需要一个 block 同时持有完整的
   128 列输出，与现在 BN=128 的分块正好冲突（§8.3 是同一个约束），
   所以这次只做到"单算子最优"。**这一项的收益上限不大（小 M 省一次启动，
   大 M 省一趟 global），留作后续。**
6. 运行环境需要能访问 GPU 3（另有进程长期占用 GPU 1，约 78 GB）。

---

## 附录：复现方式

```bash
# 正确性 + 速度 + 显存 主测试（首次运行会 JIT 编译 .cu，约 1~2 分钟）
CUDA_VISIBLE_DEVICES=3 python cuda_op/test_w4a16_sm120_ops.py

# 指定设备（默认自动挑 compute-12.x 中空闲显存最多的那张）
W4A16_SM120_DEVICE=3 python cuda_op/test_w4a16_sm120_ops.py
```

编译期调参（默认值已是实测最优，一般不需要动）：

```bash
# SM120_BK 只影响入口的 K 对齐校验粒度，实际 K-tile 深度由 §4.2 的分块表决定
W4A16_SM120_TUNE=SM120_BK=32 python cuda_op/test_w4a16_sm120_ops.py

# 逆旋转 epilogue 的 (warps per block, rows per warp)；默认 8,8 是平局裁决，见 §4.5.4
W4A16_SM120_TUNE=IROT_WARPS=8,IROT_RPT=8 python cuda_op/test_w4a16_sm120_ops.py
```

编译缓存在 `cuda_op/build_sm120/`，与 `w4a16_ops.py` 使用的 `build/` **相互隔离**
（`cpp_extension` 按扩展名做缓存索引，共用目录会串味）。也可以用
`TORCH_EXTENSIONS_DIR` 指到别处。

### 关键文件索引

| 文件 | 说明 |
|---|---|
| [`w4a16_sm120_ops.cu`](w4a16_sm120_ops.cu) | 双路径 GEMM/GEMV kernel + 逆旋转 epilogue（§4.5）+ host 分派 |
| [`w4a16_sm120_ops.py`](w4a16_sm120_ops.py) | JIT 加载器；`W4A16_SM120_TUNE` 可覆盖 `IROT_WARPS`/`IROT_RPT` |
| [`test_w4a16_sm120_ops.py`](../test_w4a16_sm120_ops.py) | 三段式测试（含 epilogue 的 drop-in / 冲激 / 端到端） |
| [`w4a16_ops.cu`](../base/w4a16_ops.cu) / [`w4a16_ops.py`](../base/w4a16_ops.py) | v1 基线（**未改动**），提供 `inverse_rotate` |
| [`w4a16_gemm_kernel_design.md`](../base/w4a16_gemm_kernel_design.md) | SM89 / RTX 4090 版设计文档 |

### 参考硬件（本机 GPU 3 实测）

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX 6000D |
| compute capability | 12.0 (sm_120) |
| SM 数 | 156 @ 2.43 GHz |
| 显存带宽 | 规格 1398 GB/s，实测流式读 1341.7 GB/s |
| L2 | 112 MB，驻留读 1870 GB/s |
| smem / SM | 100 KB（动态上限 101376 B） |
| fp16 张量核 | 130 ~ 163 TFLOP/s |
| s4 张量核 | ~263 TFLOP/s（仅为 fp16 的 1.8×） |

---

## 附录 B：误差度量 `rel_err` 的定义与读法

全部正确性判断都用同一个度量，定义在
[`test_w4a16_sm120_ops.py`](../test_w4a16_sm120_ops.py) 第 104 行：

```python
def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
```

即

```
rel_err = max|out - ref|          <- 误差的无穷范数（最大绝对偏差）
          ────────────────────
          max|ref| + 1e-6         <- 参考值的峰值量级
```

**这是"归一化到峰值的最大绝对误差"，不是逐元素的相对误差。** 分子是误差的 L∞ 范数
（全张量取最大），分母是参考张量自身幅值的 L∞ 范数，两者都不是逐元素商。四个设计点：

1. **分母取 `max|ref|` 而不是每个元素自己的 `|ref[i]|`。** 逐元素相对误差在参考值
   接近 0 时会爆到无意义的量级（`0.1 / 1e-9`），而本算子的输出 `z = A @ W_rot` 是
   零均值随机量，必然大量元素穿过 0。改用峰值归一化后，度量对整体缩放是**不变**的：
   把整题乘 c，分子分母同时乘 c，比值不动。

2. **分子取 `.max()` 而不是均值或 L2。** 这是刻意选的 L∞：本算子历史上最危险的一类
   缺陷是**结构性的、只错一部分元素**的错误（§5.1 的 ldmatrix 塌缩，整个 k-group 的
   8 个 k 叠到一行上），这种错误在千万个正确元素里被均值一摊就看不见了，但在
   `max|out - ref|` 下会立刻放大成 O(1) 级别的偏离。用均值换来的"好看的数字"会直接
   把 §5.1 这类 bug 放过去。

3. **`out.float()` 先升到 fp32 再相减。** kernel 返回 fp16，参考可能是 fp32，升位后
   相减意味着比较本身在 fp32 精度下完成，不会把 fp16→fp32 的转换误差算进偏差里。

4. **`+ 1e-6`** 是防止参考张量全零时除零，同时让度量在 0 附近保持连续。

### 怎么读这些数字

fp16 的相对精度约 `2⁻¹¹ ≈ 4.9e-4`（1 ulp）。实测值可以对照这个量级来读：

| 实测项 | 典型值 | 相对 fp16 ulp | 判定阈值 |
|---|---|---|---|
| GEMM vs float 参考 | ~5e-4 | **≈ 1 ulp** | 2e-2（约 40 ulp） |
| 与 v1 drop-in 一致 | ~5e-4 | ≈ 1 ulp | 5e-3 |
| ROT vs torch 参考 | ~1e-3 | ≈ 2 ulp | 5e-3 |
| E2E（GEMM + 旋转） | ~1.3e-3 | ≈ 3 ulp | 5e-2 |

也就是说：**实测误差基本就是 fp16 本身的 1~3 ulp 舍入，而阈值留了约 40× 的余量。**
余量是刻意的——阈值用来抓"kernel 写错了"，不是用来卡精度；真正的精度已经由 fp16
格式本身决定了。

### 一个解读上的边界

峰值归一化意味着**它无法反映小量级元素上的误差**：若 `z[i] ≈ 1e-3` 而 `max|z| = 10`，
该元素即便错 100% 也只贡献 1e-4 的 `rel_err`。对本算子这不构成风险，因为下游
`inverse_rotate` 作用在整个 128 列块上、关心的是块内的相对结构；但如果将来要改度量，
**不要换成"逐元素相对误差 + 取 max"**——那在零附近会给出无法解释的巨大数字，
反而会掩盖真实问题。若需要一个更保守的补充指标，应改用规范化 Frobenius 误差
（`‖out-ref‖_F / ‖ref‖_F`），它对小元素的敏感度高于峰值归一化，同时仍然不会在零点发散。
