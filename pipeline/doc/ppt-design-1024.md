# PPT 设计要点：W4A16 / W4A4 推理 CUDA 算子（SM120）

> 依据：cuda_op/opt2 源码（w4a16_sm120_ops_opt2.cu、act_quant_sm120.cu、w4a4_sm120_ops.cu、rmsnorm_sm120.cu）与 pipeline/doc 中已记录的测量。未重新跑测试。正文 5 页，附录仅供理解，不用于 PPT。

---

## 第 1 页：概览与核心结论

**算子归属核对**
- pipeline 通过 `component/paths.py` 与 `component/cuda_ext.py` 引用的 4 个 CUDA 源文件，全部位于 `cuda_op/opt2`。运行时由 `cpp_extension.load` 直接编译这些源码，没有其他目录的算子依赖。

**核心结论**
1. **W4A16**：prefill（M > 8）走 `mma.sync` 张量核 GEMM；decode（M ≤ 8）走 CUDA Core 上的流式 GEMV，属于访存受限。
2. **W4A4**：激活是伪量化（模拟量化），反量化为 fp16 后仍用 fp16 计算，不是 INT4×INT4 整数张量核计算。张量核仅在 prefill 路径中使用。
3. **逆旋转**：输出端的逆旋转是同一个 kernel、同一套参数；W4A4 额外在输入端做一次逆变换。

---

## 第 2 页：W4A16 算子设计

**数据格式**
- 权重为 int4，两个值打包进 1 个 uint8。
- scale 为 fp32，按（输入行 k，128 列输出块）存储。scale 随 k 变化，反量化后的乘积无法因式分解出整数主循环，因此整数张量核难以直接利用。

**推理路径分流**

分流只依据输入行数 M。三条路径的差别在矩阵乘阶段，之后的归约与输出端逆旋转相同。

| 输入规模 M | 推理阶段 | ① 矩阵乘 | ② 部分和归约 | ③ 输出端逆旋转 | 是否用张量核 |
|---|---|---|---|---|---|
| M ≤ 4 | 解码（decode） | 流式 GEMV | 切分 K 时需要 | 输出端逆旋转 | 否 |
| 5 ≤ M ≤ 8 | 小批量 | 流式 GEMV | 切分 K 时需要 | 输出端逆旋转 | 否 |
| M > 8 | 预填充（prefill） | 张量核 GEMM | 切分 K 时需要 | 输出端逆旋转 | 是 |

**子模块作用**
- **流式 GEMV**：在 CUDA Core 上做 FMA 累加。每个线程负责若干输出列，部分和留在寄存器中；权重以 4-bit 形式读取，反量化与乘 scale 同步完成。M ≤ 8 时访存是瓶颈，流式读取权重最直接。
- **张量核 GEMM**：用矩阵乘加指令做分块计算。权重分块经多级流水线预取，int4 先反量化为 fp16 再送入张量核累加。M > 8 时计算量增大，张量核的收益才能体现。
- **部分和归约**：沿 K 维切分（split-K）时，把各切片的部分和按固定顺序相加。结果确定，不用原子加。
- **输出端逆旋转**：对矩阵乘结果做输出维的逆旋转并加 bias，得到最终输出。三条路径共用同一实现，见第 4 页。

**张量核 GEMM 的关键设计**
- `cp.async` 多级流水线，隐藏 DRAM 访问延迟；用 `ldmatrix` 取 fragment。
- 反量化使用 256 项查找表（int4 对 → half2），再乘以 scale，写入 shared memory。
- 块大小 BM 随 M 自适应（16/32/64/128），配合 split-K 填满 156 个 SM。

**未采用的方案**
- wgmma / tcgen05 / TMA：源码注释称 sm_120 上 wgmma、tcgen05 被 ptxas 拒绝，TMA 收益不明显。
- 整数 int4 mma：实测约为 fp16 的 1.8 倍（不是 4 倍），且 k 相关 scale 无法放入整数主循环。
- 流式路径的依据：M=1、K=N=4096 时，流式路径 24 µs，张量核路径 53 µs（源码注释实测）。

---

## 第 3 页：W4A4 算子设计

**计算定义**
- 4-bit 权重 + 4-bit 对称激活量化（按 128 块取 absmax，截断比例 clip，qmax=7）。
- 激活变换链：哈达玛变换（FWHT）→ 吉文斯旋转（Givens）→ 量化/截断 → 逆吉文斯 → 逆哈达玛，输出仍为 fp16 的 x̂。
- 之后的 GEMM 与 W4A16 相同，权重和激活都以 fp16 参与计算。严格说是"4-bit 权重 + 伪量化激活"。

**推理路径分流**

分流依据是输入行数 M。M ≤ 4 时激活变换融合进矩阵乘；M > 4 时激活变换独立完成，之后的矩阵乘分流与 W4A16 相同（见第 2 页）。

| 输入规模 M | 推理阶段 | ① 激活侧处理（旋转 → 4-bit 量化 → 逆旋转） | ② 矩阵乘 | ③ 部分和归约 | ④ 输出端逆旋转 | 是否用张量核 |
|---|---|---|---|---|---|---|
| M ≤ 4 | 解码（decode） | 融合进矩阵乘，在块内完成，不单独写回 | 流式 GEMV | 切分 K 时需要 | 输出端逆旋转 | 否 |
| 5 ≤ M ≤ 8 | 小批量 | 独立完成，结果以 fp16 写回 | 流式 GEMV | 切分 K 时需要 | 输出端逆旋转 | 否 |
| M > 8 | 预填充（prefill） | 独立完成，结果以 fp16 写回 | 张量核 GEMM | 切分 K 时需要 | 输出端逆旋转 | 是 |

**子模块作用**
- **激活变换（旋转 → 4-bit 量化 → 逆旋转）**：输入端的完整往返。先用符号翻转、哈达玛变换（FWHT）和吉文斯旋转把激活映到更利于量化的域；每 128 个元素取一个绝对值最大值确定 scale，再取整并截断到 4-bit 范围；再做逆旋转回到原始域，得到 x̂（fp16）。
- **融合 GEMV（仅 M ≤ 4）**：不单独生成 x̂，每个 CTA 只为自己负责的 K 段在 shared memory 中重建激活块，随即做流式累加。省去一次 launch 和激活写回；代价是同一激活块被多个 N 方向的 CTA 重复重建。
- **流式 GEMV / 张量核 GEMM**：与 W4A16 相同的矩阵乘。权重仍为 4-bit，激活为 x̂（fp16），计算在 fp16 上进行，不是整数张量核计算。
- **部分和归约**：沿 K 维切分时，把各切片的部分和按固定顺序相加。融合路径由独立的归约 kernel 完成。
- **输出端逆旋转**：与 W4A16 为同一实现，对矩阵乘结果做输出维逆旋转并加 bias，见第 4 页。

**分流依据与设计原因**
- **计算特征不同**：decode（M=1 至 4）每步只有 1 至 4 行，权重要完整读取一遍，属访存受限；融合省下的独立 launch 与激活读写在这里占比高。prefill（LLaVA 视觉 576 token 量级）是计算受限的 GEMM，独立激活 kernel 的开销相对很小。
- **实测收益支撑 decode 融合**：W4A4 generate（eager）每 token 从约 15.1 ms 降至 13.6 ms，提升约 11%；graph 模式下收益消失（optimize_infer.md 第 8 节）。
- **阈值 4 是 kernel 支持范围，不是实测交叉点**：融合 kernel 按 1 至 4 行实例化（激活缓存与累加器寄存器随行数增长）。M>4 时融合的重建工作随 M 增长，且每个 N 方向 CTA 重复重建（约 ceil(N/1024) 次），这一判断基于结构推断，未单独测量。
- **5 至 8 行走流式 GEMV**：W4A4 融合 kernel 不支持 M>4；W4A16 的流式与张量核交叉点（M≈8 至 16）是实测值（K=N=4096：M=8 时流式 35 µs 对张量核 53 µs，M=16 时流式 91 µs 对张量核 53 µs）。

**设计要点**
- 激活变换为 warp-per-块：寄存器 + warp shuffle 完成整个蝶形变换，只读写一次激活。单次约 7 µs（原 PyTorch 路径约 1.75 ms，M=1）。
- 融合 decode 与"独立激活 kernel + W4A16 GEMV"的结果逐位相同，省去一次 launch 和一次激活写回。

**独立激活变换算子 act_rotate_quant 的设计**
- **作用**：M > 4 时，在矩阵乘之前把输入激活 x 变成 x̂。它先把数据"搅匀"，再按块压成 4-bit，最后"搅回去"，输出仍是 fp16。
- **为什么先搅匀**：激活中个别元素往往特别大。若直接按块取最大值定 scale，大值会拉大整块 scale，其余小值大多被量化成 0。先做旋转，能让块内各值大小更接近，再量化时损失更小。
- **处理方式**：每行按 128 个元素切块。一个 warp（32 个线程）处理一块，每个线程持有 4 个值，全部留在寄存器中，不使用 shared memory。块内数据交换只用 warp shuffle，因此不需要 `__syncthreads()`（块内所有 warp 的汇合点）。网格为 (K/128, M)。
- **算法步骤**（对应 act_quant_sm120.cu）：
  1. **符号翻转**：每个位置乘上标定得到的 ±1，打乱数据的规律。
  2. **哈达玛变换（FWHT）**：128 个值分 7 轮两两相加或相减，每个输出都混合了全部输入；乘 1/√128 保持数值尺度。
  3. **吉文斯旋转**：7 轮，每轮把 64 对值各做一次二维旋转，角度来自标定，以 (cos, sin) 形式保存。
  4. **取绝对值最大值**：每线程先取自己 4 个值的最大，再用 warp shuffle 归约得到整块的 absmax。
  5. **定 scale**：scale = absmax × 截断比例 clip ÷ qmax（qmax = 7），下限 1e-8 防止除零。截断比例小于 1 时，会主动舍弃极端值，以换取大多数值的精度。
  6. **4-bit 量化（伪量化）**：每个值除以 scale 取整（就近取偶），夹到 [−8, 7]，再乘回 scale。结果仍是浮点数，但每块只剩 16 种取值。
  7. **逆旋转**：按相反顺序做吉文斯逆变换（角度取负，6 轮到 0 轮），再做一次哈达玛变换。哈达玛变换与自身互逆，两次之后回到原始域，最后乘回符号与 1/√128。
  8. **写回**：输出 x̂（fp16），每个元素只写一次。
- **一句话概括**：先把数据搅匀，按块压成 4-bit，再搅回原样。所有参数（符号、角度、clip、qmax）来自标定，scale 则在运行时按（行，128 块）现算。

---

## 第 4 页：逆旋转对比（W4A16 vs W4A4）

**输入端与输出端的含义**
- 线性层 y = W·x 中，x 的维度是输入维（K，in_features），y 的维度是输出维（N，out_features）。
- **输出端旋转 R_o**：作用于权重的输出维。GEMM 得到的是旋转域中的结果 z，之后经 R_o^T 还原为 y。W4A16 与 W4A4 都有这一步，实现是同一个 `inverse_rotate` kernel。
- **输入端激活变换 P**：作用于激活的输入维 x。W4A4 在量化前对 x 做 P 的正向变换，量化后再做 P^T 的逆变换，得到 x̂。x̂ 仍是 fp16，位于原始域，再与权重相乘。W4A16 没有这一步。
- 之所以不把 P 合并进权重（W → W·P^T），是因为那需要重新标定并改写 4-bit 权重码，代价高于收益（rot-optimize.md 第 5.2 节）。

**数学形式**
- W4A16：y ≈ R_o^T · Q(R_o W) · x，旋转只在输出端。
- W4A4：y ≈ R_o^T · Q(R_o W) · P^T · Q_a(P x)，输入端多一对 P / P^T。其中 P^T 即激活逆变换，已在激活 kernel 中完成。

| 对比项 | W4A16 | W4A4 |
|---|---|---|
| 输出端逆旋转 R_o^T | `inverse_rotate_sm120`，GEMM 之后，融合 bias | 同一 kernel、同一参数布局，完全相同 |
| 输入端逆变换 P^T | 无 | 融合前为独立 kernel；融合后位于 GEMV 内，位于量化之后 |
| 三角函数 | 输出逆变换 kernel 内现算 sincos | 输入端使用预计算的 cos/sin 表 |
| 冗余计算 | 无 | decode 融合路径中，同一激活块被重建 ceil(N/1024) 次 |
| 实测占比 | 文档中未单独测量 | W4A4 融合前单步 GPU 时间 7.54 ms，其中 inverse_rotate 0.58 ms（约 8%） |

**要点解释：逆旋转如何用寄存器 + shuffle 完成**
- **问题**：逆旋转要对每个 128 维向量做 14 级蝶形变换（7 级 Givens⁻¹ 加 7 级 FWHT⁻¹）。早期实现把整个向量放在 shared memory 中，每级写一遍、读一遍，共 28 次往返，并且每级都要同步线程。
- **关键观察**：128 个数分给一个 warp 的 32 个线程，每个线程只需 128 ÷ 32 = 4 个数，正好放进 4 个寄存器。整个向量可以常驻在寄存器中，不必放进 shared memory。
- **列的分配**：第 l 号线程持有列 l、l+32、l+64、l+96。蝶形中配对元素的距离（stride）决定了通信方式：
  - 距离 64 和 32：配对的两个元素属于同一线程的不同寄存器，直接读本线程寄存器即可，无需通信。
  - 距离 16 至 1：配对的两个元素属于同一 warp 的不同线程，用 `__shfl_xor_sync` 让线程直接从对方寄存器取值。
- **shuffle 的含义**：warp 内线程之间的直接数据交换指令，数据从一个线程的寄存器进入另一个线程的寄存器，不写入任何内存；同一 warp 的线程同步执行，shuffle 本身即为 warp 内的同步，不需要 `__syncthreads()`。通俗地说，相邻的人直接传纸条，而不是先放到公告板上再去取。
- **shared memory 里还剩什么**：只有只读的旋转角表（每块 448 个 cos/sin）和符号表（128 个）。它们对 CTA 内所有 warp 相同，需要广播读取，因此放在 shared memory 中，每个 CTA 加载一次。
- **数据流**：每个元素从 global memory 读一次进寄存器，14 级变换全部在寄存器内完成，最后写回 global memory 一次。
- **为什么快**：省去 28 次 shared memory 读写和 14 次同步（旧实现每级一次 `__syncthreads`）。寄存器访问延迟远低于 shared memory，shuffle 的开销也远小于"写内存、同步、读内存"。旧实现在 (M,N)=(4096,4096) 下实测 0.236 ms（285 GB/s）；源码注释认为同样的数据量按访存带宽仅需约 25 µs，这是估计值，本文档未复测新实现的耗时。
- W4A4 的激活变换（act_quant_sm120.cu）采用相同的寄存器 + shuffle 结构。

**结论**
- 输出端逆旋转在两者之间是可复用的同一实现。
- W4A4 的真正区别是输入端的完整往返（P 正向变换、4-bit 量化、P^T 逆变换），三步在同一个激活 kernel 中完成，而不只是"多一次逆变换"。
- 输出端逆旋转不可删除：残差流未旋转，R_o^T 必须保留（rot-optimize 5.4 节）。

---

## 第 5 页：推理加速的关键设计与局限

**关键设计**
1. **低比特权重 + 分块 scale**：加载峰值显存由 fp16 的 13.5 GB 降至约 4.0 GB（W4A16 4026 MiB，W4A4 4064 MiB，allocated）。
2. **按规模分流**：decode 用流式 GEMV（访存受限），prefill 用张量核 GEMM（计算受限）。
3. **旋转融合**：逆旋转用寄存器 + shuffle 完成，不经 shared memory 往返；激活变换由 1.75 ms 降至约 7 µs。
4. **框架层配合**：decode 使用 CUDA Graph 回放；q/k/v、gate/up 共享输入时合并为一次 GEMM 加一次逆旋转；RMSNorm 融合；去除每次 forward 中的冗余 host 操作。

**局限与后续方向**

- **W4A4 的 4-bit 激活无整数张量核收益**。若要真正加速，需要解决 k 相关 scale 与整数 mma 的适配问题，并评估收益。
- **融合 decode 的收益依赖执行模式**：eager 模式下有约 11% 收益，graph 模式下每层反而慢约 2%。
- **激活重建存在冗余**：每个 N 方向的 CTA 都重建同一块，理想情况只重建一次，可省约 5%（约 0.42 ms/token）。
- **删除激活侧 P^T 的代价**：需要改写 W4A4 权重码，预计节省约 3%，代价高于收益，暂不建议。
- **数值注意**：反量化时 fp32 scale 先被转换为 fp16 再相乘，其对精度的影响尚未评估。
- **测量口径**：不同会话之间 fp16 基线漂移明显（同机存在其他负载），只应比较同一时段内的 A/B 结果。

---

## 附录：算子设计关键细节（用于理解，不用于 PPT）

> 本附录按源码 `cuda_op/opt2` 整理，参数均来自源码常量或注释。数值正确性未在本次重新验证。

### A. W4A16 算子

#### A.1 数据布局与计算契约
- 计算定义：`z[m,n] = Σ_k A[m,k] · (code[k,n] · scale[k, n>>7])`。
- 权重 `packed` 形状为 [K, N/2]，每字节两个 int4，低 nibble 对应偶数列，高 nibble 对应奇数列，补码表示。
- scale 形状为 [K, N/128]，粒度是"每个输入行 k × 每 128 个输出列"。它随 k 变化，不是每输出通道一个。这一点是理解整数 mma 为何不适用的关键。
- 旋转只作用在输出维：权重侧 `z = R_o · W`，推理后用 `inverse_rotate` 计算 `R_o^T · z` 并加 bias。W4A16 没有输入侧旋转。

#### A.2 分流：流式 GEMV 与张量核 GEMM
入口有两层分流，容易混淆：
- Python 侧 `qlinear.py` 中 `w4a16_matmul`：`M ≤ 4` 调用 `w4a16_gemv_sm120`，否则调用 `w4a16_gemm_sm120`。
- C++ 侧 `w4a16_gemm_sm120`：`M ≤ 8`（`kStreamMaxM`）内部仍转到流式路径，`M > 8` 才进入张量核。

因此实际是：`M ≤ 8` 全部是流式 FMA 路径，`M > 8` 是张量核路径。

#### A.3 流式 GEMV（CUDA Core，decode 与小批次）
- 思路：每个权重字节只读一次，访存是瓶颈，因此不需要 shared memory 双重搬运。
- 线程组织：256 线程/CTA，每线程负责 COLS=4 或 8 个连续列；一次 uint32 读取 8 个 nibble。
- 累加：每线程持有 `MAXM × COLS` 个 fp32 累加器，约束为 `MAXM × COLS ≤ 64`，保证累加器留在寄存器中。这也是 M=8 时 COLS 降为 4 的原因。
- 输入 x 与 scale 列通过 shared memory 暂存；反量化与乘法融合在 FMA 中，全程 fp32。
- split-K：`split_k` 使 CTA 总数尽量覆盖 156 个 SM。规则是 `nblocks_n = N/(256·8)`，若小于 156 则 `split_k = ⌈156/nblocks_n⌉`，并上限为 `K/64`。
- 每个 split 写入 fp32 的 partial 切片，再由固定顺序的 reduce kernel 求和，因此结果确定，不用原子加。

#### A.4 张量核 GEMM（prefill，M > 8）
- 图块：`BM × 128 × BK`，BN 固定为 128，等于一个 scale 块宽度，因此一个 CTA 只需一列 scale。
- BM 随 M 取 16/32/64/128，BK 取 64（K 能被 64 整除时）或 32。BM 选择的依据是避免小 M 时浪费 mma 算力。
- 流水线：`cp.async` 多级（STAGES 随 tile 变化，受 shared memory 上限约束）。prologue 预取 STAGES-1 个 tile，主循环每轮两次 `__syncthreads`：第一次确认上一轮 mma 完成、可以覆盖该 stage；第二次确认当前 stage 反量化完成。
- 反量化：用 256 项查找表（以打包字节为索引，输出一个 half2 对，即两个 int4 值），再与 `half2(scale)` 相乘，写入 shared memory 的 fp16 B 块。查找表用 1 次 LDS 完成两个值的解码。
- 计算：`ldmatrix`（A 用 x4，B 用 x2 并转置）取 fragment，`mma.sync.m16n8k16`，fp16 输入、fp32 累加。
- 输出：fragment 先经 shared memory 中转，再合并写回；split-K 时写 partial，之后由 reduce 求和。
- 数值注意：反量化路径中 scale 先被转为 fp16 再相乘，与流式 GEMV 的 fp32 乘法精度不同。两条路径的结果不逐位相同。

#### A.5 为什么不用 wgmma、tcgen05、TMA、整数 mma
- 源码注释说明 sm_120 上 wgmma 与 tcgen05 被 ptxas 拒绝；TMA 可以编译，但权重流只有 0.5 字节/元素且已经合并访问，收益不明显。
- 整数 s4 mma 实测约为 fp16 的 1.8 倍而非 4 倍，并且 k 相关的 scale 无法因式分解出整数主循环。

### B. W4A4 算子

#### B.1 定义
- 权重与 W4A16 完全相同（同样的 packed 布局、k×128 scale、输出端旋转）。
- 激活在每个 128 块上做"旋转 → 4-bit 量化 → 逆旋转"，结果 x̂ 仍是 fp16，位于原始域。
- 激活量化公式：`z = G(H(x))`，`s = max(absmax(z)·clip/qmax, eps)`，`ẑ = clamp(round(z/s), -8, 7)·s`，`x̂ = H⁻¹(G⁻¹(ẑ))`。其中 qmax = 7，round 为向偶舍入（`rintf`）。
- 激活 scale 是运行时按"每行 × 每 128 块"动态计算的，只有旋转参数（signs、θ）和截断比例 clip 来自标定。

#### B.2 为什么不是整数张量核计算
- 4-bit 量化的网格只在"旋转域"内成立；逆变换把它混合回原始域，x̂ 不在整数网格上。
- 因此 GEMM 仍需 fp16 权重与 fp16 激活参与计算。W4A4 实际是"4-bit 权重 + 伪量化激活"，4-bit 的精度收益来自数值取值范围，而非算术位宽。
- 这是本文档此前"不是 INT4×INT4 整数张量核"结论的依据。

#### B.3 激活变换的 kernel 实现（`act_quant_sm120.cu`）
- 线程映射：grid = (K/128, M)，每个 warp 处理一行的一个 128 块，每个 lane 持有列 `{l, l+32, l+64, l+96}`。
- 蝶形分解：stride 32 与 64 在 lane 内部完成（寄存器互换），stride 16 到 1 用 `__shfl_xor_sync`。整个变换无需 `__syncthreads`。
- 步骤顺序：符号翻转 → FWHT（未归一化，乘 1/√128）→ Givens 0→6 → absmax（warp 内 shuffle 归约）→ 量化与截断 → Givens 逆序 6→0（角度取负）→ FWHT → 乘符号与 1/√128 → 写回 fp16。
- 角度以 (cos, sin) 对的形式存为 float2，每个块 448 个（7 级 × 64 对），每个 warp 一次性加载到寄存器。

#### B.4 两条推理路径
- **decode（M ≤ 4）**：`w4a4_gemv_sm120` 把激活变换融合进流式 GEMV。
  - CTA 为 (⌈N/1024⌉, split_k)，256 线程，每线程 4 列。
  - 每个 CTA 为自己的 K 段在 shared memory 中重建激活块 `s_x`，只有前 M 个 warp 参与变换，其余 warp 在 `__syncthreads()` 处等待。
  - 之后的累加与 W4A16 GEMV 完全相同，最后归约 partial。
  - 冗余：同一激活块被 ⌈N/1024⌉ 个 CTA 各重建一次。rot-optimize.md 第 9 节测得重建耗时约占融合 kernel 的 14%。
  - Launch 次数：每线性层 3 次（gemv、reduce、inverse），原先为 4 次。
- **prefill（M > 4）**：`act_rotate_quant` 独立 kernel → W4A16 GEMM（或流式路径，取决于 M ≤ 8）→ `inverse_rotate`。
- decode 融合路径与"独立激活 kernel + W4A16 GEMV"的结果按源码注释逐位相同，因为 K 切分、列分块与累加顺序一致。

### C. 逆旋转（两者共用的 `inverse_rotate_sm120`）
- 输入 z [M,N] fp16，输出 `R_oᵀ z + bias`。每个 128 块的变换顺序：Givens⁻¹（stride 64→1，角度取 -θ），然后 FWHT⁻¹（stride 1→64），最后乘符号与 1/√128。
- 实现：每个 warp 处理一行的一个 128 块，寄存器 + shuffle 蝶形。
- 三角函数在 kernel 内对本块 448 个角度现算 sincos，写入 shared memory，由每个 warp 的 RPT=8 行摊销；因此每个 CTA 只有一次 `__syncthreads`。
- 网格：(⌈M/64⌉, N/128)，每 CTA 8 个 warp、每 warp 8 行。
- bias 在写回时融合相加。
- W4A16 与 W4A4 的输出端逆旋转使用同一个函数、同一套参数布局；区别仅在于 W4A4 的输入端还有一次激活变换。

### D. 易混淆点速查

| 问题 | 答案 |
|---|---|
| W4A16 的 scale 按什么粒度？ | 按（输入行 k，输出 128 列块），不是按输出通道 |
| W4A4 的激活 scale 是静态的吗？ | 否，运行时按（行，128 块）动态计算；只有旋转参数与 clip 来自标定 |
| 张量核在哪些路径上用？ | 只在 M > 8 的 GEMM 中；decode 融合 GEMV 与 5 到 8 行的流式路径都不用 |
| 结果是否确定？ | 是，split-K 用固定顺序 reduce，不用原子加 |
| 两条 GEMM 路径数值是否一致？ | 不逐位相同：张量核路径 scale 先转 fp16，流式路径全程 fp32 |
| W4A4 为何 decode 融合？ | 减少 launch 与中间激活写回；代价是块重建冗余 |
| W4A4 的 P^T 能删吗？ | 不能直接删，需改写权重码（见 rot-optimize.md 第 5.2 节），代价高于收益 |

### E. 代码级推理路径流程图（原第 2、3 页流程图，保留备查）

#### E.1 W4A16
```text
输入 x [M, K] fp16
  │
  ▼
W4A16Linear.forward（无激活变换，qlinear.py）
  │
  ▼
w4a16_matmul(x, packed, scale)（cuda_ext.py，按 M 分流）
  │
  ├── M ≤ 4 ──────► w4a16_gemv_sm120 ─┐
  │                                   ├─► stream_gemm：流式 FMA kernel ─► split-K 归约
  ├── 5 ≤ M ≤ 8 ──► w4a16_gemm_sm120 ─┘
  │
  └── M > 8 ──────► w4a16_gemm_sm120 ─► choose_tile 选 BM 与流水线深度
                                        ─► 张量核 GEMM kernel ─► split-K 归约（split_k > 1）
  │
  │  两条路径均得到 z [M, N]（旋转域）
  ▼
inverse_rotate（cuda_ext.py）─► inverse_rotate_sm120：输出端 R_o^T + bias
  │
  ▼
输出 y [M, N] fp16
```

#### E.2 W4A4
```text
输入 x [M, K] fp16
  │
  ▼
W4A16Linear.forward（act_enabled = True，qlinear.py）
  │
  ├── 分支 A：M ≤ 4（decode）
  │     w4a4_gemv（cuda_ext.py）─► w4a4_gemv_sm120
  │       ├ w4a4_gemv_kernel<MAXM>：每个 CTA 重建自己 K 段的激活块，同时做 FMA 累加
  │       └ w4a4_reduce_kernel：固定顺序求和 split-K
  │
  └── 分支 B：M > 4（prefill）
        act_rotate_quant（cuda_ext.py）─► act_rotate_quant_sm120：x → x̂（fp16，原始域）
        │
        ▼
        w4a16_matmul(x̂, packed, scale)
          ├ 5 ≤ M ≤ 8：流式 GEMV（同 E.1）
          └ M > 8：张量核 GEMM（同 E.1）

  两个分支均得到 z [M, N]（旋转域）
  │
  ▼
inverse_rotate（cuda_ext.py）─► inverse_rotate_sm120：输出端 R_o^T + bias
  │
  ▼
输出 y [M, N] fp16
```

### F. CUDA Graph 解码推理（infer_full_qt.py 的 graph 模式）

#### F.1 调用链
- `infer_full_qt.py`：`generate_new_tokens(..., mode="graph")` 调用 `generate_graphed(model, inputs, max_new_tokens, eos_token_id, suppress_eos)`。`--decode` 默认同时运行 generate 与 graph 两种模式，`generate` 分支则调用 HF 的 `model.generate`。
- `component/decode.py`：`generate_graphed` 是整个流程的入口，分为四步：静态 cache 建立与 prefill、单步函数定义、捕获 CUDA graph、逐 token 解码循环。

#### F.2 关键函数与对应操作
| 步骤 | 代码位置（decode.py） | 作用 |
|---|---|---|
| 静态 KV cache | `StaticCache(config=text_config, max_batch_size=1, max_cache_len=prompt_len + max_new_tokens)` | 预分配定长 cache，每步写入固定位置，使 graph 中的内存地址不变 |
| 合并后长度 | `merged_prompt_length`、`image_token_count` | 按 LLaVA 展开后的长度（如 576 个图像 token）计算 prompt_len，决定 cache 大小与解码起始位置 |
| prefill | `model(input_ids, pixel_values, past_key_values=cache, cache_position=arange(prompt_len))` | 完整 LLaVA 前向，视觉编码与整段 prompt 一次写入 cache，eager 执行，不进 graph |
| 选 token | `pick(logits)` | 取最后一个位置的 logits，转 fp32，可选屏蔽 EOS，再 argmax（贪心） |
| 静态输入 | `static_tok`、`static_pos` | 两块固定的设备张量，作为 graph 的输入；每步只用 `copy_` / `fill_` 更新它们 |
| 单步前向 | `step()` 调用 `language_model(input_ids=static_tok, past_key_values=cache, cache_position=static_pos)` | 只跑语言模型部分，绕过顶层 LLaVA 的单 token 分支（该分支会对 `past_key_values[0][0]` 下标访问，StaticCache 不支持） |
| 预热 | 侧流上调用 `step()` 两次 | 完成内核与分配器的初始化，避免捕获时出现首次调用的开销 |
| 捕获 | `torch.cuda.CUDAGraph()` + `with torch.cuda.graph(graph): static_logits = step()` | 把一次单步的所有 CUDA 操作录制为一个 graph |
| 回放 | `decode_logits()` → `graph.replay()` 后返回 `static_logits` | 每个 token 只需一次 replay，替代 Python 逐层发射的数百个 kernel |
| 解码循环 | `for i in range(1, max_new_tokens)` | 每步：更新静态输入 → replay → pick → 追加结果 |

#### F.3 需要注意的几点
- **预热写入的位置**：预热与第一次 replay 都写入 cache 的 `prompt_len` 位置。循环开始前 `static_pos` 已设为 `prompt_len`，第一次 replay 会覆盖预热写入的内容，因此预热不会污染结果。
- **捕获时固定的分支**：replay 不再执行 Python 代码，所有在捕获时确定的分支（如 `M` 的分流、`SharedInputGroup` 的缓存逻辑）都被固定为捕获时的路径。`M` 恒为 1，分流结果不变。
- **graph 之外的操作**：`pick`（转 fp32、EOS 屏蔽、argmax）与 `copy_` / `fill_` 仍在 eager 模式下执行，每步都会发射 kernel。这部分开销不随 graph 消除。
- **同步点**：`suppress_eos=True` 时循环内没有 Python 侧的 `int()` 同步；`suppress_eos=False`（允许自然停止）时，每步执行 `int(next_tok)` 判断 EOS，会引入一次同步。
- **每次调用都重新捕获**：`StaticCache` 与 graph 在 `generate_graphed` 内部创建，benchmark 通过 `run_once` 的预热调用吸收首次捕获的成本。
- **与 generate 的结果**：文档记录 graph 与 eager 静态 cache 的逐 token 结果完全一致（`test_decode.py::test_graph_decode_matches_eager_static_cache`），W4A16 全量产物上 generate 与 graph 输出逐字相同。

#### F.4 实测（optimize_infer.md §5.4，同一时段 A/B）
| 模型 | generate（tok/s） | graph（tok/s） |
|---|---|---|
| W4A16（全量产物） | 76.29 | 132.10 |
| fp16 | 66.82 | 69.11 |

W4A16 graph 相对 generate 快约 1.73 倍，fp16 仅约 1.03 倍。文档估计 generate 模式每 token 约 5.5 ms 的框架开销是差距的主要来源。
