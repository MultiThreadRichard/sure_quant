# 旋转冗余分析：W4A16 与 W4A4

本文基于当前标定量化算法（pipeline/component/calibrate.py、rotation.py，以及仓库根目录的 model/sure_quantizer.py、model/sure_quant_linear.py）和推理侧（qlinear.py、cuda_ext.py、cuda_op/opt2/*.cu）分析每个 Linear 层上的旋转与逆旋转，并判断在旋转不变性成立的前提下是否存在可以删除的旋转。本次只做分析，没有修改任何代码。

## 0. 结论

1. 两种情况下，每个被量化的 Linear 都会在权重的输出维上乘一个旋转 R，并在输出上乘其逆 R^T（W4A16 的 inverse_rotate，W4A4 同理）。
2. W4A4 另外在激活的输入维上做一个旋转 P：激活经过 P^T Q(P x) 的往返变换后回到原域，权重的输入维没有对应的 P。
3. 在精确算术下，(R, R^T) 这一对在数学上是恒等的，但它们决定了量化器看到的域，不能直接删除。两种情况都不存在可以"纯删除"而不改变量化结果的旋转。
4. 唯一与旋转不变性严格对应的节省是 W4A4 的激活侧逆变换 P^T：把 P 迁移到权重输入维（W 变为 R W P^T）后，激活侧只剩 Q(P x)。这是迁移而不是删除，权重码需要重新生成并重新评估精度。
5. 其它可行的节省都需要改变量化域，或者需要共享激活变换（近似等价）：
   - v_proj 输出的 R_v^T 可以迁入 o_proj 的输入维（W4A16 与 W4A4 都适用，仅语言模型中 head 与 128 块对齐时成立）。
   - W4A4 中同一输入的 q/k/v 与 gate/up 各自带有独立的激活旋转，可以共享一个。
6. 融合 kernel 中存在结构性的重复计算：每个 N 方向的 CTA 都会重建同一段 K 的激活块，重复次数为 ceil(N/1024)。这不是旋转冗余，但与第 4 点的迁移可以同时解决。
7. 其余的逆变换（q/k 在 RoPE 之前，o_proj/down_proj/fc2/out_proj 进入残差流，gate/up 之后有 SiLU⊙，fc1 之后有 GELU，projector 之后进入 LLM）都不可删除，除非整个网络的残差流做全局旋转（QuaRot 式改造），这超出了当前管线的范围。

## 1. 符号与旋转不变性

采用列向量记号 y = W x，W ∈ R^{out×in}。文中使用的旋转都是块对角正交矩阵，块宽 128。

- R_o：作用于输出维（out_features）的块旋转，对应 weight_quantizer（dim = out_features）。
- P：作用于输入维（in_features）的块旋转，对应 act_quantizer（dim = in_features），仅 W4A4。

每个块旋转的内部结构由 CompositeBlockRotation 给出（order = "hadamard_givens"）：

R = G(θ) · H · D，即先做符号翻转 D（random ±1），再做归一化 FWHT（H，对称且 H² = I），最后做 448 个 Givens 旋转 G(θ)（θ 初始化为 0，见 ops/givens.py）。

其逆为 R^T = D · H · G(−θ)（即 givens.inverse 后接 hadamard.inverse，见 ops/givens.py 与 ops/hadamard.py）。

旋转不变性（列向量形式）：对任意正交矩阵 P，

    W x = (W P^T)(P x)

只要对激活与权重使用同一个 P，且不做量化，结果不变。这就是题目中给出的 Out = (X Q^T)(Q W) 的形式（题目中的 X 为行向量形式，W 为 [in, out] 的转置形式，二者等价）。对输出侧的旋转同理：

    W x = R^T (R W) x

即 "左乘 R 进入量化域，左乘 R^T 回到原域"。

## 2. W4A16：每个 Linear 的旋转结构

依据 calibrate.py 的 search_layer 与 _export_layer：

- 只构建 weight_quantizer，dim = out_features，activation quantizer 为 None（quantize_activation = False）。
- 标定时 weight_t = W^T，沿最后一维（out 维）分块旋转，因此 z = R_o · W（块在输出维）。
- 导出 packed_weight = pack(Q(R_o W)^T 的码) 以及 weight_scale（每个 (输入行 k, 输出块) 一个 scale），out_signs/out_theta 保存 R_o 的参数。
- 推理（qlinear.py W4A16Linear.forward）：z = w4a16_matmul(x, packed, scale)，得到 R_o y；然后 inverse_rotate 计算 R_o^T z 并加 bias。

因此 W4A16 中，每个 Linear 的数学形式为

    y ≈ R_o^T · Q(R_o W) · x

没有输入维旋转（act_enabled = False，P = I）。旋转对的位置在输出端，逆变换 R_o^T 紧跟在 GEMM 之后。

SharedInputGroup 对 q/k/v 与 gate/up 做了拼接，但每个 128 输出块仍保留自己的 R，所以它只是把 GEMM 与逆变换合并执行，数学上不改变结构。

## 3. W4A4：每个 Linear 的旋转结构

在 W4A16 的基础上，calibrate.py 的 search_layer 还会为每层构建 act_quantizer（dim = in_features，种子为 seed + 2·layer_index），并在 _export_layer 中保存 act 的 spec 与 state_dict。

推理端（qlinear.py）有两条路径：

- 1 ≤ M ≤ 4（decode GEMV）：w4a4_gemv 融合 act_rotate_quant 与 w4a16_gemv。融合 kernel 内部先把激活块做 P^T Q(P x) 的往返（rotate → 4-bit 量化 → inverse），得到原域激活 x̂，然后用 Q(R_o W) 做 GEMV，最后 inverse_rotate 施加 R_o^T。
- M > 4（prefill）：act_rotate_quant 得到 x̂，w4a16_matmul，再 inverse_rotate。

数学形式为

    y ≈ R_o^T · Q(R_o W) · x̂,    x̂ = P^T · Q_a(P x)

把 x̂ 代入，得到

    y ≈ R_o^T · Q(R_o W) · P^T · Q_a(P x)

对照旋转不变性，这等价于

    y ≈ R_o^T · Q(R_o W P^T) · Q_a(P x)

两式只差一个位置：现行实现把 P^T 放在激活侧（作为 round trip 的回变换），权重侧没有 P。若要删除激活侧的 P^T，就必须让权重带有 P（即 W → W P^T），这就是迁移。

## 4. 逐 Linear 清单（LLaVA-1.5-7B，按 quantize_* 开关）

语言模型每层 7 个 Linear（32 层，hidden 4096，intermediate 11008，32 头，head_dim 128，无 GQA）。视觉塔每层 6 个 Linear（24 层，hidden 1024，16 头，head_dim 64，intermediate 4096）。projector 2 个 Linear。以下结构依据 LLaVA-1.5 标准实现推断，与 pipeline 的 selected_linear_names 一致（in 与 out 都是 128 的倍数）。

| Linear | 输入来源 | W4A4 激活旋转 P | 输出逆变换 R_o^T 之后是什么 | 能否删除 / 迁移 |
|---|---|---|---|---|
| language q_proj | RMSNorm 后 x | 有，独立 P_q | RoPE（作用在 head 内 (i, i+64) 对上） | 不能（RoPE 与 Givens 不交换） |
| language k_proj | RMSNorm 后 x | 有，独立 P_k | RoPE，再进入 KV cache 与 QK^T | 不能（同上） |
| language v_proj | RMSNorm 后 x | 有，独立 P_v | 进入 P·V，再进入 o_proj | 可迁移到 o_proj 输入维（见 5.2 B） |
| language o_proj | attention 输出 a | 有 | 加到残差流 | 不能（残差流未旋转） |
| language gate_proj | RMSNorm 后 x | 有，独立 P_g | SiLU(g) ⊙ u（逐元素非线性） | 不能 |
| language up_proj | RMSNorm 后 x | 有，独立 P_u | SiLU(g) ⊙ u | 不能 |
| language down_proj | SiLU(g) ⊙ u | 有 | 加到残差流 | 不能 |
| vision q/k/v_proj | LayerNorm 后 x | 有（若 quantize_vision） | attention，head_dim = 64，128 块跨两个 head | 不能（逐 head 恒等式不成立） |
| vision out_proj | attention 输出 | 有 | 残差流 | 不能 |
| vision fc1 | LayerNorm 后 x | 有 | GELU | 不能 |
| vision fc2 | GELU 输出 | 有 | 残差流 | 不能 |
| projector linear_1 | 视觉特征 | 有 | GELU | 不能 |
| projector linear_2 | GELU 输出 | 有 | 进入 LLM 的 embedding 空间 | 不能 |

每个 Linear 都有一个输出逆变换 R_o^T（W4A16 与 W4A4 相同）。W4A4 额外每层都有一个激活往返 P^T Q_a(P ·)。

## 5. 冗余判定

### 5.1 纯删除：不存在

- R_o 与 R_o^T 是精确配对，删掉其中一个会让输出回不到原域（残差流或 RoPE 会读到错误基）；删掉两个则失去量化域的收益（权重行内的离群值无法被重新分布）。因此它们在数学上是恒等的，但不是多余的。
- P^T 在数学上是一个"对未在权重侧出现的 P 的补偿"，它不能被单独删除，否则激活与权重的基不一致。
- Hadamard 与 Givens 的组合：Givens 在 H 之后整体施加（不与 H 的每一级交错），所以 H 中的 ±π/4 结构不能代数合并进 Givens 角度。D（随机符号）位于 H 之前，同样不能被学习到的 G 吸收。因此三者之间没有代数冗余，不建议改动。

### 5.2 可迁移或可共享（需要改权重域或激活变换，需重新标定与精度评估）

A. W4A4 激活侧逆变换 P^T 迁入权重输入维（对所有 W4A4 Linear 适用）

- 数学：x̂ W^T = Q_a(P x) (P W_in)，即把 P 挪到权重侧。
- 推理收益：融合 kernel 中激活块的 inverse 半段消失，每个 CTA 的 rotate 工作量减半。
- 代价：权重码由 Q(R_o W) 变为 Q(R_o W P^T)，权重量化误差分布改变，需要重新标定或至少重新生成权重码并测精度。
- 格式影响：packed_weight、weight_scale、out_signs/out_theta 的布局不变（scale 仍为 (in 行, out 块)），只改码值与激活 kernel。
- 结论：这是唯一与旋转不变性严格对应的节省，代价是 W4A4 的精度变化需要验证。

B. v_proj 输出逆变换 R_v^T 迁入 o_proj 输入维（W4A16 与 W4A4 都适用，仅 language 模型）

- 数学：attention 对通道是线性的，P_h (V_h R_v^T) = (P_h V_h) R_v^T 当 R_v 作用于单个 head 的 128 通道上时成立（LLaVA-1.5-7B 为 MHA，head_dim = 128 = 块宽）。因此 a' = a R_v^T，o_proj 的权重 W_o 可以改为 W_o R_v，v_proj 就不需要逆变换。
- 推理收益：每层少一次 inverse_rotate（共 32 次）。
- 代价：o_proj 的权重码改变（输入维带旋转），需重新量化与评估。W4A16 的 artifact 需要重新生成，与之前"W4A16 保持不变"的约束冲突，需要用户确认是否接受。
- 注意：视觉塔 head_dim = 64，128 块跨两个 head，这一迁移不成立。

C. 同输入共享激活变换（仅 W4A4）

- 同一 RMSNorm 输出上的 q/k/v 三个 Linear 各自有独立的 P_q、P_k、P_v（不同 seed，见 calibrate.py 中 seed + 2·layer_index），于是同一个 x 被做 3 次往返；gate/up 同理做 2 次。
- 每个 P 都只是"近似恒等"的往返，只要量化误差可接受，共享一个 P 不改变数学结构，只减少激活变换的次数（语言模型每层 3 次，共 96 次；视觉塔若量化，每块 2 次，共 48 次）。
- 共享后可以使 SharedInputGroup 在 W4A4 下可用（现在 shared_input 仅用于 W4A16，见 qlinear.py 的 plan_shared_input_groups 中 act is None 的判断）。
- 代价：需要重新标定，因为共享 P 的统计需要合并三个 Linear 的输入（或只用一个 Linear 的统计）。

### 5.3 结构性重复（与旋转不变性无关）

融合 kernel（cuda_op/opt2/w4a4_sm120_ops.cu）的网格为 grid = (N/BN, split_k)，BN = THREADS × COLS = 256 × 4 = 1024（第 30 行）。每个 N 方向的 CTA 都会调用 rotate_block 为自己的 K 段重建 s_x（第 224 行）。因此同一段 K 的激活变换被重复 ceil(N/1024) 次：

- N = 4096（q/k/v/o、down_proj 的输出宽度）：4 次。
- N = 11008（gate_proj/up_proj 的输出宽度）：11 次。
- N = 256（测试形状）：1 次。

这是纯粹的计算冗余，不影响数学结果。修复方式有两种：(a) 恢复为单独的 act_rotate_quant 前置 kernel（之前的 unfused 路径，实测较慢）；(b) 与 5.2 A 结合，把逆变换去掉，使重复的工作量减半。重复工作的实际耗时占比已在第 9 节测量。

### 5.4 不可删除的逆变换

- q_proj、k_proj：QK^T 对同一头的正交旋转不变（q R^T · (k R^T)^T = q k^T），但 RoPE 夹在 q/k 与 QK^T 之间，RoPE 是 (i, i+64) 对上的位置相关旋转，与 Givens 不交换，因此 q/k 的 R_o^T 必须在 RoPE 之前施加。
- o_proj、down_proj、out_proj、fc2：输出直接加到残差流，残差流未旋转，因此必须施加 R_o^T。删除它们需要整个网络的残差流进入旋转基（QuaRot 式改造，包括 RMSNorm 的 gamma 吸收，以及 embedding 与 lm_head 同步），超出当前管线的范围。
- gate_proj、up_proj：输出进入 SiLU(g) ⊙ u，逐元素非线性不与块旋转交换。
- fc1、linear_1：输出进入 GELU，同理。
- linear_2 (projector)：输出进入 LLM 的 embedding 空间，即残差流的入口，同理。

## 6. 建议的后续顺序（如需执行，需用户确认）

1. 先做 5.3 的测量：统计每次 decode 中 s_x 重建的耗时占比，判断值不值得优化。激活变换相对于 M ≤ 4 的 GEMV 是很小的计算量，而 GEMV 本身是权重带宽受限（每个 4096×4096 投影约 8 MB 权重读取），因此去掉逆变换的端到端收益可能很小。
2. 若要做 5.2 A，需要在 calibrate.py 中给权重增加一步 P 的变换（只改权重前处理，量化器与导出格式不变），并在 kernel 中去掉激活的 inverse；精度评估用 infer_full_qt.py 的 answer 比对与困惑度。
3. 若要做 5.2 B，需要改 W4A16 的导出（o_proj 权重增加输入维的 R_v 变换），同时改变 W4A16 的 artifact，这与之前"保持 W4A16 不变"的约束冲突，应先征求用户意见。
4. 若要做 5.2 C，需要改标定流程（共享激活统计），并在 qlinear.py 中允许 W4A4 的 SharedInputGroup，需要重新跑 stage1 标定。

## 7. 数学验证方案（建议在任何修改前执行）

- 无量化校验：取一个 Linear，令 Q 为恒等，验证 R_o^T (R_o W) x = W x 与 (P W) 形式的 W4A4 迁移结果一致（误差应在 fp16 舍入内）。
- 单层量化对比：比较现行 W4A4 与迁移后 W4A4 在相同输入上的输出 MSE，确认误差不会显著变差。
- 端到端：用 infer_full_qt.py 对 llava_w4a4 比较 answer 与 tokens，并与 infer_compare_llava_full_w4a4_00.log 对照。

## 8. 本次分析使用的依据

- pipeline/component/calibrate.py：search_layer（quantizer 构建与种子）、_export_layer（packed_weight、weight_scale、out_signs/out_theta、act 导出）。
- pipeline/component/rotation.py：weight_int4_codes（weight_t 沿 out 分块）、kernel_rotation_params。
- model/sure_quantizer.py、model/sure_quant_linear.py：quantize_weight 中对 weight.T 的变换；forward 中激活的往返。
- model/wrappers.py：CompositeBlockRotation 的正向与逆向顺序（hadamard_givens）。
- ops/givens.py：theta 初始化为零；逆变换为反序并取 −θ；pairs 与 FWHT 的 stride 顺序一致，但 Givens 整体位于 H 之后。
- ops/hadamard.py：D 为 random ±1 buffer，逆变换为 FWHT 后乘 D。
- pipeline/component/qlinear.py：W4A16Linear.forward、SharedInputGroup、plan_shared_input_groups。
- pipeline/component/cuda_ext.py：w4a16_matmul、inverse_rotate、act_rotate_quant、w4a4_gemv。
- cuda_op/opt2/w4a4_sm120_ops.cu：BN、grid 与 rotate_block 的调用位置。
- cuda_op/opt2/w4a16_sm120_ops_opt2.cu：stream_split_k。
- pipeline/runs/llava_w4a4/config.json：llava-1.5-7b 的结构（vision 为 hidden 1024、16 头）。

未读取（本次分析未用到）：train/calibrate_rotations.py 的训练目标（DKoleo、balance、range）与 quant/fake_quant.py 的 per_vector_block 细节。它们影响 θ 的取值，但不改变本文的结构性结论。

## 9. 5.3 测量：融合 kernel 中激活重建的耗时

### 9.1 方法

- 设备：CUDA_VISIBLE_DEVICES=3（RTX 6000D，测量开始时空闲）。
- 脚本：[bench_w4a4_rebuild.py](bench_w4a4_rebuild.py)，M=1（decode 形状）。形状取 LLaVA-1.5-7B 语言模型的三类线性层，每层的次数为 q/k/v/o 4 次（4096×4096）、gate/up 2 次（4096×11008）、down 1 次（11008×4096）。
- 四个变体：
  - fused：w4a4_gemv(x)，即现行融合 kernel，含激活重建。
  - gemv：w4a16_gemv(x̂)，x̂ 预先算好，不含重建，作为下界。
  - act：act_rotate_quant(x)，一次独立的激活重建。
  - unfused：act_rotate_quant 接 w4a16_gemv，即融合前的路径。
- 重建耗时定义为 fused − gemv。
- 计时：CUDA graph 回放（每图 20 次，取 30 次中位数，对应 graph decode），以及 eager（200 次事件计时，对应 HF generate）。两次独立运行的每层差异在 0.5 µs 以内。

### 9.2 结果（单位 µs，M=1，graph 模式）

| 形状 | 次数 | fused | gemv | act | unfused | 重建 | 重建占 fused | CTA 列数 |
|---|---|---|---|---|---|---|---|---|
| q/k/v/o 4096×4096 | 4 | 11.4 | 9.7 | 1.8 | 11.2 | 1.7 | 14.9% | 4 |
| gate/up 4096×11008 | 2 | 24.0 | 21.6 | 1.7 | 23.0 | 2.5 | 10.2% | 11 |
| down 11008×4096 | 1 | 22.8 | 17.8 | 1.8 | 19.4 | 4.9 | 21.6% | 4 |

- 每层（7 个线性层）：fused 116.5，gemv 99.9，unfused 110.3，重建 16.6（占 14.3%）。
- eager 每层：fused 117.1，unfused 122.8，重建 16.5。
- 每 token（32 层，graph）：重建 0.53 ms，线性层合计 3.73 ms。按之前 graph 回放约 115 tok/s（约 8.7 ms/token）估算，重建占 decode 时间约 6%。

### 9.3 解读

1. 重建开销可测：约占融合 kernel 时间的 14%，约占 decode token 时间的 6%。
2. 冗余来源：CTA 列数为 ceil(N/1024)，每个 CTA 都为自己的 K 段重建 128 块，因此同一激活块被重建 ceil(N/1024) 次。若理想地只重建一次，每层可省约 13 µs，约 0.42 ms/token（约 5%）。
3. graph 模式下融合 kernel 比 unfused 每层慢约 6 µs（116.5 对 110.3，约 0.19 ms/token，约 2%）。eager 模式下融合快约 6 µs。optimize_infer.md 第 8 节记录的端到端 11% 收益主要来自 eager 下减少的 Python 调度与额外 launch；graph 模式下这部分收益消失，留下的只是 kernel 本身的差距，因此为负。
4. 慢的原因（推测，未用 profiler 验证）：M=1 时 rotate_block 只由 warp 0 执行（w4a4_sm120_ops.cu 中 warp < MAXM），其余 warp 在 __syncthreads 处等待；独立的 act kernel 则一次性处理全部块，每个线性层仅约 1.8 µs。
5. 重建的总工作量（每层 16.6 µs）与 unfused 中 7 次独立激活 kernel 之和（约 12 µs）同一量级。融合只是把重复的工作换成少一次 launch，并没有减少工作量。
6. 第 5.2 A 节的迁移可使激活侧工作量减半，预计节省约 0.27 ms/token（约 3%），但需要改写 W4A4 权重码，代价高于收益。

### 9.4 结论

- 5.3 的 kernel 级优化上限约 5%，需要重写融合 kernel，不值得单独投入。
- 更直接的选项是 graph 模式改用 unfused 路径（已有实现，不改 kernel）。预计节省约 0.19 ms/token（约 2%）。代价是 eager（generate）模式的融合收益会失去，需要按模式分派。这会改变已确认的 W4A4 推理路径，需要用户决定是否执行。
- 第 5.2 A 节的迁移只有在精度有其他理由时才值得做，仅为速度则不划算。
- 本次未修改任何 kernel、推理代码或测试；新增的只有 pipeline/bench_w4a4_rebuild.py 和本节文字。
