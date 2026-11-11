# W4A4 v2 历史记录（2026-10-28 至 2026-10-29）

本文件由 optimize-w4a4-pipe.md 第 11.6 节迁移而来，内容不再更新。当前状态与待办见 optimize-w4a4-pipe.md 第 11 节。


**状态（截至 2026-10-28）**
- 设计文档定稿；GEMM 路线为 s8 MMA；GEMV 目标为对应形状 cold 带宽上限的 90%；artifact mode 保持 `w4a4`，不新增版本号，输出目录 `runs/llava_w4a4_v2`。
- 微基准完成（optimize-w4a4-pipe.md 第 10.1 节）；形状级 cold 带宽上限已测（见下表）。
- 算子实现于 `cuda_op/opt2/w4a4_int_sm120.cu`（`act_quant_int4_sm120`、`w4a4_gemv_stream_sm120`、`w4a4_gemm_tc_sm120`）；Python 入口 `pipeline/component/w4a4_int_ops.py`；fp32 参考 `pipeline/component/w4a4_int_ref.py`。
- 正确性：`pipeline/tests/test_w4a4_int_ops.py` 19 项通过（`runs/dev/w4a4_v2/smoke/w4a4_int_ops_20261028_123646.log`）；读取核改造后 GEMV 4 项重新通过（`runs/dev/w4a4_v2/smoke/w4a4_gemv_v3_test_20261028_172601.log`，相对误差 2e-4 至 4e-4）。
- 旋转不变性：`pipeline/tests/test_w4a4_rotation_invariance.py` 5 项通过（独立旋转失配、两侧逆旋转、共享旋转的整数域乘积）。
- 校准与导出（共享旋转，版本 B）：`pipeline/component/w4a4_calibrate.py`，驱动 `pipeline/stage1_w4a4_v2_calibrate.py`。权重码为 `Q(R_a W)`，与激活使用同一 `R_a`；导出的 `weight_rotation` 为 `shared`，不含 `w_signs/w_theta`。导出测试 `pipeline/tests/test_w4a4_k_export.py` 2 项通过（含 GPU 内核与参考逐元素对比，相对误差 3.4e-4）。3 层冒烟运行：层输出相对 MSE 均值 0.0046（`runs/dev/w4a4_v2/smoke/w4a4_v2_shared_smoke_20261028_185801.log`）。
- 推理：`pipeline/component/w4a4_int_linear.py`（`W4A4IntLinear`，s8 MMA，bias 用 fp16 相加）与 `pipeline/component/w4a4_int_inference.py`（`load_w4a4_int_llava`）。模块单测 1 项通过。评测脚本 `pipeline/bench/w4a4_int_eval.py`。冒烟（3 层已量化、4 张留出图，`test-00001`）：首 token top-1 与 fp16 一致 4/4，首步 logits 余弦 0.99997，答案完全一致 3/4。
- 全量运行（版本 B，370 层，24 trial）于 2026-10-28 19:03 启动，2026-10-29 00:36 完成（耗时 19981 s），日志 `runs/dev/w4a4_v2/calibrate/w4a4_v2_full_20261028_190303.log`，输出 `runs/llava_w4a4_v2`。层输出相对 MSE：均值 0.0113，最大 0.0460（`language_model.model.layers.0.self_attn.v_proj`）；`quant.weight_rotation == "shared"`。版本 A 全量运行于 17:33 停止，未写出输出。

**形状级 cold 带宽上限（512 MiB memset 冲刷 L2，CUDA Graph + cudaEvent）**

| 形状 | 字节 | cold 上限 GB/s | 90% 目标 GB/s |
|---|---|---|---|
| lang_qkvo (4096×4096) | 8.65 MB | 528.0 | 475 |
| lang_gate_up (11008×4096) | 23.25 MB | 709.5 | 639 |
| lang_down (4096×11008) | 23.25 MB | 709.5 | 639 |
| vis_qkvo | 0.54 MB | 88.0（launch 开销主导） | — |
| vis_fc1 | 2.16 MB | 264.0（launch 开销主导） | — |
| vis_fc2 | 2.16 MB | 265.0（launch 开销主导） | — |
| peak 1 GiB | 1073.7 MB | 1251.3 | — |

注意：小形状数值包含约 4.1 µs 的 launch 开销，仅作参考。ncu 不可用（`ERR_NVGPUCTRPERM`，无 GPU 性能计数器权限），因此小形状计时采用 CUDA Graph 方案。

**GEMV 实测（CUDA Graph，每次计时前冲刷 512 MiB，30 次取中位数）**

| 形状 | M | 时间 (µs) | GB/s | 占 cold 上限 |
|---|---|---|---|---|
| lang_qkvo | 1 | 20.5 | 422.4 | 80.0% |
| lang_qkvo | 4 | 21.5 | 402.3 | 76.2% |
| lang_qkvo | 8 | 26.6 | 325.3 | 61.6% |
| lang_gate_up | 1 | 37.9 | 613.6 | 86.5% |
| lang_gate_up | 4 | 43.0 | 540.6 | 76.2% |
| lang_gate_up | 8 | 49.4 | 470.2 | 66.3% |
| lang_down | 1 | 38.9 | 597.5 | 84.2% |
| lang_down | 4 | 42.0 | 553.8 | 78.0% |
| lang_down | 8 | 58.4 | 398.3 | 56.1% |

- 本轮改动：每 CTA 16 个 warp（512 线程）；激活码与块 scale 全部 M 行常驻 smem；窗口和在核内用 `dp4a(·, 0x01010101)` 计算，不再读取全局 WS；每个窗口先乘自身块 scale 再累加，只在末尾做一次跨 lane 归约。API 变化：`w4a4_gemv_stream_sm120(q, s, packed, scale)`，去掉 `ws` 参数。
- 与上一轮（预取版，`runs/dev/w4a4_v2/probe/w4a4_gemv_graph_20261028_172433.json`）比较：M=1 变化在 ±3 个百分点内（qkvo 84.1%→80.0%，gate_up 84.2%→86.5%）；M=4 与 M=8 在三个形状上都提升约 5–7 个百分点（M=8：qkvo 55.2%→61.6%，gate_up 60.4%→66.3%，down 49.2%→56.1%）。
- 90% 目标未达成，见下文"未完成的目标"。

**GEMM 与 f16 路径对比（`runs/dev/w4a4_v2/probe/w4a4_gemm_vs_f16_20261028_172757.log`，同一计时协议）**

| 形状 | M | s8 w4a4 (µs, TOPS) | f16 w4a16 (µs, TOPS) | s8 相对 f16 加速比 |
|---|---|---|---|---|
| lang_qkvo | 64 | 129.3 (16.6) | 56.3 (38.1) | 0.44x |
| lang_qkvo | 200 | 133.3 (50.3) | 98.6 (68.1) | 0.74x |
| lang_gate_up | 64 | 143.6 (40.2) | 110.9 (52.0) | 0.77x |
| lang_gate_up | 200 | 153.9 (117.2) | 240.6 (74.9) | 1.56x |
| lang_down | 64 | 333.8 (17.3) | 115.0 (50.2) | 0.34x |
| lang_down | 200 | 308.2 (58.5) | 225.3 (80.1) | 0.73x |

- 六个点中只有 gate_up M=200 快于 f16。
- 主要原因（推断，未用 profiler 验证）：GEMM 启动网格为 `(N/64, ceil(M/64))`，BM=BN=64、每 CTA 128 线程。M=64 时 qkvo 与 down 只有 64 个 CTA，远少于 SM 数，并行度不足。kernel 内无 cp.async 双缓冲，每个 K 块都有同步。
- 两条路径的权重布局不同（w4a4：`[N,K/2]` + fp16 `[N,K/128]`；w4a16：`[K,N/2]` + fp32 `[K,N/128]`），但读取字节数量级相同。计时只含 GEMM 本身，不含激活量化。

**版本 A（独立旋转）的层输出误差**
- 冒烟运行（3 层、8 张图、单一超参）：层输出相对 MSE 均值 1.65（`runs/dev/w4a4_v2/smoke/w4a4_v2_smoke_20261028_173205.log`）。
- 合成诊断（`runs/dev/w4a4_v2/smoke/w4a4_mismatch_check_20261028_173310.log`，N=512、K=1024、256 个 token，相对 MSE）：无旋转 0.0275；共享旋转（T_w = T_a）0.0276；独立随机旋转 2.00。
- 原因：独立旋转下整数 GEMM 计算的是 `X T_a T_w^T W^T`，而不是 `X W^T`。失配项 `T_a T_w^T − I` 是随机正交矩阵，相对误差与信号能量同量级。这与 optimize-w4a4-pipe.md 第 3.2 节的预测一致，版本 A 不可用于推理。
- 无量化的旋转不变性测试（`test_w4a4_rotation_invariance.py`，K=1024）：独立旋转相对误差 1.41；两侧都做逆旋转（fp32）2.9e-7；共享旋转 3.5e-7（fp32 cos/sin 的下限）。
- 关于"权重侧与激活侧各缺 1 次逆旋转"的假设：数值上成立，两侧逆旋转可以恢复不变性。但逆旋转是对 fp16 激活与反量化权重做的稠密运算，整数 MMA 无法执行，等于回到 v1 的伪量化路径。因此整数路径中唯一可行的是共享旋转（版本 B）：权重码直接在激活的旋转基中量化，`Q(R_a W)`，整数乘积无需逆变换。版本 A 不做修补，以共享旋转代替。
- 版本 B 的冒烟值（层输出相对 MSE 均值 0.0046）与版本 A 的冒烟值（1.65）不是同一设置下的比较（超参与图像数不同）。版本 A 的失配已由上面的无量化测试排除，因此 optimize-w4a4-pipe.md 第 10.2 节的对照实验不再需要。

**校准优化点（w4a4_v2）**（分析完成，暂不执行优化）

**MME 对比**（`runs/bench/mme_v1/llava_w4a4_{v1,v2}/metrics/metric.txt`，全量 2374 题）

| 项 | v1（fake-quant） | v2（整数，共享旋转） | 差（v2−v1） |
|---|---|---|---|
| Perception | 1351.29 | 1370.28 | +19.0 |
| Cognition | 291.07 | 250.36 | −40.7 |
| 合计 | 1642.36 | 1620.64 | −21.7 |

- Perception 上升项：count +18.3、position +16.7、posters +11.6、celebrity +11.2。下降项：OCR −17.5、color −15.0、landmark −11.8。
- Cognition 下降项：code_reasoning −25.0（77.5 → 52.5）、numerical_calculation −15.0（55 → 40）。这两类各只有 40 题，差 1 题约 2.5 分，单项差距含较大随机波动。
- 规律（假设，未验证）：文本、数字、OCR 类任务下降，计数、位置类上升。

**误差分解**（`runs/dev/w4a4_v2/probe/w4a4_v2_error_breakdown_20261029_162224.json`，3 层，留出图 `test-00001` 4096 向量，相对 MSE）

| 层 | 全量 RTN（现状） | 仅权重量化 RTN | 仅激活量化 RTN | 全量 块 GPTQ（估计） | 仅权重 块 GPTQ |
|---|---|---|---|---|---|
| `language_model.layers.0.self_attn.v_proj` | 0.0494 | 0.0369 | 0.0127 | 0.0136（−72%） | 0.0009 |
| `language_model.layers.10.mlp.down_proj` | 0.0155 | 0.0087 | 0.0068 | 0.0102（−34%） | 0.0034 |
| `vision_tower...layers.3.self_attn.v_proj` | 0.0278 | 0.0162 | 0.0116 | 0.0148（−47%） | 0.0031 |

- 权重取整误差占大头，激活误差在 GPTQ 之后成为主项。
- 块 GPTQ 只是离线估计：沿用 RTN 搜得的权重 clip 与 scale，H 取自校准集的旋转后激活（每块 128×128），阻尼 0.01，未重新搜索，未做端到端验证。
- 全量 RTN 的结果与 `calib_probe` 的 B 配置留出结果一致（0.0494 / 0.0155 / 0.0278），说明分解脚本计算正确。

**校准流程旋钮实验**（`runs/dev/w4a4_v2/probe/calib_probe_w4a4_v2_20261029_161044.json`，留出误差）

| 配置 | LM L0 v_proj | LM L10 down_proj | 视觉 L3 v_proj |
|---|---|---|---|
| A 现有采样（buffer，1024 向量） | 0.04882（有效 14 张图） | 0.01544（15 张） | 0.02820（15 张） |
| B 均匀采样 1024，默认网格（24 trial） | 0.04937 | 0.01545 | 0.02776 |
| C 均匀采样 4096，默认网格 | 0.04921 | 0.01533 | 0.02809 |
| D 均匀采样 1024，窄网格，200 步 | 0.05019 | 0.01538 | 0.02822 |
| E 均匀采样 1024，窄网格，800 步 | 0.04923 | 0.01539 | 0.02793 |

- 相对 B 配置，其余各设置的留出误差变化都在 ±2% 以内（A 与 B 在 L0 相差 −1.1%，视觉层 +1.6%）。采样、样本量、搜索网格、优化步数都不是误差的主要来源。

**校准代码审查结果（按预期收益排序）**

状态（2026-11-02）：第 2 项已完成（见 optimize-w4a4-pipe.md 中 w4a4_v2 优化实践 §1）；第 4 项已修正（§2）；其余未做，见 optimize-w4a4-pipe.md 第 11.4 节。

1. **权重取整为最近舍入（RTN）**（`component/w4a4_int_ref.py:quantize_weight`）。误差分解显示权重取整误差是主项，且 RTN 不利用激活统计。候选：按共享旋转后的块（每块 128×128 的 E[z zᵀ]）做块内误差补偿（GPTQ 式）。只改权重码值，artifact 布局与内核不变，离线耗时可控。
2. **旋转拟合目标与层输出无关**（`train/calibrate_rotations.py:calibrate_rotation`）。损失只含激活重构、DKoleo、均衡、范围项，不含权重。共享旋转下，权重误差也由同一个 R 决定，但 R 没有针对权重优化。仅激活误差占比高（0.007–0.013）。候选：以层输出为目标（`‖xWᵀ − Q(Rx)Q(RW)ᵀ‖`，θ 用 STE 反传），或加入权重重构项。需要实验验证。
3. **搜索网格在边界**。权重 clip 0.8（网格下界）被选中 40 层；激活 clip 0.8 被选中 8 层；学习率 0.005（网格上界）被选中 358/370 层；`lambda_rec`=2（上界）被选中 206 层。候选：扩展网格（权重 clip 0.6–0.8，学习率 0.01）。窄网格实验显示收益有限（≤2%）。
4. **采样偏差**（`component/data.py:collect_linear_inputs`）。每张图后对缓冲区重新子采样，最终 1024 向量中约 97% 来自最后 8 张图。128 张校准图中，探针 A 配置实测只有 14–15 张有贡献。报告中的 "128 张" 与实际不符。对留出误差的影响很小（≤1.6%），属于正确性问题，应修正，但不是主要收益来源。
5. **校准 prompt 与 token 类型**。LM 层的激活只来自单一 captioning prompt（`DEFAULT_PROMPT`）的前向，每张图约 576 个图像 token，远多于文本 token，LM 层统计主要来自视觉 token。MME 的问答类 prompt（OCR、计算、代码、颜色判断）与之不匹配。这与上面文本类任务下降的规律一致（假设）。候选：校准集加入 MME 类问题 prompt，或按 token 类型分开统计。
6. **层间误差不传播**。所有层的激活只做一次 fp16 前向采集，未使用量化后的上游输出。推理时上游已量化，下游输入分布会偏移。候选：逐 decoder block 顺序校准（每块量化后重新前向采集下一块输入）。额外成本主要是按块的校准前向，尚未测量。
7. **指标归一化**（`component/w4a4_calibrate.py:_output_rel_mse`）。误差按每层输出能量归一，层与层之间不可直接比较，低能量层（如 `v_proj`）误差可能被放大。这可能是 `v_proj` 误差最大的部分原因（未验证）。
8. **样本与验证规模**。每层 1024 向量、验证集约 205 向量，trial 选择有噪声。4096 向量（C）没有带来收益，因此不是当前瓶颈。

**验证方法**：层级留出误差（probe 协议，3 层以上）→ 128 张留出图端到端（`w4a4_int_eval.py`）→ MME 全量（`mme_bench.py`，全量约 270 s）。

**本轮产物**：分析脚本 `pipeline/bench/calib_probe_w4a4_v2.py`、`pipeline/bench/w4a4_v2_error_breakdown.py`（新文件，未修改现有代码）；日志与 JSON 在 `pipeline/runs/dev/`。
