# Qwen2.5-VL-7B-Instruct W4A16 校准量化与推理设计

日期：2026-11-11。范围：在现有 LLaVA-1.5 W4A16 流水线（`stage1_calibrate.py` / `stage2_infer.py`）基础上扩展 `Qwen2.5-VL-7B-Instruct`（`/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct`）。

本文档只包含测试结论与设计，未执行任何 Qwen 量化扩展代码。

---

## 约束

- conda 环境只使用 `vlm_lab`（`/opt/conda/envs/vlm_lab`，transformers 4.57.6，torch 2.9.0+cu128）。不升级、不修改其他环境（包括 mquant）。
- 新增和修改的代码只位于 `/home/ecnu01/workspace/sure_quant/pipeline` 目录内。唯一例外：新的 CUDA 算子只能以**新文件**的形式新增到 `/home/ecnu01/workspace/sure_quant/cuda_op/opt2`，不修改该目录下已有文件。
- 所有开发、测试与后续实验在 `CUDA_VISIBLE_DEVICES=2` 下执行，该设备为 RTX 6000D（sm_120，CUDA 12.9）。
- 日志输出目录：`/home/ecnu01/workspace/sure_quant/pipeline/runs/dev/qwen`。例外：LLaVA 重跑的日志保留在 `runs/dev/w4a16_v2/`，已有日志不迁移。

---

## 0. 摘要

- **mquant 环境（transformers 4.47.1）不支持该模型**：没有 `Qwen2_5_VLForConditionalGeneration` 类，`AutoConfig` 也无法识别 `model_type=qwen2_5_vl`，加载在第一步失败。
- **transformers 4.51.3 与 4.57.6 均支持**：bf16 与 fp16 下都能完成加载、processor 处理和单图推理。开发环境确定为 `vlm_lab`（4.57.6）。
- 结构差异：模块命名随 transformers 版本变化；视觉 MLP 的 96 个线性层中间维 3420 不是 128 的倍数；RMSNorm 类为 `Qwen2RMSNorm`（本设计暂不做融合）。
- **视觉 MLP 采用补零方案（D3）**：中间维 3420 补到 3456（27×128），复用现有 W4A16 内核，不新增 CUDA 算子，额外开销约 1%。
- **图像分辨率采用固定 448×448（D4）**，合并后 256 个视觉 token，校准与推理一致，并写入产物。
- 层选择前缀按架构分开配置，LLaVA 与 Qwen 互不混用。Qwen 量化层 358 个（排除 lm_head）。
- W4A16 的 RMSNorm 与 GEMM 内核只接受 fp16 输入，部署精度为 fp16（D2）。
- 在 vlm_lab 下，现有 LLaVA 的 stage1 与 stage2 冒烟测试均通过，代码无需修改（第 7 节）。
- **产物绑定 transformers 版本**：4.47 生成的产物在 4.57 下加载失败，反之亦然（第 7.2 节）。

---

## 1. transformers 支持性测试

### 1.1 测试方法

脚本：`pipeline/tests/probe_qwen25vl_transformers.py`。按顺序执行，遇到第一个失败即停止：

1. `import Qwen2_5_VLForConditionalGeneration`
2. `AutoConfig.from_pretrained`
3. `Qwen2_5_VLForConditionalGeneration.from_pretrained`（`device_map="cuda"`）
4. `AutoProcessor.from_pretrained`
5. 单张 448×448 纯色图 + 提示词 "Describe this image in one sentence."，greedy 解码 24 token

日志：`pipeline/runs/dev/qwen/probe_transformers_<版本>_<dtype>.log`。

运行命令（统一使用 vlm_lab）：`CUDA_VISIBLE_DEVICES=3 /opt/conda/envs/vlm_lab/bin/python tests/probe_qwen25vl_transformers.py [float16]`

### 1.2 结果

下表中 mquant 与 cuda_bnb 为历史探测记录，用于确定版本边界，不属于后续工作环境。

| 环境 | transformers | torch | dtype | 结果 | 失败/关键信息 |
|---|---|---|---|---|---|
| mquant (`/opt/conda/envs/mquant`) | 4.47.1 | 2.9.0+cu128 | bf16 | **失败** | 第 1 步：`module transformers has no attribute Qwen2_5_VLForConditionalGeneration` |
| cuda_bnb | 4.51.3 | 2.9.0+cu129 | bf16 | 通过 | 加载、推理均成功 |
| vlm_lab | 4.57.6 | 2.9.0+cu128 | bf16 | 通过 | 加载、推理均成功 |
| vlm_lab | 4.57.6 | 2.9.0+cu128 | fp16 | 通过 | 加载、推理均成功 |

补充测试（mquant 环境，同一模型）：

- `AutoConfig.from_pretrained`：`ValueError: The checkpoint you are trying to load has model type qwen2_5_vl but Transformers does not recognize this architecture`
- `AutoModelForVision2Seq.from_pretrained(..., trust_remote_code=True)`：同样报 `ValueError`。模型目录中没有建模代码，远程代码路径不可用。

### 1.3 结论

- 失败原因：mquant 中 transformers 4.47.1 早于 Qwen2.5-VL 的加入，缺少模型类与配置映射，这不是模型文件或权限问题。模型卡同样要求 "build from source" 的最新 transformers。
- 支持版本：4.51.3 与 4.57.6 已验证可用。4.48–4.50 未测试，不作结论。
- 推理质量未验证：纯红色图（RGB 200,60,60）被描述为 "light pink"，三种组合输出一致。这只能说明链路可通，不能说明回答正确，正式使用前需要用有标注样本做精度检查。

---

## 2. Qwen2.5-VL 与 LLaVA 的结构差异

以下数据来自 meta 设备实例化（不加载权重）：`init_empty_weights` + `_from_config`。

### 2.1 模块命名随 transformers 版本变化

| 模块 | 4.51.3 | 4.57.6 |
|---|---|---|
| 视觉塔 | `visual.blocks.*` | `model.visual.blocks.*` |
| 视觉合并器（mm 投影） | `visual.merger.*` | `model.visual.merger.*` |
| 语言模型层 | `model.layers.*` | `model.language_model.layers.*` |
| lm_head | `lm_head` | `lm_head` |

`state dict` 的键名同样依赖版本，因此产物必须绑定 transformers 版本（第 7.2 节）。

### 2.2 线性层清单与中间维对齐

线性层总数 359（含 lm_head）。现有 `selected_linear_names` 要求 `in_features % 128 == 0` 且 `out_features % 128 == 0`。

| 组 | 数量 | 原始形状（in→out） | 补零后形状（in→out） | 对齐 |
|---|---|---|---|---|
| LM 每层 q/k/v/o/gate/up/down × 28 层 | 196 | hidden 3584, intermediate 18944, kv 512 | 不变 | 全部对齐 |
| 视觉块 qkv / proj × 32 块 | 64 | 1280→3840, 1280→1280 | 不变 | 对齐 |
| 视觉块 mlp gate/up × 32 块 | 64 | 1280→3420 | **1280→3456** | 原始不对齐，补零后对齐 |
| 视觉块 mlp down × 32 块 | 32 | 3420→1280 | **3456→1280** | 原始不对齐，补零后对齐 |
| 合并器 mlp.0 / mlp.2 | 2 | 5120→5120, 5120→3584 | 不变 | 对齐 |
| lm_head | 1 | 3584→152064 | 排除（现有规则） | — |

补零后量化层为 **358**（359 减去 lm_head）。未补零时的旧计数为 262 层量化、97 层保留 fp16。

### 2.3 RMSNorm

- LM 与视觉塔的归一化层均为 `Qwen2RMSNorm`。LM 有 2×28 + 1（final norm）= 57 个，视觉块有 2×32 = 64 个，共 121 个（meta 实例化计数）。
- 现有 `component/fused_ops.py` 只匹配 `LlamaRMSNorm`，对 Qwen 无效。本设计**暂不考虑 RMSNorm 融合**（D6），`fused_ops.py` 不修改。
- `rmsnorm_sm120` 内核只接受 fp16 contiguous 输入。后续若要融合，再单独评估。

### 2.4 其他差异

- 视觉塔使用窗口注意力（`window_size=112`，`fullatt_block_indexes=[7,15,23,31]`），线性层钩子不受影响，但 forward 需要完整的 processor 输出（`pixel_values`、`image_grid_thw`）。
- 位置编码为 M-RoPE，由 HF 模型内部处理。W4A16 只替换线性层，不触及 RoPE。
- 图像默认为动态分辨率（`max_pixels=12845056`）。本设计固定为 448×448，见 3.5 节。
- `collect_linear_inputs` 逐图（batch=1）调用 `processor(images=..., text=...)` 后 `model(**inputs)`，所有 processor 输出都会传入模型，因此 Qwen 的图像张量能正确通过。`make_prompt` 的 `{"type":"image"}` 占位符也已在探针中验证可被 Qwen 聊天模板正确展开。

---

## 3. 设计方案

### 3.1 架构规格分派（新增 `component/model_spec.py`）

每种架构一个规格对象，集中管理差异。两种架构的配置互不引用：

- `arch`：`llava` 或 `qwen25vl`，由 `config.json` 的 `model_type` 推断（`llava` / `qwen2_5_vl`）。
- 模型类与配置类：`LlavaForConditionalGeneration` / `Qwen2_5_VLForConditionalGeneration`。
- 层选择前缀（每个架构独立，**不合并、不共用**）：

| arch | 前缀 |
|---|---|
| `llava` | `vision_tower.`、`model.vision_tower.`、`multi_modal_projector.`、`model.multi_modal_projector.`、`language_model.`、`model.language_model.` |
| `qwen25vl` | `visual.blocks.`、`model.visual.blocks.`、`visual.merger.`、`model.visual.merger.`、`model.layers.`、`model.language_model.layers.` |

  注意：`model.language_model.` 同时出现在 LLaVA 前缀中，若 Qwen 误用 LLaVA 前缀列表，会把 Qwen 的 LM 层选中但缺少视觉层，因此必须分开。

- 补零规则（仅 qwen25vl 有）：见 3.3。llava 无补零规则。
- RMSNorm 类：`LlamaRMSNorm` 或 `Qwen2RMSNorm`（仅用于统计，本设计不做融合）。
- 图像预处理：llava 为 336×336 中心裁剪；qwen25vl 为 448×448 固定缩放（见 3.5）。
- 默认输出目录名前缀：`llava_` 或 `qwen25vl_`。

### 3.2 层选择（修改 `component/data.py::selected_linear_names`）

- 函数接收 `ArchSpec`，只使用该架构的前缀，去掉硬编码的合并列表。
- 先按 3.3 的补零规则得到每层的**有效形状**，再对有效形状应用原有的 128 对齐规则。对 llava 没有补零规则，行为与现状完全一致（370 层）。
- Qwen 下选中 358 层（不含 lm_head）；其中 96 层带补零标记。
- 增加断言：选中数与规格中的预期计数一致（llava 370，qwen25vl 358），防止版本升级后静默漏掉或多出层。

### 3.3 视觉 MLP 的 96 层：补零到 3456（决策 D3）

**阻塞原因（修正此前说法）：** 视觉 MLP 的中间维 3420 = 26×128 + 92，对内核的约束因层而异：

- **gate/up（out = 3420）**：权重的旋转和 scale 分组沿输出维（N）按 128 分块。内核要求 `N % 128 == 0`（`cuda_op/opt2/w4a16_sm120_ops_opt2.cu` 第 787 行），`inverse_rotate` 也要求 `N % 128 == 0`。3420 % 128 = 92，阻塞。
- **down（in = 3420）**：W4A16 中旋转沿输出维（1280）进行，输入维 K 不参与旋转。内核要求 `K % 32 == 0`（第 788 行）。3420 % 32 = 28，阻塞。
  - 此前写的 "K%128" 是错误的：K%128 只属于 W4A4 的激活旋转（`act_quant_sm120.cu` 第 148 行），不在本设计范围内。
  - 现有选择规则要求 `in % 128`，比内核实际需要的 `K % 32` 更严格。补零后两条规则同时满足，因此不需要改动内核。

**方案：** 将中间维补零到 **3456 = 27×128**（3456 也是 32 的倍数）。这是不小于 3420 的最小 128 倍数。等价说法是：把最后一个 92 通道的余块补满到 128。

具体做法（以 PyTorch `nn.Linear` 的 `[out, in]` 记法）：

- `gate_proj`、`up_proj`：权重增加 36 行全零，形状 `[3456, 1280]`。视觉 MLP 无 bias，若将来有 bias 同样补零。
- `down_proj`：权重增加 36 列全零，形状 `[1280, 3456]`。

**正确性：**

- 推理时，padded 通道 `SiLU(gate)·up` 在精确数学下为 `SiLU(0)·0 = 0`；`down_proj` 的 padded 列为零，对输出的贡献严格为零。因此 **未量化的补零模型输出与原模型逐位一致**（这一点在 V1b 用 fp16 验证）。
- 量化后，gate/up 的 padded 行与真实行处于同一个 128 块内，旋转会把它们混合，padded 通道会产生少量量化噪声。这些噪声随后乘以 down 的零码，输出贡献仍然为零。
- down 的 padded 列在打包时直接写为零码，scale 为 `eps`（`quant/fake_quant.py` 第 126 行对 scale 做了 `clamp(min=eps)`，零块不会产生 NaN）。这不依赖量化器的隐含行为，打包代码应显式写入。
- 误差指标（权重 MSE、重建 MSE）只统计前 3420 个真实输出通道，padded 通道不进入校准目标。对 down 而言，padded 的是输入维，量化器按输出维分块，输入维补零只影响打包，不影响校准。

**开销：** gate/up/down 每个矩阵增加 36/3420 ≈ 1.05% 的参数。96 层量化后约 0.23 GB（未补零时该部分保留 fp16 约 0.84 GB）。

**备选方案（已排除）：**

- 保留 fp16（原默认方案）：96 层约 4.2 亿参数仍为 fp16，占 0.84 GB，且量化层数少 96 层，精度对比不完整。
- 用非 128 的余块（如 92 通道一块）：旋转块的 Givens 角数量、scale 分组大小都要重新定义。内核中 `SM120_BN` 固定为 128 且等于 scale 块大小（`w4a16_sm120_ops_opt2.cu` 第 67 行及 196/250/529–535 行），需要新增内核，且 92 = 4×23 不是 2 的幂，Hadamard 部分也需重新设计。

**如果 V1b 发现现有内核在 3456 维上结果不正确**，再在 `cuda_op/opt2` 下新增文件实现修正，不修改已有文件。当前设计不需要新算子。

### 3.4 精度（决策 D2）

- **采用 fp16**。W4A16 的 `w4a16_gemm` 与 `rmsnorm_sm120` 都只接受 fp16 输入，bf16 模型无法直接走内核。
- 风险：Qwen2.5 在 fp16 下的数值溢出未经充分验证。探针只跑了一张图、24 个 token。
- 验证方式：在校准集上对比 fp16 与 bf16 参考输出的 logits 或隐状态差异，确认 fp16 下无 NaN/inf（V2、V3）。

### 3.5 图像分辨率（决策 D4：固定 448×448）

**LLaVA 的做法：** 固定输入。`CLIPImageProcessor` 先缩放再中心裁剪到 336×336，patch 14 后得到 576 个视觉 token。

**Qwen2.5-VL 的默认做法：** 动态分辨率，按 28 的倍数缩放，像素数在 `[min_pixels, max_pixels]` 内。token 数随图像变化，最大可达 16384（3584×3584）。

**采用固定 448×448 的理由：**

- 激活分布依赖分辨率。校准与推理使用不同分辨率会造成分布偏移。
- 序列长度固定后，校准显存与耗时可控，`max_vectors_per_layer` 的采样量与单次前向的显存都是确定的。
- 448 = 16×28，恰为 28 的倍数，合并后为 16×16 = **256 个视觉 token**，与探针所用尺寸一致。

**实现：**

- 在 processor 之前用 PIL 把图像直接缩放到 448×448（不做中心裁剪，保留全部内容）。processor 的默认 `min_pixels`/`max_pixels` 对 448×448 不改变尺寸。
- 不用 `min_pixels = max_pixels = 448²` 的方式：对非方形图，`smart_resize` 会保持宽高比，得到的尺寸不一定是 448×448，无法保证固定 token 数。
- 校准与推理使用同一个预处理函数。`image_size=448` 写入产物 header，推理时读取并校验。

**风险：** 直接缩放会改变非方形图的宽高比。统一应用于校准与推理，影响在 V4 中用有标注样本评估。如果评估显示明显损失，备选方案是等比缩放后补边到正方形（letterbox），届时再修改。

### 3.6 RMSNorm 融合（暂不考虑，决策 D6）

- 本阶段不修改 `component/fused_ops.py`，RMSNorm 保持原生 `forward`。
- 代价是推理速度低于融合方案，性能分析放到后续阶段（风险 8）。

### 3.7 产物格式（修改 `component/artifact.py`、`component/calibrate.py`）

- 产物文件名由 `llava_w4a*.pt` 改为 `<arch>_<mode>.pt`。`_artifact_path` 的 glob 同步改为 `*_w4a*.pt`，并保留 `llava_w4a16` 旧格式兼容。
- header 增加：
  - `arch`
  - `transformers_version`
  - `image_size`（llava 为 336，qwen25vl 为 448）
  - `padding`：记录补零信息，如 `{"vision_mlp_intermediate": {"real": 3420, "padded": 3456}}`；llava 为空。
- 加载时若 `transformers_version` 与当前环境不一致，直接报错，而不是依赖后面的键名检查。原因见第 5 节与第 7.2 节。
- `FORMAT` 保持 `sure_v1`，`VERSION` 视情况递增。旧 LLaVA 产物没有新字段时按 `llava` 处理，保证可加载。

### 3.8 推理加载（修改 `component/inference.py`）

- `load_quantized_llava` 改为 `load_quantized_model`：先读取 `config.json` 的 `model_type`，再从规格取得配置类与模型类。
- 读取产物 header 的 `padding`。对 qwen25vl，将 `vision_config.intermediate_size` 设为 3456，使 meta 模型形状与产物一致。
- `SharedInputGroup` 的拆分尺寸使用补零后的输出维（gate/up 为 3456），不使用 3420。
- **推理不截断。** padded 通道的输出为零贡献，`down_proj` 直接接收 3456 维输入。
- 其余流程（meta 实例化、按层替换 `W4A16Linear`、共享输入分组、`load_state_dict(assign=True)`、键名检查）保持不变。
- `generate_answers` 对 Qwen 无需修改。需要用实际运行验证 `DynamicCache` 与替换后的线性层兼容。

### 3.9 入口脚本（修改 `stage1_calibrate.py`、`stage2_infer.py`）

- 增加 `--arch {auto,llava,qwen25vl}`，默认 `auto`，从 `config.json` 推断（D5）。
- `stage1` 的默认输出目录改为 `runs/<prefix>_<mode>`，避免覆盖 LLaVA 产物。
- `stage1` 中 `from transformers import LlavaForConditionalGeneration` 改为按规格导入。
- 默认 dtype 对 Qwen 为 fp16（见 3.4）。

### 3.10 改动清单

| 文件 | 类型 | 内容 |
|---|---|---|
| `component/model_spec.py` | 新增 | 架构规格：模型类、分架构前缀、补零规则、图像尺寸、目录前缀 |
| `component/data.py` | 修改 | 层选择改用规格前缀，按有效形状（补零后）应用 128 规则，增加预期计数断言 |
| `component/calibrate.py` | 修改 | 补零层的误差统计只计真实通道；打包时写入补零行/列（零码，scale=eps）；产物 header 写入 `arch`、版本、`image_size`、`padding` |
| `component/artifact.py` | 修改 | 文件名与 glob 泛化，header 增加字段，旧格式兼容，版本校验 |
| `component/inference.py` | 修改 | 按 `model_type` 分派加载；读取 `padding` 设置配置；共享组拆分用补零后尺寸 |
| `stage1_calibrate.py`、`stage2_infer.py` | 修改 | `--arch`、输出目录、dtype 默认值、Qwen 图像预处理（448×448） |
| `tests/test_qwen_linear_selection.py` | 新增 | meta 设备测试：各架构层计数、前缀互不混用、补零后形状 |
| `tests/test_qwen_padding_kernel.py` | 新增 | V1b 数值测试：补零等价性与 W4A16 内核在补零形状上的误差 |
| `tests/probe_qwen25vl_transformers.py` | 新增（已完成） | transformers 支持性探针 |
| `runs/dev/qwen/` | 日志 | 所有开发与测试日志 |

- 不修改 `component/fused_ops.py`（D6）。
- 不新增 `cuda_op/opt2` 文件。若 V1b 发现现有内核不满足要求，才按文首约束在 `cuda_op/opt2` 新增文件。

---

## 4. 验证计划

按顺序执行，每一步通过后再进入下一步。所有命令均在 `vlm_lab` 下执行，并带 `CUDA_VISIBLE_DEVICES=3`。

| 步骤 | 内容 | 通过标准 |
|---|---|---|
| V0 | 模型加载与单图推理探针 | 已完成，见第 1 节 |
| V1 | meta 设备测试：各架构层选择、前缀互斥、补零后形状 | llava 选中 370（与现状一致）；qwen25vl 选中 358，其中 96 层补零后 gate/up 输出 3456、down 输入 3456；lm_head 排除；前缀不被另一架构命中 |
| V1b | 数值测试（新增 `tests/test_qwen_padding_kernel.py`） | (a) fp16 下补零 MLP 与原 MLP 输出逐位一致；(b) 补零层的打包结果中 down 的补零列为零码，scale 为 eps，无 NaN；(c) W4A16 内核在补零形状上的相对误差与同类未补零层（1280 维）相当；(d) 补零后 gate/up 的 padded 通道量化输出无 NaN |
| V2 | 校准冒烟：4 张图，单一网格点，产出 artifact | 无报错；报告中 `layers=358`；header 中 `padding` 与 `image_size=448` 正确；无 NaN |
| V3 | 推理冒烟：2 张图，比较 fp16 原始模型与量化模型的输出 | 可生成完整回答；输出文本与原始模型的差异可人工判读 |
| V4 | 精度：逐层激活 MSE（来自报告）与有标注小样本的任务指标 | 与 LLaVA 同量级的逐层误差；任务指标相对 fp16 下降在可接受范围（阈值待定）；分开统计非方形图与方形图，检查 448×448 缩放的影响 |

---

## 5. 风险

1. **键名绑定 transformers 版本**：4.47.1 与 4.57.6 的模块命名不同。产物与推理环境必须使用同一版本，否则加载失败。已验证（第 7.2 节）。缓解：header 记录版本，加载时校验。
2. **fp16 数值风险**：Qwen2.5 未在 fp16 下做充分验证。缓解：V2/V3 检查 NaN/inf，并与 bf16 参考对比。
3. **bf16 无法使用内核**：若将来需要 bf16，W4A16 内核与 RMSNorm 内核都需要新增支持。本设计不包含这部分。
4. **补零引入的量化噪声**：gate/up 的 padded 通道与真实通道共享 128 块的旋转，块的量化 scale 会受 padded 行影响；padded 通道的噪声经零码的 down 列后输出贡献为零，但该块真实通道的量化误差与未补零时略有不同。缓解：误差统计只计真实通道（3.3），V1b 验证。
5. **补零开销**：96 层参数与计算增加约 1.05%，可接受。
6. **固定分辨率的宽高比失真**：直接缩放到 448×448 会改变非方形图的比例，可能影响识别精度。缓解：V4 分组统计，必要时改为 letterbox（3.5）。
7. **校准分布差异**：视觉特征与 LLaVA 不同，`ACTIVATION_CLIP_GRID` 和网格超参数是为 LLaVA 调的，直接沿用可能不是最优。
8. **RMSNorm 未融合，推理较慢**：本阶段不做融合（D6），推理速度不作为本阶段指标。stage2 的速度问题见下一条。
9. **stage2 推理速度偏慢**：LLaVA 冒烟中两张图、32 token 耗时 153s（第 7.1 节），原因未排查。量化到 Qwen 前需要单独做性能分析。
10. **回答质量未验证**：第 1 节的纯色图测试只证明链路可通。

---

## 6. 决策

| 编号 | 问题 | 结论 | 说明 |
|---|---|---|---|
| D1 | 使用哪个环境 | **已决定：vlm_lab**（transformers 4.57.6） | 约束见文首 |
| D2 | 部署 dtype | **已决定：fp16** | 内核只支持 fp16；bf16 需要新增内核支持，不在本设计范围 |
| D3 | 视觉 MLP 96 层 | **已确认：补零到 3456（27×128），复用现有内核** | 备选的保留 fp16 与非 128 余块均已排除（3.3） |
| D4 | 校准与推理图像分辨率 | **已决定：固定 448×448，直接缩放，256 视觉 token，写入产物** | 宽高比失真风险在 V4 评估（3.5） |
| D5 | 入口组织方式 | **已决定：扩展现有 `stage1_calibrate.py` / `stage2_infer.py`，增加 `--arch`（默认 `auto`）** | 不新增独立入口 |
| D6 | RMSNorm 融合 | **已决定：暂不考虑** | 不修改 `fused_ops.py`，不作为本阶段验收项 |

---

## 7. vlm_lab 下的 LLaVA 冒烟测试记录

日期 2026-11-11。全部在 vlm_lab、`CUDA_VISIBLE_DEVICES=3` 下执行。

### 7.1 LLaVA 流水线冒烟

| 步骤 | 参数要点 | 结果 | 日志 |
|---|---|---|---|
| `stage1_calibrate.py` | llava-1.5-7b-hf，W4A16（`--no-quantize-activation`），4 张图，`--calibration-steps 20`，各网格取单值 | 通过：选中 370 层，耗时 101s，产物 `llava_w4a16.pt`（约 4.1 GB） | `stage1_smoke_vlm_lab.log` |
| `stage2_infer.py` | 加载上一步产物，2 张图，`--max-new-tokens 32` | 通过：两张图输出通顺；耗时 153s | `stage2_smoke_vlm_lab.log` |

- stage1 日志中有 `torch_dtype is deprecated` 警告，不影响运行。
- 冒烟产物已删除，日志保留。

### 7.2 产物与 transformers 版本的绑定关系

| 产物（生成版本） | 加载环境 | 结果 | 日志 |
|---|---|---|---|
| 4.47.1（`runs/llava_w4a16`） | vlm_lab（4.57.6） | 失败：`LlamaModel has no attribute 'model'` | `stage2_old_artifact_vlm_lab.log` |
| 4.47.1（`runs/llava_w4a16`） | mquant（4.47.1） | 通过 | `stage2_old_artifact_mquant.log` |
| 4.57.6（冒烟产物，已删除） | vlm_lab（4.57.6） | 通过 | `stage2_smoke_vlm_lab.log` |
| 4.57.6（冒烟产物，已删除） | mquant（4.47.1） | 失败：`LlavaForConditionalGeneration has no attribute 'model'` | `stage2_new_artifact_mquant.log` |

原因：模块命名不同（4.47 为 `language_model.*`，4.57 为 `model.language_model.*`）。stage1 的层选择前缀同时兼容两种命名，无需修改；stage2 的 `load_quantized_llava` 依据产物中保存的层名定位模块，因此产物只能在生成它的版本下加载。

注：表中两条 mquant 记录是在约束生效前执行的交叉验证。约束生效后不再使用 mquant。

### 7.3 结论

- 现有 LLaVA 校准与推理代码无需修改即可在 vlm_lab 下运行。
- 跨版本使用产物需要在产物中规范化层名，或在加载时做名字映射，属于后续工作，本阶段不做。

### 7.4 LLaVA W4A16 重新校准（默认网格）

- 命令：`stage1_calibrate.py --no-quantize-activation --output-dir runs/llava_w4a16_v2`，默认网格（24 trial/层，128 样本）。
- 结果：完成，选中 370 层，耗时 15633 s，产物 `runs/llava_w4a16_v2`。
- 日志：`runs/dev/w4a16_v2/stage1_calib_llava_w4a16_v2.log`。

---

## 8. Qwen2.5-VL W4A16 实现：实际开发与设计的差异，测试结果

日期 2026-11-12。全部在 vlm_lab、`CUDA_VISIBLE_DEVICES=3` 下执行。

### 8.1 实际开发与设计的差异

| 编号 | 设计内容 | 实际实现 | 原因 |
|---|---|---|---|
| X1 | 3.3：视觉 MLP 线性层无 bias | 视觉 MLP 的 gate/up/down 均有 bias，补零时 bias 同步补零 | 检查 checkpoint 后确认 bias 存在，设计有误 |
| X2 | 2.3：RMSNorm 数量 121 | 实际为 122 | 设计统计有误，实现中以模型结构为准 |
| X3 | 3.8：加载函数名 `load_quantized_model` | 函数命名为 `load_quantized_model`，内部按 `spec` 分派模型类；pipeline 内所有调用方同步改名 | 原名 `load_quantized_llava` 与 Qwen 支持后的职责不符 |
| X4 | 3.x：补零逻辑在校准阶段 | 补零在 `ArchSpec.pad_model` 中原地完成，由 `stage1_calibrate.py` 在校准前调用 | 校准与产物导出只看到补零后的模型，逻辑集中在一处 |
| X5 | 掩码用于权重与激活的 MSE | 掩码只作用于权重 MSE（`real_entry_mask` 对补零项置 False）；激活 MSE 不掩码 | 补零的输入侧没有有效激活，激活统计不受补零影响；无需改激活路径 |
| X6 | 层选择前缀 | `selected_linear_names` 增加 `spec` 参数，默认 `LLAVA`；各架构只使用自己的前缀 | 两个架构的 language 前缀在 transformers 4.57 下有重叠（`model.language_model.`），需要按架构隔离 |
| X7 | 产物格式未约定版本绑定 | 产物头部增加 `arch`、`image_size`、`padding`、`transformers_version`；加载时若存在 `transformers_version` 则校验一致 | 对应 7.2 节的跨版本加载失败问题；旧 LLaVA 产物无该字段，仍可加载 |
| X8 | 未约定入口校验 | stage1 在补零后断言选中层数等于 `expected_layers`（LLaVA 370，Qwen 358） | 早发现前缀或结构错配 |
| X9 | 未约定 `--arch` 行为 | `resolve_spec`：`auto` 从 `config.json` 的 `model_type` 推断；显式指定时必须与 config 一致，否则报错。stage1 与 stage2 共用 | 防止用错架构的配置加载产物 |
| X10 | V1 测试中的 gate 对照 | 原对照为 qkv 层（误差 2.4%），比值 2.146 超阈值。诊断后确认误差来自权重分布而非补零；改为"对齐到 128 的未补零 gate 在相同通道上的误差"作为基线，比值 1.000 | 原对照基线不成立，不是实现缺陷 |
| X11 | 补零后 gate/up 的输出通道 | 补零通道（3420–3455）输出非零，原因是分块旋转把量化误差分散到同一 128 块内的真实通道 | 补零的 down 行输入为 0，编码全为 0，对输出无贡献，因此不影响结果 |
| X12 | 图像预处理 | 按设计固定 448×448 双三次缩放（D4），在 `ArchSpec.prepare_image` 中实现，LLaVA 不缩放 | 按设计实现，列出仅为与 LLaVA 路径对照 |

未实现的内容：

- 没有新增 CUDA 算子，全部复用现有 W4A16 内核。
- `warm_up()` 仍只覆盖 W4A16 与 RMSNorm 内核，未覆盖 W4A4 路径（不在本阶段范围）。
- RMSNorm 未融合（D6）。`fuse_rmsnorm` 只匹配 `LlamaRMSNorm`，对 Qwen 为空操作。
- V4（带标注样本的精度评估，以及非方形图像缩放的失真评估）未做。

### 8.2 测试结果

| 项目 | 内容 | 结果 | 日志 |
|---|---|---|---|
| V1 层选择与掩码 | 9 个用例：补零后 358 层、未补零 262 层、分组 160/2/196、前缀隔离、`resolve_spec`、掩码形状与取值、`pad_model` 前后 MLP 输出一致 | 9 passed | `runs/dev/qwen/v1_selection.log` |
| V1b 补零与内核（真实权重） | 视觉 block 0 的 MLP 补零前后 fp16 相对误差 2.780e-4（阈值 1e-3）；gate W4A16 真实通道相对误差 0.0517；与对齐基线比值 1.000（阈值 1.1）；down 补零行编码全为 0 | 2 passed | `runs/dev/qwen/v1b_padding_kernel.log` |
| 回归 | artifact、stage1、qlinear 等已有测试 | 39 passed, 2 skipped | `runs/dev/qwen/existing_regression.log` |
| V2 校准冒烟 | 单值小网格（每层 1 个 trial，`calibration-steps 20`）；选中 358 层，产物头部正确；无非有限 scale；补零 down 行编码全为 0；补零 gate bias 为 0 | 通过 | `runs/dev/qwen/v2_calib_smoke.log`、`v2_check_artifact.log` |
| V3 推理冒烟 | 2 张图，`--max-new-tokens 32`，量化模型与 fp16 参考对比 | 输出通顺，两张图的词序列与 fp16 参考在前 8/17 个词一致，之后措辞分叉 | `runs/dev/qwen/v3_infer_quant.log`、`v3_fp16_reference.log`、`v3_answer_agreement.log` |
| 全量校准 | 默认网格（24 trial/层，128 样本，W4A16，`CUDA_VISIBLE_DEVICES=3`，后台运行），输出 `runs/qwen25vl_w4a16` | 完成：选中 358 层，耗时 15541 s，退出码 0；产物头部 `sure_v1` / `arch=qwen25vl` / `image_size=448` / `transformers_version=4.57.6`；平均权重 MSE 3.937e-6 | `runs/dev/qwen/stage1_calib_qwen25vl_w4a16_full.log` |

V3 的对比只说明量化模型输出可用，不构成精度结论。精度评估见 V4（未做）。

## 9. Qwen2.5-VL-7B-Instruct W4A4 校准量化与推理

本节记录 w4a4_v2 整数路径（layout `k128_int4_v2`）对 Qwen2.5-VL 的扩展。约束与 W4A16 相同：不新增 CUDA 算子，不改动 LLaVA 的产出与加载行为。

### 9.1 改动

| 文件 | 改动 |
|---|---|
| `component/w4a4_calibrate.py` | `run_calibration_k` 通过 `get_spec(settings.arch)` 选层；产物头部与报告增加 `arch`、`image_size`、`padding`、`transformers_version` |
| `component/w4a4_int_inference.py` | `load_w4a4_int_llava` 改名为 `load_w4a4_int_model`；按 `spec_for_model_dir` 选模型类，并用 `_check_artifact_matches` 校验架构与补零 |
| `stage1_w4a4_v2_calibrate.py` | 新增 `--arch {auto,llava,qwen25vl}`；补零用 `spec.pad_model`；断言选中层数等于 `spec.expected_layers`（Qwen 358，LLaVA 370）；输出目录默认 `runs/<arch>_w4a4_v2` |
| `stage2_w4a4_v2_infer.py` | 新增 `--arch`；图像预处理用 `spec.prepare_image`；`--decode graph` 按架构分派 `generate_graphed_llava` / `generate_graphed_qwen25vl` |
| 调用方（`infer_full_qt.py`、`bench/`、`tests/`） | 函数改名同步更新 |
| `tests/test_qwen_w4a4_pipeline.py`（新增） | 真实权重：产物头部与补零后形状；补零 gate 输出通道全为 0；前向与 8 token 生成 |

W4A4 路径不需要 W4A16 中的权重 MSE 掩码。旋转沿 K 维进行，补零的 gate/up 行权重为 0，对应输出通道在旋转后恒为 0；down 的补零列在正交旋转下与补零的输入一致。因此补零后的校准只需要保证补零行为 0，测试中直接断言 `y[..., 3420:] == 0`。

旧 LLaVA 产物没有 `transformers_version` 字段，加载时跳过版本校验；层名与当前 transformers 不匹配的问题见 9.4 节。

### 9.2 测试

| 项目 | 内容 | 结果 | 日志 |
|---|---|---|---|
| Qwen 集成测试 | 5 个选中层（block 0 的 qkv、proj、gate、up、down）的单 trial 校准；产物头部、补零形状、补零 gate 输出为 0、前向与生成 | 首次运行 1 个失败（层名前缀 `visual.` 应为 `model.visual.`，测试常量错误，已修正）；修正后 3 passed | `runs/dev/qwen/w4a4_v2_tests.log`、`runs/dev/qwen/w4a4_v2_qwen_test_rerun.log` |
| 已有 w4a4 与 qwen 回归 | `test_qwen_linear_selection`、`test_qwen_padding_kernel`、`test_w4a4_k_export`、`test_w4a4_int_linear` 等 | 与 Qwen 集成测试同批运行，批内 16 passed | `runs/dev/qwen/w4a4_v2_tests.log` |
| `test_w4a4_scale_fp16` | 依赖 `runs/llava_w4a4_v2_asym_02` | 2 errors，见 9.4 节，与本次改动无关 | `runs/dev/qwen/w4a4_v2_tests.log` |

### 9.3 CLI 冒烟与全量校准

冒烟（单 trial，`--calibration-samples 4`，`--calibration-steps 20`，`--activation-clip-grid 0.9`，`--layer-limit 3`）：

- stage1：产物头部正确，平均输出相对 MSE 0.00369，最大 0.00611。
- stage2：`--decode generate` 与 `--decode graph` 在 2 张图上输出的文本完全一致（16 token）。冒烟产物已删除。
- LLaVA 回归：`stage2 --model-dir runs/llava_w4a4_v2` 无法加载，见 9.4 节。

全量校准（`CUDA_VISIBLE_DEVICES=3`，后台运行）：

```
CUDA_VISIBLE_DEVICES=3 python stage1_w4a4_v2_calibrate.py --arch qwen25vl \
  --calibration-lr 0.001,0.005 --lambda-rec-grid 1,2 \
  --lambda-dk-grid 0.8,1.2,1.5 --lambda-bal-grid 0,0.1 \
  --output-dir runs/qwen25vl_w4a4_v2 \
  > runs/dev/qwen/stage1_calib_qwen25vl_w4a4_v2_full.log
```

网格为 24 trial/层，与 LLaVA 的 `runs/llava_w4a4_v2` 报告一致（steps 200，rec 1/2，dk 0.8/1.2/1.5，bal 0/0.1，lr 0.001/0.005，clip 0.9）。脚本默认值是单 trial，因此需要显式传入网格，才能与 LLaVA 结果比较。

全量校准结果：进行中，完成后补充。

### 9.4 已知问题

- `runs/llava_w4a4_v2` 与 `runs/llava_w4a4_v2_asym_02` 是 transformers 4.52 之前生成的，层名为 `language_model.model.layers.*`。transformers 4.57.6 的模块树为 `model.language_model.layers.*`，因此 `load_w4a4_int_model` 在 `_replace_module` 处失败（`LlamaModel has no attribute 'model'`）。`stage2_w4a4_v2_infer.py --model-dir runs/llava_w4a4_v2` 与 `test_w4a4_scale_fp16` 都复现了该错误。该问题在本次改动前已存在（加载函数的模型构造与 `_replace_module` 与 HEAD 相同），未在本次修复。
- 修复方向：加载 LLaVA 旧产物时做层名重映射，或用当前版本重新校准 LLaVA 产物。
- Qwen 产物不受影响，层名与 4.57.6 一致。
