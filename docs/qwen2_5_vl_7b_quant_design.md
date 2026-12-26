# Qwen2.5-VL-7B 旋转量化详细设计与开发文档

| 项目 | 内容 |
| --- | --- |
| 文档版本 | v1.0（评审后定稿） |
| 日期 | 2026-11-03 |
| 适用模型 | `Qwen/Qwen2.5-VL-7B-Instruct` |
| 代码基线 | SureQuant（`llava_quant/llava_wa` + `model/` + `cuda_op/`） |
| 文档状态 | 已评审；P0/P1 主路径已实现于 [`qwen25vl_quant/`](../qwen25vl_quant/)（见 0.2） |
| 关联文档 | [算法框架](paper_framework.md)、[ACL 实验计划](experiment_plan_acl.md)、[W4A16 Kernel 设计](../cuda_op/w4a16_gemm_kernel_design.md) |

---

## 0. 摘要

本文给出在 SureQuant 框架下量化 Qwen2.5-VL-7B 的完整设计：以 128 维块内
Hadamard + 可学习 Givens 旋转为核心，对 LLM、视觉 Transformer、PatchMerger
的 Linear 层做 W4A16（权重 4bit、激活 16bit）量化，并可选地对文本侧 K/V
cache 做 4bit 旋转量化。

设计重点解决 Qwen2.5-VL 与现有 LLaVA 实现之间的四处结构性差异：

1. 视觉塔 MLP 的中间维度 `3420` 不能被 128 整除，采用零填充到 `3456`，
   **并在每次权重烘焙/恢复后强制重置填充位**（见 4.6 与 D1，这是本设计
   最容易出错的一步）；
2. LLM 的 Q/K/V 带 bias、`head_dim=128`，权重旋转只作用在输出维，bias 在
   反旋转之后相加；
3. 文本侧使用 M-RoPE，KV cache 中的 K 已是 RoPE 之后的结果，KV 量化必须以
   cache 写入点为拦截点；
4. 动态分辨率导致视觉 token 数变化范围大，激活类实验的校准集与显存预算
   必须按视觉 token 数分桶并限制 `max_pixels`。

### 0.1 相对 v0.1 设计稿的修订（评审结论）

下表是本次评审改动的全部实质内容。未列入的章节仅做措辞统一。

| 编号 | v0.1 的问题 | 性质 | 本版处理 |
| --- | --- | --- | --- |
| D1 | 称零填充“前向结果与原始模型逐元素一致”。实测：`gate/up` 的填充行在**权重量化后不再为 0**（填充行落在覆盖 3328–3455 的第 26 块内，与真实坐标一起被旋转，实测填充行 `max|w|≈1.0e-2`，与真实权重量级 2e-2 同阶） | **设计缺陷（阻塞）** | 等价性改为**有前提的结论**，并新增 `zero_vision_mlp_pads()` 强制重置 + 不变式断言 + 单测。见 4.6 |
| D2 | 旋转参数规模：LLM 每层 508 块、合计 7.46M 角 | 算术错误 | `down_proj` 旋转作用在**输出维 3584**（28 块），非输入维 18944（148 块）。LLM 每层 **388** 块；视觉每层 **104** 块（v0.1 列出的 30+10+27+27+10 本身等于 104，却写成 74）。合计 **6.39M** 角。见 4.3 |
| D3 | 旋转状态只计 θ，忽略 Hadamard `signs` | 遗漏 | `signs` 是 **持久化 fp32 buffer**（1.83M 个，7.3 MB），必须计入工件体积。见 4.3 |
| D4 | `Qwen25VLQuantizedCache(DynamicCache)` 内持 `nn.ModuleList`，并 `.to(device)` | **不可行** | transformers 5.x 的 `DynamicCache` **不是 `nn.Module`**（无 `.to()`，子模块不注册）。改为「`nn.Module` 控制器持量化器 + Cache 仅委托」。见 4.8 |
| D5 | P1（W4A16）依赖 I5 校准数据适配 | 过度约束，拖慢交付 | 现有 `calibrate_all_quantizers` 的**权重校准是 data-free 的**（直接用 `W.T`）。weight-only 主路径不需要校准图像即可跑通，P1 与 processor 适配解耦。见 5.6、11 |
| D6 | §8.3 要求 Kernel 性能“不低于 FP16” | 与已实测结论矛盾 | Kernel 设计文档已证明 `per_vector_block` 格式下 **prefill 无法追平 cuBLAS fp16（上限 ~0.68x）**，这是格式决定的硬上限。验收改为「decode GEMV 加速 + 显存 3.76x」。见 7.5、8.3 |
| D7 | 消融矩阵 E6/E7/E8 与 E3 的列完全相同 | 表格无法区分 | 新增「方法/变体」列。见 7.3 |
| D8 | U2 判据 `allclose(atol=0, rtol=0)` | 判据不可达 | 填充改变 GEMM 归约顺序，实测 fp32 下残差 ~6e-8。判据改为 `atol=1e-6`（fp32）。见 9.1 |
| D9 | §3.4 标注 `patch_embed.proj` 有 bias | 事实错误 | 源码为 `nn.Conv3d(..., bias=False)`。见 3.4 |
| D10 | `rope_scaling` 作为配置字段 | 版本漂移 | transformers 5.x 已改为 `rope_parameters`；`head_dim`、`tie_word_embeddings` 亦不可假定存在。所有结构参数一律从 config 派生。见 3.2 |
| D11 | `dk_sample_size=1024` 与 `calibration_batch_size=128` | 配置自相矛盾 | `dk_sample_size > batch` 使 DKoleo 子采样恒不触发。见 4.1 |
| D12 | I1 二次量化仅定性描述 | 缺量化依据 | 实测：误差 MSE 放大 **1.39x**，**3.9%** 的 int4 码与校准结果不符。见 2.3 |

### 0.2 实现状态（截至 2026-11-03）

代码位于 [`qwen25vl_quant/`](../qwen25vl_quant/)（包名用下划线：`qwen2.5_quant`
含点号，不是合法的 Python 包名）。测试
`tests/test_qwen25vl_quant.py` 与 `tests/test_qwen25vl_integration.py`
共 69 项，全部 CPU 可跑并已通过。

| 阶段 | 状态 | 说明 |
| --- | --- | --- |
| P0 结构适配 | **已实现** | 根解析、目标发现、视觉填充、填充位重置与不变式、空旁路 |
| P1 W4A16 权重量化 | **已实现** | FP32 逐层校准（含早停与最优 θ 回滚）、`WeightRecord`、INT4 打包、manifest、恢复闭环 |
| P1.5 processor / M-RoPE | **已实现** | `data.py`：`image_grid_thw` 前向 + 蓄水池采集（已验证采样均匀） |
| P3 KV4 | **已实现** | 控制器 + Cache 委托；已跑通 prefill + 多步 decode |
| P2 W4A4 | 骨架可用 | 激活量化器与校准路径已通；精度实验未做 |
| P4 Kernel 接入 | 未做 | 需真实 GPU；形状兼容性已在 meta 设备上全部验证通过 |
| P5 全量评测 | 未做 | 需真实 checkpoint 与 GPU |

**实测确认**（在 `meta` 设备上按真实 7B 形状，无需下载权重）：
目标发现恰为 **196 / 160 / 2 = 358** 层；填充后 358 层**全部**满足
`N % 128 == 0` 且 `K % 32 == 0`；旋转状态恰为 **6,388,480** 个 θ 加
**1,825,280** 个 Hadamard signs（约 32.9 MB），与 4.3 的修正算术一致。

**实现中发现的、文档需要修正的点**（代码为准）：

1. **运行时模块路径**（见 3.1 的方框）：实际是 `model.visual.blocks`，
   不是 `model.model.visual.blocks`。已改为解析而非硬编码。
2. **填充宽度不写死**：`pad_vision_mlp_intermediate` 向上取整到 128 的倍数，
   并把原始宽度记录在模块的 `_surequant_pad_original` 上。真实模型得
   3420→3456，同时小模型可测；manifest 报告**实际**宽度而非恒报 3420/3456。
3. **KV 块大小派生**：`attach_kv_quantization` 解析整除 `head_dim` 的最大
   2 的幂（上限 128），真实模型得 128。
4. **KV 量化在 eval 下走 `no_grad`**：cache 每个 decode step 都写入，保留 STE
   计算图会把整段解码历史留在显存里。`train()` 时恢复梯度以便校准。
5. **早停回滚最优 θ**：`calibrate_layer` 额外快照并恢复按重建损失最优的角度，
   并在 loss 非有限时中止，避免后期发散把某层留在比最优更差的状态。
6. **替换必须幂等（实现中发现的真实 bug）**：`SureQuantLinear` 包装
   `nn.Linear` 但**不继承**它，因此 `named_modules()` 返回的是内层 `.linear`，
   对子模块做 `isinstance(module, SureQuantLinear)` 判断**永远不会命中**，
   第二次 `prepare` 会把每一层**再包一层**（rotation 状态翻倍）。
   5.8 的加载顺序（`from_pretrained` → `prepare` → 载权重 → 载 int4）正好会
   在可能已包装的模型上调用 `prepare`，所以 `iter_linear_targets` 改为检查
   **父模块**是否已是 wrapper。已加回归测试
   `test_preparation_is_idempotent_and_never_double_wraps`。

---

## 1. 背景与目标

### 1.1 背景

现有 SureQuant 已在 LLaVA-1.5 系列上完成权重/激活旋转量化、W4A16 Kernel 与
KV cache 量化验证。Qwen2.5-VL-7B 是当前多模态评测的主力模型，也是
[ACL 实验计划](experiment_plan_acl.md) 中补齐“长上下文 KV”赛道的关键模型
（LLaVA-1.5 只有 4K 上下文，无法支撑 8K–32K 的 MM-NIAH 曲线）。但其模型结构、
位置编码、视觉塔设计和权重命名与 LLaVA 差异明显，现有
`llava_quant/llava_wa` 流水线不能直接复用。

本文档面向开发落地，明确“改哪里、怎么改、如何验证、如何验收”，而不是重复
算法论文推导。算法本身（Hadamard + Givens、DKoleo、block uniform quantizer）
见 [paper_framework.md](paper_framework.md)。

### 1.2 目标

| 编号 | 目标 | 说明 |
| --- | --- | --- |
| G1 | 支持 Qwen2.5-VL-7B 全模型 W4A16 量化 | LLM + 视觉塔 + Merger，除 embedding、norm、patch_embed Conv3d、lm_head 外的 Linear 全部量化 |
| G2 | 量化后精度可评测、可复现 | 固定种子；权重编码与旋转参数可持久化并逐 bit 复现 |
| G3 | 与 W4A16 CUDA Kernel 兼容 | 全部量化矩阵满足 `block_size=128`、`N % 128 == 0`、`K % 32 == 0`、每块 448 角 |
| G4 | 支持 KV cache 4bit 量化实验 | 文本侧 28 层 K/V，`head_dim=128`，每层独立旋转 |
| G5 | 提供 W4A4 研究入口 | 可跑通激活量化实验；明确其仿真与真实部署的差异 |
| G6 | 建立完整评测基线 | MME、MMBench、POPE、MM-NIAH、DocVQA/TextVQA、文本 PPL |

### 1.3 非目标

- 不修改 Qwen2.5-VL 官方建模代码的数学语义（除视觉 MLP 的零填充）。
- 不实现视觉塔 Conv3d patch embedding 的量化。
- 不实现视觉塔 KV cache 量化（视觉塔推理不使用 KV cache）。
- 不实现 W4A4 的真实双旋转 GEMM Kernel；W4A4 仅做算法仿真与相对比较。
- **不追求 prefill 加速**：见 D6，这是 W4A16 + `per_vector_block` 的格式硬上限。

### 1.4 术语

| 术语 | 含义 |
| --- | --- |
| `g` / `block_size` | 旋转与量化的块大小，本文默认 128 |
| `R` | 块对角正交旋转，`R = G · H`（先 Hadamard 后 Givens） |
| `z` | 旋转后的块向量，量化器直接作用在 `z` 上 |
| W4A16 | 权重 4bit、激活 16bit |
| W4A4 | 权重 4bit、激活 4bit（本文仅仿真） |
| KV4 | K/V cache 4bit |
| `N` / `K` | 线性层输出维 / 输入维（GEMM 的 `N`、`K`） |
| 填充位 | 视觉 MLP 中 `[3420, 3456)` 的 36 个人造坐标 |

---

## 2. 现状分析与差距

### 2.1 可复用资产

| 组件 | 位置 | 复用方式 |
| --- | --- | --- |
| 旋转量化核心 | [model/sure_quantizer.py](../model/sure_quantizer.py) | 直接复用，`block_size=128` |
| 旋转参数化 | [ops/hadamard.py](../ops/hadamard.py)、[ops/givens.py](../ops/givens.py)、[model/wrappers.py](../model/wrappers.py) | 直接复用；`g=128` 时每块 448 个 Givens 角（已实测 `build_butterfly_pairs(128)` 返回 448 对，7 组 × 64） |
| 均匀量化与打包 | [quant/fake_quant.py](../quant/fake_quant.py) | 直接复用；signed int4 `[-8, 7]` |
| 校准训练器 | [train/calibrate_rotations.py](../train/calibrate_rotations.py) | 直接复用 `calibrate_rotation`（单张量输入）。**不要用 `calibrate_llava`**：它每步 `torch.cat` 全部张量并打印，不适合 358 层 |
| 损失函数 | [loss/](../loss/) | 直接复用；`rec + dk + bal + range` |
| Linear 包装 | [model/sure_quant_linear.py](../model/sure_quant_linear.py) | 复用，增加 `WeightRecord` 缓存与 FP32 计算路径 |
| 模型替换/校准/搜索/持久化 | [llava_quant/llava_wa/](../llava_quant/llava_wa/) | 以 Qwen 适配层复制改造 |
| KV 量化 | [model/sure_quant_kv.py](../model/sure_quant_kv.py) | 复用量化核心，新增 Cache 适配（见 4.8） |
| W4A16 Kernel | [cuda_op/](../cuda_op/) | 直接复用；校验形状后接入 |

### 2.2 LLaVA 专用假设与 Qwen2.5-VL 差异

| 维度 | LLaVA 现状 | Qwen2.5-VL-7B | 影响 |
| --- | --- | --- | --- |
| 顶层结构 | `model.vision_tower`、`model.multi_modal_projector`、`model.language_model.model.layers` | `model.visual.blocks/merger`、`model.language_model.layers`、`model.lm_head` | 目标发现逻辑必须重写 |
| 文本注意力 | Llama 系，`q/k/v` 通常无 bias | `q/k/v` 均 `bias=True`，`o_proj` 无 bias（已核源码） | 权重旋转输出维后，bias 必须在反旋转后相加 |
| 文本维度 | Llama-7B `hidden=4096`、`head_dim=128` | `hidden=3584`、28 heads、4 KV heads、`head_dim=128` | 形状全部满足 128 块；GQA 比例 7 |
| 位置编码 | RoPE，1D `position_ids` | M-RoPE，`mrope_section=[16,24,24]`，3D `position_ids` | 激活类校准必须走 `get_rope_index`；KV 量化拦截点必须在 RoPE 之后 |
| 视觉塔 | CLIP ViT，`hidden=1024`、`intermediate=4096`、24 层、非门控 MLP | `hidden=1280`、`intermediate=3420`、32 层、16 heads、`head_dim=80`、门控 MLP（`gate/up/down`，`hidden_act=silu`） | `3420` 不整除 128；视觉塔无 KV cache |
| 视觉注意力 | 全注意力 | 32 层中 28 层窗口注意力，`fullatt_block_indexes=[7,15,23,31]` | 不影响逐 Linear 量化；影响校准激活分布 |
| 视觉融合 | 2 层 MLP projector | PatchMerger：RMSNorm → `5120→5120` → GELU → `5120→3584`（已核源码） | Merger 可量化，RMSNorm 跳过 |
| 图像分辨率 | 固定 336×336 | 动态分辨率 + 时间维，3D Conv patch embed | 视觉 token 数动态变化；patch embed 非 Linear |
| 词表 / lm_head | 通常 tied | `vocab=152064`；7B-Instruct 的 `tie_word_embeddings=false` | lm_head 独立，默认跳过以保精度 |

> **版本敏感字段（D10）**：`head_dim` 是派生字段（`3584 / 28 = 128`），不在
> `config.json` 中；transformers 5.x 已把 `rope_scaling` 改名为
> `rope_parameters`；`Qwen2_5_VLTextConfig` 上直接取 `tie_word_embeddings`
> 会抛 `AttributeError`。**所有结构参数一律从 config 对象派生并带兜底，
> 禁止硬编码、禁止假定字段存在**；`qwen25vl_quant/config.py` 启动时打印
> 一次解析结果，与本文 3.2/3.3 表对账。

### 2.3 现有实现中必须修复的问题

以下问题不是 Qwen 特有，但会在 Qwen 量化中放大，必须在 P0/P1 阶段修复。

| 编号 | 问题 | 位置 | 影响 | 处理 |
| --- | --- | --- | --- | --- |
| I1 | 权重二次量化 | [persistence.py](../llava_quant/llava_wa/persistence.py) 的 `_compress_int4_weights()` 在 `quantize_weight()` 烘焙后，又从 `module.linear.weight` 重新旋转量化 | 保存的 int4 码是 `Q(bake(W))` 而非校准得到的 `Q(RW)`。**实测（N=K=3584，g=128，clip=0.9）：对原权重的 MSE 由 4.61e-6 升到 6.41e-6（1.39x），3.94% 的码值与校准结果不同**；且落盘件与仿真精度不一致 | 校准烘焙时缓存 `codes/scale/rotated_shape`（`WeightRecord`），持久化直接写缓存 |
| I2 | 静默跳过 | [modeling.py](../llava_quant/llava_wa/modeling.py) 的 `_replace_linears` 只检查 `in_features`；`quantize_linear_layer` 在 `out_features % block_size != 0` 时**静默不建权重量化器** | 若不填充，Qwen 视觉 `gate/up_proj`（out=3420）会被当成“已量化”，实际权重仍是 bf16 | 显式 `QuantTarget` + 逐模块记录 `weight_quantized/activation_quantized/skip_reason`；**禁止静默跳过** |
| I3 | 默认块大小 16 | [default_config.py](../config/default_config.py) `block_size: int = 16` | 与 Kernel 的 128 块不兼容 | Qwen 配置强制 `block_size=128`，逐模块解析后校验 |
| I4 | 校准精度 | `SureQuantizer` 在 bf16 输入上直接旋转/量化 | Qwen 原生 bf16。**`BlockGivensRotation._apply_group_in_place` 的 `index_copy_(..., new_p.to(dtype=y.dtype))` 使 7 级蝶形每级都回舍入到 bf16**；Kernel 文档 §4.4 已实测这一舍入使 torch 参考实现比 fp32 kernel 差 2–4 倍 | 新增 `calibration_dtype=float32`：校准张量、权重、scale 走 FP32，烘焙后转 bf16 |
| I5 | 校准数据加载器 LLaVA 专用 | [data.py](../llava_quant/llava_wa/data.py) 只传 `images/text`，不支持 `image_grid_thw` 与 3D position ids | Qwen 前向失败或位置编码错误 | 新增 Qwen processor 适配与 `get_rope_index`。**仅 W4A4（P2）与端到端指标需要；weight-only 主路径不依赖（D5）** |
| I6 | KV 引擎 LLaVA 专用 | [sure_quant_kv_llava.py](../llava_quant/llava_wa_kv/sure_quant_kv_llava.py) 手动 prefill/decode，只传 `pixel_values` | Qwen 需要 `image_grid_thw` + M-RoPE 位置增量 | 在 `Cache.update` 拦截（见 4.8） |
| I7 | Givens 配置项无效 | `num_givens_layers` / `num_pairs_per_layer` 未参与 `BlockGivensRotation` 构建（拓扑由 `build_butterfly_pairs(block_size)` 决定） | 配置误导；实际每块固定 448 角 | 文档标注为 legacy；Qwen 配置不暴露这两个字段 |
| I8 | 视觉 MLP 维度不可分 | `3420 % 128 != 0` | 无法使用 128 块 Kernel | 零填充到 3456 **+ 强制重置填充位**（见 4.6） |
| I9 | 填充位在量化后被污染 | 本次评审实测（D1） | `gate/up` 的填充行量化后非 0；weight-only 侥幸无害，W4A4 下会污染真实坐标 | `zero_vision_mlp_pads()` + 不变式断言（见 4.6） |
| I10 | `dk_sample_size` 配置失效 | `BEST_TRIAL_FALLBACK` 中 `dk_sample_size=1024` > `calibration_batch_size=128` | DKoleo 的 `n > sample_size` 子采样分支恒不触发 | Qwen 配置取 `dk_sample_size = min(1024, batch)`；如需更大点集应同步提高 batch（见 4.1） |

---

## 3. 目标模型结构

> 以下形状以 `Qwen/Qwen2.5-VL-7B-Instruct` 为准，并已与 transformers 中
> `models/qwen2_5_vl/modeling_qwen2_5_vl.py` 的构造代码核对。

### 3.1 总体结构

```text
Qwen2_5_VLForConditionalGeneration
├── model (Qwen2_5_VLModel)                      # 持 .visual 与 .language_model
│   ├── visual (Qwen2_5_VisionTransformerPretrainedModel)
│   │   ├── patch_embed.proj        Conv3d [1280, 3, 2, 14, 14], bias=False  (跳过)
│   │   ├── blocks[0..31]
│   │   │   ├── attn.qkv            Linear [3840, 1280], bias
│   │   │   ├── attn.proj           Linear [1280, 1280], bias
│   │   │   ├── mlp.gate_proj       Linear [3420, 1280], bias   (填充为 3456)
│   │   │   ├── mlp.up_proj         Linear [3420, 1280], bias   (填充为 3456)
│   │   │   ├── mlp.down_proj       Linear [1280, 3420], bias   (输入填充为 3456)
│   │   │   └── norm1/norm2         RMSNorm                     (跳过)
│   │   └── merger
│   │       ├── ln_q                RMSNorm                     (跳过)
│   │       ├── mlp.0               Linear [5120, 5120], bias
│   │       └── mlp.2               Linear [3584, 5120], bias
│   └── language_model (Qwen2_5_VLTextModel)
│       ├── embed_tokens            Embedding                   (跳过)
│       ├── layers[0..27]
│       │   ├── self_attn.q_proj    Linear [3584, 3584], bias
│       │   ├── self_attn.k_proj    Linear [512, 3584], bias
│       │   ├── self_attn.v_proj    Linear [512, 3584], bias
│       │   ├── self_attn.o_proj    Linear [3584, 3584], no bias
│       │   ├── mlp.gate_proj       Linear [18944, 3584], no bias
│       │   ├── mlp.up_proj         Linear [18944, 3584], no bias
│       │   ├── mlp.down_proj       Linear [3584, 18944], no bias
│       │   └── input/post norm     RMSNorm                     (跳过)
│       └── norm                    RMSNorm                     (跳过)
└── lm_head                         Linear [152064, 3584], no bias  (默认跳过)
```

> **运行时路径（已在 transformers 5.17 实测，v0.1 此处有误）**：官方 checkpoint
> 的键名前缀是 `visual.*` 与 `model.*`（文本塔）。`Qwen2_5_VLForConditionalGeneration`
> 加载后，外层 `.model` **就是** `Qwen2_5_VLModel`，视觉塔与文本塔直接挂在它下面，
> 因此运行时全名是 **`model.visual.blocks` / `model.language_model.layers`**，
> **不是** `model.model.visual.blocks`。`get_rope_index` 定义在 `Qwen2_5_VLModel`
> 上，调用路径为 `model.get_rope_index(...)`。
>
> 这是版本敏感点，因此代码中一律用 `find_vision_root()` / `find_language_root()`
> 解析（依次尝试已知布局，再退回结构化搜索），**禁止硬编码点分路径**；
> hook、替换与持久化统一使用解析出的运行时全名。

### 3.2 文本塔关键参数

| 字段 | 值 | 备注 |
| --- | --- | --- |
| `hidden_size` | 3584 | |
| `num_hidden_layers` | 28 | |
| `num_attention_heads` | 28 | `head_dim = 3584/28 = 128`（派生，config 中无此字段） |
| `num_key_value_heads` | 4 | GQA 比例 7；KV 宽度 `4×128 = 512` |
| `intermediate_size` | 18944 | |
| `vocab_size` | 152064 | |
| `max_position_embeddings` | 128000 | |
| M-RoPE | `mrope_section=[16,24,24]` | 和为 64 = `head_dim/2` |
| `rms_norm_eps` | 1e-6 | |
| `tie_word_embeddings` | false（7B-Instruct） | **从顶层 config 读，不要从 text_config 读（D10）** |
| 滑窗 | `use_sliding_window=false` | `sliding_window=32768` 但未启用；5.x 由 `layer_types` 控制 |
| 注意力 bias | `q/k/v=True`，`o_proj=False` | 已核源码 |

### 3.3 视觉塔关键参数

| 字段 | 值 |
| --- | --- |
| `depth` | 32 |
| `hidden_size` | 1280 |
| `num_heads` | 16（`head_dim=80`） |
| `intermediate_size` | 3420 |
| `hidden_act` | `silu`（`act(0)=0`，填充等价性的前提之一） |
| MLP 结构 | 门控 `gate_proj/up_proj/down_proj`，三者均 `bias=True` |
| `patch_size` / `temporal_patch_size` | 14 / 2 |
| `spatial_merge_size` | 2 |
| `window_size` | 112 |
| `fullatt_block_indexes` | `[7, 15, 23, 31]` |
| `out_hidden_size` | 3584 |
| Merger 输入 / 中间 / 输出维 | `1280 × 2 × 2 = 5120` / 5120 / 3584 |

### 3.4 量化目标清单

| 分组 | 模块 | 每层数 | 总数 | 权重形状 | bias |
| --- | --- | --- | --- | --- | --- |
| LLM | `q_proj` | 1 | 28 | `[3584, 3584]` | 是 |
| LLM | `k_proj` | 1 | 28 | `[512, 3584]` | 是 |
| LLM | `v_proj` | 1 | 28 | `[512, 3584]` | 是 |
| LLM | `o_proj` | 1 | 28 | `[3584, 3584]` | 否 |
| LLM | `gate_proj` | 1 | 28 | `[18944, 3584]` | 否 |
| LLM | `up_proj` | 1 | 28 | `[18944, 3584]` | 否 |
| LLM | `down_proj` | 1 | 28 | `[3584, 18944]` | 否 |
| 视觉 | `attn.qkv` | 1 | 32 | `[3840, 1280]` | 是 |
| 视觉 | `attn.proj` | 1 | 32 | `[1280, 1280]` | 是 |
| 视觉 | `mlp.gate_proj` | 1 | 32 | `[3420, 1280]` → `[3456, 1280]` | 是（bias 补 36 个 0） |
| 视觉 | `mlp.up_proj` | 1 | 32 | `[3420, 1280]` → `[3456, 1280]` | 是（bias 补 36 个 0） |
| 视觉 | `mlp.down_proj` | 1 | 32 | `[1280, 3420]` → `[1280, 3456]` | 是（bias 不变） |
| Merger | `mlp.0` | 1 | 1 | `[5120, 5120]` | 是 |
| Merger | `mlp.2` | 1 | 1 | `[3584, 5120]` | 是 |
| 可选 | `lm_head` | 1 | 1 | `[152064, 3584]` | 否 |
| 排除 | `patch_embed.proj` | 1 | 1 | Conv3d `[1280, 3, 2, 14, 14]` | **否**（源码 `bias=False`，D9） |
| 排除 | 所有 RMSNorm / Embedding | 若干 | 若干 | — | — |

合计量化 Linear：`28×7 + 32×5 + 2 = 358`；可选 `lm_head` 后为 359。

### 3.5 维度整除性检查

| 维度 | 值 | 整除 128 | 处理 |
| --- | --- | --- | --- |
| LLM hidden | 3584 | 是（28 块） | `g=128` |
| LLM intermediate | 18944 | 是（148 块） | `g=128` |
| LLM KV width | 512 | 是（4 块） | `g=128` |
| LLM head_dim | 128 | 是（1 块） | KV `g=128` |
| LLM vocab | 152064 | 是（1188 块） | `lm_head` 可选 |
| 视觉 hidden | 1280 | 是（10 块） | `g=128` |
| 视觉 qkv | 3840 | 是（30 块） | `g=128` |
| 视觉 intermediate | 3420 | **否** | 零填充到 3456（27 块） |
| Merger hidden | 5120 | 是（40 块） | `g=128` |
| Merger out | 3584 | 是（28 块） | `g=128` |

块大小解析函数必须“**先填充、再解析**”，顺序不能反：

```python
def resolve_block_size(dim: int, cap: int = 128, floor: int = 2) -> int:
    """返回不超过 cap 且能整除 dim 的最大 2 的幂。"""
    g = cap
    while g >= floor:
        if dim % g == 0:
            return g
        g //= 2
    raise ValueError(f"dim={dim} 无法被 >= {floor} 的 2 的幂整除")
```

`3420 = 2² × 855`，解析结果为 `4`；填充后 `3456 = 2⁷ × 27`，解析结果为 `128`。

### 3.6 结构特殊点对量化的影响

1. **M-RoPE**：`position_ids` 形状为 `[3, batch, seq]`，`rope_deltas` 由
   `model.get_rope_index(...)` 计算。激活类校准前向必须传入正确的
   `input_ids + image_grid_thw + attention_mask`，否则视觉 token 位置编码错误。
   （weight-only 路径不做前向，不受影响。）
2. **窗口注意力**：视觉塔 28 层窗口 + 4 层全注意力，仅影响激活分布，不影响
   逐 Linear 量化。
3. **视觉 token 打包**：视觉塔内部张量形状是 `[tokens, dim]`（无 batch 维，
   按 `cu_seqlens` 拼接），hook 可直接采集；但 reshape 逻辑与文本塔的
   `[batch, seq, dim]` 不同，采集代码需对两者都做 `reshape(-1, dim)`。
4. **qkv 融合**：视觉 `qkv` 输出布局为 `[q(1280), k(1280), v(1280)]`，按 128
   分块后各占整数 10 块，**块内旋转不跨 q/k/v 边界**，安全。
5. **bias**：文本 `q/k/v`、视觉 `qkv/proj/gate/up/down`、Merger 均有 bias。
   权重在旋转域量化、反旋转回原基后，bias 直接沿用原值相加，**不旋转 bias**。

---

## 4. 量化方案设计

### 4.1 方案总览

| 模式 | 权重 | 激活 | KV | 用途 | 仿真真实性 |
| --- | --- | --- | --- | --- | --- |
| `weight_only`（默认） | W4 | BF16 | BF16 | 主精度与主部署路径 | 与 W4A16 Kernel 等价（至 fp16 舍入） |
| `wa` | W4 | W4 | BF16 | 算法研究、消融 | **不等价**于真实双旋转 GEMM，仅用于相对排序 |
| `kv_only` | BF16 | BF16 | KV4 | 长上下文研究 | 与 KV 量化实现等价（反旋转后存储） |
| `weight_kv` | W4 | BF16 | KV4 | 权重 + 长上下文组合 | 两条路径分别等价 |

默认参数（与 `BEST_TRIAL_FALLBACK` 对齐，已逐项核对）：

```yaml
block_size: 128
num_bits: 4
clip_ratio: 0.9
activation_scale_granularity: per_vector_block
weight_scale_granularity: per_vector_block
order: hadamard_givens
calibration_steps: 100          # 上限，配合早停
calibration_lr: 0.005
calibration_batch_size: 128
dk_sample_size: 128             # 修正：原 1024 > batch，子采样恒不触发（I10）
lambda_rec: 1.0
lambda_dk: 0.5
lambda_bal: 0.0
lambda_range: 0.01
calibration_dtype: float32
```

> **关于 `dk_sample_size`（I10）**：`DKoleoLoss` 仅在 `n > sample_size` 时
> 子采样，而 `n` 受 `calibration_batch_size` 限制。取 `1024` 等于关闭子采样、
> 并让该配置项失去意义。若确实需要更大的点集，必须同步提高
> `calibration_batch_size`，并注意 `torch.cdist` 的代价是
> `O(M × n²)`：`gate/up_proj`（M=148）在 `n=1024` 时距离矩阵约
> 1.55e8 个 float ≈ 620 MB，会成为显存峰值的主因。

### 4.2 量化范围

量化：LLM 全部 7 类 Linear（196 个）、视觉塔全部
`qkv/proj/gate/up/down`（160 个）、Merger 的 `mlp.0/mlp.2`（2 个）；
可选 `lm_head`（默认关闭，单独消融）。

不量化：`embed_tokens`、`lm_head`（默认）、所有 RMSNorm、视觉
`patch_embed.proj`（Conv3d）、视觉位置编码与窗口索引，以及任何非
`nn.Linear` 算子。

### 4.3 旋转与量化算法

对每个待量化张量的最后一维按 `g=128` 切块，得到 `x_blk ∈ [N, M, g]`：

```text
z        = R · x_blk                             # R = G · H，块内正交
H        = FWHT(g) / sqrt(g) ∘ diag(signs)       # 固定正交变换（signs 为 ±1 buffer）
G        = ∏_{k=0}^{447} Givens(p_k, q_k, θ_k)   # 每块 448 个可学习角
s        = clip_ratio · max(|z|) / (2^{b-1} - 1)
z_hat    = clamp(round(z / s), -2^{b-1}, 2^{b-1}-1) · s
x_hat    = Rᵀ · z_hat
```

要点：

- 4bit 对称有符号量化，码值范围 `[-8, 7]`；
- `scale_granularity=per_vector_block`：每个 token（权重则每个输入行）×
  每个 128 块一个 scale；
- `g=128` 时蝶形拓扑为 7 级 × 64 对 = **448** 角，与 CUDA Kernel 的 theta
  布局一致（已实测）；
- 初始 `θ=0`，旋转退化为纯 Hadamard，训练从“可用解”开始；
- 旋转参数用 FP32 存储与训练，量化计算在 FP32 完成，烘焙/推理时转 bf16。

**旋转状态规模（修正 D2/D3）。** 权重旋转作用在**输出维**（见 4.4），因此
每层块数由 `out_features` 决定——`down_proj` 贡献 `3584/128 = 28` 块，
**不是** `18944/128 = 148` 块：

| 分组 | 每层块数（按 out_features） | 每层 θ 数 | θ 合计 |
| --- | --- | --- | --- |
| LLM 单层 | `28+4+4+28+148+148+28 = 388` | 173,824 | 4,867,072（28 层） |
| 视觉单层 | `30+10+27+27+10 = 104` | 46,592 | 1,490,944（32 层） |
| Merger | `40+28 = 68` | 30,464 | 30,464 |
| **θ 合计** | — | — | **6,388,480（约 25.6 MB FP32）** |
| Hadamard `signs` | 同块数 × 128，持久 buffer | — | **1,825,280（约 7.3 MB FP32）** |
| **旋转状态合计** | — | — | **约 8.21M 个 FP32 ≈ 32.9 MB** |

`signs` 是 `register_buffer(..., persistent=True)`，会进 `state_dict`，
必须计入工件体积与加载校验。

### 4.4 权重路径

权重按**输出维**做旋转量化。设原权重 `W ∈ R^{N×K}`，转置后按 `N` 分块：

```text
W_t     = Wᵀ ∈ R^{K×N}
W_t_blk = blockify(W_t, 128)              # [K, N/128, 128]
z_w     = R_out · W_t_blk
W_t_q   = R_outᵀ · dequant(quant(z_w))
W_q     = (W_t_q)ᵀ
```

于是 `y = x · W_qᵀ + b ≈ x · Wᵀ + b`。

部署时保存 `z_w` 的 int4 码与 scale（逻辑布局 `[K, N]`，scale `[K, N/128]`，
与 Kernel 契约一致），反旋转在 Kernel epilogue 完成，**然后加 bias**。

`SureQuantLinear.quantize_weight()` 把 `W_q` 烘焙回 `linear.weight`（反旋转后的
近似原基权重）用于精度仿真；**部署工件必须直接使用校准阶段缓存的
`codes/scale`，不能从烘焙后的 `W_q` 再量化一次**（I1，实测误差放大 1.39x）。

### 4.5 激活路径

激活按**输入维** `K` 分块：

```text
x_blk = blockify(x, 128)                  # [N, K/128, 128]
x_hat = R_inᵀ · dequant(quant(R_in · x_blk))
```

`SureQuantLinear.forward` 用 `x_hat` 调用原 Linear（权重为原基 `W_q`）。
`activation_quantizer=None` 时直接透传，因此 **W4A16 模式没有任何在线旋转开销**。

> **W4A4 不是部署路径。** 真实部署需双旋转权重
> `W_r = R_out · W · R_inᵀ`，前向为
> `y = R_outᵀ · (quant(W_r) @ quant(R_in x)) + b`。现有单侧 wrapper 只是分别
> 量化 `W` 与 `x` 再在原基相乘，与双旋转 GEMM 存在二阶交叉项差异。
> W4A4 结论**只用于相对排序**；若需部署，另立 `DualRotationLinear` 子任务
> （P2 可选）。

### 4.6 非整除维度：视觉 MLP 零填充（含 D1 缺陷与修复）

视觉 MLP 的中间维 `3420`（`gate/up_proj` 输出、`down_proj` 输入）不能被
128 整除。采用零填充：

```text
gate_proj: [3420, 1280] → [3456, 1280]，bias [3420] → [3456]，新增 36 行/元素置 0
up_proj:   [3420, 1280] → [3456, 1280]，bias [3420] → [3456]，新增 36 行/元素置 0
down_proj: [1280, 3420] → [1280, 3456]，新增 36 列置 0（bias 不变）
```

#### 4.6.1 等价性：成立的前提

门控 MLP 下，若填充位的权重与 bias **保持为 0**，则第 3420..3455 维恒为 0：

```text
gate_proj 填充行权重=0、bias=0 → act(0) = silu(0) = 0
up_proj   填充行权重=0、bias=0 → 0
0 * 0 = 0
down_proj 填充列权重=0        → 对输出无贡献
```

实测（fp32，silu/gelu/relu/gelu-tanh/quick-gelu 均验证）：填充前后输出
最大绝对偏差 **~6e-8**，来自 GEMM 归约顺序改变，**不是 0**。因此
v0.1 的判据 `atol=0, rtol=0` 不可达（D8），应为 `atol=1e-6`（fp32）。

#### 4.6.2 缺陷：量化会破坏这个前提（D1 / I9）

**填充位在权重量化后不再为 0。** `gate/up_proj` 的权重旋转作用在输出维，
第 26 个 128 块覆盖输出坐标 `[3328, 3456)`，即把 92 个真实坐标与 36 个填充
坐标**混在同一个旋转块内**。反旋转后，量化残差会散布到填充行上。

实测（`gate_proj` 填充为 `[3456,1280]`，真实权重 `σ=0.02`，`g=128`、
`num_bits=4`、`clip_ratio=0.9`）：

| 量 | 实测值 |
| --- | --- |
| 量化后填充行 `max|w|` | **1.03e-2**（与真实权重量级 2e-2 同阶） |
| 填充行是否恰为 0 | **否** |
| `down_proj` 填充列量化后 | **恰为 0** |

`down_proj` 的填充列之所以仍为 0，是因为它的填充在**输入维**：旋转作用在
输出维 1280 上，填充列作为 `W_t` 的整行全 0 向量参与量化，而
`per_vector_block` 下全 0 行的 absmax 为 0、scale 被 clamp 到 `eps`、码值全 0、
反量化恰为 0（已实测，`per_block` 粒度下同样成立）。

**后果分级**：

- `weight_only`：`down_proj` 的填充列为 0，会把 `gate/up` 填充行产生的垃圾
  通道**整体消掉**，端到端输出不受影响（实测填充位垃圾 9.4e-3，重置前后
  输出误差 7.5365e-2 vs 7.4967e-2，差异在量化噪声内）。**但这是侥幸，
  不是设计保证**。
- `wa`（W4A4）：`down_proj` 的**激活**量化按输入维 3456 分块旋转，填充坐标
  上的垃圾会被旋转**混入真实坐标**。实测注入量级 0.3 的填充垃圾后，真实
  坐标的 `x_hat` 偏移达 **0.208**，而真实激活自身量级仅 0.4——即约 50% 的
  相对污染。**这会让 W4A4 视觉塔结论完全失效。**
- 任何读取填充后张量的下游代码（导出、统计、manifest 校验）都会看到非零
  填充位。

#### 4.6.3 修复

新增**幂等**的重置函数，并在每次可能改动权重之后调用：

```python
VISION_MLP_ORIGINAL = 3420
VISION_MLP_PADDED = 3456

def zero_vision_mlp_pads(model, original=VISION_MLP_ORIGINAL) -> int:
    """把视觉 MLP 填充位强制重置为 0。幂等；返回被改动的张量数。"""
    changed = 0
    with torch.no_grad():
        for block in model.get_submodule("model.visual.blocks"):
            mlp = block.mlp
            for name in ("gate_proj", "up_proj"):
                lin = _unwrap_linear(getattr(mlp, name))   # 穿透 SureQuantLinear
                changed += _zero_(lin.weight[original:])
                if lin.bias is not None:
                    changed += _zero_(lin.bias[original:])
            down = _unwrap_linear(mlp.down_proj)
            changed += _zero_(down.weight[:, original:])
    return changed

def assert_vision_mlp_pads_zero(model, original=VISION_MLP_ORIGINAL) -> None:
    """不变式断言：填充位必须恰为 0。"""
    ...  # 任一非零即 raise，并报出模块全名与 max|w|
```

**调用点（必须全覆盖）**：

| 时机 | 动作 |
| --- | --- |
| 填充之后 | `pad_vision_mlp_intermediate` 内部即置 0 |
| 每层 `quantize_weight()` 烘焙之后 | `zero_vision_mlp_pads` |
| 全模型校准结束 | `zero_vision_mlp_pads` + `assert_vision_mlp_pads_zero` |
| `_restore_int4_weights` 之后 | `zero_vision_mlp_pads` + `assert_vision_mlp_pads_zero` |
| 任何评测/导出入口 | `assert_vision_mlp_pads_zero` |

重置**不改变** int4 工件：落盘的 `codes/scale` 是旋转域的，填充位的垃圾是
反旋转的产物；因此 `restore → zero_pads` 的顺序固定，且恢复后与校准时的
烘焙权重一致。

> 另需注意：填充后 `down_proj` 的激活量化把第 26 块变成「92 真实 + 36 零」，
> 与不填充时的 `g=4` 方案在块内统计上并不相同。这是**精度差异**（可接受，
> 零坐标不贡献 absmax），不是正确性问题。

#### 4.6.4 config 与回退

校准阶段 `config.vision_config.intermediate_size` 保持 3420；保存量化工件时
改写为 3456，使 `from_pretrained(output_dir)` 能直接实例化填充后的形状，
原始维度记录在 manifest 的 `padded` 字段中。`pad_vision_mlp_intermediate`
必须**幂等**。

若因故不能填充，退化为 `g=4`：权重开销 `4bit + 4B/4 elem = 12 bit/elem`
（几乎无压缩收益），且 **CUDA Kernel 不支持 `g=4`**（N 必须是 128 的倍数）。
因此**填充是默认方案，`g=4` 仅作为调试回退**；回退时该层必须在 manifest 中
标注 `kernel_compatible: false`。

### 4.7 精度与数值策略

| 环节 | dtype | 说明 |
| --- | --- | --- |
| 基础模型加载 | bfloat16 | Qwen 官方 `dtype=bfloat16` |
| 校准激活/权重 | float32 | 采集后 `.float()`，避开 bf16 旋转/scale 误差 |
| 旋转参数 θ | float32 | 现有实现已是 FP32 |
| Hadamard `signs` | float32 | 持久 buffer |
| 量化 scale | float32 | 与 Kernel 的 FP32 scale 对齐 |
| 烘焙回模型 | bf16 | 反旋转后转回权重 dtype |
| 持久化 int4 码 | int8 → uint8 打包 | 两值/uint8，signed 补码 |
| KV cache 运行时 | 输入 dtype（bf16） | 量化内部升 FP32，返回时转回输入 dtype |

`SureQuantLinear` 增加可选 `compute_dtype`：当输入为 bf16 且
`compute_dtype=torch.float32` 时，先转 FP32 量化再转回 bf16；权重校准统一
使用 `.float()`。这是对现有 wrapper 的最小改造，直接针对 I4——
`BlockGivensRotation` 的 `index_copy_` 会在 7 级蝶形每级把结果回舍入到
输入 dtype，bf16 下累积误差显著。

### 4.8 KV cache 设计（修正 D4）

适用范围：仅文本侧 28 层，`head_dim=128`，`block_size=128`，每层 K/V 各一个
`SureQuantizer`。

**拦截点**：`Qwen2_5_VLAttention.forward` 中先 `apply_rotary_pos_emb(q, k, ...)`，
随后 `past_key_values.update(key_states, value_states, self.layer_idx)`
（已核源码）。因此以 `Cache.update` 为拦截点，量化的是 **RoPE 之后的 K** 与
**未旋转的 V**，与 [experiment_plan_acl.md](experiment_plan_acl.md) 要求的
“所有方法统一 post-RoPE 量化 K”一致。量化函数内部完成
`blockify → R → quant → Rᵀ → deblockify`，返回原基重建值，attention 数学
语义不变。

**实现（D4：`DynamicCache` 不是 `nn.Module`）**。transformers 5.x 的
`DynamicCache` 直接继承 `object`（MRO: `DynamicCache → Cache → object`），
**没有 `.to()`，赋给它的 `nn.ModuleList` 不会被注册**，参数不会进
`state_dict`、不会随模型迁移设备。v0.1 的 `...Cache(...).to(device)` 会直接
`AttributeError`。正确做法是把量化器放进独立的 `nn.Module` 控制器，Cache 只
持引用并委托：

```python
class Qwen25VLKVController(nn.Module):
    """持有 KV 量化器的 nn.Module：参数/buffer 可校准、可序列化、可 .to()。"""

    def __init__(self, num_layers=28, head_dim=128, *, num_bits=4,
                 block_size=128, clip_ratio=0.9):
        super().__init__()
        # 单个 SureQuantKVCache 同时持 K 与 V 量化器，避免 v0.1 的 56 个模块
        self.layers = nn.ModuleList([
            SureQuantKVCache(
                head_dim=head_dim, num_bits=num_bits, block_size=block_size,
                clip_ratio=clip_ratio, quantize_k=True, quantize_v=True,
            )
            for _ in range(num_layers)
        ])

    def apply(self, k, v, layer_idx):
        kv = self.layers[layer_idx]
        return kv.quantize_k(k), kv.quantize_v(v)


class Qwen25VLQuantizedCache(DynamicCache):
    """仅做委托；不持有任何 nn 状态。"""

    def __init__(self, controller: Qwen25VLKVController, **kwargs):
        super().__init__(**kwargs)
        # 普通属性：DynamicCache 不是 nn.Module，这里不存在注册语义
        self._controller = controller

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        k, v = self._controller.apply(key_states, value_states, layer_idx)
        return super().update(k, v, layer_idx, *args, **kwargs)
```

使用时**分别**管理设备：

```python
controller = Qwen25VLKVController(num_layers=28, head_dim=128).to(device)
cache = Qwen25VLQuantizedCache(controller)        # 注意：cache 本身没有 .to()
```

要点：

- `update` 签名在 5.x 为 `(key_states, value_states, layer_idx, *args, **kwargs)`，
  因此**用 `*args, **kwargs` 透传**，不要写死 `cache_kwargs=None`；
- prefill 与 decode 都经过同一个 `update`，无需手工区分新 token；
- 量化器状态属于 `controller`，用现有 `calibrate_rotation` 校准、随
  `controller.state_dict()` 单独落盘（不混入模型 checkpoint）；
- 诊断模式可额外保存 native K/V 以计算 MSE，但显存翻倍，默认关闭；
- 不在 `o_proj` 侧折叠 V 旋转：V 的块旋转可按 head 对齐折叠，但 K 受 RoPE
  影响不可折叠，且折叠会改变 checkpoint 语义。V1 保持“旋转域量化 → 反旋转
  回原基 → 写入 cache”，与现有实现一致；V2 再评估“K 存旋转域 + Q 后旋转”。

**KV 显存核算（每 token，已复核）**：

```text
FP16: 2 × 28 × 4 × 128 × 2 B            = 57,344 B ≈ 56.0 KB/token
KV4:  2 × 28 × 4 × 128 × (0.5 + 4/128) B = 15,232 B ≈ 14.9 KB/token
```

128K 上下文理论值：FP16 约 **7.52 GB**，KV4 约 **2.00 GB**（未计 allocator
碎片与 page 对齐）。注意：当前实现**反旋转回原基后以 bf16 存入 cache**，
因此 KV4 的显存收益是**仿真结论**，真实收益需要一个以 int4 存储 cache 的
后端（不在本阶段范围）。

### 4.9 存储字节核算

```text
bytes/elem = num_bits/8 + scale_bytes/block_size = 0.5 + 4/128 = 0.53125 B/elem
```

可量化参数 **7.1998B**（不含 embedding、lm_head、patch_embed、norm；按
3.4 表逐项核算）：

```text
int4 权重（含 scale） ≈ 7.1998e9 × 0.53125 ≈ 3.82 GB
非量化参数 ≈ 1.0915e9 × 2 B ≈ 2.18 GB（bf16；embed 0.545B + lm_head 0.545B + patch 1.5M）
合计 ≈ 6.01 GB（十进制理论值，未计对齐/索引）
旋转状态 ≈ 0.033 GB（见 4.3）
FP16 基线 ≈ 16.58 GB
```

开启 `lm_head` 量化再省约 **0.80 GB**。以上为估算，最终以保存后的
checkpoint 实际字节数为准。

### 4.10 设计决策记录（ADR）

| ADR | 决策 | 备选 | 理由 |
| --- | --- | --- | --- |
| A1 | 全模型统一 `g=128` | 视觉 MLP 用 `g=4` | 与 Kernel 对齐；`g=4` 无压缩收益且 Kernel 不支持 |
| A2 | 视觉 MLP 零填充 3420→3456 **+ 强制重置填充位** | 跳过视觉 MLP；改模型宽度 | 实现最小、保留量化覆盖；重置是等价性的**必要条件**（4.6） |
| A3 | 权重只旋转输出维，bias 反旋转后相加 | 同时旋转 bias | bias 不是块向量；旋转 bias 会改变语义 |
| A4 | W4A16 为主路径 | W4A4 为主 | W4A16 与 Kernel 等价，VL 精度风险更低 |
| A5 | KV 在 `Cache.update` 拦截 | 手动 prefill/decode 后处理 | 避开 M-RoPE 手工循环；prefill/decode 一致 |
| A6 | KV 量化器放 `nn.Module` 控制器，Cache 只委托 | Cache 子类直接持 `ModuleList` | `DynamicCache` 非 `nn.Module`，直接持有不生效（D4） |
| A7 | K 量化后反旋转回原基存储 | K 存旋转域 + Q 后旋转 | V1 与现有 KV 实现一致，零 attention 语义改动 |
| A8 | `lm_head` 默认不量化 | 量化 `lm_head` | 词表大、输出层对精度敏感；单列消融 |
| A9 | `patch_embed` Conv3d 不量化 | 展开为 GEMM 量化 | 参数量仅 1.5M，收益低，Kernel 不支持 Conv3d |
| A10 | P1 weight-only 不依赖校准图像 | P1 先做 processor 适配 | 权重校准 data-free，可提前交付并缩小 P1 风险面（D5） |

---

## 5. 系统架构与模块设计

### 5.1 新增目录

```text
qwen25vl_quant/
├── __init__.py
├── config.py            # 量化范围、模式、块大小策略、校准参数（从 HF config 派生）
├── modeling.py          # 模型发现、视觉 MLP 填充与填充位重置、Linear 替换
├── data.py              # Qwen processor 适配、校准集、hook 采集（P2/评测用）
├── calibration.py       # 逐层校准、FP32 转换、WeightRecord 缓存
├── search.py            # 小网格搜索、held-out 选择
├── persistence.py       # int4 工件、manifest、加载
├── kv.py                # Qwen25VLKVController + Qwen25VLQuantizedCache
├── eval.py              # 逐层指标、端到端 logits 指标
├── invariants.py        # assert_vision_mlp_pads_zero 等不变式
└── run_quant.py         # CLI 入口
```

不修改 `llava_quant/` 已有行为；Qwen 适配层通过组合复用底层模块。

### 5.2 数据流

```text
weight_only 主路径（不需要校准图像，D5）
   [基础模型] → 填充视觉 MLP → 替换 Linear
      → 逐层权重校准（输入即 W.T，FP32）→ 记录 codes/scale → 烘焙 → 重置填充位
      → 打包 int4 + θ + signs + manifest → 评测 / Kernel

激活类路径（wa 模式与端到端指标）
   [校准样本] → QwenProcessor / apply_chat_template
      → FP32 校准前向（image_grid_thw + M-RoPE）
      → hook: 每个 Linear 输入 → CPU 环形缓冲（上限 512 向量/层）
      → 逐层激活校准 → held-out 选择（per-layer MSE / 端到端 KL）
```

### 5.3 关键接口

```python
# config.py
@dataclass
class Qwen25VLQuantScope:
    language: bool = True
    vision: bool = True
    merger: bool = True
    lm_head: bool = False
    pad_vision_intermediate: bool = True

@dataclass
class Qwen25VLQuantConfig:
    surequant: SureQuantConfig          # 强制 block_size=128（I3）
    scope: Qwen25VLQuantScope
    mode: Literal["weight_only", "wa", "kv_only", "weight_kv"] = "weight_only"
    calibration_dtype: torch.dtype = torch.float32

# modeling.py
def prepare_qwen25vl_for_quantization(
    model, scope, cfg, *, quantize_weight: bool, quantize_activation: bool,
) -> list["QuantTarget"]: ...

def pad_vision_mlp_intermediate(model, padded: int = 3456) -> None: ...   # 幂等
def zero_vision_mlp_pads(model, original: int = 3420) -> int: ...          # 幂等

# invariants.py
def assert_vision_mlp_pads_zero(model, original: int = 3420) -> None: ...

# calibration.py
def calibrate_qwen25vl(
    model, cfg, *, weights_only: bool,
    activations: dict[str, torch.Tensor] | None = None,   # weight_only 时为 None
) -> dict[str, LayerCalibrationRecord]: ...

# data.py（P2/评测）
def collect_qwen25vl_calibration(
    model, processor, samples, *, max_vectors_per_layer: int = 512,
    max_pixels: int = 1280 * 28 * 28, seed: int = 0,
    target_names: set[str] | None = None,
) -> dict[str, torch.Tensor]: ...

# kv.py
def attach_kv_quantization(
    model, *, num_bits: int = 4, block_size: int = 128, clip_ratio: float = 0.9,
) -> tuple["Qwen25VLKVController", "Qwen25VLQuantizedCache"]: ...
```

### 5.4 模块发现与替换

按“根模块 + 类型 + 排除规则”发现，**用精确后缀匹配而非子串包含**（子串
`"norm" in full_name` 会误伤任何路径含 norm 的 Linear）：

```python
TARGETS = [
    ("language", "model.language_model.layers"),
    ("vision",   "model.visual.blocks"),
    ("merger",   "model.visual.merger"),
]

EXCLUDE_LEAF_NAMES = frozenset({
    "lm_head", "patch_embed", "proj_conv", "embed_tokens",
    "norm", "norm1", "norm2", "ln_q",
})

def iter_linear_targets(model, scope):
    for group, root_path in TARGETS:
        if not scope.enabled(group):
            continue
        root = model.get_submodule(root_path)
        for name, module in root.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            leaf = name.rpartition(".")[2]
            if leaf in EXCLUDE_LEAF_NAMES:
                continue
            yield QuantTarget(group=group, name=f"{root_path}.{name}", module=module)
```

> 注意 `visual.patch_embed.proj` 是 `nn.Conv3d`，不是 `nn.Linear`，天然被
> `isinstance` 过滤；把它列入排除表只是为了在 manifest 中留下显式记录。
> Merger 的 `mlp.0` / `mlp.2` 叶名是数字，不会被排除表命中。

替换规则（显式跳过，**禁止静默**，I2）：

```python
for target in iter_linear_targets(model, scope):
    weight_g = resolve_block_size(target.module.out_features)
    act_g = resolve_block_size(target.module.in_features) if mode == "wa" else None
    if weight_g != 128 or (act_g is not None and act_g != 128):
        record_skip(target, reason=f"block_size={weight_g}/{act_g}")
        continue
    wrapper = SureQuantLinear(
        target.module,
        activation_quantizer=build_quantizer(act_g, ...) if mode == "wa" else None,
        weight_quantizer=build_quantizer(weight_g, ...) if quantize_weight else None,
    )
    set_parent_module(model, target.name, wrapper)
```

替换完成后输出 `quantization_manifest.json`，包含每个模块的
`weight_quantized / activation_quantized / block_size / skip_reason`，并断言
`语言 196 / 视觉 160 / Merger 2`。

### 5.5 校准数据采集（P2 与端到端指标）

Qwen2.5-VL processor 适配：

```python
messages = [{
    "role": "user",
    "content": [{"type": "image", "image": sample["image"]},
                {"type": "text", "text": prompt}],
}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(
    text=[text], images=[image], return_tensors="pt",
    min_pixels=sample.get("min_pixels", 4 * 28 * 28),
    max_pixels=sample.get("max_pixels", 1280 * 28 * 28),
)
```

前向：

```python
with torch.inference_mode():
    model(
        input_ids=inputs["input_ids"].to(device),
        attention_mask=inputs["attention_mask"].to(device),
        pixel_values=inputs["pixel_values"].to(device, dtype=model.dtype),
        image_grid_thw=inputs["image_grid_thw"].to(device),
        use_cache=False,
    )
```

采集要点：

- hook 注册在**替换前**的 `nn.Linear` 上，或替换后的
  `SureQuantLinear.linear` 上，确保拿到的是量化器输入；
- `inputs[0].detach().reshape(-1, dim).float().cpu()`——视觉塔张量是
  `[tokens, dim]`、文本塔是 `[batch, seq, dim]`，统一走 `reshape(-1, dim)`；
- 每层最多保留 `max_vectors_per_layer=512`，超出用固定种子随机替换（蓄水池）；
- 文本-only 样本也要采集，避免只覆盖“图像描述”分布。

### 5.6 校准流程

**weight-only（主路径）是 data-free 的**（D5）。现有
`calibrate_all_quantizers` 对权重量化器的调用是
`calibrate_rotation(module.weight_quantizer, module.linear.weight.detach().T, cfg)`
——校准输入就是权重自身，不需要任何图像。因此 P1 不阻塞于 I5。

对每个 `QuantTarget`：

1. 取 `W.detach().T.contiguous().float()`（FP32，I4）；
2. 构建 `SureQuantizer(dim=out_features, block_size=128, num_bits=4, ...)`；
3. 用 `calibrate_rotation` 训练 θ，记录 `loss_rec/dk/bal/range`；
4. `eval()` 后计算 `codes = round(R(W_t_blk)/s).clamp(-8,7)` 与 `s`，缓存
   `WeightRecord(codes, scale, rotated_shape, weight_shape)`（I1）；
5. 若为 `wa` 模式，再用该层激活数据训练激活 `SureQuantizer`；
6. 烘焙 `W_q` 到 `linear.weight`（bf16），**保留 `WeightRecord`**；
7. **若属视觉 MLP，调用 `zero_vision_mlp_pads`**（I9）；
8. 记录每层指标：`weight_mse`、`activation_mse`、码值熵、块方差极差。

校准顺序：先视觉塔 → Merger → LLM；LLM 按 `q/k/v/o → gate/up → down`。
每层校准完立即释放 GPU 中间张量，避免 358 层累积。

**成本估算**：每层 ≤100 步、batch 128、仅 θ 可训（最大 148×448 ≈ 6.6 万标量），
单步是 `[128, M, 128]` 上的 7 组 index_select/index_copy 加一次 `cdist`。
预计单层数秒至数十秒，全模型 358 层约 **1–5 GPU·小时**；首次运行必须实测
并记录，若显著超出则下调 `calibration_steps` 或提高早停灵敏度。

早停：

- 以 held-out `loss_rec` 为准，连续 20 步无改善则停止；
- `calibration_steps=100` 是上限，不是固定值；
- 若 `loss_dk` 主导或出现 NaN，先置 `lambda_dk=0`，确认 `loss_rec` 下降后
  再逐步恢复（与 `default_config.py` 的建议一致）。

### 5.7 搜索策略

不做全网格（358 层 × 多组参数不可行）。两级：

1. **层内参数**：`clip_ratio ∈ {0.9, 0.95, 1.0}`、`lambda_dk ∈ {0, 0.5, 1.0}`，
   在 8 个代表性层（LLM `q_proj`/`down_proj`、视觉 `gate_proj`/`down_proj`/`qkv`、
   Merger `mlp.0`/`mlp.2`、LLM `k_proj`）上选；
2. **全模型参数**：固定层内最优，比较 `weight_only` / `weight_kv` / `wa`。

选择指标：权重模式用 held-out 权重重建 MSE；W4A4 用 held-out 激活重建 MSE；
最终以端到端 16 条样本的 logits KL / top-1 一致率为准。

### 5.8 持久化

```text
output_dir/
├── config.json                    # vision intermediate_size 已改写为 3456
├── model-*.safetensors            # 非量化参数 + 旋转参数（θ 与 signs）
├── surequant_int4_weights.pt      # 每层 rotated codes / scale / shape
├── surequant_kv_controller.pt     # KV 模式下的量化器状态（独立文件）
├── quantization_manifest.json     # 范围、块大小、填充、跳过原因、指标
└── processor/                      # processor 文件
```

`quantization_manifest.json` 关键字段：

```json
{
  "model": "Qwen/Qwen2.5-VL-7B-Instruct",
  "transformers_version": "<锁定版本>",
  "mode": "weight_only",
  "block_size": 128,
  "num_bits": 4,
  "givens_pairs_per_block": 448,
  "scale_granularity": "per_vector_block",
  "rotation_order": "hadamard_givens",
  "padded": {
    "vision_mlp_intermediate": {"original": 3420, "padded": 3456, "pads_zeroed": true}
  },
  "counts": {"language": 196, "vision": 160, "merger": 2, "total": 358},
  "modules": {
    "model.visual.blocks.0.mlp.gate_proj": {
      "weight_quantized": true,
      "activation_quantized": false,
      "block_size": 128,
      "kernel_compatible": true,
      "weight_shape": [3456, 1280],
      "original_weight_shape": [3420, 1280],
      "weight_mse": 0.000123
    }
  },
  "skipped": [
    {"name": "model.visual.patch_embed.proj", "reason": "conv3d"},
    {"name": "lm_head", "reason": "scope_disabled"}
  ]
}
```

**加载顺序（关键，顺序不可换）**：

```python
# 工件的 config.json 中 vision intermediate_size 已是 3456
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    output_dir, dtype=torch.bfloat16
)
prepare_qwen25vl_for_quantization(model, scope, cfg, ...)   # 建 wrapper（填充幂等）
load_surequant_state(model, output_dir)                     # 旋转参数 θ/signs + 非量化权重
restore_int4_weights(model, output_dir / INT4_WEIGHTS_NAME)  # 反量化
zero_vision_mlp_pads(model)                                  # I9：恢复后必须重置
assert_vision_mlp_pads_zero(model)                           # 不变式
```

若从基础模型启动量化（而非加载已量化工件），顺序为“加载基础模型 → 填充视觉
MLP → 建 wrapper”；若跳过填充，`[3456, 1280]` 工件会与 `[3420, 1280]` 形状
不匹配。

> `_compress_int4_weights` 目前对 `num_bits != 4` 直接 raise。因此 §9.3 的
> `num_bits=8` 回归只能走 fake-quant 仿真，不能落盘；需在该测试中显式跳过
> 打包步骤。

### 5.9 推理与 M-RoPE

优先方案：`Qwen25VLQuantizedCache` + 模型原生 `forward`/`generate`。

```python
controller = Qwen25VLKVController(num_layers=28, head_dim=128).to(device)
cache = Qwen25VLQuantizedCache(controller)
out = model.generate(
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    pixel_values=inputs["pixel_values"],
    image_grid_thw=inputs["image_grid_thw"],
    past_key_values=cache,
    use_cache=True, do_sample=False, max_new_tokens=128,
)
```

decode 循环两种实现，按 transformers 版本二选一：

1. **推荐**：直接用 `model.generate(past_key_values=cache, ...)`，由 HF 维护
   `position_ids`、`rope_deltas` 与 `cache_position`；
2. **兼容**：手工 prefill/decode，每步调用
   `model.get_rope_index(input_ids, image_grid_thw, attention_mask)` 取
   最后一列 `position_ids`，并设置 `cache_position`。

无论哪种，decode 阶段不再传 `pixel_values` 与 `image_grid_thw`（视觉塔只在
prefill 运行一次）。校准与 KV 实验统一使用 `attn_implementation="sdpa"`，
避免 FA2 的 cache 路径差异；FA2 性能验证留到 P4。**必须锁定
`transformers` 版本并写入 manifest**；私有/半私有接口变更时只改适配层。

### 5.10 CLI

```bash
python -m qwen25vl_quant.run_quant \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --output outputs/qwen25vl_7b_w4a16 \
  --mode weight_only \
  --block-size 128 --num-bits 4 --clip-ratio 0.9 \
  --calibration-steps 100 --batch-size 128 --seed 0
# weight_only 不需要 --calibration-data

python -m qwen25vl_quant.run_quant \
  --mode wa --calibration-data data/qwen25vl_calib.jsonl \
  --max-vectors-per-layer 512 ...        # 激活模式才需要校准集

python -m qwen25vl_quant.run_kv_eval \
  --model outputs/qwen25vl_7b_w4a16 \
  --num-bits 4 --block-size 128 \
  --benchmark mm-niah --context 32768
```

---

## 6. 数据设计（仅激活类实验与端到端指标需要）

> weight-only 主路径不使用本节内容（D5）。本节服务于 `wa` 模式（P2）、
> KV 校准（P3）与端到端 logits 指标。

### 6.1 校准集组成

| 来源 | 样本数 | 目的 | 备注 |
| --- | --- | --- | --- |
| ShareGPT4V / COCO Caption | 96 | 通用视觉-语言分布 | 自然图像 |
| DocVQA / TextVQA | 64 | OCR、小字、文档 | 高分辨率，覆盖视觉塔激活离群 |
| ChartQA / 图表 | 32 | 细粒度结构和数字 | 动态分辨率 |
| 纯文本（Wiki/对话） | 32 | 文本 token 分布 | 不带图像，走文本前向 |
| 合计 | 256 | 混合分布 | 固定种子、固定文件清单 |

要求：校准集与评测集严格隔离；固定 JSONL 清单
（`image_path`、`prompt`、`min_pixels`、`max_pixels`）；每条样本只取一张图，
避免 batch 内视觉 token 数极端不均；统计视觉 token 数分布（p50/p90/p99）
并按分位数抽样。

### 6.2 Prompt

统一使用 `Describe this image in detail.`；DocVQA 类样本可用
`Read all text in the image and answer the question: <question>`。
prompt 只影响校准激活分布，不需要与评测 prompt 完全一致，但应覆盖
“短文本 + 大量视觉 token”和“长文本 + 少量视觉 token”两类。

### 6.3 视觉 token 预算

```text
tokens_per_image ≈ (H/14/2) × (W/14/2) = H × W / 784
```

默认 `max_pixels = 1280 × 28 × 28 ≈ 1.0M`（单图约 1280 token）；20% 样本允许
到 `2048 × 28 × 28`；不使用视频样本；batch 按 token 总数动态控制，而非固定
样本数。

### 6.4 采集内存

按 `max_vectors_per_layer=512`、FP32 存放（已复核）：

| 分组 | 每层输入维之和 | 元素数 | FP32 占用 |
| --- | --- | --- | --- |
| LLM 28 层 | `6×3584 + 18944 = 40,448` | 5.80e8 | 2.32 GB |
| 视觉 32 层 | `4×1280 + 3456 = 8,576` | 1.41e8 | 0.56 GB |
| Merger | `5120 + 5120 = 10,240` | 5.24e6 | 21 MB |
| 合计 | — | 7.26e8 | **约 2.90 GB（CPU 侧）** |

若内存紧张，可改为 bf16 存储 + 校准时逐批 `.float()`，占用减半；
**禁止在 GPU 上长期保留全部层激活**。

---

## 7. 评测设计

### 7.1 指标

| 层级 | 指标 | 说明 |
| --- | --- | --- |
| 张量级 | 权重 MSE / 激活 MSE | 每层、每分组 |
| 张量级 | 旋转后 kurtosis、块方差极差、码值熵 | 判断旋转是否“白化” |
| 模型级 | logits KL(FP16 ‖ Quant)、cosine、top-1 一致率 | 16–64 条固定样本 |
| 模型级 | Perplexity | 纯文本 WikiText-2 |
| 任务级 | MME、MMBench、POPE、MM-NIAH、DocVQA、TextVQA、ChartQA | 见 7.2 |

### 7.2 评测集与协议

| 评测 | 规模/协议 | 关注点 |
| --- | --- | --- |
| MME | perception + cognition 全量 | 视觉感知总能力 |
| MMBench dev (EN) | CircularEval 为主报指标 | 综合视觉理解 |
| POPE | F1 / accuracy | 物体幻觉 |
| MM-NIAH | 4K/8K/16K/32K 分桶 | 长上下文与 KV 量化（Qwen 的主场） |
| DocVQA | test/dev | OCR 与高分辨率 |
| TextVQA | val | 细粒度文字 |
| ChartQA | test | 图表数值 |
| WikiText-2 PPL | 文本-only | 文本能力回退检查 |

推理设置固定：`do_sample=False`、`max_new_tokens=128`、相同 prompt 模板、
相同图像预处理参数、`attn_implementation="sdpa"`。所有结果同时报告 FP16 基线。

### 7.3 消融矩阵（修正 D7：新增「方法/变体」列）

| 编号 | 方法/变体 | 权重 | 激活 | KV | 视觉 | Merger | 目的 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | FP16 | FP16 | FP16 | FP16 | FP16 | FP16 | 基线 |
| E1 | SureQuant | W4 | FP16 | FP16 | FP16 | FP16 | 仅 LLM |
| E2 | SureQuant | W4 | FP16 | FP16 | W4 | FP16 | +视觉塔 |
| E3 | SureQuant | W4 | FP16 | FP16 | W4 | W4 | **全模型（主结果）** |
| E4 | SureQuant | W4 | FP16 | KV4 | W4 | W4 | +KV |
| E5 | SureQuant | W4 | W4 | FP16 | W4 | W4 | W4A4 仿真（需先通过填充位不变式） |
| E6 | SureQuant **+ lm_head W4** | W4 | FP16 | FP16 | W4 | W4 | `lm_head` 量化消融 |
| E7 | **RTN**（同块同粒度，无旋转） | W4 | FP16 | FP16 | W4 | W4 | 下界对照 |
| E8 | **Hadamard-only**（去 Givens 与正则） | W4 | FP16 | FP16 | W4 | W4 | 块局部 QuaRot 对照 |

每个消融固定同一校准集与随机种子。E7/E8 用于证明 Givens + DKoleo 的增益，
不是只与 FP16 比较。

### 7.4 结果表模板

```markdown
| 配置 | MME-P | MME-C | MMBench | POPE-F1 | MM-NIAH-32K | DocVQA | TextVQA | PPL | 权重GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | | | | | | | | | |
| E3 | | | | | | | | | |
| E4 | | | | | | | | | |
```

### 7.5 验收阈值（设计目标，最终以复测调整）

| 项 | 阈值 |
| --- | --- |
| W4A16 全模型 vs FP16 | MME-P 下降 ≤ 1.0；MMBench 下降 ≤ 1.0；POPE-F1 下降 ≤ 1.0 |
| 仅 LLM W4A16 vs 全模型 W4A16 | 视觉量化额外下降 ≤ 0.5（MME-P） |
| KV4 vs FP16 KV | MM-NIAH-32K 下降 ≤ 2.0；PPL 相对上升 ≤ 5% |
| 逐层权重 MSE | SureQuant ≤ 0.8 × RTN，且 ≤ Hadamard-only |
| 端到端 logits | KL 均值 ≤ RTN 的 0.8 倍；top-1 一致率 ≥ 0.95 |
| **填充位不变式** | **视觉 MLP 填充位恒为 0（硬性，任一非零即失败）** |
| **保存/加载往返** | **反量化权重与校准烘焙结果逐 bit 一致（I1 修复后可达）** |
| Kernel 数值 | 相对误差 ≤ 1.1e-3（复用现有测试标准） |
| Kernel 性能（修正 D6） | **decode GEMV 相对 fp16 cuBLAS 加速 ≥ 1.5x（大 K 层）；权重显存压缩 ≥ 3.7x。prefill 不设加速要求** |

阈值是“目标”，不是承诺值；若某评测天然波动大，应报告多次运行的均值与方差。

---

## 8. 部署与性能

### 8.1 W4A16 Kernel 兼容性

Kernel 约束（见 [w4a16_gemm_kernel_design.md](../cuda_op/w4a16_gemm_kernel_design.md)）：
`block_size=128`、每块 theta 448 个、输出维 `N % 128 == 0`、输入维 `K` 按 32
对齐、int4 codes 与 FP32 scale `[K, N/128]`、epilogue 反旋转后加 bias。

| 模块组 | K | N | K%32 | N%128 | 结论 |
| --- | --- | --- | --- | --- | --- |
| LLM q | 3584 | 3584 | 0 | 0 | 通过 |
| LLM k/v | 3584 | 512 | 0 | 0 | 通过 |
| LLM o | 3584 | 3584 | 0 | 0 | 通过 |
| LLM gate/up | 3584 | 18944 | 0 | 0 | 通过 |
| LLM down | 18944 | 3584 | 0 | 0 | 通过 |
| 视觉 qkv | 1280 | 3840 | 0 | 0 | 通过 |
| 视觉 proj | 1280 | 1280 | 0 | 0 | 通过 |
| 视觉 gate/up（填充） | 1280 | 3456 | 0 | 0 | 通过 |
| 视觉 down（填充） | 3456 | 1280 | 0 | 0 | 通过 |
| Merger mlp.0 | 5120 | 5120 | 0 | 0 | 通过 |
| Merger mlp.2 | 5120 | 3584 | 0 | 0 | 通过 |
| lm_head（可选） | 3584 | 152064 | 0 | 0 | 通过 |
| patch_embed | — | — | — | — | Conv3d，不支持，保持 bf16 |

### 8.2 显存核算

```text
总权重显存 ≈ P_quant × (0.5 + 4/128) + P_unquant × 2 + 旋转状态
           ≈ 3.82 GB + 2.18 GB + 0.03 GB ≈ 6.03 GB
FP16 基线 ≈ 16.58 GB
```

激活显存随视觉 token 数增长，动态分辨率下需单独压测；KV4 128K 约 2.0 GB
（见 4.8 的仿真口径说明）。

### 8.3 性能验证（修正 D6）

必须在真实 Qwen 形状上复测，不复用 LLaVA 的结论。压测矩阵：

| 场景 | M | K | N | 关注 | 预期 |
| --- | --- | --- | --- | --- | --- |
| LLM decode q/o | 1 | 3584 | 3584 | GEMV | 加速（对标 LLaVA 的 1.86x） |
| LLM decode down | 1 | 18944 | 3584 | 长 K GEMV | 加速最明显（对标 2.64x） |
| LLM prefill | 512 | 3584 | 18944 | GEMM | **预期 0.5–0.7x，不达 fp16** |
| 视觉 prefill | 1280 | 1280 | 3840 | 融合 qkv GEMM | **预期慢于 fp16** |
| Merger | 128 | 5120 | 5120 | 中等 M GEMM | 一波延迟受限区 |

**性能定位（与 Kernel 文档一致，不得再写成“不低于 FP16”）**：
`per_vector_block` 使 scale 形状为 `[K, N/128]`、随归约维 `k` 变化，无法提出
求和号外，因此**用不上 int4/int8 Tensor Core，只能退回 fp16 TC 并额外背
反量化开销**。实测上限约 **0.68x**，是格式决定的硬上限而非实现问题。
本项目 W4A16 的价值是 **decode 提速 + 权重显存 3.76x 压缩**。

记录：延迟、吞吐、峰值显存、与 FP16 的数值误差。

### 8.4 部署限制

1. Conv3d `patch_embed` 保持 bf16，需在部署图中单独保留；
2. **视觉塔 prefill 会因 W4A16 GEMM 变慢**；若视觉塔延迟敏感，应把视觉塔
   留在 bf16（即只部署 E1 范围），该权衡用 E1 vs E2 的精度差来决定；
3. GEMV 只支持 `M == 1`，batch 化 decode 仍走 GEMM 路径；
4. W4A4 仅仿真，双旋转 GEMM 未实现；
5. KV4 当前为“反旋转回原基、bf16 存储”方案，显存收益是仿真口径，
   未接 paged attention；
6. 视觉塔量化后仍需 bf16 的窗口注意力与位置编码；
7. `lm_head` 默认 bf16，部署时需保留输出层显存；
8. Kernel 编译期锁定 `TORCH_CUDA_ARCH_LIST=8.9`，非 Ada 卡需重编。

---

## 9. 测试计划

### 9.1 单元测试

| 编号 | 用例 | 判据 |
| --- | --- | --- |
| U1 | `resolve_block_size` 对 3584/18944/512/1280/3840/3456/3420 | 128/128/128/128/128/128/**4** |
| U2 | 视觉 MLP 零填充前后输出（填充位为 0，未量化） | `allclose(atol=1e-6, rtol=0)`（fp32；归约顺序差异 ~6e-8，**不是 0**，D8） |
| U3 | 填充后 `gate/up/down` 形状与 manifest | 记录一致；`pad_vision_mlp_intermediate` 幂等 |
| U4 | 目标发现数量 | 语言 196、视觉 160、Merger 2，跳过清单完整 |
| U5 | `SureQuantLinear` 输出形状与 bias | 与直接 Linear 一致；bias 未被旋转 |
| U6 | 旋转正交性 | `RᵀR ≈ I`，误差 < 1e-5（FP32） |
| U7 | Givens 拓扑 | `len(build_butterfly_pairs(128)) == 448`，7 组 × 64 不相交 |
| U8 | int4 打包/解包往返 | 逐值一致，边界 -8/7 |
| U9 | 保存/加载往返 | 反量化权重与校准烘焙结果逐 bit 一致（需 I1 修复） |
| **U10** | **填充位在量化后非 0（刻画 D1）** | **断言 `gate/up` 填充行量化后确实非 0；证明 `zero_vision_mlp_pads` 必要** |
| **U11** | **`zero_vision_mlp_pads` 幂等 + `assert_vision_mlp_pads_zero` 通过** | **重置后填充位恰为 0；二次调用返回 0 处改动** |
| **U12** | **W4A4 下填充位污染（刻画 D1 的严重分支）** | **注入填充垃圾后真实坐标 `x_hat` 偏移显著；重置后偏移为 0** |
| **U13** | **`down_proj` 填充列量化后恰为 0** | **全 0 行在 `per_vector_block` 与 `per_block` 下均解码为 0** |
| U14 | KV Cache 委托 | `Qwen25VLQuantizedCache` 不持 nn 状态；`controller.state_dict()` 含 θ 与 signs；高精度（8bit）时与原生 cache 输出 close |
| U15 | `calibration_dtype=float32` | bf16 输入不改变量化码的确定性；bf16 直算与 FP32 算结果可区分（证明 I4 有效） |
| U16 | 旋转状态规模 | θ 计数 == 6,388,480；signs 计数 == 1,825,280（锁定 4.3 的算术） |

### 9.2 集成测试

1. 构造 2 层随机 Qwen2.5-VL 小模型（文本 `hidden=256`/2 层，视觉 1 层，
   视觉 `intermediate` 取一个不整除 128 的值），跑通
   “加载 → 填充 → 替换 → 校准 → 烘焙 → 重置填充位 → 保存 → 加载 → 前向”；
2. 真实模型单层校准：只校准 `layers.0.q_proj` 与
   `visual.blocks.0.mlp.gate_proj`，检查填充、bias、形状、填充位不变式；
3. 16 条样本端到端 W4A16 前向，与 FP16 logits 比较 KL/cos；
4. KV4 prefill + 32 decode steps，与 FP16 greedy 输出比较；
5. 视觉分辨率 512×512 与 1280×1280 两种输入，验证动态 token 数下 hook 不越界；
6. **全模型 358 层替换后，`assert_vision_mlp_pads_zero` + manifest 计数断言**。

### 9.3 数值回归

| 场景 | 期望 |
| --- | --- |
| 不量化（wrapper 只旁路） | logits 与原始模型逐元素一致 |
| `num_bits=8`（仅 fake-quant，不落盘） | 旋转后重建误差显著下降，接近 FP16 |
| 权重 only，`quantize_activation=False` | 无激活 hook 也能完成（验证 D5） |
| 关闭视觉量化 | 视觉模块零 wrapper，输出与 FP16 一致 |
| 空校准数据（`wa` 模式） | 明确报错，不静默跳过 |
| `out_features` 不整除且禁用填充 | 明确记录 `skip_reason`，不创建半量化 wrapper（I2） |

### 9.4 CI 策略

- 单元测试全部 CPU 可跑（小张量 + 小模型）；
- GPU 集成测试标记 `@pytest.mark.gpu`，默认 1 张卡；
- 真实 7B 校准不进 CI，放独立 nightly；
- **固定 `transformers` 版本并写入 manifest**；升级时先跑 U14 与集成 4、5
  （`Cache.update` 签名、`get_rope_index` 归属、config 字段名都是版本敏感点）。

---

## 10. 风险与对策

| 风险 | 触发条件 | 影响 | 对策 |
| --- | --- | --- | --- |
| **填充位被量化污染** | 任何权重烘焙/恢复之后未重置 | weight-only 侥幸无害；**W4A4 真实坐标被污染约 50%** | `zero_vision_mlp_pads` 全调用点覆盖 + `assert_vision_mlp_pads_zero` + U10–U13 |
| 视觉 MLP 填充后遗忘恢复 | 加载/部署时未先填充 | 形状不匹配、加载失败 | 加载流程固定为“填充→wrapper→载权重→载 int4→重置→断言”；manifest 记录填充 |
| **KV 量化器状态丢失** | 按 v0.1 把 `ModuleList` 挂到 `DynamicCache` | 参数不注册、不随设备迁移、不进 state_dict，`.to()` 直接报错 | 用 `nn.Module` 控制器 + Cache 委托（4.8）；U14 锁定 |
| M-RoPE 位置错误 | 手工 decode 未更新 position_ids/rope_deltas | 长上下文和视觉 token 位置错乱，指标假性下降 | 优先 `model.generate(past_key_values=cache)`；集成测试对比 FP16 输出 |
| KV 量化拦截点错误 | 在 RoPE 前量化 K | 注意力分数偏离，PPL 异常 | 只在 `Cache.update` 拦截；单测比较 8bit 与原生 cache |
| transformers 版本漂移 | `Cache.update` 签名、`rope_parameters` 改名、`get_rope_index` 归属变化 | 适配层崩溃或静默行为改变 | 锁定版本写入 manifest；config 字段一律派生 + 兜底；升级先跑 U14 |
| 视觉激活离群 | 高分辨率文档图 | 视觉层 scale 被少数 token 拉大 | 校准集覆盖 DocVQA；`clip_ratio=0.9`；按视觉 token 数分层抽样 |
| 校准过拟合 | 样本少、prompt 单一 | 评测集下降 | 256 条混合校准；held-out 选择；不用评测图 |
| bf16 数值误差 | 旋转/scale 在 bf16 计算（Givens 每级回舍入） | 码值抖动、不可复现 | 校准 FP32；保存码值而非二次烘焙 |
| 二次量化 | 从烘焙权重重新编码 | MSE 放大 1.39x，3.9% 码值不符，落盘件≠仿真件 | 缓存 `WeightRecord`，持久化直接写 |
| Kernel theta 布局不一致 | g=128 但 theta 数不为 448 | Kernel 结果错误 | U7 校验每块 448 角；复用 Kernel 现有测试 |
| DKoleo 显存爆炸 | 提高 `dk_sample_size` 且不限 batch | `cdist` 在 M=148、n=1024 时约 620 MB | `dk_sample_size = min(1024, batch)`；记录峰值 |
| 显存峰值 | 358 层校准 + 动态分辨率 | OOM | 逐层释放；激活 CPU 存储；限制 `max_pixels` |
| **误期待 prefill 加速** | 以 v0.1 的“不低于 FP16”为验收 | 验收必然失败 | 格式硬上限已实测；验收改为 decode + 显存（D6） |

---

## 11. 开发任务拆解

### 11.1 阶段

| 阶段 | 任务 | 交付物 | 依赖 | 完成定义（DoD） |
| --- | --- | --- | --- | --- |
| P0 | Qwen 结构适配与基线 | `config.py`、`modeling.py`、`invariants.py`、FP16 评测脚本 | 无 | 结构发现 358 正确；FP16 MME/MMBench 可复现；U1–U7、U10–U13、U16 通过 |
| P1 | W4A16 全模型量化 | `calibration.py`、`persistence.py`、`run_quant.py` | P0、I1/I2/I4/I9 修复（**不依赖 I5**，D5） | 358 层权重量化成功；保存/加载逐 bit 往返；填充位不变式通过；E1/E2/E3 精度达标 |
| P1.5 | processor 与 M-RoPE 适配 | `data.py` | P0 | 校准前向跑通；激活形状与统计正确；端到端 logits 指标可算 |
| P2 | W4A4 激活量化（研究） | 激活校准、搜索 | P1、P1.5 | 端到端 KL/余弦可复现；E7/E8 对照完成；**U12 通过**；明确仿真差异 |
| P3 | KV4 | `kv.py`、KV 评测 | P1、I6 | prefill/decode 与 FP16 输出对比通过；MM-NIAH 4K–32K 曲线达标 |
| P4 | Kernel 接入与性能 | 部署工件、压测报告 | P1 | 形状表全通过；数值误差 ≤ 1.1e-3；decode 加速与显存压缩达标 |
| P5 | 全量评测与报告 | 结果表、消融、误差分析 | P1–P4 | 消融矩阵完成；结论与风险归档 |

> P1 与 P1.5 解耦是本次评审的主要进度改动：weight-only 的权重校准是
> data-free 的，先交付主路径可以把 processor/M-RoPE 的风险挪出关键路径。

### 11.2 P0 细化

1. 新建 `qwen25vl_quant/` 包与配置（**从 HF config 派生全部结构参数**）；
2. 实现 `iter_linear_targets`（精确后缀匹配），输出带分组与全名的清单；
3. 实现 `pad_vision_mlp_intermediate`（幂等）、`zero_vision_mlp_pads`（幂等）、
   `assert_vision_mlp_pads_zero`；
4. 实现 U10–U13：先写**暴露缺陷**的测试（填充位量化后非 0、W4A4 污染），
   再让重置函数把它们转绿；
5. 实现空旁路模式（不量化，只包装），验证 logits 与原始模型一致；
6. 跑通 FP16 的 MME/MMBench 基线。

### 11.3 P1 细化

1. 修复 I1：`quantize_weight()` 生成并缓存 `WeightRecord`，持久化直写；
2. 修复 I2：显式 `QuantTarget` 与 `skip_reason`，manifest 计数断言；
3. 修复 I4：`calibration_dtype=float32` 与 wrapper 数值路径；
4. 修复 I9：在每层烘焙后与全模型结束后调用重置 + 断言；
5. 逐层权重校准（先视觉、后 Merger、最后 LLM），记录单层耗时以校正
   5.6 的 1–5 GPU·小时估算；
6. 保存/加载/反量化闭环（U9 逐 bit）；
7. 输出 `quantization_manifest.json`；
8. 跑 E1/E2/E3 消融首轮。

### 11.4 P1.5–P4 细化

- P1.5：Qwen processor 适配、`get_rope_index` 前向、hook 采集（视觉
  `[tokens, dim]` 与文本 `[batch, seq, dim]` 统一）。
- P2：按层训练激活旋转；搜索 `clip_ratio/lambda_dk`；建立 W4A4 与 W4A16
  对照表；**前置条件是 U12 通过**。
- P3：实现 `Qwen25VLKVController` + Cache 委托，校准 28 层 K/V 旋转；
  跑 4K–32K 检索与 greedy 输出对齐。
- P4：导出 Kernel 工件（codes/scale/θ/signs），逐形状对拍；压测 decode GEMV
  与 prefill GEMM；记录显存峰值。

### 11.5 建议提交拆分

| PR | 内容 | 可独立验证 |
| --- | --- | --- |
| PR-1 | Qwen 配置、目标发现、视觉填充 + **填充位重置与不变式**、空旁路 | U1–U7、U10–U13、U16 + FP16 一致性 |
| PR-2 | FP32 校准、`WeightRecord`、持久化修复（I1/I4） | U9 保存加载逐 bit 往返 |
| PR-3 | W4A16 全模型 + manifest | E1/E2/E3 |
| PR-4 | 校准数据/processor/M-RoPE 适配 | 采集形状与激活统计 |
| PR-5 | KV 控制器 + Cache 委托 | U14 + P3 测试 |
| PR-6 | Kernel 工件与压测 | P4 验收 |

---

## 12. 开放问题

| 编号 | 问题 | 暂定结论 | 需要验证 |
| --- | --- | --- | --- |
| Q1 | 视觉 MLP 填充是否影响下游读取 `intermediate_size` | `Qwen2_5_VLMLP.forward` 不读 config（已核源码：只用构造好的三个 Linear），但 `__init__` 读；因此**改 config 必须与改权重形状同时发生** | 全仓库搜索 + 小模型集成测试 |
| Q2 | W4A16 下视觉塔量化是否值得 | 精度收益小、prefill 会变慢；先做 E2 | E1 vs E2 精度 + 8.3 视觉 prefill 压测 |
| Q3 | `lm_head` 是否量化 | 默认关闭 | E6 消融 |
| Q4 | KV 是否存旋转域并折叠 V 旋转 | V1 不折叠，保持原基 | P3 性能/精度对比 |
| Q5 | 校准步数 100 是否足够 | 以 held-out 早停为准 | 各层 loss 曲线 |
| Q6 | transformers 版本兼容性 | 锁版本 + 适配层隔离 | U14、集成 4/5；关注 `Cache.update` 签名与 `rope_parameters` |
| **Q7** | **填充后 `down_proj` 第 26 块含 36 个零坐标，是否影响该块量化质量** | **零坐标不贡献 absmax，预期影响可忽略** | **对比第 26 块与其他块的 `weight_mse` / 码值熵** |
| **Q8** | **KV4 的显存收益口径** | **当前实现反旋转回原基并以 bf16 存 cache，收益是仿真值** | **如需真实收益，需实现 int4 cache 后端（本阶段范围外）** |

---

## 附录 A：模块全名清单（节选）

```text
model.visual.blocks.{i}.attn.qkv
model.visual.blocks.{i}.attn.proj
model.visual.blocks.{i}.mlp.gate_proj
model.visual.blocks.{i}.mlp.up_proj
model.visual.blocks.{i}.mlp.down_proj
model.visual.merger.mlp.0
model.visual.merger.mlp.2
model.language_model.layers.{j}.self_attn.q_proj
model.language_model.layers.{j}.self_attn.k_proj
model.language_model.layers.{j}.self_attn.v_proj
model.language_model.layers.{j}.self_attn.o_proj
model.language_model.layers.{j}.mlp.gate_proj
model.language_model.layers.{j}.mlp.up_proj
model.language_model.layers.{j}.mlp.down_proj
```

其中 `i ∈ [0, 31]`，`j ∈ [0, 27]`。

## 附录 B：推荐配置 JSON

```json
{
  "surequant": {
    "block_size": 128,
    "num_bits": 4,
    "clip_ratio": 0.9,
    "activation_scale_granularity": "per_vector_block",
    "weight_scale_granularity": "per_vector_block",
    "order": "hadamard_givens",
    "lambda_rec": 1.0,
    "lambda_dk": 0.5,
    "lambda_bal": 0.0,
    "lambda_range": 0.01,
    "calibration_steps": 100,
    "calibration_lr": 0.005,
    "calibration_batch_size": 128,
    "dk_sample_size": 128,
    "dtype": "float32"
  },
  "model_quantization": {
    "mode": "weight_only",
    "quantize_language": true,
    "quantize_vision": true,
    "quantize_merger": true,
    "quantize_lm_head": false,
    "pad_vision_intermediate": true,
    "enforce_pad_zero": true,
    "calibration_dtype": "float32"
  }
}
```

> `num_givens_layers` / `num_pairs_per_layer` 已故意移除：它们不参与
> `BlockGivensRotation` 构建（I7），`g=128` 时拓扑固定为 448 角。
> `dk_sample_size` 已下调到 128 与 batch 对齐（I10）。

## 附录 C：现有代码映射

| 设计项 | 现有实现 | 改造方式 |
| --- | --- | --- |
| 旋转 + 量化 | [model/sure_quantizer.py](../model/sure_quantizer.py) | 直接复用 |
| 权重烘焙 | [model/sure_quant_linear.py](../model/sure_quant_linear.py) | 增加 `WeightRecord` 缓存与 FP32 路径 |
| 逐层校准 | [llava_quant/llava_wa/calibration.py](../llava_quant/llava_wa/calibration.py) | 改造为 Qwen 目标发现与分层记录；复用 `calibrate_rotation`（非 `calibrate_llava`） |
| 校准采集 | [llava_quant/llava_wa/data.py](../llava_quant/llava_wa/data.py) | 替换 processor 与 M-RoPE 前向（P1.5） |
| 模型替换 | [llava_quant/llava_wa/modeling.py](../llava_quant/llava_wa/modeling.py) | 重写目标路径；增加填充与填充位重置；消除静默跳过 |
| 持久化 | [llava_quant/llava_wa/persistence.py](../llava_quant/llava_wa/persistence.py) | 修复二次量化；增加 manifest 与 padding 记录 |
| KV 量化 | [model/sure_quant_kv.py](../model/sure_quant_kv.py) | 复用量化核心，新增 `nn.Module` 控制器 + Cache 委托 |
| Kernel | [cuda_op/w4a16_ops.py](../cuda_op/w4a16_ops.py) | 校验形状/theta 后直接复用 |

## 附录 D：本版实测依据

下列数字由本次评审在仓库代码上实测得到，用于支撑 4.6、4.3 与 2.3 的结论；
复现脚本应落在 `tests/test_qwen25vl_invariants.py`。

| 项 | 实测值 | 支撑章节 |
| --- | --- | --- |
| `len(build_butterfly_pairs(128))` | 448（7 组 × 64，组内不相交） | 4.3、U7 |
| 填充前后未量化输出最大偏差（fp32，silu/gelu/relu/gelu-tanh/quick-gelu） | ~6e-8 | 4.6.1、U2 |
| `gate_proj` 填充行量化后 `max|w|`（σ=0.02，g=128，b=4，clip=0.9） | 1.03e-2（非 0） | 4.6.2、U10 |
| `down_proj` 填充列量化后 | 恰为 0（`per_vector_block` 与 `per_block` 均成立） | 4.6.2、U13 |
| W4A4 填充垃圾对真实坐标 `x_hat` 的偏移 | 0.208（真实激活量级 0.4） | 4.6.2、U12 |
| 重置填充位前后端到端输出误差 | 7.5365e-2 → 7.4967e-2（量化噪声内） | 4.6.2 |
| 二次量化对原权重 MSE | 4.61e-6 → 6.41e-6（1.39x） | 2.3 I1 |
| 二次量化导致的码值变化比例 | 3.94% | 2.3 I1 |
| θ 总数 / `signs` 总数 | 6,388,480 / 1,825,280（≈25.6 MB + 7.3 MB） | 4.3、U16 |
| `DynamicCache` 是否 `nn.Module` | 否（MRO: `DynamicCache → Cache → object`，无 `.to()`） | 4.8、U14 |
| `update` 签名（transformers 5.x） | `(key_states, value_states, layer_idx, *args, **kwargs)` | 4.8 |

---

**结论**：Qwen2.5-VL-7B 的量化不需要改变 SureQuant 的算法核心，主要工作是
模型适配、视觉 MLP 填充（**含填充位强制重置**）、M-RoPE/KV 拦截、校准精度与
持久化修复。本次评审发现并修正了一处阻塞级设计缺陷（填充位在量化后被污染，
会使 W4A4 视觉塔结论失效）、一处不可行的 KV 实现（`DynamicCache` 非
`nn.Module`）、两处算术错误（旋转参数规模、遗漏 Hadamard signs）与一处与
已实测结论矛盾的验收项（prefill 加速）。同时把 P1 从校准数据适配上解耦，
缩短了主路径交付链。按 P0→P4 分阶段推进，可在保持 W4A16 Kernel 兼容的
前提下，完成全模型量化、KV4 与完整评测闭环。
