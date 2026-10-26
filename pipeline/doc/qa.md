# 问答：为什么同时比较 generate 与 graph 两种解码

## 问题

`infer_full_qt.py` 为什么要对 fp16 和 W4A16 模型，分别在 `generate` 和 `graph` 两种解码模式下测速？两种模式各适用什么场景？

## 回答

### 两种模式分别测什么

- **generate**：HF 原生的 `model.generate`，使用动态 KV cache。每个 token 都要经过 Python 循环、HF 的 logits 处理和 kernel launch。它测的是"用户用 HF 默认接口实际能得到的速度"。
- **graph**：`component/decode.py::generate_graphed`。使用 StaticCache，每一步解码都是一次 CUDA graph replay，没有 Python 和 launch 开销。它测的是"GPU 上 kernel 本身能跑多快"。

两者的差值就是框架开销（Python、launch、HF 逻辑）。只看一种模式，结论会有偏差。

### 为什么两种模式都要比

同一个模型在两种模式下的相对速度差异很大，这正是要同时比较的原因。下表来自全量 w4a16 产物的实测（[logs/cuda-pipeline/infer_compare_llava_full_w4a16_01.log](../logs/cuda-pipeline/infer_compare_llava_full_w4a16_01.log)，同一 GPU、同一次运行，每个模式 512 个新 token）：

| 模型 | generate (tok/s) | graph (tok/s) | graph / generate |
|---|---|---|---|
| fp16 | 66.82 | 69.11 | 1.03 |
| W4A16 | 76.29 | 132.10 | 1.73 |

换算成每 token 耗时（含预填充摊销）：

| 模型 | generate (ms/token) | graph (ms/token) | 差值（框架开销） |
|---|---|---|---|
| fp16 | 14.97 | 14.47 | 约 0.5 ms |
| W4A16 | 13.11 | 7.57 | 约 5.5 ms |

- **fp16 几乎不受框架开销影响**：graph 只快 3%。fp16 解码的瓶颈是读取权重的显存带宽，而不是 launch。
- **W4A16 受框架开销影响很大**：去掉框架开销后，每 token 从 13.1 ms 降到 7.6 ms。W4A16 的 kernel 本身很快，但在 generate 模式下，框架开销占了一半以上的时间。
- **同一个 W4A16 模型，两种模式的比值不同**：generate 下 W4A16 / fp16 = 1.14，graph 下 = 1.91。generate 模式下只有约 14% 的收益可以被用户感受到，其余被框架开销吃掉。

如果只跑 graph，会高估用户实际能感受到的加速（1.91 对 1.14）。如果只跑 generate，又看不出 W4A16 的 kernel 优化空间还有多大。因此两种模式都要跑，并分别报告。

**关于第一轮的结论**：第一轮（`runs/infer_opt_v2.log`，产物与当时的代码版本见 `optimize_infer.md` 第 4 节）中 W4A16 的 generate 比值只有 0.81，比 fp16 慢。全量产物加上第二轮融合之后，generate 比值已变为 1.14。以本表为准，第一轮的 0.81 已过时。

推断（尚未直接测量）：W4A16 每层的 kernel 数比 fp16 多（逆旋转、matmul、bias 等），这是它框架开销更大的原因。验证方法是对 fp16 做与 `bench/profile_decode.py` 相同的 kernel 计数。

### 两种模式的适用场景

**generate**
- 需要 HF 全部功能的场景：采样（`do_sample`）、beam search、batch > 1、自然停止（EOS）、流式输出、与其他 HF 代码集成。
- 需要报告端到端延迟，代表用户实际感受的速度。
- 作为正确性参考：`stage2_infer.py` 走的也是这条路径。

**graph**
- 单请求、贪心解码、固定最大长度的场景，例如离线批处理或单用户低延迟推理。
- 需要衡量量化模型的 kernel 性能上限，或比较不同 kernel 的改动效果（第二轮优化的 A/B 测试就用这个模式）。
- 不适用的场景：采样、batch > 1、长度动态超过 `max_cache_len` 的请求。`generate_graphed` 只支持贪心，并且 `max_cache_len` 在捕获图时固定。

### 使用建议

1. 对外报告量化收益时，同时给出 generate 和 graph 两组数字，并注明每组的含义。
2. 比较 W4A16 与 fp16 时，只有同一次运行中的比值可信。fp16 基线在不同会话之间有明显漂移（第二轮会话约 50 tok/s，本次会话约 69 tok/s），跨会话的绝对值不能直接比较。
3. 两种模式生成的文本需要核对。本次全量产物上，W4A16 的 generate 与 graph 输出在两张图上逐字相同（512 个 token），fp16 同样相同。`optimize_infer.md` 第 3 节早先记录的"静态 cache 与动态 cache 的 W4A16 输出会分叉"，在这个产物上没有复现。
4. 第二轮优化（共享输入融合、RMSNorm 融合）的 A/B 测试只在 graph 模式下完成。本次全量产物的 generate 数字（76.29）是融合后的第一次 generate 测量。

## 相关代码

- `pipeline/infer_full_qt.py`：`benchmark`、`generate_new_tokens`，两种模式的入口。
- `pipeline/component/decode.py`：`generate_graphed`，StaticCache 与 CUDA graph 解码。
- `pipeline/optimize_infer.md`：第 4 节（第一轮速度结果）、第 5 节（第二轮 A/B 与全量产物的最终结果）。

---

# 问答：W4A16 与 W4A4 产物加载和推理时的显存占用是多少

## 问题

`runs/llava_w4a16_v1` 与 `runs/llava_w4a4_v1` 在加载完成时和推理时，nvidia-smi 的 Memory-Usage 分别显示多少显存？

## 回答

### 测量方法

- 脚本：`pipeline/tests/test_memory_footprint.py`，每个模型在独立子进程中运行，避免两个模型的读数互相影响。
- 读数：`nvidia-smi --id=3 --query-gpu=memory.used`，即整块 GPU 的已用显存，与 nvidia-smi 表格中的 Memory-Usage 一致。
- 加载与推理流程与 `stage2_infer.py` 相同：`load_quantized_llava(device="cuda")`，两张示例图，`max_new_tokens=128`，提示词为 "Please describe this image."。
- 加载前基线为 3 MiB。推理过程中以约 90 ms 的间隔采样 nvidia-smi，取阶段内最大值。
- 日志：`pipeline/runs/smoke/memory_footprint_{w4a16_v1,w4a4_v1}.log`、`pipeline/runs/smoke/memory_footprint_pytest.log`，设备为 GPU 3（`CUDA_VISIBLE_DEVICES=3`）。

### nvidia-smi 读数（MiB）

| 模型 | 加载前 | 加载完成 | 推理峰值 | 推理完成 | 释放缓存后 |
|---|---|---|---|---|---|
| W4A16（`llava_w4a16_v1`） | 3 | 14129 | 14153 | 14153 | 625 |
| W4A4（`llava_w4a4_v1`） | 3 | 14255 | 14275 | 14275 | 625 |

"释放缓存后"指推理结束后删除模型并调用 `torch.cuda.empty_cache()`，此时剩余的约 625 MiB 基本是 CUDA 上下文。

### PyTorch 内部计数（MiB）

| 模型 | 加载过程峰值 allocated | 加载完成 allocated / reserved | 推理完成 allocated / reserved |
|---|---|---|---|
| W4A16 | 13473 | 3997 / 13556 | 4117 / 13560 |
| W4A4 | 13473 | 4027 / 13682 | 4035 / 13682 |

### 结论

1. **nvidia-smi 显示的约 14.1–14.3 GB 中，实际张量只占约 4 GB。** 加载时 `_from_config` 先在 GPU 上构建完整 fp16 模型（峰值 allocated 约 13.5 GB），之后把线性层替换为 W4A16 模块，原 fp16 权重被释放，但 PyTorch 缓存分配器不会把这部分显存还给驱动，因此 reserved 维持在约 13.5 GB。释放缓存后，显存降到约 625 MiB。这一解释与数据一致，但未单独做 `empty_cache` 对照实验验证。
2. **推理几乎不增加显存。** 推理峰值仅比加载完成高约 20–24 MiB。激活与 KV cache 都落在已缓存的 reserved 池中，`peak_reserved` 与加载完成时的 reserved 基本相同。
3. **W4A4 比 W4A16 多约 126 MiB。** 差值主要来自每层的激活量化器状态与 rotation 参数。两者权重码的存储规模相同（allocated 相差约 30 MiB）。
4. **若要降低 nvidia-smi 读数，可在加载后调用 `torch.cuda.empty_cache()`，或改为直接在 meta 设备上构建模型，避免先分配完整 fp16 权重。** 前者只改读数，不减少峰值；后者会降低加载时的峰值，但需要修改 `load_quantized_llava`，本次未改动。

### 局限

- nvidia-smi 采样间隔约 90 ms（每次调用约 40 ms），短暂的峰值可能漏测。精确的峰值以 PyTorch 的 `max_memory_reserved` 为准，推理阶段为 13560 MiB。
- 只使用 2 张图与 128 token 上限，未覆盖更长的生成。
- 读数包含 CUDA 上下文（约 600 MiB），且仅在 GPU 3 上测量，其它 GPU 的数值未验证。

---

# 问答：meta 构建路径是否影响 stage1 校准产物的保存，以及方案与改动文件

## 问题

采用 meta 构建路径降低推理加载的显存，是否会影响 [stage1_calibrate.py](stage1_calibrate.py) 保存校准后的量化模型？如果不影响 stage1，记录 meta 构建路径的方案，以及需要改动的文件。

## 回答

### 结论

不影响 stage1。stage1 不导入也不调用 [component/inference.py](component/inference.py) 中的 `load_quantized_llava`，meta 构建只改变推理侧"由 artifact 还原模型"的过程。

### stage1 的数据流

1. `LlavaForConditionalGeneration.from_pretrained(args.checkpoint, torch_dtype=fp16, device_map=args.device)` 加载真实的 fp16 权重。校准需要真实权重：激活收集、权重量化误差与旋转参数训练都要读取它，因此这一步不能用 meta 设备。
2. `run_calibration(model, processor, images, settings)`（[component/calibrate.py](component/calibrate.py)）在该模型上收集线性层输入，产出 `artifact`（`layers` 与 `dense_state`）。`calibrate.py` 只从 `artifact.py` 导入 `FORMAT`、`VERSION`，不依赖 `inference.py`。
3. `save_artifact(...)`（[component/artifact.py](component/artifact.py)）调用 `model_config.save_pretrained` 写 config，写 processor，并保存 `llava_w4a*.pt`。`artifact.py` 只导入 json、pathlib、typing、torch。

因此 stage1 的显存峰值（完整 fp16 模型）是校准本身需要的，meta 构建不会改变它，也不应该改变它。

### 唯一的耦合点：产物格式

meta 路径读取的内容与当前加载器相同：`load_artifact` 返回的 `layers`、`dense_state`，以及 `config.json`。只要不改变以下内容，stage1 保存的产物就与新加载器兼容：

- `layers` 的名称与字段；
- `dense_state` 的键（包括 `*.bias` 键名）；
- `format` 与 `version`。

本方案不改格式，因此不需要提升 `VERSION`。

约束：若某个模型参数在 `dense_state` 中缺失，当前路径会因 `missing` 检查报错。meta 路径必须保留同样的检查，否则缺失的参数会静默停留在 meta 上。

## meta 构建路径方案

以 [runs/smoke/memory_build_probe.py](runs/smoke/memory_build_probe.py) 中的 `meta_loader` 为原型，在 `load_quantized_llava` 中实现以下四步：

1. **构建模型**

   ```python
   with torch.device(device), no_init_weights(), init_empty_weights(include_buffers=False):
       model = LlavaForConditionalGeneration._from_config(config, torch_dtype=dtype)
   ```

   参数位于 meta 设备上，不分配显存。非持久 buffer（rotary `inv_freq`，共 33 个）仍在 `device` 上创建。缺少 `torch.device(device)` 时，这些 buffer 留在 CPU 上，logits 出现差异，这一点已在 probe 中验证。

2. **替换线性层**：meta 模型上的 `bias` 不可用，因此 bias 改为从 `dense_state[f"{name}.bias"]` 读取，再传给 `W4A16Linear` 或 `SharedInputGroup`。

3. **载入其余 dense_state**：`load_state_dict(to_load, strict=False, assign=True)`。`to_load` 排除已消费的 bias，并将张量移到 `device`。保留 `unexpected` 检查与"未覆盖 key"检查。

4. **收尾**：`model.to(device)` 处理仍在 meta 上的 buffer，然后调用 `fuse_rmsnorm` 与 `model.eval()`。

`fuse_shared_inputs=False` 分支同样要改为从 `dense_state` 取 bias，不能再读 `original.bias`。

### 需要改动的文件

| 文件 | 改动 | 必要性 |
|---|---|---|
| [component/inference.py](component/inference.py) | `load_quantized_llava` 改为 meta 构建 + `assign=True`；bias 从 `dense_state` 读取；保留 `unexpected` 与未覆盖 key 检查；`fuse_shared_inputs=False` 分支同步修改 | 必须 |
| [component/qlinear.py](component/qlinear.py) | 原则上不需改动。需确认 `W4A16Linear` 与 `SharedInputGroup` 接收的 bias 在 device 与 dtype 上与当前一致 | 视实现 |
| [tests/test_artifact_pipeline.py](tests/test_artifact_pipeline.py) | 增加新旧路径逐位比较用例（如保留 `build="gpu"` 参数作为对照） | 建议 |
| [tests/test_memory_footprint.py](tests/test_memory_footprint.py) | 不改代码，用于复测显存 | 复测 |
| [runs/smoke/memory_build_probe.py](runs/smoke/memory_build_probe.py) | 原型，实现后可删除或保留为对照，不纳入生产 | 可选 |

以下文件不需要改动：

- [stage1_calibrate.py](stage1_calibrate.py)、[component/calibrate.py](component/calibrate.py)、[component/artifact.py](component/artifact.py)：保存路径与 `load_quantized_llava` 无关。
- [stage2_infer.py](stage2_infer.py)、[infer_full_qt.py](infer_full_qt.py)、`bench/*.py`、`ablate_*.py`、[analyze_w4a4_error.py](analyze_w4a4_error.py)：`load_quantized_llava` 的签名不变，调用方无需修改。

依赖：`init_empty_weights` 来自 accelerate。stage1 使用 `device_map`，本身已依赖 accelerate，因此不引入新依赖。

### 验证计划

- 逐位一致：当前路径与 meta 路径的 logits。probe 中两个产物已通过（`bit_identical` 为 true，`max_abs_diff` 为 0.0，argmax 一致率为 1.0）。正式改动后需在 `test_artifact_pipeline.py` 中固化该比较。
- 显存：`tests/test_memory_footprint.py` 复测。
- 行为：`test_artifact_pipeline.py` 中已有的 `load_quantized_llava` 调用全部通过。

## 局限

- 本节只记录分析与方案，生产代码未改动。
- 逐位比较只覆盖单次前向 logits，未覆盖 128 token 的生成输出。
- `fuse_shared_inputs=False` 分支的显存与一致性尚未单独测量。

## 更正

上一节第 3 条"W4A4 比 W4A16 多约 126 MiB，主要来自激活量化器状态"不成立。allocated 的差约 30 MiB，其中 `act_state` 约 23.4 MiB（语言 19.5，视觉 3.8，投影 0.1）；126 MiB 是 reserved 的差，原因未确定。以本节为准。

---

# 问答：meta 构建路径的实施与测试结果

## 问题

按上一节方案实施 meta 构建路径，修改 `load_quantized_llava`。验证输出是否与改动前一致，并记录显存与测试结果。

## 修改内容

只改动 [component/inference.py](component/inference.py) 中的 `load_quantized_llava`，函数签名不变：

1. **构建**：`with torch.device(device), no_init_weights(), init_empty_weights(include_buffers=False)`。参数在 meta 上，非持久 buffer（rotary `inv_freq`）在 `device` 上创建。
2. **bias**：新增 `bias_of(name)`，从 `dense_state[f"{name}.bias"]` 读取，传给 `W4A16Linear` 与 `SharedInputGroup`。原先从 meta 模型上的 bias 取值的路径已删除。
3. **载入**：`dense_state` 中去掉所有量化层的 bias 键后，移到 `device`，用 `load_state_dict(..., assign=True)` 载入。保留 `unexpected` 检查与"未覆盖 key"检查。
4. `fuse_rmsnorm`、`model.eval()` 与 processor 加载不变。

未改动：stage1、calibrate、artifact、qlinear、fused_ops，以及所有调用方（`stage2_infer.py`、`infer_full_qt.py`、`bench/`、`ablate_*.py`、`analyze_w4a4_error.py`）。测试代码也未改动。

新增一次性验证脚本 [runs/smoke/verify_meta_loader.py](runs/smoke/verify_meta_loader.py)。它使用生产的 `load_quantized_llava`，与改动前保存的参考 logits（`runs/smoke/logits_current_{tag}.pt`）逐位比较，参考文件未被覆盖。

## 测试结果

### 1. 输出一致性

| 产物 | logits 逐位一致 | max_abs_diff | argmax 一致率 | 两张图 128 token 生成答案与改动前一致 |
|---|---|---|---|---|
| W4A16（`llava_w4a16_v1`） | true | 0.0 | 1.0 | true |
| W4A4（`llava_w4a4_v1`） | true | 0.0 | 1.0 | true |

日志：`runs/smoke/verify_meta_w4a16_v1.log`，`runs/smoke/verify_meta_w4a4_v1.log`。

### 2. 显存（GPU 3，`tests/test_memory_footprint.py` 单独运行，MiB）

| 模型 | 加载前 | 加载完成 | 推理峰值 | 释放缓存后 |
|---|---|---|---|---|
| W4A16 | 3 | 4617 | 6663 | 613 |
| W4A4 | 3 | 4755 | 5273 | 613 |

PyTorch 计数：

| 模型 | 加载 peak allocated | 加载 allocated / reserved | 推理后 allocated / peak reserved |
|---|---|---|---|
| W4A16 | 4026 | 4026 / 4044 | 4147 / 6070 |
| W4A4 | 4064 | 4064 / 4182 | 4072 / 4680 |

对比改动前（上一节的 Q&A，同一测试）：

| 模型 | 加载完成（改动前 → 改动后） | 推理峰值（改动前 → 改动后） | 释放后（改动前 → 改动后） |
|---|---|---|---|
| W4A16 | 14129 → 4617 | 14153 → 6663 | 625 → 613 |
| W4A4 | 14255 → 4755 | 14275 → 5273 | 625 → 613 |

### 3. 单元与集成测试

- `tests/test_artifact_format.py`、`tests/test_artifact_pipeline.py`、`tests/test_stage1_modes.py`、`tests/test_memory_footprint.py`：36 passed，2 skipped。跳过的 2 项是预期的 W4A4 激活层不融合用例。日志：`runs/smoke/pytest_meta_build.log`。
- `tests/test_artifact_pipeline.py` 中"融合与分离投影结果一致"用例（`fuse_shared_inputs=False` 与融合路径对比）通过。
- 单独运行 `tests/test_memory_footprint.py`：2 passed。日志：`runs/smoke/pytest_memory_footprint_alone.log`。

说明：第一次全套运行中，显存测试的基线读数为 667 MiB（原为 3 MiB）。推测是同一个 pytest 进程里先前的测试留下了 CUDA context。因此上表使用单独运行的结果。该推测未单独验证。

### 4. stage1 保存

本次未重新运行校准。stage1 的保存路径不经过 `load_quantized_llava`，产物格式未变化。`test_artifact_pipeline.py` 中的保存-加载流程已通过，可以覆盖这一点。

## 结论

- 加载峰值 allocated 从 13473 MiB 降到约 4.0 GB（W4A16 4026，W4A4 4064）。加载完成后 nvidia-smi 从约 14.1/14.3 GB 降到 4617/4755 MiB。
- 输出与改动前逐位一致，生成答案不变，相关测试全部通过。
- **更正上一节**："推理几乎不增加显存"只在旧加载方式下成立（13.5 GB 的预留池已经存在）。改动后推理阶段的预留会增长：W4A16 增加约 2.0 GB（allocated 只增加约 121 MiB），W4A4 增加约 0.5 GB。增长原因未查明，候选是 generate 阶段的临时张量。

## 局限

- 推理阶段的 allocated 峰值未单独记录。验证脚本只在加载阶段 reset 峰值统计。
- 测试仅使用两张示例图与 128 token 上限。
- 只在 GPU 3 上测试。
- 未对 `fuse_shared_inputs=False` 的显存做单独测量。

---

# 问答：nvidia-smi 与 PyTorch 如何统计显存

## 问题

[tests/test_memory_footprint.py](../tests/test_memory_footprint.py) 同时使用 nvidia-smi 和 PyTorch 报告显存，两者各自统计的是什么？为什么数值不同？

## 回答

### 一句话区别

- **nvidia-smi** 统计整块 GPU 已用的显存，由驱动报告，不区分是哪个进程、哪部分分配。
- **PyTorch** 只统计本进程里 PyTorch 分配器交给张量使用的显存。

### nvidia-smi（`memory.used`）

- 统计范围是整块 GPU：PyTorch 的缓存、每个进程的 CUDA 上下文（每个进程几百 MB）、cuBLAS/cuDNN 的工作区，以及同一块卡上的其它进程。
- 代码中 `_smi_used_mib()` 调用一次命令读取该数值。
- `_Sampler` 在后台线程中循环采样，记录每个阶段（`load`、`infer`）内的最大值。代码设定的间隔是 50 ms，但每次调用 nvidia-smi 约需 40 ms，实际间隔约 90 ms。因此短于采样间隔的峰值可能漏测。
- 由于统计的是整块 GPU，其它进程会干扰读数。这也是每个模型单独开子进程、并要求设置 `CUDA_VISIBLE_DEVICES` 的原因。

### PyTorch（`torch.cuda.*`）

PyTorch 释放张量后并不立即把显存还给驱动，而是保留在缓存中供后续复用。因此有两组数值：

- `memory_allocated()`：当前存活张量实际占用的字节数。
- `memory_reserved()`：分配器从 CUDA 申请并持有的字节数，包括缓存中空闲的部分。它总是不小于 `allocated`。
- `max_memory_allocated()`、`max_memory_reserved()`：进程启动以来的历史最大值。

代码在 `load_torch` 和 `infer_torch` 中记录这些数值。读取前先调用 `torch.cuda.synchronize()`，确保 GPU 上排队的操作已经完成。`torch.cuda.empty_cache()` 会把缓存还给驱动，因此"释放缓存后"的 nvidia-smi 读数会下降。

### 两者的关系

通常满足：nvidia-smi ≥ PyTorch reserved ≥ PyTorch allocated。差值来自 CUDA 上下文、非 PyTorch 分配的显存，以及 PyTorch 持有但未使用的缓存。

类比：nvidia-smi 像整栋楼的电表，统计所有用电。PyTorch 的数值像这一户自己的房间记账：`allocated` 是正在使用的家具，`reserved` 是租下的房间。即使家具已经搬走，房间仍然属于这一户，直到调用 `empty_cache()` 才退还。

## 相关代码

- `pipeline/tests/test_memory_footprint.py`：`_smi_used_mib`、`_Sampler`、`_worker` 中的 `load_torch` / `infer_torch`。
