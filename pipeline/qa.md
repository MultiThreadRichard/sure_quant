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
