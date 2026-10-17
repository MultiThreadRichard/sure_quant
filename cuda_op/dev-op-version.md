# cuda_op 目录整理说明

整理方式：按算子版本分目录，每个版本目录含该版本的**算子代码 + md 文档 + 编译目录**（与已整理好的 `opt2/` 一致）。跨版本的测试/基准脚本留在顶层不动。

共整理 **6 个版本**。

## 1. 版本目录

| 目录 | 模块 | 文件 |
|---|---|---|
| `base/` | `w4a16_ops` (SM89/RTX4090 基线) | `w4a16_ops.cu` `w4a16_ops.py` `w4a16_gemm_kernel_design.md` `build/` |
| `sm120/` | `w4a16_sm120_ops` (sm120 首版) | `w4a16_sm120_ops.cu` `w4a16_sm120_ops.py` `w4a16_sm120_kernel_design.md` `ppt-sm120-w4a16-report.md` `build_sm120/` |
| `fused/` | `w4a16_sm120_fused` | `w4a16_sm120_fused.cu` `w4a16_sm120_fused.py` `w4a16_sm120_fused_design.md` `build_sm120_fused/` |
| `opt/` | `w4a16_sm120_ops_opt` | `w4a16_sm120_ops_opt.cu` `w4a16_sm120_ops_opt.py` `w4a16_sm120_optimization_report.md` `build_sm120_ops_opt/` |
| `fused_opt/` | `w4a16_sm120_fused_opt` | `w4a16_sm120_fused_opt.cu` `w4a16_sm120_fused_opt.py` `build_sm120_fused_opt/` |
| `opt2/` | `w4a16_sm120_ops_opt2`（已整理，未动） | `w4a16_sm120_ops_opt2.cu` `w4a16_sm120_ops_opt2.py` `bench_w4a16_sm120_reduce_fusion.py` `w4a16_sm120_splitk_reduce_optimization.md` `build_sm120_ops_opt2/` |

`ppt-sm120-w4a16-report.md` 移入 `sm120/`：它只引用 sm120 的三个文件，放同目录链接自然成立。

## 2. 顶层保留（未移动）

- **跨版本驱动**：`bench_w4a16_sm120_opt.py`（对比 4 个版本）、`bench_w4a16_sm120_fused.py`（2 个）、`test_w4a16_sm120_ops.py`（base+sm120）、`test_w4a16_ops.py`、`bench_gemm.py`、`build.py`
- **跨版本设计文档**：`learned_rotation_operator_design.md`、`llava_rotation_calibration_and_kernel_mapping.md`

这些脚本用 `Path(__file__).resolve().parent` 推导 `_HERE`/`REPO_ROOT`，移入子目录会同时破坏版本间 import 和仓库根定位，故留在顶层。

## 3. 编译目录：结论是**必须改**

三个原因，任一条都足以否定"保留原编译目录"：

1. 每个 loader 的 `_BUILD_DIR = _HERE / "<name>"`，`_HERE` 来自 `__file__` —— 源码移动，路径必然跟着变。
2. 旧 `build.ninja` 内嵌**绝对**源码路径，移动后缓存不可复用。实测：把 `build_sm120_ops_opt/` 原样挪到 `opt/` 后 import，**耗时 79s 重新编译**，未命中缓存。
3. 旧目录本身是被污染的：各 loader 都用 `os.environ.setdefault("TORCH_EXTENSIONS_DIR", ...)`，**谁先 import 谁决定所有人的编译目录**。实测 `build_sm120/` 里塞了 **5 个不同版本**的扩展。

处置：
- 删除 4 个旧编译目录（`build/` `build_sm120/` `build_sm120_fused/` `build_sm120_ops_opt/`，共 29 MB）。已确认其中**只有可再生成产物**（`.so` `.o` `build.ninja` `.ninja_log`），无其他内容。
- 各版本目录首次 import 时自动重建自己的编译目录。
- **修复根因**：5 个 loader 全部改为显式传 `build_directory=`（`opt2` 此前已修），并补 `mkdir`——显式传参时 `load()` 不会自建目录。现在每个版本目录**恰好一个**扩展，互不污染。

## 4. 改动清单

| 文件 | 改动 |
|---|---|
| `base/ w4a16_ops.py`、`sm120/`、`fused/`、`opt/`、`fused_opt/` 的 loader | 加 `build_directory=` + `mkdir` |
| `build.py`、`bench_gemm.py`、`test_w4a16_ops.py`、`test_w4a16_sm120_ops.py`、`bench_w4a16_sm120_fused.py`、`bench_w4a16_sm120_opt.py` | `sys.path` 增加对应版本目录 |
| `opt2/bench_w4a16_sm120_reduce_fusion.py` | `sys.path` 增加 `../opt`（基线 `_opt` 的所在） |
| `sm120/w4a16_sm120_kernel_design.md` | 6 处相对链接改指向 `../base/`、`../test_...` |

各版本 `.cu` 算子代码本身**未改动**；md 中仅修了会点不开的相对链接，正文里的文件名提及保持原样。

## 5. 测试结果（`CUDA_VISIBLE_DEVICES=3`，逐个实跑）

| 脚本 | 结果 | 耗时 |
|---|---|---|
| `build.py` | PASS | 113s（含 base 编译） |
| `bench_gemm.py` | PASS | 6s |
| `test_w4a16_ops.py` | PASS | 8s |
| `test_w4a16_sm120_ops.py` | PASS | 128s（含 sm120 编译） |
| `bench_w4a16_sm120_fused.py` | PASS | 175s（含 fused 编译） |
| `bench_w4a16_sm120_opt.py` | PASS | 89s（含 opt/fused_opt 编译） |
| `opt2/bench_w4a16_sm120_reduce_fusion.py` | PASS | 13s，逐位一致性 PASS |

7/7 通过。
