# W4A4 v2 校准数据融合变体实验

范围：`pipeline/stage1_w4a4_v2_calibrate.py` 的校准图像来源。当前校准图全部来自 flickr30k，本实验引入 ShareGPT4V（COCO train2017）图像，设计 flickr30k 与 COCO 的融合变体，并记录实验相关的代码文件。

本文档记录变体设计与代码改动，不记录实验结果。

## 0. 结论

- 融合方式的差异体现在"两个来源各占多少图"，合并向量的方式不影响结果。原因见第 1 节。
- 变体 X1–X3 为 flickr30k 与 COCO 的图像级混合（128 张），配比分别为 50/50、25/75、75/25；X4 为纯 COCO（128 张）。
- 算法与超参数与 `stage1_w4a4_v2_calibrate.py` 的 `--weight-quant asym` 运行一致，只改变校准图像列表。

## 1. 融合机制分析

- `load_parquet_images` 与 `load_image_files` 都输出 RGB PIL 图像列表，可直接拼接。
- `collect_linear_inputs_uniform` 为每个输入向量分配独立随机 key，每层保留 key 最小的 1024 个向量。因此图像顺序不影响结果，每个向量被保留的概率只与向量总数有关。
- LLaVA-1.5 将每张图统一为 576 个视觉 token，因此 N 张 flickr 与 M 张 COCO 的候选向量比例为 N : M，与按图像数配比等价。
- 每层保留的 1024 个向量仅占候选池约 1.4%，配比决定这 1024 个样本中两个域的比例。

## 2. 数据源

| 来源 | 路径 | 取法 |
|---|---|---|
| flickr30k | `/home/ecnu01/workspace/data/flickr30k/data/test-00000-of-00009.parquet` | 前 N 张（与原流程一致） |
| ShareGPT4V COCO | `/home/ecnu01/workspace/data/ShareGPT4V/data/coco/train2017/`；索引为 `sharegpt4v_instruct_gpt4-vision_cap100k.json` 中 `image` 以 `coco/` 开头的条目 | 按路径去重（50012 张）后，`random.Random(42).sample` 不放回抽取 M 张 |

只使用图像，ShareGPT4V 的标注文本不进入模型输入。提示词保持 `"Please describe this image."`。

## 3. 变体

| 编号 | flickr30k | ShareGPT4V COCO | 合计 | flickr 占比 |
|---|---|---|---|---|
| X1 | 前 64 张 | 随机 64 张 | 128 | 50% |
| X2 | 前 32 张 | 随机 96 张 | 128 | 25% |
| X3 | 前 96 张 | 随机 32 张 | 128 | 75% |
| X4 | 0 张 | 随机 128 张 | 128 | 0% |

X1 与 X3 的 flickr 部分都取前 N 张，X2 的 flickr 部分是 X1 的子集。

## 4. 固定不变的部分

- 模型 `llava-1.5-7b-hf`，float16；提示词 `"Please describe this image."`。
- 校准超参数与 stage1 默认值一致：`calibration_steps=200`、`calibration_lr=0.005`、`clip_ratio=0.9`、`lambda_rec=10`、`lambda_dk=0.8`、`lambda_bal=0`、`lambda_range=0.01`、`calibration_batch_size=128`、`dk_sample_size=1024`。
- `rotation_objective=output`、`weight_quant=asym`、`train_weight_clip=0.9`、`selection=per_layer`，量化范围为视觉塔、mm_projector、语言模型。
- `max_vectors_per_layer=1024`，`validation_fraction=0.2`，seed 42。

## 5. 代码文件

### 5.1 新增文件

| 文件 | 作用 |
|---|---|
| `pipeline/tests/exp-calib-data/run_calib_mix.py` | 变体校准入口。`--variant {X1,X2,X3,X4}` 选择图像配比，构造校准图像列表并写入清单 JSON，然后调用 `run_calibration_k` 并保存产物。`--dry-run` 只构造图像列表与清单，不加载模型。 |
| `pipeline/tests/exp-calib-data/run_variants.sh` | 批量启动脚本：X1 与 X2 分别在 GPU 1、GPU 3 上并行，X3 接在 X1 之后在 GPU 1 上运行。 |

`run_calib_mix.py` 的具体行为：

- 复用 `stage1_w4a4_v2_calibrate.build_parser()` 的默认参数，并强制 `--weight-quant asym`；`--output-dir` 固定为 `pipeline/runs/llava_w4a4_v2_asym_<variant>`。
- flickr 部分用 `load_parquet_images`，COCO 部分用 `load_image_files`，拼接后传入 `run_calibration_k`。
- 每次运行在 `pipeline/runs/dev/w4a4_v2/calib_data/` 写入 `calib_images_<variant>_<时间戳>.json`，记录 flickr 行号与 COCO 相对路径，便于复现。
- 日志文件由启动命令重定向到 `pipeline/runs/dev/w4a4_v2/calib_data/calibrate_llava_w4a4_v2_asym_<variant>_<时间戳>.log`。

已知限制：`run_variants.sh` 以普通后台方式启动，shell 退出时会终止子进程。X3 首次运行因此在第 228/370 层被中断，之后手动以 `setsid nohup` 在 GPU 3 重跑。之后启动长任务应使用 `setsid nohup`。

### 5.2 修改的已有文件

本实验未修改任何已有代码文件。`run_calib_mix.py` 只读取以下已有模块：

- `pipeline/stage1_w4a4_v2_calibrate.py`：`build_parser`（只读调用）。
- `pipeline/component/data.py`：`load_parquet_images`、`load_image_files`（只读调用）。`data.py` 中的 `collect_linear_inputs_uniform` 等改动在本实验开始前已存在，属于未提交的既有改动。
- `pipeline/component/w4a4_calibrate.py`、`component/artifact.py`、`component/calibrate.py`、`component/paths.py`：只读调用。

## 6. 本轮未纳入的方案

- 按模块分源：视觉塔与语言模型分别使用不同来源的图像。需要分别收集不同模块的激活，改动较大。
- 两阶段校准：先用一个来源拟合，再用另一个来源微调 scale。
- 基于内容的选图（标注长度分层、CLIP k-center 等）。

## 7. MME 评分统计

来源：`pipeline/runs/bench/mme_v2/<模型>/metrics/metric.txt`。Perception 与 Cognition 各取 total score 及各子类别 score，合计为两个 total score 之和。

| 模型目录 | Perception total | existence | count | position | color | posters | celebrity | scene | landmark | artwork | OCR | Cognition total | commonsense_reasoning | numerical_calculation | text_translation | code_reasoning | 合计 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llava_w4a4_v2_01 | 1407.82 | 195.00 | 140.00 | 118.33 | 150.00 | 130.95 | 118.53 | 157.25 | 149.75 | 110.50 | 137.50 | 293.57 | 113.57 | 57.50 | 50.00 | 72.50 | 1701.39 |
| llava_w4a4_v2_asym_01 | 1360.78 | 195.00 | 146.67 | 110.00 | 160.00 | 113.27 | 97.35 | 150.75 | 152.25 | 113.00 | 122.50 | 263.57 | 108.57 | 37.50 | 50.00 | 67.50 | 1624.36 |
| llava_w4a4_v2_asym_02_run1 | 1399.82 | 190.00 | 153.33 | 113.33 | 160.00 | 130.61 | 120.29 | 161.50 | 147.00 | 106.25 | 117.50 | 280.36 | 107.86 | 50.00 | 62.50 | 60.00 | 1680.18 |
| llava_w4a4_v2_asym_02_run2 | 1399.82 | 190.00 | 153.33 | 113.33 | 160.00 | 130.61 | 120.29 | 161.50 | 147.00 | 106.25 | 117.50 | 280.36 | 107.86 | 50.00 | 62.50 | 60.00 | 1680.18 |
| llava_w4a4_v2_asym_X1 | 1409.46 | 195.00 | 148.33 | 106.67 | 150.00 | 147.96 | 120.00 | 157.00 | 156.00 | 113.50 | 115.00 | 272.14 | 117.14 | 40.00 | 50.00 | 65.00 | 1681.60 |
| llava_w4a4_v2_asym_X2 | 1381.34 | 195.00 | 126.67 | 123.33 | 145.00 | 140.48 | 134.12 | 159.75 | 153.50 | 111.00 | 92.50 | 293.57 | 113.57 | 50.00 | 65.00 | 65.00 | 1674.92 |
| llava_w4a4_v2_asym_X3 | 1417.76 | 195.00 | 136.67 | 116.67 | 150.00 | 142.18 | 115.00 | 157.25 | 153.00 | 122.00 | 130.00 | 291.43 | 111.43 | 47.50 | 57.50 | 75.00 | 1709.19 |
| llava_w4a4_v2_asym_X4 | 1378.39 | 185.00 | 143.33 | 111.67 | 155.00 | 125.51 | 105.88 | 149.25 | 151.50 | 111.25 | 140.00 | 273.93 | 111.43 | 52.50 | 50.00 | 60.00 | 1652.32 |

## 8. MMBench per-category 统计

来源：`pipeline/runs/mmbench/<模型>/metrics_<模型>.json` 的 `per_category` 与 `accuracy`，单位为百分比。5 个文件的类别键完全一致，每个模型评测 4377 题。

| 类别 | llava_w4a4_v2_asym_02 | llava_w4a4_v2_asym_X1 | llava_w4a4_v2_asym_X2 | llava_w4a4_v2_asym_X3 | llava_w4a4_v2_asym_X4 |
|---|---|---|---|---|---|
| action_recognition | 82.06 | 89.24 | 87.44 | 89.24 | 85.65 |
| attribute_comparison | 51.06 | 36.17 | 40.43 | 51.06 | 45.39 |
| attribute_recognition | 76.45 | 68.12 | 70.29 | 72.10 | 75.72 |
| celebrity_recognition | 74.75 | 77.78 | 74.75 | 73.74 | 75.76 |
| function_reasoning | 72.52 | 69.97 | 75.08 | 69.97 | 74.44 |
| future_prediction | 30.66 | 24.09 | 36.50 | 37.23 | 35.04 |
| identity_reasoning | 86.93 | 89.20 | 86.93 | 89.20 | 87.50 |
| image_emotion | 82.00 | 78.00 | 82.00 | 78.00 | 78.00 |
| image_quality | 31.17 | 22.08 | 22.08 | 25.97 | 25.97 |
| image_scene | 94.65 | 95.13 | 92.70 | 93.19 | 95.13 |
| image_style | 56.60 | 62.26 | 64.15 | 62.26 | 64.15 |
| image_topic | 78.57 | 81.43 | 81.43 | 78.57 | 78.57 |
| nature_relation | 32.40 | 36.87 | 30.73 | 33.52 | 29.05 |
| object_localization | 36.51 | 39.68 | 37.78 | 35.24 | 33.33 |
| ocr | 55.00 | 60.00 | 57.50 | 50.00 | 57.50 |
| physical_property_reasoning | 34.70 | 34.70 | 36.53 | 34.70 | 36.53 |
| physical_relation | 32.98 | 28.72 | 20.21 | 28.72 | 28.72 |
| social_relation | 74.42 | 88.37 | 83.72 | 83.72 | 81.40 |
| spatial_relationship | 11.86 | 11.86 | 18.64 | 20.90 | 20.90 |
| structuralized_imagetext_understanding | 14.89 | 17.73 | 16.31 | 18.79 | 18.79 |
| **accuracy** | **58.81** | **59.29** | **59.33** | **59.36** | **59.81** |

说明：`llava_w4a4_v2_asym_X4` 有 4 条输出无法解析（`num_unparsed_outputs=4`），其余模型为 0。未解析输出按错误计入 accuracy：`pipeline/bench/mmbench_eval.py` 中 `extract_choice` 返回 None 时，`correct = (None == expected)` 为 False，该题仍计入分母（`run_eval` 中 `graded[question_id].append(correct)`）。CircularEval 下，题目只有所有轮次都正确才计为正确。4 条记录均为 `correct=False`，已从 `answers_llava_w4a4_v2_asym_X4.jsonl` 按同一规则重算，accuracy 0.598127 与 `metrics_llava_w4a4_v2_asym_X4.json` 一致。
