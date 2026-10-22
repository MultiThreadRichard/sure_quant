# 保存产物优化：移除 base_checkpoint

## 1. 代码改动

删除产物中的 `base_checkpoint` 字段及其在 `CalibrationSettings` 中的对应参数。`dense_state` 原本已包含全部非量化张量，因此保存的 `llava_w4a*.pt` 本身已经是完整的权重来源，无需额外改动保存的权重内容。

| 文件 | 改动 |
|---|---|
| `component/calibrate.py` | 删除 `CalibrationSettings.base_checkpoint`；删除 artifact 中的 `"base_checkpoint"` 键 |
| `stage1_calibrate.py` | 删除传给 `CalibrationSettings` 的 `base_checkpoint=args.checkpoint`；`--checkpoint` 参数保留，仍用于加载 FP16 模型 |
| `probe_w4a4_calib.py` | 删除 `CalibrationSettings(...)` 中的 `base_checkpoint`；`DEFAULT_CHECKPOINT` 仍用于加载模型 |
| `tests/test_artifact_pipeline.py` | 删除 `CalibrationSettings` 中的 `base_checkpoint` |
| `tests/test_stage1_modes.py` | 删除 `CalibrationSettings` 中的 `base_checkpoint` |

`artifact["version"]` 保持为 1。加载器忽略未知键，旧产物（含该字段）与新产物（不含该字段）都能被同一加载器读取，因此不需要升级版本号。

## 2. 为什么删除是安全的

- 全仓库搜索 `base_checkpoint`：除上述保存端与测试外，没有任何读取位置。`component/inference.py` 的 `load_quantized_llava` 只读取 `config.json`、`load_artifact` 返回的 `layers` 与 `dense_state`，以及模型目录内的 processor 文件。
- 检查 `runs/llava_w4a16/llava_w4a16.pt` 与 `runs/llava_w4a4/llava_w4a4.pt`（脚本 `runs/smoke/check_dense_state.py`，日志 `runs/smoke/check_dense_state.log`）：
  - 模型共 686 个张量，其中 370 个线性层权重在 `layers` 中，其余 316 个在 `dense_state` 中。
  - `dense_state` 与按 `config.json` 构建的模型比较，缺失 0 个、多余 0 个、形状不一致 0 个，dtype 为 float16。
  - 因此推理时不需要访问 `base_checkpoint` 指向的目录，单个 `.pt` 已包含全部权重。

## 3. 对已保存模型的影响分析

结论：本次修改不影响已保存的 `runs/llava_w4a16`（及 `runs/llava_w4a4`）的加载。

- 加载器未改动，且不读取 `base_checkpoint`。
- 旧产物中残留的 `base_checkpoint` 键会被忽略。
- `version` 仍为 1，`format` 检查通过。
- 实测：用 `stage2_infer.py --model-dir runs/llava_w4a16` 加载，输出 "Loaded w4a16 model"，两张示例图均生成连贯的描述（日志 `runs/smoke/stage2_existing_w4a16.log`，JSON `runs/smoke/stage2_existing_w4a16.json`）。

## 4. 测试

- `pytest tests/test_artifact_pipeline.py tests/test_stage1_modes.py`：30 passed，2 skipped。跳过的两项是 W4A4 激活量化层不做 shared-input 融合的测试，属于预期跳过。日志 `runs/smoke/pytest_base_checkpoint_removal.log`。
- 以上均在 GPU 3（`CUDA_VISIBLE_DEVICES=3`）上运行。

## 5. 关于"单个 pt 文件加载"的说明

- 量化权重（packed int4、scale、旋转参数、激活量化器状态）与非量化权重（embedding、norm、lm_head、偏置、视觉塔与投影层的非线性层参数）已全部保存在同一个 `llava_w4a*.pt` 中，推理时不再从基座模型加载权重。
- 推理仍需要模型目录中的 `config.json` 与 processor 文件（tokenizer 与图像预处理配置）。这些文件很小，本次未嵌入 `.pt`。若需要真正只有一个文件，需要把 config 字典写入 artifact，并把 processor 的配置与 tokenizer 序列化进去，这是单独的改动。
- `infer_full_qt.py` 中的 FP16 对照模型仍通过 `--checkpoint` 从基座加载。它是参考基线，本身没有量化产物，所以不在本次改动范围内；推理脚本加载的量化模型已全部从 `.pt` 读取。

## 6. 下一步

重新运行 `stage1_calibrate.py` 后，新产物将不再包含 `base_checkpoint`。已保存的产物无需重新生成即可继续使用。

# 格式标识：FORMAT 默认值改为 sure_v1

## 7. 代码改动

| 文件 | 改动 |
|---|---|
| `component/artifact.py` | `FORMAT` 默认值由 `"llava_w4a16"` 改为 `"sure_v1"`；新增 `LEGACY_FORMATS = frozenset({"llava_w4a16"})`；`load_artifact` 的校验条件改为 `format` 属于 `{FORMAT} ∪ LEGACY_FORMATS` 且 `version == VERSION` |
| `component/calibrate.py` | 从 `.artifact` 导入 `FORMAT`、`VERSION`，artifact 字典中的 `"format"` 与 `"version"` 改用常量，不再写死字面量 |
| `tests/test_artifact_format.py` | 新增 4 个用例：新格式往返、旧格式 `llava_w4a16` 可加载、未知格式被拒绝、版本号不符被拒绝 |

`save_artifact` 本身不读取 `FORMAT`，写入格式由 `calibrate.py` 决定，因此两处必须同时修改，否则新保存的产物仍会写入旧字符串。

## 8. 兼容性分析

- **旧产物：** `runs/llava_w4a16/llava_w4a16.pt` 与 `runs/llava_w4a4/llava_w4a4.pt` 的 `format` 字段为 `"llava_w4a16"`，在 `LEGACY_FORMATS` 中，因此仍能加载。两者都已用新代码的 `load_artifact` 验证（`runs/smoke/check_format_compat.log`，层数均为 370）。
- **新产物：** 新的 `stage1_calibrate.py` 产物写入 `"sure_v1"`，`load_artifact` 直接接受。测试中的完整保存-加载流程覆盖了这一路径。
- **推理：** `component/inference.py` 只通过 `load_artifact` 读取产物，没有直接比较格式字符串，因此推理路径无需改动。`stage2_infer.py` 在旧 W4A16 产物上运行正常，输出连贯（`runs/smoke/stage2_existing_w4a16_format.log`）。
- **版本号：** `VERSION` 仍为 1，未变化。格式字符串与版本号两者都检查，因此未来若需要变更内容结构，应增加版本号而不是只改格式名。
- **旧字符串的长期保留：** `LEGACY_FORMATS` 只是为了读取既有产物。若不再需要读取 `llava_w4a16` 产物，可从集合中删除，此时旧产物会被拒绝。

## 9. 测试结果

- `pytest tests/test_artifact_format.py`：4 passed。
- `pytest tests/test_artifact_format.py tests/test_artifact_pipeline.py tests/test_stage1_modes.py`：34 passed，2 skipped（预期跳过的 W4A4 融合用例）。日志 `runs/smoke/pytest_format_sure_v1.log`。
- 以上均在 GPU 3（`CUDA_VISIBLE_DEVICES=3`）上运行。
