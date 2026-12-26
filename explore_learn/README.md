# explore_learn：Qwen2.5-VL-7B 的 B_all / P_all 量化与评测

## 1. 两个变体

| 项目 | B_all | P_all |
|---|---|---|
| 量化范围 | 358 个线性层：LM 解码层 196 + 视觉 block 160 + merger 2 | 同左 |
| 目标函数（`calibrate.py` 中的 `chunk_loss`） | V0：$\sum_t\lVert\hat y_t-y_t\rVert^2/\sum_t\lVert y_t\rVert^2$，所有行等权，无模态划分，无分布项 | V2-FKL-μ0.1：逐 token 相对误差 + 0.1 × FKL(φ(y) ‖ φ(ŷ))，LM 的视觉行与文本行各 λ=0.5 |
| 视觉线性层的权重 | 同 V0，仅视觉行 | w=[1, 0]，仅视觉行 |
| 旋转 | 每 128 组独立，随机符号（seed 42），Hadamard + 7 级 Givens，θ 初始为 0 | 同左 |
| 量化器 | INT4 对称，逐 128 组，scale = absmax/7，不 detach，无 clip | 同左 |
| 优化 | Adam，lr 1e-2，100 步，只优化 θ | 同左 |
| 校准数据 | flickr30k test-00000 第 0–127 张（448×448） | 同左 |
| LM 校准行 | O1 视觉（4×8 网格，每图 32 个）+ 全部文本内容 token（prompt 与 caption） | 同左 |
| 视觉校准行 | 4×8 网格上的合并单元：block 线性层每单元 4 行，merger 每单元 1 行 | 同左 |
| 留出集（仅记录） | 第 128–227 张，全部视觉与文本 token | 同左 |
| 输出 | `runs/B_all/rot.pt` | `runs/P_all/rot.pt` |

两者只在目标函数上不同；数据、旋转、量化器与优化完全相同。

## 2. 目录结构

```
explore_learn/
├── README.md              本文件
├── common.py              路径、校准与留出数据切分、图像读取、build_inputs、FP16 模型加载
├── rot.py                 旋转（signs、Hadamard、Givens）、INT4 伪量化、旋转矩阵、权重量化
├── calibrate.py           量化（校准）入口：--variant B|P，一次运行产出 358 层的 rot.pt
├── fakequant.py           评测时把 rot.pt 安装为伪量化（358 层权重 + 激活 pre-hook）
├── qwen_vl_base.py        lmms-eval 的 Qwen2.5-VL 包装类（vendored 副本，已去掉 act-quant 分支）
├── lmms_backend.py        lmms-eval 后端 FakeQuantQwen（注册名 qwen_bc_fakeq）
├── run_lmms.py            启动 lmms-eval 并注册后端
├── run_calib.sh           量化入口的 shell 包装：run_calib.sh B|P [NAME] [参数]
├── run_eval.sh            评测入口的 shell 包装：run_eval.sh NAME [LIMIT]
```

## 3. 量化（校准）入口

```bash
cd /home/ecnu01/workspace/vlm_lab/exp/explore_learn

# B_all：输出 runs/B_all/rot.pt
DEV=cuda:1 bash run_calib.sh B

# P_all：输出 runs/P_all/rot.pt
DEV=cuda:1 bash run_calib.sh P
```

等价的直接调用：

```bash
python calibrate.py --variant B --name B_all --device cuda:1
python calibrate.py --variant P --name P_all --device cuda:1
```

`calibrate.py` 的执行顺序：

1. 加载 FP16 模型（不做视觉 MLP 填充）。
2. 视觉编码器与 merger 的 162 个线性层：截取合并单元的输入，逐层优化 θ。`down_proj` 的输入 3420 先零填充到 3456，rot.pt 中记录 `pad: 3456`。
3. LM 解码层的 196 个线性层：逐层截取（前向在该层 down_proj 后中止），逐线性层优化 θ。
4. 保存 `runs/<NAME>/rot.pt`（格式 `explore_learn_qwen_all_v1`，358 个条目）与 `calib_log.json`（每层的前后误差与耗时）。

参数：`--cal-images`（默认 128）、`--val-images`（默认 100）用于缩小规模做 smoke；`--name` 默认为 `<variant>_all`。

## 4. 评测入口

评测使用 lmms-eval，五个基准：SEEDBench、ScienceQA-IMG、TextVQA（val）、DocVQA（val）、OCRBench。激活与权重的伪量化在 FP16 模型上完成，推理与生成沿用 Qwen2.5-VL 的 lmms-eval 路径，输入统一缩放为 448×448。

```bash
# 全量评测
DEV=cuda:1 bash run_eval.sh B_all        # -> results/lmms/B_all/
DEV=cuda:1 bash run_eval.sh P_all        # -> results/lmms/P_all/

# 每个基准前 20 条样本（流程检查）
DEV=cuda:1 bash run_eval.sh P_all 20     # -> results/lmms/P_all_limit20/
```

脚本会在日志中检查 `Error during evaluation` 与 `Traceback`，发现时返回非零退出码（lmms-eval 出错时可能仍返回 0）。

## 5. 外部依赖

| 类型 | 位置 | 用途 |
|---|---|---|
| 模型 | `/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct` | FP16 底座（`common.MODEL_DIR`） |
| 数据 | `/home/ecnu01/workspace/data/flickr30k/data/test-0000*.parquet` | 校准与留出图像及 caption（`common.FLICKR_DIR`） |
| 包 | `lmms_eval`（已安装于 `/opt/conda/envs/vlm_lab`）、`transformers 4.57.6`、`torch 2.9.0`、`accelerate`、`pyarrow`、`qwen_vl_utils`（可选） | 运行环境 |
| 数据缓存 | `<repo>/data/hf_cache`（`HF_HOME`） | lmms-eval 的数据集缓存 |



## P + grid_crest 小规模验证

保留 P 的输入通道共享旋转和无裁剪 INT4 量化器，增加逐行归一化的格点残差和组内峰值项。使用独立名称避免覆盖 P_all：

    python calibrate.py --variant P --name P_grid_crest --reg-type grid_crest --reg-lambda 0.5 --reg-beta 4

总目标为 L_P + 0.5 [G(XR) + G(WR)]，G = mean_rows(‖z − sq‖² / ‖z‖²) + 0.005 L_crest。
固定整数码计算局部梯度，保留 s 对旋转的导数。P 主项保留原来的模态平衡，辅助项按行平均以保证分块累加一致。
相比原版 grid_crest 的整张量归一化，这里按行归一化；不采用独立旋转、额外范围损失、裁剪或 LS 搜索。部署路径与 P 相同。默认 reg_lambda 为 0，必须显式指定正权重。

从仓库根目录运行以下独立 3B 探索实验。上面的主校准命令沿用 7B 配置，两者范围不同。

    PYTHONPATH=.:explore_learn python3 tests/verify_p_grid_crest.py /tmp/sq3b

[逐次结果](../output/qwen3b_w4a4/p_grid_pilot.jsonl) 使用 3B 第一语言层 Q/K/V 的真实权重和视觉塔输出、提示词嵌入，经输入 RMSNorm 后校准。六张项目图片按索引模 3 分折，每折四张训练、两张留出，25 步，Adam 学习率 0.01。输出为不含偏置的矩阵乘积，报告三个投影、三折共九项的等权均值。

|校准目标|聚合相对误差|模态均衡误差|视觉|文本|
|---|---:|---:|---:|---:|
|P|0.023273|0.021443|0.024434|0.018453|
|P + 0.0025 crest|0.023149|0.021330|0.024296|0.018364|
|P + 0.5 grid_crest|0.022672|0.021119|0.023781|0.018457|

相对 P，聚合误差下降 2.58%（7/9 项改善），均衡误差下降 1.51%（6/9）。以均衡误差衡量，V 投影收益最大，K 投影略有退化。各折共用权重且训练集重叠，不能按九次独立试验解读。未做该组合的整模型验证。
