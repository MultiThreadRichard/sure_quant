# 按量化组控制坐标峰值与格点误差

在 Qwen 校准命令中加 `--dk-loss-type grid_crest`，或调用
`build_surequant_config(dk_loss_type="grid_crest")`。保留 legacy 默认值。
该选项使用 z、z_hat 和 scale，忽略 dk_on_z_hat。只改变校准，不增加推理参数。

## 机制与边界

[SpinQuant](https://arxiv.org/abs/2405.16406) 研究等价旋转的量化差异。
对于同一块的两个样本，共享正交变换保持内积和范数，所以量化前的球面最近邻距离无法区分旋转。量化后距离会变，但拉开样本不保证减少舍入误差。
[MBQ](https://arxiv.org/abs/2412.19509) 指出不同模态的任务敏感度有差异。因此这里分开报告视觉、融合和语言权重，不从权重误差推断任务收益。

令 z 为旋转后坐标，s 为当前 AbsMax 步长，q 为从假量化结果恢复的整数码。
每个定标组 g 的大小为 d。新增辅助损失为

    mean((z - stopgrad(q) * s)^2) / stopgrad(mean(z^2))
    + α mean_g [log(mean_i exp(β |z_gi| / RMS_g)) / β]

默认 α=0.005，β=4，分母加下限。正交旋转保持总能量。
在码字不变的区间，残差微分为 dz − q ds，保留最大坐标对步长的影响。
原始恒等 STE 让 z − z_hat 的直接梯度抵消。新项重新构造局部可导的重建值。
码字切换点没有平滑保证。峰值项降低少数大坐标对同组其他坐标分辨率的影响。
per_vector_block 使用每行每块，per_block 跨行。计算量随元素数线性增长。
Qwen 校准同时修复了更新前打分、更新后保存角度的错位，所有对照使用相同修复。
随机小批量仍跨批比较误差，不能保证选到全矩阵最优角度。

## 实测

[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 三个 BF16 权重矩阵的前若干行，CPU FP32，PyTorch 2.10，W4，块长 128，逐行逐块，clip 0.9，Adam 25 步，lr 0.005，patience 25。NMSE 为重建误差平方和除以原权重平方和，均在参与校准的权重集合上评估。未测打包内核、激活、PPL 或 MME。

512 行，批大小 128，seed 0，默认范围权重 0.01。最后一列为相对 legacy 的降幅。

|切片|legacy|crest|grid_crest|降幅|
|---|---:|---:|---:|---:|
|语言 Q|0.011295|0.010981|0.010846|3.97%|
|视觉 QKV 前段|0.011180|0.010829|0.010490|6.17%|
|融合 MLP|0.011408|0.011100|0.010781|5.49%|

128 行全批，关闭范围损失，seed 0/1/2 均值。最后两列仅改变 α。

|切片|legacy|crest|α=0|α=0.005|
|---|---:|---:|---:|---:|
|语言|0.011475|0.009671|0.009175|0.009086|
|视觉|0.011023|0.009850|0.008609|0.008533|
|融合|0.011500|0.009675|0.009216|0.009128|

峰值项在格点损失之上额外降低 0.88% 至 0.98%。主要收益来自整个格点误差项，实验没有单独分离归一化与步长梯度的贡献。两组同时改变了样本数和范围损失，不能据此归因两组间的差距。

## 复现

从模型第一分片 model-00001-of-00002.safetensors 读取以下键的前 512 行，按原始 BF16 小端连续字节写入 /tmp/sqvl0、1、2。原始结果见 tests/grid_crest_results.txt。

    0 model.layers.0.self_attn.q_proj.weight
    1 visual.blocks.0.attn.qkv.weight
    2 visual.merger.mlp.0.weight

    PYTHONPATH=. python3 tests/verify_grid_crest.py /tmp/sqvl
    PYTHONPATH=. python3 tests/verify_grid_crest.py /tmp/sqvl --batch

切片 SHA256

    eed6c50e5b84802da1340b5c5fcf37a7b455ca792fb9b9b936378a3846af1b39  /tmp/sqvl0
    dc2a3fa4ebd8fc63f52dc9cf1908b936424b5011efae35c3c738a362b5d9428e  /tmp/sqvl1
    5dca0b16cd62c08ee28676c56ef5f04af24e3632ffec797f607434f2f57fc050  /tmp/sqvl2
