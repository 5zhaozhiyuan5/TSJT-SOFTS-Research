# UrbanPG Frequency-Consistency fine-tuning — 2026-12-01

## 实验配置

- 分支：`experiment/urbanpg-frequency-consistency-ft-20261201`
- 代码提交：`265e76203699c1f9a32049a246461cd4e0fd82f0`
- 数据集：`CAD5_few_shot`（CA-D5，211 个节点），seed：`6666`
- 四个消融：`control`（关闭频率提示和一致性损失）、`frequency_only`、`consistency_only`、`full`
- batch size 16；最多 500 轮；early stopping patience 100；输入/预测长度均为 12
- 沿用服务器上已预训练参数，没有重新预训练，也没有在服务器联网下载数据或环境。
- 预训练权重 SHA-256：`630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`
- 服务器运行根目录：`/home/zhaozhiyuan/urbanpg_frequency_consistency_ft_20261201`

## 测试集结果与论文对照

论文 CA-D5 结果：MAE 12.70，RMSE 21.07，MAPE 16.41%。论文报告五次运行的平均值；本次每个变体仅跑 seed6666 一次。Δ 按“本次结果 − 论文”计算，MAPE 差值使用百分点（pp）。

| 变体 | 最佳轮 / 已训练轮数 | MAE | RMSE | MAPE | 相对论文 Δ（MAE / RMSE / MAPE） |
|---|---:|---:|---:|---:|---|
| control | 399 / 499 | 12.7228 | 21.2971 | 15.3675% | +0.0228 / +0.2271 / −1.0425 pp |
| frequency_only | 128 / 228 | 12.5966 | 21.2543 | 15.3544% | −0.1034 / +0.1843 / −1.0556 pp |
| consistency_only | 229 / 329 | 12.7627 | 21.4230 | 15.3815% | +0.0627 / +0.3530 / −1.0285 pp |
| full | 177 / 277 | 12.5846 | 21.2248 | 15.2559% | −0.1154 / +0.1548 / −1.1541 pp |

论文来源：[UrbanPG AAAI 论文，表 2（Few-shot，CA-D5）](https://ojs.aaai.org/index.php/AAAI/article/download/38554/42516#page=6)。MAPE 的差值为百分点；负值表示本次较低。四个变体中 full 的本次单 seed MAE、RMSE、MAPE 均最低。相对 control，full 的 MAE 降低约 0.1382（1.09%），RMSE 降低约 0.0723（0.34%），MAPE 降低约 0.1115 pp。单 seed 结果只反映本次划分和随机性，不能据此认定统计显著。

## 日志结构

`CAD5_few_shot/seed6666/{control,frequency_only,consistency_only,full}/` 每个变体目录都保留了 `run.log`、`console.log`、`summary.json`、`config.json`、`diagnostic_summary.json`、逐轮/逐 batch 指标、梯度与参数更新诊断、验证/测试各预测步指标。

根目录的 `runner.log`、`run_manifest.json` 和 `run_all.sh` 记录了顺序、服务器路径和复现配置。模型权重保留在服务器实验输出目录中，没有混入日志归档。
