# UrbanPG ReAugment Repair F1/F2

- 分支：`experiment/urbanpg-reaugment-repair-f1-f2-20261130`
- 代码提交：`5f21dda`
- 数据集：`CAD5_few_shot`（211 节点），输入 12 步、预测 12 步
- Seed：6666；batch 16；每轮 32 steps；最多 500 epochs；early stopping patience 100
- 预训练权重：复用 `/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth`
- 权重 SHA256：`630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`
- 只运行 F1、F2 微调；没有重新预训练、重训生成器或运行 E0。服务器未联网下载依赖或数据。

## 与论文 CA-D5 few-shot 对照

论文 Table 2 的 UrbanPG CA-D5 few-shot 指标为 MAE 12.70、RMSE 21.07、MAPE 16.41%。论文报告 5 次运行的平均值；本次 F1/F2 各为 seed6666 单次运行，结果仅作参考。

| 变体 | MAE（论文 12.70） | RMSE（论文 21.07） | MAPE（论文 16.41%） |
|---|---:|---:|---:|
| F1 | 12.9057（高 0.2057，1.62%） | 21.3777（高 0.3077，1.46%） | 15.61%（低 0.80 个百分点） |
| F2 | 12.9012（高 0.2012，1.58%） | 21.3668（高 0.2968，1.41%） | 15.62%（低 0.79 个百分点） |
| 论文 UrbanPG CA-D5 | 12.70 | 21.07 | 16.41% |

本次两种变体的 MAE、RMSE 高于论文值，MAPE 低于论文值。论文结果为 5-run 平均，本次是单 seed，不能据此判断统计显著性。

论文来源：[UrbanPG AAAI 2026 论文 Table 2](https://ojs.aaai.org/index.php/AAAI/article/download/38554/42516)

## 本地文件

完整目录：`D:\模型日志\UrbanPG-ReAugment-Repair-F1-F2-20261130\CAD5_few_shot\seed6666\`

F1 最终摘要：`CAD5_few_shot\seed6666\F1\finetune\CAD5_few_shot\final_summary.json`

F2 最终摘要：`CAD5_few_shot\seed6666\F2\finetune\CAD5_few_shot\final_summary.json`

F1/F2 完整日志、修复审计、生成样本和最佳模型参数均已同步到本地；归档包为 `F1_F2.tar.gz`。
