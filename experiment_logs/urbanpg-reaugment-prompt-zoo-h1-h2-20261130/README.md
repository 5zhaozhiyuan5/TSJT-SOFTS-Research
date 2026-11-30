# UrbanPG ReAugment Prompt Zoo H1/H2 实验记录

- 分支：`experiment/urbanpg-reaugment-prompt-zoo-h1-h2-20261130`
- 代码提交：`bc0489714c59fd1baf5e6d98dcdece7613284110`
- 数据集：`CAD5_few_shot`（211 节点），seed 6666
- 初始化权重：复用此前源域预训练模型 `/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth`，SHA256 `630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`
- 未重新进行源域预训练；按分支运行 H1、H2，未运行 E0。
- 每组生成 766 个增强样本；最终微调使用 batch 16、最多 500 epochs、patience 100、synthetic ratio 0.25、augmentation loss weight 0.25。
- 服务器实验目录：`/home/zhaozhiyuan/urbanpg_reaugment_prompt_zoo_h1_h2_20261130`。

## 与论文 CA-D5 few-shot 结果对照

论文 Table 2 的 UrbanPG CA-D5 指标：MAE 12.70、RMSE 21.07、MAPE 16.41%。论文报告五次实验平均值，指标对 12 个预测步汇总；本次是 seed 6666 的单次实验，结果仅作单 seed 对照。来源：[UrbanPG AAAI 论文](https://ojs.aaai.org/index.php/AAAI/article/download/38554/42516)。

| 变体 | 本次 MAE（相对论文） | 本次 RMSE（相对论文） | 本次 MAPE（相对论文） |
|---|---:|---:|---:|
| H1 | 13.1788（+0.4788，+3.77%） | 21.7781（+0.7081，+3.36%） | 16.0221%（−0.3879 个百分点） |
| H2 | 12.9156（+0.2156，+1.70%） | 21.4119（+0.3419，+1.62%） | 15.5777%（−0.8323 个百分点） |
| 论文 UrbanPG CA-D5 | 12.70 | 21.07 | 16.41% |

MAE 和 RMSE 低于论文结果的方向为更好；本次两组这两个误差仍高于论文值。MAPE 低于论文值的方向为更好；两组 MAPE 均低于论文值。H1 最佳验证 epoch 为 112；H2 最佳验证 epoch 为 209（最终在 early stopping 后结束）。

## 本地文件

完整文本日志、阶段诊断和指标文件按 `CAD5_few_shot/seed6666/H1`、`H2` 分类保存在本目录；未将模型权重或生成张量打入日志归档。
