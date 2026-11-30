# UrbanPG PromptGain 奖励消融实验

- 分支：`experiment/urbanpg-reaugment-promptgain-reward-ablation-20261130`
- 代码提交：`2f7fc2cca4b6a8b915e2fb081663187664b11100`
- 数据集：`CAD5_few_shot`（211 个节点），输入 12 步、预测 12 步
- Seed：6666；batch size：16
- 运行方式：只微调已有预训练权重；没有重新进行源域预训练，也没有在服务器下载内容
- 使用权重：`/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth`
- 权重 SHA256：`630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`
- E0 按用户要求跳过；E1、E2、E3、E4 均完成。

## 与论文 CA-D5 few-shot 结果对照

论文 Table 2 的 UrbanPG CA-D5 结果为 MAE 12.70、RMSE 21.07、MAPE 16.41%。论文 few-shot 设置使用 CA-D5 的前 10% 训练数据，输入过去 12 步预测未来 12 步，并报告 5 次运行的平均值。当前每个变体只跑了 seed6666 一次，因此与论文均值的比较仅作参考。

| 变体 | 设置 | 当前 MAE（相对论文） | 当前 RMSE（相对论文） | 当前 MAPE（相对论文） |
|---|---|---:|---:|---:|
| E1 | 关闭 PromptGain，保留 zoo reward；temperature 1.0 | 12.8763（+0.1763，+1.39%） | 21.3282（+0.2582，+1.23%） | 15.55%（−0.86 个百分点） |
| E2 | virtual PromptGain reward；temperature 1.0 | 12.8716（+0.1716，+1.35%） | 21.3171（+0.2471，+1.17%） | 15.55%（−0.86 个百分点） |
| E3 | gradient-alignment PromptGain reward；temperature 1.0 | 12.9468（+0.2468，+1.94%） | 21.4525（+0.3825，+1.82%） | 15.62%（−0.79 个百分点） |
| E4 | gradient-alignment PromptGain reward；temperature 0.5 | 12.9585（+0.2585，+2.04%） | 21.4664（+0.3964，+1.88%） | 15.63%（−0.78 个百分点） |
| 论文 UrbanPG CA-D5 | Table 2，5 次运行平均值 | 12.70 | 21.07 | 16.41% |

MAE、RMSE 越低越好：本次四个变体均高于论文报告值；MAPE 均低于论文报告值。单 seed 不能与论文的五次运行均值作显著性判断。

论文来源：[UrbanPG AAAI 2026 论文，Table 2](https://ojs.aaai.org/index.php/AAAI/article/download/38554/42516)

## 结果文件

完整本地目录：`D:\模型日志\UrbanPG-PromptGain-Reward-Ablation-20261130\CAD5_few_shot\seed6666\`

E4 最终测试摘要：`CAD5_few_shot\seed6666\E4\finetune\CAD5_few_shot\final_summary.json`

E4 完整日志、生成结果及模型权重已同步到该目录。E1–E3 的完整日志也在同一 seed 文件夹下。GitHub 分支只存放文本日志与指标，不包含大体积权重和 tensor 文件。
