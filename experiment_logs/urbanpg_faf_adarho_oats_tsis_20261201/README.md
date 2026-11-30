# FAF AdaRho + OATS TSIS 实验结果

目标域：`CAD5_few_shot`；seed：`6666`。下表来自各组 `final_summary.json`，MAE/RMSE 为目标流量物理单位。

| Family | Method | Best epoch | Val MAE | Test MAE | Test RMSE | Short MAE | Medium MAE | Long MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FAF | baseline | 149 | 11.8679 | 12.8039 | 21.5434 | 9.7990 | 12.1039 | 14.6564 |
| FAF | rho | 472 | 15.8665 | 16.6435 | 27.5559 | 11.1633 | 15.1187 | 20.1459 |
| FAF | adarho | 110 | 17.5325 | 18.2075 | 29.5525 | 11.4503 | 16.0518 | 22.6640 |
| FAF | faf | 108 | 17.3142 | 17.9959 | 29.3776 | 11.3202 | 15.8679 | 22.3976 |
| FAF | random_aug | 151 | 11.8309 | 12.7782 | 21.4969 | 9.7843 | 12.0812 | 14.6237 |
| OATS | baseline | 127 | 11.8762 | 12.8080 | 21.5854 | 9.8137 | 12.1117 | 14.6533 |
| OATS | sel_only | 86 | 12.5771 | 13.4693 | 22.7058 | 10.1102 | 12.6761 | 15.5455 |
| OATS | static_gen | 98 | 21.7392 | 22.6698 | 36.6825 | 13.1838 | 19.1420 | 29.1767 |
| OATS | online | 149 | 13.1628 | 14.0104 | 23.1123 | 10.1880 | 13.0369 | 16.4084 |
| OATS | explore_only | 267 | 13.2225 | 14.0451 | 23.1544 | 10.1874 | 12.9870 | 16.5030 |

## 运行说明

- 复用了服务器已有的 UrbanPG source-pretrain 权重，没有重做源域预训练。FAF 的目标域 reference 适配和 OATS 的扩散生成器训练是该分支方法内部步骤。
- 配置：batch16、每轮32步、最多500轮、patience100。FAF 与 OATS/TSIS 各5组，均为 seed6666。
- 原 FAF 代码的未来流量赋值多了一维 `unsqueeze`，导致首次运行在增强 batch 处报维度错误。修复提交为 `a62c21e`，仅移除多余维度；首次失败日志保存在 `FAF/faf_failed_shape_bug_20261201`。
- 结果遵循本分支的 32 个验证窗口参考划分；和此前使用不同验证协议的结果不能直接横向比较。
- 训练日志、逐 epoch/step 指标、配置、划分审计和最终汇总都在本目录各方法子文件夹中。训练权重与扩散生成器未复制到本地日志目录。

服务器结果目录：`/home/zhaozhiyuan/urbanpg_faf_adarho_oats_tsis_20261201/source/experiments/urbanpg_faf_oats_v2_20261201/outputs`
