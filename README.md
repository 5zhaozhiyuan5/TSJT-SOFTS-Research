# [AAAI'26]✨ UrbanPG: An Efficient Framework with Personalized Context and General Backbone Interaction for Urban Spatio-Temporal Learning
<div align="center">
  <img src="UrbanPG.png"  width="100%">
</div>
As urban data expands, existing spatio-temporal models encounter challenges such as high context dependency, poor cross-scenario generalization, and inefficient computational performance. To address these issues, we propose UrbanPG, an efficient and scalable framework for spatio-temporal learning. UrbanPG separates task-specific personalized patterns from general patterns, enabling unified spatio-temporal modeling and efficient knowledge generalization across scenarios. The key innovations of UrbanPG include: the development of a lightweight, context-independent general backbone utilizing linear spatio-temporal attention for scalable cross-scenario deployment; a personalized context prompt mechanism designed to model heterogeneity through spatio-temporal embeddings and random perturbation regularization, interacting with the backbone to enhance pattern differentiation; the proposal of multi spatio-temporal learning paradigms for rapid knowledge transfer and generalization to downstream tasks through fine-tuning personalized context prompts while freezing the backbone. Experimental results demonstrate that UrbanPG achieves state-of-the-art performance in large-scale forecasting, few-shot transfer, and continual learning tasks across eight real-world datasets, showcasing exceptional performance, strong generalization, and significant reductions in computational overhead.

# 📊 Datasets
The large-scale dataset LargeST [1] can refer to the data processed by PatchSTG [2]. PEMS-Stream and AIR-Stream are accessible via TrafficStream [3] and EAC [4].

# 🚀 Installation and Quick Start
## Quick Start
It's easy to run! Here are some examples:
### Large-Scale Forecasting
```
cd UrbanPG_github
nohup python main.py --config ./config/sd.conf > UrbanPG_sd.log &
nohup python main.py --config ./config/gba.conf > UrbanPG_gba.log &
nohup python main.py --config ./config/gla.conf > UrbanPG_gla.log &
nohup python main.py --config ./config/ca.conf > UrbanPG_ca.log &
```
### Few-Shot Forecasting
```
cd UrbanPG_few_shot_github
nohup python pre_train.py --device cuda:0  > UrbanPG_pre_train.log &
nohup python train_fine.py --device cuda:0  --data CAD5_few_shot > UrbanPG_CAD5_few_shot.log &
nohup python train_fine.py --device cuda:0  --data CAD3_few_shot > UrbanPG_CAD3_few_shot.log &
```
### Continual Forecasting
```
cd UrbanPG_CL_github
nohup python main.py --conf conf/UrbanPG_PEMS.json --gpuid 0 --seed 43 > UrbanPG_PEMS.log &
nohup python main.py --conf conf/UrbanPG_AIR.json --gpuid 0 --seed 43 > UrbanPG_AIR.log &
```

# 🎯 Results
<p align="center">
  <img src="r1.png" width="100%">
</p>

# 🔗 Acknowledgement
We greatly appreciate the following GitHub repositories for their valuable code, data, and contributions.

[1] Liu et al. Largest: A benchmark dataset for large-scale traffic forecasting.

[2] Fang et al. Efficient large-scale traffic forecasting with transformers: A spatial data management perspective.

[3] Chen et al. TrafficStream: A streaming traffic flow forecasting framework based on graph neural networks and continual learning.

[4] Chen et al. Expand and Compress: Exploring Tuning Principles for Continual Spatio-Temporal Graph Forecasting.
