nohup python pre_train.py --device cuda:0  > UrbanPG_pre_train.log &
nohup python train_fine.py --device cuda:0  --data CAD5_few_shot > UrbanPG_CAD5_few_shot.log &
nohup python train_fine.py --device cuda:0  --data CAD3_few_shot > UrbanPG_CAD3_few_shot.log &