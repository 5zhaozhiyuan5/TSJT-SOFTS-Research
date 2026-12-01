# Run manifest

- Branch: `experiment/urbanpg-ramp-frequency-retrieval-20261201`
- Commit: `81f4766a612c2812e95c1a121b22284a514538af`
- Dataset: CAD5 few-shot (211 nodes), history 12, horizon 12
- Seed: 6666; batch size: 16; max epochs: 500; early-stop patience: 100
- Pretrained source: existing `source_pretrain_seed6666_attempt3/best_model.pth`
- Server environment: existing `/home/zhaozhiyuan/urbanpg_env`; no install/download
- Arms: A multi-scale + low-rank; B retrieval + low-rank; C full RAMP
- Each arm uses the same source checkpoint and is run sequentially.
- Paper CA-D5 reference: MAE 12.70, RMSE 21.07, MAPE 16.41%.
- Two-percent targets: MAE <= 12.446 and RMSE <= 20.6486.
- Full model checkpoint files are retained on the server; logs/metrics are synced locally and pushed to this branch.
