# RAMP retrieval-temperature calibration experiment

- Branch: `experiment/urbanpg-ramp-temperature-calibration-20261201`
- Parent result branch: `experiment/urbanpg-ramp-frequency-retrieval-20261201`
- One controlled change: full RAMP arm C uses retrieval temperature `0.05` instead of `0.2`.
- Dataset: CAD5 few-shot (211 nodes), input/output length 12/12.
- Seed 6666, batch 16, max 500 epochs, early-stop patience 100.
- Reuse the existing source-pretrained checkpoint, server environment, and dataset. No pretraining, installation, or server download.
- Keep the train-only retrieval bank, top-k=4, 12-step overlap exclusion, optimizer, loss, and all other parameters unchanged.
- Rationale: RAMP C at temperature 0.2 had retrieval confidence 0.0084, normalized entropy 0.991, and top-1 weight 0.293. A lower temperature tests whether sharper top-k weights let retrieval contribute a useful signal.
- Use validation MAE for checkpoint selection and validation diagnostics for retrieval entropy/confidence. Evaluate test only once after training; compare test metrics to paper CA-D5.
- Success target: MAE <= 12.446 and RMSE <= 20.6486 (2% below paper CA-D5 12.70/21.07).
