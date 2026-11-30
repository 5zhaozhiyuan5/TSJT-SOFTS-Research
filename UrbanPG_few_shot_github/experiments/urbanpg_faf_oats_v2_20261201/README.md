# UrbanPG FAF-AdaRho + OATS-TSIS (v2)

This is a new, isolated experiment implementation. It does not modify the
official UrbanPG model files or the earlier standalone FAF/OATS/SEMPO branch.

## Preserved UrbanPG protocol

- Load the same source-pretrained checkpoint used by the existing UrbanPG few-shot runs.
- Keep the source-domain convolutional/STCA/regression backbone frozen.
- Optimize only node_emb, shared_embed, t_emb.time_day1, and t_emb.time_week1.
- Keep the original UrbanPG forward(..., training=True) path and RPR behavior for optimizer updates.
- Use deterministic model.eval() / training=False forwards for sample scoring.
- Use the official CAD5/CAD3 few-shot window datasets and scaler.
- Use validation MAE only for checkpoint selection. The official test split is evaluated once after training.

The 32-window OATS reference set is sampled from the validation split with a fixed seed.
The remaining validation windows are used for checkpoint selection. This prevents the
same 32 windows from simultaneously acting as TSIS reference and early-stopping data.
The split indices and a SHA-1 digest are saved in each run folder.

## FAF v2

Methods: baseline, rho, adarho, faf, random_aug.

1. Initialize target and reference UrbanPG models from the same source checkpoint and identical initial prompt parameters.
2. Pretrain the reference model on a random 25% subset of target TRAIN windows only.
3. For each candidate pool, compute per-window physical-unit MAE with deterministic inference:
   rho_i = target_loss_i - reference_loss_i.
4. Rank by descending rho. With the default candidate pool of 64, the target model receives
   the top 16 windows; AdaRho updates the reference model on the next 8 windows.
5. The reference learning rate is 5% of the target learning rate.
6. faf applies joint 24-step traffic augmentation (amplitude scaling, temporal smoothing,
   jitter) to selected real windows. Augmented windows are filtered with the same rho cutoff
   and a reference-loss ceiling; the reference model is updated on real windows only.
7. rho is the fixed-reference ablation; adarho enables the secondary reference update;
   faf adds the augmentation-and-filtering stage; random_aug isolates augmentation
   without rho-based selection.

The traffic augmentation is a task adaptation, not a claim that StiefelGen is reproduced.
The same transform is applied jointly to history and future flow. Time-of-day/week features
are left untouched.

## OATS v2

Methods: baseline, sel_only, static_gen, online, explore_only.

- TSIS uses the average gradient on the fixed 32-window validation reference set and
  per-window gradients, restricted to UrbanPG's four trainable prompt tensors:
  TSIS_i = <grad L(reference), grad loss_i>.
- The implementation uses torch.func.vmap(grad) where supported and falls back to
  exact per-sample autograd when an UrbanPG operator is not vmap-compatible.
- The SNR prefilter is an explicitly documented traffic adaptation: a 3-point local
  temporal trend is treated as signal and its residual as high-frequency noise.
  The 3 dB threshold is configurable and its validity rate is logged.
- Four target-training-only traffic clusters provide the OATS subset partition.
  Explore samples 32 real windows, evaluates TSIS and updates the subset-level EMA cache.
  Exploit chooses one subset using |D_l| * max(0, Phi_l) and samples 16 prompts from it.
- A compact conditional 1-D U-Net diffusion model is trained using target TRAIN windows
  only. The spatial PCA basis is fitted on target TRAIN windows only, retains at most
  32 dimensions, and the generator predicts the joint 24-step (12 history + 12 future)
  flow sequence. Time features are copied from the selected real prompt.
- The generator uses learned time-series prototypes, prototype-weighted cross-attention,
  and a traffic-cluster class embedding. It is trained with a 200-step diffusion schedule
  and sampled with DDIM.
- online uses epsilon-greedy explore/exploit (default epsilon=0.5); explore_only sets
  epsilon=1; static_gen freezes the initial TSIS ranking and generated pool; sel_only
  isolates TSIS selection without generation.

The SNR proxy, low-rank representation, traffic clustering, and lightweight U-Net are
explicit UrbanPG adaptations. They should be evaluated as such, not described as an exact
reproduction of OATS's original foundation-model generator.

## Commands

Run from UrbanPG_few_shot_github/:

    export PRETRAINED=/path/to/logs/2025-07-09-15:55:06-pre_train/best_model.pth
    export DEVICE=cuda:0
    export DATA=CAD5_few_shot
    export SEED=6666
    bash experiments/urbanpg_faf_oats_v2_20261201/run_faf.sh
    bash experiments/urbanpg_faf_oats_v2_20261201/run_oats.sh

For a first smoke test, run one method with --epochs 2 --steps_per_epoch 2.
Run full 500-epoch experiments only after the smoke test passes.

## Outputs

Each run writes run_manifest.json, data_audit.json, data_split.json,
step_metrics.jsonl, epoch_metrics.jsonl, checkpoint_events.jsonl,
best_model.pth, and final_summary.json. FAF also writes reference_pretrain.jsonl.
OATS writes a shared generator/traffic_diffusion.pth and generator_fit.json;
static_gen additionally writes static_pool_audit.json.

Important diagnostics include rho/TSIS distributions, SNR acceptance, target/reference
losses, reference update status, cluster EMA values, generated-sample acceptance,
prompt gradient norms, validation horizon MAE, runtime, and peak GPU memory.

## Reproducibility and cautions

- Run selfcheck.py before launching GPU experiments.
- The source checkpoint path and SHA-256, train/validation/test counts, fixed reference
  indices, seed, and library versions are recorded.
- Do not compare a new run to a validation score from a different validation protocol.
  Re-run the matching UrbanPG baseline under the same 32-reference/remaining-validation split.
- The code does not claim that FAF or OATS will improve MAE. The purpose of the ablations
  and mechanism logs is to determine whether their selection/generation assumptions hold
  for few-shot traffic transfer.
