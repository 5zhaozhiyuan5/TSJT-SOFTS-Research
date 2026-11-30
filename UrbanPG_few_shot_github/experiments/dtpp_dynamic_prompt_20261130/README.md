# DTPP: Dynamic Traffic-state Pattern Memory Prompt for UrbanPG

## Research target

Improve target-city few-shot adaptation by replacing the **static-only node prompt usage** with a sample-conditioned dynamic node prompt. The pretrained UrbanPG forecasting backbone remains frozen. The target adaptation model learns:
- the original target node embeddings and temporal embeddings;
- a multi-scale historical traffic-state encoder;
- a learnable traffic-pattern memory bank;
- a query/key/value retrieval path and a gated dynamic prompt generator.

This is a substantive change to the personalization path, not a new forecasting backbone.

## Architecture

For target input (X\in\mathbb R^{B\times T\times N\times 3}), DTPP reads only the observed history traffic channel (X[...,0]). It does **not** read future labels or validation/test labels.

For each node, the state encoder builds:
- traffic level (x_t);
- first difference \(\Delta x_t\);
- second difference \(\Delta^2 x_t\).

Local and dilated temporal convolution branches encode short- and longer-range evolution. Temporal attention pools the encoded sequence to (h_{b,n}\in\mathbb R^{128}).

The query conditions on the current traffic state and the learned static node embedding:
\[
q_{b,n}=f_q([h_{b,n};e_n]).
\]
A shared learnable memory bank has `M=8` slots and `H=4` attention heads. Each head retrieves from its own key/value subspace:
\[
A_{b,n,h}=\operatorname{softmax}(q_{b,n,h}K_h^\top/\sqrt{D/H}),\qquad
r_{b,n}=\operatorname{Concat}_h(A_{b,n,h}V_h).
\]
A gated generator then produces a residual prompt:
\[
\delta p_{b,n}=s\,g([h_{b,n};e_n;r_{b,n}])\odot
\frac{\tanh(\operatorname{LN}(f_p([h_{b,n};r_{b,n}]))) }{\sqrt D},
\]
and the final sample-conditioned node prompt is:
\[
e_{b,n}^{\mathrm{dyn}}=e_n+\delta p_{b,n}.
\]

Unlike the previous static prompt path, the per-sample prompt is passed to both the UrbanPG feature modulation and the frozen DLGA node-attention aggregation. The original static two-dimensional node-embedding path remains unchanged when DTPP is disabled.

## What changed in the repository

1. `model_fine.py`: added `DynamicTrafficPrompt`, `enable_dynamic_prompt()`, and an optional dynamic forward path.
2. `model_pre.py`: DLGA now accepts either original static node embeddings `[D,N]` or DTPP sample-conditioned embeddings `[B,D,N]`. The static branch retains the original operations.
3. `experiments/urbanpg_standalone_20261130/train_standalone.py`: added `baseline` and `dtpp` modes, attaches DTPP before optimizer construction, and records DTPP mechanism statistics.
4. `diagnostics.py`: reports dynamic prompt parameter count, parameter changes and gradients separately.
5. This folder: CPU self-check, controlled-run script, analysis utility and protocol.

The pretrained source checkpoint is loaded exactly as before. Its `conv`, `st_module` and `regression_layer` parameters remain frozen. DTPP and target prompt parameters are trainable.

At the default CAD5 configuration (`state_dim=128`, 8 memory slots, 4 heads), DTPP adds **763,906 trainable parameters**. Together with the original 129,792 target prompt parameters, the target-side trainable count is about **893,698**; the pretrained forecasting backbone remains frozen.

## Initial experiment

Compare:
- D0 / `baseline`: original static UrbanPG target prompts, real target TRAIN only.
- D1 / `dtpp`: static node prompts plus DTPP dynamic state/memory prompts, real target TRAIN only.

The two arms use the same data loader, seed, batch size, optimizer, update budget, validation checkpoint selection and test evaluation. No ReAugment generated samples are used.

Defaults: CAD5 few-shot (509 target TRAIN windows), seeds 6666 and 2026, batch 16, 32 optimizer steps per epoch, 500 maximum epochs, early-stop patience 100, Ranger learning rate 0.001 and weight decay 0.0001. DTPP defaults: 8 memory slots, 4 attention heads, state dimension 128, dropout 0.1, initial prompt scale 0.25.

## Run

From `UrbanPG_few_shot_github/`:

```bash
git switch experiment/urbanpg-dtpp-dynamic-memory-prompt-20261130
git pull
export SRC=/absolute/path/to/official_source_urbanpg_checkpoint.pth
export DEVICE=cuda:0
export SEEDS="6666 2026"
bash experiments/dtpp_dynamic_prompt_20261130/run_dtpp.sh
```

Set `DATASET=CAD3_few_shot` only if that dataset is available in the expected `data/` layout. The script runs the baseline and DTPP sequentially for each seed.

## Diagnostics

- `run_manifest.json`: source checkpoint SHA256, git commit, software/GPU and run configuration.
- `data_audit.json`: train/validation/test window counts and TRAIN-only traffic audit.
- `initial_parameters.json`: frozen backbone vs trainable prompt/module parameter counts.
- `step_metrics.jsonl`: per-step losses, group gradient norms, clipping, timing, GPU memory and DTPP attention/gate diagnostics.
- `standalone_updates.jsonl`: per-epoch memory usage, normalized attention entropy, gate strength, dynamic/static prompt norm ratio and key diversity.
- `epoch_metrics.jsonl`: train/validation metrics and parameter movement.
- `validation_horizons.jsonl`: validation MAE by forecast horizon.
- `checkpoint_events.jsonl`: validation-only checkpoint selection.
- `final_summary.json`, `test.csv`: one final test evaluation after selecting the best validation checkpoint.
- `comparison.json`: baseline vs DTPP differences for each seed.

Important DTPP diagnostics:
- Low normalized memory usage entropy or one dominant top-1 slot suggests memory collapse.
- Near-zero dynamic/static prompt norm ratio suggests the new branch is not influencing prediction.
- Very high dynamic/static ratio suggests the dynamic prompt may overwhelm the static identity prompt.
- Near-zero dynamic prompt gradients indicate a disconnected/ineffective branch.
- The memory key off-diagonal cosine statistic diagnoses prototype redundancy.

## Scope and caveats

This is an implementation hypothesis and experiment branch, not a claim that DTPP is novel or already improves accuracy. The CPU self-check validates tensor shapes, gradients and frozen-backbone behavior. It does not replace GPU training or multi-seed results. A single CAD5 result is not enough to establish generalization.
