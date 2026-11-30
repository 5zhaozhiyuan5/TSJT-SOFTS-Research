"""UrbanPG target-domain bridge for the official ReAugment (ICML 2026).

Preserves the vendored Model Zoo / VMAE / GRPO code. Only TRAIN windows are
used to learn augmentation; the feedback query is a blocked, embargoed portion
of those TRAIN windows. No validation/test labels enter the generator.
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "third_party" / "ReAugment"))

from reaugment.pipeline import DatasetPreset, ReAugmentConfig, ReAugmentPipeline
from model_fine import UrbanPG
from model_pre import UrbanPG as PretrainUrbanPG


def clock_features(raw_clock):
    """[T,2] (time-of-day fraction, weekday 0..6) -> timeF covariates [T,5]."""
    tod = raw_clock[:, 0].float().clamp(0.0, 1.0 - 1e-7)
    dow = raw_clock[:, 1].float().clamp(0.0, 6.0)
    return torch.stack((
        tod, dow / 6.0, torch.sin(2 * math.pi * tod),
        torch.cos(2 * math.pi * tod), torch.cos(2 * math.pi * dow / 7.0)
    ), dim=-1)


def urbanpg_inputs(flow, xmark):
    """Reconstruct original UrbanPG [B,12,N,3] input without synthesizing a clock."""
    b, length, nodes = flow.shape
    tod = xmark[:, :, 0:1].expand(b, length, nodes)
    dow = (xmark[:, :, 1:2] * 6.0).round().clamp(0, 6).expand(b, length, nodes)
    return torch.stack((flow, tod, dow), dim=-1)


def load_window_tensors(data_dir, seq_len, pred_len):
    data_dir = Path(data_dir)
    with (data_dir / f"data_in_{seq_len}_out_{pred_len}.pkl").open("rb") as f:
        data = pickle.load(f)["processed_data"]
    with (data_dir / f"index_in_{seq_len}_out_{pred_len}.pkl").open("rb") as f:
        indices = pickle.load(f)["train"]
    data = torch.as_tensor(np.asarray(data), dtype=torch.float32)
    if data.ndim != 3 or data.shape[-1] != 3:
        raise ValueError("Expected [time, nodes, 3]: flow, normalized TOD, weekday.")
    if not indices:
        raise ValueError("Empty target TRAIN split.")
    xlist, ylist, xmlist, ymlist = [], [], [], []
    for start, end, label_end in indices:
        if end - start != seq_len or label_end - end != pred_len:
            raise ValueError("Unexpected UrbanPG window length.")
        history, future = data[start:end], data[end:label_end]
        clock_x = history[:, 0, 1:3]
        clock_y = future[:, 0, 1:3]
        xlist.append(history[:, :, 0])
        # ReAugment expects label_len previous flow samples + prediction horizon.
        ylist.append(torch.cat((history[:, :, 0], future[:, :, 0]), dim=0))
        xmlist.append(clock_features(clock_x))
        ymlist.append(clock_features(torch.cat((clock_x, clock_y), dim=0)))
    return tuple(torch.stack(items) for items in (xlist, ylist, xmlist, ymlist))


class PromptGainFeedback:
    """Evaluate one virtual Prompt-only update on held-out TRAIN windows.

    This is an adaptation-specific reward, not part of official ReAugment.
    Only the target city's newly initialized private Prompt is updated.
    """
    def __init__(self, pretrained_path, device, support, query, channels=256,
                 learning_rate=1e-3, warmup_steps=8, batch_size=8, seed=2026):
        if not pretrained_path or not Path(pretrained_path).is_file():
            raise FileNotFoundError("Prompt-gain feedback needs --pretrained_weights_path.")
        torch.manual_seed(seed)
        self.device = device
        self.horizon = 12
        nodes = support[0].shape[-1]
        shared = PretrainUrbanPG(device, 3, channels, 12, 12).to(device)
        checkpoint = torch.load(pretrained_path, map_location=device, weights_only=True)
        shared.load_state_dict(checkpoint, strict=False)
        for p in shared.parameters():
            p.requires_grad_(False)
        self.model = UrbanPG(device, 3, channels, nodes, 12, 12, 0.1, shared).to(device)
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.rate = learning_rate
        # Spread feedback samples across the whole held-out time block; avoid
        # evaluating only near-duplicate adjacent sliding windows.
        qidx = torch.linspace(0, query[0].shape[0] - 1,
                              steps=min(batch_size, query[0].shape[0])).long()
        self.query = tuple(v[qidx].to(device) for v in query)
        optimizer = torch.optim.Adam(self.params, lr=learning_rate)
        torch.manual_seed(seed)
        count = support[0].shape[0]
        if count < 1:
            raise ValueError("Prompt feedback needs nonempty support.")
        for step in range(warmup_steps):
            ix = torch.randint(0, count, (min(batch_size, count),))
            x, y, xm = (support[0][ix].to(device), support[1][ix].to(device),
                        support[2][ix].to(device))
            optimizer.zero_grad()
            loss = self._loss(x, y, xm)
            loss.backward()
            optimizer.step()
        self.model.eval()
        # Query gradient stays valid: prompt parameters are restored after every
        # virtual score and never persistently updated during reward evaluation.
        self.query_grads = self._prompt_gradients(
            self.query[0], self.query[1], self.query[2])
        self.last_score_details = {}

    def _loss(self, x, y, x_mark):
        pred = self.model(urbanpg_inputs(x, x_mark), training=False).squeeze(-1)
        return (pred - y[:, -self.horizon:, :]).abs().mean()

    def _prompt_gradients(self, x, y, x_mark):
        loss = self._loss(x, y, x_mark)
        return torch.autograd.grad(loss, self.params, allow_unused=True)

    @staticmethod
    def _cosine_similarity(grads_a, grads_b):
        dot = norm_a = norm_b = None
        for ga, gb in zip(grads_a, grads_b):
            if ga is None or gb is None:
                continue
            a, b = ga.detach().float(), gb.detach().float()
            val = (a * b).sum()
            dot = val if dot is None else dot + val
            an = a.square().sum()
            bn = b.square().sum()
            norm_a = an if norm_a is None else norm_a + an
            norm_b = bn if norm_b is None else norm_b + bn
        if dot is None:
            return 0.0
        return float((dot / (norm_a.sqrt() * norm_b.sqrt() + 1e-8)).clamp(-1, 1).item())

    def score(self, x_hat, y_hat, x_mark, mode="virtual"):
        """Reward for a candidate minibatch; gradient reward is first-order proxy."""
        if mode == "grad":
            syn_grads = self._prompt_gradients(x_hat, y_hat, x_mark)
            cosine = self._cosine_similarity(syn_grads, self.query_grads)
            query_norm = sum(g.detach().float().square().sum().item() for g in self.query_grads if g is not None) ** .5
            syn_norm = sum(g.detach().float().square().sum().item() for g in syn_grads if g is not None) ** .5
            self.last_score_details = {"cosine": cosine, "query_grad_norm": query_norm, "syn_grad_norm": syn_norm}
            return cosine
        if mode != "virtual":
            raise ValueError("Unknown PromptGain score mode: " + str(mode))
        # Scaled, clipped relative query MAE gain from ONE synthetic SGD step.
        with torch.no_grad():
            baseline = self._loss(self.query[0], self.query[1], self.query[2]).item()
        backup = [p.detach().clone() for p in self.params]
        try:
            loss = self._loss(x_hat, y_hat, x_mark)
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
            with torch.no_grad():
                for p, grad in zip(self.params, grads):
                    if grad is not None:
                        p.add_(grad, alpha=-self.rate)
                after = self._loss(self.query[0], self.query[1],
                                   self.query[2]).item()
        finally:
            with torch.no_grad():
                for p, orig in zip(self.params, backup):
                    p.copy_(orig)
        raw = 10.0 * (baseline - after) / (baseline + 1e-8)
        self.last_score_details = {"query_loss_before": baseline, "query_loss_after": after, "unclipped_gain": raw, "clipped": bool(abs(raw) > 1)}
        return float(np.clip(raw, -1, 1))


class UrbanPGReAugment(ReAugmentPipeline):
    def __init__(self, config, preset, data_dir, holdout_fraction, gain_weight,
                 pretrained_path, gain_warmup_steps, gain_batch_size,
                 reward_mode="zoo", generation_temperature=1.0,
                 reward_log_path=None):
        super().__init__(config, preset)
        self.data_dir = data_dir
        self.holdout_fraction = holdout_fraction
        self.gain_weight = gain_weight
        self.pretrained_path = pretrained_path
        self.gain_warmup_steps = gain_warmup_steps
        self.gain_batch_size = gain_batch_size
        if reward_mode not in ("zoo", "virtual", "grad"):
            raise ValueError("reward_mode must be zoo, virtual or grad")
        if generation_temperature <= 0 or generation_temperature > 1:
            raise ValueError("generation_temperature must lie in (0, 1]")
        self.reward_mode = reward_mode
        self.generation_temperature = float(generation_temperature)
        self._generation_phase = False
        self.reward_log_path = Path(reward_log_path) if reward_log_path else None
        if self.reward_log_path:
            self.reward_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.reward_log_path.write_text("", encoding="utf-8")
        self.prompt_feedback = None
        self.reward_calls = 0
        self.feedback_query = None
        self.grpo_step = 0
        self._start_time = time.monotonic()
        self._metrics_dir = self.reward_log_path.parent if self.reward_log_path else Path(self.cfg.work_dir)
        self._metrics_dir.mkdir(parents=True, exist_ok=True)

    def _load_standard_splits(self):
        all_train = load_window_tensors(self.data_dir, self.cfg.seq_len, self.cfg.pred_len)
        total = all_train[0].shape[0]
        cut = int(total * (1 - self.holdout_fraction))
        # Adjacent sliding windows share labels: embargo at the support/query boundary.
        gap = self.cfg.seq_len + self.cfg.pred_len
        support_end = cut - gap
        if support_end < max(self.cfg.model_zoo_size * 4, self.cfg.zoo_batch_size * 2):
            raise ValueError("Not enough TRAIN windows for blocked support/query; reduce batch size.")
        if total - cut < 1:
            raise ValueError("Not enough TRAIN windows for independent feedback query.")
        self.fewshot_tensors = tuple(t[:support_end] for t in all_train)
        self.feedback_query = tuple(t[cut:] for t in all_train)
        self.fewshot_dataset = TensorDataset(*self.fewshot_tensors)
        self.train_dataset = self.fewshot_dataset
        self.val_dataset = TensorDataset(*self.feedback_query)
        print(f"[split] support={support_end}, embargo={gap}, query={total-cut}, "
              f"nodes={all_train[0].shape[-1]} (TRAIN only)")

    def _zoo_variance_reward(self, generated_sequence, original_sequence,
                             x_mark, y_mark, y_target):
        base = super()._zoo_variance_reward(
            generated_sequence, original_sequence, x_mark, y_mark, y_target)
        gain = 0.0
        if self.reward_mode != "zoo":
            if self.prompt_feedback is None:
                raise RuntimeError("Prompt feedback must be initialized for reward modes.")
            x_hat, y_hat, xm, _ = self._split_generated_pair(
                generated_sequence, x_mark, y_mark, y_target)
            gain = self.prompt_feedback.score(
                x_hat.detach(), y_hat.detach(), xm.detach(), mode=self.reward_mode)
        self.reward_calls += 1
        mixed = base + self.gain_weight * gain
        with torch.no_grad():
            record = {
                "call": self.reward_calls, "grpo_step": self.grpo_step,
                "mode": self.reward_mode, "gain_weight": self.gain_weight,
                "gain": float(gain), "zoo_mean": float(base.mean().item()),
                "zoo_std": float(base.std(unbiased=False).item()),
                "mixed_mean": float(mixed.mean().item()),
                "mixed_std": float(mixed.std(unbiased=False).item()),
                "mixed_min": float(mixed.min().item()),
                "mixed_max": float(mixed.max().item()),
                "feedback": self.prompt_feedback.last_score_details if self.prompt_feedback else {},
                "elapsed_s": round(time.monotonic() - self._start_time, 2)
            }
        if not np.isfinite([record["gain"], record["zoo_mean"], record["mixed_mean"], record["mixed_std"]]).all():
            raise FloatingPointError("Nonfinite reward: " + repr(record))
        if self.reward_log_path:
            with self.reward_log_path.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(record) + "\n")
        if self.reward_calls % 10 == 1:
            print("[reward] " + json.dumps(record), flush=True)
        return mixed

    def _decode_with_prior_sample(self, vmae, ctx, z):
        # E4 changes final generation only. GRPO policy/reward remain identical
        # to E3, ensuring E4 isolates sampling temperature.
        if self._generation_phase and self.generation_temperature != 1.0:
            z = ctx["mu"] + self.generation_temperature * (z - ctx["mu"])
        return super()._decode_with_prior_sample(vmae, ctx, z)

    def _generate_augmented_tensors(self, vmae):
        self._generation_phase = True
        try:
            return super()._generate_augmented_tensors(vmae)
        finally:
            self._generation_phase = False

    def _train_vmae(self):
        """Same upstream VMAE objective, but logs reconstruction and KL separately."""
        from torch.utils.data import DataLoader, TensorDataset
        from torch import optim
        import torch.nn.functional as F
        from model.iTransformer import Model as ITransformerModel

        self._set_seed(self._augment_seed())
        x, y, xm, ym, _ = self.anchor_tensors
        total_length = self._vmae_total_len()
        args = self._build_model_args(
            enc_in=x.shape[-1], lr=self.cfg.vmae_lr,
            batch_size=self.cfg.vmae_batch_size,
            seq_len=total_length, pred_len=total_length)
        vmae = ITransformerModel(args, cat_mode="E_cat",
                                 mask_rate=self.cfg.mask_rate).float().to(self.device)
        loader = DataLoader(TensorDataset(x, y, xm, ym),
                            batch_size=self.cfg.vmae_batch_size, shuffle=True,
                            num_workers=self.cfg.num_workers, drop_last=True)
        optimizer = optim.Adam(vmae.parameters(), lr=self.cfg.vmae_lr)
        vmae.train()
        path = self._metrics_dir / "vmae_updates.jsonl"
        step = 0
        with path.open("w", encoding="utf8") as stream:
            for epoch in range(1, self.cfg.vmae_epochs + 1):
                losses = []
                for bx, by, bxm, bym in loader:
                    step += 1
                    bx, by, bxm, bym = (v.to(self.device) for v in (bx, by, bxm, bym))
                    inp, mark = self._build_vmae_sequence(bx, by, bxm, bym)
                    decoder_inp = torch.zeros_like(inp)
                    optimizer.zero_grad()
                    recon, kl = vmae.reconstruction(inp, mark, decoder_inp, mark)
                    rec_loss = F.mse_loss(recon, inp)
                    kl_loss = kl.mean()
                    total = rec_loss + self.cfg.vmae_kl_beta * kl_loss
                    total.backward()
                    grad_norm = sum(p.grad.detach().float().square().sum().item()
                                    for p in vmae.parameters() if p.grad is not None) ** .5
                    if not np.isfinite([total.item(), rec_loss.item(), kl_loss.item(), grad_norm]).all():
                        raise FloatingPointError("Nonfinite VMAE loss or gradient")
                    optimizer.step()
                    row = {"epoch": epoch, "step": step, "batch_size": int(bx.shape[0]),
                           "reconstruction_mse": float(rec_loss.item()),
                           "kl_loss": float(kl_loss.item()),
                           "kl_beta": float(self.cfg.vmae_kl_beta),
                           "total_loss": float(total.item()),
                           "grad_norm": float(grad_norm),
                           "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device))
                               if self.device.type == "cuda" else None,
                           "elapsed_s": round(time.monotonic() - self._start_time, 2)}
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    losses.append(total.item())
                print(f"[vmae] epoch {epoch}/{self.cfg.vmae_epochs} "
                      f"loss={np.mean(losses):.6f} steps={len(losses)}", flush=True)
        if self.cfg.save_checkpoints:
            torch.save(vmae.state_dict(), os.path.join(self.output_dir, "vmae_stage_b.pth"))
        return vmae

    def _grpo_finetune_prior(self, vmae):
        # Preserve the vendored objective and optimizer; record the GRPO group statistics.
        from torch.utils.data import DataLoader, TensorDataset
        from torch import optim
        self._set_seed(self._augment_seed())
        for p in vmae.parameters():
            p.requires_grad_(False)
        for p in vmae.prior_vae_encoder.parameters():
            p.requires_grad_(True)
        params = [p for p in vmae.parameters() if p.requires_grad]
        prior_before = [p.detach().float().cpu().clone() for p in params]
        optimizer = optim.Adam(params, lr=self.cfg.grpo_lr)
        xa, ya, xma, yma, _ = self.anchor_tensors
        loader = DataLoader(TensorDataset(xa, ya, xma, yma),
                            batch_size=self.cfg.vmae_batch_size, shuffle=True,
                            num_workers=self.cfg.num_workers, drop_last=True)
        path = self._metrics_dir / "grpo_updates.jsonl"
        vmae.train()
        with path.open("w", encoding="utf8") as stream:
            for epoch in range(1, self.cfg.grpo_epochs + 1):
                losses = []
                for bx, by, bxm, bym in loader:
                    self.grpo_step += 1
                    bx, by, bxm, bym = (v.to(self.device) for v in (bx, by, bxm, bym))
                    vi, vm = self._build_vmae_sequence(bx, by, bxm, bym)
                    ctx = self._prepare_masked_context(vmae, vi, vm)
                    mu, log_var = ctx["mu"], ctx["log_var"]
                    std = torch.exp(.5 * log_var)
                    rewards, log_probs = [], []
                    for _ in range(self.cfg.grpo_group_size):
                        z = (mu + std * torch.randn_like(std)).detach()
                        seq = self._decode_with_prior_sample(vmae, ctx, z)
                        rewards.append(self._zoo_variance_reward(seq.detach(), vi, bxm, bym, by))
                        log_probs.append(self._gaussian_log_prob(z, mu, log_var))
                    rewards = torch.stack(rewards)
                    log_probs = torch.stack(log_probs)
                    reward_group_std = rewards.std(dim=0, unbiased=False)
                    adv = (rewards - rewards.mean(dim=0, keepdim=True)) / (reward_group_std + 1e-6)
                    loss = -(adv.detach() * log_probs).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    grad_norm = sum(p.grad.detach().float().square().sum().item() for p in params if p.grad is not None) ** .5
                    if not np.isfinite([loss.item(), grad_norm]).all():
                        raise FloatingPointError("Nonfinite GRPO loss or gradient")
                    optimizer.step()
                    losses.append(float(loss.item()))
                    row = {"epoch": epoch, "step": self.grpo_step,
                           "mode": self.reward_mode, "group_size": self.cfg.grpo_group_size,
                           "policy_loss": float(loss.item()), "reward_mean": float(rewards.mean().item()),
                           "reward_std": float(rewards.std(unbiased=False).item()),
                           "reward_group_std_mean": float(reward_group_std.mean().item()),
                           "reward_group_std_lt_1e5": float((reward_group_std < 1e-5).float().mean().item()),
                           "advantage_std": float(adv.std(unbiased=False).item()),
                           "advantage_abs_mean": float(adv.abs().mean().item()),
                           "log_prob_mean": float(log_probs.mean().item()),
                           "prior_grad_norm": grad_norm,
                           "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)) if self.device.type == "cuda" else None,
                           "elapsed_s": round(time.monotonic() - self._start_time, 2)}
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    if self.grpo_step % 10 == 1:
                        print("[grpo-step] " + json.dumps(row), flush=True)
                print(f"[grpo] epoch {epoch}/{self.cfg.grpo_epochs} policy_loss={np.mean(losses):.6f}", flush=True)
        prior_delta = sum((p.detach().float().cpu() - old).square().sum().item()
                          for p, old in zip(params, prior_before)) ** .5
        prior_base = sum(old.square().sum().item() for old in prior_before) ** .5
        prior_summary = {"steps": self.grpo_step, "mode": self.reward_mode,
                         "prior_parameter_delta_l2": prior_delta,
                         "prior_initial_norm_l2": prior_base,
                         "relative_delta": prior_delta / (prior_base + 1e-12),
                         "elapsed_s": round(time.monotonic()-self._start_time, 2)}
        (self._metrics_dir / "grpo_summary.json").write_text(
            json.dumps(prior_summary, indent=2), encoding="utf8")
        print("[grpo-summary] " + json.dumps(prior_summary), flush=True)
        if self.cfg.save_checkpoints:
            torch.save(vmae.state_dict(), os.path.join(self.output_dir, "vmae_stage_c_grpo.pth"))
        return vmae

    def generate(self, save_to):
        self._load_standard_splits()
        self._build_model_zoo()
        self._identify_anchor_points()
        with torch.no_grad():
            anchor_scores = self.anchor_tensors[-1].detach().float().cpu()
            anchor_diag = {"count": int(anchor_scores.numel()),
                           "variance_mean": anchor_scores.mean().item(),
                           "variance_std": anchor_scores.std(unbiased=False).item(),
                           "variance_min": anchor_scores.min().item(),
                           "variance_p50": torch.quantile(anchor_scores, .5).item(),
                           "variance_p90": torch.quantile(anchor_scores, .9).item(),
                           "variance_max": anchor_scores.max().item()}
        (self._metrics_dir / "anchor_diagnostics.json").write_text(
            json.dumps(anchor_diag, indent=2), encoding="utf8")
        print("[anchor-diagnostics] " + json.dumps(anchor_diag), flush=True)
        vmae_start = time.monotonic()
        vmae = self._train_vmae()
        print(f"[timing] vmae_train_seconds={time.monotonic()-vmae_start:.3f}", flush=True)
        if self.reward_mode != "zoo" and self.gain_weight > 0:
            self.prompt_feedback = PromptGainFeedback(
                pretrained_path=self.pretrained_path, device=self.device,
                support=self.fewshot_tensors, query=self.feedback_query,
                warmup_steps=self.gain_warmup_steps,
                batch_size=self.gain_batch_size, seed=self.cfg.seed)
        vmae = self._grpo_finetune_prior(vmae)
        generated_x, generated_y, generated_xmark, _ = self._generate_augmented_tensors(vmae)
        # The official ReAugment generator outputs [B,L,N] flow. UrbanPG needs
        # [B,L,N,3]: restore known clock covariates from the sampled anchors.
        x_full = urbanpg_inputs(generated_x, generated_xmark)
        y_future = generated_y[:, -self.cfg.pred_len:, :].unsqueeze(-1)
        if not torch.isfinite(x_full).all() or not torch.isfinite(y_future).all():
            raise ValueError("Generator produced NaN/Inf. Refusing to save synthetic labels.")
        payload = {
            "x": x_full.contiguous().cpu(),
            "y": y_future.contiguous().cpu(),
            "meta": {
                "source": "ICML2026 ReAugment adapted for UrbanPG",
                "train_only": True,
                "query_embargo_windows": self.cfg.seq_len + self.cfg.pred_len,
                "num_synthetic": int(x_full.shape[0]),
                "num_support": int(self.fewshot_tensors[0].shape[0]),
                "num_feedback_query": int(self.feedback_query[0].shape[0]),
                "prompt_gain_weight": self.gain_weight,
                "reward_mode": self.reward_mode,
                "generation_temperature": self.generation_temperature,
                "seed": self.cfg.seed,
                "data_dir": str(self.data_dir),
            },
        }
        save_to = Path(save_to)
        save_to.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, save_to)
        (save_to.with_suffix(".json")).write_text(
            json.dumps(payload["meta"], ensure_ascii=False, indent=2), encoding="utf-8")
        with torch.no_grad():
            boundary = (y_future[:, 0, :, 0] - x_full[:, -1, :, 0]).abs()
            diag = {"history_mean": x_full[..., 0].mean().item(),
                    "history_std": x_full[..., 0].std(unbiased=False).item(),
                    "history_min": x_full[..., 0].min().item(),
                    "history_max": x_full[..., 0].max().item(),
                    "future_mean": y_future.mean().item(),
                    "future_std": y_future.std(unbiased=False).item(),
                    "future_min": y_future.min().item(),
                    "future_max": y_future.max().item(),
                    "boundary_jump_mean": boundary.mean().item(),
                    "boundary_jump_p99": torch.quantile(boundary.flatten(), .99).item(),
                    "sample_count": int(x_full.shape[0]),
                    "temperature": self.generation_temperature}
        (save_to.parent / "generation_diagnostics.json").write_text(
            json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf8")
        print("[generated-quality] " + json.dumps(diag), flush=True)
        print(f"[saved] {save_to}: x={tuple(x_full.shape)} y={tuple(y_future.shape)}")
        return payload


def parse_args():
    p = argparse.ArgumentParser("ReAugment + PromptGain for UrbanPG target-city fine-tuning")
    p.add_argument("--data", required=True, help="UrbanPG target city dataset directory")
    p.add_argument("--out", required=True, help="Save generated augmented_urbanpg.pt")
    p.add_argument("--pretrained_weights_path", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--input_len", type=int, default=12)
    p.add_argument("--output_len", type=int, default=12)
    p.add_argument("--work_dir", default="./reaugment_runs/urbanpg")
    p.add_argument("--model_zoo_size", type=int, default=3)
    p.add_argument("--zoo_epochs", type=int, default=5)
    p.add_argument("--zoo_batch_size", type=int, default=16)
    p.add_argument("--vmae_epochs", type=int, default=10)
    p.add_argument("--vmae_batch_size", type=int, default=16)
    p.add_argument("--grpo_epochs", type=int, default=5)
    p.add_argument("--grpo_group_size", type=int, default=4)
    p.add_argument("--augmentation_multiplier", type=float, default=2.0)
    p.add_argument("--holdout_fraction", type=float, default=0.2)
    p.add_argument("--gain_weight", type=float, default=0.2,
                   help="Weight of virtual/grad prompt feedback relative to ReAugment zoo reward.")
    p.add_argument("--reward_mode", choices=("zoo", "virtual", "grad"), default="zoo",
                   help="zoo=original, virtual=one-step PromptGain, grad=gradient agreement.")
    p.add_argument("--generation_temperature", type=float, default=1.0,
                   help="Scale latent sampling noise during final synthetic generation only.")
    p.add_argument("--reward_log_path", default=None,
                   help="Optional JSONL reward diagnostics; GRPO loss remains in stdout.")
    p.add_argument("--gain_warmup_steps", type=int, default=8)
    p.add_argument("--gain_batch_size", type=int, default=8)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not 0 < args.holdout_fraction < 0.5:
        raise ValueError("--holdout_fraction must be between 0 and 0.5")
    if args.reward_mode != "zoo" and args.gain_weight <= 0:
        raise ValueError("Prompt rewards require positive --gain_weight")
    if args.input_len != 12 or args.output_len != 12:
        raise ValueError("Current UrbanPG bridge supports the official 12-to-12 setup.")
    cfg = ReAugmentConfig(
        seed=args.seed, device=args.device, work_dir=args.work_dir,
        num_workers=args.num_workers, seq_len=args.input_len,
        label_len=args.input_len, pred_len=args.output_len,
        d_model=args.d_model, d_ff=args.d_model, n_heads=args.n_heads,
        e_layers=2, zoo_lr=5e-4, zoo_batch_size=args.zoo_batch_size,
        zoo_epochs=args.zoo_epochs, model_zoo_size=args.model_zoo_size,
        vmae_lr=5e-4, vmae_batch_size=args.vmae_batch_size,
        vmae_epochs=args.vmae_epochs, grpo_lr=1e-3,
        grpo_epochs=args.grpo_epochs, grpo_group_size=args.grpo_group_size,
        augmentation_multiplier=args.augmentation_multiplier,
        augment_target=True, save_checkpoints=True)
    preset = DatasetPreset("UrbanPG", "custom", str(args.data), "", "t")
    runner = UrbanPGReAugment(
        cfg, preset, args.data, args.holdout_fraction, args.gain_weight,
        args.pretrained_weights_path, args.gain_warmup_steps, args.gain_batch_size,
        reward_mode=args.reward_mode,
        generation_temperature=args.generation_temperature,
        reward_log_path=args.reward_log_path)
    runner.generate(args.out)
