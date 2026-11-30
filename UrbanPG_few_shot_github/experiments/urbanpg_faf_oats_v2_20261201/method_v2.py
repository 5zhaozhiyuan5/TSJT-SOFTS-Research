"""Shared primitives for FAF-AdaRho and OATS-TSIS UrbanPG experiments.

The official UrbanPG forecasting network and its prompt-only few-shot protocol are
kept unchanged. All sample selection/attribution operates on target TRAIN windows;
OATS uses a fixed 32-window validation reference set, disjoint from checkpoint
selection validation windows and from train/test.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap


PROMPT_PREFIXES = ("t_emb.",)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def json_safe(value):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def prompt_parameters(model):
    return [(n, p) for n, p in model.named_parameters()
            if p.requires_grad and (n in ("node_emb", "shared_embed") or n.startswith(PROMPT_PREFIXES))]


def freeze_backbone_train_prompts(model):
    for name, param in model.named_parameters():
        param.requires_grad_(name in ("node_emb", "shared_embed") or name.startswith(PROMPT_PREFIXES))
    expected = {"node_emb", "shared_embed", "t_emb.time_day1", "t_emb.time_week1"}
    actual = {n for n, p in model.named_parameters() if p.requires_grad}
    if actual != expected:
        raise RuntimeError(f"UrbanPG prompt-only trainable set changed: {sorted(actual)}")


def build_urbanpg(args, device):
    # Reuse the exact official source-pretrained backbone and fine-tuning wrapper.
    from model_pre import UrbanPG as PretrainUrbanPG
    from model_fine import UrbanPG as FineTuneUrbanPG

    pretrained = PretrainUrbanPG(
        device, args.input_dim, args.channels, args.input_len, args.output_len
    ).to(device)
    state = torch.load(args.pretrained_weights_path, map_location=device, weights_only=True)
    missing, unexpected = pretrained.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected source checkpoint keys: {unexpected[:8]}")
    for p in pretrained.parameters():
        p.requires_grad_(False)

    model = FineTuneUrbanPG(
        device, args.input_dim, args.channels, args.num_nodes,
        args.input_len, args.output_len, args.dropout, pretrained
    ).to(device)
    freeze_backbone_train_prompts(model)
    return model


def load_target_datasets(args):
    import util

    if args.data == "CAD5_few_shot":
        data_path, args.num_nodes = "./data/CAD5_few_shot", 211
    elif args.data == "CAD3_few_shot":
        data_path, args.num_nodes = "./data/CAD3_few_shot", 480
    else:
        raise ValueError("Use CAD5_few_shot or CAD3_few_shot.")
    args.input_len = args.output_len = 12
    # The original loader defines the official window splits and target scaler.
    tr, va, te, scaler = util.load_data_with_dataloader(
        data_path, args.batch_size, args.input_len, args.output_len,
        args.batch_size, args.batch_size
    )
    return tr.dataset, va.dataset, te.dataset, scaler


def make_validation_reference_split(valid_dataset, n_reference, seed):
    if len(valid_dataset) <= n_reference + 1:
        raise ValueError("Validation split is too small for the OATS reference holdout.")
    rng = np.random.default_rng(seed + 991)
    ref_ids = np.sort(rng.choice(len(valid_dataset), n_reference, replace=False))
    keep = np.ones(len(valid_dataset), dtype=bool)
    keep[ref_ids] = False
    val_ids = np.flatnonzero(keep)
    return ref_ids.tolist(), val_ids.tolist()


def batch_from_dataset(dataset, indices, device):
    xs, ys = zip(*(dataset[int(i)] for i in indices))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def all_batch(dataset, indices, device, batch_size=128):
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        yield batch_from_dataset(dataset, ids, device)


def physical_flow(x, y, scaler):
    """Return physical-unit joint [history(12), future(12)] flow."""
    hist = scaler.inverse_transform(x[..., 0])
    fut = scaler.inverse_transform(y[..., 0])
    return torch.cat([hist, fut], dim=1)


def per_sample_mae(pred, y, scaler):
    """Masked physical-unit MAE, one value per window."""
    pred_phys = scaler.inverse_transform(pred.squeeze(-1))
    y_phys = scaler.inverse_transform(y.squeeze(-1))
    mask = (~torch.isclose(y_phys, torch.zeros_like(y_phys), atol=5e-5, rtol=0.)).float()
    err = (pred_phys - y_phys).abs()
    return (err * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1.)


@torch.no_grad()
def eval_sample_losses(model, x, y, scaler):
    was_training = model.training
    model.eval()
    pred = model(x, training=False)
    losses = per_sample_mae(pred, y, scaler)
    model.train(was_training)
    return losses.detach()


def train_step(model, optimizer, x, y, scaler, clip=5.0, sample_weights=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    pred = model(x, training=True)
    losses = per_sample_mae(pred, y, scaler)
    if sample_weights is None:
        loss = losses.mean()
    else:
        w = sample_weights.to(losses.device).float().reshape(-1)
        loss = (losses * w).sum() / w.sum().clamp_min(1e-8)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite UrbanPG prompt loss")
    loss.backward()
    params = [p for _, p in prompt_parameters(model)]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, clip)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError("Non-finite prompt gradient norm")
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "sample_mae_mean": float(losses.detach().mean()),
        "sample_mae_std": float(losses.detach().std(unbiased=False)),
        "grad_norm": float(grad_norm),
        "clip_fraction": float((grad_norm > clip).float()),
    }


@torch.no_grad()
def evaluate_model(model, dataset, indices, scaler, device, batch_size=128):
    model.eval()
    sum_abs = 0.0
    sum_sq = 0.0
    count = 0
    horizon_abs = torch.zeros(12, dtype=torch.float64)
    horizon_count = torch.zeros(12, dtype=torch.float64)
    for x, y in all_batch(dataset, indices, device, batch_size):
        pred = model(x, training=False)
        pred = scaler.inverse_transform(pred.squeeze(-1))
        truth = scaler.inverse_transform(y.squeeze(-1))
        mask = ~torch.isclose(truth, torch.zeros_like(truth), atol=5e-5, rtol=0.)
        err = (pred - truth).abs()
        sum_abs += float((err * mask).sum())
        sum_sq += float(((pred - truth).square() * mask).sum())
        count += int(mask.sum())
        horizon_abs += (err * mask).sum(dim=(0, 2)).detach().cpu().double()
        horizon_count += mask.sum(dim=(0, 2)).detach().cpu().double()
    mae = sum_abs / max(count, 1)
    rmse = math.sqrt(sum_sq / max(count, 1))
    per_h = (horizon_abs / horizon_count.clamp_min(1)).tolist()
    return {
        "mae": float(mae), "rmse": float(rmse),
        "horizon_mae": [float(v) for v in per_h],
        "short_mae": float(np.mean(per_h[:3])),
        "medium_mae": float(np.mean(per_h[3:6])),
        "long_mae": float(np.mean(per_h[6:])),
        "valid_count": int(count),
    }


def make_optimizer(model, lr, weight_decay):
    from ranger21 import Ranger
    params = [p for _, p in prompt_parameters(model)]
    if not params:
        raise RuntimeError("No trainable UrbanPG prompt parameters found.")
    return Ranger(params, lr=lr, weight_decay=weight_decay)


def augment_traffic_joint(x, y, scaler, seed=None):
    """FAF traffic adaptation: amplitude, smoothing and jitter on joint 24-step flow.

    Time-of-day/day-of-week channels are never modified. Historical and future
    flow receive exactly the same transform so the supervision boundary is kept.
    """
    if seed is not None:
        gen = torch.Generator(device=x.device)
        gen.manual_seed(int(seed))
    else:
        gen = None
    flow = physical_flow(x, y, scaler).clone()
    b = flow.shape[0]
    ops = {"amplitude": 0, "smooth": 0, "jitter": 0}
    for i in range(b):
        if torch.rand((), device=x.device, generator=gen).item() < 0.5:
            scale = 0.95 + 0.10 * torch.rand((), device=x.device, generator=gen)
            flow[i] = flow[i] * scale
            ops["amplitude"] += 1
        if torch.rand((), device=x.device, generator=gen).item() < 0.25:
            # Smooth along time independently for each sensor.
            z = flow[i].transpose(0, 1).unsqueeze(0)
            z = F.avg_pool1d(z, kernel_size=3, stride=1, padding=1, count_include_pad=False)
            flow[i] = z.squeeze(0).transpose(0, 1)
            ops["smooth"] += 1
        if torch.rand((), device=x.device, generator=gen).item() < 0.5:
            sigma = flow[i].std().clamp_min(1e-4) * 0.01
            flow[i] = flow[i] + torch.randn(flow[i].shape, device=x.device,
                                             dtype=flow.dtype, generator=gen) * sigma
            ops["jitter"] += 1
    flow.clamp_(min=0.0)
    normalized = scaler.transform(flow)
    x_aug = x.clone()
    y_aug = y.clone()
    x_aug[..., 0] = normalized[:, :12]
    y_aug[..., 0] = normalized[:, 12:].unsqueeze(-1)
    info = {
        "augment_amplitude_count": ops["amplitude"],
        "augment_smoothing_count": ops["smooth"],
        "augment_jitter_count": ops["jitter"],
        "augment_history_delta": float((x_aug[..., 0] - x[..., 0]).abs().mean()),
        "augment_future_delta": float((y_aug[..., 0] - y[..., 0]).abs().mean()),
        "augment_boundary_delta": float(
            ((y_aug[:, 0, :, 0] - x_aug[:, -1, :, 0]).abs()
             - (y[:, 0, :, 0] - x[:, -1, :, 0]).abs()).mean()
        ),
    }
    return x_aug, y_aug, info


def _prompt_grad_vmap(model, x, y, scaler):
    """Exact per-window gradients over the small trainable prompt set.

    Falls back to a per-window autograd loop if an operator in the UrbanPG
    implementation is unsupported by torch.func/vmap.
    """
    was_training = model.training
    model.eval()
    named = prompt_parameters(model)
    names = [n for n, _ in named]
    theta = tuple(p.detach() for _, p in named)
    static = {n: p.detach() for n, p in model.named_parameters() if n not in names}
    buffers = {n: b.detach() for n, b in model.named_buffers()}

    def one_loss(theta_tuple, xi, yi):
        state = dict(static)
        state.update({n: p for n, p in zip(names, theta_tuple)})
        pred = functional_call(
            model, (state, buffers), (xi.unsqueeze(0),), {"training": False}
        )
        return per_sample_mae(pred, yi.unsqueeze(0), scaler)[0]

    try:
        grad_fn = grad(one_loss)
        grad_batch = vmap(grad_fn, in_dims=(None, 0, 0))(theta, x, y)
        result = tuple(g.detach() for g in grad_batch)
        model.train(was_training)
        return names, result, "vmap"
    except Exception as exc:
        grads_by_param = [[] for _ in named]
        for i in range(x.shape[0]):
            model.zero_grad(set_to_none=True)
            pred = model(x[i:i+1], training=False)
            loss = per_sample_mae(pred, y[i:i+1], scaler).mean()
            grads = torch.autograd.grad(
                loss, [p for _, p in named], allow_unused=True, retain_graph=False
            )
            for j, g in enumerate(grads):
                grads_by_param[j].append(torch.zeros_like(named[j][1]) if g is None else g.detach())
        result = tuple(torch.stack(v, dim=0) for v in grads_by_param)
        model.train(was_training)
        return names, result, "loop:" + type(exc).__name__


def compute_tsis(model, x, y, ref_x, ref_y, scaler, snr_threshold_db=3.0):
    """OATS TSIS on UrbanPG's trainable prompt parameters only."""
    names, ref_grads_batch, impl_ref = _prompt_grad_vmap(model, ref_x, ref_y, scaler)
    ref_grads = tuple(g.mean(dim=0) for g in ref_grads_batch)
    names2, sample_grads, impl_sample = _prompt_grad_vmap(model, x, y, scaler)
    if names != names2:
        raise RuntimeError("TSIS parameter order mismatch")
    scores = torch.zeros(x.shape[0], device=x.device)
    grad_norm = torch.zeros_like(scores)
    for gs, gr in zip(sample_grads, ref_grads):
        scores += (gs.reshape(x.shape[0], -1) * gr.reshape(1, -1)).sum(dim=1)
        grad_norm += gs.reshape(x.shape[0], -1).square().sum(dim=1)
    grad_norm = grad_norm.sqrt()
    snr = traffic_snr_db(x, y, scaler)
    valid = snr >= float(snr_threshold_db)
    filtered = scores.clone()
    filtered[~valid] = -torch.inf
    return filtered.detach(), {
        "raw_tsis": scores.detach(),
        "snr_db": snr.detach(),
        "snr_valid": valid.detach(),
        "sample_grad_norm": grad_norm.detach(),
        "gradient_impl_ref": impl_ref,
        "gradient_impl_sample": impl_sample,
        "reference_grad_norm": float(sum(g.square().sum() for g in ref_grads).sqrt()),
        "sample_gradients": sample_grads,
    }


def traffic_snr_db(x, y, scaler):
    flow = physical_flow(x, y, scaler)
    # Traffic-specific SNR proxy: 3-point local trend is signal; high-frequency
    # residual is noise. This is explicitly an adaptation because OATS leaves
    # the domain-specific SNR estimator to the application.
    z = flow.transpose(1, 2).reshape(-1, 1, flow.shape[1])
    smooth = F.avg_pool1d(z, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    residual = z - smooth
    signal_power = smooth.square().mean(dim=(1, 2))
    noise_power = residual.square().mean(dim=(1, 2)).clamp_min(1e-8)
    snr = 10.0 * torch.log10((signal_power + 1e-8) / noise_power)
    return snr.reshape(x.shape[0], -1).mean(dim=1)


def traffic_cluster_features(dataset, scaler):
    rows = []
    for i in range(len(dataset)):
        x, _ = dataset[i]
        flow = scaler.inverse_transform(torch.as_tensor(x).float()[..., 0])
        # Features use history only; no future labels are used for partitioning.
        mean = flow.mean()
        std = flow.std(unbiased=False)
        diff = flow[1:] - flow[:-1]
        slope = torch.linspace(-1, 1, flow.shape[0]).view(-1, 1)
        trend = ((flow - flow.mean(dim=0, keepdim=True)) * slope).mean()
        fft = torch.fft.rfft(flow, dim=0).abs().square()
        low = fft[1:3].mean()
        high = fft[3:].mean() if fft.shape[0] > 3 else fft[-1].mean()
        rows.append([float(mean), float(std), float(diff.square().mean().sqrt()),
                     float(trend), float(low), float(high)])
    feats = np.asarray(rows, dtype=np.float64)
    mu, sd = feats.mean(0), feats.std(0)
    return ((feats - mu) / np.maximum(sd, 1e-6)).astype(np.float32)


def kmeans_labels(features, n_clusters=4, seed=6666, iterations=40):
    """Small deterministic NumPy K-means; no sklearn dependency."""
    x = np.asarray(features, dtype=np.float64)
    k = min(int(n_clusters), len(x))
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iterations):
        d2 = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = d2.argmin(1)
        new = centers.copy()
        for j in range(k):
            members = x[labels == j]
            if len(members):
                new[j] = members.mean(0)
            else:
                new[j] = x[rng.integers(len(x))]
        if np.allclose(new, centers):
            break
        centers = new
    return labels.astype(np.int64), centers.astype(np.float32)


class ExploreExploitCache:
    def __init__(self, labels, beta=0.01):
        self.labels = np.asarray(labels, dtype=np.int64)
        self.num_clusters = int(self.labels.max()) + 1
        self.sizes = np.bincount(self.labels, minlength=self.num_clusters).astype(np.float64)
        self.phi = self.sizes / max(self.sizes.sum(), 1.0)
        self.beta = float(beta)
        self.updates = np.zeros(self.num_clusters, dtype=np.int64)

    def update(self, indices, scores):
        ids = np.asarray(indices, dtype=np.int64)
        val = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)
        for c in range(self.num_clusters):
            mask = (self.labels[ids] == c) & np.isfinite(val)
            if mask.any():
                mean_score = float(val[mask].mean())
                self.phi[c] = (1.0 - self.beta) * self.phi[c] + self.beta * mean_score
                self.updates[c] += 1

    def choose_cluster(self, rng):
        weights = self.sizes * np.maximum(self.phi, 0.0)
        if not np.isfinite(weights).all() or weights.sum() <= 1e-12:
            weights = self.sizes.copy()
        probs = weights / weights.sum()
        return int(rng.choice(self.num_clusters, p=probs)), probs

    def sample(self, count, rng):
        c, probs = self.choose_cluster(rng)
        pool = np.flatnonzero(self.labels == c)
        return rng.choice(pool, size=count, replace=len(pool) < count), c, probs


class TrafficPCA:
    """Low-rank spatial representation fitted strictly on target TRAIN windows."""
    def __init__(self, node_mean, node_std, components, latent_mean, latent_std, explained):
        self.node_mean = node_mean
        self.node_std = node_std
        self.components = components
        self.latent_mean = latent_mean
        self.latent_std = latent_std
        self.explained = explained

    @classmethod
    def fit(cls, train_dataset, scaler, max_rank=32, variance_target=0.95):
        chunks = []
        for i in range(len(train_dataset)):
            x, y = train_dataset[i]
            flow = physical_flow(torch.as_tensor(x).float().unsqueeze(0),
                                 torch.as_tensor(y).float().unsqueeze(0), scaler)[0]
            chunks.append(flow)
        all_flow = torch.cat(chunks, dim=0).double()  # [windows*24, nodes]
        node_mean = all_flow.mean(0)
        node_std = all_flow.std(0, unbiased=False).clamp_min(1e-4)
        z = (all_flow - node_mean) / node_std
        cov = z.T @ z / max(z.shape[0] - 1, 1)
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals, evecs = evals[order], evecs[:, order]
        cumulative = torch.cumsum(evals.clamp_min(0), dim=0) / evals.clamp_min(0).sum().clamp_min(1e-12)
        rank95 = int(torch.searchsorted(cumulative, torch.tensor(variance_target, dtype=cumulative.dtype)).item()) + 1
        rank = max(8, min(int(max_rank), rank95, evecs.shape[1]))
        components = evecs[:, :rank].T.contiguous()
        latent = (z @ components.T)
        latent_mean = latent.mean(0)
        latent_std = latent.std(0, unbiased=False).clamp_min(1e-4)
        explained = float(evals[:rank].sum() / evals.clamp_min(0).sum().clamp_min(1e-12))
        return cls(node_mean.float(), node_std.float(), components.float(),
                   latent_mean.float(), latent_std.float(), explained)

    def encode(self, flow):
        z = (flow - self.node_mean.to(flow.device)) / self.node_std.to(flow.device)
        latent = z @ self.components.to(flow.device).T
        return (latent - self.latent_mean.to(flow.device)) / self.latent_std.to(flow.device)

    def decode(self, latent):
        raw = latent * self.latent_std.to(latent.device) + self.latent_mean.to(latent.device)
        z = raw @ self.components.to(latent.device)
        return z * self.node_std.to(latent.device) + self.node_mean.to(latent.device)

    def state_dict(self):
        return {
            "node_mean": self.node_mean.cpu(), "node_std": self.node_std.cpu(),
            "components": self.components.cpu(), "latent_mean": self.latent_mean.cpu(),
            "latent_std": self.latent_std.cpu(), "explained": self.explained,
        }

    @classmethod
    def from_state_dict(cls, state):
        return cls(state["node_mean"], state["node_std"], state["components"],
                   state["latent_mean"], state["latent_std"], float(state["explained"]))


def sinusoidal_timestep(t, dim, device):
    half = dim // 2
    scale = torch.exp(-math.log(10000) * torch.arange(half, device=device).float() / max(half - 1, 1))
    phase = t.float().unsqueeze(1) * scale.unsqueeze(0)
    emb = torch.cat([torch.sin(phase), torch.cos(phase)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock1D(nn.Module):
    def __init__(self, channels, time_dim):
        super().__init__()
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.time = nn.Linear(time_dim, channels)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(t_emb)).unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h * 0.5


class GuidedTrafficUNet(nn.Module):
    """Compact conditional 1-D U-Net with OATS prototype attention."""
    def __init__(self, latent_dim, n_classes=4, hidden=64, n_prototypes=16):
        super().__init__()
        self.hidden = hidden
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.time_mlp = nn.Sequential(nn.Linear(hidden, hidden * 4), nn.SiLU(),
                                       nn.Linear(hidden * 4, hidden * 4))
        self.prototype_bank = nn.Parameter(torch.randn(n_prototypes, hidden) * 0.02)
        self.condition_encoder = nn.Sequential(
            nn.Conv1d(latent_dim, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.SiLU()
        )
        self.proto_query = nn.Linear(hidden, hidden)
        self.proto_key = nn.Linear(hidden, hidden)
        self.proto_value = nn.Linear(hidden, hidden)
        self.class_embedding = nn.Embedding(n_classes + 1, hidden)
        self.input = nn.Conv1d(latent_dim, hidden, 3, padding=1)
        self.down1 = ResBlock1D(hidden, hidden * 4)
        self.ds1 = nn.Conv1d(hidden, hidden * 2, 4, stride=2, padding=1)
        self.down2 = ResBlock1D(hidden * 2, hidden * 4)
        self.ds2 = nn.Conv1d(hidden * 2, hidden * 4, 4, stride=2, padding=1)
        self.mid1 = ResBlock1D(hidden * 4, hidden * 4)
        self.q = nn.Linear(hidden * 4, hidden * 4)
        self.k = nn.Linear(hidden, hidden * 4)
        self.v = nn.Linear(hidden, hidden * 4)
        self.class_fuse = nn.Linear(hidden * 5, hidden * 4)
        self.mid2 = ResBlock1D(hidden * 4, hidden * 4)
        self.us2 = nn.ConvTranspose1d(hidden * 4, hidden * 2, 4, stride=2, padding=1)
        self.up2 = ResBlock1D(hidden * 2, hidden * 4)
        self.us1 = nn.ConvTranspose1d(hidden * 2, hidden, 4, stride=2, padding=1)
        self.up1 = ResBlock1D(hidden, hidden * 4)
        self.out_norm = nn.GroupNorm(8, hidden)
        self.out = nn.Conv1d(hidden, latent_dim, 3, padding=1)

    def condition(self, prompt, labels, drop_mask=None):
        feat = self.condition_encoder(prompt.transpose(1, 2)).mean(-1)
        query = self.proto_query(feat)
        proto = self.prototype_bank.unsqueeze(0).expand(prompt.shape[0], -1, -1)
        weights = torch.softmax((query.unsqueeze(1) * proto).sum(-1) / math.sqrt(self.hidden), dim=-1)
        if drop_mask is not None and drop_mask.any():
            weights = torch.where(drop_mask[:, None], torch.full_like(weights, 1.0 / weights.shape[-1]), weights)
            labels = torch.where(drop_mask, torch.full_like(labels, self.n_classes), labels)
        cls = self.class_embedding(labels)
        return weights, proto, cls

    def forward(self, noisy, timestep, prompt, labels, cond_drop_prob=0.0):
        device = noisy.device
        t_emb = self.time_mlp(sinusoidal_timestep(timestep, self.hidden, device))
        drop_mask = None
        if self.training and cond_drop_prob > 0:
            drop_mask = torch.rand(noisy.shape[0], device=device) < cond_drop_prob
        weights, proto, cls = self.condition(prompt, labels, drop_mask)

        h0 = self.input(noisy.transpose(1, 2))
        s1 = self.down1(h0, t_emb)
        h = self.ds1(s1)
        s2 = self.down2(h, t_emb)
        h = self.ds2(s2)
        h = self.mid1(h, t_emb)

        q = self.q(h.transpose(1, 2))
        k = self.k(proto)
        v = self.v(proto)
        logits = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1])
        # OATS prototype weights are added as a prior to the attention logits.
        logits = logits + weights.unsqueeze(1)
        attended = torch.matmul(torch.softmax(logits, dim=-1), v)
        cls_seq = cls.unsqueeze(1).expand(-1, attended.shape[1], -1)
        cond = self.class_fuse(torch.cat([attended, cls_seq], dim=-1)).transpose(1, 2)
        h = self.mid2(h + cond, t_emb)

        h = self.us2(h) + s2
        h = self.up2(h, t_emb)
        h = self.us1(h) + s1
        h = self.up1(h, t_emb)
        return self.out(F.silu(self.out_norm(h))).transpose(1, 2)


class TrafficDiffusion:
    def __init__(self, model, pca, betas, device):
        self.model = model
        self.pca = pca
        self.betas = betas.to(device)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
        self.device = device

    @classmethod
    def fit(cls, train_dataset, scaler, labels, device, seed=6666,
            epochs=100, batch_size=64, hidden=64, max_rank=32, patience=15):
        set_seed(seed + 3301)
        pca = TrafficPCA.fit(train_dataset, scaler, max_rank=max_rank)
        flows, original_flows, conds = [], [], []
        for i in range(len(train_dataset)):
            x, y = train_dataset[i]
            flow = physical_flow(torch.as_tensor(x).float().unsqueeze(0),
                                 torch.as_tensor(y).float().unsqueeze(0), scaler)[0]
            original_flows.append(flow)
            flows.append(pca.encode(flow))
            conds.append(int(labels[i]))
        latent = torch.stack(flows).float()
        conds = torch.tensor(conds, dtype=torch.long)
        n = len(latent)
        # Chronological block split with a 24-window gap to reduce overlap leakage.
        cut = max(1, int(n * 0.8))
        gap = min(24, max(0, n - cut - 1))
        train_ids = torch.arange(max(0, cut - 0))
        val_ids = torch.arange(min(n, cut + gap), n)
        if len(val_ids) == 0:
            val_ids = torch.arange(max(0, n - max(1, n // 5)), n)
            train_ids = torch.arange(0, int(n * 0.8))
        model = GuidedTrafficUNet(latent.shape[-1], n_classes=int(labels.max()) + 1,
                                  hidden=hidden).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        betas = torch.linspace(1e-4, 0.02, 200, device=device)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        best = float("inf")
        best_state = None
        stale = 0
        history = []
        rng = np.random.default_rng(seed + 33)
        for epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(train_ids.numpy())
            losses = []
            for start in range(0, len(order), batch_size):
                ids = order[start:start + batch_size]
                batch_ids = torch.as_tensor(ids, dtype=torch.long)
                x0 = latent[batch_ids].to(device)
                c = conds[batch_ids].to(device)
                t = torch.randint(0, len(betas), (len(ids),), device=device)
                noise = torch.randn_like(x0)
                noisy = abar[t].sqrt().view(-1, 1, 1) * x0 + (1 - abar[t]).sqrt().view(-1, 1, 1) * noise
                opt.zero_grad(set_to_none=True)
                pred_noise = model(noisy, t, x0, c, cond_drop_prob=0.5)
                loss = F.mse_loss(pred_noise, noise)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
            model.eval()
            val_losses = []
            with torch.no_grad():
                for start in range(0, len(val_ids), batch_size):
                    ids = val_ids[start:start + batch_size]
                    batch_ids = torch.as_tensor(ids, dtype=torch.long)
                    x0 = latent[batch_ids].to(device)
                    c = conds[batch_ids].to(device)
                    t = torch.randint(0, len(betas), (len(ids),), device=device)
                    noise = torch.randn_like(x0)
                    noisy = abar[t].sqrt().view(-1, 1, 1) * x0 + (1 - abar[t]).sqrt().view(-1, 1, 1) * noise
                    pred = model(noisy, t, x0, c, cond_drop_prob=0.0)
                    val_losses.append(float(F.mse_loss(pred, noise)))
            tr_loss = float(np.mean(losses)) if losses else float("nan")
            va_loss = float(np.mean(val_losses)) if val_losses else tr_loss
            history.append({"epoch": epoch, "train_noise_mse": tr_loss, "val_noise_mse": va_loss})
            if va_loss < best:
                best, stale = va_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= patience:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        obj = cls(model, pca, betas, device)
        obj.fit_info = {
            "pca_rank": int(pca.components.shape[0]),
            "pca_explained_variance": float(pca.explained),
            "pca_reconstruction_mae": obj.reconstruction_mae(torch.stack(original_flows)),
            "generator_best_val_noise_mse": float(best),
            "generator_epochs": len(history),
            "generator_history": history,
            "generator_train_windows": int(len(train_ids)),
            "generator_val_windows": int(len(val_ids)),
            "generator_steps_per_sample": 200,
        }
        return obj

    @torch.no_grad()
    def reconstruction_mae(self, original_flow):
        latent = self.pca.encode(original_flow)
        decoded = self.pca.decode(latent)
        return float((decoded - original_flow).abs().mean())

    @torch.no_grad()
    def sample(self, prompt_flow, labels, ddim_steps=10):
        """Generate a joint 24-step flow conditioned on selected high-quality prompts."""
        self.model.eval()
        prompt = self.pca.encode(prompt_flow)
        b, seq, dim = prompt.shape
        x = torch.randn((b, seq, dim), device=self.device)
        steps = torch.linspace(len(self.betas) - 1, 0, ddim_steps, device=self.device).long()
        for j, tval in enumerate(steps):
            t = torch.full((b,), int(tval), device=self.device, dtype=torch.long)
            eps = self.model(x, t, prompt, labels, cond_drop_prob=0.0)
            abar = self.alpha_bar[tval]
            prev_t = steps[j + 1] if j + 1 < len(steps) else torch.tensor(0, device=self.device)
            abar_prev = self.alpha_bar[prev_t] if j + 1 < len(steps) else torch.tensor(1.0, device=self.device)
            x0 = (x - (1 - abar).sqrt() * eps) / abar.sqrt().clamp_min(1e-6)
            x = abar_prev.sqrt() * x0 + (1 - abar_prev).sqrt() * eps
        return self.pca.decode(x).clamp_min(0.0)


def split_generated_flow(flow_phys, guide_x, scaler):
    normalized = scaler.transform(flow_phys)
    x = guide_x.clone()
    x[..., 0] = normalized[:, :12]
    y = normalized[:, 12:].unsqueeze(-1)
    return x, y


def generator_quality(flow, train_jump_q95):
    finite = torch.isfinite(flow).all(dim=(1, 2))
    safe_flow = torch.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0)
    boundary = (safe_flow[:, 12] - safe_flow[:, 11]).abs().mean(dim=1)
    accepted = finite & (boundary <= max(float(train_jump_q95) * 3.0, 1e-4))
    finite_boundary = boundary[finite]
    mean_jump = float(finite_boundary.mean()) if len(finite_boundary) else None
    max_jump = float(finite_boundary.max()) if len(finite_boundary) else None
    return accepted, {
        "generator_nonfinite_count": int((~finite).sum()),
        "generator_boundary_jump_mean": mean_jump,
        "generator_boundary_jump_max": max_jump,
        "generator_acceptance_rate": float(accepted.float().mean()),
    }


def trainable_prompt_snapshot(model):
    return {n: p.detach().cpu().clone() for n, p in prompt_parameters(model)}


def prompt_delta(before, model):
    vals = []
    for n, p in prompt_parameters(model):
        vals.append((p.detach().cpu() - before[n]).float().square().sum())
    return float(torch.stack(vals).sum().sqrt()) if vals else 0.0


@torch.no_grad()
def virtual_step_probe(model, ref_x, ref_y, scaler, grad_tuple, sample_indices, lr):
    """Compare predicted eta*TSIS with actual validation-loss reduction for a few samples."""
    model.eval()
    base = float(eval_sample_losses(model, ref_x, ref_y, scaler).mean())
    named = prompt_parameters(model)
    rows = []
    for idx, grads in sample_indices:
        saved = [p.detach().clone() for _, p in named]
        for (_, p), g in zip(named, grads):
            p.copy_(p - float(lr) * g)
        after = float(eval_sample_losses(model, ref_x, ref_y, scaler).mean())
        for (_, p), old in zip(named, saved):
            p.copy_(old)
        rows.append({"index": int(idx), "actual_ref_loss_drop": base - after})
    return base, rows
