"""CPU preflight for the new FAF/OATS primitives; no dataset/checkpoint required."""
import torch
from torch import nn
import numpy as np

from experiments.urbanpg_faf_oats_v2_20261201.method_v2 import (
    ExploreExploitCache, GuidedTrafficUNet, augment_traffic_joint,
    compute_tsis, kmeans_labels, traffic_snr_db,
)


class Scaler:
    mean = 10.0
    std = 3.0
    def inverse_transform(self, x):
        return x * self.std + self.mean
    def transform(self, x):
        return (x - self.mean) / self.std


class TinyTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_day1 = nn.Parameter(torch.randn(288, 4) * 0.01)
        self.time_week1 = nn.Parameter(torch.randn(7, 4) * 0.01)


class TinyUrbanPG(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_emb = nn.Parameter(torch.randn(4, 5) * 0.1)
        self.shared_embed = nn.Parameter(torch.randn(1, 4) * 0.1)
        self.t_emb = TinyTemporal()
        self.head = nn.Linear(1, 1, bias=False)
        self.head.weight.requires_grad_(False)

    def forward(self, x, training=False):
        flow = x[..., 0:1]
        prompt = self.node_emb.mean() + self.shared_embed.mean()
        prompt = prompt + self.t_emb.time_day1.mean() + self.t_emb.time_week1.mean()
        return self.head(flow) + prompt


def main():
    torch.manual_seed(7)
    scaler = Scaler()
    x = torch.randn(8, 12, 5, 3) * 0.1
    y = torch.randn(8, 12, 5, 1) * 0.1
    xa, ya, info = augment_traffic_joint(x, y, scaler, seed=7)
    assert xa.shape == x.shape and ya.shape == y.shape
    assert torch.equal(xa[..., 1:], x[..., 1:])
    assert torch.isfinite(ya).all()
    snr = traffic_snr_db(x, y, scaler)
    assert snr.shape == (8,) and torch.isfinite(snr).all()

    labels, centers = kmeans_labels(np.random.default_rng(7).normal(size=(40, 6)), n_clusters=4, seed=7)
    cache = ExploreExploitCache(labels, beta=0.01)
    cache.update(list(range(8)), torch.linspace(-0.2, 0.8, 8))
    chosen, cluster, probs = cache.sample(5, np.random.default_rng(7))
    assert len(chosen) == 5 and probs.shape[0] == 4

    net = GuidedTrafficUNet(latent_dim=8, n_classes=4, hidden=32)
    noisy = torch.randn(3, 24, 8)
    prompt = torch.randn(3, 24, 8)
    labels_t = torch.tensor([0, 1, 2])
    out = net(noisy, torch.tensor([1, 5, 9]), prompt, labels_t)
    assert out.shape == noisy.shape and torch.isfinite(out).all()

    model = TinyUrbanPG()
    ref_x, ref_y = x[:4], y[:4]
    score, diag = compute_tsis(model, x[:4], y[:4], ref_x, ref_y, scaler, -100.0)
    assert score.shape == (4,) and torch.isfinite(score).all()
    assert diag["reference_grad_norm"] > 0
    print("[FAF/OATS v2 selfcheck PASS]", info)


if __name__ == "__main__":
    main()
