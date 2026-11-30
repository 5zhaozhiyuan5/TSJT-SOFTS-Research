"""Independent, lightweight UrbanPG adaptations of FAF, OATS and SEMPO.
These are NOT verbatim replications of the published methods.

FAF: EMA reference prompt loss selects real target training windows via bounded weights.
OATS: online (periodically re-scored) UrbanPG pool sampling, no diffusion retraining.
SEMPO: frequency-conditioned shared node prompt basis; backbone unchanged.
Never access validation/test data for sample selection or spectral statistics.
"""
import copy
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.data import DataLoader, TensorDataset


class PromptEMAReference:
    """FAF-inspired lagged reference; all reference parameters are detached."""
    def __init__(self, model, decay=.995):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.steps = 0

    @torch.no_grad()
    def update(self, online):
        self.steps += 1
        p_online = dict(online.named_parameters())
        for name, p in self.model.named_parameters():
            if name not in p_online:
                raise RuntimeError("Reference parameter mismatch")
            q = p_online[name]
            # Frozen source parameters do not change; EMA for learned prompts only.
            if q.requires_grad:
                p.lerp_(q.detach(), 1.0 - self.decay)

    @torch.no_grad()
    def weights(self, model, x, pred_inverse, y_inverse, scaler):
        """Per-real-window reducible MAE proxy from online - lagged EMA reference."""
        ref = self.model(x, training=False)
        ref_inverse = scaler.inverse_transform(ref)
        curr_err = (pred_inverse.detach() - y_inverse).abs().mean(dim=(1,2,3))
        ref_err = (ref_inverse - y_inverse).abs().mean(dim=(1,2,3))
        advantage = curr_err - ref_err
        median = advantage.median()
        scale = (advantage-median).abs().median().clamp_min(.25)
        # Centered, positive bounded weights: do not reward extreme outliers.
        score = ((advantage-median)/scale).clamp(-3,3)
        w = (.5 + torch.sigmoid(score))
        w = (w/w.mean().clamp_min(1e-6)).clamp(.5,1.5)
        info = {"rho_mean":float(advantage.mean()), "rho_std":float(advantage.std(unbiased=False)),
                "rho_min":float(advantage.min()),"rho_p10":float(torch.quantile(advantage,.1)),
                "rho_median":float(advantage.median()),"rho_p90":float(torch.quantile(advantage,.9)),
                "rho_max":float(advantage.max()),"rho_positive_fraction":float((advantage>0).float().mean()),
                "rho_clipped_fraction":float((score.abs()>=3).float().mean()),
                "weighted_effective_fraction":float((w>.9).float().mean()),
                "rho_scale":float(scale), "weight_mean":float(w.mean()),
                "weight_min":float(w.min()),"weight_max":float(w.max()),
                "weight_std":float(w.std(unbiased=False)),
                "weight_p10":float(torch.quantile(w,.1)),
                "weight_p90":float(torch.quantile(w,.9)),
                "weight_effective_sample_size":float(w.sum().square()/(w.square().sum()+1e-8)),
                "reference_mae":float(ref_err.mean()),"current_mae":float(curr_err.mean())}
        return w, info


class SpectralPromptParametrization(nn.Module):
    """SEMPO-inspired shared prompt experts routed by TRAIN-only per-node spectrum.

    This is NOT the SEMPO MoPFormer or its original EASD implementation.
    Adds a node-specific mixture of low-rank *shared* prompt basis vectors.
    """
    def __init__(self, spectral_descriptor, channels=256, experts=4, strength=.1):
        super().__init__()
        if spectral_descriptor.ndim != 2 or spectral_descriptor.size(1)!=3:
            raise ValueError("spectral_descriptor should be [N,3]")
        self.register_buffer("node_spectrum", spectral_descriptor.detach().float())
        self.router=nn.Linear(3,experts,bias=True)
        self.bank=nn.Parameter(torch.empty(experts,channels))
        nn.init.normal_(self.bank,std=.02)
        nn.init.zeros_(self.router.bias)
        nn.init.normal_(self.router.weight,std=.05)
        self.strength=float(strength)
        self.last_entropy=None

    def forward(self, original):
        routing=torch.softmax(self.router(self.node_spectrum),dim=-1)
        bias=(routing @ self.bank).T
        return original + self.strength*bias

    @torch.no_grad()
    def diagnostics(self):
        route=torch.softmax(self.router(self.node_spectrum),dim=-1)
        ent=-(route*route.clamp_min(1e-9).log()).sum(-1)
        effective=(ent.exp())
        top=route.argmax(dim=-1)
        return {"routing_entropy":float(ent.mean()),
                "routing_entropy_std":float(ent.std(unbiased=False)),
                "routing_entropy_min":float(ent.min()),
                "routing_entropy_max":float(ent.max()),
                "routing_effective_expert_count_mean":float(effective.mean()),
                "routing_top1_confidence_mean":float(route.max(dim=-1).values.mean()),
                "routing_top1_expert_counts":torch.bincount(top,minlength=route.size(-1)).tolist(),
                "routing_expert_mean":route.mean(0).tolist(),
                "routing_expert_std":route.std(0,unbiased=False).tolist(),
                "bank_norm":float(self.bank.norm()),
                "router_weight_l2":float(self.router.weight.norm()),
                "router_bias_l2":float(self.router.bias.norm()),
                "prompt_residual_l2":float((route@self.bank).norm()*self.strength),
                "strength":self.strength}


def fit_train_spectrum(train_dataset, max_windows=512):
    """Use ONLY TRAIN windows for node descriptors. No test/valid statistics."""
    if len(train_dataset)<1:
        raise ValueError("Empty train dataset")
    picks=np.linspace(0,len(train_dataset)-1,num=min(max_windows,len(train_dataset)),dtype=int)
    sum_bins=None
    for idx in picks:
        pair=train_dataset[int(idx)]
        x=torch.as_tensor(pair[0],dtype=torch.float32) # [12,N,3]
        if x.ndim!=3 or x.size(0)!=12 or x.size(-1)<1:
            raise ValueError("Invalid UrbanPG history shape")
        energy=torch.fft.rfft(x[...,0],dim=0).abs().square() # [7,N]
        bands=torch.stack([energy[1:3].mean(0),energy[3:5].mean(0),
                           energy[5:].mean(0)],dim=-1) # [N,3]
        sum_bins=bands if sum_bins is None else sum_bins+bands
    v=torch.log1p(sum_bins/len(picks))
    # Across nodes, per-band z normalization (zero if every node same).
    desc=(v-v.mean(0,keepdim=True))/(v.std(0,keepdim=True,unbiased=False)+1e-5)
    if not torch.isfinite(desc).all():raise FloatingPointError("Bad train spectral descriptors")
    return desc


def attach_spectral_prompt(model,train_dataset,experts=4):
    desc=fit_train_spectrum(train_dataset).to(model.node_emb.device)
    if desc.shape[0]!=model.node_emb.shape[1]:
        raise RuntimeError("Wrong node count in spectral prompt")
    modifier=SpectralPromptParametrization(desc,channels=model.node_emb.shape[0],experts=experts).to(model.node_emb.device)
    parametrize.register_parametrization(model,"node_emb",modifier)
    return modifier



def augment_real_online(x, y, strength, scaler):
    """OATS-inspired dynamic augmentation from REAL target TRAIN batches only.

    Pair each window to the nearest different sample in time-of-day, and mix
    flow and future target with the SAME coefficient. Preserve original clock.
    Convex mixing is different from the OATS paper's online diffusion.
    """
    if x.ndim != 4 or y.ndim != 3 or x.shape[0] != y.shape[0]:
        raise ValueError("Expected x[B,12,N,3], y[B,12,N]")
    b=x.shape[0]
    if b < 2 or strength <= 0:
        raise ValueError("Online mixup requires batch >=2 and strength>0")
    if not 0 < strength <= .25:
        raise ValueError("Mixup strength must be in (0,.25]")
    with torch.no_grad():
        clock = x[:,-1,0,1].float()
        diff=(clock[:,None]-clock[None,:]).abs()
        diff=torch.minimum(diff,1.0-diff)
        diff.fill_diagonal_(float("inf"))
        peer=diff.argmin(dim=1)
        alpha=float(strength)
        xx=x.clone()
        xx[...,0] = (1-alpha)*x[...,0]+alpha*x[peer,...,0]
        yy = (1-alpha)*y+alpha*y[peer]
        # Physical minimum applies only to the normalized traffic channel.
        floor = -float(scaler.mean)/float(scaler.std)
        xx[...,0].clamp_(min=floor)
        yy=yy.clamp(min=floor)
        if not torch.equal(xx[...,1:],x[...,1:]):
            raise AssertionError("time features unexpectedly changed")
        diag={"mix_strength":alpha,
              "matched_time_of_day_distance":float(diff[torch.arange(b,device=x.device),peer].mean()),
              "input_flow_change":float((xx[...,0]-x[...,0]).abs().mean()),
              "input_flow_change_max":float((xx[...,0]-x[...,0]).abs().max()),
              "history_future_jump_real":float((y[:,0,:]-x[:,-1,:,0]).abs().mean()),
              "history_future_jump_aug":float((yy[:,0,:]-xx[:,-1,:,0]).abs().mean()),
              "history_future_jump_delta":float(((yy[:,0,:]-xx[:,-1,:,0]).abs()-(y[:,0,:]-x[:,-1,:,0]).abs()).mean()),
              "future_flow_change":float((yy-y).abs().mean()),
              "future_flow_change_max":float((yy-y).abs().max()),
              "peer_self_rate":float((peer==torch.arange(b,device=peer.device)).float().mean()),
              "augmented_windows":int(b)}
    return xx,yy,diag
