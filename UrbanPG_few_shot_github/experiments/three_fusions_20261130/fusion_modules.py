"""Independent, lightweight UrbanPG adaptations of FAF, OATS and SEMPO.
These are NOT verbatim replications of the published methods.

FAF: EMA reference prompt loss selects real target training windows via bounded weights.
OATS: online (periodically re-scored) ReAugment pool sampling, no diffusion retraining.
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
                "rho_scale":float(scale), "weight_mean":float(w.mean()),
                "weight_min":float(w.min()),"weight_max":float(w.max()),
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
        return {"routing_entropy":float(ent.mean()),
                "routing_expert_mean":route.mean(0).tolist(),
                "bank_norm":float(self.bank.norm()),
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


@torch.no_grad()
def update_synthetic_sampler(sampler, model, synthetic_dataset, scaler, device,
                             target_train_mae, batch_size=8,exploration=.2):
    """OATS-inspired online reweighting of existing synthetic pool each 10 epochs.

    Select moderate-difficulty synthetic samples relative to observed REAL TRAIN
    loss; do not naively reward arbitrary large errors from invalid labels.
    """
    if sampler.synthetic_count!=len(synthetic_dataset):
        raise ValueError("Synthetic pool and sampler count differ")
    if not np.isfinite(target_train_mae) or target_train_mae<=0:
        raise ValueError("Invalid real TRAIN error for synthetic sampler")
    losses=[]
    was_training=model.training
    model.eval()
    for xs,ys in DataLoader(synthetic_dataset,batch_size=batch_size,shuffle=False):
        pred=scaler.inverse_transform(model(xs.to(device),training=False)).squeeze(-1)
        true=scaler.inverse_transform(ys[...,0].to(device))
        err=(pred-true).abs().mean((1,2))
        losses.append(err.cpu())
    if was_training:model.train()
    error=torch.cat(losses).numpy()
    if not np.isfinite(error).all():raise FloatingPointError("Nonfinite synthetic pool scores")
    # Prefer samples with useful but not extreme difficulty; mix exploration.
    spread=max(float(np.median(np.abs(error-np.median(error)))),1.)
    target=float(target_train_mae)+spread
    logits=-np.abs(error-target)/(2.*spread)
    logits=logits-np.max(logits)
    prob=np.exp(logits)
    prob=prob/np.sum(prob)
    prob=(1.-exploration)*prob + exploration/len(prob)
    sampler.synthetic_prob=prob/prob.sum()
    entropy=float(-(sampler.synthetic_prob*np.log(sampler.synthetic_prob+1e-12)).sum())
    return {"target_real_mae":float(target_train_mae),
            "synthetic_error_mean":float(error.mean()),
            "synthetic_error_std":float(error.std()),
            "synthetic_error_min":float(error.min()),
            "synthetic_error_max":float(error.max()),
            "sampler_probability_min":float(sampler.synthetic_prob.min()),
            "sampler_probability_max":float(sampler.synthetic_prob.max()),
            "sampler_entropy":entropy,"effective_pool_size":float(1./np.square(sampler.synthetic_prob).sum()),
            "exploration":exploration}
