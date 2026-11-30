"""Low-overhead research diagnostics for standalone UrbanPG experiments.

Emit compact JSONL rows; no validation/test data participate in optimizing the
model or computing data-selection weights. Never serialize raw windows.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch


def append_jsonl(path, row):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    payload = json.dumps(row, ensure_ascii=False, allow_nan=False, default=safe_value)
    with open(path,"a",encoding="utf8") as f:
        f.write(payload+"\n")


def safe_value(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor) and obj.numel()==1:
        return obj.item()
    raise TypeError("Non-serializable diagnostic type "+str(type(obj)))


def stats(values, prefix):
    v=np.asarray(values,dtype=float).reshape(-1)
    v=v[np.isfinite(v)]
    if v.size==0:return {prefix+"_count":0}
    return {prefix+"_count":int(v.size),prefix+"_mean":float(v.mean()),
            prefix+"_std":float(v.std()),prefix+"_min":float(v.min()),
            prefix+"_p10":float(np.quantile(v,.1)),
            prefix+"_median":float(np.median(v)),
            prefix+"_p90":float(np.quantile(v,.9)),
            prefix+"_max":float(v.max())}


@torch.no_grad()
def param_state(model, group_vectors=False):
    out={}
    groups={"node_prompt":[],"temporal_prompt":[],"shared_prompt":[],"dynamic_prompt":[],"routing_experts":[],"backbone":[],"other":[]}
    for name,p in model.named_parameters():
        if name.startswith("parametrizations.node_emb.original") or name=="node_emb":
            group="node_prompt"
        elif name.startswith("t_emb."):
            group="temporal_prompt"
        elif name=="shared_embed":
            group="shared_prompt"
        elif name.startswith("dynamic_prompt."):
            group="dynamic_prompt"
        elif "parametrizations.node_emb.0." in name:
            group="routing_experts"
        elif name.startswith(("conv.","st_module.","regression_layer.")):
            group="backbone"
        else:group="other"
        x=p.detach().float()
        groups[group].append((name,p))
    for group, items in groups.items():
        if not items:continue
        num=sum(p.numel() for _,p in items)
        train=sum(p.numel() for _,p in items if p.requires_grad)
        norm_sq=sum(float(p.detach().float().square().sum()) for _,p in items)
        out[group+"_params"]=int(num)
        out[group+"_trainable"]=int(train)
        out[group+"_l2"]=math.sqrt(norm_sq)
        if group_vectors:
            out[group+"_max_abs"]=max(float(p.detach().abs().max()) for _,p in items)
    return out


@torch.no_grad()
def prompt_snapshot(model):
    result={}
    for name,p in model.named_parameters():
        if p.requires_grad and (name=="node_emb" or name=="shared_embed" or
                               name.startswith("t_emb.") or name.startswith("dynamic_prompt.") or
                               "parametrizations.node_emb" in name):
            result[name]=p.detach().float().cpu().clone()
    return result


@torch.no_grad()
def prompt_change(before,model):
    sq=0.0
    by_group={}
    for name,p in model.named_parameters():
        if name not in before:continue
        delta=p.detach().float().cpu()-before[name]
        val=float(delta.square().sum())
        sq+=val
        if name=="node_emb" or "parametrizations.node_emb.original" in name:group="node"
        elif name.startswith("t_emb."):group="time"
        elif "parametrizations.node_emb.0" in name:group="experts"
        elif name.startswith("dynamic_prompt."):group="dynamic_prompt"
        else:group="shared"
        by_group[group]=by_group.get(group,0.)+val
    return {"prompt_delta_l2":math.sqrt(sq),
            **{"prompt_delta_"+k+"_l2":math.sqrt(v) for k,v in by_group.items()}}


@torch.no_grad()
def gradients(model):
    out={}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if name=="node_emb" or "parametrizations.node_emb.original" in name:group="node"
        elif name.startswith("t_emb."):group="temporal"
        elif name.startswith("dynamic_prompt."):group="dynamic_prompt"
        elif "parametrizations.node_emb.0." in name:group="experts"
        else:group="shared"
        if p.grad is None:continue
        x=p.grad.detach().float()
        out.setdefault(group,[]).append(float(x.square().sum()))
    return {k+"_grad_l2":math.sqrt(sum(v)) for k,v in out.items()}


@torch.no_grad()
def data_probe(dataset, scaler, max_windows=64):
    """Fixed-subset audit of TRAIN only; lightweight, no target labels serialized."""
    count=len(dataset)
    if count==0:raise ValueError("Missing train windows")
    ids=np.linspace(0,count-1,min(count,max_windows),dtype=int)
    xvals=[];yvals=[];steps=[];zero=[]
    for idx in ids:
        x,y=dataset[int(idx)]
        x=torch.as_tensor(x).float()
        y=torch.as_tensor(y).float()
        if x.ndim!=3 or y.ndim!=3:raise ValueError("Expected 3D samples")
        history=x[...,0]
        future=y[...,0]
        if not torch.isfinite(history).all() or not torch.isfinite(future).all():
            raise FloatingPointError("Nonfinite real TRAIN data")
        hist=scaler.inverse_transform(history)
        fut=scaler.inverse_transform(future)
        xvals.append(float(hist.mean()));yvals.append(float(fut.mean()))
        steps.append(float((fut[0]-hist[-1]).abs().mean()))
        zero.append(float((fut.abs()<5e-5).float().mean()))
    return {"train_windows":count,"probed_windows":len(ids),
            **stats(xvals,"real_history_mean"),**stats(yvals,"real_future_mean"),
            **stats(steps,"real_history_future_jump"),
            **stats(zero,"real_future_zero_fraction")}


def check_finite_dict(record):
    for key,value in record.items():
        if isinstance(value,(float,np.floating)) and not math.isfinite(float(value)):
            raise FloatingPointError("Nonfinite "+key+": "+str(value))
    return record
