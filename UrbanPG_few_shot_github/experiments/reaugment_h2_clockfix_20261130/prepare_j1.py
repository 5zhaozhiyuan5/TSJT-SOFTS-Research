"""J1: reconstruct H2's exact anchor-time feature from saved H2 anchors.

The flow histories and future labels remain BITWISE identical to original H2.
The source H2 anchor selection must be read from the SAME completed experiment.
No model zoo, VMAE or GRPO rerun. No validation/test data used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def repair(h2, anchors_path, output, seed=6666, expected_support=383):
    source=torch.load(h2,map_location="cpu",weights_only=True)
    anchors=torch.load(anchors_path,map_location="cpu",weights_only=True)
    if not isinstance(source,dict) or "x" not in source or "y" not in source or "meta" not in source:
        raise ValueError("Expected original H2 synthetic dict {x,y,meta}")
    if not isinstance(anchors,(tuple,list)) or len(anchors)!=5:
        raise ValueError("Expected ReAugment anchor_top_variance.pt five-tensor tuple")
    if source["meta"].get("arm")!="H2":
        raise ValueError("Source must be original completed H2 experiment.")
    if int(source["meta"].get("seed",-1))!=seed:
        raise ValueError("Seed mismatch; will not silently use wrong anchors.")
    if not source["meta"].get("train_only"):
        raise ValueError("Source synthetic artifact is not TRAIN-only")
    if int(source["meta"].get("num_support",-1))!=expected_support:
        raise ValueError("H2 support count changed; inspect configuration.")
    x=source["x"].detach().clone()
    y=source["y"].detach().clone()
    if x.ndim!=4 or x.shape[1:]!=(12,211,3) or y.shape[1:]!=(12,211,1):
        raise ValueError("This J1 experiment is fixed to CAD5 211 nodes, 12->12")
    xmark=anchors[2].detach().cpu()
    n_anchor=xmark.shape[0]
    if n_anchor!=191:
        raise ValueError(f"Anchor count unexpected: {n_anchor}; refusing wrong pairing")
    rng=np.random.default_rng(seed)
    indices=rng.integers(0,n_anchor,size=len(x))
    source_mark=xmark[indices]
    expected_tod=source_mark[:,:,0]
    measured_tod=x[:,:,0,1]
    max_diff=float((measured_tod-expected_tod).abs().max())
    if max_diff>1e-5:
        raise RuntimeError(f"Sampled H2 anchor ordering differs (TOD max diff {max_diff:.7g}). Do not proceed.")
    # In source bridge clock_features() encoded dow/6; ORIGINAL raw UrbanPG
    # weekday input was normalized dow/7 (typically 1/7 to 4/7).
    restored_weekday=source_mark[:,:,1]*6.
    if restored_weekday.min()<-1e-6 or restored_weekday.max()>=1.+1e-6:
        raise ValueError("Unexpected weekday encoding; raw weekday must be fractional [0,1]")
    prior=x[...,2].clone()
    x[...,2]=restored_weekday[:,:,None].expand_as(x[...,2])
    if not torch.equal(x[...,0],source["x"][...,0]) or not torch.equal(y,source["y"]):
        raise AssertionError("J1 modified generated flow/labels (forbidden)")
    if not torch.equal(x[...,1],source["x"][...,1]):
        raise AssertionError("J1 modified time-of-day (forbidden)")
    if not torch.isfinite(x).all():
        raise FloatingPointError("Repaired input is nonfinite")
    meta={**source["meta"],"arm":"J1",
          "parent_arm":"H2","modification":"weekday_restore_from_exact_saved_anchors",
          "source_h2_sha256":sha256(h2),
          "source_anchor_sha256":sha256(anchors_path),
          "clock_original_encoding":"weekday_raw_fraction_dow_over_7",
          "flow_history_unchanged":True,"future_labels_unchanged":True,
          "time_of_day_unchanged":True,
          "corrected_weekday":True,"clock_embedding_requires_corrected_training":True}
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"x":x.contiguous(),"y":y.contiguous(),"meta":meta},output)
    diag={"source_h2_sha256":meta["source_h2_sha256"],
          "source_anchor_sha256":meta["source_anchor_sha256"],
          "samples":len(x),"anchor_count":n_anchor,
          "max_tod_alignment_diff":max_diff,
          "weekday_before_mean":float(prior.mean()),
          "weekday_before_std":float(prior.std(unbiased=False)),
          "weekday_after_mean":float(x[...,2].mean()),
          "weekday_after_std":float(x[...,2].std(unbiased=False)),
          "weekday_changed_fraction":float(((x[...,2]-prior).abs()>1e-6).float().mean()),
          "weekday_unique_raw":sorted(set(float(v) for v in torch.unique(restored_weekday.round(decimals=5)))),
          "flow_history_bitwise_equal":bool(torch.equal(x[...,0],source["x"][...,0])),
          "future_labels_bitwise_equal":bool(torch.equal(y,source["y"])),
          "tod_bitwise_equal":bool(torch.equal(x[...,1],source["x"][...,1]))}
    (output.parent/"clock_repair_audit.json").write_text(json.dumps(diag,indent=2,ensure_ascii=False),encoding="utf8")
    (output.with_suffix(".json")).write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf8")
    print("[J1 CLOCK REPAIR]",json.dumps(diag,ensure_ascii=False),flush=True)
    return diag


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--h2",type=Path,required=True)
    p.add_argument("--anchors",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=6666)
    p.add_argument("--expected_support",type=int,default=383)
    a=p.parse_args()
    repair(a.h2,a.anchors,a.out,a.seed,a.expected_support)


if __name__=="__main__":
    main()
