"""Improvement experiment: condition generated futures on nearest TRAIN-only traffic histories.

G1: blend ReAugment generated future *increments* with kNN target TRAIN increments.
G2: exactly G1, but choose the 50% of generated samples whose future increments
    agree best with the conditionally retrieved real futures.

No generation/network modifications and NO validation/test labels. Original
ReAugment payload is not overwritten. Deterministic CPU implementation.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import torch


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(t):
    x = t.detach().float().flatten()
    return {"mean": float(x.mean()), "std": float(x.std(unbiased=False)),
            "p10": float(torch.quantile(x, .1)), "p50": float(torch.quantile(x, .5)),
            "p90": float(torch.quantile(x, .9)), "min": float(x.min()), "max": float(x.max())}


def feature(x):
    """x: [B,12,N], flow already standardized with fixed target TRAIN scaler.
    Preserve within-history trend plus aggregate flow level and node distribution.
    """
    mean = x.mean(-1)                   # [B,12]
    std = x.std(-1, unbiased=False)     # [B,12]
    diff = mean[:, 1:] - mean[:, :-1]   # [B,11]
    node_level = x.mean(1)              # [B,N] (node identity preserved in CAD5)
    return torch.cat((mean, .7 * diff, .25 * std, .18 * node_level), dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="original E1 synthetic.pt")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="CAD5_few_shot")
    p.add_argument("--arm", choices=("G1", "G2"), required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--blend", type=float, default=.5)
    p.add_argument("--keep_fraction", type=float, default=.5)
    args = p.parse_args()
    if not 0 <= args.blend <= 1:
        raise ValueError("blend must be [0,1]")
    if not 0 < args.keep_fraction <= 1:
        raise ValueError("keep_fraction must be (0,1]")
    src, dst = Path(args.input), Path(args.out)
    if src.resolve() == dst.resolve():
        raise ValueError("Refusing to overwrite original generated artifact")
    data = Path(args.data)
    if not data.is_dir():
        data = Path("data") / args.data
    payload = torch.load(src, map_location="cpu", weights_only=True)
    if payload.get("meta", {}).get("train_only") is not True:
        raise ValueError("Generator provenance missing TRAIN-only")
    if Path(payload["meta"].get("data_dir", "")).name != data.name:
        raise ValueError("City mismatch")
    if payload["x"].ndim != 4 or payload["y"].ndim != 4:
        raise ValueError("Expected 4D source artifact")
    x_all = payload["x"].detach().float().clone()
    y_all = payload["y"].detach().float().clone()
    if x_all.size(1) != 12 or y_all.size(1) != 12 or y_all.size(-1) != 1:
        raise ValueError("Only 12 history / 12 future supported")
    if not torch.isfinite(x_all).all() or not torch.isfinite(y_all).all():
        raise ValueError("Nonfinite input")
    with (data / "data_in_12_out_12.pkl").open("rb") as f:
        processed = torch.as_tensor(np.asarray(pickle.load(f)["processed_data"]), dtype=torch.float32)
    with (data / "index_in_12_out_12.pkl").open("rb") as f:
        train_indices = pickle.load(f)["train"]
    # Same TRAIN support block as the generator; leave embargoed feedback queries OUT.
    train_count = len(train_indices)
    support = int(train_count * .8) - 24
    declared = int(payload["meta"].get("num_support", -1))
    if support != declared or support <= 5:
        raise ValueError(f"Support split mismatch: calculated {support}, recorded {declared}")
    support_indices = train_indices[:support]
    real_x = torch.stack([processed[a:b, :, 0] for a,b,c in support_indices])
    real_y = torch.stack([processed[b:c, :, 0] for a,b,c in support_indices])
    if tuple(real_x.shape[1:]) != tuple(x_all[..., 0].shape[1:]):
        raise ValueError("Source/target node or history mismatch")
    if not 1 <= args.k <= support:
        raise ValueError("Invalid k")
    # Compute kNN on history ONLY, with all dimensions on same standardization scale.
    features_real = feature(real_x)
    features_fake = feature(x_all[..., 0])
    distances = torch.cdist(features_fake, features_real)
    top_dist, ids = distances.topk(args.k, dim=1, largest=False)
    # Adaptive local similarity weights sum to one per synthetic sample.
    local_temp = top_dist.median(dim=1, keepdim=True).values.clamp_min(1e-4)
    w = torch.softmax(-top_dist / local_temp, dim=1)
    retrieved_delta = real_y[ids] - real_x[ids, -1:, :]          # [S,K,12,N]
    cond_delta = (retrieved_delta * w[..., None, None]).sum(dim=1)  # [S,12,N]
    synth_delta = y_all[..., 0] - x_all[:, -1:, :, 0]
    delta_disagreement = (synth_delta - cond_delta).abs().mean(dim=(1,2))
    # G1 and G2 use identical correction formula; G2 only changes the pool.
    corrected_delta = (1 - args.blend) * synth_delta + args.blend * cond_delta
    y_corrected = (x_all[:, -1:, :, 0] + corrected_delta).unsqueeze(-1)
    keep = torch.arange(len(x_all))
    if args.arm == "G2":
        n = max(1, int(round(len(x_all) * args.keep_fraction)))
        # Stable sorting on CPU; deterministic tie-breaking by original index.
        chosen = np.argsort(delta_disagreement.numpy(), kind="stable")[:n]
        keep = torch.as_tensor(np.sort(chosen.copy()), dtype=torch.long)
    x = x_all[keep].clone()
    y = y_corrected[keep].clone()
    if not torch.equal(x[..., 1:], x_all[keep, ..., 1:]):
        raise RuntimeError("Synthetic temporal channels changed")
    if not torch.isfinite(y).all():
        raise FloatingPointError("Nonfinite corrected future")
    meta = dict(payload["meta"])
    meta["conditional_repair"] = {
        "method": "source_support_knn_future_increment_blend",
        "arm": args.arm, "k": args.k, "blend": args.blend,
        "keep_fraction": args.keep_fraction if args.arm == "G2" else 1.0,
        "source_sha256": sha256(src), "support_windows": support,
        "future_label_source": "target TRAIN support ONLY"
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": x, "y": y, "meta": meta}, dst)
    audit = {
        **meta["conditional_repair"], "total_generated": len(x_all),
        "selected_generated": len(x),
        "selected_indices": keep.tolist(),
        "history_knn_distance": summarize(top_dist[:, 0]),
        "future_delta_disagreement": summarize(delta_disagreement),
        "selected_delta_disagreement": summarize(delta_disagreement[keep]),
        "future_before": summarize(y_all[..., 0]),
        "future_after": summarize(y[..., 0]),
        "mean_abs_correction_selected": float(
            (y[..., 0] - y_all[keep, ..., 0]).abs().mean()),
        "future_history_border_jump_before": float(
            (y_all[:, 0, :, 0] - x_all[:, -1, :, 0]).abs().mean()),
        "future_history_border_jump_after": float(
            (y[:, 0, :, 0] - x[:, -1, :, 0]).abs().mean()),
        "source_sha256": sha256(src), "output_sha256": sha256(dst),
    }
    (dst.parent / "conditional_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps({k:v for k,v in audit.items() if k != "selected_indices"}, indent=2))


if __name__ == "__main__":
    main()
