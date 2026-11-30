"""Preflight for UrbanPG ReAugment artifacts; uses TRAIN data only.
Run from UrbanPG_few_shot_github:
  python experiments/reaugment_d0/audit_synthetic.py --data CAD5_few_shot --synthetic file.pt
"""
import argparse
import csv
import json
import os
import pickle
import numpy as np
import torch

def summarize(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0}
    return {
        "count": int(values.size), "mean": float(values.mean()),
        "std": float(values.std()), "min": float(values.min()),
        "p01": float(np.percentile(values, 1)),
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()), "negative_fraction": float(np.mean(values < 0)),
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="CAD5_few_shot")
    p.add_argument("--synthetic", required=True)
    p.add_argument("--output", default="experiments/reaugment_d0/audit.json")
    args = p.parse_args()
    data_dir = args.data if os.path.isdir(args.data) else os.path.join("data", args.data)
    with open(os.path.join(data_dir, "data_in_12_out_12.pkl"), "rb") as f:
        data = pickle.load(f)["processed_data"]
    with open(os.path.join(data_dir, "index_in_12_out_12.pkl"), "rb") as f:
        indices = pickle.load(f)["train"]
    with open(os.path.join(data_dir, "scaler_in_12_out_12.pkl"), "rb") as f:
        scaler = pickle.load(f)
    mean, std = scaler["args"]["mean"], scaler["args"]["std"]
    real_x = np.stack([data[a:b, :, :] for a, b, c in indices])
    real_y = np.stack([data[b:c, :, 0:1] for a, b, c in indices])
    payload = torch.load(args.synthetic, map_location="cpu", weights_only=True)
    if payload.get("meta", {}).get("train_only") is not True:
        raise ValueError("Artifact is missing explicit TRAIN-only provenance")
    source = os.path.basename(os.path.normpath(payload.get("meta", {}).get("data_dir", "")))
    if source != os.path.basename(data_dir):
        raise ValueError("Synthetic artifact and target dataset do not match")
    x, y = payload["x"].numpy(), payload["y"].numpy()
    if x.shape[1:] != real_x.shape[1:] or y.shape[1:] != real_y.shape[1:]:
        raise ValueError(f"Wrong shape: {x.shape}, {y.shape}")
    for arr in (real_x, real_y, x, y):
        if not np.isfinite(arr).all():
            raise ValueError("NaN or infinite value found")
    records = {}
    for name, a, b in (("real", real_x, real_y), ("synthetic", x, y)):
        seq = np.concatenate([a[..., 0], b[..., 0]], axis=1)
        records[name] = {
            "history_stored": summarize(a[..., 0]),
            "future_stored": summarize(b[..., 0]),
            "history_inverse": summarize(a[..., 0] * std + mean),
            "future_inverse": summarize(b[..., 0] * std + mean),
            "boundary_jump_stored": summarize(np.abs(b[:, 0, :, 0] - a[:, -1, :, 0])),
            "step_jump_stored": summarize(np.abs(np.diff(seq, axis=1))),
            "tod": summarize(a[..., 1]), "weekday": summarize(a[..., 2]),
        }
    output = {
        "dataset": args.data, "synthetic_file": os.path.abspath(args.synthetic),
        "scaler_mean": float(mean), "scaler_std": float(std),
        "real_windows": int(len(real_x)), "synthetic_windows": int(len(x)),
        "statistics": records,
        "warning": "Original data may be stored normalized. Both stored and inverse-scaled values are reported; validate semantics before applying thresholds.",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(json.dumps(output, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
