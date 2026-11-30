"""Leakage-safe repair of already-generated UrbanPG ReAugment artifacts.

Uses exact TRAIN scaler for nonnegative flow projection. Does not alter clocks,
model weights, VMAE, GRPO or the original tensors. Records full provenance.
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
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(t):
    a = t.detach().float().reshape(-1)
    return {"min": float(a.min()), "max": float(a.max()),
            "mean": float(a.mean()), "std": float(a.std(unbiased=False))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="CAD5_few_shot")
    args = p.parse_args()
    src, target = Path(args.input), Path(args.out)
    data_dir = Path(args.data)
    if not data_dir.is_dir():
        data_dir = Path("data") / args.data
    if target.resolve() == src.resolve():
        raise ValueError("Refuse to overwrite source synthetic artifact.")
    with (data_dir / "scaler_in_12_out_12.pkl").open("rb") as f:
        d = pickle.load(f)["args"]
    mean, std = float(d["mean"]), float(d["std"])
    assert np.isfinite(mean) and np.isfinite(std) and std > 0
    lower = -mean / std
    payload = torch.load(src, map_location="cpu", weights_only=True)
    if payload.get("meta", {}).get("train_only") is not True:
        raise ValueError("Synthetic artifact must be TRAIN-only.")
    if Path(payload["meta"]["data_dir"]).name != data_dir.name:
        raise ValueError("Synthetic file belongs to another city.")
    original_x, original_y = payload["x"].clone(), payload["y"].clone()
    if original_x.ndim != 4 or original_y.ndim != 4:
        raise ValueError("Expected 4D x/y tensors.")
    if not torch.isfinite(original_x).all() or not torch.isfinite(original_y).all():
        raise ValueError("Nonfinite tensors.")
    original_clock = original_x[..., 1:].clone()
    x = original_x.clone()
    y = original_y.clone()
    h_pre, y_pre = x[..., 0].clone(), y[..., 0].clone()
    x[..., 0] = x[..., 0].clamp_min(lower)
    y[..., 0] = y[..., 0].clamp_min(lower)
    assert torch.equal(x[..., 1:], original_clock)
    assert torch.all(x[..., 0] >= lower - 1e-6)
    assert torch.all(y[..., 0] >= lower - 1e-6)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    true_before = torch.cat((h_pre, y_pre), dim=1)
    true_after = torch.cat((x[..., 0], y[..., 0]), dim=1)
    def boundary(history, future):
        delta = (future[:, 0] - history[:, -1]).abs()
        return {"mean": float(delta.mean()), "p99": float(torch.quantile(delta.flatten(), .99))}
    # Inspect ORIGINAL target TRAIN clock values and actual original model indices.
    with (data_dir / "data_in_12_out_12.pkl").open("rb") as f:
        real = torch.as_tensor(pickle.load(f)["processed_data"], dtype=torch.float32)
    with (data_dir / "index_in_12_out_12.pkl").open("rb") as f:
        indices = pickle.load(f)["train"]
    real_week = torch.cat([real[a:b, 0, 2] for a,b,_ in indices])
    synthetic_week = x[:, :, 0, 2].reshape(-1)
    # Existing model_fine.TemporalEmbedding applies .long() without multiplying.
    actual_week_index_real = real_week.long()
    actual_week_index_synthetic = synthetic_week.long()
    stats = {
        "source": str(src), "source_sha256": sha256(src),
        "city": data_dir.name, "mean": mean, "std": std,
        "nonnegative_floor_normalized": lower,
        "history_clipped_fraction": float((h_pre < lower).float().mean()),
        "future_clipped_fraction": float((y_pre < lower).float().mean()),
        "history_before": summarize(h_pre), "history_after": summarize(x[..., 0]),
        "future_before": summarize(y_pre), "future_after": summarize(y[..., 0]),
        "boundary_before": boundary(h_pre, y_pre),
        "boundary_after": boundary(x[..., 0], y[..., 0]),
        "real_weekday_raw_unique": torch.unique(real_week).tolist(),
        "synthetic_weekday_raw_unique": torch.unique(synthetic_week).tolist(),
        "real_weekday_model_index_unique": torch.unique(actual_week_index_real).tolist(),
        "synthetic_weekday_model_index_unique": torch.unique(actual_week_index_synthetic).tolist(),
        "weekday_input_unchanged": bool(torch.equal(x[..., 2], original_x[..., 2])),
        "history_future_modified": bool(not torch.equal(true_before, true_after)),
        "sample_count": int(x.shape[0]),
    }
    payload["x"], payload["y"] = x, y
    payload["meta"] = dict(payload["meta"])
    payload["meta"]["repair"] = "nonnegative_flow_only"
    payload["meta"]["repair_source_sha256"] = stats["source_sha256"]
    payload["meta"]["scaler_floor"] = lower
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)
    stats["output_sha256"] = sha256(target)
    (target.parent / "repair_audit.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    # Explicit fail closed if we unexpectedly modified temporal covariates.
    if not stats["weekday_input_unchanged"]:
        raise RuntimeError("Clock changed during repair.")


if __name__ == "__main__":
    main()
