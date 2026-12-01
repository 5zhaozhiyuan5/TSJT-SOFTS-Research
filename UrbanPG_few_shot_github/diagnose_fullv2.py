"""Offline diagnostics for UrbanPG Full-V2.

This script does NOT train a model and does NOT read validation/test data.
It estimates the pattern-similarity threshold from the target-city training
split and, optionally, compares full-prompt vs dynamic-prompt representations
using an existing target fine-tuning checkpoint.

Example:
python diagnose_fullv2.py \
  --data CAD5_few_shot \
  --pretrained_weights_path /path/to/source/best_model.pth \
  --target_checkpoint /path/to/previous_full/best_model.pth \
  --output_dir ./diagnostics/fullv2_cad5_seed6666
"""
import argparse
import json
import os
import pickle
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import util
from model_pre import UrbanPG as PretrainUrbanPG
from model_fine_adapt import UrbanPGPersonalizedFT
from personalized_ft import make_weak_traffic_view


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="CAD5_few_shot")
    parser.add_argument("--input_dim", type=int, default=3)
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--input_len", type=int, default=12)
    parser.add_argument("--output_len", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--max_pattern_vectors", type=int, default=2048)
    parser.add_argument("--max_batches", type=int, default=32)
    parser.add_argument("--noise_std", type=float, default=0.02)
    parser.add_argument("--scale_std", type=float, default=0.01)
    parser.add_argument("--pretrained_weights_path", type=str, default=None)
    parser.add_argument("--target_checkpoint", type=str, default=None)
    parser.add_argument("--freq_hidden_dim", type=int, default=64)
    parser.add_argument("--freq_alpha_init", type=float, default=0.05)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_data_dir(data):
    if data == "CAD5_few_shot":
        return "./data/CAD5_few_shot"
    if data == "CAD3_few_shot":
        return "./data/CAD3_few_shot"
    return data


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError("Checkpoint does not contain a state dictionary.")


def load_state(path, device):
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("Checkpoint not found: {}".format(path))
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def rms(value):
    return float(value.detach().float().square().mean().sqrt().cpu().item())


def cosine_by_node(first, second):
    if first.shape != second.shape:
        raise ValueError(
            "Representation shapes differ: {} vs {}".format(
                tuple(first.shape), tuple(second.shape)
            )
        )
    first = first.squeeze(-1).permute(0, 2, 1).reshape(-1, first.shape[1])
    second = second.squeeze(-1).permute(0, 2, 1).reshape(-1, second.shape[1])
    return float(
        F.cosine_similarity(first.float(), second.float(), dim=-1)
        .mean().cpu().item()
    )


def collect_pattern_reservoir(loader, max_vectors, seed):
    rng = np.random.default_rng(seed)
    reservoir = None
    seen = 0
    valid_seen = 0

    for batch_index, (x, _) in enumerate(loader):
        traffic = x[..., 0].cpu().numpy().astype(np.float32, copy=False)
        # Convert [B, T-1, N] to one temporal-difference vector per
        # (window, node): [B, N, T-1]. Normalize along time, not across nodes.
        differences = np.diff(traffic, axis=1).transpose(0, 2, 1)
        differences = differences - differences.mean(axis=-1, keepdims=True)
        norms = np.linalg.norm(differences, axis=-1, keepdims=True)
        valid = norms.squeeze(-1) > 1e-6
        patterns = differences / np.maximum(norms, 1e-8)
        patterns = patterns.reshape(-1, patterns.shape[-1])
        valid = valid.reshape(-1)
        patterns = patterns[valid]
        valid_seen += int(patterns.shape[0])

        if reservoir is None:
            reservoir = np.empty(
                (max_vectors, patterns.shape[-1]), dtype=np.float32
            )

        for pattern in patterns:
            seen += 1
            if seen <= max_vectors:
                reservoir[seen - 1] = pattern
            else:
                replacement = int(rng.integers(0, seen))
                if replacement < max_vectors:
                    reservoir[replacement] = pattern

    if reservoir is None or seen < 2:
        raise RuntimeError("Not enough valid training traffic patterns.")

    count = min(seen, max_vectors)
    reservoir = reservoir[:count]
    similarities = np.clip(
        np.matmul(reservoir, reservoir.T), -1.0, 1.0
    )
    upper = similarities[np.triu_indices(count, k=1)]
    if upper.size == 0:
        raise RuntimeError("No off-diagonal pattern pairs were available.")

    quantiles = {
        "p50": float(np.quantile(upper, 0.50)),
        "p75": float(np.quantile(upper, 0.75)),
        "p90": float(np.quantile(upper, 0.90)),
        "p95": float(np.quantile(upper, 0.95)),
        "p99": float(np.quantile(upper, 0.99)),
    }
    return {
        "valid_pattern_count": int(valid_seen),
        "sampled_pattern_count": int(count),
        "sampled_pair_count": int(upper.size),
        "quantiles": quantiles,
        "recommended_threshold_p95": quantiles["p95"],
        "sampling": "deterministic reservoir sampling over training windows/nodes",
    }


def load_target_model(args, device, num_nodes):
    source_payload = load_state(args.pretrained_weights_path, device)
    source_state = extract_state_dict(source_payload)
    pre_model = PretrainUrbanPG(
        device,
        args.input_dim,
        args.channels,
        args.input_len,
        args.output_len,
    ).to(device)
    source_incompatible = pre_model.load_state_dict(source_state, strict=False)
    if source_incompatible.missing_keys:
        raise RuntimeError(
            "Source checkpoint is missing keys: {}".format(
                source_incompatible.missing_keys[:20]
            )
        )

    model = UrbanPGPersonalizedFT(
        device=device,
        input_dim=args.input_dim,
        d_model=args.channels,
        num_nodes=num_nodes,
        input_len=args.input_len,
        output_len=args.output_len,
        dropout=0.1,
        model_p=pre_model,
        use_freq_prompt=True,
        freq_hidden_dim=args.freq_hidden_dim,
        freq_alpha_init=args.freq_alpha_init,
    ).to(device)

    target_payload = load_state(args.target_checkpoint, device)
    target_state = extract_state_dict(target_payload)
    incompatible = model.load_state_dict(target_state, strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(
            "Target fine-tuning checkpoint is missing model keys: {}".format(
                incompatible.missing_keys[:20]
            )
        )
    if incompatible.unexpected_keys:
        print(
            "[WARN] target checkpoint has unexpected keys: {}".format(
                incompatible.unexpected_keys[:20]
            )
        )
    model.eval()
    return model, {
        "source_checkpoint": args.pretrained_weights_path,
        "target_checkpoint": args.target_checkpoint,
        "target_missing_keys": incompatible.missing_keys,
        "target_unexpected_keys": incompatible.unexpected_keys,
    }


@torch.no_grad()
def inspect_prompt_representations(model, loader, args, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + 314159)
    records = []

    for batch_index, (x, _) in enumerate(loader):
        if batch_index >= args.max_batches:
            break
        x = x.to(device, non_blocking=True)
        _, auxiliary = model(x, training=False, return_aux=True)

        weak_view = make_weak_traffic_view(
            x,
            noise_std=args.noise_std,
            scale_std=args.scale_std,
            generator=generator,
        )
        full_view_context = model.get_prompt_context(
            weak_view,
            node_emb_override=auxiliary["node_emb_used"],
            revin_stats=auxiliary.get("revin_stats"),
            include_node_prompt=True,
        )
        dynamic_view_context = model.get_prompt_context(
            weak_view,
            node_emb_override=auxiliary["node_emb_used"],
            revin_stats=auxiliary.get("revin_stats"),
            include_node_prompt=False,
        )

        components = auxiliary["prompt_component_diagnostics"]
        records.append({
            "batch": batch_index,
            "augmentation_relative_delta": float(
                (weak_view[..., 0] - x[..., 0]).float().norm().item()
                / (x[..., 0].float().norm().item() + 1e-8)
            ),
            "full_view_positive_cosine": cosine_by_node(
                auxiliary["prompt_context"], full_view_context
            ),
            "dynamic_view_positive_cosine": cosine_by_node(
                auxiliary["dynamic_prompt_context"], dynamic_view_context
            ),
            "traffic_rms": rms(auxiliary["normalized_traffic"]),
            "temporal_prompt_rms": rms(auxiliary["temporal_prompt"]),
            "node_prompt_rms": rms(auxiliary["node_prompt"]),
            "dynamic_context_rms": rms(auxiliary["dynamic_prompt_context"]),
            "full_context_rms": rms(auxiliary["prompt_context"]),
            "node_to_dynamic_ratio": float(
                components["prompt_node_to_dynamic_ratio"].cpu().item()
            ),
            "temporal_to_traffic_ratio": float(
                components["prompt_temporal_to_traffic_ratio"].cpu().item()
            ),
        })

    if not records:
        raise RuntimeError("No training batches were inspected.")
    frame = pd.DataFrame(records)
    summary = {}
    for column in frame.columns:
        if column == "batch":
            continue
        summary[column] = {
            "mean": float(frame[column].mean()),
            "std": float(frame[column].std(ddof=0)),
            "min": float(frame[column].min()),
            "max": float(frame[column].max()),
        }
    return frame, summary


def main():
    args = parse_args()
    if (args.pretrained_weights_path is None) != (args.target_checkpoint is None):
        raise ValueError(
            "Provide both --pretrained_weights_path and --target_checkpoint, or neither."
        )
    if args.max_pattern_vectors < 2:
        raise ValueError("--max_pattern_vectors must be at least 2.")
    if args.max_batches < 1:
        raise ValueError("--max_batches must be positive.")

    set_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    data_dir = resolve_data_dir(args.data)
    os.makedirs(args.output_dir, exist_ok=True)
    print("[DATA] loading training split only: {}".format(data_dir))

    data_path = os.path.join(
        data_dir,
        "data_in_{}_out_{}.pkl".format(args.input_len, args.output_len),
    )
    index_path = os.path.join(
        data_dir,
        "index_in_{}_out_{}.pkl".format(args.input_len, args.output_len),
    )
    with open(data_path, "rb") as handle:
        data_file = pickle.load(handle)
    with open(index_path, "rb") as handle:
        index = pickle.load(handle)

    # Construct only the training-window dataset. Validation and test indices
    # are deliberately not instantiated or iterated by this diagnostic.
    train_dataset = util.TrafficFlowDataset(
        data_file["processed_data"], index, "train"
    )
    sequential_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    first_x, _ = next(iter(sequential_loader))
    num_nodes = int(first_x.shape[2])

    pattern_report = collect_pattern_reservoir(
        sequential_loader,
        args.max_pattern_vectors,
        args.seed,
    )
    print(
        "[PATTERN] valid=%d sampled=%d pairs=%d P95=%.8f"
        % (
            pattern_report["valid_pattern_count"],
            pattern_report["sampled_pattern_count"],
            pattern_report["sampled_pair_count"],
            pattern_report["recommended_threshold_p95"],
        )
    )

    representation_report = None
    checkpoint_report = None
    if args.target_checkpoint is not None:
        model, checkpoint_report = load_target_model(args, device, num_nodes)
        representation_frame, representation_report = (
            inspect_prompt_representations(
                model, sequential_loader, args, device
            )
        )
        representation_frame.to_csv(
            os.path.join(args.output_dir, "representation_diagnostics.csv"),
            index=False,
        )
        print(
            "[REPRESENTATION] full_cos=%.8f dynamic_cos=%.8f "
            "node_to_dynamic=%.6f"
            % (
                representation_report["full_view_positive_cosine"]["mean"],
                representation_report["dynamic_view_positive_cosine"]["mean"],
                representation_report["node_to_dynamic_ratio"]["mean"],
            )
        )

    report = {
        "config": {
            "dataset_name": args.data,
            "resolved_data_dir": data_dir,
            "split_used": "train_only",
            "input_len": args.input_len,
            "output_len": args.output_len,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "max_pattern_vectors": args.max_pattern_vectors,
            "max_batches": args.max_batches,
            "noise_std": args.noise_std,
            "scale_std": args.scale_std,
            "device": str(device),
        },
        "pattern_similarity": pattern_report,
        "representation": representation_report,
        "checkpoints": checkpoint_report,
        "data_leakage_guard": (
            "Only training indices/windows were instantiated and iterated; validation/test indices were not used."
        ),
    }
    json_path = os.path.join(args.output_dir, "fullv2_diagnostic.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    pd.DataFrame([{
        "p50": pattern_report["quantiles"]["p50"],
        "p75": pattern_report["quantiles"]["p75"],
        "p90": pattern_report["quantiles"]["p90"],
        "p95": pattern_report["quantiles"]["p95"],
        "p99": pattern_report["quantiles"]["p99"],
        "recommended_threshold_p95": pattern_report["recommended_threshold_p95"],
        "valid_pattern_count": pattern_report["valid_pattern_count"],
        "sampled_pattern_count": pattern_report["sampled_pattern_count"],
        "sampled_pair_count": pattern_report["sampled_pair_count"],
    }]).to_csv(
        os.path.join(args.output_dir, "pattern_similarity_quantiles.csv"),
        index=False,
    )
    print("[SAVED] {}".format(json_path))
    print("[DONE] No model training was performed.")


if __name__ == "__main__":
    main()
