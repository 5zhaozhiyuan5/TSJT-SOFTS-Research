#!/usr/bin/env python3
"""Standalone FAF-AdaRho / OATS-TSIS experiments for UrbanPG few-shot transfer.

No changes are made to UrbanPG's forecasting backbone, STCA, RPR, prompt
parameterization, or source-pretrained checkpoint. Only the prompt optimizer's
training-window selection/augmentation policy changes.
"""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from experiments.urbanpg_faf_oats_v2_20261201.method_v2 import (
    append_jsonl, augment_traffic_joint, batch_from_dataset, build_urbanpg,
    compute_tsis, eval_sample_losses, evaluate_model, ExploreExploitCache,
    generator_quality, kmeans_labels, load_target_datasets, make_optimizer,
    make_validation_reference_split, physical_flow, per_sample_mae,
    prompt_delta, prompt_parameters, set_seed, split_generated_flow, virtual_step_probe,
    traffic_cluster_features, train_step, trainable_prompt_snapshot,
    TrafficDiffusion,
)

METHODS = {
    "faf": ("baseline", "rho", "adarho", "faf", "random_aug"),
    "oats": ("baseline", "sel_only", "static_gen", "online", "explore_only"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=("faf", "oats"), required=True)
    p.add_argument("--method", choices=sum((list(v) for v in METHODS.values()), []), required=True)
    p.add_argument("--data", default="CAD5_few_shot")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=6666)
    p.add_argument("--pretrained_weights_path", required=True)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--input_dim", type=int, default=3)
    p.add_argument("--channels", type=int, default=256)
    p.add_argument("--num_nodes", type=int, default=211)
    p.add_argument("--input_len", type=int, default=12)
    p.add_argument("--output_len", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--steps_per_epoch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--clip", type=float, default=5.0)
    # FAF / AdaRho
    p.add_argument("--candidate_size", type=int, default=64)
    p.add_argument("--target_fraction", type=float, default=0.25)
    p.add_argument("--reference_fraction", type=float, default=0.125)
    p.add_argument("--reference_pretrain_fraction", type=float, default=0.25)
    p.add_argument("--reference_pretrain_epochs", type=int, default=10)
    p.add_argument("--reference_lr_ratio", type=float, default=0.05)
    p.add_argument("--aug_weight", type=float, default=0.5)
    # OATS
    p.add_argument("--reference_windows", type=int, default=32)
    p.add_argument("--oats_candidate_size", type=int, default=32)
    p.add_argument("--oats_selected_size", type=int, default=16)
    p.add_argument("--epsilon", type=float, default=0.5)
    p.add_argument("--cache_beta", type=float, default=0.01)
    p.add_argument("--clusters", type=int, default=4)
    p.add_argument("--snr_threshold_db", type=float, default=3.0)
    p.add_argument("--generator_epochs", type=int, default=100)
    p.add_argument("--generator_patience", type=int, default=15)
    p.add_argument("--generator_hidden", type=int, default=64)
    p.add_argument("--generator_max_rank", type=int, default=32)
    p.add_argument("--ddim_steps", type=int, default=10)
    p.add_argument("--tsis_probe_every", type=int, default=100)
    p.add_argument("--save_every_epoch", action="store_true")
    return p.parse_args()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                     allow_nan=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)),
                          encoding="utf-8")


def sample_indices(rng, n, count, replace=False):
    return rng.choice(n, size=count, replace=replace).astype(np.int64).tolist()


def make_optimizer_for_reference(model, args):
    return make_optimizer(model, args.learning_rate * args.reference_lr_ratio, args.weight_decay)


def pretrain_reference(reference, train_dataset, scaler, device, args, out_dir, rng,
                       valid_dataset, val_ids):
    """Reference model starts from the same source checkpoint and sees 25% TRAIN only."""
    n_ref = max(1, int(round(len(train_dataset) * args.reference_pretrain_fraction)))
    ref_ids = sample_indices(rng, len(train_dataset), n_ref, replace=False)
    optimizer = make_optimizer_for_reference(reference, args)
    history = []
    for epoch in range(1, args.reference_pretrain_epochs + 1):
        rng.shuffle(ref_ids)
        losses = []
        for start in range(0, len(ref_ids), args.batch_size):
            ids = ref_ids[start:start + args.batch_size]
            x, y = batch_from_dataset(train_dataset, ids, device)
            row = train_step(reference, optimizer, x, y, scaler, clip=args.clip)
            losses.append(row["loss"])
        val_metrics = evaluate_model(reference, valid_dataset, val_ids, scaler, device)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                  "reference_validation_mae": val_metrics["mae"],
                  "reference_validation_rmse": val_metrics["rmse"],
                  "reference_validation_horizon_mae": val_metrics["horizon_mae"],
                  "reference_pretrain_windows": n_ref}
        history.append(record)
        append_jsonl(Path(out_dir) / "reference_pretrain.jsonl", record)
    return optimizer, {"reference_pretrain_windows": n_ref,
                       "reference_pretrain_epochs": args.reference_pretrain_epochs,
                       "reference_pretrain_loss_last": history[-1]["train_loss"],
                       "reference_validation_mae_last": history[-1]["reference_validation_mae"]}


def _save_best(model, path, epoch, val_metrics, best_val):
    if val_metrics["mae"] < best_val:
        torch.save(model.state_dict(), path)
        return True
    return False


def finish_run(model, test_dataset, test_ids, scaler, device, out_dir,
               best_epoch, best_val, epochs, elapsed, peak_bytes, extra=None):
    best_path = Path(out_dir) / "best_model.pth"
    if not best_path.exists():
        raise RuntimeError("No validation-selected checkpoint was saved.")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test = evaluate_model(model, test_dataset, test_ids, scaler, device)
    summary = {
        "status": "complete", "best_epoch": int(best_epoch),
        "best_validation_mae": float(best_val), "test_mae": test["mae"],
        "test_rmse": test["rmse"], "test_horizon_mae": test["horizon_mae"],
        "test_short_mae": test["short_mae"], "test_medium_mae": test["medium_mae"],
        "test_long_mae": test["long_mae"], "epochs": int(epochs),
        "training_seconds": float(elapsed), "cuda_peak_allocated_bytes": int(peak_bytes),
    }
    if extra:
        summary.update(extra)
    write_json(Path(out_dir) / "final_summary.json", summary)
    return summary


def run_faf(args, train_ds, valid_ds, test_ds, scaler, val_ids, test_ids, device, out_dir):
    rng = np.random.default_rng(args.seed + 101)
    model = build_urbanpg(args, device)
    optimizer = make_optimizer(model, args.learning_rate, args.weight_decay)
    use_reference = args.method in ("rho", "adarho", "faf")
    adaptive_reference = args.method in ("adarho", "faf")
    reference = copy.deepcopy(model).to(device) if use_reference else None
    reference_optimizer = None
    ref_info = {}
    if reference is not None:
        reference_optimizer, ref_info = pretrain_reference(
            reference, train_ds, scaler, device, args, out_dir, rng, valid_ds, val_ids
        )

    n_target = max(1, int(round(args.candidate_size * args.target_fraction)))
    n_ref = max(1, int(round(args.candidate_size * args.reference_fraction)))
    if n_target + n_ref >= args.candidate_size:
        raise ValueError("FAF target + reference fractions must leave at least one unused candidate.")
    best_val, best_epoch, stale = float("inf"), 0, 0
    step_global = 0
    train_seconds = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.epochs + 1):
        before = trainable_prompt_snapshot(model)
        epoch_rows = []
        t0 = time.time()
        for step in range(args.steps_per_epoch):
            step_global += 1
            if args.method in ("baseline", "random_aug"):
                real_ids = sample_indices(rng, len(train_ds), args.batch_size, replace=True)
                x, y = batch_from_dataset(train_ds, real_ids, device)
                if args.method == "random_aug":
                    ax, ay, aug_info = augment_traffic_joint(x, y, scaler, seed=args.seed + step_global)
                    xx, yy = torch.cat([x, ax], dim=0), torch.cat([y, ay], dim=0)
                    weights = torch.cat([torch.ones(len(x), device=device),
                                         torch.full((len(ax),), args.aug_weight, device=device)])
                    row = train_step(model, optimizer, xx, yy, scaler, args.clip, weights)
                    row.update(aug_info)
                else:
                    row = train_step(model, optimizer, x, y, scaler, args.clip)
                diag = {"selection": "random", "selected_real": len(x)}
            else:
                candidate_ids = sample_indices(rng, len(train_ds), args.candidate_size, replace=False)
                cx, cy = batch_from_dataset(train_ds, candidate_ids, device)
                target_loss = eval_sample_losses(model, cx, cy, scaler)
                ref_loss = eval_sample_losses(reference, cx, cy, scaler)
                rho = target_loss - ref_loss
                order = torch.argsort(rho, descending=True)
                target_pos = order[:n_target]
                ref_pos = order[n_target:n_target + n_ref]
                cutoff = float(rho[target_pos[-1]])
                tx, ty = cx[target_pos], cy[target_pos]
                xx, yy = tx, ty
                weights = None
                aug_diag = {}
                accepted = 0
                if args.method == "faf":
                    ax, ay, aug_diag = augment_traffic_joint(
                        tx, ty, scaler, seed=args.seed + 900000 + step_global
                    )
                    aug_target = eval_sample_losses(model, ax, ay, scaler)
                    aug_reference = eval_sample_losses(reference, ax, ay, scaler)
                    aug_rho = aug_target - aug_reference
                    ref_limit = torch.quantile(ref_loss, 0.90)
                    keep = (aug_rho >= cutoff) & (aug_reference <= ref_limit)
                    accepted = int(keep.sum())
                    if accepted:
                        xx = torch.cat([tx, ax[keep]], dim=0)
                        yy = torch.cat([ty, ay[keep]], dim=0)
                        weights = torch.cat([
                            torch.ones(len(tx), device=device),
                            torch.full((accepted,), args.aug_weight, device=device)
                        ])
                row = train_step(model, optimizer, xx, yy, scaler, args.clip, weights)
                # Reference update uses the next-best REAL samples only; never augmented.
                if adaptive_reference:
                    rx, ry = cx[ref_pos], cy[ref_pos]
                    ref_row = train_step(reference, reference_optimizer, rx, ry, scaler, args.clip)
                else:
                    ref_row = {}
                diag = {
                    "selection": "reducible_loss", "candidate_size": args.candidate_size,
                    "target_selected": int(len(tx)), "reference_selected": int(len(ref_pos)),
                    "rho_mean": float(rho.mean()), "rho_std": float(rho.std(unbiased=False)),
                    "rho_positive_fraction": float((rho > 0).float().mean()),
                    "rho_min": float(rho.min()), "rho_p10": float(torch.quantile(rho, .1)),
                    "rho_median": float(rho.median()), "rho_p90": float(torch.quantile(rho, .9)),
                    "rho_max": float(rho.max()), "rho_target_cutoff": cutoff,
                    "target_loss_mean": float(target_loss.mean()),
                    "reference_loss_mean": float(ref_loss.mean()),
                    "reference_update_loss": ref_row.get("loss"),
                    "reference_updated": bool(adaptive_reference),
                    "augmentation_candidates": int(n_target if args.method == "faf" else 0),
                    "augmentation_accepted": accepted,
                    "augmentation_acceptance": accepted / max(n_target, 1),
                    **aug_diag,
                }
            row.update({"epoch": epoch, "step": step + 1, "global_step": step_global,
                        "method": args.method, **diag})
            epoch_rows.append(row)
            append_jsonl(Path(out_dir) / "step_metrics.jsonl", row)

        train_seconds += time.time() - t0
        val = evaluate_model(model, valid_ds, val_ids, scaler, device)
        delta = prompt_delta(before, model)
        rho_epoch_values = [r["rho_positive_fraction"] for r in epoch_rows if "rho_positive_fraction" in r]
        epoch_record = {
            "epoch": epoch, "method": args.method, "validation_mae": val["mae"],
            "validation_rmse": val["rmse"], "validation_horizon_mae": val["horizon_mae"],
            "prompt_delta_l2": delta,
            "mean_train_loss": float(np.mean([r["loss"] for r in epoch_rows])),
            "mean_rho_positive_fraction": float(np.mean(rho_epoch_values)) if rho_epoch_values else None,
            "mean_aug_acceptance": float(np.mean([r.get("augmentation_acceptance", 0.0) for r in epoch_rows])),
            "reference_pretrain": ref_info,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        }
        append_jsonl(Path(out_dir) / "epoch_metrics.jsonl", epoch_record)
        if val["mae"] < best_val:
            previous = best_val
            best_val, best_epoch, stale = val["mae"], epoch, 0
            torch.save(model.state_dict(), Path(out_dir) / "best_model.pth")
            append_jsonl(Path(out_dir) / "checkpoint_events.jsonl", {
                "epoch": epoch, "previous_best_validation_mae": None if not math.isfinite(previous) else previous,
                "new_best_validation_mae": best_val, "prompt_delta_l2": delta
            })
        else:
            stale += 1
        print(f"[FAF:{args.method}] epoch={epoch} val_mae={val['mae']:.6f} "
              f"best={best_val:.6f} stale={stale}", flush=True)
        if stale >= args.patience and epoch >= 50:
            break

    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return finish_run(model, test_ds, test_ids, scaler, device, out_dir,
                      best_epoch, best_val, epoch, train_seconds, peak, ref_info)


def save_generator(generator, path):
    torch.save({
        "model": generator.model.state_dict(),
        "pca": generator.pca.state_dict(),
        "betas": generator.betas.detach().cpu(),
        "fit_info": generator.fit_info,
        "latent_dim": generator.model.latent_dim,
        "n_classes": generator.model.n_classes,
        "hidden": generator.model.hidden,
    }, path)


def load_generator(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    from experiments.urbanpg_faf_oats_v2_20261201.method_v2 import (
        GuidedTrafficUNet, TrafficPCA, TrafficDiffusion
    )
    pca = TrafficPCA.from_state_dict(ckpt["pca"])
    model = GuidedTrafficUNet(ckpt["latent_dim"], ckpt["n_classes"], ckpt["hidden"]).to(device)
    model.load_state_dict(ckpt["model"])
    obj = TrafficDiffusion(model, pca, ckpt["betas"], device)
    obj.fit_info = ckpt.get("fit_info", {})
    return obj


def make_oats_generator(args, train_ds, scaler, labels, out_dir, device):
    path = Path(out_dir).parent / "generator" / "traffic_diffusion.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return load_generator(path, device)
    print("[OATS] training target-city conditional diffusion generator", flush=True)
    gen = TrafficDiffusion.fit(
        train_ds, scaler, labels, device, seed=args.seed,
        epochs=args.generator_epochs, batch_size=64,
        hidden=args.generator_hidden, max_rank=args.generator_max_rank,
        patience=args.generator_patience
    )
    save_generator(gen, path)
    write_json(path.parent / "generator_fit.json", gen.fit_info)
    return gen


def score_train_set_once(model, train_ds, scaler, ref_x, ref_y, labels, device, args):
    """Initial static TSIS ranking; used only by the static-generation ablation."""
    scores_all, ids_all = [], []
    for start in range(0, len(train_ds), args.oats_candidate_size):
        ids = list(range(start, min(start + args.oats_candidate_size, len(train_ds))))
        x, y = batch_from_dataset(train_ds, ids, device)
        scores, info = compute_tsis(model, x, y, ref_x, ref_y, scaler, args.snr_threshold_db)
        scores_all.extend(scores.detach().cpu().tolist())
        ids_all.extend(ids)
    scores = np.asarray(scores_all, dtype=np.float64)
    finite = np.isfinite(scores)
    if finite.any():
        order = np.argsort(-np.where(finite, scores, -np.inf))
    else:
        order = np.arange(len(train_ds))
    return order.tolist(), scores


def generate_guided(generator, x, y, labels, scaler, device, args, jump_q95):
    guide_flow = physical_flow(x, y, scaler)
    gen_flow = generator.sample(guide_flow, labels.to(device), ddim_steps=args.ddim_steps)
    accepted, quality = generator_quality(gen_flow, jump_q95)
    if accepted.any():
        keep = torch.nonzero(accepted, as_tuple=False).flatten()
        gx, gy = split_generated_flow(gen_flow[keep], x[keep], scaler)
    else:
        keep = torch.empty(0, dtype=torch.long, device=device)
        gx, gy = x[:0], y[:0]
    quality.update({
        "generator_generated": int(len(gen_flow)),
        "generator_accepted": int(len(keep)),
        "generator_rejected": int(len(gen_flow) - len(keep)),
        "generator_physical_min": float(torch.nan_to_num(gen_flow).min()),
        "generator_physical_max": float(torch.nan_to_num(gen_flow).max()),
    })
    return gx, gy, keep, quality


def train_oats(args, train_ds, valid_ds, test_ds, scaler, ref_x, ref_y,
               val_ids, test_ids, device, out_dir):
    from experiments.urbanpg_faf_oats_v2_20261201.method_v2 import (
        GuidedTrafficUNet, TrafficDiffusion
    )
    rng = np.random.default_rng(args.seed + 202)
    features = traffic_cluster_features(train_ds, scaler)
    labels_np, centers = kmeans_labels(features, args.clusters, args.seed)
    cache = ExploreExploitCache(labels_np, beta=args.cache_beta)
    generator = None
    if args.method in ("online", "explore_only", "static_gen"):
        generator = make_oats_generator(args, train_ds, scaler, labels_np, out_dir, device)

    # Empirical TRAIN-only boundary reference for generated-sequence quality checks.
    jumps = []
    for i in range(len(train_ds)):
        x, y = train_ds[i]
        flow = physical_flow(torch.as_tensor(x).float().unsqueeze(0),
                             torch.as_tensor(y).float().unsqueeze(0), scaler)[0]
        jumps.append(float((flow[12] - flow[11]).abs().mean()))
    jump_q95 = float(np.quantile(jumps, .95))

    model = build_urbanpg(args, device)
    optimizer = make_optimizer(model, args.learning_rate, args.weight_decay)
    best_val, best_epoch, stale = float("inf"), 0, 0
    train_seconds = 0.0
    step_global = 0
    static_real_ids, static_x, static_y = None, None, None
    if args.method == "static_gen":
        order, initial_scores = score_train_set_once(
            model, train_ds, scaler, ref_x, ref_y, labels_np, device, args
        )
        static_real_ids = order[:max(args.oats_selected_size, 64)]
        sx, sy = batch_from_dataset(train_ds, static_real_ids, device)
        slabels = torch.as_tensor(labels_np[static_real_ids], device=device, dtype=torch.long)
        static_x, static_y, _, static_q = generate_guided(
            generator, sx, sy, slabels, scaler, device, args, jump_q95
        )
        if len(static_x) == 0:
            raise RuntimeError("Static OATS generator produced no quality-passing samples.")
        finite_initial = initial_scores[np.isfinite(initial_scores)]
        write_json(Path(out_dir) / "static_pool_audit.json", {
            "selected_real_pool": len(static_real_ids), "synthetic_pool": len(static_x),
            "initial_tsis_mean": float(finite_initial.mean()) if len(finite_initial) else None,
            "initial_tsis_std": float(finite_initial.std()) if len(finite_initial) else None,
            "initial_tsis_finite_count": int(len(finite_initial)), **static_q,
        })

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        before = trainable_prompt_snapshot(model)
        epoch_rows = []
        t0 = time.time()
        for step in range(args.steps_per_epoch):
            step_global += 1
            if args.method == "baseline":
                real_ids = sample_indices(rng, len(train_ds), args.oats_selected_size, replace=True)
                hx, hy = batch_from_dataset(train_ds, real_ids, device)
                gx, gy = hx[:0], hy[:0]
                mode = "random"
                selection_diag = {"selection": "uniform_random"}
                quality = {}
            elif args.method == "static_gen":
                real_ids = rng.choice(static_real_ids, size=args.oats_selected_size, replace=True).tolist()
                syn_ids = torch.as_tensor(
                    rng.choice(len(static_x), size=args.oats_selected_size, replace=True),
                    device=device, dtype=torch.long
                )
                hx, hy = batch_from_dataset(train_ds, real_ids, device)
                gx, gy = static_x[syn_ids], static_y[syn_ids]
                mode = "static"
                selection_diag = {"static_real_pool_size": len(static_real_ids),
                                  "static_synthetic_pool_size": len(static_x)}
                quality = {}
            elif args.method == "sel_only" or (args.method == "explore_only") or (
                args.method == "online" and rng.random() < args.epsilon
            ):
                candidate_ids = sample_indices(rng, len(train_ds), args.oats_candidate_size, replace=False)
                cx, cy = batch_from_dataset(train_ds, candidate_ids, device)
                scores, info = compute_tsis(
                    model, cx, cy, ref_x, ref_y, scaler, args.snr_threshold_db
                )
                cache.update(candidate_ids, scores)
                finite = torch.isfinite(scores)
                if finite.any():
                    order = torch.argsort(scores, descending=True)
                else:
                    # If all windows fail the SNR proxy, retain the highest raw
                    # influence windows and explicitly record the fallback.
                    raw = info["raw_tsis"]
                    order = torch.argsort(raw, descending=True)
                take = order[:args.oats_selected_size]
                hx, hy = cx[take], cy[take]
                real_ids = [candidate_ids[int(i)] for i in take.detach().cpu().tolist()]
                mode = "explore"
                selection_diag = {
                    "candidate_size": len(candidate_ids),
                    "snr_valid_fraction": float(info["snr_valid"].float().mean()),
                    "tsis_mean": float(info["raw_tsis"].mean()),
                    "tsis_std": float(info["raw_tsis"].std(unbiased=False)),
                    "tsis_positive_fraction": float((info["raw_tsis"] > 0).float().mean()),
                    "tsis_min": float(info["raw_tsis"].min()),
                    "tsis_p10": float(torch.quantile(info["raw_tsis"], .1)),
                    "tsis_median": float(info["raw_tsis"].median()),
                    "tsis_p90": float(torch.quantile(info["raw_tsis"], .9)),
                    "tsis_max": float(info["raw_tsis"].max()),
                    "gradient_impl_ref": info["gradient_impl_ref"],
                    "gradient_impl_sample": info["gradient_impl_sample"],
                    "reference_grad_norm": info["reference_grad_norm"],
                    "cluster_phi": cache.phi.tolist(),
                    "cluster_sizes": cache.sizes.tolist(),
                    "cluster_updates": cache.updates.tolist(),
                    "snr_fallback": bool(not finite.any()),
                }
                if args.method != "sel_only" and args.tsis_probe_every > 0 and step_global % args.tsis_probe_every == 0:
                    top_pos = torch.argsort(info["raw_tsis"], descending=True)[:2].detach().cpu().tolist()
                    random_pos = rng.choice(len(candidate_ids), size=min(2, len(candidate_ids)), replace=False).tolist()
                    probe_pos = list(dict.fromkeys(top_pos + random_pos))
                    probe_pairs = [
                        (candidate_ids[j], tuple(g[j].detach() for g in info["sample_gradients"]))
                        for j in probe_pos
                    ]
                    base_ref_loss, probe_rows = virtual_step_probe(
                        model, ref_x, ref_y, scaler, None, probe_pairs, args.learning_rate
                    )
                    predicted, actual = [], []
                    for probe_row, local_j in zip(probe_rows, probe_pos):
                        pred_drop = float(args.learning_rate * info["raw_tsis"][local_j])
                        probe_row["predicted_ref_loss_drop"] = pred_drop
                        probe_row["candidate_local_index"] = int(local_j)
                        predicted.append(pred_drop)
                        actual.append(float(probe_row["actual_ref_loss_drop"]))
                    corr = float(np.corrcoef(predicted, actual)[0, 1]) if len(predicted) > 1 and np.std(predicted) > 0 and np.std(actual) > 0 else None
                    selection_diag.update({
                        "tsis_virtual_probe_base_ref_loss": base_ref_loss,
                        "tsis_virtual_probe_rows": probe_rows,
                        "tsis_virtual_probe_pred_actual_corr": corr,
                    })
                if args.method == "sel_only":
                    gx, gy, quality = hx[:0], hy[:0], {}
                else:
                    cls = torch.as_tensor(labels_np[real_ids], device=device, dtype=torch.long)
                    gx, gy, _, quality = generate_guided(
                        generator, hx, hy, cls, scaler, device, args, jump_q95
                    )
            else:
                real_ids, chosen_cluster, probs = cache.sample(
                    args.oats_selected_size, rng
                )
                hx, hy = batch_from_dataset(train_ds, real_ids.tolist(), device)
                cls = torch.as_tensor(labels_np[real_ids], device=device, dtype=torch.long)
                gx, gy, _, quality = generate_guided(
                    generator, hx, hy, cls, scaler, device, args, jump_q95
                )
                mode = "exploit"
                selection_diag = {
                    "chosen_cluster": int(chosen_cluster),
                    "cluster_probabilities": probs.tolist(),
                    "cluster_phi": cache.phi.tolist(),
                    "cluster_sizes": cache.sizes.tolist(),
                    "cluster_updates": cache.updates.tolist(),
                }

            if len(gx):
                train_x = torch.cat([hx, gx], dim=0)
                train_y = torch.cat([hy, gy], dim=0)
            else:
                train_x, train_y = hx, hy
            row = train_step(model, optimizer, train_x, train_y, scaler, args.clip)
            row.update({
                "epoch": epoch, "step": step + 1, "global_step": step_global,
                "method": args.method, "selection_mode": mode,
                "real_selected": int(len(hx)), "synthetic_used": int(len(gx)),
                "optimizer_batch_size": int(len(train_x)),
                **selection_diag, **quality,
            })
            epoch_rows.append(row)
            append_jsonl(Path(out_dir) / "step_metrics.jsonl", row)

        train_seconds += time.time() - t0
        val = evaluate_model(model, valid_ds, val_ids, scaler, device)
        delta = prompt_delta(before, model)
        epoch_record = {
            "epoch": epoch, "method": args.method, "validation_mae": val["mae"],
            "validation_rmse": val["rmse"], "validation_horizon_mae": val["horizon_mae"],
            "prompt_delta_l2": delta,
            "mean_train_loss": float(np.mean([r["loss"] for r in epoch_rows])),
            "explore_steps": int(sum(r["selection_mode"] == "explore" for r in epoch_rows)),
            "exploit_steps": int(sum(r["selection_mode"] == "exploit" for r in epoch_rows)),
            "mean_synthetic_used": float(np.mean([r.get("synthetic_used", 0) for r in epoch_rows])),
            "mean_generator_acceptance": float(np.mean([r.get("generator_acceptance_rate", 0.0) for r in epoch_rows])),
            "cluster_phi": cache.phi.tolist(),
            "cluster_sizes": cache.sizes.tolist(),
            "generator_fit": ({k: v for k, v in generator.fit_info.items() if k != "generator_history"} if generator else {}),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        }
        append_jsonl(Path(out_dir) / "epoch_metrics.jsonl", epoch_record)
        if val["mae"] < best_val:
            previous = best_val
            best_val, best_epoch, stale = val["mae"], epoch, 0
            torch.save(model.state_dict(), Path(out_dir) / "best_model.pth")
            append_jsonl(Path(out_dir) / "checkpoint_events.jsonl", {
                "epoch": epoch, "previous_best_validation_mae": None if not math.isfinite(previous) else previous,
                "new_best_validation_mae": best_val, "prompt_delta_l2": delta
            })
        else:
            stale += 1
        print(f"[OATS:{args.method}] epoch={epoch} val_mae={val['mae']:.6f} "
              f"best={best_val:.6f} stale={stale}", flush=True)
        if stale >= args.patience and epoch >= 50:
            break

    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return finish_run(model, test_ds, test_ids, scaler, device, out_dir,
                      best_epoch, best_val, epoch, train_seconds, peak, {
        "cluster_count": int(len(cache.sizes)), "cluster_sizes": cache.sizes.tolist(),
        "cluster_phi_final": cache.phi.tolist(), "snr_threshold_db": args.snr_threshold_db,
        "epsilon": args.epsilon, "cache_beta": args.cache_beta,
        "generator_fit": ({k: v for k, v in generator.fit_info.items() if k != "generator_history"} if generator else {}),
    })


def main():
    args = parse_args()
    if args.method not in METHODS[args.family]:
        raise ValueError(f"{args.method} is not a {args.family.upper()} method. Valid: {METHODS[args.family]}")
    if not Path(args.pretrained_weights_path).is_file():
        raise FileNotFoundError(args.pretrained_weights_path)
    if args.family == "oats" and args.method in ("online", "explore_only", "static_gen") and not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA requested but unavailable.")
    set_seed(args.seed)
    device = torch.device(args.device)
    train_ds, valid_ds, test_ds, scaler = load_target_datasets(args)
    ref_ids, val_ids = make_validation_reference_split(valid_ds, args.reference_windows, args.seed)
    test_ids = list(range(len(test_ds)))
    ref_x, ref_y = batch_from_dataset(valid_ds, ref_ids, device)

    if args.output_dir is None:
        args.output_dir = f"experiments/urbanpg_faf_oats_v2_20261201/outputs/{args.family.upper()}/{args.data}/seed{args.seed}/{args.method}"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "family": args.family, "method": args.method, "city": args.data,
        "seed": args.seed, "train_windows": len(train_ds),
        "validation_windows_original": len(valid_ds),
        "oats_reference_windows": len(ref_ids),
        "checkpoint_validation_windows": len(val_ids),
        "test_windows": len(test_ds),
        "reference_indices_sha1": __import__("hashlib").sha1(",".join(map(str, ref_ids)).encode()).hexdigest(),
        "source_checkpoint": str(Path(args.pretrained_weights_path).resolve()),
        "source_checkpoint_sha256": __import__("hashlib").sha256(Path(args.pretrained_weights_path).read_bytes()).hexdigest(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and device.type == "cuda" else None,
        "args": vars(args),
        "protocol": "UrbanPG source backbone frozen; only node_emb/shared_embed/t_emb are optimized",
        "test_used_for_selection": False,
    }
    write_json(out_dir / "run_manifest.json", manifest)
    write_json(out_dir / "data_split.json", {
        "oats_reference_validation_indices": ref_ids,
        "checkpoint_validation_indices": val_ids,
        "test_indices": "all official test windows; used once after best validation checkpoint",
    })
    data_audit = {
        "train_windows": len(train_ds), "valid_windows_original": len(valid_ds),
        "oats_reference_windows": len(ref_ids), "validation_for_checkpoint": len(val_ids),
        "test_windows": len(test_ds), "scaler_mean": float(scaler.mean),
        "scaler_std": float(scaler.std), "num_nodes": args.num_nodes,
        "trainable_prompt_parameters": sum(p.numel() for _, p in prompt_parameters(build_urbanpg(args, device))),
    }
    write_json(out_dir / "data_audit.json", data_audit)
    print("[protocol]", json.dumps({k: manifest[k] for k in (
        "family", "method", "city", "seed", "train_windows",
        "oats_reference_windows", "checkpoint_validation_windows", "test_windows"
    )}), flush=True)

    if args.family == "faf":
        result = run_faf(args, train_ds, valid_ds, test_ds, scaler, val_ids, test_ids, device, out_dir)
    else:
        result = train_oats(args, train_ds, valid_ds, test_ds, scaler, ref_x, ref_y,
                            val_ids, test_ids, device, out_dir)
    print("[FINAL]", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
