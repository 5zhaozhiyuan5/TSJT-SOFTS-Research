"""Diagnostic-rich RAMP experiments for target-city UrbanPG fine-tuning.

Run one arm at a time with --experiment A/B/C. The original personalized
fine-tuning runner is not modified. Validation MAE selects the checkpoint;
the test split is evaluated exactly once after training.
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import util
from model_pre import UrbanPG as PretrainUrbanPG
from model_fine_ramp import UrbanPGRAMPFT
from ramp_components import build_train_mode_bank
from ranger21 import Ranger
from train_fine_personalized import (
    add_numeric,
    finite_tensor,
    gradient_diagnostics,
    gpu_memory_mb,
    load_pretrained,
    make_logger,
    mean_dict,
    parameter_delta,
    parameter_snapshot,
    safe_json_dump,
    scalar,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="RAMP: retrieval-aware multi-scale low-rank prompt ablations"
    )
    parser.add_argument("--experiment", type=str, choices=["A", "B", "C"], required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data", type=str, default="CAD5_few_shot")
    parser.add_argument("--input_dim", type=int, default=3)
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--num_nodes", type=int, default=170)
    parser.add_argument("--input_len", type=int, default=12)
    parser.add_argument("--output_len", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--es_patience", type=int, default=100)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument(
        "--pretrained_weights_path",
        type=str,
        default="/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth",
    )
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ramp_hidden_dim", type=int, default=64)
    parser.add_argument("--ramp_rank", type=int, default=4)
    parser.add_argument("--ramp_topk", type=int, default=4)
    parser.add_argument("--ramp_temperature", type=float, default=0.2)
    parser.add_argument("--ramp_alpha_init", type=float, default=0.05)
    parser.add_argument(
        "--bank_exclusion_steps",
        type=int,
        default=12,
        help="Exclude train-bank windows whose history overlaps the query history.",
    )
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--log_first_n_batches", type=int, default=3)
    parser.add_argument("--print_model", action="store_true")
    return parser.parse_args()


class IndexedDataset(Dataset):
    """Return the original sample index so overlapping bank entries can be masked."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x, y, index


def resolve_data_args(args):
    original_name = args.data
    if args.data == "CAD5_few_shot":
        args.data = "./data/CAD5_few_shot"
        args.num_nodes = 211
    elif args.data == "CAD3_few_shot":
        args.data = "./data/CAD3_few_shot"
        args.num_nodes = 480
    return original_name


def load_split_starts(data_dir, input_len, output_len, split, expected_count):
    index_path = os.path.join(
        data_dir, "index_in_{}_out_{}.pkl".format(input_len, output_len)
    )
    if not os.path.isfile(index_path):
        raise FileNotFoundError("Few-shot index file not found: {}".format(index_path))
    with open(index_path, "rb") as handle:
        index = pickle.load(handle)
    starts = [int(row[0]) for row in index[split]]
    if len(starts) != expected_count:
        raise RuntimeError(
            "{} index/data mismatch: {} start indices vs {} dataset windows.".format(
                split, len(starts), expected_count
            )
        )
    return torch.as_tensor(starts, dtype=torch.long)


def make_indexed_loader(dataset, batch_size, num_workers, seed, pin_memory):
    generator = torch.Generator()
    generator.manual_seed(int(seed) + 101)
    return DataLoader(
        IndexedDataset(dataset),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
        persistent_workers=(num_workers > 0),
    )


def make_indexed_eval_loader(dataset, batch_size, num_workers, pin_memory):
    return DataLoader(
        IndexedDataset(dataset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )


def build_mode_bank(train_dataset, train_starts, device, logger):
    # Traffic channel only; no labels or future observations enter the bank.
    histories = np.stack(
        [np.asarray(window)[..., 0] for window in train_dataset.dataset_data],
        axis=0,
    ).astype(np.float32, copy=False)
    histories = torch.as_tensor(histories, dtype=torch.float32, device=device)
    starts = train_starts.to(device=device)
    mode_bank = build_train_mode_bank(histories, starts)
    logger.info(
        "[MODE_BANK] provenance=train_only | windows=%d | history_shape=%s | "
        "global_feature_dim=%d | multi_feature_dim=%d | labels_used=false | "
        "validation_test_used=false",
        histories.shape[0],
        tuple(histories.shape[1:]),
        mode_bank["global_values"].shape[-1],
        mode_bank["multi_values"].shape[-1],
    )
    return mode_bank, histories.shape[0]


def build_parameter_groups(model):
    groups = {
        "target_node_embedding": [],
        "target_time_embedding": [],
        "rpr_shared_embedding": [],
        "ramp_frequency_selector": [],
        "ramp_lowrank_prompt": [],
        "ramp_reliability_gate": [],
        "other_trainable": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("node_emb"):
            group = "target_node_embedding"
        elif name.startswith("t_emb"):
            group = "target_time_embedding"
        elif name.startswith("shared_embed"):
            group = "rpr_shared_embedding"
        elif name.startswith("ramp_prompt.freq_selectors"):
            group = "ramp_frequency_selector"
        elif (
            name.startswith("ramp_prompt.coeff_mlp")
            or name.startswith("ramp_prompt.prompt_basis")
        ):
            group = "ramp_lowrank_prompt"
        elif (
            name.startswith("ramp_prompt.gate_mlp")
            or name.startswith("ramp_prompt.alpha_raw")
        ):
            group = "ramp_reliability_gate"
        else:
            group = "other_trainable"
        groups[group].append((name, parameter))
    return groups


def build_model(args, device, logger):
    pretrained = PretrainUrbanPG(
        device,
        args.input_dim,
        args.channels,
        args.input_len,
        args.output_len,
    ).to(device)
    load_pretrained(
        pretrained,
        args.pretrained_weights_path,
        device,
        logger,
    )
    for parameter in pretrained.parameters():
        parameter.requires_grad = False

    model = UrbanPGRAMPFT(
        device=device,
        input_dim=args.input_dim,
        d_model=args.channels,
        num_nodes=args.num_nodes,
        input_len=args.input_len,
        output_len=args.output_len,
        dropout=0.1,
        model_p=pretrained,
        experiment=args.experiment,
        ramp_hidden_dim=args.ramp_hidden_dim,
        ramp_rank=args.ramp_rank,
        ramp_topk=args.ramp_topk,
        ramp_temperature=args.ramp_temperature,
        ramp_bank_exclusion_steps=args.bank_exclusion_steps,
        ramp_alpha_init=args.ramp_alpha_init,
    ).to(device)

    for module_name in ("conv", "st_module", "regression_layer"):
        for parameter in getattr(model, module_name).parameters():
            parameter.requires_grad = False

    groups = build_parameter_groups(model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters found.")

    logger.info(
        "[MODEL] experiment=%s | mode=%s | total_params=%d | trainable_params=%d | "
        "rank=%d | topk=%d | multiscale=%s | retrieval=%s",
        args.experiment,
        model.ramp_prompt.mode,
        sum(parameter.numel() for parameter in model.parameters()),
        sum(parameter.numel() for parameter in trainable),
        args.ramp_rank,
        args.ramp_topk,
        model.ramp_prompt.use_multiscale,
        model.ramp_prompt.use_retrieval,
    )
    for group_name, parameters in groups.items():
        logger.info(
            "[TRAINABLE_GROUP] %s | tensors=%d | params=%d",
            group_name,
            len(parameters),
            sum(parameter.numel() for _, parameter in parameters),
        )
    logger.info(
        "[FROZEN_CHECK] conv=%s | st_module=%s | regression_layer=%s",
        all(not p.requires_grad for p in model.conv.parameters()),
        all(not p.requires_grad for p in model.st_module.parameters()),
        all(not p.requires_grad for p in model.regression_layer.parameters()),
    )
    if args.print_model:
        logger.info("[MODEL_STRUCTURE]\\n%s", model)
    return model, groups, trainable


def train_one_epoch(
    model,
    train_loader,
    train_starts,
    mode_bank_size,
    scaler,
    optimizer,
    groups,
    device,
    args,
    epoch,
    logger,
    batch_jsonl_path,
):
    model.train()
    total_loss = 0.0
    total_samples = 0
    diagnostic_values = defaultdict(list)
    start_time = time.time()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with open(batch_jsonl_path, "a", encoding="utf-8") as batch_log:
        for batch_index, (x, y, sample_indices) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            sample_indices = sample_indices.to(device=device, dtype=torch.long)
            query_starts = train_starts[sample_indices]

            optimizer.zero_grad(set_to_none=True)
            prediction, auxiliary = model(
                x,
                training=True,
                return_aux=True,
                query_starts=query_starts,
            )
            prediction_real = scaler.inverse_transform(prediction)
            target_real = scaler.inverse_transform(y)
            loss = util.MAE_torch(prediction_real, target_real, 0.0)
            if not finite_tensor(loss):
                raise FloatingPointError(
                    "Non-finite loss at epoch={}, batch={}".format(epoch, batch_index)
                )
            loss.backward()

            grad_diag = gradient_diagnostics(groups)
            if grad_diag["all_trainable_grad_nonfinite"] > 0:
                raise FloatingPointError(
                    "Non-finite gradient at epoch={}, batch={}".format(epoch, batch_index)
                )
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            if args.grad_clip > 0:
                grad_pre = scalar(
                    torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                )
            else:
                grad_pre = math.sqrt(
                    sum(
                        float(parameter.grad.detach().float().square().sum().item())
                        for parameter in trainable
                        if parameter.grad is not None
                    )
                )
            grad_post = math.sqrt(
                sum(
                    float(parameter.grad.detach().float().square().sum().item())
                    for parameter in trainable
                    if parameter.grad is not None
                )
            )
            optimizer.step()

            batch_size = int(x.shape[0])
            total_samples += batch_size
            total_loss += scalar(loss) * batch_size

            ramp_diag = auxiliary["ramp_diagnostics"]
            batch_record = {
                "epoch": epoch,
                "batch": batch_index,
                "batch_size": batch_size,
                "train_mae_loss": scalar(loss),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "query_start_min": int(query_starts.min().item()),
                "query_start_max": int(query_starts.max().item()),
                "mode_bank_size": int(mode_bank_size),
                "grad_clip_pre_norm": grad_pre,
                "grad_clip_post_norm": grad_post,
                "traffic_mean": scalar(x[..., 0].mean()),
                "traffic_std": scalar(x[..., 0].std(unbiased=False)),
            }
            batch_record.update({key: scalar(value) for key, value in ramp_diag.items()})
            batch_record.update(grad_diag)
            add_numeric(diagnostic_values, ramp_diag)
            add_numeric(diagnostic_values, grad_diag)

            should_log = (
                batch_index < args.log_first_n_batches
                or (batch_index + 1) % max(args.log_interval, 1) == 0
                or batch_index + 1 == len(train_loader)
            )
            if should_log:
                allocated, peak = gpu_memory_mb(device)
                logger.info(
                    "[RAMP_BATCH] exp=%s epoch=%03d batch=%d/%d | loss=%.6f | "
                    "mask(full/recent/diff)=%.3f/%.3f/%.3f | gate=%.3f alpha=%.4f "
                    "delta=%.3e prompt_ratio=%.4f | retrieval(top1/conf/entropy)=%.3f/%.3f/%.3f "
                    "| excluded=%.3f valid_bank=%.1f | grad(freq/lowrank/gate)=%.3e/%.3e/%.3e "
                    "| clip(pre/post)=%.3e/%.3e | gpu=%.1f/%.1fMB",
                    args.experiment,
                    epoch,
                    batch_index + 1,
                    len(train_loader),
                    scalar(loss),
                    scalar(ramp_diag.get("ramp_full_mask_mean", 0.0)),
                    scalar(ramp_diag.get("ramp_recent_mask_mean", 0.0)),
                    scalar(ramp_diag.get("ramp_diff_mask_mean", 0.0)),
                    scalar(ramp_diag.get("ramp_gate_mean", 0.0)),
                    scalar(ramp_diag.get("ramp_alpha", 0.0)),
                    scalar(ramp_diag.get("ramp_delta_norm", 0.0)),
                    scalar(ramp_diag.get("ramp_prompt_ratio", 0.0)),
                    scalar(ramp_diag.get("ramp_retrieval_top1_similarity", 0.0)),
                    scalar(ramp_diag.get("ramp_retrieval_confidence", 0.0)),
                    scalar(ramp_diag.get("ramp_retrieval_entropy", 0.0)),
                    scalar(ramp_diag.get("ramp_retrieval_excluded_fraction", 0.0)),
                    scalar(ramp_diag.get("ramp_retrieval_valid_bank_mean", 0.0)),
                    grad_diag.get("ramp_frequency_selector_grad_norm", 0.0),
                    grad_diag.get("ramp_lowrank_prompt_grad_norm", 0.0),
                    grad_diag.get("ramp_reliability_gate_grad_norm", 0.0),
                    grad_pre,
                    grad_post,
                    allocated,
                    peak,
                )
            batch_log.write(json.dumps(batch_record, ensure_ascii=False) + "\n")
            if should_log:
                batch_log.flush()

    elapsed = time.time() - start_time
    result = {
        "train_loss": total_loss / max(total_samples, 1),
        "train_mae": total_loss / max(total_samples, 1),
        "train_samples_seen": total_samples,
        "train_seconds": elapsed,
        "train_batches": len(train_loader),
    }
    result.update(mean_dict(diagnostic_values))
    allocated, peak = gpu_memory_mb(device)
    result["gpu_allocated_mb"] = allocated
    result["gpu_peak_mb"] = peak
    return result


@torch.no_grad()
def evaluate_ramp(model, loader, split_starts, scaler, device, split_name, logger):
    """Evaluate while excluding train-bank histories overlapping each query."""
    model.eval()
    predictions = []
    labels = []
    batch_losses = []
    start_time = time.time()

    for x, y, sample_indices in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        sample_indices = sample_indices.to(device=device, dtype=torch.long)
        query_starts = split_starts[sample_indices]
        output = model(
            x,
            training=False,
            query_starts=query_starts,
        )
        prediction_real = scaler.inverse_transform(output)
        target_real = scaler.inverse_transform(y)
        batch_losses.append(
            scalar(util.MAE_torch(prediction_real, target_real, 0.0))
        )
        predictions.append(prediction_real.detach().cpu())
        labels.append(target_real.detach().cpu())

    if not predictions:
        raise RuntimeError("{} loader is empty.".format(split_name))
    prediction = torch.cat(predictions, dim=0)
    real = torch.cat(labels, dim=0)
    overall = util.metric(prediction, real)
    result = {
        split_name + "_mae": float(overall[0]),
        split_name + "_mape": float(overall[1]),
        split_name + "_rmse": float(overall[2]),
        split_name + "_wmape": float(overall[3]),
        split_name + "_loss": float(np.mean(batch_losses)),
        split_name + "_seconds": time.time() - start_time,
        split_name + "_samples": int(prediction.shape[0]),
    }
    horizon_records = []
    for horizon_index in range(prediction.shape[1]):
        metrics = util.metric(
            prediction[:, horizon_index],
            real[:, horizon_index],
        )
        horizon_records.append({
            "split": split_name,
            "horizon": horizon_index + 1,
            "mae": float(metrics[0]),
            "mape": float(metrics[1]),
            "rmse": float(metrics[2]),
            "wmape": float(metrics[3]),
        })
    logger.info(
        "[%s] MAE=%.6f | RMSE=%.6f | MAPE=%.6f | WMAPE=%.6f | "
        "samples=%d | seconds=%.2f",
        split_name.upper(),
        result[split_name + "_mae"],
        result[split_name + "_rmse"],
        result[split_name + "_mape"],
        result[split_name + "_wmape"],
        result[split_name + "_samples"],
        result[split_name + "_seconds"],
    )
    for record in horizon_records:
        logger.info(
            "[%s_HORIZON] h=%02d | MAE=%.6f | RMSE=%.6f | "
            "MAPE=%.6f | WMAPE=%.6f",
            split_name.upper(),
            record["horizon"],
            record["mae"],
            record["rmse"],
            record["mape"],
            record["wmape"],
        )
    return result, horizon_records


def build_diagnostic_summary(epoch_records, parameter_records, best_epoch, args, mode_bank_size):
    best_record = next(
        (row for row in epoch_records if int(row["epoch"]) == int(best_epoch)),
        {},
    )
    parameter_record = next(
        (row for row in parameter_records if int(row["epoch"]) == int(best_epoch)),
        {},
    )
    diagnostics = {
        "experiment": args.experiment,
        "mode": {"A": "multiscale_lowrank", "B": "retrieval_lowrank", "C": "ramp_full"}[args.experiment],
        "inspected_epoch": int(best_epoch),
        "train_only_mode_bank_size": int(mode_bank_size),
        "best_epoch_metrics": best_record,
        "best_epoch_parameter_updates": parameter_record,
        "warnings": [],
        "data_leakage_checks": {
            "mode_bank_source": (
                "target_train_history_only"
                if args.experiment in ("B", "C")
                else "not_used_in_experiment_A"
            ),
            "future_labels_in_bank": False,
            "validation_test_samples_in_bank": False,
            "all_split_query_overlap_exclusion_steps": int(args.bank_exclusion_steps),
        },
    }

    selector_grad = float(best_record.get("ramp_frequency_selector_grad_norm", 0.0))
    selector_delta = float(parameter_record.get("ramp_frequency_selector_delta_norm", 0.0))
    lowrank_grad = float(best_record.get("ramp_lowrank_prompt_grad_norm", 0.0))
    lowrank_delta = float(parameter_record.get("ramp_lowrank_prompt_delta_norm", 0.0))
    diagnostics["module_health"] = {
        "frequency_selector_gradient_norm": selector_grad,
        "frequency_selector_parameter_delta_norm": selector_delta,
        "lowrank_prompt_gradient_norm": lowrank_grad,
        "lowrank_prompt_parameter_delta_norm": lowrank_delta,
        "prompt_ratio": float(best_record.get("ramp_prompt_ratio", 0.0)),
        "gate_mean": float(best_record.get("ramp_gate_mean", 0.0)),
        "alpha": float(best_record.get("ramp_alpha", 0.0)),
    }
    if selector_grad < 1e-10 or selector_delta < 1e-10:
        diagnostics["warnings"].append(
            "Dynamic frequency selector has negligible gradient or parameter updates."
        )
    if lowrank_grad < 1e-10 or lowrank_delta < 1e-10:
        diagnostics["warnings"].append(
            "Low-rank prompt generator has negligible gradient or parameter updates."
        )

    if args.experiment in ("B", "C"):
        retrieval_conf = float(best_record.get("ramp_retrieval_confidence", 0.0))
        retrieval_top1 = float(best_record.get("ramp_retrieval_top1_similarity", 0.0))
        retrieval_entropy = float(best_record.get("ramp_retrieval_entropy", 0.0))
        diagnostics["retrieval_health"] = {
            "top1_similarity": retrieval_top1,
            "confidence": retrieval_conf,
            "normalized_entropy": retrieval_entropy,
            "excluded_fraction": float(
                best_record.get("ramp_retrieval_excluded_fraction", 0.0)
            ),
            "valid_bank_mean": float(
                best_record.get("ramp_retrieval_valid_bank_mean", 0.0)
            ),
            "top1_weight": float(
                best_record.get("ramp_retrieval_top1_weight", 0.0)
            ),
        }
        if retrieval_conf < 0.05:
            diagnostics["warnings"].append(
                "Retrieval confidence is very low; inspect descriptor quality and temperature."
            )
        if float(best_record.get("ramp_retrieval_valid_query_ratio", 0.0)) < 0.99:
            diagnostics["warnings"].append(
                "Some retrieval queries have no valid bank candidates after overlap exclusion."
            )

    if args.experiment in ("A", "C"):
        for key in (
            "ramp_recent_mask_mean",
            "ramp_diff_mask_mean",
            "ramp_recent_feature_norm",
            "ramp_diff_feature_norm",
        ):
            diagnostics["module_health"][key] = float(best_record.get(key, 0.0))
    return diagnostics


def main():
    args = parse_args()
    original_data_name = resolve_data_args(args)
    if args.input_len < 4:
        raise ValueError("input_len must be >= 4.")
    if args.bank_exclusion_steps < 0:
        raise ValueError("bank_exclusion_steps must be non-negative.")
    if args.ramp_rank <= 0 or args.ramp_rank > args.channels:
        raise ValueError("ramp_rank must be in [1, channels].")
    if args.ramp_topk <= 0 or args.ramp_temperature <= 0:
        raise ValueError("ramp_topk and ramp_temperature must be positive.")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = "urbanpg_ramp_{}_{}_seed{}_{}".format(
        original_data_name, args.experiment, args.seed, timestamp
    )
    run_dir = args.save_dir or os.path.join("./logs", run_name)
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        run_dir = run_dir + "_" + timestamp
    os.makedirs(run_dir, exist_ok=True)
    logger = make_logger(run_dir)

    def log_uncaught_exception(exc_type, exc_value, exc_traceback):
        logger.error(
            "[UNCAUGHT_EXCEPTION] type=%s value=%s",
            getattr(exc_type, "__name__", str(exc_type)),
            exc_value,
            exc_info=(exc_type, exc_value, exc_traceback),
        )
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = log_uncaught_exception
    set_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("[DEVICE_FALLBACK] CUDA unavailable; using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    config = vars(args).copy()
    config.update({
        "original_data_name": original_data_name,
        "resolved_data_dir": args.data,
        "run_dir": run_dir,
        "device_resolved": str(device),
        "experiment_mode": {
            "A": "multiscale_lowrank",
            "B": "retrieval_lowrank",
            "C": "ramp_full",
        }[args.experiment],
        "frequency_prompt_only_baseline_reused": True,
        "consistency_loss_enabled": False,
        "backbone_frozen": True,
        "stca_unchanged": True,
        "mode_bank_source": (
            "target_train_history_only"
            if args.experiment in ("B", "C")
            else "not_used_in_experiment_A"
        ),
    })
    safe_json_dump(os.path.join(run_dir, "config.json"), config)
    logger.info("[START] run_dir=%s", run_dir)
    logger.info("[CONFIG] %s", json.dumps(config, ensure_ascii=False))
    logger.info(
        "[ENV] python=%s | torch=%s | numpy=%s | cuda=%s | device=%s",
        sys.version.replace("\n", " "),
        torch.__version__,
        np.__version__,
        torch.cuda.is_available(),
        device,
    )
    if device.type == "cuda":
        logger.info(
            "[GPU] name=%s | total_memory=%.2fGB | capability=%s",
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3),
            torch.cuda.get_device_capability(device),
        )

    train_loader_raw, valid_loader_raw, test_loader_raw, scaler = util.load_data_with_dataloader(
        args.data,
        args.batch_size,
        args.input_len,
        args.output_len,
        args.batch_size,
        args.batch_size,
    )
    train_dataset = train_loader_raw.dataset
    valid_dataset = valid_loader_raw.dataset
    test_dataset = test_loader_raw.dataset
    train_starts = load_split_starts(
        args.data, args.input_len, args.output_len, "train", len(train_dataset)
    ).to(device)
    valid_starts = load_split_starts(
        args.data, args.input_len, args.output_len, "valid", len(valid_dataset)
    ).to(device)
    test_starts = load_split_starts(
        args.data, args.input_len, args.output_len, "test", len(test_dataset)
    ).to(device)
    train_loader = make_indexed_loader(
        train_dataset,
        args.batch_size,
        args.num_workers,
        args.seed,
        device.type == "cuda",
    )
    valid_loader = make_indexed_eval_loader(
        valid_dataset, args.batch_size, args.num_workers, device.type == "cuda"
    )
    test_loader = make_indexed_eval_loader(
        test_dataset, args.batch_size, args.num_workers, device.type == "cuda"
    )
    logger.info(
        "[DATA_SPLIT] train=%d | valid=%d | test=%d | nodes=%d | "
        "history=%d | horizon=%d | batch=%d",
        len(train_dataset),
        len(valid_dataset),
        len(test_dataset),
        args.num_nodes,
        args.input_len,
        args.output_len,
        args.batch_size,
    )
    logger.info(
        "[DATA_CHECK] train_start_min=%d | train_start_max=%d | "
        "valid_start_min=%d | test_start_min=%d | train_history_only_bank=true | "
        "labels_used_in_bank=false | overlapping_history_candidates_excluded=true",
        int(train_starts.min().item()),
        int(train_starts.max().item()),
        int(valid_starts.min().item()),
        int(test_starts.min().item()),
    )

    if args.experiment in ("B", "C"):
        mode_bank, mode_bank_size = build_mode_bank(
            train_dataset, train_starts, device, logger
        )
    else:
        mode_bank, mode_bank_size = None, 0
        logger.info(
            "[MODE_BANK] disabled for experiment A; retrieval is not part of this arm."
        )
    model, groups, trainable_params = build_model(args, device, logger)
    model.set_mode_bank(mode_bank)

    # Reset stochastic training streams after model initialization. All three
    # arms therefore start with identical node/time/RPR initialization and
    # identical train-sampler seed, while their RAMP parameters remain distinct.
    set_seed(args.seed)
    optimizer = Ranger(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    logger.info(
        "[OPTIMIZER] Ranger | lr=%g | weight_decay=%g | grad_clip=%g",
        args.learning_rate,
        args.weight_decay,
        args.grad_clip,
    )
    logger.info(
        "[RAMP_CONFIG] experiment=%s | mode=%s | rank=%d | topk=%d | "
        "temperature=%g | alpha_init=%g | overlap_exclusion_steps=%d | "
        "multi_scale=%s | retrieval=%s",
        args.experiment,
        model.ramp_prompt.mode,
        args.ramp_rank,
        args.ramp_topk,
        args.ramp_temperature,
        args.ramp_alpha_init,
        args.bank_exclusion_steps,
        model.ramp_prompt.use_multiscale,
        model.ramp_prompt.use_retrieval,
    )

    # Require the overlap mask to cover at least the complete input history
    # for train, validation, and test queries.
    if args.bank_exclusion_steps < args.input_len and model.ramp_prompt.use_retrieval:
        raise ValueError(
            "bank_exclusion_steps must be >= input_len to prevent overlapping-history retrieval."
        )

    batch_jsonl_path = os.path.join(run_dir, "batch_metrics.jsonl")
    epoch_records = []
    gradient_records = []
    parameter_records = []
    valid_horizon_records = []
    best_valid_mae = float("inf")
    best_epoch = -1
    no_improvement = 0
    training_start = time.time()

    for epoch in range(1, args.epochs + 1):
        before = parameter_snapshot(groups)
        train_result = train_one_epoch(
            model,
            train_loader,
            train_starts,
            mode_bank_size,
            scaler,
            optimizer,
            groups,
            device,
            args,
            epoch,
            logger,
            batch_jsonl_path,
        )
        valid_result, valid_horizons = evaluate_ramp(
            model, valid_loader, valid_starts, scaler, device, "valid", logger
        )

        epoch_record = {
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **train_result,
            **valid_result,
        }
        epoch_records.append(epoch_record)

        parameter_changes = parameter_delta(groups, before)
        parameter_changes["epoch"] = epoch
        parameter_records.append(parameter_changes)
        gradient_records.append({
            "epoch": epoch,
            **{
                key: value
                for key, value in train_result.items()
                if "grad_" in key or key == "all_trainable_grad_norm"
            },
        })
        for row in valid_horizons:
            valid_horizon_records.append({"epoch": epoch, **row})

        logger.info(
            "[RAMP_EPOCH] exp=%s epoch=%03d | train_mae=%.6f | valid_mae=%.6f "
            "valid_rmse=%.6f | gate=%.3f alpha=%.4f delta=%.3e ratio=%.4f "
            "| grad(freq/lowrank/gate)=%.3e/%.3e/%.3e "
            "| delta(freq/lowrank/gate)=%.3e/%.3e/%.3e | seconds=%.2f",
            args.experiment,
            epoch,
            train_result["train_mae"],
            valid_result["valid_mae"],
            valid_result["valid_rmse"],
            train_result.get("ramp_gate_mean", 0.0),
            train_result.get("ramp_alpha", 0.0),
            train_result.get("ramp_delta_norm", 0.0),
            train_result.get("ramp_prompt_ratio", 0.0),
            train_result.get("ramp_frequency_selector_grad_norm", 0.0),
            train_result.get("ramp_lowrank_prompt_grad_norm", 0.0),
            train_result.get("ramp_reliability_gate_grad_norm", 0.0),
            parameter_changes.get("ramp_frequency_selector_delta_norm", 0.0),
            parameter_changes.get("ramp_lowrank_prompt_delta_norm", 0.0),
            parameter_changes.get("ramp_reliability_gate_delta_norm", 0.0),
            train_result["train_seconds"],
        )

        pd.DataFrame(epoch_records).to_csv(
            os.path.join(run_dir, "epoch_metrics.csv"), index=False
        )
        pd.DataFrame(gradient_records).to_csv(
            os.path.join(run_dir, "gradient_diagnostics.csv"), index=False
        )
        pd.DataFrame(parameter_records).to_csv(
            os.path.join(run_dir, "parameter_updates.csv"), index=False
        )
        pd.DataFrame(valid_horizon_records).to_csv(
            os.path.join(run_dir, "valid_horizon_metrics.csv"), index=False
        )

        current_valid_mae = valid_result["valid_mae"]
        if current_valid_mae < best_valid_mae:
            best_valid_mae = current_valid_mae
            best_epoch = epoch
            no_improvement = 0
            checkpoint_path = os.path.join(run_dir, "best_model.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "valid_mae": best_valid_mae,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                },
                checkpoint_path,
            )
            logger.info(
                "[BEST_UPDATE] epoch=%d | valid_mae=%.6f | checkpoint=%s",
                best_epoch,
                best_valid_mae,
                checkpoint_path,
            )
        else:
            no_improvement += 1
            logger.info(
                "[EARLY_STOP_COUNTER] no_improvement=%d/%d",
                no_improvement,
                args.es_patience,
            )
        if no_improvement >= args.es_patience:
            logger.info("[EARLY_STOP] stop at epoch=%d", epoch)
            break

    total_training_seconds = time.time() - training_start
    checkpoint = torch.load(
        os.path.join(run_dir, "best_model.pth"),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(
        "[TRAINING_FINISHED] exp=%s | best_epoch=%d | best_valid_mae=%.6f | "
        "epochs=%d | total_seconds=%.2f",
        args.experiment,
        best_epoch,
        best_valid_mae,
        len(epoch_records),
        total_training_seconds,
    )

    # Test is evaluated once, after validation-based checkpoint selection.
    test_result, test_horizons = evaluate_ramp(
        model, test_loader, test_starts, scaler, device, "test", logger
    )
    pd.DataFrame(test_horizons).to_csv(
        os.path.join(run_dir, "test_horizon_metrics.csv"), index=False
    )
    diagnostics = build_diagnostic_summary(
        epoch_records,
        parameter_records,
        best_epoch,
        args,
        mode_bank_size,
    )
    safe_json_dump(
        os.path.join(run_dir, "diagnostic_summary.json"),
        diagnostics,
    )
    for warning in diagnostics["warnings"]:
        logger.warning("[RAMP_DIAGNOSTIC_FLAG] %s", warning)
    if not diagnostics["warnings"]:
        logger.info("[RAMP_DIAGNOSTIC_FLAG] No threshold-based warning at best epoch.")

    summary = {
        "experiment": args.experiment,
        "mode": config["experiment_mode"],
        "best_epoch": best_epoch,
        "best_valid_mae": best_valid_mae,
        "epochs_completed": len(epoch_records),
        "total_training_seconds": total_training_seconds,
        "test": test_result,
        "diagnostics": diagnostics,
        "config": config,
        "checkpoint": os.path.join(run_dir, "best_model.pth"),
    }
    safe_json_dump(os.path.join(run_dir, "summary.json"), summary)
    logger.info(
        "[RAMP_FINAL] exp=%s | best_epoch=%d | valid_mae=%.6f | "
        "test_mae=%.6f | test_rmse=%.6f | test_mape=%.6f | test_wmape=%.6f",
        args.experiment,
        best_epoch,
        best_valid_mae,
        test_result["test_mae"],
        test_result["test_rmse"],
        test_result["test_mape"],
        test_result["test_wmape"],
    )
    logger.info("[ARTIFACTS] logs/checkpoint saved under %s", run_dir)


if __name__ == "__main__":
    main()
