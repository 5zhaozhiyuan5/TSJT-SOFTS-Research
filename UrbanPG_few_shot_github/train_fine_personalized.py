"""UrbanPG personalized target-city fine-tuning with diagnostic-rich logging.

The original train_fine.py is intentionally left unchanged. This entry point
selects checkpoints using validation MAE only and evaluates the test split once
after training, avoiding test-set leakage during model selection.
"""
import argparse
import json
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
import pandas as pd

import util
from model_pre import UrbanPG as PretrainUrbanPG
from model_fine_adapt import UrbanPGPersonalizedFT
from personalized_ft import (
    make_weak_traffic_view,
    traffic_pattern_aware_consistency_loss,
)
from ranger21 import Ranger


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data", type=str, default="CAD5_few_shot")
    parser.add_argument("--input_dim", type=int, default=3)
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--num_nodes", type=int, default=170)
    parser.add_argument("--input_len", type=int, default=12)
    parser.add_argument("--output_len", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--es_patience", type=int, default=100)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument(
        "--pretrained_weights_path",
        type=str,
        default="./logs/2025-07-09-15:55:06-pre_train/best_model.pth",
    )
    parser.add_argument("--save_dir", type=str, default=None)

    # Frequency prompt and consistency are enabled by default. Calibration
    # adapters are opt-in so historical runs remain unchanged.
    parser.add_argument("--no_freq_prompt", action="store_true")
    parser.add_argument("--no_consistency", action="store_true")
    parser.add_argument("--use_revin_adapter", action="store_true")
    parser.add_argument("--use_output_calibration", action="store_true")
    parser.add_argument("--use_history_adapter", action="store_true")
    parser.add_argument("--history_adapter_hidden_dim", type=int, default=32)
    parser.add_argument("--use_regression_lora", action="store_true")
    parser.add_argument("--regression_lora_rank", type=int, default=4)
    parser.add_argument("--regression_lora_alpha", type=float, default=4.0)
    parser.add_argument("--regression_lora_l2", type=float, default=0.1)
    parser.add_argument(
        "--regression_lora_horizon_smoothness", type=float, default=0.1
    )
    parser.add_argument("--ema_personalization", action="store_true")
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--history_adapter_l2", type=float, default=0.1)
    parser.add_argument(
        "--history_adapter_horizon_smoothness", type=float, default=0.1
    )
    parser.add_argument("--calibration_l2", type=float, default=0.1)
    parser.add_argument(
        "--calibration_horizon_smoothness", type=float, default=0.1
    )
    parser.add_argument("--lambda_cons", type=float, default=0.05)
    parser.add_argument("--freq_hidden_dim", type=int, default=64)
    parser.add_argument("--freq_alpha_init", type=float, default=0.05)

    parser.add_argument("--max_cons_nodes", type=int, default=16)
    parser.add_argument("--similarity_threshold", type=float, default=0.85)
    parser.add_argument(
        "--consistency_representation",
        choices=("full_prompt", "dynamic_prompt"),
        default="full_prompt",
        help="Use the original full prompt or remove static node prompt for consistency.",
    )
    parser.add_argument(
        "--similarity_threshold_file",
        type=str,
        default=None,
        help="Training-split-only diagnostic JSON; dynamic_prompt mode reads its P95 threshold.",
    )
    parser.add_argument(
        "--independent_rng_streams",
        action="store_true",
        help="Separate DataLoader, RPR, augmentation, and node-sampling random streams.",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--nce_weight", type=float, default=0.1)
    parser.add_argument("--noise_std", type=float, default=0.02)
    parser.add_argument("--scale_std", type=float, default=0.01)
    parser.add_argument(
        "--late_horizon_boost",
        type=float,
        default=0.0,
        help=(
            "Linearly increase supervised horizon weights from 1 to "
            "1+boost, then normalize their mean to 1."
        ),
    )
    parser.add_argument(
        "--rmse_loss_weight",
        type=float,
        default=0.0,
        help=(
            "Mix this fraction of the masked RMSE objective into "
            "personalized fine-tuning loss."
        ),
    )

    parser.add_argument(
        "--log_interval",
        type=int,
        default=10,
        help="Print and persist a detailed batch record every N batches.",
    )
    parser.add_argument(
        "--log_first_n_batches",
        type=int,
        default=3,
        help="Always log the first N batches of each epoch.",
    )
    parser.add_argument("--print_model", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_logger(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    logger = logging.getLogger("urbanpg_personalized")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(
        os.path.join(run_dir, "run.log"), encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def scalar(value):
    if torch.is_tensor(value):
        return float(value.detach().float().cpu().item())
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    return float(value)


def personalized_supervised_loss(prediction, target, args):
    """Masked MAE/RMSE loss with optional late-horizon emphasis.

    With both options at their defaults this returns the original UrbanPG
    masked MAE exactly. The optional objective is intended to test the
    observed growth in CA-D5 forecast error at later horizons.
    """
    base_mae = util.MAE_torch(prediction, target, 0.0)
    base_rmse = util.RMSE_torch(prediction, target, 0.0)
    if args.late_horizon_boost == 0.0 and args.rmse_loss_weight == 0.0:
        return base_mae, {
            "supervised_mae_unweighted": base_mae,
            "supervised_rmse_unweighted": base_rmse,
            "supervised_mae_weighted": base_mae,
            "supervised_rmse_weighted": base_rmse,
            "loss_horizon_weight_first": 1.0,
            "loss_horizon_weight_last": 1.0,
        }

    error = prediction - target
    clean_target = torch.where(
        torch.abs(target) < 1e-4, torch.zeros_like(target), target
    )
    mask = ~torch.isclose(
        clean_target,
        torch.tensor(0.0, device=target.device, dtype=target.dtype),
        atol=5e-5,
        rtol=0.0,
    )
    mask = mask.to(dtype=error.dtype)
    mask = mask / mask.mean().clamp_min(1e-12)
    mask = torch.where(torch.isfinite(mask), mask, torch.zeros_like(mask))

    horizon_count = int(error.shape[1])
    horizon_weights = torch.linspace(
        1.0,
        1.0 + args.late_horizon_boost,
        steps=horizon_count,
        device=error.device,
        dtype=error.dtype,
    )
    horizon_weights = horizon_weights / horizon_weights.mean().clamp_min(1e-12)
    weight_shape = [1] * error.ndim
    weight_shape[1] = horizon_count
    horizon_weights = horizon_weights.view(weight_shape)

    weighted_mae = (error.abs() * mask * horizon_weights).mean()
    weighted_rmse = torch.sqrt(
        (error.square() * mask * horizon_weights).mean().clamp_min(0.0)
    )
    rmse_weight = args.rmse_loss_weight
    loss = (1.0 - rmse_weight) * weighted_mae + rmse_weight * weighted_rmse
    return loss, {
        "supervised_mae_unweighted": base_mae,
        "supervised_rmse_unweighted": base_rmse,
        "supervised_mae_weighted": weighted_mae,
        "supervised_rmse_weighted": weighted_rmse,
        "loss_horizon_weight_first": horizon_weights.reshape(-1)[0],
        "loss_horizon_weight_last": horizon_weights.reshape(-1)[-1],
    }


def finite_tensor(tensor):
    return bool(torch.isfinite(tensor.detach()).all().item())


def parameter_groups(model):
    groups = {
        "target_node_embedding": [],
        "target_time_embedding": [],
        "frequency_prompt": [],
        "rpr_shared_embedding": [],
        "revin_adapter": [],
        "output_calibration": [],
        "history_adapter": [],
        "regression_lora": [],
        "other_trainable": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("node_emb"):
            groups["target_node_embedding"].append((name, param))
        elif name.startswith("t_emb"):
            groups["target_time_embedding"].append((name, param))
        elif name.startswith("freq_prompt"):
            groups["frequency_prompt"].append((name, param))
        elif name.startswith("shared_embed"):
            groups["rpr_shared_embedding"].append((name, param))
        elif name.startswith("revin_adapter"):
            groups["revin_adapter"].append((name, param))
        elif name.startswith("output_calibration"):
            groups["output_calibration"].append((name, param))
        elif name.startswith("history_adapter"):
            groups["history_adapter"].append((name, param))
        elif name.startswith("regression_lora"):
            groups["regression_lora"].append((name, param))
        else:
            groups["other_trainable"].append((name, param))
    return groups


def parameter_snapshot(groups):
    return {
        group_name: {
            name: param.detach().float().clone()
            for name, param in params
        }
        for group_name, params in groups.items()
    }


def initialize_parameter_ema(model):
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


@torch.no_grad()
def update_parameter_ema(model, ema_state, decay):
    for name, param in model.named_parameters():
        if param.requires_grad:
            ema_state[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)


@torch.no_grad()
def swap_in_ema_parameters(model, ema_state):
    live_state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            live_state[name] = param.detach().clone()
            param.copy_(ema_state[name])
    return live_state


@torch.no_grad()
def restore_live_parameters(model, live_state):
    for name, param in model.named_parameters():
        if name in live_state:
            param.copy_(live_state[name])


def parameter_delta(groups, before):
    result = {}
    for group_name, params in groups.items():
        squared_delta = 0.0
        squared_before = 0.0
        changed = 0
        count = 0
        for name, param in params:
            old = before[group_name][name]
            current = param.detach().float()
            delta = current - old
            squared_delta += float(delta.square().sum().item())
            squared_before += float(old.square().sum().item())
            changed += int(torch.count_nonzero(delta).item() > 0)
            count += 1
        delta_norm = math.sqrt(squared_delta)
        before_norm = math.sqrt(squared_before)
        result[group_name + "_delta_norm"] = delta_norm
        result[group_name + "_relative_delta"] = delta_norm / (before_norm + 1e-12)
        result[group_name + "_tensors_changed"] = changed
        result[group_name + "_tensor_count"] = count
    return result


def gradient_diagnostics(groups):
    result = {}
    all_squared = 0.0
    all_params = 0
    all_missing = 0
    all_nonfinite = 0
    for group_name, params in groups.items():
        squared = 0.0
        present = 0
        missing = 0
        zero = 0
        nonfinite = 0
        for _, param in params:
            all_params += 1
            if param.grad is None:
                missing += 1
                all_missing += 1
                continue
            grad = param.grad.detach()
            present += 1
            if not finite_tensor(grad):
                nonfinite += 1
                all_nonfinite += 1
                continue
            norm_sq = float(grad.float().square().sum().item())
            squared += norm_sq
            all_squared += norm_sq
            if norm_sq == 0.0:
                zero += 1
        result[group_name + "_grad_norm"] = math.sqrt(squared)
        result[group_name + "_grad_tensors"] = present
        result[group_name + "_grad_missing"] = missing
        result[group_name + "_grad_zero"] = zero
        result[group_name + "_grad_nonfinite"] = nonfinite
    result["all_trainable_grad_norm"] = math.sqrt(all_squared)
    result["all_trainable_tensors"] = all_params
    result["all_trainable_grad_missing"] = all_missing
    result["all_trainable_grad_nonfinite"] = all_nonfinite
    return result


def add_numeric(target, source):
    for key, value in source.items():
        if torch.is_tensor(value):
            target[key].append(scalar(value))
        elif isinstance(value, (int, float, np.integer, np.floating)):
            target[key].append(float(value))


def mean_dict(values):
    return {key: float(np.mean(items)) for key, items in values.items() if items}


def gpu_memory_mb(device):
    if device.type != "cuda":
        return 0.0, 0.0
    return (
        torch.cuda.memory_allocated(device) / (1024.0 ** 2),
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    )


def total_gradient_norm(parameters):
    norms = [
        param.grad.detach().float().norm(2)
        for param in parameters
        if param.grad is not None
    ]
    if not norms:
        return 0.0
    return float(torch.stack(norms).norm(2).item())


def safe_json_dump(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)


def load_pretrained(pre_model, checkpoint_path, device, logger):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            "Pretrained checkpoint not found: {}".format(checkpoint_path)
        )
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("Pretrained checkpoint must contain a state dict.")
    incompatible = pre_model.load_state_dict(checkpoint, strict=False)
    loaded = len(checkpoint) - len(incompatible.unexpected_keys)
    logger.info(
        "[CHECKPOINT] path=%s | checkpoint_keys=%d | loaded_estimate=%d | "
        "missing_keys=%d | unexpected_keys=%d",
        checkpoint_path,
        len(checkpoint),
        loaded,
        len(incompatible.missing_keys),
        len(incompatible.unexpected_keys),
    )
    if incompatible.missing_keys:
        logger.info(
            "[CHECKPOINT_MISSING_KEYS] %s",
            incompatible.missing_keys[:30],
        )
    if incompatible.unexpected_keys:
        logger.info(
            "[CHECKPOINT_UNEXPECTED_KEYS] %s",
            incompatible.unexpected_keys[:30],
        )
    if loaded <= 0:
        raise RuntimeError("No pretrained parameters were loaded; aborting.")
    return incompatible


def build_model(args, device, logger):
    pre_model = PretrainUrbanPG(
        device,
        args.input_dim,
        args.channels,
        args.input_len,
        args.output_len,
    ).to(device)
    load_pretrained(
        pre_model, args.pretrained_weights_path, device, logger
    )
    for param in pre_model.parameters():
        param.requires_grad = False

    model = UrbanPGPersonalizedFT(
        device=device,
        input_dim=args.input_dim,
        d_model=args.channels,
        num_nodes=args.num_nodes,
        input_len=args.input_len,
        output_len=args.output_len,
        dropout=0.1,
        model_p=pre_model,
        use_freq_prompt=not args.no_freq_prompt,
        freq_hidden_dim=args.freq_hidden_dim,
        freq_alpha_init=args.freq_alpha_init,
        use_revin_adapter=args.use_revin_adapter,
        use_output_calibration=args.use_output_calibration,
        use_history_adapter=args.use_history_adapter,
        history_adapter_hidden_dim=args.history_adapter_hidden_dim,
        use_regression_lora=args.use_regression_lora,
        regression_lora_rank=args.regression_lora_rank,
        regression_lora_alpha=args.regression_lora_alpha,
    ).to(device)

    # Keep the pretrained general backbone frozen. Target prompts and enabled
    # personalization adapters remain trainable.
    for module_name in ("conv", "st_module", "regression_layer"):
        module = getattr(model, module_name)
        for param in module.parameters():
            param.requires_grad = False

    groups = parameter_groups(model)
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters found.")
    logger.info(
        "[MODEL] total_params=%d | trainable_params=%d | "
        "freq_prompt=%s | consistency=%s | revin=%s | "
        "output_calibration=%s | history_adapter=%s | regression_lora=%s",
        sum(param.numel() for param in model.parameters()),
        sum(param.numel() for param in trainable),
        not args.no_freq_prompt,
        not args.no_consistency,
        args.use_revin_adapter,
        args.use_output_calibration,
        args.use_history_adapter,
        args.use_regression_lora,
    )
    for group_name, params in groups.items():
        logger.info(
            "[TRAINABLE_GROUP] %s | tensors=%d | params=%d",
            group_name,
            len(params),
            sum(param.numel() for _, param in params),
        )
    logger.info(
        "[FROZEN_CHECK] conv=%s | st_module=%s | regression_layer=%s",
        all(not p.requires_grad for p in model.conv.parameters()),
        all(not p.requires_grad for p in model.st_module.parameters()),
        all(not p.requires_grad for p in model.regression_layer.parameters()),
    )
    if model.output_calibration is not None:
        logger.info(
            "[OUTPUT_CALIBRATION_TRAINABLE] params=%d | max_log_scale=%g | max_bias=%g",
            sum(param.numel() for param in model.output_calibration.parameters()),
            model.output_calibration.max_log_scale,
            model.output_calibration.max_bias,
        )
    if model.history_adapter is not None:
        logger.info(
            "[HISTORY_ADAPTER_TRAINABLE] params=%d | hidden_dim=%d | max_correction=%g",
            sum(param.numel() for param in model.history_adapter.parameters()),
            args.history_adapter_hidden_dim,
            model.history_adapter.max_correction,
        )
    if model.regression_lora is not None:
        logger.info(
            "[REGRESSION_LORA_TRAINABLE] params=%d | hidden_dim=%d | rank=%d | alpha=%g | scale=%g",
            sum(param.numel() for param in model.regression_lora.parameters()),
            model.regression_lora.hidden_dim,
            model.regression_lora.rank,
            model.regression_lora.alpha,
            model.regression_lora.scale,
        )
    if args.print_model:
        logger.info("[MODEL_STRUCTURE]\n%s", model)
    return pre_model, model, groups, trainable


def maybe_prepare_data_name(args):
    original_name = args.data
    if args.data == "CAD5_few_shot":
        args.data = "./data/CAD5_few_shot"
        args.num_nodes = 211
    elif args.data == "CAD3_few_shot":
        args.data = "./data/CAD3_few_shot"
        args.num_nodes = 480
    return original_name


def batch_data_summary(train_loader, valid_loader, test_loader, scaler, args, logger):
    logger.info(
        "[DATA_SPLIT] train_windows=%d | valid_windows=%d | test_windows=%d",
        len(train_loader.dataset),
        len(valid_loader.dataset),
        len(test_loader.dataset),
    )
    logger.info(
        "[DATA_CONFIG] data=%s | nodes=%d | input_len=%d | output_len=%d | "
        "batch_size=%d | input_dim=%d",
        args.data,
        args.num_nodes,
        args.input_len,
        args.output_len,
        args.batch_size,
        args.input_dim,
    )
    logger.info(
        "[SCALER] mean=%s | std=%s",
        getattr(scaler, "mean", "unknown"),
        getattr(scaler, "std", "unknown"),
    )
    first = next(iter(train_loader))
    x, y = first
    logger.info(
        "[BATCH_SHAPE] x=%s | y=%s | x_dtype=%s | y_dtype=%s",
        tuple(x.shape),
        tuple(y.shape),
        x.dtype,
        y.dtype,
    )
    logger.info(
        "[TRAFFIC_STATS] min=%.6f | max=%.6f | mean=%.6f | std=%.6f | "
        "nan=%d | inf=%d",
        scalar(x[..., 0].min()),
        scalar(x[..., 0].max()),
        scalar(x[..., 0].mean()),
        scalar(x[..., 0].std(unbiased=False)),
        int(torch.isnan(x).sum().item()),
        int(torch.isinf(x).sum().item()),
    )
    if x.shape[-1] >= 3:
        logger.info(
            "[CALENDAR_STATS] tod_min=%.6f | tod_max=%.6f | "
            "dow_min=%.6f | dow_max=%.6f",
            scalar(x[..., 1].min()),
            scalar(x[..., 1].max()),
            scalar(x[..., 2].min()),
            scalar(x[..., 2].max()),
        )
    if y.shape[1] != args.output_len or y.shape[2] != args.num_nodes:
        raise ValueError(
            "Label shape mismatch: y={}, expected horizon={}, nodes={}".format(
                tuple(y.shape), args.output_len, args.num_nodes
            )
        )


def train_one_epoch(
    model,
    train_loader,
    scaler,
    optimizer,
    groups,
    device,
    args,
    epoch,
    logger,
    batch_jsonl_path,
    ema_state=None,
    augmentation_generator=None,
    consistency_sampling_generator=None,
):
    model.train()
    batch_records = []
    diagnostic_values = defaultdict(list)
    total_samples = 0
    total_supervised = 0.0
    total_consistency = 0.0
    total_calibration_regularization = 0.0
    total_history_adapter_regularization = 0.0
    total_regression_lora_regularization = 0.0
    total_loss = 0.0
    start_time = time.time()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with open(batch_jsonl_path, "a", encoding="utf-8") as batch_log:
        for batch_index, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            prediction, auxiliary = model(
                x, training=True, return_aux=True
            )
            real = y
            prediction_real = scaler.inverse_transform(prediction)
            real_values = scaler.inverse_transform(real)
            supervised_loss, supervised_diag = personalized_supervised_loss(
                prediction_real, real_values, args
            )

            consistency_loss = prediction.new_zeros(())
            consistency_diag = {}
            augmentation_rel_delta = 0.0
            if not args.no_consistency:
                view = make_weak_traffic_view(
                    x,
                    noise_std=args.noise_std,
                    scale_std=args.scale_std,
                    generator=augmentation_generator,
                )
                augmentation_rel_delta = scalar(
                    (view[..., 0] - x[..., 0]).float().norm()
                    / (x[..., 0].float().norm() + 1e-8)
                )
                use_dynamic_context = (
                    args.consistency_representation == "dynamic_prompt"
                )
                consistency_anchor = (
                    auxiliary["dynamic_prompt_context"]
                    if use_dynamic_context
                    else auxiliary["prompt_context"]
                )
                context_view = model.get_prompt_context(
                    view,
                    node_emb_override=auxiliary["node_emb_used"],
                    revin_stats=auxiliary.get("revin_stats"),
                    include_node_prompt=not use_dynamic_context,
                )
                consistency_loss, consistency_diag = (
                    traffic_pattern_aware_consistency_loss(
                        consistency_anchor,
                        context_view,
                        x[..., 0],
                        max_nodes=args.max_cons_nodes,
                        similarity_threshold=args.similarity_threshold,
                        temperature=args.temperature,
                        nce_weight=args.nce_weight,
                        sampling_generator=consistency_sampling_generator,
                    )
                )

            calibration_l2_term = prediction.new_zeros(())
            calibration_smoothness_term = prediction.new_zeros(())
            calibration_penalty = prediction.new_zeros(())
            if model.output_calibration is not None:
                (
                    calibration_l2_term,
                    calibration_smoothness_term,
                ) = model.output_calibration.regularization_terms()
                calibration_penalty = (
                    args.calibration_l2 * calibration_l2_term
                    + args.calibration_horizon_smoothness
                    * calibration_smoothness_term
                )

            history_adapter_l2_term = prediction.new_zeros(())
            history_adapter_smoothness_term = prediction.new_zeros(())
            history_adapter_penalty = prediction.new_zeros(())
            if model.history_adapter is not None:
                history_adapter_l2_term, history_adapter_smoothness_term = (
                    model.history_adapter.regularization_terms(
                        auxiliary["history_adapter_correction"]
                    )
                )
                history_adapter_penalty = (
                    args.history_adapter_l2 * history_adapter_l2_term
                    + args.history_adapter_horizon_smoothness
                    * history_adapter_smoothness_term
                )

            regression_lora_l2_term = prediction.new_zeros(())
            regression_lora_smoothness_term = prediction.new_zeros(())
            regression_lora_penalty = prediction.new_zeros(())
            if model.regression_lora is not None:
                (
                    regression_lora_l2_term,
                    regression_lora_smoothness_term,
                ) = model.regression_lora.regularization_terms(
                    auxiliary["regression_lora_correction"]
                )
                regression_lora_penalty = (
                    args.regression_lora_l2 * regression_lora_l2_term
                    + args.regression_lora_horizon_smoothness
                    * regression_lora_smoothness_term
                )

            total_batch_loss = (
                supervised_loss
                + args.lambda_cons * consistency_loss
                + calibration_penalty
                + history_adapter_penalty
                + regression_lora_penalty
            )
            if not finite_tensor(total_batch_loss):
                raise FloatingPointError(
                    "Non-finite loss at epoch={}, batch={}".format(
                        epoch, batch_index
                    )
                )
            total_batch_loss.backward()

            grad_diag = gradient_diagnostics(groups)
            if grad_diag["all_trainable_grad_nonfinite"] > 0:
                raise FloatingPointError(
                    "Non-finite gradient at epoch={}, batch={}".format(
                        epoch, batch_index
                    )
                )
            trainable_now = [p for p in model.parameters() if p.requires_grad]
            if args.grad_clip > 0:
                grad_clip_pre_norm = scalar(
                    torch.nn.utils.clip_grad_norm_(
                        trainable_now,
                        args.grad_clip,
                    )
                )
            else:
                grad_clip_pre_norm = total_gradient_norm(trainable_now)
            grad_clip_post_norm = total_gradient_norm(trainable_now)
            optimizer.step()
            if ema_state is not None:
                update_parameter_ema(model, ema_state, args.ema_decay)

            batch_size = int(x.shape[0])
            total_samples += batch_size
            total_supervised += scalar(supervised_loss) * batch_size
            total_consistency += scalar(consistency_loss) * batch_size
            total_calibration_regularization += (
                scalar(calibration_penalty) * batch_size
            )
            total_history_adapter_regularization += (
                scalar(history_adapter_penalty) * batch_size
            )
            total_regression_lora_regularization += (
                scalar(regression_lora_penalty) * batch_size
            )
            total_loss += scalar(total_batch_loss) * batch_size

            batch_record = {
                "epoch": epoch,
                "batch": batch_index,
                "batch_size": batch_size,
                "supervised_loss": scalar(supervised_loss),
                "consistency_loss": scalar(consistency_loss),
                "calibration_l2": scalar(calibration_l2_term),
                "calibration_horizon_smoothness": scalar(
                    calibration_smoothness_term
                ),
                "calibration_penalty": scalar(calibration_penalty),
                "history_adapter_l2": scalar(history_adapter_l2_term),
                "history_adapter_horizon_smoothness": scalar(
                    history_adapter_smoothness_term
                ),
                "history_adapter_penalty": scalar(history_adapter_penalty),
                "regression_lora_l2": scalar(regression_lora_l2_term),
                "regression_lora_horizon_smoothness": scalar(
                    regression_lora_smoothness_term
                ),
                "regression_lora_penalty": scalar(regression_lora_penalty),
                "total_loss": scalar(total_batch_loss),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "traffic_input_mean": scalar(x[..., 0].mean()),
                "traffic_input_std": scalar(x[..., 0].std(unbiased=False)),
                "augmentation_relative_delta": augmentation_rel_delta,
                "grad_clip_pre_norm": grad_clip_pre_norm,
                "grad_clip_post_norm": grad_clip_post_norm,
            }
            batch_record.update(
                {key: scalar(value) for key, value in supervised_diag.items()}
            )
            prompt_component_diag = auxiliary.get(
                "prompt_component_diagnostics", {}
            )
            add_numeric(diagnostic_values, prompt_component_diag)
            batch_record.update(
                {
                    key: scalar(value)
                    for key, value in prompt_component_diag.items()
                }
            )
            add_numeric(diagnostic_values, grad_diag)
            add_numeric(diagnostic_values, supervised_diag)
            add_numeric(diagnostic_values, consistency_diag)

            rpr_diag = auxiliary.get("rpr_diagnostics", {})
            add_numeric(diagnostic_values, rpr_diag)
            batch_record.update(rpr_diag)

            freq_diag = auxiliary.get("freq_diagnostics")
            if freq_diag is not None:
                add_numeric(diagnostic_values, freq_diag)
                batch_record.update(
                    {key: scalar(value) for key, value in freq_diag.items()}
                )
            revin_diag = auxiliary.get("revin_diagnostics")
            if revin_diag is not None:
                add_numeric(diagnostic_values, revin_diag)
                batch_record.update(
                    {key: scalar(value) for key, value in revin_diag.items()}
                )
            calibration_diag = auxiliary.get(
                "output_calibration_diagnostics"
            )
            if calibration_diag is not None:
                add_numeric(diagnostic_values, calibration_diag)
                batch_record.update(
                    {key: scalar(value) for key, value in calibration_diag.items()}
                )
            history_adapter_diag = auxiliary.get(
                "history_adapter_diagnostics"
            )
            if history_adapter_diag is not None:
                add_numeric(diagnostic_values, history_adapter_diag)
                batch_record.update(
                    {
                        key: scalar(value)
                        for key, value in history_adapter_diag.items()
                    }
                )
            regression_lora_diag = auxiliary.get(
                "regression_lora_diagnostics"
            )
            if regression_lora_diag is not None:
                add_numeric(diagnostic_values, regression_lora_diag)
                batch_record.update(
                    {
                        key: scalar(value)
                        for key, value in regression_lora_diag.items()
                    }
                )
            batch_record.update(
                {key: scalar(value) for key, value in consistency_diag.items()}
            )
            batch_record.update(grad_diag)
            batch_records.append(batch_record)

            should_log = (
                batch_index < args.log_first_n_batches
                or (batch_index + 1) % max(args.log_interval, 1) == 0
                or batch_index + 1 == len(train_loader)
            )
            if should_log:
                allocated, peak = gpu_memory_mb(device)
                logger.info(
                    "[BATCH] epoch=%d batch=%d/%d | sup=%.6f cons=%.6f "
                    "calreg=%.6f histreg=%.6f lorareg=%.6f "
                    "total=%.6f | grad(node/time/freq)=%.3e/%.3e/%.3e "
                    "| cons_cos=%.4f neg_ratio=%.4f valid_anchor=%.4f "
                    "| pattern_sim=%.4f excluded=%.4f "
                    "| clip_pre/post=%.3e/%.3e aug_delta=%.3e "
                    "| freq_gate=%.4f freq_delta=%.3e "
                    "| revin_scale=%.4f revin_bias=%.3e "
                    "| cal_grad=%.3e cal_delta=%.3e cal_bias=%.3e "
                    "| hist_grad=%.3e hist_delta=%.3e hist_gate=%.3f "
                    "| lora_grad=%.3e lora_corr=%.3e "
                    "| gpu=%.1f/%.1fMB",
                    epoch,
                    batch_index + 1,
                    len(train_loader),
                    scalar(supervised_loss),
                    scalar(consistency_loss),
                    scalar(calibration_penalty),
                    scalar(history_adapter_penalty),
                    scalar(regression_lora_penalty),
                    scalar(total_batch_loss),
                    grad_diag.get("target_node_embedding_grad_norm", 0.0),
                    grad_diag.get("target_time_embedding_grad_norm", 0.0),
                    grad_diag.get("frequency_prompt_grad_norm", 0.0),
                    scalar(consistency_diag.get("cons_positive_cosine", 0.0)),
                    scalar(consistency_diag.get("cons_negative_ratio", 0.0)),
                    scalar(consistency_diag.get("cons_valid_anchor_ratio", 0.0)),
                    scalar(consistency_diag.get("cons_pattern_similarity_mean", 0.0)),
                    scalar(consistency_diag.get("cons_excluded_pair_ratio", 0.0)),
                    grad_clip_pre_norm,
                    grad_clip_post_norm,
                    augmentation_rel_delta,
                    scalar(freq_diag.get("freq_gate", 0.0)) if freq_diag else 0.0,
                    scalar(freq_diag.get("freq_delta_norm", 0.0)) if freq_diag else 0.0,
                    scalar(revin_diag.get("revin_scale_mean", 1.0)) if revin_diag else 1.0,
                    scalar(revin_diag.get("revin_bias_abs_mean", 0.0)) if revin_diag else 0.0,
                    grad_diag.get("output_calibration_grad_norm", 0.0),
                    scalar(calibration_diag.get("calibration_delta_abs_mean", 0.0)) if calibration_diag else 0.0,
                    scalar(calibration_diag.get("calibration_bias_abs_mean", 0.0)) if calibration_diag else 0.0,
                    grad_diag.get("history_adapter_grad_norm", 0.0),
                    scalar(history_adapter_diag.get("history_adapter_delta_abs_mean", 0.0)) if history_adapter_diag else 0.0,
                    scalar(history_adapter_diag.get("history_adapter_gate_mean", 0.0)) if history_adapter_diag else 0.0,
                    grad_diag.get("regression_lora_grad_norm", 0.0),
                    scalar(regression_lora_diag.get("regression_lora_delta_abs_mean", 0.0)) if regression_lora_diag else 0.0,
                    allocated,
                    peak,
                )
            # Persist every batch, even when console output is throttled.
            batch_log.write(json.dumps(batch_record, ensure_ascii=False) + "\n")
            if should_log:
                batch_log.flush()

    elapsed = time.time() - start_time
    epoch_result = {
        "train_loss": total_loss / max(total_samples, 1),
        "train_supervised_loss": total_supervised / max(total_samples, 1),
        "train_consistency_loss": total_consistency / max(total_samples, 1),
        "train_calibration_regularization": (
            total_calibration_regularization / max(total_samples, 1)
        ),
        "train_history_adapter_regularization": (
            total_history_adapter_regularization / max(total_samples, 1)
        ),
        "train_regression_lora_regularization": (
            total_regression_lora_regularization / max(total_samples, 1)
        ),
        "train_samples_seen": total_samples,
        "train_seconds": elapsed,
        "train_batches": len(train_loader),
    }
    epoch_result.update(mean_dict(diagnostic_values))
    allocated, peak = gpu_memory_mb(device)
    epoch_result["gpu_allocated_mb"] = allocated
    epoch_result["gpu_peak_mb"] = peak
    return epoch_result, batch_records


@torch.no_grad()
def evaluate(model, loader, scaler, device, args, split_name, logger):
    model.eval()
    predictions = []
    labels = []
    batch_losses = []
    start_time = time.time()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        output = model(x, training=False)
        pred_real = scaler.inverse_transform(output)
        real_values = scaler.inverse_transform(y)
        batch_losses.append(
            scalar(util.MAE_torch(pred_real, real_values, 0.0))
        )
        predictions.append(pred_real.detach().cpu())
        labels.append(real_values.detach().cpu())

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


def build_diagnostic_summary(epoch_records, parameter_records, best_epoch, args):
    best_record = next(
        (row for row in epoch_records if int(row["epoch"]) == int(best_epoch)),
        {},
    )
    parameter_record = next(
        (row for row in parameter_records if int(row["epoch"]) == int(best_epoch)),
        {},
    )
    diagnostics = {
        "inspected_epoch": int(best_epoch),
        "best_epoch_metrics": best_record,
        "best_epoch_parameter_updates": parameter_record,
        "warnings": [],
        "interpretation_note": (
            "Threshold-based warnings are diagnostic prompts for inspection, "
            "not automatic proof that a module is ineffective."
        ),
    }

    if not args.no_freq_prompt:
        ratio = float(best_record.get("freq_prompt_ratio", 0.0))
        grad_norm = float(best_record.get("frequency_prompt_grad_norm", 0.0))
        delta_norm = float(
            parameter_record.get("frequency_prompt_delta_norm", 0.0)
        )
        if ratio < 1e-4:
            diagnostics["warnings"].append(
                "Frequency residual is extremely small relative to the calendar prompt."
            )
        if grad_norm < 1e-10:
            diagnostics["warnings"].append(
                "Frequency prompt receives almost no gradient at the best epoch."
            )
        if delta_norm < 1e-10:
            diagnostics["warnings"].append(
                "Frequency prompt parameters barely changed at the best epoch."
            )

    if not args.no_consistency:
        valid_anchor = float(
            best_record.get("cons_valid_anchor_ratio", 0.0)
        )
        nce_value = float(best_record.get("cons_nce", 0.0))
        if valid_anchor < 0.05:
            diagnostics["warnings"].append(
                "Very few anchors have pattern-dissimilar negatives; inspect batch size and similarity threshold."
            )
        if nce_value < 1e-10:
            diagnostics["warnings"].append(
                "Pattern-filtered InfoNCE is inactive at the best epoch; inspect negative-pair availability."
            )

    if args.use_revin_adapter:
        revin_grad = float(
            best_record.get("revin_adapter_grad_norm", 0.0)
        )
        revin_delta = float(
            parameter_record.get("revin_adapter_delta_norm", 0.0)
        )
        diagnostics["revin_adapter"] = {
            "scale_mean": float(best_record.get("revin_scale_mean", 1.0)),
            "scale_min": float(best_record.get("revin_scale_min", 1.0)),
            "scale_max": float(best_record.get("revin_scale_max", 1.0)),
            "bias_abs_mean": float(best_record.get("revin_bias_abs_mean", 0.0)),
            "input_std_mean": float(best_record.get("revin_input_std_mean", 0.0)),
            "low_std_ratio": float(best_record.get("revin_low_std_ratio", 0.0)),
            "gradient_norm": revin_grad,
            "parameter_delta_norm": revin_delta,
        }
        if revin_grad < 1e-10:
            diagnostics["warnings"].append(
                "RevIN adapter receives almost no gradient at the best epoch."
            )
        if revin_delta < 1e-10:
            diagnostics["warnings"].append(
                "RevIN adapter parameters barely changed at the best epoch."
            )

    if args.use_output_calibration:
        calibration_grad = float(
            best_record.get("output_calibration_grad_norm", 0.0)
        )
        calibration_delta = float(
            parameter_record.get("output_calibration_delta_norm", 0.0)
        )
        diagnostics["output_calibration"] = {
            "scale_mean": float(
                best_record.get("calibration_scale_mean", 1.0)
            ),
            "scale_min": float(
                best_record.get("calibration_scale_min", 1.0)
            ),
            "scale_max": float(
                best_record.get("calibration_scale_max", 1.0)
            ),
            "bias_abs_mean": float(
                best_record.get("calibration_bias_abs_mean", 0.0)
            ),
            "correction_abs_mean": float(
                best_record.get("calibration_delta_abs_mean", 0.0)
            ),
            "gradient_norm": calibration_grad,
            "parameter_delta_norm": calibration_delta,
        }
        if calibration_grad < 1e-10:
            diagnostics["warnings"].append(
                "Output calibration receives almost no gradient at the best epoch."
            )
        if calibration_delta < 1e-10:
            diagnostics["warnings"].append(
                "Output calibration parameters barely changed at the best epoch."
            )

    if args.use_history_adapter:
        history_grad = float(
            best_record.get("history_adapter_grad_norm", 0.0)
        )
        history_delta = float(
            parameter_record.get("history_adapter_delta_norm", 0.0)
        )
        diagnostics["history_adapter"] = {
            "gate_mean": float(
                best_record.get("history_adapter_gate_mean", 0.0)
            ),
            "correction_abs_mean": float(
                best_record.get("history_adapter_delta_abs_mean", 0.0)
            ),
            "correction_max_abs": float(
                best_record.get("history_adapter_delta_max_abs", 0.0)
            ),
            "gradient_norm": history_grad,
            "parameter_delta_norm": history_delta,
        }
        if history_grad < 1e-10:
            diagnostics["warnings"].append(
                "History-conditioned adapter receives almost no gradient at the best epoch."
            )
        if history_delta < 1e-10:
            diagnostics["warnings"].append(
                "History-conditioned adapter parameters barely changed at the best epoch."
            )

    if args.use_regression_lora:
        lora_grad = float(
            best_record.get("regression_lora_grad_norm", 0.0)
        )
        lora_delta = float(
            parameter_record.get("regression_lora_delta_norm", 0.0)
        )
        diagnostics["regression_lora"] = {
            "rank": int(args.regression_lora_rank),
            "alpha": float(args.regression_lora_alpha),
            "correction_abs_mean": float(
                best_record.get("regression_lora_delta_abs_mean", 0.0)
            ),
            "correction_max_abs": float(
                best_record.get("regression_lora_delta_max_abs", 0.0)
            ),
            "gradient_norm": lora_grad,
            "parameter_delta_norm": lora_delta,
        }
        if lora_grad < 1e-10:
            diagnostics["warnings"].append(
                "Regression LoRA receives almost no gradient at the best epoch."
            )
        if lora_delta < 1e-10:
            diagnostics["warnings"].append(
                "Regression LoRA parameters barely changed at the best epoch."
            )

    if args.ema_personalization:
        diagnostics["personalization_ema"] = {
            "enabled": True,
            "decay": float(args.ema_decay),
            "update_frequency": "each_optimizer_step",
            "validation_and_test_weights": "ema",
        }

    for group_name in ("target_node_embedding", "target_time_embedding"):
        grad_norm = float(
            best_record.get(group_name + "_grad_norm", 0.0)
        )
        delta_norm = float(
            parameter_record.get(group_name + "_delta_norm", 0.0)
        )
        if grad_norm < 1e-10:
            diagnostics["warnings"].append(
                group_name + " receives almost no gradient at the best epoch."
            )
        if delta_norm < 1e-10:
            diagnostics["warnings"].append(
                group_name + " parameters barely changed at the best epoch."
            )
    return diagnostics


def load_training_similarity_threshold(
    path, expected_dataset=None, expected_input_len=None, expected_output_len=None
):
    if not path:
        raise ValueError(
            "dynamic_prompt consistency requires --similarity_threshold_file "
            "generated by diagnose_fullv2.py."
        )
    with open(path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    threshold = report.get("pattern_similarity", {}).get(
        "recommended_threshold_p95"
    )
    if threshold is None:
        raise KeyError(
            "Diagnostic JSON is missing pattern_similarity.recommended_threshold_p95."
        )
    threshold = float(threshold)
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("Diagnostic P95 threshold must be within [-1, 1].")
    report_config = report.get("config", {})
    if report_config.get("split_used") != "train_only":
        raise ValueError(
            "Similarity threshold must come from a diagnostic that uses train_only data."
        )
    dataset_name = report_config.get("dataset_name")
    if expected_dataset and dataset_name and dataset_name != expected_dataset:
        raise ValueError(
            "Threshold dataset mismatch: report={}, run={}".format(
                dataset_name, expected_dataset
            )
        )
    if (
        expected_input_len is not None
        and int(report_config.get("input_len", -1)) != int(expected_input_len)
    ):
        raise ValueError("Threshold diagnostic input_len does not match this run.")
    if (
        expected_output_len is not None
        and int(report_config.get("output_len", -1)) != int(expected_output_len)
    ):
        raise ValueError("Threshold diagnostic output_len does not match this run.")
    return threshold, report


def main():
    args = parse_args()
    original_data_name = maybe_prepare_data_name(args)
    if args.input_len < 4:
        raise ValueError("input_len must be >= 4 for frequency decomposition.")
    if args.lambda_cons < 0:
        raise ValueError("lambda_cons must be non-negative.")
    if args.calibration_l2 < 0 or args.calibration_horizon_smoothness < 0:
        raise ValueError("Calibration regularization weights must be non-negative.")
    if (
        args.history_adapter_l2 < 0
        or args.history_adapter_horizon_smoothness < 0
    ):
        raise ValueError("History-adapter regularization weights must be non-negative.")
    if (
        args.regression_lora_l2 < 0
        or args.regression_lora_horizon_smoothness < 0
    ):
        raise ValueError("Regression-LoRA regularization weights must be non-negative.")
    if args.regression_lora_rank <= 0 or args.regression_lora_alpha <= 0:
        raise ValueError("Regression-LoRA rank and alpha must be positive.")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("ema_decay must be in [0, 1).")
    if args.late_horizon_boost < 0:
        raise ValueError("late_horizon_boost must be non-negative.")
    if not 0.0 <= args.rmse_loss_weight <= 1.0:
        raise ValueError("rmse_loss_weight must be between 0 and 1.")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = (
        "urbanpg_personalized_{}_seed{}_{}".format(
            original_data_name,
            args.seed,
            timestamp,
        )
    )
    run_dir = args.save_dir or os.path.join("./logs", run_name)
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        run_dir = run_dir + "_" + timestamp
    os.makedirs(run_dir, exist_ok=True)
    logger = make_logger(run_dir)

    threshold_report = None
    if args.consistency_representation == "dynamic_prompt":
        args.similarity_threshold, threshold_report = (
            load_training_similarity_threshold(
                args.similarity_threshold_file,
                expected_dataset=original_data_name,
                expected_input_len=args.input_len,
                expected_output_len=args.output_len,
            )
        )
        logger.info(
            "[CONSISTENCY_THRESHOLD_FROM_TRAIN_ONLY] value=%.8f | "
            "quantile=P95 | file=%s | valid_patterns=%s",
            args.similarity_threshold,
            args.similarity_threshold_file,
            threshold_report.get("pattern_similarity", {}).get(
                "valid_pattern_count", "unknown"
            ),
        )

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
        logger.warning("[DEVICE_FALLBACK] CUDA requested but unavailable; using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    config = vars(args).copy()
    config.update({
        "similarity_threshold_effective": args.similarity_threshold,
        "threshold_diagnostic_source": args.similarity_threshold_file,
        "independent_rng_streams_enabled": args.independent_rng_streams,
        "resolved_data_dir": args.data,
        "original_data_name": original_data_name,
        "run_dir": run_dir,
        "device_resolved": str(device),
        "freq_prompt_enabled": not args.no_freq_prompt,
        "consistency_enabled": not args.no_consistency,
        "revin_adapter_enabled": args.use_revin_adapter,
        "output_calibration_enabled": args.use_output_calibration,
        "history_adapter_enabled": args.use_history_adapter,
        "regression_lora_enabled": args.use_regression_lora,
        "ema_personalization_enabled": args.ema_personalization,
        "ema_decay": args.ema_decay,
        "late_horizon_boost": args.late_horizon_boost,
        "rmse_loss_weight": args.rmse_loss_weight,
    })
    safe_json_dump(os.path.join(run_dir, "config.json"), config)
    logger.info("[START] run_dir=%s", run_dir)
    logger.info("[CONFIG] %s", json.dumps(config, ensure_ascii=False))
    logger.info(
        "[ENV] python=%s | torch=%s | numpy=%s | cuda_available=%s | "
        "cuda_version=%s | device=%s",
        sys.version.replace("\n", " "),
        torch.__version__,
        np.__version__,
        torch.cuda.is_available(),
        torch.version.cuda,
        device,
    )
    if device.type == "cuda":
        logger.info(
            "[GPU] name=%s | total_memory=%.2fGB | capability=%s",
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3),
            torch.cuda.get_device_capability(device),
        )

    train_loader_generator = None
    if args.independent_rng_streams:
        train_loader_generator = torch.Generator(device="cpu")
        train_loader_generator.manual_seed(args.seed + 104729)

    train_loader, valid_loader, test_loader, scaler = (
        util.load_data_with_dataloader(
            args.data,
            args.batch_size,
            args.input_len,
            args.output_len,
            args.batch_size,
            args.batch_size,
            train_generator=train_loader_generator,
            num_workers=args.num_workers,
        )
    )
    batch_data_summary(
        train_loader, valid_loader, test_loader, scaler, args, logger
    )

    pre_model, model, groups, trainable_params = build_model(
        args, device, logger
    )
    augmentation_generator = None
    consistency_sampling_generator = None
    if args.independent_rng_streams:
        model.set_rpr_seed(args.seed + 271828)
        augmentation_generator = torch.Generator(device=device)
        augmentation_generator.manual_seed(args.seed + 314159)
        consistency_sampling_generator = torch.Generator(device=device)
        consistency_sampling_generator.manual_seed(args.seed + 141421)
        logger.info(
            "[RNG_STREAMS] independent=true | dataloader_seed=%d | "
            "rpr_seed=%d | augmentation_seed=%d | node_sampling_seed=%d",
            args.seed + 104729,
            args.seed + 271828,
            args.seed + 314159,
            args.seed + 141421,
        )
    else:
        logger.info("[RNG_STREAMS] independent=false | legacy global RNG behavior")
    optimizer = Ranger(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    ema_state = (
        initialize_parameter_ema(model)
        if args.ema_personalization
        else None
    )
    logger.info(
        "[OPTIMIZER] Ranger | lr=%g | weight_decay=%g | grad_clip=%g",
        args.learning_rate,
        args.weight_decay,
        args.grad_clip,
    )
    logger.info(
        "[CONSISTENCY_CONFIG] enabled=%s | lambda=%g | max_nodes=%d | "
        "similarity_threshold=%g | representation=%s | temperature=%g | "
        "nce_weight=%g | noise_std=%g | scale_std=%g",
        not args.no_consistency,
        args.lambda_cons,
        args.max_cons_nodes,
        args.similarity_threshold,
        args.consistency_representation,
        args.temperature,
        args.nce_weight,
        args.noise_std,
        args.scale_std,
    )
    logger.info(
        "[FREQUENCY_CONFIG] enabled=%s | hidden_dim=%d | alpha_init=%g",
        not args.no_freq_prompt,
        args.freq_hidden_dim,
        args.freq_alpha_init,
    )
    logger.info(
        "[REVIN_CONFIG] enabled=%s | per_node=true | input_window=%d | "
        "learnable_affine=true | shared_stats_for_consistency_views=true",
        args.use_revin_adapter,
        args.input_len,
    )
    logger.info(
        "[OUTPUT_CALIBRATION_CONFIG] enabled=%s | node_horizon=true | "
        "max_log_scale=0.25 | max_bias=0.25 | l2=%g | horizon_smoothness=%g",
        args.use_output_calibration,
        args.calibration_l2,
        args.calibration_horizon_smoothness,
    )
    logger.info(
        "[HISTORY_ADAPTER_CONFIG] enabled=%s | features=last,recent_mean,slope,acceleration,std | "
        "hidden_dim=%d | max_correction=0.25 | initial_node_gate=0.2 | "
        "l2=%g | horizon_smoothness=%g",
        args.use_history_adapter,
        args.history_adapter_hidden_dim,
        args.history_adapter_l2,
        args.history_adapter_horizon_smoothness,
    )
    logger.info(
        "[REGRESSION_LORA_CONFIG] enabled=%s | rank=%d | alpha=%g | "
        "l2=%g | horizon_smoothness=%g | base_head_frozen=true",
        args.use_regression_lora,
        args.regression_lora_rank,
        args.regression_lora_alpha,
        args.regression_lora_l2,
        args.regression_lora_horizon_smoothness,
    )
    logger.info(
        "[EMA_CONFIG] enabled=%s | decay=%g | update_frequency=each_optimizer_step | "
        "validation_and_test_use_ema=true",
        args.ema_personalization,
        args.ema_decay,
    )

    batch_jsonl_path = os.path.join(run_dir, "batch_metrics.jsonl")
    epoch_records = []
    gradient_records = []
    parameter_records = []
    valid_horizon_records = []
    best_valid_mae = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    training_start = time.time()

    for epoch in range(1, args.epochs + 1):
        before = parameter_snapshot(groups)
        train_result, batch_records = train_one_epoch(
            model,
            train_loader,
            scaler,
            optimizer,
            groups,
            device,
            args,
            epoch,
            logger,
            batch_jsonl_path,
            ema_state,
            augmentation_generator,
            consistency_sampling_generator,
        )
        live_parameters = (
            swap_in_ema_parameters(model, ema_state)
            if ema_state is not None
            else None
        )
        try:
            valid_result, valid_horizons = evaluate(
                model, valid_loader, scaler, device, args, "valid", logger
            )
        finally:
            if live_parameters is not None:
                restore_live_parameters(model, live_parameters)

        epoch_record = {
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        epoch_record.update(train_result)
        epoch_record.update(valid_result)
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

        logger.info(
            "[EPOCH] %03d | train=%.6f "
            "(sup=%.6f cons=%.6f calreg=%.6f histreg=%.6f lorareg=%.6f) | "
            "train_mae=%.6f train_rmse=%.6f | "
            "valid_mae=%.6f valid_rmse=%.6f | "
            "grad(node/time/freq)=%.3e/%.3e/%.3e | "
            "param_delta(node/time/freq)=%.3e/%.3e/%.3e | "
            "freq_ratio=%.4f | revin_grad=%.3e revin_delta=%.3e "
            "revin_scale=%.4f | cal_grad=%.3e cal_delta=%.3e "
            "cal_scale=%.4f | hist_grad=%.3e hist_delta=%.3e "
            "hist_correction=%.3e hist_gate=%.3f | "
            "lora_grad=%.3e lora_delta=%.3e lora_correction=%.3e | seconds=%.2f",
            epoch,
            train_result["train_loss"],
            train_result["train_supervised_loss"],
            train_result["train_consistency_loss"],
            train_result["train_calibration_regularization"],
            train_result["train_history_adapter_regularization"],
            train_result["train_regression_lora_regularization"],
            train_result.get(
                "supervised_mae_unweighted",
                train_result["train_supervised_loss"],
            ),
            train_result.get(
                "supervised_rmse_unweighted",
                train_result["train_supervised_loss"],
            ),
            valid_result["valid_mae"],
            valid_result["valid_rmse"],
            train_result.get("target_node_embedding_grad_norm", 0.0),
            train_result.get("target_time_embedding_grad_norm", 0.0),
            train_result.get("frequency_prompt_grad_norm", 0.0),
            parameter_changes.get("target_node_embedding_delta_norm", 0.0),
            parameter_changes.get("target_time_embedding_delta_norm", 0.0),
            parameter_changes.get("frequency_prompt_delta_norm", 0.0),
            train_result.get("freq_prompt_ratio", 0.0),
            train_result.get("revin_adapter_grad_norm", 0.0),
            parameter_changes.get("revin_adapter_delta_norm", 0.0),
            train_result.get("revin_scale_mean", 1.0),
            train_result.get("output_calibration_grad_norm", 0.0),
            parameter_changes.get("output_calibration_delta_norm", 0.0),
            train_result.get("calibration_scale_mean", 1.0),
            train_result.get("history_adapter_grad_norm", 0.0),
            parameter_changes.get("history_adapter_delta_norm", 0.0),
            train_result.get("history_adapter_delta_abs_mean", 0.0),
            train_result.get("history_adapter_gate_mean", 0.0),
            train_result.get("regression_lora_grad_norm", 0.0),
            parameter_changes.get("regression_lora_delta_norm", 0.0),
            train_result.get("regression_lora_delta_abs_mean", 0.0),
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
        for horizon_record in valid_horizons:
            valid_horizon_records.append({"epoch": epoch, **horizon_record})
        pd.DataFrame(valid_horizon_records).to_csv(
            os.path.join(run_dir, "valid_horizon_metrics.csv"), index=False
        )

        current_valid_mae = valid_result["valid_mae"]
        if current_valid_mae < best_valid_mae:
            best_valid_mae = current_valid_mae
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint_path = os.path.join(run_dir, "best_model.pth")
            live_parameters = (
                swap_in_ema_parameters(model, ema_state)
                if ema_state is not None
                else None
            )
            try:
                torch.save({
                    "epoch": epoch,
                    "valid_mae": best_valid_mae,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                }, checkpoint_path)
            finally:
                if live_parameters is not None:
                    restore_live_parameters(model, live_parameters)
            logger.info(
                "[BEST_UPDATE] epoch=%d | valid_mae=%.6f | checkpoint=%s",
                best_epoch,
                best_valid_mae,
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            logger.info(
                "[EARLY_STOP_COUNTER] no_improvement=%d/%d",
                epochs_without_improvement,
                args.es_patience,
            )

        if epochs_without_improvement >= args.es_patience:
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
        "[TRAINING_FINISHED] best_epoch=%d | best_valid_mae=%.6f | "
        "epochs=%d | total_seconds=%.2f",
        best_epoch,
        best_valid_mae,
        len(epoch_records),
        total_training_seconds,
    )

    # The test set is evaluated exactly once, after validation-based selection.
    test_result, test_horizons = evaluate(
        model, test_loader, scaler, device, args, "test", logger
    )
    pd.DataFrame(test_horizons).to_csv(
        os.path.join(run_dir, "test_horizon_metrics.csv"), index=False
    )
    diagnostic_summary = build_diagnostic_summary(
        epoch_records, parameter_records, best_epoch, args
    )
    safe_json_dump(
        os.path.join(run_dir, "diagnostic_summary.json"),
        diagnostic_summary,
    )
    for warning in diagnostic_summary["warnings"]:
        logger.warning("[DIAGNOSTIC_FLAG] %s", warning)
    if not diagnostic_summary["warnings"]:
        logger.info("[DIAGNOSTIC_FLAG] No threshold-based warning at best epoch.")

    summary = {
        "best_epoch": best_epoch,
        "best_valid_mae": best_valid_mae,
        "epochs_completed": len(epoch_records),
        "total_training_seconds": total_training_seconds,
        "test": test_result,
        "diagnostics": diagnostic_summary,
        "config": config,
        "checkpoint": os.path.join(run_dir, "best_model.pth"),
    }
    safe_json_dump(os.path.join(run_dir, "summary.json"), summary)
    logger.info(
        "[FINAL] best_epoch=%d | valid_mae=%.6f | test_mae=%.6f | "
        "test_rmse=%.6f | test_mape=%.6f | test_wmape=%.6f",
        best_epoch,
        best_valid_mae,
        test_result["test_mae"],
        test_result["test_rmse"],
        test_result["test_mape"],
        test_result["test_wmape"],
    )
    logger.info("[ARTIFACTS] all logs and checkpoints saved under %s", run_dir)


if __name__ == "__main__":
    main()
