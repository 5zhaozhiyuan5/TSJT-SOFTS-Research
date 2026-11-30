import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import numpy as np
import pandas as pd
import argparse
import time
import util
import os
import json
from util import *
import random
from model_pre import UrbanPG as pre_train_model
from model_fine import UrbanPG
from ranger21 import Ranger
from experiments.urbanpg_standalone_20261130.modules import PromptEMAReference, attach_spectral_prompt, augment_real_online
from experiments.urbanpg_standalone_20261130.diagnostics import (append_jsonl,stats,param_state,prompt_snapshot,prompt_change,gradients,data_probe,check_finite_dict)
import torch.optim as optim
import time

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, default="cuda:0", help="")
parser.add_argument("--data", type=str, default="CAD5", help="data path")
parser.add_argument("--input_dim", type=int, default=3, help="input_dim")
parser.add_argument("--channels", type=int, default=256, help="number of nodes")
parser.add_argument("--num_nodes", type=int, default=170, help="number of nodes")
parser.add_argument("--input_len", type=int, default=12, help="input_len")
parser.add_argument("--output_len", type=int, default=12, help="out_len")
parser.add_argument("--batch_size", type=int, default=64, help="batch size")
parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
parser.add_argument("--augmented_pt", default=None,
                    help="ReAugment synthetic training tensor file; omit for original UrbanPG.")
parser.add_argument("--aug_weight", type=float, default=0.25,
                    help="Relative MAE weight of generated labels (real labels weight=1).")
parser.add_argument("--synthetic_ratio", type=float, default=0.25,
                    help="Fraction of synthetic windows sampled in training steps (0..1).")
parser.add_argument("--steps_per_epoch", type=int, default=32,
                    help="Number of optimizer updates each epoch; 32 matches 509/16 baseline.")
parser.add_argument("--seed", type=int, default=6666)
parser.add_argument("--standalone", choices=("baseline","faf","oats","sempo","dtpp"), required=True, help="One adaptation method; baseline and DTPP use real target TRAIN only")
parser.add_argument("--dtpp_memory_size", type=int, default=8)
parser.add_argument("--dtpp_memory_heads", type=int, default=4)
parser.add_argument("--dtpp_state_dim", type=int, default=128)
parser.add_argument("--dtpp_dropout", type=float, default=0.1)
parser.add_argument("--dtpp_prompt_scale", type=float, default=0.25)
parser.add_argument("--diag_step_stride", type=int, default=1, help="Log every N optimizer steps (1=full).")
parser.add_argument("--diag_probe_windows", type=int, default=64, help="Fixed TRAIN windows audited once.")
parser.add_argument("--workers", type=int, default=0,
                    help="Set 0 for deterministic experimental sampling.")
parser.add_argument("--pretrained_weights_path",
                    default="./logs/2025-07-09-15:55:06-pre_train/best_model.pth",
                    help="Source-domain pretrained UrbanPG backbone checkpoint.")
parser.add_argument("--dropout", type=float, default=0.1, help="dropout rate")
parser.add_argument(
    "--weight_decay", type=float, default=0.0001, help="weight decay rate"
)
parser.add_argument("--epochs", type=int, default=500, help="")
parser.add_argument("--print_every", type=int, default=50, help="")
parser.add_argument(
    "--save",
    type=str,
    default="./logs/" + str(time.strftime("%Y-%m-%d-%H:%M:%S")) + "-",
    help="save path",
)
parser.add_argument(
    "--es_patience",
    type=int,
    default=100,
    help="quit if no improvement after this many iterations",
)
args = parser.parse_args()

current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
print(current_time)

    
class trainer:
    def __init__(
        self,
        scaler,
        input_dim,
        channels,
        num_nodes,
        input_len,
        output_len,
        dropout,
        lrate,
        wdecay,
        device,
        pretrained_weights_path,
    ):  
        #############################################################################
        print(f"[backbone] loading: {pretrained_weights_path}")

        self.model_p = pre_train_model(
            device, input_dim, channels, input_len, output_len
        )
        self.model_p.to(device)
        
        pretrained_dict = torch.load(pretrained_weights_path, map_location=device, weights_only=True)
        self.model_p.load_state_dict(pretrained_dict, strict=False)
        
        for param in self.model_p.parameters():
            param.requires_grad = False
        print("权重导入成功！")

        #############################################################################
        
        self.model = UrbanPG(
            device, input_dim, channels, num_nodes, input_len, output_len, dropout, self.model_p
        )
        self.model.to(device)
        self.optimizer = Ranger(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.faf_reference = None
        self.spectral_module = None
        self.method = None
        self.online_mix_strength = 0.0
        self.last_fusion_stats = {}
        self.last_step_stats = {}
        # self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.loss = util.MAE_torch
        self.scaler = scaler
        self.clip = 5
        print("The number of parameters: {}".format(self.model.param_num()))
        print(self.model)

        for name, param in self.model.named_parameters():
            print(f"Parameter: {name} | Shape: {param.shape} | Requires Grad: {param.requires_grad}")

    def train(self, input, real_val, is_aug=None, aug_weight=0.25):
        # input 64 1 170 12
        # real_val 64 17 12
        self.model.train()
        self.optimizer.zero_grad()
        self.last_fusion_stats = {}
        self.last_step_stats = {}
        output = self.model(input, training=True)  # 64 12 170 1
        real = torch.unsqueeze(real_val, dim=-1)  # 64 1 170 12
        predict = self.scaler.inverse_transform(output)  # 64 1 170 12
        real = self.scaler.inverse_transform(real)  # 64 1 170 12
        real_mae = float("nan")
        synthetic_mae = float("nan")
        if is_aug is None:
            loss = self.loss(predict, real, 0.0)
            real_mae = loss.detach().item()
            if self.faf_reference is not None:
                weights, diag = self.faf_reference.weights(
                    self.model, input, predict, real, self.scaler)
                mask = ~torch.isclose(real,torch.zeros_like(real),atol=5e-5,rtol=0.)
                absolute = (predict-real).abs()
                loss = (absolute * mask.float() * weights[:,None,None,None]).sum() / mask.float().sum().clamp_min(1.)
                self.last_fusion_stats = {**diag, "weighted_real_mae":float(loss.detach()),
                                          "unweighted_real_mae":real_mae}
        else:
            is_aug = is_aug.bool().view(-1)
            n_real = int((~is_aug).sum().item())
            n_aug = int(is_aug.sum().item())
            if n_real + n_aug != input.shape[0]:
                raise ValueError("Unexpected synthetic flag shape.")
            parts = []
            denom = float(n_real) + float(aug_weight) * float(n_aug)
            if n_real:
                real_loss = self.loss(predict[~is_aug], real[~is_aug], 0.0)
                real_mae = real_loss.detach().item()
                if self.faf_reference is not None:
                    weights, diag = self.faf_reference.weights(self.model, input[~is_aug],
                                                               predict[~is_aug], real[~is_aug], self.scaler)
                    mask = ~torch.isclose(real[~is_aug],torch.zeros_like(real[~is_aug]),atol=5e-5,rtol=0.)
                    per_sample = (predict[~is_aug]-real[~is_aug]).abs()
                    real_loss = (per_sample*mask.float()*weights[:,None,None,None]).sum() / mask.float().sum().clamp_min(1.)
                    self.last_fusion_stats = diag
                parts.append(n_real * real_loss)
            if n_aug and aug_weight > 0:
                aug_loss = self.loss(predict[is_aug], real[is_aug], 0.0)
                synthetic_mae = aug_loss.detach().item()
                parts.append(aug_weight * n_aug * aug_loss)
            if denom <= 0:
                raise ValueError("No active real/synthetic samples in batch.")
            loss = sum(parts) / denom
        if self.method == "oats" and self.online_mix_strength > 0:
            # Augment ONLY current TRAIN batch, online, with a jointly mixed
            # (history, future) pair to preserve supervised relationships.
            ax, ay, info = augment_real_online(input.detach(), real_val.detach(),
                                                self.online_mix_strength, self.scaler)
            aug_pred = self.scaler.inverse_transform(self.model(ax, training=True))
            aug_true = self.scaler.inverse_transform(ay.unsqueeze(-1))
            aug_loss = self.loss(aug_pred, aug_true, 0.0)
            loss = (loss + 0.25*aug_loss)/1.25
            self.last_fusion_stats = {**info, "online_aug_mae":float(aug_loss.detach())}
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite standalone training loss")
        loss.backward()
        group_gradients=gradients(self.model)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip).item()) if self.clip is not None else float("nan")
        if not np.isfinite(grad_norm):
            raise FloatingPointError("Nonfinite prompt gradient norm")
        self.last_step_stats = {
            "batch_total":int(input.shape[0]),
            "objective":float(loss.detach()),
            "raw_train_mae":float(real_mae),
            "grad_norm_before_clip":grad_norm,
            "grad_clip_threshold":float(self.clip),
            "grad_was_clipped":bool(grad_norm>self.clip),
            "learning_rate":float(self.optimizer.param_groups[0]["lr"]),
            "mix_strength":float(self.online_mix_strength),
            **group_gradients}
        if self.method == "dtpp":
            self.last_fusion_stats = dict(self.model.last_dtpp_stats)
        self.optimizer.step()
        if self.faf_reference is not None:
            self.faf_reference.update(self.model)
        mape = util.MAPE_torch(predict, real, 0.0).item()
        rmse = util.RMSE_torch(predict, real, 0.0).item()
        wmape = util.WMAPE_torch(predict, real, 0.0).item()
        return loss.item(), mape, rmse, wmape, real_mae, synthetic_mae, grad_norm

    @torch.no_grad()
    def eval(self, input, real_val):
        self.model.eval()
        output = self.model(input)
        real = torch.unsqueeze(real_val, dim=-1)
        predict = self.scaler.inverse_transform(output)
        real = self.scaler.inverse_transform(real)  # 64 1 170 12
        loss = self.loss(predict, real, 0.0)
        mape = util.MAPE_torch(predict, real, 0.0).item()
        rmse = util.RMSE_torch(predict, real, 0.0).item()
        wmape = util.WMAPE_torch(predict, real, 0.0).item()
        with torch.no_grad():
            valid = ~torch.isclose(real,torch.zeros_like(real),atol=5e-5,rtol=0.)
            err=(predict-real).abs()
            numer=(err*valid.float()).sum(dim=(0,2,3))
            denom=valid.float().sum(dim=(0,2,3)).clamp_min(1.)
            self.last_validation_horizon_mae=(numer/denom).detach().cpu().tolist()
            self.last_validation_horizon_count=denom.detach().cpu().tolist()
        return loss.item(), mape, rmse, wmape


def seed_it(seed):
    random.seed(seed) 
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.enabled = True
    torch.manual_seed(seed)


class TaggedDataset(torch.utils.data.Dataset):
    """Keep official real windows unchanged and tag provenance for loss weighting."""
    def __init__(self, dataset, synthetic):
        self.dataset = dataset
        self.synthetic = bool(synthetic)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x, y, self.synthetic


class FixedMixBatchSampler(torch.utils.data.Sampler):
    """Exactly steps_per_epoch steps, controlled real/synthetic counts per step.

    Synthetic indices follow real indices in ConcatDataset. Sample with replacement;
    this makes the update budget constant across all experimental arms.
    """
    def __init__(self, real_count, synthetic_count, batch_size, steps, ratio, seed):
        if real_count < 1 or steps < 1 or batch_size < 1:
            raise ValueError("Invalid training sampler dimensions")
        if not 0 <= ratio < 1 or (ratio > 0 and synthetic_count < 1):
            raise ValueError("Invalid requested synthetic ratio")
        self.real_count, self.synthetic_count = real_count, synthetic_count
        self.batch_size, self.steps, self.ratio, self.seed = batch_size, steps, ratio, seed
        self.epoch = 0

    def __len__(self):
        return self.steps

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        # Deterministic fractional allocation across batches rather than integer rounding per batch.
        total_synth = round(self.steps * self.batch_size * self.ratio)
        assignment = np.array([1] * total_synth + [0] * (self.steps * self.batch_size - total_synth))
        rng.shuffle(assignment)
        for step in range(self.steps):
            selected = assignment[step * self.batch_size:(step + 1) * self.batch_size]
            real_n = int(np.sum(selected == 0))
            synth_n = int(np.sum(selected == 1))
            indices = list(rng.integers(0, self.real_count, size=real_n))
            indices += list(self.real_count + rng.integers(0, self.synthetic_count, size=synth_n))
            rng.shuffle(indices)
            yield [int(v) for v in indices]


def build_fixed_loader(original_loader, synthetic_dataset, batch_size):
    real_ds = TaggedDataset(original_loader.dataset, synthetic=False)
    if synthetic_dataset is None:
        combined = real_ds
        count = 0
        ratio = 0.0
    else:
        combined = torch.utils.data.ConcatDataset([real_ds, TaggedDataset(synthetic_dataset, synthetic=True)])
        count = len(synthetic_dataset)
        ratio = args.synthetic_ratio
    sampler = FixedMixBatchSampler(len(real_ds), count, batch_size,
                                   args.steps_per_epoch, ratio, args.seed)
    return torch.utils.data.DataLoader(combined, batch_sampler=sampler,
                                       num_workers=args.workers), sampler


def main():
    seed_it(args.seed)
    if args.diag_step_stride<1 or args.diag_probe_windows<1:
        raise ValueError("Diagnostic stride and TRAIN probe count must be positive")
    if args.augmented_pt:
        raise ValueError('Stand-alone FAF/OATS/SEMPO forbids ReAugment augmented_pt')
    if args.synthetic_ratio > 0 and args.aug_weight > 0:
        print('[standalone] ignoring synthetic_ratio/aug_weight: no generated file is permitted')
    print("当前进程ID:", os.getpid())
    
    data = args.data
    
    if args.data == "CAD5_few_shot":
        args.data = "./data/" + args.data
        args.num_nodes = 211
        args.input_len = 12
        args.output_len = 12

    elif args.data == "CAD3_few_shot":
        args.data = "./data/" + args.data
        args.num_nodes = 480
        args.input_len = 12
        args.output_len = 12

    device = torch.device(args.device)

    train_loader, valid_loader, test_loader, scaler = util.load_data_with_dataloader(
        args.data, args.batch_size, args.input_len, args.output_len, args.batch_size, args.batch_size
    )
    # REAL target TRAIN ONLY: no generated data loader.
    train_loader, train_sampler = build_fixed_loader(train_loader, None, args.batch_size)
    loss = 9999999
    epochs_since_best_mae = 0
    path = args.save + data + "/"

    his_loss = []
    val_time = []
    train_time = []
    result = []
    test_result = []

    print(args)

    if not os.path.exists(path):
        os.makedirs(path)
    audit=data_probe(train_loader.dataset.dataset,scaler,max_windows=args.diag_probe_windows)
    audit.update({"data_source":"real target TRAIN only",
                  "train_size":len(train_loader.dataset),
                  "valid_size":len(valid_loader.dataset),
                  "test_size":len(test_loader.dataset),
                  "train_sampler_steps":len(train_sampler),
                  "effective_training_sample_draws_per_epoch":len(train_sampler)*args.batch_size,
                  "seed":args.seed,"method":args.standalone,
                  "scaler_mean":float(scaler.mean),"scaler_std":float(scaler.std)})
    with open(os.path.join(path,"data_audit.json"),"w",encoding="utf8") as stream:
        json.dump(audit,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print("[data-audit]",json.dumps(audit,ensure_ascii=False),flush=True)
    with open(os.path.join(path, "config.json"), "w", encoding="utf8") as out:
        json.dump({"args": vars(args), "train_windows": len(train_loader.dataset),
                   "val_windows": len(valid_loader.dataset), "test_windows": len(test_loader.dataset),
                   "scaler_mean": float(scaler.mean), "scaler_std": float(scaler.std),
                   "steps_per_epoch": args.steps_per_epoch}, out, indent=2, ensure_ascii=False)

    engine = trainer(
        scaler,
        args.input_dim,
        args.channels,
        args.num_nodes,
        args.input_len,
        args.output_len,
        args.dropout,
        args.learning_rate,
        args.weight_decay,
        device,
        args.pretrained_weights_path,
    )

    engine.method = args.standalone
    fusion_log = os.path.join(path, "standalone_updates.jsonl")
    if args.standalone == "faf":
        engine.faf_reference = PromptEMAReference(engine.model,decay=.995)
    elif args.standalone == "sempo":
        base_train = train_loader.dataset.dataset
        engine.spectral_module = attach_spectral_prompt(engine.model,base_train,experts=4)
        engine.optimizer = Ranger(engine.model.parameters(),lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    elif args.standalone == "dtpp":
        engine.model.enable_dynamic_prompt(
            memory_size=args.dtpp_memory_size,
            memory_heads=args.dtpp_memory_heads,
            state_dim=args.dtpp_state_dim,
            dropout=args.dtpp_dropout,
            init_prompt_scale=args.dtpp_prompt_scale,
        )
        trainable = [p for p in engine.model.parameters() if p.requires_grad]
        engine.optimizer = Ranger(trainable, lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
        print("[DTPP] trainable_prompt_parameters=",sum(p.numel() for p in trainable),flush=True)
    initial_parameter_stats=param_state(engine.model,group_vectors=True)
    with open(os.path.join(path,"initial_parameters.json"),"w",encoding="utf8") as stream:
        json.dump(initial_parameter_stats,stream,indent=2,ensure_ascii=False)
    print("[initial-parameters]",json.dumps(initial_parameter_stats),flush=True)
    print("[standalone]",args.standalone,"NO ReAugment",flush=True)
    print("start training...", flush=True)

    for i in range(1, args.epochs + 1):
        epoch_before=prompt_snapshot(engine.model)
        train_sampler.set_epoch(i)
        # OATS-inspired online mixing strength uses TRAIN progress only.
        # Warm-up 10 epochs; then smoothly decay to zero as personalization stabilizes.
        if args.standalone == "oats":
            engine.online_mix_strength = (0.0 if i<=10 else 0.18*max(0.0,1.0-(i-10)/290.0))
        fusion_diag=[]
        # train
        train_loss = []
        train_mape = []
        train_rmse = []
        train_wmape = []
        train_real_mae = []
        train_synthetic_mae = []
        train_grad_norm = []
        step_diag=[]
        seen_real = 0
        seen_synthetic = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t1 = time.time()
        # dataloader['train_loader'].shuffle()
        for iter, batch in enumerate(train_loader):
            if len(batch) == 3:
                x, y, is_aug = batch
                is_aug = is_aug.to(device)
            else:
                x, y = batch
                is_aug = None
            n_aug = int(is_aug.sum().item()) if is_aug is not None else 0
            seen_synthetic += n_aug
            seen_real += len(x) - n_aug
            trainx = x.to(device)
            trainy = y.to(device)
            metrics = engine.train(trainx, trainy[:, :, :, 0],
                                   is_aug=is_aug, aug_weight=args.aug_weight)
            train_loss.append(metrics[0])
            train_mape.append(metrics[1])
            train_rmse.append(metrics[2])
            train_wmape.append(metrics[3])
            train_real_mae.append(metrics[4])
            train_synthetic_mae.append(metrics[5])
            train_grad_norm.append(metrics[6])
            full_step={"epoch":i,"step":iter+1,"global_step":(i-1)*len(train_sampler)+iter+1,
                       "method":args.standalone,
                       "train_loss":float(metrics[0]),
                       "train_mape":float(metrics[1]),
                       "train_rmse":float(metrics[2]),
                       "train_wmape":float(metrics[3]),
                       "observed_real_count":len(x)-n_aug,
                       "observed_offline_synthetic_count":n_aug,
                       "elapsed_epoch_s":round(time.time()-t1,3),
                       **engine.last_step_stats,
                       **{"method_"+k:v for k,v in engine.last_fusion_stats.items()}}
            if device.type=="cuda":
                full_step.update({"gpu_allocated_bytes":int(torch.cuda.memory_allocated(device)),
                                  "gpu_reserved_bytes":int(torch.cuda.memory_reserved(device)),
                                  "gpu_peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device))})
            check_finite_dict(full_step)
            if iter % args.diag_step_stride==0:
                append_jsonl(os.path.join(path,"step_metrics.jsonl"),full_step)
            step_diag.append(full_step)
            if engine.last_fusion_stats:
                fusion_diag.append(engine.last_fusion_stats)

            if iter % args.print_every == 0:
                log = "Iter: {:03d}, Train Loss: {:.4f}, Train RMSE: {:.4f}, Train MAPE: {:.4f}, Train WMAPE: {:.4f}"
                print(
                    log.format(
                        iter,
                        train_loss[-1],
                        train_rmse[-1],
                        train_mape[-1],
                        train_wmape[-1],
                    ),
                    flush=True,
                )
        t2 = time.time()
        log = "Epoch: {:03d}, Training Time: {:.4f} secs"
        print(log.format(i, (t2 - t1)))
        train_time.append(t2 - t1)

        # validation
        valid_loss = []
        valid_mape = []
        valid_wmape = []
        valid_rmse = []
        horizon_sum=np.zeros(args.output_len,dtype=np.float64)
        horizon_count=np.zeros(args.output_len,dtype=np.float64)

        s1 = time.time()
        for iter, (x, y) in enumerate(valid_loader):
            testx = x.to(device)
            testy = y.to(device)
            metrics = engine.eval(testx, testy[:, :, :, 0])
            valid_loss.append(metrics[0])
            valid_mape.append(metrics[1])
            valid_rmse.append(metrics[2])
            valid_wmape.append(metrics[3])
            count=np.asarray(engine.last_validation_horizon_count)
            horizon_sum+=np.asarray(engine.last_validation_horizon_mae)*count
            horizon_count+=count

        s2 = time.time()

        log = "Epoch: {:03d}, Inference Time: {:.4f} secs"
        print(log.format(i, (s2 - s1)))
        val_time.append(s2 - s1)

        mtrain_loss = np.mean(train_loss)
        mtrain_mape = np.mean(train_mape)
        mtrain_wmape = np.mean(train_wmape)
        mtrain_rmse = np.mean(train_rmse)

        mvalid_loss = np.mean(valid_loss)
        mvalid_mape = np.mean(valid_mape)
        mvalid_wmape = np.mean(valid_wmape)
        mvalid_rmse = np.mean(valid_rmse)

        his_loss.append(mvalid_loss)
        per_horizon_val=(horizon_sum/np.maximum(horizon_count,1)).tolist()
        append_jsonl(os.path.join(path,"validation_horizons.jsonl"),
                     {"epoch":i,"method":args.standalone,
                      "mae_each_horizon":per_horizon_val,
                      "valid_target_counts":horizon_count.astype(int).tolist(),
                      "mae_short_h1_h3":float(np.mean(per_horizon_val[:3])),
                      "mae_medium_h4_h6":float(np.mean(per_horizon_val[3:6])),
                      "mae_long_h7_h12":float(np.mean(per_horizon_val[6:]))})
        change=prompt_change(epoch_before,engine.model)
        params=param_state(engine.model)
        step_grad_stats=stats(train_grad_norm,"epoch_grad_norm")
        clip_frac=float(np.mean([r.get("grad_was_clipped",False) for r in step_diag]))
        fusion_epoch={"epoch":i,"method":args.standalone,
                      "prompt_change":change,"parameter_state":params,
                      "gradient_distribution":step_grad_stats,
                      "gradient_clip_fraction":clip_frac,
                      "validation_loss":float(mvalid_loss),
                      "validation_rmse":float(mvalid_rmse),
                      "train_loss":float(mtrain_loss),
                      "epoch_seconds":float(t2-t1),
                      "validation_seconds":float(s2-s1),
                      "no_offline_synthetic":seen_synthetic==0}
        if args.standalone=="faf":
            fusion_epoch["faf_reference_steps"]=engine.faf_reference.steps
            fusion_epoch["faf_active"] = bool(fusion_diag)
        elif args.standalone=="oats":
            fusion_epoch["oats_active"] = bool(engine.online_mix_strength>0 and fusion_diag)
        elif args.standalone=="sempo":
            fusion_epoch["sempo_expert_grad_l2_mean"]=float(np.mean([r.get("experts_grad_l2",0.) for r in step_diag]))
            fusion_epoch["sempo_expert_active"]=bool(fusion_epoch["sempo_expert_grad_l2_mean"]>0)
        elif args.standalone=="dtpp":
            scalar_keys = ["state_norm_mean", "dynamic_prompt_norm_mean",
                           "dynamic_to_static_norm_ratio", "gate_mean", "gate_std",
                           "attention_entropy_mean", "attention_entropy_normalized",
                           "memory_usage_entropy_normalized", "memory_key_offdiag_cosine_sq",
                           "prompt_scale"]
            for key in scalar_keys:
                vals=[row.get("method_"+key) for row in step_diag
                      if isinstance(row.get("method_"+key),(int,float))]
                if vals:
                    fusion_epoch["dtpp_"+key+"_mean"]=float(np.mean(vals))
            for key in ("memory_top1_usage", "memory_mean_attention"):
                vals=[row.get("method_"+key) for row in step_diag
                      if isinstance(row.get("method_"+key),list)]
                if vals:
                    fusion_epoch["dtpp_"+key+"_mean"] = np.mean(np.asarray(vals,dtype=float),axis=0).tolist()
            fusion_epoch["dtpp_active"] = bool(
                fusion_epoch.get("dtpp_dynamic_prompt_norm_mean",0.0)>0 and
                fusion_epoch.get("dtpp_memory_usage_entropy_normalized",0.0)>0
            )
        append_jsonl(os.path.join(path,"epoch_mechanism.jsonl"),fusion_epoch)
        if args.standalone in ("faf","oats") and fusion_diag:
            keys=fusion_diag[0].keys()
            diag={"epoch":i,"method":args.standalone,
                  "warmup_or_mix_strength":engine.online_mix_strength,
                  **{k:float(np.mean([x[k] for x in fusion_diag])) for k in keys}}
            if args.standalone=="faf":diag["ema_steps"]=engine.faf_reference.steps
            with open(fusion_log,"a",encoding="utf8") as stream:
                stream.write(json.dumps(diag,ensure_ascii=False)+"\n")
        if args.standalone=="sempo":
            diag={"epoch":i,"method":"sempo",**engine.spectral_module.diagnostics()}
            with open(fusion_log,"a",encoding="utf8") as stream:
                stream.write(json.dumps(diag,ensure_ascii=False)+"\n")
        elif args.standalone=="dtpp":
            diag={"epoch":i,"method":"dtpp",**{k:v for k,v in fusion_epoch.items() if k.startswith("dtpp_")}}
            with open(fusion_log,"a",encoding="utf8") as stream:
                stream.write(json.dumps(diag,ensure_ascii=False)+"\n")
        print(f"[SPLIT_LOSS] epoch={i} "
              f"real_mae={np.nanmean(train_real_mae):.6f} "
              f"synthetic_mae={np.nanmean(train_synthetic_mae) if np.isfinite(train_synthetic_mae).any() else float('nan'):.6f}")
        train_m = dict(
            train_loss=np.mean(train_loss),
            train_rmse=np.mean(train_rmse),
            train_mape=np.mean(train_mape),
            train_wmape=np.mean(train_wmape),
            real_train_mae=np.nanmean(train_real_mae) if np.isfinite(train_real_mae).any() else np.nan,
            synthetic_train_mae=np.nanmean(train_synthetic_mae) if np.isfinite(train_synthetic_mae).any() else np.nan,
            valid_loss=np.mean(valid_loss),
            valid_rmse=np.mean(valid_rmse),
            valid_mape=np.mean(valid_mape),
            valid_wmape=np.mean(valid_wmape),
            observed_real_windows=seen_real,
            observed_synthetic_windows=seen_synthetic,
            effective_synthetic_ratio=seen_synthetic/max(1,seen_real+seen_synthetic),
            standalone_method=args.standalone,
            online_mix_strength=engine.online_mix_strength,
            prompt_grad_norm_mean=np.mean(train_grad_norm),
            grad_clip_fraction=clip_frac,
            prompt_delta_l2=change["prompt_delta_l2"],
            total_trainable_params=sum(v for k,v in params.items() if k.endswith("_trainable")),
            mechanism_active=bool(fusion_epoch.get(args.standalone+"_active",fusion_epoch.get("sempo_expert_active",False))),
            prompt_grad_norm_max=np.max(train_grad_norm),
            train_seconds=t2-t1,
            validation_seconds=s2-s1,
            cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        )
        with open(os.path.join(path, "epoch_metrics.jsonl"), "a", encoding="utf8") as stream:
            stream.write(json.dumps({"epoch": i, **train_m}, ensure_ascii=False) + "\n")
        print("[epoch-diagnostics] " + json.dumps({"epoch": i, **train_m}, ensure_ascii=False), flush=True)
        train_m = pd.Series(train_m)
        result.append(train_m)

        log = "Epoch: {:03d}, Train Loss: {:.4f}, Train RMSE: {:.4f}, Train MAPE: {:.4f}, Train WMAPE: {:.4f}, "
        print(
            log.format(i, mtrain_loss, mtrain_rmse, mtrain_mape, mtrain_wmape),
            flush=True,
        )
        log = "Epoch: {:03d}, Valid Loss: {:.4f}, Valid RMSE: {:.4f}, Valid MAPE: {:.4f}, Valid WMAPE: {:.4f}"
        print(
            log.format(i, mvalid_loss, mvalid_rmse, mvalid_mape, mvalid_wmape),
            flush=True,
        )

        # Selection uses validation only: never evaluate or select on test during training.
        if mvalid_loss < loss:
            append_jsonl(os.path.join(path,"checkpoint_events.jsonl"),
                         {"epoch":i,"event":"best_validation_improved",
                          "previous_best_validation_mae":None if loss>1e6 else float(loss),
                          "new_best_validation_mae":float(mvalid_loss),
                          "prompt_change":change,
                          "method":args.standalone})
            loss = mvalid_loss
            bestid = i
            epochs_since_best_mae = 0
            torch.save(engine.model.state_dict(), path + "best_model.pth")
            print(f"[CHECKPOINT] best_val_mae={loss:.6f} epoch={bestid}")
        else:
            epochs_since_best_mae += 1

        train_csv = pd.DataFrame(result)
        train_csv.round(8).to_csv(f"{path}/train.csv")
        if epochs_since_best_mae >= args.es_patience and i >= 50:
            break

    # Output consumption
    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
    print("Average Inference Time: {:.4f} secs".format(np.mean(val_time)))

    # test
    print("Training ends")
    print("The epoch of the best result：", bestid)
    print("The valid loss of the best model", str(round(his_loss[bestid - 1], 4)))

    engine.model.load_state_dict(torch.load(path + "best_model.pth", map_location=device, weights_only=True))
    
    outputs = []
    test_labels = []

    for iter, (x, y) in enumerate(test_loader):
        testx = x.to(device)
        with torch.no_grad():
            preds = engine.model(testx)
        outputs.append(preds.squeeze())
        test_labels.append(y.squeeze())

    realy = torch.cat(test_labels, dim=0).to(device)

    yhat = torch.cat(outputs, dim=0)
    yhat = yhat[: realy.size(0), ...]

    amae = []
    amape = []
    armse = []
    awmape = []

    test_m = []

    for i in range(args.output_len):
        pred = scaler.inverse_transform(yhat[:, i, :])
        real = scaler.inverse_transform(realy[:, i, :])
        metrics = util.metric(pred, real)
        log = "Evaluate best model on test data for horizon {:d}, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test MAPE: {:.4f}, Test WMAPE: {:.4f}"
        print(log.format(i + 1, metrics[0], metrics[2], metrics[1], metrics[3]))

        test_m = dict(
            test_loss=np.mean(metrics[0]),
            test_rmse=np.mean(metrics[2]),
            test_mape=np.mean(metrics[1]),
            test_wmape=np.mean(metrics[3]),
        )
        test_m = pd.Series(test_m)
        test_result.append(test_m)

        amae.append(metrics[0])
        amape.append(metrics[1])
        armse.append(metrics[2])
        awmape.append(metrics[3])

    log = "On average over 12 horizons, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test MAPE: {:.4f}, Test WMAPE: {:.4f}"
    print(log.format(np.mean(amae), np.mean(armse), np.mean(amape), np.mean(awmape)))

    test_m = dict(
        test_loss=np.mean(amae),
        test_rmse=np.mean(armse),
        test_mape=np.mean(amape),
        test_wmape=np.mean(awmape),
    )
    test_m = pd.Series(test_m)
    test_result.append(test_m)

    test_csv = pd.DataFrame(test_result)
    test_csv.round(8).to_csv(f"{path}/test.csv")
    with open(os.path.join(path,"test_horizons.json"),"w",encoding="utf8") as out:
        json.dump({"method":args.standalone,"best_epoch":bestid,
                   "mae_each_horizon":[float(v) for v in amae],
                   "rmse_each_horizon":[float(v) for v in armse],
                   "mape_each_horizon":[float(v) for v in amape],
                   "wmape_each_horizon":[float(v) for v in awmape]},out,indent=2,allow_nan=False)
    with open(os.path.join(path, "final_summary.json"), "w", encoding="utf8") as stream:
        json.dump({"best_epoch": bestid, "best_validation_mae": float(loss),
                   "test_mae": float(np.mean(amae)), "test_rmse": float(np.mean(armse)),
                   "test_mape": float(np.mean(amape)), "test_wmape": float(np.mean(awmape)),
                   "total_optimizer_steps": int(sum(len(train_loader) for _ in train_time)),
                   "avg_epoch_train_s": float(np.mean(train_time)),
                   "avg_epoch_validation_s": float(np.mean(val_time)),
                   "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0},
                  stream, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print("Total time spent: {:.4f}".format(t2 - t1))
