"""H1/H2: UrbanPG prompt-model zoo for ReAugment.

H1: change the Model Zoo architecture only, retain EXACT original
    variance / reconstruction-error sigmoid GRPO reward.
H2: same H1 zoo and anchor points, task-aware reward with moderate
    forecast difficulty and reconstruction-fidelity controls.

Only target TRAIN support windows are used for training/reward calibration.
No target validation/test labels, and no TRAIN embargoed query leakage.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from reaugment_urbanpg import (UrbanPGReAugment, urbanpg_inputs,
                               PretrainUrbanPG, UrbanPG, DatasetPreset,
                               ReAugmentConfig)


class UrbanPGPromptZooReAugment(UrbanPGReAugment):
    def __init__(self, *args, arm="H1", **kwargs):
        super().__init__(*args, **kwargs)
        if arm not in ("H1", "H2"):
            raise ValueError("Only H1/H2 supported")
        self.arm = arm
        self.prompt_zoo_stats = {}
        self.h2_reward_detail = {}
        self.difficulty_center = None
        self.difficulty_scale = None
        self.fidelity_scale = None

    def _make_prompt_model(self, seed):
        if not self.pretrained_path or not Path(self.pretrained_path).is_file():
            raise FileNotFoundError("Pretrained UrbanPG checkpoint required.")
        torch.manual_seed(seed)
        shared = PretrainUrbanPG(self.device, 3, 256, 12, 12).to(self.device)
        state = torch.load(self.pretrained_path, map_location=self.device, weights_only=True)
        shared.load_state_dict(state, strict=False)
        for param in shared.parameters():
            param.requires_grad_(False)
        model = UrbanPG(self.device, 3, 256, self.fewshot_tensors[0].shape[-1],
                        12, 12, .1, shared).to(self.device)
        model.train()
        # Do not update pretrained running statistics during prompt-only adaptation.
        model.conv.eval()
        model.st_module.eval()
        model.regression_layer.eval()
        trainable = [(name, p) for name,p in model.named_parameters() if p.requires_grad]
        # Guard against unintentionally fine-tuning the shared source backbone.
        if not trainable or any(name.startswith(("conv.", "st_module.", "regression_layer."))
                                for name,_ in trainable):
            raise RuntimeError("Prompt-zoo backbone unexpectedly trainable.")
        return model, [p for _,p in trainable]

    @staticmethod
    def _losses(model, x, y, xm):
        pred = model(urbanpg_inputs(x, xm), training=False).squeeze(-1)
        true = y[:, -12:, :]
        return ((pred - true) ** 2).mean(dim=(1, 2))

    def _build_model_zoo(self):
        # Contiguous folds prevent near-duplicate overlapping time windows
        # from appearing on opposite sides of randomly shuffled folds.
        tensors = self.fewshot_tensors
        n = tensors[0].shape[0]
        k = self.cfg.model_zoo_size
        if k < 2 or n < k * 20:
            raise ValueError("Prompt Model Zoo requires >=2 models and >=20 windows/fold")
        folds = np.array_split(np.arange(n), k)
        self.model_zoo = []
        telemetry = []
        for j, heldout in enumerate(folds):
            seed = self.cfg.seed + 1000 + j
            self._set_seed(seed)
            model, params = self._make_prompt_model(seed)
            training_indices = np.concatenate([f for z,f in enumerate(folds) if z!=j])
            train_set = TensorDataset(*(t[training_indices] for t in tensors))
            loader = DataLoader(train_set, batch_size=self.cfg.zoo_batch_size,
                                shuffle=True, drop_last=False, num_workers=0)
            optimizer = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
            start = time.monotonic()
            history = []
            for epoch in range(self.cfg.zoo_epochs):
                model.train()
                model.conv.eval()
                model.st_module.eval()
                model.regression_layer.eval()
                losses = []
                for bx,by,bxm,_ in loader:
                    bx,by,bxm = bx.to(self.device),by.to(self.device),bxm.to(self.device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = self._losses(model,bx,by,bxm).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite prompt zoo training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    optimizer.step()
                    losses.append(float(loss.item()))
                history.append(float(np.mean(losses)))
            model.eval()
            with torch.no_grad():
                in_loss = self._sample_losses_for_model(model,
                    tuple(t[training_indices] for t in tensors)).mean().item()
                out_loss = self._sample_losses_for_model(model,
                    tuple(t[heldout] for t in tensors)).mean().item()
            info = {"model":j+1,"seed":seed,"train_windows":len(training_indices),
                    "heldout_windows":len(heldout),"train_mse":float(in_loss),
                    "heldout_mse":float(out_loss),"epoch_training_mse":history,
                    "elapsed_s":round(time.monotonic()-start,2),
                    "trainable_parameters":sum(p.numel() for p in params)}
            telemetry.append(info)
            self.model_zoo.append(model)
            print("[prompt-zoo] "+json.dumps(info),flush=True)
        self.prompt_zoo_stats={"k":k,"models":telemetry,
                               "fitting":"contiguous-block-holdout; each model trains on other folds",
                               "note":"Anchor/reward ensemble uses all three models; heldout losses are diagnostic only."}
        (self._metrics_dir/"prompt_zoo.json").write_text(
            json.dumps(self.prompt_zoo_stats,indent=2),encoding="utf8")
        # Standard ReAugment anchor selection invokes self._sample_losses_for_model.
        # H1 and H2 therefore use an identical, task-specific prompt-zoo source.
        self._set_seed(self._augment_seed())

    def _sample_losses_for_model(self,model,tensors):
        x,y,xm,_=tensors
        dataset=TensorDataset(x,y,xm)
        loader=DataLoader(dataset,batch_size=16,shuffle=False,num_workers=0)
        result=[]
        model.eval()
        with torch.no_grad():
            for bx,by,bxm in loader:
                mse=self._losses(model,bx.to(self.device),by.to(self.device),
                                 bxm.to(self.device))
                result.append(mse.detach().cpu())
        return torch.cat(result)

    def _score_components(self, generated_sequence, original_sequence,
                          x_mark, y_mark, y_target):
        x_hat,y_hat,xm,_=self._split_generated_pair(
            generated_sequence,x_mark,y_mark,y_target)
        with torch.no_grad():
            errs=[self._losses(m,x_hat,y_hat,xm) for m in self.model_zoo]
            err=torch.stack(errs,dim=1)
            variance=err.var(dim=1,unbiased=False)
            difficulty=err.mean(dim=1)
            rec=((generated_sequence-original_sequence)**2).mean(dim=(1,2))
        if not torch.isfinite(err).all():
            raise FloatingPointError("Nonfinite prompt-zoo predictions")
        return variance,difficulty,rec

    def _identify_anchor_points(self):
        # Keep original ReAugment variance-of-model-error anchor ranking;
        # calibrate H2 using real TRAIN support, never validation/test.
        super()._identify_anchor_points()
        with torch.no_grad():
            e=torch.stack([self._sample_losses_for_model(m,self.fewshot_tensors)
                           for m in self.model_zoo],dim=1).mean(1)
            q=torch.quantile(e,torch.tensor([.25,.5,.75]))
            self.difficulty_center = float(q[2].item())
            self.difficulty_scale = max(float((q[2]-q[0]).item()),1e-4)
            x=self.fewshot_tensors[0]
            self.fidelity_scale = max(float(x.var(dim=1,unbiased=False).mean().item()),1e-3)
        stats={"real_train_mean_error_quantiles_q25_q50_q75":q.tolist(),
               "difficulty_center":self.difficulty_center,
               "difficulty_scale":self.difficulty_scale,
               "fidelity_scale":self.fidelity_scale}
        (self._metrics_dir/"reward_calibration.json").write_text(
            json.dumps(stats,indent=2),encoding="utf8")
        print("[reward-calibration] "+json.dumps(stats),flush=True)

    def generate(self,save_to):
        payload=super().generate(save_to)
        payload["meta"]["arm"]=self.arm
        payload["meta"]["zoo_kind"]="UrbanPG frozen-backbone prompt-only"
        payload["meta"]["reward_recipe"]=("original_zoo" if self.arm=="H1"
                                            else "zoo_plus_difficulty_fidelity")
        torch.save(payload,save_to)
        Path(save_to).with_suffix(".json").write_text(
            json.dumps(payload["meta"],ensure_ascii=False,indent=2),encoding="utf8")
        return payload

    def _zoo_variance_reward(self,generated_sequence,original_sequence,
                             x_mark,y_mark,y_target):
        # H1 EXACT upstream reward formula, but with UrbanPG prompt models.
        variance,difficulty,rec=self._score_components(
            generated_sequence,original_sequence,x_mark,y_mark,y_target)
        base=torch.sigmoid(self.cfg.reward_eta*variance/(rec+self.cfg.reward_eps))
        if self.arm=="H1":
            combined=base
            hardness=torch.zeros_like(base)
            penalty=torch.zeros_like(base)
        else:
            # Moderate difficulty is useful; extremely high-error outliers
            # should not be rewarded. Gaussian bump centred at TRAIN 75th percentile.
            z=(difficulty-self.difficulty_center)/self.difficulty_scale
            hardness=torch.exp(-.5*z.square())
            # Saturating distortion penalty; bounded per sample.
            penalty=rec/(rec+self.fidelity_scale)
            combined=base + .15*hardness - .05*penalty
        self.reward_calls+=1
        row={"call":self.reward_calls,"grpo_step":self.grpo_step,"arm":self.arm,
             "base_mean":float(base.mean()),"base_std":float(base.std(unbiased=False)),
             "model_error_variance_mean":float(variance.mean()),
             "difficulty_mean":float(difficulty.mean()),"rec_mse_mean":float(rec.mean()),
             "hardness_mean":float(hardness.mean()),"fidelity_penalty_mean":float(penalty.mean()),
             "reward_mean":float(combined.mean()),"reward_std":float(combined.std(unbiased=False)),
             "reward_min":float(combined.min()),"reward_max":float(combined.max()),
             "elapsed_s":round(time.monotonic()-self._start_time,2)}
        if not all(math.isfinite(v) for v in row.values() if isinstance(v,float)):
            raise FloatingPointError("Invalid GRPO reward: "+str(row))
        if self.reward_log_path:
            with self.reward_log_path.open("a",encoding="utf8") as f:
                f.write(json.dumps(row)+"\n")
        if self.reward_calls % 10==1:
            print("[prompt-reward] "+json.dumps(row),flush=True)
        return combined


def parse():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="./data/CAD5_few_shot")
    p.add_argument("--out",required=True)
    p.add_argument("--work_dir",required=True)
    p.add_argument("--reward_log_path",required=True)
    p.add_argument("--pretrained_weights_path",required=True)
    p.add_argument("--arm",choices=("H1","H2"),required=True)
    p.add_argument("--seed",type=int,default=6666)
    p.add_argument("--device",default="cuda")
    p.add_argument("--zoo_epochs",type=int,default=5)
    p.add_argument("--model_zoo_size",type=int,default=3)
    return p.parse_args()


def main():
    a=parse()
    if not Path(a.pretrained_weights_path).is_file():
        raise FileNotFoundError(a.pretrained_weights_path)
    if a.model_zoo_size < 2:
        raise ValueError("Model zoo size must be >= 2")
    cfg=ReAugmentConfig(
        seed=a.seed,device=a.device,work_dir=a.work_dir,
        num_workers=0,seq_len=12,label_len=12,pred_len=12,
        d_model=128,d_ff=128,n_heads=4,e_layers=2,
        zoo_lr=5e-4,zoo_batch_size=16,zoo_epochs=a.zoo_epochs,
        model_zoo_size=a.model_zoo_size,
        vmae_lr=5e-4,vmae_batch_size=16,vmae_epochs=10,
        grpo_lr=1e-3,grpo_epochs=5,grpo_group_size=4,
        augmentation_multiplier=2.0,augment_target=True,save_checkpoints=True)
    runner=UrbanPGPromptZooReAugment(
        cfg,DatasetPreset("UrbanPG","custom",a.data,"","t"),
        a.data,holdout_fraction=.2,gain_weight=0.0,
        pretrained_path=a.pretrained_weights_path,
        gain_warmup_steps=8,gain_batch_size=8,
        reward_mode="zoo",generation_temperature=1.0,
        reward_log_path=a.reward_log_path,arm=a.arm)
    runner.generate(a.out)
    print("[complete] "+a.arm+" generated="+a.out,flush=True)


if __name__=="__main__":
    main()
