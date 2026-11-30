"""Apply a narrowly scoped UrbanPG weekday decoder correction.

Original model_fine.TemporalEmbedding treated fractional weekday
(weekday/7) as an integer directly, mapping every real weekday in [0,1)
to 0. This wrapper maps the fractional value back to weekday 0..6.

The checkpoint/state dict structure and learned architecture are unchanged.
Both real and synthetic data use this same corrected encoder; therefore
compare C0/C1/J1 under the same correction, not just against old E0/H2.
"""
import json
import math
import sys
from pathlib import Path
import torch

# train_fine is in UrbanPG_few_shot_github/
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def correct_clock_forward(self,x):
    if x.ndim!=4 or x.shape[-1]!=2:
        raise ValueError("Expected time inputs [B,12,N,2]")
    _,length,nodes,_=x.shape
    tod=x[...,0].float()
    dow=x[...,1].float()
    if not torch.isfinite(tod).all() or not torch.isfinite(dow).all():
        raise FloatingPointError("Nonfinite clock channels")
    if tod.min()<-1e-5 or tod.max()>1.+1e-5:
        raise ValueError("Time-of-day should be normalized to [0,1]")
    if dow.min()<-1e-5 or dow.max()>1.+1e-5:
        raise ValueError("Weekday should be normalized to [0,1] for this branch")
    # Real UrbanPG's weekday feature is dow/7. Recover integer weekday index.
    weekday_indices=(dow[:,-1,:]*7).round().long().clamp_(0,self.time_week1.size(0)-1)
    day_indices=(tod[:,-1,:]*self.time).floor().long().clamp_(0,self.time-1)
    return (self.time_day1[day_indices]+self.time_week1[weekday_indices]).transpose(1,2).unsqueeze(-1)


def main():
    # Keep original trainer, optimizer, loss, seed, checkpoint and data I/O.
    import model_fine
    model_fine.TemporalEmbedding.forward=correct_clock_forward
    print("[CLOCKFIX] Weekday normalized fraction -> rounded 0..6 index; time-of-day unchanged",flush=True)
    import runpy
    runpy.run_module("train_fine",run_name="__main__",alter_sys=False)


if __name__=="__main__":
    main()
