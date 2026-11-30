"""CPU-only regression checks for decoded fraction weekdays and H2 patch.

Does not need the source checkpoint, GPU or real data. Full anchor alignment
is checked by prepare_j1.py when real checkpoints are provided.
"""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from model_fine import TemporalEmbedding
from train_clockfix import correct_clock_forward


def main():
    torch.manual_seed(1)
    emb=TemporalEmbedding(8,time=288,day=7)
    # No change to parameters/state dict or time-of-day embedding.
    x=torch.zeros(3,12,2,2)
    x[...,0]=.5
    x[0,...,1]=1/7
    x[1,...,1]=2/7
    x[2,...,1]=4/7
    original=emb.forward(x)
    corrected=correct_clock_forward(emb,x)
    expected_week=torch.tensor([1,2,4],dtype=torch.long)
    expected=(emb.time_day1[torch.full((3,2),144,dtype=torch.long)]
              +emb.time_week1[expected_week,None].expand(-1,2,-1)).transpose(1,2).unsqueeze(-1)
    assert corrected.shape==(3,8,2,1)
    assert torch.allclose(corrected,expected)
    assert not torch.allclose(corrected,original)
    # Corrected forward uses same two tables and permits gradients.
    corrected.sum().backward()
    assert emb.time_week1.grad is not None
    assert (emb.time_week1.grad.abs().sum(dim=1)>0).sum()>=3
    print("[selfcheck PASS] raw fractional weekdays 1/7,2/7,4/7 mapped to distinct indices; gradients pass")


if __name__=="__main__":
    main()
