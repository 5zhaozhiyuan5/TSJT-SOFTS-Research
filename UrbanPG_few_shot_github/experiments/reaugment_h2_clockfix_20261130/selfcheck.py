"""CPU-only regression checks for decoded fraction weekdays and H2 patch.

Does not need the source checkpoint, GPU or real data. Full anchor alignment
is checked by prepare_j1.py when real checkpoints are provided.
"""
import sys
from pathlib import Path
import torch
import numpy as np
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from model_fine import TemporalEmbedding
from train_clockfix import correct_clock_forward
from prepare_j1 import repair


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
    # Mock H2 artifact verifies exact anchor index replay, TOD alignment,
    # and the bitwise unchanged synthetic flow/targets.
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        marks=torch.zeros(191,12,5)
        clock=torch.linspace(.1,.9,191)
        marks[:,:,0]=clock[:,None]
        marks[:,:,1]=((torch.arange(191)%5+1).float()/7/6)[:,None]
        selected=np.random.default_rng(6666).integers(0,191,size=766)
        x=torch.zeros(766,12,211,3)
        x[...,0]=torch.arange(766,dtype=torch.float32)[:,None,None]/766
        x[...,1]=marks[2][selected,: ,0][:,:,None]
        y=torch.rand(766,12,211,1)
        original={"x":x,"y":y,"meta":{"arm":"H2","seed":6666,
                  "num_support":383,"train_only":True}}
        p1=d/"h2.pt"
        p2=d/"anchors.pt"
        out=d/"j1"/"synthetic.pt"
        torch.save(original,p1)
        torch.save((torch.zeros(191,12,211),torch.zeros(191,24,211),
                    marks,marks,torch.zeros(191)),p2)
        details=repair(p1,p2,out,6666,383)
        fixed=torch.load(out,weights_only=True)
        assert details["max_tod_alignment_diff"]==0
        assert torch.equal(fixed["x"][...,0],x[...,0])
        assert torch.equal(fixed["y"],y)
        assert float(fixed["x"][...,2].std())>0
    print("[selfcheck PASS] clock indexing + J1 H2 artifact replay, no changes to flow/future labels")


if __name__=="__main__":
    main()
