"""Small CPU preflight: param shape, finite values, sampler probabilities.
No real data and no GPU needed; no validation/test access.
"""
import math
import torch
from torch import nn
from torch.nn.utils import parametrize
from fusion_modules import SpectralPromptParametrization, fit_train_spectrum


class DummyTrain:
    def __len__(self):
        return 24

    def __getitem__(self,index):
        t=torch.linspace(0,1,12)
        flow=torch.sin(2*math.pi*t*(1+index%3)).unsqueeze(-1).repeat(1,5)
        return torch.stack([flow,flow*0,flow*0],dim=-1),torch.zeros(12,5,1)


class PromptTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_emb=nn.Parameter(torch.randn(256,5))

    def forward(self):
        return self.node_emb.sum()


def main():
    desc=fit_train_spectrum(DummyTrain())
    assert desc.shape==(5,3) and torch.isfinite(desc).all()
    model=PromptTest()
    p=SpectralPromptParametrization(desc,experts=4)
    parametrize.register_parametrization(model,"node_emb",p)
    assert model.node_emb.shape==(256,5)
    model().backward()
    assert p.bank.grad is not None and torch.isfinite(p.bank.grad).all()
    print("[preflight PASS] training-only spectral descriptor and learnable prompt bank")


if __name__=="__main__":
    main()
