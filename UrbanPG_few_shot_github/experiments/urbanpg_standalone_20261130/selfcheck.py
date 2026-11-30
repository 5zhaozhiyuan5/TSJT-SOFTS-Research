"""CPU-only preflight for standalone UrbanPG fusion modules."""
import math
import torch
from torch import nn
from torch.nn.utils import parametrize
from modules import SpectralPromptParametrization, fit_train_spectrum, augment_real_online, PromptEMAReference

class DemoTrain:
    def __len__(self):return 30
    def __getitem__(self,i):
        t=torch.arange(12,dtype=torch.float32)
        flow=(2+torch.sin(t*(i%3+1)*.25)).unsqueeze(-1).repeat(1,5)
        x=torch.zeros(12,5,3)
        x[...,0]=flow
        return x,torch.zeros(12,5,1)

class DemoModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_emb=nn.Parameter(torch.randn(256,5))
    def forward(self):
        return self.node_emb.sum()

class Scaler:
    mean=5.
    std=2.
    def inverse_transform(self,v):
        return v*self.std+self.mean

class TinyForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale=nn.Parameter(torch.tensor(.7))
    def forward(self,x,training=False):
        return x[...,0:1]*self.scale

def main():
    d=fit_train_spectrum(DemoTrain())
    assert d.shape==(5,3) and torch.isfinite(d).all()
    net=DemoModel()
    adapter=SpectralPromptParametrization(d,channels=256,experts=4)
    parametrize.register_parametrization(net,"node_emb",adapter)
    assert net.node_emb.shape==(256,5)
    net().backward()
    assert adapter.bank.grad is not None
    xx=torch.zeros(4,12,5,3)
    xx[...,0]=torch.rand(4,12,5)+2
    xx[...,1]=torch.arange(4).view(4,1,1)*.1
    yy=torch.rand(4,12,5)+2
    mx,my,details=augment_real_online(xx,yy,.15,Scaler())
    assert mx.shape==xx.shape and my.shape==yy.shape
    assert torch.equal(mx[...,1:],xx[...,1:])
    assert torch.isfinite(my).all()
    assert details["mix_strength"]==.15
    online=TinyForecaster()
    reference=PromptEMAReference(online,decay=.9)
    with torch.no_grad():
        online.scale.fill_(.3)
    ytrue=torch.rand(4,12,5,1)+2.
    current=Scaler().inverse_transform(online(xx))
    label=Scaler().inverse_transform(ytrue)
    w,info=reference.weights(online,xx,current,label,Scaler())
    assert w.shape==(4,) and torch.isfinite(w).all()
    assert float(w.min())>=.5 and float(w.max())<=1.5
    assert info["rho_std"]>=0
    reference.update(online)
    assert reference.steps==1
    print("[standalone selfcheck PASS] FAF reference weights, OATS real-only mixing, SEMPO gradients")

if __name__=="__main__":
    main()
