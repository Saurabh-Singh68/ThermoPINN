import torch
from torch import nn

class CoordinateMLP(nn.Module):
    """Small tanh coordinate network with Xavier initialization."""
    def __init__(self,width=48,depth=3):
        super().__init__()
        if width<2 or depth<1: raise ValueError("width >= 2 and depth >= 1 required")
        layers=[]; n=3
        for _ in range(depth):
            layer=nn.Linear(n,width); nn.init.xavier_uniform_(layer.weight); nn.init.zeros_(layer.bias)
            layers.extend([layer,nn.Tanh()]); n=width
        out=nn.Linear(n,1); nn.init.xavier_uniform_(out.weight); nn.init.zeros_(out.bias)
        layers.append(out); self.network=nn.Sequential(*layers)
    def forward(self,x): return self.network(x)
