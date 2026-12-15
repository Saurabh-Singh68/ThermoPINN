import torch
from torch import nn

class CoordinateMLP(nn.Module):
    """Small tanh MLP for (x,y,t), optionally conditioned on source multiplier."""
    def __init__(self,width=48,depth=3,input_dim=3):
        super().__init__()
        if width<2 or depth<1 or input_dim not in (3, 4):
            raise ValueError("width >= 2, depth >= 1, and input_dim in {3,4} required")
        layers=[]; n=input_dim
        for _ in range(depth):
            layer=nn.Linear(n,width); nn.init.xavier_uniform_(layer.weight); nn.init.zeros_(layer.bias)
            layers.extend([layer,nn.Tanh()]); n=width
        out=nn.Linear(n,1); nn.init.xavier_uniform_(out.weight); nn.init.zeros_(out.bias)
        layers.append(out); self.network=nn.Sequential(*layers)
    def forward(self,x): return self.network(x)
