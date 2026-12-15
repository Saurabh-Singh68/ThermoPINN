import torch
from thermopinn.physics.residual import heat_residual

def residual_resample(model,candidates,count,rho_cp,k,source):
    with torch.enable_grad(): weights=heat_residual(model,candidates,rho_cp,k,source).detach().abs().flatten()
    probs=(weights+torch.finfo(weights.dtype).eps); probs=probs/probs.sum()
    return candidates[torch.multinomial(probs,int(count),replacement=True)]
