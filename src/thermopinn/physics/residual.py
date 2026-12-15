import torch

def heat_residual(model,coords,rho_cp,k,source):
    c=coords.detach().clone().requires_grad_(True); t=model(c)
    g=torch.autograd.grad(t,c,torch.ones_like(t),create_graph=True)[0]
    tx,ty,tt=g[:,0:1],g[:,1:2],g[:,2:3]
    txx=torch.autograd.grad(tx,c,torch.ones_like(tx),create_graph=True)[0][:,0:1]
    tyy=torch.autograd.grad(ty,c,torch.ones_like(ty),create_graph=True)[0][:,1:2]
    return rho_cp*tt-k*(txx+tyy)-source

def robin_residual(model,coords,normals,h,k,ambient):
    c=coords.detach().clone().requires_grad_(True); t=model(c)
    g=torch.autograd.grad(t,c,torch.ones_like(t),create_graph=True)[0][:,:2]
    return -k*(g*normals).sum(dim=1,keepdim=True)-h*(t-ambient)
