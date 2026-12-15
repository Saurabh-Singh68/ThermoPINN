import torch
from thermopinn.models import CoordinateMLP
from thermopinn.evaluation.metrics import regression_metrics

def test_network_autodiff():
    m=CoordinateMLP(8,2); x=torch.rand(4,3,requires_grad=True); y=m(x)
    assert y.shape==(4,1) and torch.isfinite(torch.autograd.grad(y.sum(),x)[0]).all()

def test_metrics_identity():
    assert regression_metrics([2.,3.],[2.,3.])["rmse_k"]==0
