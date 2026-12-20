import torch
from thermopinn.models import CoordinateMLP
from thermopinn.evaluation.metrics import regression_metrics

def test_network_autodiff():
    m=CoordinateMLP(8,2); x=torch.rand(4,3,requires_grad=True); y=m(x)
    assert y.shape==(4,1) and torch.isfinite(torch.autograd.grad(y.sum(),x)[0]).all()

def test_metrics_identity():
    assert regression_metrics([2.,3.],[2.,3.])["rmse_k"]==0

def test_spectral_kernel_residual_matches_modal_ode():
    from thermopinn.models.mlp import ModalKernel
    kernel = ModalKernel(8).double()
    with torch.no_grad():
        kernel.coefficients.normal_()
    z = torch.tensor([[0.01], [0.5], [2.0], [20.0]], dtype=torch.float64, requires_grad=True)
    g = kernel.response(z)
    dg = torch.autograd.grad(g.sum(), z, create_graph=True)[0]
    s = z / (1 + z)
    raw = g + z*dg + z*g - 1
    scaled = kernel.residual(s)
    assert torch.allclose(raw, s*(1-s)*scaled, atol=1e-12, rtol=1e-9)


def test_spectral_initial_robin_and_source_linearity():
    from thermopinn.models.mlp import RobinSpectralPINN
    p = dict(lx_m=.04, ly_m=.06, nx=5, ny=5, duration_s=10., dt_s=.25,
             rho_kg_m3=1800., cp_j_kg_k=900., k_w_m_k=1.5,
             h_w_m2_k=8., ambient_k=298.15, initial_k=298.15, source_w_m3=20000.)
    model = RobinSpectralPINN(p, output_scale=1., modes=6, degree=8)
    c = torch.tensor([[-1., .2, .3, 0.], [1., -.4, .7, .4]], dtype=torch.float64, requires_grad=True)
    rise = model(c)
    grad = torch.autograd.grad(rise.sum(), c)[0]
    # Outward derivative is +/- 2/L times the normalized-coordinate derivative.
    flux = -p["k_w_m_k"] * torch.tensor([-1., 1.]) * grad[:, 0] * 2/p["lx_m"]
    assert torch.allclose(flux, p["h_w_m2_k"] * rise[:, 0], atol=1e-10)
    zero = c.detach().clone()
    zero[:, 2] = -1
    assert torch.equal(model(zero), torch.zeros((2, 1), dtype=torch.float64))
    twice = c.detach().clone()
    twice[:, 3] = 2.0  # m=2
    base = twice.clone()
    base[:, 3] = 0.0
    assert torch.allclose(model(twice), 2*model(base), atol=1e-12)
