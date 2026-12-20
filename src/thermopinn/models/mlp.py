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


class ModalKernel(nn.Module):
    """Fixed Chebyshev feature layer and a trainable linear readout."""
    def __init__(self, degree=48):
        super().__init__()
        if not isinstance(degree, int) or not 1 <= degree <= 96:
            raise ValueError("Chebyshev degree must be in [1, 96]")
        self.degree = degree
        self.coefficients = nn.Parameter(torch.zeros(degree + 1, dtype=torch.float64))

    def features(self, s, derivatives=False):
        u = 2*s - 1
        values = [torch.ones_like(s), u]
        grads = [torch.zeros_like(s), 2*torch.ones_like(s)]
        for _ in range(2, self.degree + 1):
            if derivatives:
                grads.append(4*values[-1] + 2*u*grads[-1] - grads[-2])
            values.append(2*u*values[-1] - values[-2])
        v = torch.cat(values, dim=-1)
        return (v, torch.cat(grads, dim=-1)) if derivatives else v

    def forward(self, s):
        # Clenshaw evaluation avoids materializing every feature per spatial mode.
        u = 2*s - 1
        b1, b2 = torch.zeros_like(s), torch.zeros_like(s)
        for j in range(self.degree, 0, -1):
            b1, b2 = 2*u*b1 - b2 + self.coefficients[j], b1
        return u*b1 - b2 + self.coefficients[0]

    def response(self, z):
        v = 1 / (1 + z)
        s = z * v
        return v + s * v.square() * self(s)

    def design_matrix(self, s):
        values, grads = self.features(s, derivatives=True)
        return (2 - 4*s + 3*s.square()) * values + s * (1-s).square() * grads

    def residual(self, s):
        return self.design_matrix(s) @ self.coefficients[:, None] - 1

    def fit(self, s):
        a = self.design_matrix(s)
        weights = torch.linalg.lstsq(a, torch.ones_like(s), driver="gelsd").solution
        with torch.no_grad():
            self.coefficients.copy_(weights[:, 0])


def _robin_modes(count, bi):
    """Even Robin eigenfunctions on [0, 1], sufficient for uniform forcing."""
    import numpy as np
    from scipy.optimize import brentq

    if count < 1 or bi < 0:
        raise ValueError("positive mode count and nonnegative Bi required")
    roots = []
    for n in range(count):
        lo, hi = 2*n*np.pi, (2*n+1)*np.pi
        if bi == 0:
            roots.append(lo)
        else:
            roots.append(brentq(lambda u: u*np.sin(u/2) - bi*np.cos(u/2), lo, hi))
    mu = np.asarray(roots)
    norm = np.sqrt(0.5 + 0.5*np.sinc(mu/np.pi))
    integral = np.sinc(mu/(2*np.pi)) / norm
    return mu, norm, integral


class RobinSpectralPINN(nn.Module):
    """Separable rectangular heat model with exact Robin and initial conditions.

    Restricted to uniform constant source and uniform initial temperature equal
    to ambient. Input uses the same normalized coordinates as CoordinateMLP.
    """
    def __init__(self, physics, output_scale, modes=12, degree=48, input_dim=4):
        super().__init__()
        from thermopinn.physics.solver import HeatConfig
        p = HeatConfig(**physics)
        p.validate()
        if p.initial_k != p.ambient_k:
            raise ValueError("spectral model requires initial_k == ambient_k")
        if input_dim not in (3, 4):
            raise ValueError("input_dim must be 3 or 4")
        self.input_dim = input_dim
        self.physics = dict(physics)
        self.output_scale = float(output_scale)
        self.kernel = ModalKernel(degree).double()
        for axis, length in (("x", p.lx_m), ("y", p.ly_m)):
            mu, norm, integral = _robin_modes(modes, p.h_w_m2_k * length / p.k_w_m_k)
            for key, value in (("mu", mu), ("norm", norm), ("integral", integral)):
                self.register_buffer(axis + "_" + key, torch.tensor(value, dtype=torch.float64))
        alpha = p.k_w_m_k / (p.rho_kg_m3 * p.cp_j_kg_k)
        rates = alpha * ((self.x_mu / p.lx_m).square()[:, None]
                         + (self.y_mu / p.ly_m).square()[None, :])
        self.register_buffer("rates", rates)
        self.register_buffer("source_weights", self.x_integral[:, None] * self.y_integral[None, :])
        self.duration = p.duration_s
        self.source_rate = p.source_w_m3 / (p.rho_kg_m3 * p.cp_j_kg_k)

    def forward(self, coords):
        c = coords.double()
        t = (c[:, 2:3] + 1) * (self.duration / 2)
        m = 1 + c[:, 3:4] / 2 if self.input_dim == 4 else torch.ones_like(t)
        ex = torch.cos(c[:, 0:1] * self.x_mu / 2) / self.x_norm
        ey = torch.cos(c[:, 1:2] * self.y_mu / 2) / self.y_norm
        z = t[:, :, None] * self.rates
        g = self.kernel.response(z.reshape(-1, 1)).reshape(z.shape)
        field = (ex[:, :, None] * ey[:, None, :] * self.source_weights * g).sum(dim=(1, 2))
        return field[:, None] * t * m * self.source_rate / self.output_scale


def build_model(spec):
    """Load both original coordinate checkpoints and spectral checkpoints."""
    spec = dict(spec)
    architecture = spec.pop("architecture", "coordinate")
    if architecture == "coordinate":
        return CoordinateMLP(**spec)
    if architecture == "robin_spectral":
        return RobinSpectralPINN(**spec)
    raise ValueError(f"unknown architecture: {architecture}")
