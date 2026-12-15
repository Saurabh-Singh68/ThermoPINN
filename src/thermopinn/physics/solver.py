"""Cell-centered finite-volume heat solver with convective Robin boundaries."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import csr_matrix, eye, kron, lil_matrix
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class HeatConfig:
    lx_m: float = 0.04
    ly_m: float = 0.04
    nx: int = 21
    ny: int = 21
    duration_s: float = 10.0
    dt_s: float = 0.25
    rho_kg_m3: float = 1800.0
    cp_j_kg_k: float = 900.0
    k_w_m_k: float = 1.5
    h_w_m2_k: float = 8.0
    ambient_k: float = 298.15
    initial_k: float = 298.15
    source_w_m3: float = 20000.0

    def validate(self):
        values = (self.lx_m, self.ly_m, self.duration_s, self.dt_s,
                  self.rho_kg_m3, self.cp_j_kg_k, self.k_w_m_k,
                  self.h_w_m2_k, self.ambient_k, self.initial_k, self.source_w_m3)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("all heat configuration values must be finite")
        if min(self.lx_m, self.ly_m, self.duration_s, self.dt_s,
               self.rho_kg_m3, self.cp_j_kg_k, self.k_w_m_k) <= 0:
            raise ValueError("lengths, times, density, heat capacity, and conductivity must be positive")
        if self.h_w_m2_k < 0 or not isinstance(self.nx, int) or not isinstance(self.ny, int) or min(self.nx, self.ny) < 3:
            raise ValueError("h must be nonnegative and each grid dimension at least 3")


def _axis_operator(n, dx, conductivity, volumetric_capacity, h):
    """One-dimensional diffusion rate operator and ambient forcing for cell centers."""
    a = lil_matrix((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    interior_rate = conductivity / (volumetric_capacity * dx * dx)
    for i in range(n):
        if i > 0:
            a[i, i - 1] = interior_rate
            a[i, i] -= interior_rate
        if i < n - 1:
            a[i, i + 1] = interior_rate
            a[i, i] -= interior_rate

    # Combine conduction through the boundary half-cell and convection at the face.
    face_conductance = h / (1.0 + h * dx / (2.0 * conductivity)) if h else 0.0
    for i in (0, n - 1):
        a[i, i] -= face_conductance / (volumetric_capacity * dx)
        b[i] += face_conductance / (volumetric_capacity * dx)
    return a.tocsr(), b


def solve_heat(config: HeatConfig, initial_field=None):
    """Solve transient conduction using Crank-Nicolson in time.

    If supplied, initial_field must have shape (ny, nx) and represent cell-center
    temperatures in kelvin. The volumetric source and ambient temperature are
    constant as specified by config.
    """
    config.validate()
    nx, ny = config.nx, config.ny
    dx, dy = config.lx_m / nx, config.ly_m / ny
    volumetric_capacity = config.rho_kg_m3 * config.cp_j_kg_k

    ax, bx = _axis_operator(nx, dx, config.k_w_m_k, volumetric_capacity, config.h_w_m2_k)
    ay, by = _axis_operator(ny, dy, config.k_w_m_k, volumetric_capacity, config.h_w_m2_k)
    # Flattening convention is C-order: x varies fastest within each y row.
    operator = (
        kron(csr_matrix(np.eye(ny)), ax, format="csc")
        + kron(ay, csr_matrix(np.eye(nx)), format="csc")
    )
    ambient_forcing = np.tile(bx, ny) + np.repeat(by, nx)

    nsteps = int(np.ceil(config.duration_s / config.dt_s))
    times = np.linspace(0.0, config.duration_s, nsteps + 1)
    if initial_field is None:
        temperature = np.full(nx * ny, config.initial_k, dtype=np.float64)
    else:
        initial_field = np.asarray(initial_field, dtype=np.float64)
        if initial_field.shape != (ny, nx) or not np.isfinite(initial_field).all():
            raise ValueError(f"initial_field must be finite with shape {(ny, nx)}")
        temperature = initial_field.reshape(-1).copy()

    fields = np.empty((nsteps + 1, ny, nx), dtype=np.float64)
    fields[0] = temperature.reshape(ny, nx)
    source_rate = config.source_w_m3 / volumetric_capacity
    identity = eye(nx * ny, format="csc")

    for index, dt in enumerate(np.diff(times), start=1):
        lhs = (identity - 0.5 * dt * operator).tocsc()
        rhs = (
            (identity + 0.5 * dt * operator) @ temperature
            + dt * (ambient_forcing * config.ambient_k + source_rate)
        )
        temperature = splu(lhs).solve(rhs)
        fields[index] = temperature.reshape(ny, nx)

    return {
        "x_m": (np.arange(nx) + 0.5) * dx,
        "y_m": (np.arange(ny) + 0.5) * dy,
        "time_s": times,
        "temperature_k": fields,
        "dx_m": dx,
        "dy_m": dy,
    }
