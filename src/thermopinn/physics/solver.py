"""Cell-centered finite-volume heat solver with convective Robin boundaries."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix, eye, kron, lil_matrix
from scipy.sparse.linalg import splu

@dataclass(frozen=True)
class HeatConfig:
    lx_m: float=0.04
    ly_m: float=0.04
    nx: int=21
    ny: int=21
    duration_s: float=10.0
    dt_s: float=0.25
    rho_kg_m3: float=1800.0
    cp_j_kg_k: float=900.0
    k_w_m_k: float=1.5
    h_w_m2_k: float=8.0
    ambient_k: float=298.15
    initial_k: float=298.15
    source_w_m3: float=20000.0

    def validate(self):
        if min(self.lx_m,self.ly_m,self.duration_s,self.dt_s,self.rho_kg_m3,self.cp_j_kg_k,self.k_w_m_k)<=0:
            raise ValueError("length, time, density, heat capacity, and conductivity must be positive")
        if self.h_w_m2_k<0 or min(self.nx,self.ny)<3:
            raise ValueError("h must be nonnegative and each grid dimension >= 3")

def _axis(n,dx,k,cap,h):
    a=lil_matrix((n,n),dtype=np.float64); b=np.zeros(n)
    rate=k/(cap*dx*dx)
    for i in range(n):
        if i>0: a[i,i-1]=rate; a[i,i]-=rate
        if i<n-1: a[i,i+1]=rate; a[i,i]-=rate
    g=h/(1+h*dx/(2*k)) if h else 0.0
    for i in (0,n-1):
        a[i,i]-=g/(cap*dx); b[i]+=g/(cap*dx)
    return a.tocsr(),b

def solve_heat(config: HeatConfig):
    """Advance temperature with Crank-Nicolson and sparse direct solves."""
    config.validate()
    nx,ny=config.nx,config.ny; dx=config.lx_m/nx; dy=config.ly_m/ny
    cap=config.rho_kg_m3*config.cp_j_kg_k
    ax,bx=_axis(nx,dx,config.k_w_m_k,cap,config.h_w_m2_k)
    ay,by=_axis(ny,dy,config.k_w_m_k,cap,config.h_w_m2_k)
    L=kron(csr_matrix(np.eye(ny)),ax,format="csc")+kron(ay,csr_matrix(np.eye(nx)),format="csc")
    ambient=np.tile(bx,ny)+np.repeat(by,nx)
    nsteps=int(np.ceil(config.duration_s/config.dt_s))
    times=np.linspace(0,config.duration_s,nsteps+1)
    temp=np.full(nx*ny,config.initial_k,dtype=np.float64)
    fields=np.empty((nsteps+1,ny,nx),dtype=np.float32); fields[0]=temp.reshape(ny,nx)
    src=config.source_w_m3/cap; I=eye(nx*ny,format="csc")
    for j,dt in enumerate(np.diff(times),start=1):
        lhs=(I-.5*dt*L).tocsc()
        rhs=(I+.5*dt*L)@temp+dt*(ambient*config.ambient_k+src)
        temp=splu(lhs).solve(rhs); fields[j]=temp.reshape(ny,nx)
    return {"x_m":(np.arange(nx)+.5)*dx,"y_m":(np.arange(ny)+.5)*dy,
            "time_s":times,"temperature_k":fields,"dx_m":dx,"dy_m":dy}
