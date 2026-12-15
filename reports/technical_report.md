# ThermoPINN technical report

## Scope
Synthetic 2D homogeneous conduction benchmark with constant isotropic properties, volumetric source, and Robin cooling. It is not a full electrochemical battery model and omits reaction and entropic heat, layered anisotropy, tabs, contact resistance, radiation, degradation, and detailed coolant flow.

## Governing model and loss derivation
For a fixed, homogeneous solid with no bulk motion, local energy conservation equates sensible-energy accumulation to conductive heat flux plus volumetric generation:

\[
\rho c_p\,\frac{\partial T}{\partial t}
=-\nabla\cdot\mathbf q+Q,\qquad \mathbf q=-k\nabla T,
\]

so that

\[
\rho c_p T_t=\nabla\cdot(k\nabla T)+Q.
\]

Here \(T\) is K, \(t\) is s, density \(\rho\) is kg m\(^{-3}\), specific heat \(c_p\) is J kg\(^{-1}\) K\(^{-1}\), heat flux \(\mathbf q\) is W m\(^{-2}\), conductivity \(k\) is W m\(^{-1}\) K\(^{-1}\), and volumetric generation \(Q\) is W m\(^{-3}\). Both sides therefore have units W m\(^{-3}\). For constant scalar isotropic \(k\), \(\nabla\cdot(k\nabla T)=k\nabla^2T\).

The computational domain is \(\Omega=[0,L_x]\times[0,L_y]\) and \(t\in[0,t_f]\). The initial state is uniform, \(T(x,y,0)=T_0\). On all four faces the ambient convection model is \(-k\nabla T\cdot\mathbf n=h(T-T_\infty)\), where \(\mathbf n\) is the outward unit normal and \(h\) is W m\(^{-2}\) K\(^{-1}\). The synthetic benchmark assumes constant material coefficients, constant uniform source per trajectory, and a fixed ambient temperature. Sensor locations are seeded random cell centers, shared across trajectories; measurements sample solver fields at configured times with optional independent Gaussian noise. Splits are by entire source-condition trajectory, so a held-out multiplier is not observed during training.

A useful analysis scaling is \(\theta=(T-T_\infty)/\Delta T\), \(\mathbf x^*=\mathbf x/L\), and \(\tau=kt/(\rho c_pL^2)\), where \(L\) is a characteristic length. With \(Q_0\) a source scale and \(\Delta T=Q_0L^2/k\), the equation becomes \(\theta_\tau=\nabla_*^2\theta+Q/Q_0\), and the Robin condition becomes \(-\nabla_*\theta\cdot\mathbf n=Bi\,\theta\), with \(Bi=hL/k\). In implementation the network inputs are mapped to [-1,1] and outputs scaled by a characteristic source-driven temperature; automatic differentiation through this map returns derivatives in physical coordinates, and the residual itself is evaluated dimensionally.

For sensor observations \(\mathcal D\), interior collocation set \(\mathcal C\), boundary set \(\mathcal B\), and initial set \(\mathcal I\), the objective is

\[
\mathcal L=\lambda_d\mathcal L_d+\lambda_p\mathcal L_p+\lambda_b\mathcal L_b+\lambda_i\mathcal L_i.
\]

\(\mathcal L_d\) is mean squared, output-scaled discrepancy from sparse temperatures; \(\mathcal L_p\) penalizes the heat-equation residual at interior points; \(\mathcal L_b\) penalizes the outward Robin flux mismatch; and \(\mathcal L_i\) enforces the initial temperature. The weights balance terms with different units and scales. Adaptive weighting in this code is a bounded exponential moving average of scalar loss magnitudes; it does not equalize parameter-gradient norms. Data loss anchors the inverse field to measurements, PDE loss discourages physically inconsistent interpolation, and BC/IC losses supply constraints that sparse data may not cover.

All YAML property values are **synthetic placeholders** with units and ranges recorded in `configs/parameter_registry.yaml`. They are not cited battery-cell properties. This model omits electrochemistry, reversible heat, layered anisotropy, tabs, contact resistance, radiation, aging, and coolant dynamics.

## Solver and validation
Cell-centered finite-volume spatial discretization, half-cell conduction resistance at convective faces, and Crank-Nicolson time integration. Unit tests cover equilibrium, uniform-source energy balance, source response, and an insulated Fourier mode. `experiments/solver_refinement.py` compares the finite-volume solution against an analytical insulated Fourier mode and the time-stepped solution against the semi-discrete eigenmode:

| Study | Resolution / step | RMSE (K) |
|---|---:|---:|
| Spatial | n=8, dt=0.2 s | 2.3277e-3 |
| Spatial | n=16, dt=0.2 s | 5.8347e-4 |
| Spatial | n=32, dt=0.2 s | 1.4591e-4 |
| Temporal | dt=2.0 s | 7.8381e-6 |
| Temporal | dt=1.0 s | 1.9594e-6 |
| Temporal | dt=0.5 s | 4.8985e-7 |
| Temporal | dt=0.25 s | 1.2246e-7 |

The error ratios are approximately four under halving grid spacing and timestep, consistent with second-order convergence for these smooth insulated-mode cases. The semi-discrete diffusion operator is negative semidefinite with the Robin sink, so Crank-Nicolson is linearly A-stable for this linear system; unlike an explicit update, it has no diffusion CFL stability restriction, although large timesteps can still lose temporal accuracy or damp stiff modes poorly. A separate unit test verifies the discrete energy balance including source input and convective loss through the half-cell face conductance. These checks do not establish accuracy for every Robin-boundary regime or a real cell; finite-grid fields remain discretized references.

## Optimization literature and study position
PINNs encode PDE residuals as soft penalties evaluated with automatic differentiation (Raissi et al., 2019). Prior analyses document gradient imbalance and ill-conditioned loss landscapes; Wang et al. (2021) use gradient statistics for adaptive balancing, while Krishnapriyan et al. (2021) document failure modes and curriculum/sequential alternatives. Wu et al. (2023) systematically study residual-adaptive collocation families. Rathore et al. (2024) analyze loss landscapes and compare Adam, L-BFGS, their combination, and a second-order alternative.

This repository implements a bounded moving-average loss-magnitude heuristic, residual-weighted sampling with replacement, and Adam followed by optional PyTorch L-BFGS. They are established families or simplified variants, not a proposed new optimizer. The adaptive scalar weighting is not Wang et al.'s gradient-statistics procedure; the sampler is not RAD/RAR-D. The experiment runner compares these options on this synthetic conduction setup and makes no claim that literature results transfer to this problem.

## Inverse identifiability
Fit one unknown property at a time while holding other coefficients known. Conductivity, heat capacity, cooling coefficient, and heat-source amplitude can be confounded; inspect sensitivities/profile objectives before joint inference. Positive parameters are represented in log space, but a working optimization hook alone does not establish recovery or identifiability.

## Results and reproducibility status
The solver refinement values above validate the numerical code for the tested smooth insulated mode. A controlled optimization slice used three seeds, eight sensors, zero noise, 500 Adam epochs, and a test source multiplier of 1.35 beyond the training levels 0.8–1.2. Mean test RMSE was 0.279 K for data-only, 4.727 K for fixed-weight Adam, 3.085 K for Adam+50 L-BFGS iterations, 4.666 K for residual-adaptive sampling, and 3.685 K for EMA loss weighting. The mean relative error normalized by temperature rise was 2.89 for data-only and 31.92–48.92 for the PINN variants. The sampled t intervals were wide and overlapping. The data-only baseline had the lowest error in this specific configuration, while its rise-normalized error also shows that reconstruction remains poor. This is a negative result for this implementation/setup, not evidence against PINNs generally.

For a 300 s, 12-sensor, noiseless inverse setup with 500 Adam epochs plus 100 L-BFGS steps, source strength initialized at 70% of truth was estimated with 4.34% mean relative error (three seeds; 95% t interval 1.14%–7.55%). Conductivity recovery remained poor at 33.32% mean relative error (95% interval 29.51%–37.12%). A retained 10 s pilot had ~29.7% source and ~44.8% conductivity error. These results show source identifiability improved with a longer transient and L-BFGS under the stated assumptions; conductivity is not demonstrated as recoverable. All three-seed tables, per-run results, manifests, and figures are in `reports/optimization_study/` and `reports/inverse_study/`.

Experiments ran on CPU with PyTorch 2.15.0+cpu; this environment did not expose CUDA. GPU memory, laptop RTX 3050 performance, noisy-observation robustness, sensor-count sweeps, and the full configured factorial remain unmeasured. `experiments/run_matrix.py` writes per-run data, failures, grouped means/standard deviations, and t-based 95% intervals; `experiments/plot_results.py` creates figures. No claim about runtime on user hardware or superiority across conditions is supported.

## References
- Raissi, Perdikaris & Karniadakis (2019), “Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,” *Journal of Computational Physics*. https://doi.org/10.1016/j.jcp.2018.10.045
- Wang, Teng & Perdikaris (2021), “Understanding and Mitigating Gradient Flow Pathologies in Physics-Informed Neural Networks,” *SIAM Journal on Scientific Computing*. https://doi.org/10.1137/20M1318043
- Krishnapriyan et al. (2021), “Characterizing possible failure modes in physics-informed neural networks,” *NeurIPS 34*. https://papers.nips.cc/paper_files/paper/2021/hash/df438e5206f31600e6ae4af72f2725f1-Abstract.html
- Wu et al. (2023), “A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks,” *Computer Methods in Applied Mechanics and Engineering*. https://doi.org/10.1016/j.cma.2022.115671
- Rathore et al. (2024), “Challenges in Training PINNs: A Loss Landscape Perspective,” *Proceedings of ICML 2024*. https://proceedings.mlr.press/v235/rathore24a.html
