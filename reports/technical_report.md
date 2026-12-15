# ThermoPINN technical report

## Scope
Synthetic 2D homogeneous conduction benchmark with constant isotropic properties, volumetric source, and Robin cooling. It is not a full electrochemical battery model and omits reaction and entropic heat, layered anisotropy, tabs, contact resistance, radiation, degradation, and detailed coolant flow.

## Governing model
rho cp T_t = div(k grad T) + Q. Initial condition T(x,y,0)=T0 and boundary -k grad(T).n=h(T-T_inf). SI units: rho kg/m3, cp J/(kg K), k W/(m K), Q W/m3, h W/(m2 K). Configured values are synthetic assumptions.

## Solver and validation
Cell-centered finite-volume spatial discretization, half-cell conduction resistance at convective faces, Crank-Nicolson time integration. Planned checks: equilibrium preservation, manufactured-solution error, grid/time refinement, boundary flux, integrated energy balance. Grid output is not exact truth.

## Inverse identifiability
Fit one unknown property at a time while holding other coefficients known. Conductivity, heat capacity, and heat-source amplitude can be confounded; inspect sensitivities/profile objectives before joint inference.

## Results
No results are claimed in this starter project. Add outputs only after multi-seed experiments, reporting failures and discretization uncertainty.

## References
Raissi et al. 2019 https://doi.org/10.1016/j.jcp.2018.10.045; Wang et al. 2021 https://doi.org/10.1137/20M1318043; Wu et al. 2023 https://doi.org/10.1016/j.cma.2022.115671; Rathore et al. 2024 https://proceedings.mlr.press/v235/rathore24a.html.
