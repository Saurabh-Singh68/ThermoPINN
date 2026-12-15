# ThermoPINN interview questions and concise model answers

## Physics and numerics

1. **What equation does the prototype solve?**  
   A homogeneous transient conduction equation, rho cp T_t = div(k grad T) + Q. With constant isotropic k, this becomes rho cp T_t = k Laplacian(T) + Q. It is a synthetic thermal benchmark, not an electrochemical battery model.

2. **What are the units of each term?**  
   rho cp T_t and Q both have W m^-3. Conductive flux k grad(T) has W m^-2 and its divergence has W m^-3. This dimensional check is also useful for catching residual scaling errors.

3. **How is the convective boundary condition written?**  
   Outward conductive flux equals h(T - T_inf), or -k grad(T) dot n - h(T - T_inf) = 0 under the residual sign convention used in the code. The outward normal is essential for a consistent sign on all four faces.

4. **Why use a finite-volume reference?**  
   The scheme balances fluxes through control-volume faces and makes a discrete energy balance check natural. It is still a discretized approximation; refinement and an analytical mode check are required before using it as a benchmark.

5. **What makes the solver stable?**  
   For this linear diffusion system, Crank–Nicolson is A-stable and does not require an explicit CFL limit. The grid/time refinement study quantifies temporal and spatial error; very large steps can still underresolve the transient or produce oscillatory damping. The solver validates finite positive time steps but does not claim one universal accuracy threshold.

6. **Why use dimensionless coordinates and temperature scaling?**  
   Space, time, and temperature rise can differ greatly in SI magnitude. Rescaling makes network inputs and residual terms easier to optimize while preserving the underlying physical equation through coefficient scaling.

7. **Why is this not a complete battery model?**  
   It omits electrochemical heat sources, reversible heat, layered anisotropy, tabs, interfaces, aging, and detailed cooling hardware. No experimental battery data are used.

## Scientific machine learning

8. **What is the PINN residual?**  
   For constant k, r = rho cp T_t - k(T_xx + T_yy) - Q. Automatic differentiation computes the derivatives, and the PDE loss minimizes its scaled squared value at interior collocation points.

9. **What are the loss terms?**  
   Data loss fits sparse sensor measurements; PDE loss enforces the interior heat equation; initial-condition loss enforces the known initial field; Robin-boundary loss enforces convective heat exchange. Their weights control competing objectives and must be logged and studied.

10. **Why might an apparently low sensor error still yield a poor field?**  
    Sparse points constrain only a small part of the field. A network can interpolate sensors while violating the PDE elsewhere or missing a hotspot. Evaluation therefore uses the full reference grid, maximum error, and hotspot error.

11. **Why can PINN optimization be difficult?**  
    Differential operators produce derivatives of network outputs, and composite losses can have very different magnitudes and gradient directions. Better objective values do not necessarily imply better field accuracy.

12. **What does residual-adaptive sampling do?**  
    It oversamples candidate points where the current PDE residual is large. That concentrates compute on difficult regions, but adds candidate scoring overhead and can over-focus on transient residual spikes. It should be compared at matched evaluation budgets.

13. **What is the adaptive loss method here?**  
    It uses bounded exponential moving averages of loss magnitudes to adjust scalar weights. It is a simple magnitude balancing heuristic, not gradient-norm balancing, and it can change optimization behavior without guaranteeing improvement.

14. **Why use Adam followed by L-BFGS?**  
    Adam provides robust stochastic updates; L-BFGS can refine a fixed objective. In this experiment L-BFGS adds extra steps, so its result is reported with that additional compute and is not treated as an equal-budget comparison.

## Inverse problems and evaluation

15. **Why estimate only one physical parameter at a time?**  
    Conductivity and heat-source strength can compensate for one another in a short transient. Estimating one while holding the others known reduces ambiguity, though it does not prove identifiability under noisy or sparse observations.

16. **What was recovered successfully?**  
    Base heat-source strength was recovered in a particular longer, noiseless synthetic transient. Conductivity recovery remained poor. Those outcomes are setup-specific and do not imply recovery from real battery data.

17. **How is data leakage avoided?**  
    Train, validation, and test are separated by complete source-condition trajectories rather than random grid points. Validation tracks training; held-out test conditions are used for final reporting.

18. **Why report confidence intervals and every seed?**  
    PINN results can vary with initialization and sensor layout. Means, standard deviations, confidence intervals, and failures communicate that variability more honestly than a best-seed number.

19. **What does the held-out operating condition test establish?**  
    It tests generalization to held-out values of a uniform source-strength multiplier in the same simplified PDE. It says nothing about unseen geometry, cooling systems, material properties, state of charge, chemistry, or other real operating variables.

20. **How are the methods compared fairly?**  
    Within each experiment cell, methods share generated observations, sensor placements, train/validation/test trajectories, network size, and Adam epoch budget. Extra L-BFGS iterations are disclosed; test grids and metrics are the same.

## Software and engineering

21. **How do you reproduce an experiment?**  
    Use the checked-in YAML configuration, a fixed seed, the CLI data generator and trainer, and saved metadata. The run records the configuration, device, loss history, wall time, model, and CUDA peak allocation when available.

22. **Why are local timings hardware-specific?**  
    CPU threading, PyTorch build, GPU architecture, driver, and batch size all affect measured time and memory. The recorded environment used CPU-only PyTorch, so it cannot support claims about RTX 3050 or Colab speed.

23. **What is the purpose of the API and dashboard?**  
    They make research checkpoints and synthetic predictions inspectable. They are prototypes and have not been validated for battery design, safety, or deployment decisions.

24. **What is the project's research contribution?**  
    It is a reproducible comparison and reliability study around a controlled synthetic thermal benchmark, plus reusable software for data generation, training, evaluation, and inversion. No algorithmic novelty claim is made.

25. **What would you do next?**  
    Finish and inspect the full sensor/noise and efficiency matrices, then test longer and noisier inverse regimes and alternative sensor layouts. Only after that would I consider more realistic layered domains or experimental battery datasets, with new validation and safety constraints.


