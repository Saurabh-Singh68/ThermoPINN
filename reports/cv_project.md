# CV project description

**ThermoPINN | Research Project | PyTorch, spectral methods, finite volumes**

- Built a physics-informed Robin spectral model for synthetic 2D transient heat conduction, validated against a Crank–Nicolson finite-volume solver and analytical series.
- Across three seeds on a held-out 300 s trajectory, mean RMSE against the finite-volume reference was 0.000362 K for the spectral model and 0.545 K for the coordinate PINN. The spectral forward model uses known physics without temperature labels.
- In separate inverse tests, mean conductivity error was 0.56% without noise and 20.87% with 0.1 K noise. Noiseless heat-source error was 0.013%.

These synthetic results use a restricted constant-property, uniform-source model. The comparison does not isolate optimizer effects or establish performance on experimental battery data. See `spectral_study.csv` and `spectral_inverse.csv` for per-run results.
