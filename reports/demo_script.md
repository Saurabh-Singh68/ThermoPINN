# Five-minute demonstration

1. State the model scope: synthetic 2D conduction with a Robin cooling boundary; this is not an electrochemical cell model.
2. Generate a small reference dataset and show the grid, source, and synthetic sensor positions.
3. Explain the heat residual and data/PDE/IC/BC loss terms.
4. Train the small baseline and show its recorded loss components and elapsed time.
5. Evaluate on the trajectory-level test split and display the field and error map.
6. Explain limits: reference discretization error, source-strength-only held-out condition test, current PINN reconstruction errors, inverse identifiability, and no real-cell validation.
