# Interview prompts and concise answer points

1. Why use a conservative reference solver? It provides a controlled field and flux balance; its discretization error is measured rather than assumed zero.
2. What does the Robin boundary mean? Outward conductive heat flux equals h times the surface-to-ambient temperature difference.
3. Why nondimensionalize? It controls derivative and objective scales and makes training less sensitive to SI magnitudes.
4. Why can PINN training fail? Composite losses can have imbalanced gradients, and differential operators induce poorly conditioned optimization.
5. Why Adam followed by L-BFGS? Adam gives stochastic progress; L-BFGS can refine a fixed objective. This study gives L-BFGS extra iterations and discloses that additional budget rather than claiming equal cost.
6. Why not infer k and Q together immediately? Their effects can compensate; first identify one parameter with informative transients and known remaining parameters.
7. Is this a battery model? No. It is a synthetic conduction benchmark inspired by battery thermal estimation.
8. What proves generalization? Held-out operating conditions with condition inputs and no leakage, repeated seeds, and comparison against a refined numerical reference.
