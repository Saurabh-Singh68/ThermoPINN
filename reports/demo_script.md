# Five-minute ThermoPINN demonstration

This is a timed live-demo script, not a claim that a validation video has been recorded. Keep the project labeled as a synthetic research prototype throughout.

## Prepare before presenting

In PowerShell, from the project root:

    .\.venv\Scripts\Activate.ps1
    .\scripts\demo.ps1 -Config configs/laptop.yaml

The script generates a dataset, trains the configured checkpoint, and evaluates only the held-out test trajectory. It writes the dataset under data/generated/demo.npz and the checkpoint, metadata, history, and test metrics under results/demo/. Do not quote a smoke-test metric as evidence; use the completed reports and state which conditions they cover.

If you already have a trained checkpoint, launch the dashboard with:

    streamlit run dashboard/app.py

Select “Use an existing checkpoint”, provide results/demo/model.pt, choose sensor count/noise for a new synthetic reference dataset, and compare the displayed field and metrics. The dashboard may train a new checkpoint if “Train a configured model” is selected.

For the API in a second PowerShell window:

    $env:THERMOPINN_CHECKPOINT = "results/demo/model.pt"
    uvicorn api.main:app --reload

Check GET /health, then POST coordinates inside the configured space/time domain to /predict. Include source_multiplier for a conditioned checkpoint. The API is for demonstration only.

## Talk track

| Time | Demonstration |
|---|---|
| 0:00–0:35 | Set scope: homogeneous 2D conduction, uniform synthetic source, convective Robin cooling, no electrochemistry or real battery measurements. |
| 0:35–1:15 | Show the finite-volume grid, synthetic temperature trajectory, sensor points, and held-out source-strength condition. Explain trajectory-level splitting. |
| 1:15–2:00 | Show the coordinate MLP, dimensional heat residual, and data/PDE/initial/boundary losses. Clarify that the source condition is a fourth dimensionless input. |
| 2:00–3:00 | Run or open the saved training history. Compare loss components, validation-field error, wall time, and the reference/prediction/error plots. |
| 3:00–4:00 | Show the multi-seed optimization and inverse tables. State that the data-only baseline beat PINN variants in one short extrapolation slice, and that conductivity estimation remained poor. |
| 4:00–4:40 | Show the completed sensor/noise heatmaps and CPU/RTX 3050 efficiency plots. The small GPU workload ran slower; GPU utilization and CPU peak memory were not recorded. |
| 4:40–5:00 | Close with limitations, reproducible commands, and the next experiment; do not describe the dashboard as a validated engineering tool. |

## Evidence to cite in the talk

- Solver refinement and discrete energy checks: reports/solver_refinement.csv and tests/test_solver.py.
- Controlled optimization slice and failures: reports/optimization_study/.
- Inverse recovery and identifiability limits: reports/inverse_study/.
- Completed sensor/noise and cost/accuracy studies, including per-run tables, manifests, and plots: reports/sensor_noise_study/ and reports/efficiency_study/.
- Technical assumptions and references: reports/technical_report.md and reports/project_plan.md.

## Expected software artifacts

A successful run creates a compressed synthetic NPZ dataset, model checkpoint, per-epoch loss/validation history, run metadata, and a JSON test report. Exact errors depend on the seed, network initialization, configuration, and hardware. No fixed prediction score is promised.

## Troubleshooting

- If activation is blocked by PowerShell policy, open Anaconda Prompt and activate the environment with the equivalent Conda environment workflow, or run the venv Python executable directly.
- If CUDA is unavailable, keep device set to auto or cpu and reduce batch sizes only when memory requires it.
- If the API returns 503, set THERMOPINN_CHECKPOINT to an existing checkpoint path and restart the server.
- If a conditioned API prediction returns 422, supply a source_multiplier in the supported [0.5, 1.5] range and ensure the checkpoint was trained with source conditioning.

