# CPU/GPU and network efficiency study

## Question and protocol

This benchmark asks whether the configured small ThermoPINN workload benefits from the laptop RTX 3050, and how architecture and PDE collocation batch size affect cost and test error. It is a software and hardware benchmark on a synthetic homogeneous heat-transfer problem, not a battery-performance result.

The sweep contains 96 successful runs: four MLP layouts (width/depth 16×2, 32×2, 32×3, 48×3), four collocation batch sizes (64, 128, 256, 512), three seeds (7, 21, 42), and CPU/CUDA execution. Each run used 100 epochs and the same seed-specific generated data and split. Reported timings are end-to-end training wall time and test inference time per trajectory. The CPU and GPU configurations used the same installed PyTorch 2.11.0+cu128 build. The GPU was an NVIDIA GeForce RTX 3050 Laptop GPU with 6 GB reported memory; the CPU is the user's 13th-generation Intel Core i5 laptop.

This is a fixed-epoch comparison, not an equal-wall-clock or equal-energy comparison. Each configuration has three seeds. Paired device intervals match the same seed, architecture, and collocation batch (48 pairs) and use Student-t 95% intervals. Per-configuration mean, standard deviation, and count are in `aggregate.csv`; individual records are in `per_run.csv`.

## Results

| Device | Runs | Test RMSE (K), mean | Rise-relative L2, mean | Hotspot absolute error (K), mean | Training time (s), mean | Inference / trajectory (ms), mean | Peak PyTorch CUDA allocation |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 48 | 3.671 | 37.983 | 6.211 | 0.698 | 4.20 | Not applicable |
| RTX 3050 CUDA | 48 | 3.710 | 38.390 | 6.248 | 1.362 | 4.80 | 18.9 MB mean; 17.6–22.9 MB range |

Paired CUDA-minus-CPU differences across the 48 matched configurations were:

| Metric | Mean difference | 95% interval |
|---|---:|---:|
| RMSE | +0.039 K | [−0.019, +0.097] K |
| Rise-relative L2 | +0.406 | [−0.194, +1.007] |
| Hotspot error | +0.037 K | [−0.071, +0.145] K |
| Training time | +0.663 s | [+0.608, +0.719] s |
| Inference time | +0.64 ms/trajectory | [+0.25, +1.03] ms/trajectory |

The measured GPU training time was about 1.95× the CPU mean for this small network and workload. Error differences were small relative to their paired uncertainty intervals. A plausible engineering explanation is that this low-compute automatic-differentiation workload does not amortize GPU launch and transfer overhead; this benchmark does not isolate the cause. Larger workloads, mixed precision, compilation, other GPUs, or different batching could change the result and were not tested.

Across devices and batches, the 32×3 architecture had the lowest average RMSE (2.363 K), while the 32×2 architecture had the highest (5.666 K). This non-monotonic result under a 100-epoch budget is a warning against assuming that more width alone improves convergence. Average RMSE at collocation batches 64, 128, 256, and 512 was 3.757, 3.701, 3.672, and 3.632 K, respectively (both devices pooled); this small trend is descriptive only and has not been established as a general batch-size effect.

## Figures

![Test accuracy against measured training cost](figures/accuracy_vs_training_time.png)

![CUDA allocated memory across collocation batch sizes](figures/cuda_memory_vs_batch.png)

![Training time against collocation batch size](figures/training_time_vs_collocation.png)

## Measurement limits

- The GPU memory column is `torch.cuda.max_memory_allocated`, not total board memory, reserved allocator memory, or system-wide process memory. The reported allocation is small relative to the laptop's 6 GB capacity.
- GPU utilization and CPU peak memory were not instrumented.
- Timings are from one laptop and one software stack. They should not be generalized to Colab, other CPUs/GPUs, or production deployment.
- Only three random seeds were used per architecture/batch/device cell.
- Accuracy is measured against the discretized synthetic reference; the rise-normalized error is large in this short-transient case. This is evidence that the current model and training budget are not yet a reliable reconstruction solution.
- CPU and CUDA used identical epoch counts and data for matched cases, but not identical wall-time or energy budgets. Deterministic equality across devices is not guaranteed.
- No external measured cell data or complete electrochemical model is included.

The full raw table, grouped statistics, manifest, and failure log are stored alongside this report. All 96 runs completed; there were zero failures. Re-run with:

```powershell
.\.venv\Scripts\python.exe experiments/efficiency_study.py --config configs/laptop.yaml --output results/efficiency_study --seeds 7 21 42 --epochs 100 --device both --resume
```
