---
name: cuda-lab-benchmark
description: Build reproducible CPU-versus-CUDA benchmarks for CUDAlabs laboratory work. Use when measuring kernel time, sweeping input sizes or grid/block configurations, validating GPU output against CPU, writing CSV data, or computing speedup for a lab report.
---

# Benchmark each lab

1. Read the assignment, [implementation guidance](CUDALABS_CODE.md), and benchmark sections of `report/report.tex`, `report/PGP_1.pdf`, and `report/TPP_2.pdf`. Use a separate self-contained benchmark `.cu` while preserving the checker solution as a single `.cu` with its kernel near the top. Duplicate the same GPU computation when needed and verify the benchmark and checker against the same examples and CPU reference. Build optimized Release code; record compiler flags, GPU, CPU, driver, CUDA Toolkit and the value returned by `cudaRuntimeGetVersion` separately. Do not equate the Toolkit version with the runtime version without checking.
2. Generate deterministic inputs with a documented seed. Include small, medium and large sizes within the assignment and GPU-memory limits; for images, include different aspect ratios and dimensions not divisible by block sizes. Keep CPU and GPU workloads mathematically identical. Check the output of each configuration against the CPU reference with the assignment's tolerance **before** accepting its timing.
3. Separate allocation, input generation, host-to-device copy, texture construction and device-to-host copy from the timed GPU computation. Warm up the kernel. Record CUDA events in the same stream immediately before and after the kernel (or the required sequence of computational kernels), synchronize on the stop event, and obtain elapsed milliseconds. If repeated launches are enclosed by one event pair, divide by the number of launches. Do not include correctness checks in the interval.
4. Measure the CPU computation only with `std::chrono::steady_clock`, excluding input generation, allocation and I/O. Use warm-up and multiple repetitions for both paths; report the statistic used (for example median of independent measurements) and the number of repetitions. Reset mutable inputs outside the timed region before every repetition.
5. Sweep several valid block dimensions and grid sizes (for image labs, at least multiple 2D block shapes), not merely a single launch. A fixed-size grid requires a grid-stride kernel; a covering grid may be computed from width/height. Include larger grid candidates when input size warrants them (for example 2048, 4096, 8192 blocks in 1D, or larger 2D grids alongside 8×8/16×16/32×32); compare them against smaller launches instead of assuming more threads are faster. Keep `block.x * block.y * block.z <= 1024` on the RTX 2060, respect per-axis grid limits, and avoid millions of mostly idle blocks. A grid of 2048×2048 blocks is not the GPU's hardware limit and should be measured only for a workload large enough to justify it. Record both grid and block dimensions and reject invalid or incomplete configurations. Test enough blocks to engage the project's 30 SMs; use observed timings to identify the best configuration for each size.
6. Save raw results in an unambiguous CSV under the lab's report data directory: dimensions/size, CPU time in ms, GPU kernel time in ms, launch dimensions, repetition count, correctness, and machine/software metadata. Derive `S_j = t_CPU / t_GPU,j` from the measured values and check that all measured GPU times are positive. Report a complete CPU-plus-seven timing table by input size and a table with the fastest configuration and speedup at each size. Every benchmark plot in the report must include the CPU baseline and all seven measured GPU configurations: one logarithmic time comparison at a representative input size, one time-versus-input-size comparison for each fixed configuration and CPU, and one all-configurations speedup comparison with `S_CPU = 1`. Explain crossings and outliers with evidence. The report prose presents measurement conditions, results and interpretation, not the benchmark's file layout or source organization. Never reuse numbers from another machine's report.

Write the benchmark in the same idiomatic C++ style as the solution. Use standard containers, deterministic generators, scoped CUDA resources and small reusable measurement functions; keep this structure outside the timed kernel interval. Evaluate compiler and kernel micro-optimizations by comparing measured results under the same conditions.

CUDA timing pattern from lecture 2 (`CUDA Events`):

```cpp
cudaEventRecord(start, stream);
kernel<<<grid, block, 0, stream>>>(...);
cudaEventRecord(stop, stream);
cudaEventSynchronize(stop);
cudaEventElapsedTime(&milliseconds, start, stop);
```

Create and destroy events outside the interval and check all CUDA calls and the launch. The elapsed event time is GPU computation time; it does not claim end-to-end application speed. If a separate transfer experiment is useful, label it separately and do not mix it into the required kernel-only comparison.

## Requested seven-configuration comparison for reports 1-3

In addition to the CPU baseline, benchmark `<<<1,32>>>`, `<<<4,64>>>`, `<<<16,128>>>`, `<<<64,256>>>`, `<<<256,256>>>`, `<<<512,512>>>`, `<<<1024,1024>>>` on the same deterministic workloads. Lab 2 must retain its two-dimensional grid and use equivalent pairs `(grid;block)`: `(1x1;8x4)`, `(2x2;8x8)`, `(4x4;16x8)`, `(8x8;16x16)`, `(16x16;16x16)`, `(32x16;32x16)`, `(32x32;32x32)`. The respective products equal the block counts and thread counts of the 1D series. Preserve all valid input sizes, verify every configuration, and explain large idle-grid and occupancy effects with the measured data. CPU is a separately timed baseline, not a CUDA configuration.

## Lab 2 resolution sweep and update flow

Keep the 11 currently measured sizes: `64×64`, `257×129`, `512×512`, HD `1280×720`, `1024×1024`, Full HD `1920×1080`, QHD `2560×1440`, `2048×2048`, 4K UHD `3840×2160`, `4096×4096`, `8192×8192`. Run CPU and all seven GPU pairs at **every** resolution (77 size/configuration rows); compare the four screen formats together on a graph whose horizontal axis contains CPU and all seven GPU launch pairs. Do not treat `2048×2048` as an image-size or GPU-grid limit: check the actual assignment bounds, device memory and launch limits separately.

When adding sizes or rerunning a benchmark, build the benchmark target in Release with MSVC Developer environment initialized, run it against a temporary output path, and verify all expected sizes and seven unique launch pairs per size, positive times, device metadata and numerical tolerance. Only then replace the accepted measurements. Regenerate derived tables and graph data with `python reports/prepare_data.py`, then rebuild the ZIP and PDF with `python reports/build_reports.py --lab N`. Never invent values or carry a table from a previous run into the newly measured series.

In the current RTX 2060 measurements, the driver is 610.88, `nvcc` is CUDA Toolkit 13.1.115, and `cudaRuntimeGetVersion` returned `13030` (CUDA Runtime 13.3). Treat these as recorded run metadata, not permanent machine settings; check them again before each new report.
