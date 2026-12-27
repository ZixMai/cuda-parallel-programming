---
name: cuda-lab-code
description: Implement and review C++/CUDA laboratory solutions in CUDAlabs. Use when adding or editing a .cu/.cpp file, a CMake target, GPU memory handling, texture access, kernel launch configuration, or checker-facing I/O.
---

# CUDA lab code

1. Read `AGENTS.md`, the assignment, and the matching [course methodology](CUDALABS_METHOD.md). Inspect `CMakeLists.txt` and existing sources before choosing names or changing targets. Keep each lab's checker executable separate from other labs and benchmarks; preserve the required standard input/output protocol and avoid diagnostic output on stdout.
2. Keep the **entire checker solution for each laboratory work in one `.cu` file**: CUDA kernel, small device helpers, host I/O, resource ownership and `main`. Place the kernel near the top, directly after necessary includes and its device helpers, before host-only functions/classes. Do not split a lab solution into project-specific `.cuh`/`.cpp` files. Standard CUDA and C++ library headers are fine. A separately built benchmark `.cu` is allowed, but must be self-contained too; if it duplicates the kernel, keep its computation equivalent and compare both against the same examples and CPU reference. Preserve the already submitted lab 1 checker source `main.cu`; never rewrite a submitted checker file just to consolidate a benchmark.
3. Put computation in an actual CUDA kernel, select the required memory type and grid dimensionality, and handle arbitrary valid input sizes. Guard out-of-range threads, perform size arithmetic without overflow, check CUDA API and launch errors, and release resources. For a fixed grid, use a grid-stride loop when the task can exceed its coverage.
4. Before implementation and after any formula change, visually inspect the actual relevant lecture slides, compare coefficients, masks, boundary mode and output conversion with the assignment examples, and document the slide only in internal working notes. State formulas and behavior in the report without attributing them to lectures or slides. Use a simple CPU reference and explicit edge cases to verify correctness. Test supplied examples, sizes not divisible by block dimensions, minimum and maximum feasible inputs, and prescribed tolerance.
5. Build the target in CLion/CMake Release and run it on the actual GPU. On Windows, initialize the MSVC Developer environment before invoking Ninja or `nvcc` from a plain terminal; `cl.exe` must be available to `nvcc`. Keep development diagnostics outside checker output. Do not conflate an earlier lab's `main.cu`/`benchmark.cu` with a new lab's implementation.

## C++ style and optimization

- Prefer `std::vector`, `std::array`, `std::string`, `std::size_t`, `constexpr`, `std::ifstream`/`std::ofstream` and focused functions on the host. Use C++17 facilities supported by the current CMake/CUDA target. Avoid C-style casts, C allocation and `FILE*` unless the assignment explicitly requires them (homework 2 requires `malloc/free`).
- Own CUDA allocations, arrays, textures, streams and events with small RAII wrappers or scoped deleters in the same `.cu` file, so early returns and exceptions release them. Keep device-side helpers small and `__device__`/`__host__ __device__` as appropriate.
- Use `constexpr` for fixed coefficients and dimensions and `inline` for suitable small helpers in the single source file. The `inline` keyword does not guarantee machine-code inlining. Let optimized compilation decide first, then consider `__forceinline__`, loop unrolling or other low-level changes only when profiling shows a benefit and correctness remains intact.
- Keep code readable: descriptive names, explicit units/types, `const` for immutable values, and minimal duplication. Avoid abstraction inside a hot kernel if it measurably hurts the target GPU; record such tradeoffs and compare configurations with the benchmark.

## GPU on the project machine

From `report/data/device.tex` for lab 1 (verify with `cudaGetDeviceProperties` / `nvidia-smi` before reporting a new run):

| Property | Recorded value |
| --- | ---: |
| GPU / compute capability | NVIDIA GeForce RTX 2060 / 7.5 |
| Multiprocessors / warp | 30 SM / 32 threads |
| Global memory / L2 | 6,442,123,264 bytes / 3,145,728 bytes |
| Shared memory / registers per block | 49,152 bytes / 65,536 registers |
| Max total threads per block | 1024 |
| Max block dimensions `(x,y,z)` | `(1024,1024,64)` (the product must still be at most 1024) |
| Max grid dimensions `(x,y,z)` | `(2147483647,65535,65535)` |
| Constant memory / memory bus | 65,536 bytes / 192 bits |
| Recorded peak bandwidth | about 336 GB/s |

Choose block dimensions that respect the total-thread, shared-memory, and register constraints. For 2D images, try `(8,8)`, `(16,16)`, `(32,8)`, `(32,16)` and `(32,32)` where valid; `(32,32)` uses the full 1024-thread block and may reduce occupancy. For 1D data, start with multiples of 32 such as 128 or 256 threads and benchmark alternatives. Use enough blocks to occupy 30 SMs, or a grid-stride scheme with sufficient parallelism. Measure to select a configuration; the hardware limits alone do not identify the fastest one.

Also test larger grids on sufficiently large inputs: for a 1D grid consider 2048, 4096 and 8192 blocks with 128–1024 threads per block; for 2D images compare the covering grid with 64x64, 128x128 and 256x256 grids of blocks, and other valid capped grids where the kernel uses a 2D grid-stride loop. `2048 × 2048` can describe a **grid of blocks**, not a block of threads: a `2048 × 2048` thread block is invalid because the product exceeds 1024. The GPU's grid limits are much larger than 2048 in each dimension (see the table), so 2048 is not a hardware ceiling. A `2048 × 2048` grid launches over four million blocks and is usually excessive for the lab's image sizes; use it only if the workload justifies it and measurements demonstrate a benefit. Distinguish the launched thread count from useful pixel work and watch occupancy, register pressure and empty blocks.

For texture-based image labs, use the assignment's pixel layout, point sampling and specified boundary mode. In lab 2, `lab2_prewitt.cu` uses a 2D grid and texture object; preserve its checker behavior while extending the project with a separate benchmark.
