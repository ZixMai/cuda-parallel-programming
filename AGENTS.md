# CUDAlabs

For work in this project, read the matching project guides before changing files:

- [Course methodology](CUDALABS_METHOD.md): assignment interpretation and guidance from relevant lectures.
- [CUDA implementation](CUDALABS_CODE.md): source code, CMake targets and GPU configuration.
- [Benchmarks](CUDALABS_BENCHMARK.md): CPU baseline, CUDA events and configuration sweeps.
- [Lab reports](CUDALABS_REPORT.md): TeX, figures and conclusions.

Combine relevant guides for each lab. The exact assignment and variant take precedence over example reports. Do not copy measurements or another student's identity from examples.

Student: **Жуховицкий Александр Дмитриевич**, group **М8О-403Б-23**. Odd lab: **Программирование графических процессоров**. Even lab: **Технологии параллельного программирования**.

GPU benchmarks measure only the CUDA computation with `cudaEvent_t`: prepare inputs and allocate/copy memory outside the timed interval. Compare CPU and GPU across input sizes and several launch configurations. Put actual measurements and machine details in reports; never invent benchmark data.

Write host and CUDA code in an idiomatic C++ style. Prefer standard containers, `constexpr`, small well-named functions and RAII for resources; apply `inline` and other optimizations where they improve clarity or measured performance. Follow an assignment's explicit `malloc/free` requirement when one exists.

Keep the checker solution for each lab in one `.cu` file, with its CUDA kernel near the top. Benchmarks may have separate, self-contained `.cu` files. Each report must have an Overleaf-ready ZIP and a compiled, reviewed PDF beside it in `reports/labN/`.
Include the full checker `.cu` listing in every report and its Overleaf ZIP. Benchmark larger GPU grids when the input warrants them, while respecting the RTX 2060's limit of 1024 threads per block; grid dimensions and block dimensions have different limits.

The title page student/group/teacher block belongs near the right edge, following `report/PGP_1.pdf`; write the student as **А. Д. Жуховицкий**. Put the full checker source listing within implementation, before benchmark methods and results. Do not edit the already submitted lab 1 checker source `main.cu` when updating its report. Compare a CPU baseline and the seven measured launch pairs from `CUDALABS_BENCHMARK.md`; lab 2 uses equivalent 2D launches.
Each benchmark chart in a report must include CPU and all seven GPU launch pairs, including the fixed-size log-time chart and the time-by-input-size chart. Keep benchmark file organization out of report prose; retain only measurement method, results and interpretation.
Include a full CPU-plus-seven timing table and a speedup chart for all seven GPU pairs with a CPU reference line at 1. Place the student/group/teacher block near the right edge of the title page.
Verify course guidance internally, but do not attribute report text to lectures, slides or other materials. Keep consecutive benchmark graphs together when they fit; do not insert forced page breaks between them. For lab 2, include HD 1280×720, Full HD 1920×1080, QHD 2560×1440 and 4K UHD 3840×2160 among its 11 benchmark resolutions. Measure CPU and all seven GPU pairs at each size; verify every result before publishing the table and graphs.
