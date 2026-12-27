#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

constexpr double epsilon = 1e-7;
constexpr int searchThreads = 64;

struct State {
    int row = 0;
    double fraction = 1.0;
    int exponent = 0;
};

// A matrix entry is the sum of a double and its rounding correction.
struct alignas(16) Entry {
    double hi, lo;
};

__host__ __device__ inline Entry twoSum(double a, double b) {
    const double sum = a + b;
    const double part = sum - a;
    return {sum, (a - (sum - part)) + (b - part)};
}

__host__ __device__ inline Entry divide(Entry a, Entry b) {
    const double q = a.hi / b.hi;
    const double rem = fma(-q, b.hi, a.hi) + fma(-q, b.lo, a.lo);
    return twoSum(q, rem / b.hi);
}

__host__ __device__ inline Entry subtractProduct(Entry a, Entry x, Entry y) {
#ifdef __CUDA_ARCH__
    const double p = __dmul_rn(x.hi, y.hi);
#else
    const double p = x.hi * y.hi;
#endif
    const double error = fma(x.hi, y.hi, -p);
    const double tail = fma(x.lo, y.hi, fma(x.hi, y.lo, error));
    const Entry diff = twoSum(a.hi, -p);
    return twoSum(diff.hi, diff.lo + (a.lo - tail));
}

struct ByMagnitude {
    __host__ __device__ bool operator()(Entry a, Entry b) const {
        if (fabs(a.hi) != fabs(b.hi)) return fabs(a.hi) < fabs(b.hi);
        return (a.hi < 0 ? -a.lo : a.lo) < (b.hi < 0 ? -b.lo : b.lo);
    }
};

// Each thread searches one contiguous part of the active column.
__global__ void selectPivot(Entry* a, int n, int k, State* state) {
    __shared__ Entry values[searchThreads];
    __shared__ int rows[searchThreads];
    const int t = threadIdx.x;
    const int count = min(n - k, searchThreads);
    Entry* column = a + k * n;
    if (t < count) {
        const int begin = k + (n - k) * t / count;
        const int end = k + (n - k) * (t + 1) / count;
        const auto best = thrust::max_element(thrust::seq, column + begin,
                                              column + end, ByMagnitude{});
        values[t] = *best;
        rows[t] = best - column;
    }
    __syncthreads();
    if (t != 0 || state->fraction == 0.0) return;

    const auto best = thrust::max_element(thrust::seq, values,
                                          values + count, ByMagnitude{});
    if (fabs(best->hi) < epsilon) {
        state->fraction = 0.0;
        return;
    }
    const int p = rows[best - values];
    state->row = p;
    column[p] = column[k];
    column[k] = *best;

    // Keep the product scaled even if intermediate powers exceed double.
    double m = state->fraction * (p == k ? best->hi : -best->hi);
    if (!isfinite(m)) {
        state->fraction = m;
        return;
    }
    int e = state->exponent;
    while (fabs(m) > 1.0) {
        m /= 10.0;
        ++e;
    }
    while (fabs(m) < 0.1) {
        m *= 10.0;
        --e;
    }
    state->fraction = m;
    state->exponent = e;
}

__global__ void swapAndScale(Entry* a, int n, int k, const State* state) {
    const int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || state->fraction == 0.0) return;
    const int p = state->row;
    if (p != k) {
        Entry* column = a + i * n;
        const Entry tmp = column[k];
        column[k] = column[p];
        column[p] = tmp;
    }
    a[k * n + i] = divide(a[k * n + i], a[k * n + k]);
}

__global__ void __launch_bounds__(1024) eliminate(Entry* a, int n, int k, const State* state) {
    if (state->fraction == 0.0) return;
    // Round down to a 32-byte sector, then skip the inactive lanes.
    const int start = (k + 1) / 2 * 2;
    const int stride = gridDim.x * blockDim.x;
    int row = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (row <= k) row += stride;
    const int col = k + 1 + blockIdx.y * blockDim.y + threadIdx.y;
    for (int j = col; j < n; j += gridDim.y * blockDim.y) {
        Entry* column = a + j * n;
        const Entry top = column[k];
        if (top.hi == 0) continue;
        #pragma unroll 2
        for (int i = row; i < n; i += stride) {
            column[i] = subtractProduct(column[i], a[k * n + i], top);
        }
    }
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
auto allocate(std::size_t count) {
    T* ptr = nullptr;
    check(cudaMalloc(&ptr, count * sizeof(T)));
    return std::unique_ptr<T, decltype(&cudaFree)>(ptr, cudaFree);
}

struct Launch {
    dim3 grid, block;
};

constexpr int repeats = 5;
constexpr unsigned seed = 0x2060;
const std::array<Launch, 7> launches{{
    {{1, 1}, {8, 4}}, {{2, 2}, {8, 8}}, {{4, 4}, {16, 8}},
    {{8, 8}, {16, 16}}, {{16, 16}, {16, 16}}, {{32, 16}, {32, 16}},
    {{32, 32}, {32, 32}}
}};

void factorize(Entry* a, int n, State* state, Launch launch) {
    for (int k = 0; k < n; ++k) {
        selectPivot<<<1, searchThreads>>>(a, n, k, state);
        check(cudaGetLastError());
        const int m = n - k - 1;
        if (m == 0) break;
        swapAndScale<<<(m + 255) / 256, 256>>>(a, n, k, state);
        check(cudaGetLastError());
        const dim3 block = launch.block;
        const dim3 grid = launch.grid.x ? launch.grid :
            dim3((n - (k + 1) / 2 * 2 + block.x - 1) / block.x,
                 (m + block.y - 1) / block.y);
        eliminate<<<grid, block>>>(a, n, k, state);
        check(cudaGetLastError());
    }
}

std::vector<Entry> makeMatrix(int n) {
    std::mt19937 rng(seed + n);
    std::vector<int> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    std::shuffle(rows.begin(), rows.end(), rng);
    std::vector<Entry> a(n * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const double noise = (double(rng()) / rng.max() - 0.5) / n;
            a[j * n + i].hi = (rows[i] == j ? 1.0 : 0.0) + noise;
        }
    }
    return a;
}

// Serial Gaussian elimination with the same arithmetic. Inputs are well-conditioned and have |det| near one.
double cpuDeterminant(Entry* a, int n) {
    double result = 1.0;
    for (int k = 0; k < n; ++k) {
        auto column = a + k * n;
        const int p = std::max_element(column + k, column + n, ByMagnitude{}) - column;
        if (std::abs(column[p].hi) < epsilon) return 0;
        if (k != p) {
            for (int j = k; j < n; ++j)
                std::swap(a[j * n + k], a[j * n + p]);
            result = -result;
        }
        result *= column[k].hi;
        for (int i = k + 1; i < n; ++i) column[i] = divide(column[i], column[k]);
        for (int j = k + 1; j < n; ++j) {
            auto other = a + j * n;
            const Entry top = other[k];
            if (top.hi == 0) continue;
            for (int i = k + 1; i < n; ++i) other[i] = subtractProduct(other[i], column[i], top);
        }
    }
    return result;
}

class Event {
public:
    Event() { check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t event{};
};

struct Measurement {
    double ms;
    double value;
    double error;
};

template<class Run>
Measurement measure(Run run) {
    const double reference = run().value; // Untimed warm-up.
    std::array<double, repeats> times{};
    double maxError = 0;
    for (double& time : times) {
        const auto trial = run();
        if (!std::isfinite(trial.value) || trial.value != reference || !(trial.ms > 0))
            throw std::runtime_error("Unstable result or invalid time");
        time = trial.ms;
        maxError = std::max(maxError, trial.error);
    }
    std::sort(times.begin(), times.end());
    return {times[repeats / 2], reference, maxError};
}

void sweep(int n, bool extra, std::ostream& out, const std::string& machine) {
    using Clock = std::chrono::steady_clock;
    const auto input = makeMatrix(n);
    auto work = input;
    const auto cpu = measure([&] {
        work = input;
        const auto start = Clock::now();
        const double value = cpuDeterminant(work.data(), n);
        const auto end = Clock::now();
        return Measurement{std::chrono::duration<double, std::milli>(end - start).count(),
                           value, 0};
    });
    if (cpu.value == 0) throw std::runtime_error("Unexpected zero determinant");
    auto a = allocate<Entry>(input.size());
    auto state = allocate<State>(1);
    Event start, stop;
    const auto test = [&](Launch launch) {
        const auto gpu = measure([&] {
            State answer;
            check(cudaMemcpy(a.get(), input.data(), input.size() * sizeof(Entry),
                             cudaMemcpyHostToDevice));
            check(cudaMemcpy(state.get(), &answer, sizeof(answer), cudaMemcpyHostToDevice));
            check(cudaEventRecord(start.event));
            factorize(a.get(), n, state.get(), launch);
            check(cudaEventRecord(stop.event));
            check(cudaEventSynchronize(stop.event));
            float ms;
            check(cudaEventElapsedTime(&ms, start.event, stop.event));
            check(cudaMemcpy(&answer, state.get(), sizeof(answer), cudaMemcpyDeviceToHost));
            const double value = answer.fraction * std::pow(10.0, answer.exponent);
            const double error = std::abs((value - cpu.value) / cpu.value);
            if (!(error <= 1e-10)) throw std::runtime_error("CPU/GPU mismatch");
            return Measurement{ms, value, error};
        });
        const bool adaptive = launch.grid.x == 0;
        const auto block = launch.block;
        const dim3 grid = adaptive ? dim3((n + block.x - 1) / block.x,
                                         (n - 1 + block.y - 1) / block.y) : launch.grid;
        out << n << ',' << seed + n << ',' << cpu.ms << ',' << gpu.ms << ','
            << grid.x << ',' << grid.y << ',' << block.x << ',' << block.y << ','
            << (adaptive ? "covering" : "fixed") << ',' << repeats << ',' << repeats
            << ',' << cpu.value << ',' << gpu.value << ',' << gpu.error << ','
            << machine << std::endl;
        std::cerr << n << "  " << grid.x << 'x' << grid.y << " / "
                  << block.x << 'x' << block.y << ": CPU " << cpu.ms
                  << " GPU " << gpu.ms << " ms, error " << gpu.error << '\n';
    };
    if (extra) {
        test({{64, 64}, {32, 8}});
        test({{128, 128}, {16, 16}});
        test({{0, 0}, {32, 8}});
    } else {
        for (auto launch : launches) test(launch);
    }
}

std::string metadata() {
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    int runtime, driver;
    check(cudaRuntimeGetVersion(&runtime));
    check(cudaDriverGetVersion(&driver));
    std::string name = "unknown", line;
    std::ifstream cpu("/proc/cpuinfo");
    while (std::getline(cpu, line)) {
        if (line.find("model name") == 0) {
            name = line.substr(line.find(':') + 2);
            break;
        }
    }
    std::ifstream version("/sys/module/nvidia/version");
    std::string module = "unknown";
    version >> module;
    return name + "," + gpu.name + "," + std::to_string(gpu.multiProcessorCount) + "," +
           std::to_string(gpu.totalGlobalMem) + "," + module + "," +
           std::to_string(driver) + "," + std::to_string(runtime) + "," +
           std::to_string(__CUDACC_VER_MAJOR__) + "." + std::to_string(__CUDACC_VER_MINOR__) +
           "." + std::to_string(__CUDACC_VER_BUILD__) + "," + __VERSION__;
}

int main(int argc, char** argv) try {
    const bool extra = argc == 3 && std::string(argv[2]) == "--extra";
    if (argc > 3 || (argc == 3 && !extra))
        throw std::runtime_error("Usage: lab4_benchmark [output.csv [--extra]]");
    std::ofstream file;
    if (argc > 1) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(argv[1]);
    }
    auto& out = argc > 1 ? static_cast<std::ostream&>(file) : std::cout;
    out << std::setprecision(17)
        << "n,seed,cpu_ms,gpu_ms,grid_x,grid_y,block_x,block_y,grid_mode,cpu_reps,"
           "gpu_reps,cpu_det,gpu_det,relative_error,cpu,gpu,sm,memory_bytes,driver,"
           "cuda_driver_api,cuda_runtime,nvcc,gcc\n";
    const auto machine = metadata();
    for (int n : {16, 32, 64, 127, 256, 512, 768, 1024, 1536, 2048})
        if (!extra || n >= 1024) sweep(n, extra, out, machine);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
