#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(sizeof(int) == 4);

__device__ inline void compareExchange(int& a, int& b) {
    const int x = a, y = b;
    a = min(x, y);
    b = max(x, y);
}

template<int size>
__global__ void sortBlocks(int* data, int n, int blocks) {
    constexpr int half = size / 2;
    __shared__ int even[half], odd[half];
    const int t = threadIdx.x;
    for (int b = blockIdx.x; b < blocks; b += gridDim.x) {
        const int base = b * size;
        for (int i = t; i < half; i += blockDim.x) {
            const int pos = base + 2 * i;
            even[i] = pos < n ? data[pos] : INT_MAX;
            odd[i] = pos + 1 < n ? data[pos + 1] : INT_MAX;
        }
        __syncthreads();

        for (int round = 0; round < half; ++round) {
            for (int i = t; i < half; i += blockDim.x)
                compareExchange(even[i], odd[i]);
            __syncthreads();
            for (int i = t; i < half - 1; i += blockDim.x)
                compareExchange(odd[i], even[i + 1]);
            __syncthreads();
        }
        for (int i = t; i < half; i += blockDim.x) {
            data[base + 2 * i] = even[i];
            data[base + 2 * i + 1] = odd[i];
        }
        __syncthreads();
    }
}

template<int size>
__global__ void mergeNeighbors(int* data, int pairs, int parity) {
    __shared__ int values[2 * size];
    const int t = threadIdx.x;
    for (int pair = blockIdx.x; pair < pairs; pair += gridDim.x) {
        int* left = data + (2 * pair + parity) * size;
        int* right = left + size;
        if (__syncthreads_or(t == 0 && left[size - 1] <= right[0]))
            continue;

        // Read the second sorted half in reverse for the first split.
        for (int i = t; i < size; i += blockDim.x) {
            const int a = left[i], b = right[size - 1 - i];
            values[i] = min(a, b);
            values[size + i] = max(a, b);
        }
        __syncthreads();
        for (int step = size / 2; step >= 32; step /= 2) {
            for (int i = t; i < size; i += blockDim.x) {
                const int j = 2 * i - (i & (step - 1));
                compareExchange(values[j], values[j + step]);
            }
            __syncthreads();
        }
        // The last five steps only exchange values within a warp.
        for (int i = t; i < 2 * size; i += blockDim.x) {
            int value = values[i];
            for (int step = 16; step > 0; step /= 2) {
                const int other = __shfl_xor_sync(0xffffffffu, value, step);
                value = (i & step) ? max(value, other) : min(value, other);
            }
            left[i] = value;
        }
    }
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template<int size>
void sortOnGpu(int* data, int n, int threads, int grid = 0) {
    static_assert(size >= 32 && (size & (size - 1)) == 0);
    const int blocks = (n + size - 1) / size;
    sortBlocks<size><<<grid ? grid : blocks, threads>>>(data, n, blocks);
    check(cudaGetLastError());
    for (int phase = 0; phase < blocks; ++phase) {
        const int parity = phase % 2;
        const int pairs = (blocks - parity) / 2;
        if (!pairs) continue;
        mergeNeighbors<size><<<grid ? grid : pairs, threads>>>(
            data, pairs, parity);
        check(cudaGetLastError());
    }
}

class Event {
public:
    Event() { check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t event{};
};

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

struct Launch {
    int grid, threads;
};

constexpr std::array<Launch, 7> configs{{
    {1, 32}, {4, 64}, {16, 128}, {64, 256},
    {256, 256}, {512, 512}, {1024, 1024}
}};
constexpr int seed = 0x2060;

inline void compareCpu(int& a, int& b) {
    const int x = a, y = b;
    a = std::min(x, y);
    b = std::max(x, y);
}

// Same sorting network as on the GPU, with the second half reversed in place.
template<int size>
void sortOnCpu(int* values, int n) {
    const int blocks = (n + size - 1) / size;
    std::fill(values + n, values + blocks * size, INT_MAX);
    for (int b = 0; b < blocks; ++b) {
        auto first = values + b * size;
        for (int phase = 0; phase < size; ++phase)
            for (int i = phase % 2; i + 1 < size; i += 2)
                compareCpu(first[i], first[i + 1]);
    }
    for (int phase = 0; phase < blocks; ++phase) {
        for (int b = phase % 2; b + 1 < blocks; b += 2) {
            auto first = values + b * size;
            if (first[size - 1] <= first[size]) continue;
            std::reverse(first + size, first + 2 * size);
            for (int step = size; step > 0; step /= 2)
                for (int j = 0; j < 2 * size; j += 2 * step)
                    for (int i = j; i < j + step; ++i)
                        compareCpu(first[i], first[i + step]);
        }
    }
}

template<class Run>
double median(int repetitions, Run run) {
    run();
    std::vector<double> times(repetitions);
    for (double& time : times) {
        time = run();
        if (!(time > 0)) throw std::runtime_error("Invalid time");
    }
    std::sort(times.begin(), times.end());
    return times[repetitions / 2];
}

struct Experiment {
    std::ostream& out;
    std::string machine = metadata();
    Event start, stop;

    template<int size>
    void sweep(int n, const std::string& series, const std::vector<Launch>& launches) {
        using Clock = std::chrono::steady_clock;
        const int repeats = n <= 262144 ? 5 : 3;
        const int blocks = (n + size - 1) / size;
        const auto bytes = n * sizeof(int);
        std::mt19937 rng(seed + n);
        std::vector<int> input(n), result(blocks * size);
        for (int& x : input) x = static_cast<int>(rng());
        input.front() = INT_MAX;
        input.back() = INT_MIN;
        auto expected = input;
        std::sort(expected.begin(), expected.end());
        const auto verify = [&] {
            if (!std::equal(expected.begin(), expected.end(), result.begin()))
                throw std::runtime_error("Mismatch against std::sort");
        };
        double cpu = 0;
        if (series == "main") {
            cpu = median(repeats, [&] {
                std::copy(input.begin(), input.end(), result.begin());
                const auto t0 = Clock::now();
                sortOnCpu<size>(result.data(), n);
                const auto t1 = Clock::now();
                verify();
                return std::chrono::duration<double, std::milli>(t1 - t0).count();
            });
        }
        int* ptr = nullptr;
        check(cudaMalloc(&ptr, result.size() * sizeof(int)));
        std::unique_ptr<int, decltype(&cudaFree)> device(ptr, cudaFree);
        for (const auto& launch : launches) {
            const int grid = launch.grid;
            const int threads = launch.threads;
            const double gpu = median(repeats, [&] {
                check(cudaMemcpy(device.get(), input.data(), bytes, cudaMemcpyHostToDevice));
                check(cudaEventRecord(start.event));
                sortOnGpu<size>(device.get(), n, threads, grid);
                check(cudaEventRecord(stop.event));
                check(cudaEventSynchronize(stop.event));
                float ms;
                check(cudaEventElapsedTime(&ms, start.event, stop.event));
                check(cudaMemcpy(result.data(), device.get(), bytes, cudaMemcpyDeviceToHost));
                verify();
                return ms;
            });
            out << series << ',' << n << ',' << seed + n << ',' << size << ','
                << (grid ? grid : blocks) << ',' << threads << ','
                << (grid ? "fixed" : "covering") << ',';
            if (series == "main") out << cpu;
            out << ',' << gpu << ',' << (series == "main" ? repeats : 0)
                << ',' << repeats << ",0," << machine << std::endl;
            std::cerr << n << " B=" << size << " grid=" << (grid ? grid : blocks)
                      << " threads=" << threads;
            if (cpu) std::cerr << " CPU=" << cpu;
            std::cerr << " GPU=" << gpu << " ms\n";
        }
    }
};

int main(int argc, char** argv) try {
    const bool extra = argc == 3 && std::string(argv[2]) == "--extra";
    if (argc > 3 || (argc == 3 && !extra))
        throw std::runtime_error("Usage: lab5_benchmark [output.csv [--extra]]");
    std::ofstream file;
    if (argc > 1) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(argv[1]);
    }
    auto& out = argc > 1 ? static_cast<std::ostream&>(file) : std::cout;
    out << std::setprecision(17)
        << "series,n,seed,tile,grid,block,grid_mode,cpu_ms,gpu_ms,cpu_reps,gpu_reps,"
           "mismatches,cpu,gpu,sm,memory_bytes,driver,cuda_driver_api,cuda_runtime,nvcc,gcc\n";
    Experiment experiment{out};
    if (extra) {
        for (int n : {65536, 262144, 1048576, 4194304}) {
            experiment.sweep<512>(n, "tile", {{0, 512}});
            experiment.sweep<1024>(n, "tile", {{0, 512}});
            experiment.sweep<2048>(n, "tile", {{0, 512}});
            experiment.sweep<4096>(n, "tile", {{0, 512}});
        }
        experiment.sweep<256>(1048576, "grid", {{512, 128}, {1024, 128},
            {2048, 128}, {4096, 128}, {8192, 128}});
    } else {
        const std::vector<Launch> standard(configs.begin(), configs.end());
        for (int n : {1024, 2048, 4097, 8192, 16384, 32768, 65536, 131072,
                      262144, 524288, 1048576})
            experiment.sweep<2048>(n, "main", standard);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
