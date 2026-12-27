#include <cuda_runtime.h>
#include <string>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

// Exact in-place computation and grid-stride indexing from submitted main.cu.
__global__ void kernel(double *arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = blockDim.x * gridDim.x;
    while(idx < n) {
        arr[idx] *= arr[idx];
        idx += offset;
    }
}

inline void cudaCheck(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        cudaCheck(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc");
    }

    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    [[nodiscard]] T* data() const { return data_; }

private:
    T* data_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() { cudaCheck(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~CudaEvent() { cudaEventDestroy(event_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    [[nodiscard]] cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};


namespace {

using Clock = std::chrono::steady_clock;
constexpr std::array<int, 9> sizes{{1'024, 4'096, 16'384, 65'536,
                                    262'144, 1'048'576, 4'194'304,
                                    16'777'216, 33'554'431}};
struct Configuration { int grid, block; };
constexpr std::array<Configuration, 7> configurations{{
    {1, 32}, {4, 64}, {16, 128}, {64, 256},
    {256, 256}, {512, 512}, {1024, 1024}
}};

double median(std::vector<double>& measurements) {
    std::sort(measurements.begin(), measurements.end());
    return measurements[measurements.size() / 2];
}

std::vector<double> generateInput(int count) {
    std::vector<double> input(count);
    std::uint32_t state = 0x2060u;
    for (double& value : input) {
        state = state * 1664525u + 1013904223u;
        value = (static_cast<double>(state >> 8) / 16'777'216.0) - 0.5;
    }
    return input;
}

double measureCpu(const std::vector<double>& source, std::vector<double>& expected,
                  int repetitions) {
    const auto cpuSquare = [&] {
        for (auto& value : expected) value *= value;
    };
    expected = source;
    cpuSquare(); // warm-up
    std::vector<double> timings;
    for (int rep = 0; rep < repetitions; ++rep) {
        std::copy(source.begin(), source.end(), expected.begin());
        const auto start = Clock::now();
        cpuSquare();
        const auto stop = Clock::now();
        timings.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    return median(timings);
}

double measureGpu(const std::vector<double>& source, double* device,
                  int grid, int block, CudaEvent& start, CudaEvent& stop,
                  int repetitions) {
    const auto bytes = source.size() * sizeof(double);
    cudaCheck(cudaMemcpy(device, source.data(), bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy input warm-up");
    kernel<<<grid, block>>>(device, static_cast<int>(source.size()));
    cudaCheck(cudaGetLastError(), "GPU warm-up launch");
    cudaCheck(cudaDeviceSynchronize(), "GPU warm-up synchronization");
    std::vector<double> timings;
    for (int rep = 0; rep < repetitions; ++rep) {
        cudaCheck(cudaMemcpy(device, source.data(), bytes, cudaMemcpyHostToDevice),
                  "cudaMemcpy input reset");
        cudaCheck(cudaEventRecord(start.get()), "cudaEventRecord(start)");
        kernel<<<grid, block>>>(device, static_cast<int>(source.size()));
        cudaCheck(cudaGetLastError(), "kernel launch");
        cudaCheck(cudaEventRecord(stop.get()), "cudaEventRecord(stop)");
        cudaCheck(cudaEventSynchronize(stop.get()), "cudaEventSynchronize");
        float milliseconds = 0.0f;
        cudaCheck(cudaEventElapsedTime(&milliseconds, start.get(), stop.get()),
                  "cudaEventElapsedTime");
        timings.push_back(milliseconds);
    }
    return median(timings);
}

void run(const std::filesystem::path& outputPath) {
    cudaDeviceProp property{};
    cudaCheck(cudaGetDeviceProperties(&property, 0), "cudaGetDeviceProperties");
    int runtime = 0;
    cudaCheck(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    std::filesystem::create_directories(outputPath.parent_path());
    std::ofstream csv(outputPath);
    if (!csv) throw std::runtime_error("Cannot create benchmark CSV");
    csv << "n,cpu_ms,gpu_ms,grid,block,cpu_reps,gpu_reps,max_abs_error,"
           "gpu,sm,cuda_runtime\n";
    csv << std::fixed << std::setprecision(9);
    CudaEvent start, stop;
    for (const int count : sizes) {
        const auto source = generateInput(count);
        std::vector<double> expected(count);
        std::vector<double> actual(count);
        const int cpuReps = count > 4'000'000 ? 3 : 7;
        const double cpuMs = measureCpu(source, expected, cpuReps);
        DeviceBuffer<double> device(count);
        for (const auto [grid, block] : configurations) {
                constexpr int gpuReps = 7;
                const double gpuMs = measureGpu(source, device.data(), grid, block,
                                                start, stop, gpuReps);
                cudaCheck(cudaMemcpy(actual.data(), device.data(),
                                     actual.size() * sizeof(double), cudaMemcpyDeviceToHost),
                          "cudaMemcpy result");
                double maxError = 0.0;
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    maxError = std::max(maxError, std::abs(actual[i] - expected[i]));
                }
                if (maxError > 1e-10) throw std::runtime_error("GPU output differs from CPU");
                csv << count << ',' << cpuMs << ',' << gpuMs << ',' << grid << ',' << block
                    << ',' << cpuReps << ',' << gpuReps << ',' << maxError << ','
                    << property.name << ',' << property.multiProcessorCount << ','
                    << runtime << '\n';
        }
        csv.flush();
        std::cout << count << " values: CPU " << cpuMs << " ms; 7 GPU configurations OK\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        run(argc > 1 ? argv[1] : "reports/lab1/data/sweep.csv");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
