#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Direction {
    float3 unit;
    uint3 sum;
};

__constant__ Direction classDirections[32];

using Word = unsigned long long;
struct Product { Word high, middle, low; };

__host__ __device__ inline Word highHalf(Word a, Word b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    constexpr Word mask = 0xffffffffULL;
    const Word a0 = a & mask, a1 = a >> 32;
    const Word b0 = b & mask, b1 = b >> 32;
    const Word cross = a1 * b0 + ((a0 * b0) >> 32);
    return a1 * b1 + (cross >> 32) + ((a0 * b1 + (cross & mask)) >> 32);
#endif
}

__host__ __device__ inline Word dot(uint3 a, uint3 b) {
    return Word(a.x) * b.x + Word(a.y) * b.y + Word(a.z) * b.z;
}

// (p dot a)^2 * (b dot b) can need 129 bits at the sample limit.
__host__ __device__ inline Product crossScore(uint3 p, uint3 a, uint3 b) {
    const Word d = dot(p, a);
    const Word norm = dot(b, b);
    const Word lo = d * d, hi = highHalf(d, d);
    const Word carry = highHalf(lo, norm);
    const Word mid = hi * norm + carry;
    return {highHalf(hi, norm) + (mid < carry), mid, lo * norm};
}

__host__ __device__ inline bool closer(uchar4 pixel, uint3 a, uint3 b) {
    const uint3 p = make_uint3(pixel.x, pixel.y, pixel.z);
    const Product x = crossScore(p, a, b), y = crossScore(p, b, a);
    if (x.high != y.high) return x.high > y.high;
    if (x.middle != y.middle) return x.middle > y.middle;
    return x.low > y.low;
}

__host__ __device__ inline unsigned char classifyPixel(
        uchar4 pixel, const Direction* directions, int count) {
    float bestScore = 0;
    unsigned char bestClass = 0;
    for (int label = 0; label < count; ++label) {
        const float3 d = directions[label].unit;
        const float score = pixel.x * d.x + pixel.y * d.y + pixel.z * d.z;
        if (score == 0) continue;
        // The guard selects exact arithmetic, not an approximate tie.
        const bool close = fabsf(score - bestScore) <= 8 * FLT_EPSILON * bestScore;
        if (close ? closer(pixel, directions[label].sum, directions[bestClass].sum)
                  : score > bestScore) {
            bestScore = score;
            bestClass = static_cast<unsigned char>(label);
        }
    }
    return bestClass;
}

__global__ void spectralAngleKernel(const uchar4* input, uchar4* output,
                                    std::size_t pixelCount, int classCount) {
    const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = first; i < pixelCount; i += stride) {
        uchar4 pixel = input[i];
        pixel.w = classifyPixel(pixel, classDirections, classCount);
        output[i] = pixel;
    }
}

Direction makeDirection(uint3 sum) {
    const double norm = std::sqrt(static_cast<double>(dot(sum, sum)));
    if (norm == 0) return {make_float3(0, 0, 0), sum};
    return {make_float3(static_cast<float>(sum.x / norm),
                        static_cast<float>(sum.y / norm),
                        static_cast<float>(sum.z / norm)), sum};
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
constexpr std::uint32_t seed = 0x2060u;
constexpr int classCount = 8;
constexpr int samplesPerClass = 64;

struct Shape { int width, height; };

constexpr std::array<Shape, 11> shapes{{
    {64, 64}, {257, 129}, {512, 512}, {1280, 720},
    {1024, 1024}, {1920, 1080}, {2560, 1440}, {2048, 2048},
    {3840, 2160}, {4096, 4096}, {8192, 8192}
}};

struct Configuration { int grid, block; };
constexpr std::array<Configuration, 7> configurations{{
    {1, 32}, {4, 64}, {16, 128}, {64, 256},
    {256, 256}, {512, 512}, {1024, 1024}
}};

template <typename T>
T median(std::vector<T>& values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

std::vector<uchar4> generateImage(std::size_t count) {
    const std::array<uchar4, classCount> palette{{
        {235, 25, 25, 0}, {25, 235, 25, 0}, {25, 25, 235, 0},
        {235, 235, 25, 0}, {235, 25, 235, 0}, {25, 235, 235, 0},
        {230, 135, 25, 0}, {110, 115, 230, 0}
    }};
    std::vector<uchar4> image(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525u + 1013904223u;
        const int noise = static_cast<int>(state >> 24) % 25 - 12;
        const uchar4 center = palette[i % classCount];
        image[i] = make_uchar4(
            static_cast<unsigned char>(std::clamp(static_cast<int>(center.x) + noise, 0, 255)),
            static_cast<unsigned char>(std::clamp(static_cast<int>(center.y) - noise, 0, 255)),
            static_cast<unsigned char>(std::clamp(static_cast<int>(center.z) + noise / 2, 0, 255)),
            static_cast<unsigned char>(state >> 16));
    }
    return image;
}

std::array<Direction, 32> sampleDirections(const std::vector<uchar4>& image) {
    std::array<Direction, 32> directions{};
    for (int label = 0; label < classCount; ++label) {
        uint3 sums{};
        for (int i = 0; i < samplesPerClass; ++i) {
            const uchar4 pixel = image[static_cast<std::size_t>(i) * classCount + label];
            sums.x += pixel.x;
            sums.y += pixel.y;
            sums.z += pixel.z;
        }
        directions[label] = makeDirection(sums);
    }
    return directions;
}

void classifyCpu(const std::vector<uchar4>& input, std::vector<uchar4>& output,
                 const std::array<Direction, 32>& directions) {
    for (std::size_t index = 0; index < input.size(); ++index) {
        uchar4 pixel = input[index];
        pixel.w = classifyPixel(pixel, directions.data(), classCount);
        output[index] = pixel;
    }
}

double cpuMilliseconds(const std::vector<uchar4>& input, std::vector<uchar4>& output,
                       const std::array<Direction, 32>& directions, int repetitions) {
    classifyCpu(input, output, directions);
    std::vector<double> samples;
    samples.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        classifyCpu(input, output, directions);
        const auto stop = Clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    return median(samples);
}

std::size_t mismatchCount(const std::vector<uchar4>& expected,
                          const std::vector<uchar4>& actual) {
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        mismatches += expected[i].x != actual[i].x || expected[i].y != actual[i].y ||
                      expected[i].z != actual[i].z || expected[i].w != actual[i].w;
    }
    return mismatches;
}

constexpr std::array<Configuration, 3> largeGrids{{
    {2048, 256}, {4096, 256}, {8192, 256}
}};

std::string metadata() {
    cudaDeviceProp property{};
    cudaCheck(cudaGetDeviceProperties(&property, 0), "cudaGetDeviceProperties");
    cudaFuncAttributes kernel{};
    cudaCheck(cudaFuncGetAttributes(&kernel, spectralAngleKernel), "cudaFuncGetAttributes");
    int runtime = 0, api = 0;
    cudaCheck(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    cudaCheck(cudaDriverGetVersion(&api), "cudaDriverGetVersion");
    std::string cpu = "unknown", driver = "unknown", line;
#ifdef __linux__
    std::ifstream info("/proc/cpuinfo");
    while (std::getline(info, line)) {
        if (line.rfind("model name", 0) == 0) {
            cpu = line.substr(line.find(':') + 2);
            break;
        }
    }
    std::ifstream("/sys/module/nvidia/version") >> driver;
#elif defined(_WIN32)
    if (const char* name = std::getenv("PROCESSOR_IDENTIFIER")) cpu = name;
    driver = "API " + std::to_string(api);
#endif
    std::ostringstream result;
    result << property.name << ',' << property.multiProcessorCount << ',' << runtime
           << ',' << std::quoted(cpu) << ',' << driver << ',' << api << ','
           << property.totalGlobalMem << ',' << kernel.binaryVersion << ','
           << __CUDACC_VER_MAJOR__ << '.' << __CUDACC_VER_MINOR__ << '.' << __CUDACC_VER_BUILD__
#ifdef _MSC_VER
           << ",MSVC " << _MSC_VER
#else
           << ',' << __VERSION__
#endif
           << ',' << seed;
    return result.str();
}

constexpr int cpuReps = 5, gpuReps = 7;

template<class Launch, class Verify>
float measureGpu(Launch launch, Verify verify, CudaEvent& start, CudaEvent& stop) {
    launch();
    cudaCheck(cudaGetLastError(), "warm-up launch");
    cudaCheck(cudaDeviceSynchronize(), "warm-up synchronization");
    std::vector<float> samples(gpuReps);
    for (float& ms : samples) {
        cudaCheck(cudaEventRecord(start.get()), "cudaEventRecord(start)");
        launch();
        cudaCheck(cudaEventRecord(stop.get()), "cudaEventRecord(stop)");
        cudaCheck(cudaGetLastError(), "kernel launch");
        cudaCheck(cudaEventSynchronize(stop.get()), "cudaEventSynchronize");
        cudaCheck(cudaEventElapsedTime(&ms, start.get(), stop.get()), "cudaEventElapsedTime");
        if (!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("Invalid timing");
        verify();
    }
    return median(samples);
}

void run(const std::filesystem::path& outputPath) {
    if (outputPath.has_parent_path()) std::filesystem::create_directories(outputPath.parent_path());
    const auto extraPath = outputPath.parent_path() / (outputPath.stem().string() + "_large.csv");
    std::ofstream csv(outputPath), large(extraPath);
    const auto machine = metadata();
    for (auto* stream : {&csv, &large}) {
        stream->exceptions(std::ios::failbit | std::ios::badbit);
        *stream << "width,height,pixels,classes,samples_per_class,cpu_ms,gpu_ms,grid,block,"
                   "cpu_reps,gpu_reps,mismatches,gpu,sm,cuda_runtime,cpu,driver,cuda_driver_api,"
                   "memory_bytes,sm_arch,nvcc,host_compiler,seed,series\n"
                << std::setprecision(12);
    }
    CudaEvent start, stop;
    for (const Shape shape : shapes) {
        const int width = shape.width, height = shape.height;
        const auto count = static_cast<std::size_t>(width) * height;
        const auto bytes = count * sizeof(uchar4);
        std::vector<uchar4> expected(count), actual(count);
        const auto input = generateImage(count);
        const auto directions = sampleDirections(input);
        const auto cpuMs = cpuMilliseconds(input, expected, directions, cpuReps);
        DeviceBuffer<uchar4> deviceInput(count), output(count);
        cudaCheck(cudaMemcpy(deviceInput.data(), input.data(), bytes, cudaMemcpyHostToDevice),
                  "cudaMemcpy input");
        cudaCheck(cudaMemcpyToSymbol(classDirections, directions.data(),
                                     classCount * sizeof(Direction)), "cudaMemcpyToSymbol");
        auto measure = [&](Configuration config, std::ostream& out, const char* series) {
            cudaCheck(cudaMemset(output.data(), 0xff, bytes), "mark unwritten pixels");
            std::size_t mismatches = 0;
            const float gpuMs = measureGpu([&] {
                spectralAngleKernel<<<config.grid, config.block>>>(deviceInput.data(), output.data(),
                                                                   count, classCount);
            }, [&] {
                cudaCheck(cudaMemcpy(actual.data(), output.data(), bytes, cudaMemcpyDeviceToHost),
                          "cudaMemcpy result");
                mismatches = mismatchCount(expected, actual);
                if (mismatches) throw std::runtime_error("Mismatch in classification");
            }, start, stop);
            out << width << ',' << height << ',' << count << ','
                << classCount << ',' << samplesPerClass << ','
                << cpuMs << ',' << gpuMs << ',' << config.grid << ',' << config.block << ','
                << cpuReps << ',' << gpuReps << ',' << mismatches << ',' << machine << ',' << series << '\n';
        };
        // C5 is the checker launch at every resolution. Other pairs are independent controls.
        constexpr std::size_t fixed = 4;
        measure(configurations[fixed], csv, "checker");
        for (std::size_t j = 0; j < configurations.size(); ++j)
            if (j != fixed) measure(configurations[j], csv, "comparison");
        for (const auto config : largeGrids) measure(config, large, "large");
        csv.flush();
        large.flush();
        std::cout << width << 'x' << height << " verified" << std::endl;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        run(argc > 1 ? argv[1] : "reports/lab3/data/sweep.csv");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
