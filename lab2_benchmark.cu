#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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

__host__ __device__ inline float luminance(const uchar4& pixel) {
    return 0.299f * pixel.x + 0.587f * pixel.y + 0.114f * pixel.z;
}

__device__ inline float textureLuminance(cudaTextureObject_t texture, int x, int y) {
    return luminance(tex2D<uchar4>(texture, x + 0.5f, y + 0.5f));
}

__device__ inline uchar4 prewittPixel(cudaTextureObject_t texture, int x, int y) {
    float gx = 0.0f;
    float gy = 0.0f;
    for (int offset = -1; offset <= 1; ++offset) {
        gx += textureLuminance(texture, x + 1, y + offset)
            - textureLuminance(texture, x - 1, y + offset);
        gy += textureLuminance(texture, x + offset, y + 1)
            - textureLuminance(texture, x + offset, y - 1);
    }
    const auto value = static_cast<unsigned char>(
        fminf(255.0f, sqrtf(gx * gx + gy * gy)));
    return make_uchar4(value, value, value, 0);
}

__global__ void prewittKernel(cudaTextureObject_t texture, uchar4* output,
                              int width, int height) {
    const int firstX = blockIdx.x * blockDim.x + threadIdx.x;
    const int firstY = blockIdx.y * blockDim.y + threadIdx.y;
    const int strideX = blockDim.x * gridDim.x;
    const int strideY = blockDim.y * gridDim.y;

    // Pack short row ends together so that only the final warp can be partial.
    if (width % warpSize != 0) {
        const int first = firstY * strideX + firstX;
        const int stride = strideY * strideX;
        for (int i = first; i < width * height; i += stride) {
            const int y = i / width;
            output[i] = prewittPixel(texture, i - y * width, y);
        }
        return;
    }

    for (int y = firstY; y < height; y += strideY) {
        for (int x = firstX; x < width; x += strideX) {
            output[y * width + x] = prewittPixel(texture, x, y);
        }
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

class ImageArray {
public:
    ImageArray(int width, int height) {
        const auto format = cudaCreateChannelDesc<uchar4>();
        cudaCheck(cudaMallocArray(&array_, &format, width, height), "cudaMallocArray");
    }

    ~ImageArray() { cudaFreeArray(array_); }
    ImageArray(const ImageArray&) = delete;
    ImageArray& operator=(const ImageArray&) = delete;
    [[nodiscard]] cudaArray_t get() const { return array_; }

    void upload(const uchar4* pixels, int width, int height) const {
        const auto rowBytes = static_cast<std::size_t>(width) * sizeof(uchar4);
        cudaCheck(cudaMemcpy2DToArray(array_, 0, 0, pixels, rowBytes, rowBytes,
                                      height, cudaMemcpyHostToDevice), "cudaMemcpy2DToArray");
    }

private:
    cudaArray_t array_ = nullptr;
};

class ImageTexture {
public:
    explicit ImageTexture(cudaArray_t array) {
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array;

        cudaTextureDesc description{};
        description.addressMode[0] = cudaAddressModeClamp;
        description.addressMode[1] = cudaAddressModeClamp;
        description.filterMode = cudaFilterModePoint;
        description.readMode = cudaReadModeElementType;
        description.normalizedCoords = false;
        cudaCheck(cudaCreateTextureObject(&texture_, &resource, &description, nullptr),
                  "cudaCreateTextureObject");
    }

    ~ImageTexture() { cudaDestroyTextureObject(texture_); }
    ImageTexture(const ImageTexture&) = delete;
    ImageTexture& operator=(const ImageTexture&) = delete;
    [[nodiscard]] cudaTextureObject_t get() const { return texture_; }

private:
    cudaTextureObject_t texture_ = 0;
};

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::uint32_t seed = 0x2060u;

struct Shape { int width, height; };

struct Configuration { dim3 grid, block; };
constexpr Configuration checker{{8, 32}, {32, 8}};

constexpr std::array<Shape, 11> shapes{{
    {64, 64}, {257, 129}, {512, 512}, {1280, 720},
    {1024, 1024}, {1920, 1080}, {2560, 1440}, {2048, 2048},
    {3840, 2160}, {4096, 4096}, {8192, 8192}
}};

// Match the seven 1D (grid, block) pairs by total blocks and threads per block.
constexpr std::array<Configuration, 7> configurations{{
    {{1, 1}, {8, 4}}, {{2, 2}, {8, 8}}, {{4, 4}, {16, 8}},
    {{8, 8}, {16, 16}}, {{16, 16}, {16, 16}},
    {{32, 16}, {32, 16}}, {{32, 32}, {32, 32}}
}};

float median(std::vector<float>& values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

std::vector<uchar4> generateImage(int width, int height) {
    std::vector<uchar4> pixels(static_cast<std::size_t>(width) * height);
    std::uint32_t state = seed;
    for (auto& pixel : pixels) {
        state = state * 1664525u + 1013904223u;
        pixel = make_uchar4(static_cast<unsigned char>(state >> 24),
                            static_cast<unsigned char>(state >> 16),
                            static_cast<unsigned char>(state >> 8), 255);
    }
    return pixels;
}

void cpuPrewitt(const std::vector<uchar4>& source, std::vector<uchar4>& output,
                int width, int height) {
    const auto at = [&](int x, int y) {
        x = std::clamp(x, 0, width - 1);
        y = std::clamp(y, 0, height - 1);
        return luminance(source[static_cast<std::size_t>(y) * width + x]);
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float gx = 0.0f;
            float gy = 0.0f;
            for (int delta = -1; delta <= 1; ++delta) {
                gx += at(x + 1, y + delta) - at(x - 1, y + delta);
                gy += at(x + delta, y + 1) - at(x + delta, y - 1);
            }
            const auto value = static_cast<unsigned char>(
                std::min(255.0f, std::sqrt(gx * gx + gy * gy)));
            output[static_cast<std::size_t>(y) * width + x] =
                make_uchar4(value, value, value, 0);
        }
    }
}

float measureCpu(const std::vector<uchar4>& input, std::vector<uchar4>& expected,
                 int width, int height, int repetitions) {
    cpuPrewitt(input, expected, width, height); // warm-up
    std::vector<float> timings;
    for (int i = 0; i < repetitions; ++i) {
        const auto start = Clock::now();
        cpuPrewitt(input, expected, width, height);
        const auto stop = Clock::now();
        timings.push_back(std::chrono::duration<float, std::milli>(stop - start).count());
    }
    return median(timings);
}

int maxDifference(const std::vector<uchar4>& actual,
                  const std::vector<uchar4>& expected) {
    int maximum = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        maximum = std::max(maximum, std::abs(int(actual[i].x) - int(expected[i].x)));
        if (actual[i].x != actual[i].y || actual[i].x != actual[i].z || actual[i].w != 0) {
            throw std::runtime_error("Invalid GPU output channels");
        }
    }
    return maximum;
}

constexpr std::array<Configuration, 3> largeGrids{{
    {{64, 64}, {16, 16}}, {{128, 128}, {16, 16}}, {{256, 256}, {16, 16}}
}};

std::string metadata() {
    cudaDeviceProp property{};
    cudaCheck(cudaGetDeviceProperties(&property, 0), "cudaGetDeviceProperties");
    if (checker.block.x != static_cast<unsigned>(property.warpSize))
        throw std::runtime_error("Expected one warp per block row");
    cudaFuncAttributes kernel{};
    cudaCheck(cudaFuncGetAttributes(&kernel, prewittKernel), "cudaFuncGetAttributes");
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
    const auto fixedPath = outputPath.parent_path() / (outputPath.stem().string() + "_checker.csv");
    std::ofstream csv(outputPath), large(extraPath), fixed(fixedPath);
    const auto machine = metadata();
    for (auto* stream : {&csv, &large, &fixed}) {
        stream->exceptions(std::ios::failbit | std::ios::badbit);
        *stream << "width,height,pixels,cpu_ms,gpu_ms,grid_x,grid_y,block_x,block_y,"
                   "cpu_reps,gpu_reps,max_difference,gpu,sm,cuda_runtime,cpu,driver,cuda_driver_api,"
                   "memory_bytes,sm_arch,nvcc,host_compiler,seed,series\n"
                << std::setprecision(12);
    }
    CudaEvent start, stop;
    for (const Shape shape : shapes) {
        const int width = shape.width, height = shape.height;
        const auto count = static_cast<std::size_t>(width) * height;
        const auto bytes = count * sizeof(uchar4);
        std::vector<uchar4> expected(count), actual(count);
        const auto input = generateImage(width, height);
        const auto cpuMs = measureCpu(input, expected, width, height, cpuReps);
        ImageArray image(width, height);
        image.upload(input.data(), width, height);
        ImageTexture texture(image.get());
        DeviceBuffer<uchar4> output(count);
        auto measure = [&](Configuration config, std::ostream& out, const char* series) {
            cudaCheck(cudaMemset(output.data(), 0xff, bytes), "mark unwritten pixels");
            int difference = 0;
            const float gpuMs = measureGpu([&] {
                prewittKernel<<<config.grid, config.block>>>(texture.get(), output.data(),
                                                            width, height);
            }, [&] {
                cudaCheck(cudaMemcpy(actual.data(), output.data(), bytes, cudaMemcpyDeviceToHost),
                          "cudaMemcpy result");
                difference = std::max(difference, maxDifference(actual, expected));
                if (difference > 1) throw std::runtime_error("Prewitt error exceeds 1");
            }, start, stop);
            out << width << ',' << height << ',' << count << ','
                << cpuMs << ',' << gpuMs << ',' << config.grid.x << ',' << config.grid.y << ','
                << config.block.x << ',' << config.block.y << ','
                << cpuReps << ',' << gpuReps << ',' << difference << ',' << machine << ',' << series << '\n';
        };
        // Compare equal thread counts back to back on the same input.
        constexpr std::size_t previous = 4;
        measure(checker, fixed, "checker");
        measure(configurations[previous], csv, "comparison");
        for (std::size_t j = 0; j < configurations.size(); ++j)
            if (j != previous) measure(configurations[j], csv, "comparison");
        for (const auto config : largeGrids) measure(config, large, "large");
        csv.flush();
        large.flush();
        fixed.flush();
        std::cout << width << 'x' << height << " verified" << std::endl;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        run(argc > 1 ? argv[1] : "reports/lab2/data/sweep.csv");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
