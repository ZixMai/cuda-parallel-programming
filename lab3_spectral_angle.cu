#include <cuda_runtime.h>

#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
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

namespace {

constexpr std::int64_t maxPixels = 400'000'000;
constexpr int maxClasses = 32;
constexpr int maxSamples = 1 << 19;

struct Image {
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::vector<uchar4> pixels;
};

Image readImage(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open input image: " + path);
    }
    Image image;
    if (!input.read(reinterpret_cast<char*>(&image.width), sizeof(image.width)) ||
        !input.read(reinterpret_cast<char*>(&image.height), sizeof(image.height))) {
        throw std::runtime_error("Invalid image header");
    }
    if (image.width <= 0 || image.height <= 0 ||
        static_cast<std::int64_t>(image.width) * image.height > maxPixels) {
        throw std::runtime_error("Invalid image dimensions");
    }
    image.pixels.resize(static_cast<std::size_t>(image.width) * image.height);
    if (!input.read(reinterpret_cast<char*>(image.pixels.data()),
                    image.pixels.size() * sizeof(uchar4))) {
        throw std::runtime_error("Invalid image data");
    }
    return image;
}

void writeImage(const std::string& path, const Image& image) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(&image.width), sizeof(image.width));
    output.write(reinterpret_cast<const char*>(&image.height), sizeof(image.height));
    output.write(reinterpret_cast<const char*>(image.pixels.data()),
                 image.pixels.size() * sizeof(uchar4));
    if (!output) {
        throw std::runtime_error("Cannot write output image");
    }
}

std::array<Direction, maxClasses> readClassDirections(const Image& image, int& classCount) {
    if (!(std::cin >> classCount) || classCount < 1 || classCount > maxClasses) {
        throw std::runtime_error("Invalid number of classes");
    }
    std::array<Direction, maxClasses> directions{};
    for (int label = 0; label < classCount; ++label) {
        int sampleCount = 0;
        if (!(std::cin >> sampleCount) || sampleCount < 1 || sampleCount > maxSamples) {
            throw std::runtime_error("Invalid sample size");
        }
        uint3 sums{};
        for (int i = 0; i < sampleCount; ++i) {
            int x = 0;
            int y = 0;
            if (!(std::cin >> x >> y) || x < 0 || x >= image.width ||
                y < 0 || y >= image.height) {
                throw std::runtime_error("Invalid sample coordinate");
            }
            const uchar4 pixel = image.pixels[static_cast<std::size_t>(y) * image.width + x];
            sums.x += pixel.x;
            sums.y += pixel.y;
            sums.z += pixel.z;
        }
        directions[label] = makeDirection(sums);
    }
    return directions;
}

void classify(Image& image, const std::array<Direction, maxClasses>& directions,
              int classCount) {
    const std::size_t bytes = image.pixels.size() * sizeof(uchar4);
    DeviceBuffer<uchar4> input(image.pixels.size());
    DeviceBuffer<uchar4> output(image.pixels.size());
    cudaCheck(cudaMemcpy(input.data(), image.pixels.data(), bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy input");
    cudaCheck(cudaMemcpyToSymbol(classDirections, directions.data(),
                                 static_cast<std::size_t>(classCount) * sizeof(Direction)),
              "cudaMemcpyToSymbol directions");

    constexpr int blocks = 256;
    constexpr int threads = 256;
    spectralAngleKernel<<<blocks, threads>>>(input.data(), output.data(),
                                              image.pixels.size(), classCount);
    cudaCheck(cudaGetLastError(), "spectralAngleKernel launch");
    cudaCheck(cudaDeviceSynchronize(), "spectralAngleKernel execution");
    cudaCheck(cudaMemcpy(image.pixels.data(), output.data(), bytes, cudaMemcpyDeviceToHost),
              "cudaMemcpy result");
}

} // namespace

int main() {
    try {
        std::string inputPath;
        std::string outputPath;
        if (!std::getline(std::cin, inputPath) || !std::getline(std::cin, outputPath)) {
            throw std::runtime_error("Expected two image paths");
        }
        // std::getline leaves the carriage return in CRLF input on some judges.
        if (!inputPath.empty() && inputPath.back() == '\r') inputPath.pop_back();
        if (!outputPath.empty() && outputPath.back() == '\r') outputPath.pop_back();
        Image image = readImage(inputPath);
        int classCount = 0;
        const auto directions = readClassDirections(image, classCount);
        classify(image, directions, classCount);
        writeImage(outputPath, image);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
