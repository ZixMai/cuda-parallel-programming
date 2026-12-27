#include <cuda_runtime.h>
#include <cstddef>
#include <cmath>

#include <cstdint>
#include <fstream>
#include <iostream>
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

constexpr std::int64_t maxPixels = 100'000'000;

void processImage(const std::string& inputPath, const std::string& outputPath) {
    std::ifstream input(inputPath, std::ios::binary);
    std::int32_t width = 0;
    std::int32_t height = 0;
    if (!input.read(reinterpret_cast<char*>(&width), sizeof(width)) ||
        !input.read(reinterpret_cast<char*>(&height), sizeof(height)) ||
        width <= 0 || height <= 0 || width >= (1 << 16) || height >= (1 << 16) ||
        static_cast<std::int64_t>(width) * height > maxPixels) {
        throw std::runtime_error("Invalid image header");
    }

    const auto count = static_cast<std::size_t>(width) * height;
    std::vector<uchar4> pixels(count);
    if (!input.read(reinterpret_cast<char*>(pixels.data()), count * sizeof(uchar4))) {
        throw std::runtime_error("Invalid image data");
    }

    ImageArray image(width, height);
    image.upload(pixels.data(), width, height);
    ImageTexture texture(image.get());
    DeviceBuffer<uchar4> result(count);

    // One warp per block row, 256 threads along each grid axis.
    constexpr dim3 blocks(8, 32);
    constexpr dim3 threads(32, 8);
    static_assert(threads.x == 32 && threads.x * threads.y == 256);
    prewittKernel<<<blocks, threads>>>(texture.get(), result.data(), width, height);
    cudaCheck(cudaGetLastError(), "prewittKernel launch");
    cudaCheck(cudaMemcpy(pixels.data(), result.data(), count * sizeof(uchar4),
                         cudaMemcpyDeviceToHost), "cudaMemcpy result");

    std::ofstream output(outputPath, std::ios::binary);
    output.write(reinterpret_cast<const char*>(&width), sizeof(width));
    output.write(reinterpret_cast<const char*>(&height), sizeof(height));
    output.write(reinterpret_cast<const char*>(pixels.data()), count * sizeof(uchar4));
    if (!output) {
        throw std::runtime_error("Cannot write output image");
    }
}

} // namespace

int main() {
    try {
        std::string inputPath;
        std::string outputPath;
        if (!std::getline(std::cin, inputPath) || !std::getline(std::cin, outputPath)) {
            throw std::runtime_error("Expected two image paths");
        }
        if (!inputPath.empty() && inputPath.back() == '\r') inputPath.pop_back();
        if (!outputPath.empty() && outputPath.back() == '\r') outputPath.pop_back();
        processImage(inputPath, outputPath);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
