#include <cuda_runtime.h>

#include <climits>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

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

template<int size>
void sortNumbers(std::vector<int>& input, int threads) {
    const int n = static_cast<int>(input.size());
    const int capacity = (n + size - 1) / size * size;
    int* ptr = nullptr;
    check(cudaMalloc(&ptr, capacity * sizeof(int)));
    std::unique_ptr<int, decltype(&cudaFree)> device(ptr, cudaFree);
    const auto bytes = input.size() * sizeof(int);
    check(cudaMemcpy(device.get(), input.data(), bytes, cudaMemcpyHostToDevice));
    sortOnGpu<size>(device.get(), n, threads);
    check(cudaMemcpy(input.data(), device.get(), bytes, cudaMemcpyDeviceToHost));
}

int main() try {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n;
    if (!std::cin.read(reinterpret_cast<char*>(&n), sizeof(n))
        || n < 0 || n > 16'000'000) return 1;
    if (n == 0) return 0;
    std::vector<int> input(n);
    const auto bytes = n * sizeof(int);
    if (!std::cin.read(reinterpret_cast<char*>(input.data()), bytes)) return 1;
    if (n <= (1 << 17))
        sortNumbers<1024>(input, 512);
    else if (n <= (1 << 20))
        sortNumbers<2048>(input, 512);
    else
        sortNumbers<4096>(input, 512);
    std::cout.write(reinterpret_cast<const char*>(input.data()), bytes);
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
