#include <iostream>
#include <vector>
#include <iomanip>

__global__ void kernel(double *arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = blockDim.x * gridDim.x;
    while(idx < n) {
        arr[idx] *= arr[idx];
        idx += offset;
    }
}

int main() {
    size_t n;
    std::cin >> n;

    auto arr = std::vector<double>(n);
    for (size_t i = 0; i < n; i++)
        std::cin >> arr[i];

    double *dev_arr;

    cudaMalloc(&dev_arr, sizeof(double) * n);
    cudaMemcpy(dev_arr, arr.data(), sizeof(double) * n, cudaMemcpyHostToDevice);

    kernel<<<2048, 1024>>>(dev_arr, n);

    cudaMemcpy(arr.data(), dev_arr, sizeof(double) * n, cudaMemcpyDeviceToHost);

    std::cout << std::scientific << std::setprecision(10);
    for(size_t i = 0; i < n; i++)
        std::cout << arr[i] << ' ';

    cudaFree(dev_arr);

    return 0;
}