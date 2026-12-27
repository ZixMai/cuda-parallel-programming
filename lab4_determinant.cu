#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#if __cplusplus >= 201703L && (!defined(__GNUC__) || __GNUC__ >= 11)
#include <charconv>
#endif
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr double epsilon = 1e-7;
constexpr int searchThreads = 64;
constexpr int panelWidth = 16;
constexpr int directLimit = 1024;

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

// Pack the next panel by columns. The large matrix stays in input order.
__global__ void packPanel(const double* a, int n, int m, Entry* panel) {
    const int j = threadIdx.x, i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i < m && j < m) panel[j*m + i] = {a[i*n + j], 0.0};
}

// Keep previous multipliers in the panel in the new row order as well.
__global__ void swapPanel(Entry* panel, int m, int k, const State* state, int* pivots) {
    if (state->fraction == 0.0) return;
    const int j = threadIdx.x, p = state->row;
    if (j == k) pivots[k] = p; // selectPivot already swapped this column.
    else if (j < m && p != k) {
        Entry* column = panel + j*m;
        const Entry tmp = column[k];
        column[k] = column[p];
        column[p] = tmp;
    }
}

__global__ void reducePanel(Entry* panel, int m, int k, const State* state) {
    const int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || state->fraction == 0.0) return;
    const Entry l = divide(panel[k*m + i], panel[k*m + k]);
    panel[k*m + i] = l;
    if (l.hi == 0.0) return;
    for (int j = k + 1; j < panelWidth && j < m; ++j) {
        Entry* column = panel + j*m;
        column[i] = subtractProduct(column[i], l, column[k]);
    }
}

// Apply the same swaps to the right, then solve L11 U12 = P A12.
__global__ void solveTop(double* a, int n, int m, const Entry* panel,
                         const int* pivots, Entry* top, const State* state) {
    const int j = panelWidth + blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m || state->fraction == 0.0) return;
    for (int i = 0; i < panelWidth; ++i) {
        const int p = pivots[i];
        if (p == i) continue;
        const double tmp = a[i*n + j];
        a[i*n + j] = a[p*n + j];
        a[p*n + j] = tmp;
    }
    Entry u[panelWidth];
    #pragma unroll
    for (int i = 0; i < panelWidth; ++i) {
        Entry v{a[i*n + j], 0.};
        #pragma unroll
        for (int k = 0; k < i; ++k)
            v = subtractProduct(v, panel[k*m + i], u[k]);
        u[i] = v;
        top[i*m + j] = v;
    }
}

// Recompute a strongly cancelled dot product with both parts of L and U.
__device__ double refine(double initial, const Entry* l, const Entry* u, int m) {
    Entry result{initial, 0.};
    #pragma unroll 1
    for (int k = 0; k < panelWidth; ++k)
        result = subtractProduct(result, l[k*m], u[k*m]);
    return result.hi;
}

// A22 -= L21 U12. One block updates 64 x 64 values, 4 x 4 per thread.
constexpr int tile = 64, lanes = panelWidth, span = tile / lanes;
__global__ void updateBlock(double* a, int n, int m, const Entry* panel,
                            const Entry* top, const State* state) {
    if (state->fraction == 0.0) return;
    __shared__ double l[panelWidth][tile], u[panelWidth][tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const int row = panelWidth + blockIdx.y * tile;
    const int col = panelWidth + blockIdx.x * tile;
    bool hasL = false, hasU = false;
    #pragma unroll
    for (int i = x; i < tile; i += lanes) {
        const double left = row+i < m ? panel[y*m + row+i].hi : 0.;
        const double right = col+i < m ? top[y*m + col+i].hi : 0.;
        l[y][i] = left;
        u[y][i] = right;
        hasL |= left != 0.;
        hasU |= right != 0.;
    }
    if (!__syncthreads_or(hasL) || !__syncthreads_or(hasU)) return;
    double values[span][span];
    #pragma unroll
    for (int r = 0; r < span; ++r)
        #pragma unroll
        for (int c = 0; c < span; ++c) {
            const int i = row + y + r*lanes, j = col + x + c*lanes;
            values[r][c] = i < m && j < m ? a[i*n + j] : 0.;
        }
    #pragma unroll
    for (int k = 0; k < panelWidth; ++k)
        #pragma unroll
        for (int r = 0; r < span; ++r)
            #pragma unroll
            for (int c = 0; c < span; ++c)
                values[r][c] = fma(-l[k][y + r*lanes], u[k][x + c*lanes], values[r][c]);
    #pragma unroll
    for (int r = 0; r < span; ++r)
        #pragma unroll
        for (int c = 0; c < span; ++c) {
            const int i = row + y + r*lanes, j = col + x + c*lanes;
            const bool valid = i < m && j < m;
            const double before = valid ? a[i*n + j] : 0.;
            const double v = values[r][c];
            // Repeat the dot products together if a lane lost five decimal digits.
            const bool redo = __any_sync(0xffffffffu, fabs(v) < 1e-5 * fabs(before));
            if (valid)
                a[i*n + j] = redo ? refine(before, panel+i, top+j, m) : v;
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

void factorize(Entry* a, int n, State* state) {
    const dim3 block(32, 8);
    for (int k = 0; k < n; ++k) {
        selectPivot<<<1, searchThreads>>>(a, n, k, state);
        check(cudaGetLastError());
        const int m = n - k - 1;
        if (m == 0) break;
        swapAndScale<<<(m + 255) / 256, 256>>>(a, n, k, state);
        check(cudaGetLastError());
        const dim3 grid((n - (k + 1) / 2 * 2 + block.x - 1) / block.x,
                        (m + block.y - 1) / block.y);
        eliminate<<<grid, block>>>(a, n, k, state);
        check(cudaGetLastError());
    }
}

void factorizeBlocked(double* matrix, int n, State* state, Entry* panel, int* pivots) {
    Entry* top = panel + n * panelWidth;
    for (int base = 0; base < n; base += panelWidth) {
        double* a = matrix + base*n + base;
        const int m = n - base, width = std::min(m, panelWidth);
        packPanel<<<(m + 15) / 16, dim3(panelWidth, 16)>>>(a, n, m, panel);
        check(cudaGetLastError());
        for (int k = 0; k < width; ++k) {
            selectPivot<<<1, searchThreads>>>(panel, m, k, state);
            check(cudaGetLastError());
            if (k + 1 == m) break;
            swapPanel<<<1, panelWidth>>>(panel, m, k, state, pivots);
            check(cudaGetLastError());
            reducePanel<<<(m-k-1 + 127) / 128, 128>>>(panel, m, k, state);
            check(cudaGetLastError());
        }
        const int rest = m - width;
        if (!rest) break;
        solveTop<<<(rest + 127) / 128, 128>>>(a, n, m, panel, pivots, top, state);
        check(cudaGetLastError());
        const int blocks = (rest + tile - 1) / tile;
        updateBlock<<<dim3(blocks, blocks), dim3(lanes, lanes)>>>(a, n, m, panel, top, state);
        check(cudaGetLastError());
    }
}

class Input {
    std::string line;
    const char* cursor = "";
    const char* end = cursor;
public:
    double number() {
        while (*cursor <= ' ') {
            if (cursor != end) {
                ++cursor;
                continue;
            }
            if (!std::getline(std::cin, line)) throw std::runtime_error("Missing input");
            cursor = line.c_str();
            end = cursor + line.size();
        }
        if (*cursor >= '0' && *cursor <= '9' && cursor[1] <= ' ')
            return *cursor++ - '0';
#if __cplusplus >= 201703L && (!defined(__GNUC__) || __GNUC__ >= 11)
        double value;
        const auto result = std::from_chars(cursor + (*cursor == '+'), end, value);
        if (result.ec != std::errc{}) throw std::runtime_error("Invalid number");
        cursor = result.ptr;
#else
        char* next;
        const double value = std::strtod(cursor, &next);
        if (next == cursor) throw std::runtime_error("Invalid number");
        cursor = next;
#endif
        return value;
    }
};

void printResult(const State& state) {
    if (!std::isfinite(state.fraction))
        throw std::overflow_error("Non-finite pivot");
    std::ostringstream out;
    out << std::scientific << std::setprecision(10) << state.fraction;
    const auto text = out.str();
    const auto pos = text.find('e');
    const int e = state.fraction == 0.0 ? 0 :
                  state.exponent + std::stoi(text.substr(pos + 1));
    std::cout << text.substr(0, pos) << (e < 0 ? "e-" : "e+")
              << std::setfill('0') << std::setw(2) << std::abs(e) << '\n';
}

#ifndef LAB4_NO_MAIN
int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n;
    if (!(std::cin >> n) || n < 1 || n > 10000) return 1;
    Input input;
    auto device = allocate<State>(1);
    State state;
    check(cudaMemcpy(device.get(), &state, sizeof(state), cudaMemcpyHostToDevice));
    // --direct reproduces the original grid sweep and profiler runs.
    if (n <= directLimit || (argc == 2 && std::string(argv[1]) == "--direct")) {
        std::vector<Entry> matrix(n * n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                matrix[j*n + i].hi = input.number();
        auto a = allocate<Entry>(matrix.size());
        check(cudaMemcpy(a.get(), matrix.data(), matrix.size() * sizeof(Entry),
                         cudaMemcpyHostToDevice));
        factorize(a.get(), n, device.get());
    } else {
        constexpr int batch = 128;
        auto a = allocate<double>(n*n);
        std::vector<double> rows(batch*n);
        for (int i = 0; i < n; i += batch) {
            const int count = std::min(batch, n-i) * n;
            for (int j = 0; j < count; ++j) rows[j] = input.number();
            check(cudaMemcpy(a.get() + i*n, rows.data(), count * sizeof(double),
                             cudaMemcpyHostToDevice));
        }
        auto panel = allocate<Entry>(2 * n * panelWidth);
        auto pivots = allocate<int>(panelWidth);
        factorizeBlocked(a.get(), n, device.get(), panel.get(), pivots.get());
    }
    check(cudaMemcpy(&state, device.get(), sizeof(state), cudaMemcpyDeviceToHost));
    printResult(state);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
