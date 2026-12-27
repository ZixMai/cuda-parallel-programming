// Compare the two checker paths with the same dense matrix and a known determinant.
#define LAB4_NO_MAIN
#include "../lab4_determinant.cu"

#include <array>

namespace {
struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

template<class T, class Run>
void measure(int n, const char* method, Run run) {
    // J is the reversal permutation. Jv = -v for v_i = (-1)^i.
    // For multiples of four det(J + vv^T/16384) = 1 - n/16384.
    const double expected = 1. - n / 16384.;
    std::vector<T> input(n*n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const double a = (i+j == n-1) + ((i+j)%2 ? -1. : 1.) / 16384.;
            input[i*n+j] = T{a};
        }
    auto matrix = allocate<T>(input.size());
    auto result = allocate<State>(1);
    Event start, stop;
    std::array<float, 3> times{};
    double error = 0.;
    for (int trial = -1; trial < int(times.size()); ++trial) {
        State state;
        check(cudaMemcpy(matrix.get(), input.data(), input.size()*sizeof(T),
                         cudaMemcpyHostToDevice));
        check(cudaMemcpy(result.get(), &state, sizeof(state), cudaMemcpyHostToDevice));
        check(cudaEventRecord(start.value));
        run(matrix.get(), result.get());
        check(cudaEventRecord(stop.value));
        check(cudaEventSynchronize(stop.value));
        check(cudaMemcpy(&state, result.get(), sizeof(state), cudaMemcpyDeviceToHost));
        const double value = state.fraction * std::pow(10., state.exponent);
        const double diff = std::abs((value - expected) / expected);
        if (!(diff <= 1e-10)) throw std::runtime_error("Incorrect determinant");
        error = std::max(error, diff);
        if (trial >= 0)
            check(cudaEventElapsedTime(&times[trial], start.value, stop.value));
    }
    auto sorted = times;
    std::sort(sorted.begin(), sorted.end());
    if (!(sorted.front() > 0)) throw std::runtime_error("Invalid timing");
    std::cout << n << ',' << method << ',' << expected << ',' << error;
    for (float ms : times) std::cout << ',' << ms;
    std::cout << ',' << sorted[1] << std::endl;
}
}

int main() try {
    std::cout << std::setprecision(16)
              << "n,method,expected,max_relative_error,ms1,ms2,ms3,median_ms\n";
    for (int n : {2048, 4096, 10000}) {
        if (n <= 4096)
            measure<Entry>(n, "direct", [=](Entry* a, State* state) {
                factorize(a, n, state);
            });
        auto panel = allocate<Entry>(2*n*panelWidth);
        auto pivots = allocate<int>(panelWidth);
        measure<double>(n, "blocked", [&](double* a, State* state) {
            factorizeBlocked(a, n, state, panel.get(), pivots.get());
        });
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
