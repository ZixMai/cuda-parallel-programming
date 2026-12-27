#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int count = 150, side = 512;
constexpr float a = 15, k = 50, gravity = 20, shiftZ = 0.75f;
constexpr float dt = 0.01f, damping = 0.99f, epsilon = 0.001f;
constexpr unsigned seed = 0x2060;

struct Vec {
    float x, y, z;

    __host__ __device__ Vec operator+(Vec r) const {
        return {x + r.x, y + r.y, z + r.z};
    }
    __host__ __device__ Vec operator-(Vec r) const {
        return {x - r.x, y - r.y, z - r.z};
    }
    __host__ __device__ Vec operator*(float s) const {
        return {x * s, y * s, z * s};
    }
    __host__ __device__ float norm2() const {
        return x * x + y * y + z * z;
    }
};

struct Body { Vec p, v; };
struct Source { Vec p; float q; };

__host__ __device__ inline Vec repel(Vec d, float q) {
    const float r2 = d.norm2();
    return d * (q / (r2 * sqrtf(r2) + epsilon));
}

__host__ __device__ inline float wall(float d) {
    return d / (d * d * fabsf(d) + epsilon);
}

// Every moving body has unit charge.
__host__ __device__ inline Body advance(const Body* old, int n, int i,
                                         Source eye, Source pulse) {
    const Body b = old[i];
    const Vec p = b.p;
    Vec f{wall(p.x - a) + wall(p.x + a),
          wall(p.y - a) + wall(p.y + a),
          wall(p.z - 2 * a) + wall(p.z)};
    for (int j = 0; j < n; ++j)
        f = f + repel(p - old[j].p, 1);
    f = f + repel(p - eye.p, eye.q) + repel(p - pulse.p, pulse.q);
    Vec v = b.v * damping + f * (k * dt);
    v.z -= gravity * dt;
    return {p + v * dt, v};
}

__global__ void integrate(const Body* old, Body* next, int n,
                          Source eye, Source pulse) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += gridDim.x * blockDim.x)
        next[i] = advance(old, n, i, eye, pulse);
}

__host__ __device__ inline float fieldAt(const Body* b, int n, Source pulse,
                                         int x, int y, int width) {
    const float step = 2 * a / (width - 1);
    const Vec p{x * step - a, y * step - a, shiftZ};
    float e = pulse.q / ((pulse.p - p).norm2() + epsilon);
    for (int i = 0; i < n; ++i)
        e += 1 / ((b[i].p - p).norm2() + epsilon);
    return k * e;
}

__global__ void field(const Body* b, int n, Source pulse,
                      cudaSurfaceObject_t image, int width) {
    for (int y = blockIdx.y * blockDim.y + threadIdx.y;
         y < width; y += gridDim.y * blockDim.y)
        for (int x = blockIdx.x * blockDim.x + threadIdx.x;
             x < width; x += gridDim.x * blockDim.x) {
            const float e = fieldAt(b, n, pulse, x, y, width);
            surf2Dwrite(e, image, x * sizeof(float), y);
        }
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

auto allocate(int n) {
    Body* ptr = nullptr;
    check(cudaMalloc(&ptr, n * sizeof(Body)));
    return std::unique_ptr<Body, decltype(&cudaFree)>(ptr, cudaFree);
}

std::vector<Body> initial(int n) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> random(-a, a);
    std::vector<Body> bodies(n);
    for (auto& b : bodies)
        b = {{random(rng), random(rng), a + random(rng)}, {}};
    return bodies;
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

struct Launch {
    dim3 grid, block;
};

struct Image {
    cudaArray_t array{};
    cudaSurfaceObject_t surface{};

    explicit Image(int width) {
        const auto channel = cudaCreateChannelDesc<float>();
        check(cudaMallocArray(&array, &channel, width, width,
                              cudaArraySurfaceLoadStore));
        cudaResourceDesc desc{};
        desc.resType = cudaResourceTypeArray;
        desc.res.array.array = array;
        const auto status = cudaCreateSurfaceObject(&surface, &desc);
        if (status != cudaSuccess) {
            cudaFreeArray(array);
            check(status);
        }
    }
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    ~Image() {
        cudaDestroySurfaceObject(surface);
        cudaFreeArray(array);
    }
};

struct Error {
    float absolute{}, scaled{};

    void compare(float actual, float reference) {
        const float diff = std::abs(actual - reference);
        const float fraction = diff / std::max(1.f, std::abs(reference));
        if (!(fraction <= 5e-5f)) throw std::runtime_error("CUDA mismatch");
        absolute = std::max(absolute, diff);
        scaled = std::max(scaled, fraction);
    }

    void compare(Vec v, Vec reference) {
        compare(v.x, reference.x);
        compare(v.y, reference.y);
        compare(v.z, reference.z);
    }
};

constexpr int cpuReps = 7, gpuReps = 11;
constexpr Source player{{17,-37,24},30}, pulse{{.25f,1,1.7f},50};

struct Experiment {
    std::ostream& out;
    std::string machine = metadata();
    Event start, stop;

    template<class Compute, class Kernel, class Verify>
    void measure(int n, int width, std::vector<Launch> launches,
                 Compute cpu, Kernel kernel, Verify verify) {
        using Clock = std::chrono::steady_clock;
        const double cpuMs = median(cpuReps, [&] {
            auto begin = Clock::now();
            cpu();
            return std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
        });
        int index = 0;
        for (const auto& launch : launches) {
            const dim3 g = launch.grid, b = launch.block;
            if (b.x * b.y > 1024 || !g.x || !g.y || !b.x || !b.y)
                throw std::runtime_error("Invalid launch");
            Error errors;
            const double gpuMs = median(gpuReps, [&] {
                check(cudaEventRecord(start.event));
                kernel(g, b);
                check(cudaEventRecord(stop.event));
                check(cudaGetLastError());
                check(cudaEventSynchronize(stop.event));
                float ms;
                check(cudaEventElapsedTime(&ms, start.event, stop.event));
                verify(errors);
                return ms;
            });
            out << (width ? "field" : "physics") << ',' << n << ',' << width << ','
                << seed << ',' << (++index <= 7 ? "fixed" : "extra") << ','
                << g.x << ',' << g.y << ',' << b.x << ',' << b.y << ','
                << cpuMs << ',' << gpuMs << ',' << cpuReps << ',' << gpuReps << ','
                << errors.absolute << ',' << errors.scaled << ",0," << machine << '\n';
        }
        out.flush();
    }

    void physics(int n) {
        const auto input = initial(n);
        std::vector<Body> reference(n), result(n);
        auto old = allocate(n), next = allocate(n);
        check(cudaMemcpy(old.get(), input.data(), n * sizeof(Body), cudaMemcpyHostToDevice));
        std::vector<Launch> configs{{1,32},{4,64},{16,128},{64,256},
                                    {256,256},{512,512},{1024,1024}};
        if (n == count) configs.push_back({5,32});
        measure(n, 0, configs, [&] {
            for (int i = 0; i < n; ++i)
                reference[i] = advance(input.data(), n, i, player, pulse);
        }, [&](dim3 grid, dim3 block) {
            integrate<<<grid,block>>>(old.get(), next.get(), n, player, pulse);
        }, [&](Error& e) {
            check(cudaMemcpy(result.data(), next.get(), n * sizeof(Body),
                             cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                e.compare(result[i].p, reference[i].p);
                e.compare(result[i].v, reference[i].v);
            }
        });
    }

    void floorMap(int w) {
        const auto input = initial(count);
        auto old = allocate(count);
        check(cudaMemcpy(old.get(), input.data(), count * sizeof(Body), cudaMemcpyHostToDevice));
        Image output(w);
        std::vector<float> reference(w*w), result(w*w);
        std::vector<Launch> configs{
            {{1,1},{8,4}}, {{2,2},{8,8}}, {{4,4},{16,8}}, {{8,8},{16,16}},
            {{16,16},{16,16}}, {{32,16},{32,16}}, {{32,32},{32,32}}
        };
        if (w == side || w == 1024) configs.push_back({{32,32},{16,16}});
        if (w == 1024)
            for (dim3 g : {dim3(64,32), dim3(64,64), dim3(128,64)})
                configs.push_back({g,{16,16}});
        measure(count, w, configs, [&] {
            for (int y = 0; y < w; ++y)
                for (int x = 0; x < w; ++x)
                    reference[y*w+x] = fieldAt(input.data(), count, pulse, x, y, w);
        }, [&](dim3 grid, dim3 block) {
            field<<<grid,block>>>(old.get(), count, pulse, output.surface, w);
        }, [&](Error& e) {
            const size_t pitch = w * sizeof(float);
            check(cudaMemcpy2DFromArray(result.data(), pitch, output.array, 0, 0,
                                         pitch, w, cudaMemcpyDeviceToHost));
            for (int i = 0; i < w*w; ++i) e.compare(result[i], reference[i]);
        });
    }
};

int main(int argc, char** argv) try {
    if (argc > 2) throw std::runtime_error("Usage: lab6_benchmark [output.csv]");
    std::ofstream file;
    if (argc == 2) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(argv[1]);
    }
    auto& out = argc == 2 ? static_cast<std::ostream&>(file) : std::cout;
    out << std::setprecision(17)
        << "series,n,width,seed,mode,grid_x,grid_y,block_x,block_y,cpu_ms,gpu_ms,"
           "cpu_reps,gpu_reps,max_abs_error,max_scaled_error,mismatches,cpu,gpu,sm,"
           "memory_bytes,driver,cuda_driver_api,cuda_runtime,nvcc,gcc\n";
    Experiment experiment{out};
    for (int n : {1, 32, 64, 150, 257, 512, 1024, 2048, 4096}) experiment.physics(n);
    for (int w : {2, 32, 64, 127, 256, 384, 512, 768, 1024}) experiment.floorMap(w);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
