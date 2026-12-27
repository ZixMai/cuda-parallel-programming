// Standalone environment check for lab 6. Run in a graphical desktop session.
#include <GL/glew.h>
#include <GL/freeglut.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr int side = 16;
constexpr int vertexCount = 4;

__global__ void writeFrame(float4* vertices, cudaSurfaceObject_t texture, int frame) {
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    if (y == 0 && x < vertexCount) {
        const int right = x % 2;
        const int top = x / 2;
        // Reverse the texture coordinates on the second draw to test VBO updates.
        vertices[x] = make_float4(2 * right - 1, 2 * top - 1, right ^ frame, top);
    }
    const uchar4 pixel = make_uchar4(16 * x, 16 * y, frame ? 200 : 50, 255);
    surf2Dwrite(pixel, texture, x * sizeof(pixel), y);
}

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
}

void checkGL(const char* operation) {
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR)
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 reinterpret_cast<const char*>(gluErrorString(error)));
}

void selectGlDevice() {
    int device = -1;
    unsigned count = 0;
    checkCuda(cudaGLGetDevices(&count, &device, 1, cudaGLDeviceListAll), "cudaGLGetDevices");
    if (count != 1) throw std::runtime_error("Expected one GPU for the OpenGL context");
    checkCuda(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp properties{};
    int runtime = 0;
    int driver = 0;
    checkCuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    checkCuda(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    checkCuda(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    char pci[32]{};
    checkCuda(cudaDeviceGetPCIBusId(pci, sizeof(pci), device), "cudaDeviceGetPCIBusId");
    std::cout << "OpenGL " << glGetString(GL_VERSION) << " / " << glGetString(GL_RENDERER)
              << "\nCUDA " << device << " / " << properties.name << " / PCI " << pci
              << " / sm_" << properties.major << properties.minor
              << "\nCUDA runtime " << runtime << " / driver API " << driver << '\n';
}

class SharedFrame {
public:
    SharedFrame() = default;
    SharedFrame(const SharedFrame&) = delete;
    SharedFrame& operator=(const SharedFrame&) = delete;

    void initialize() {
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, vertexCount * sizeof(float4), nullptr, GL_DYNAMIC_DRAW);
        glEnableClientState(GL_VERTEX_ARRAY);
        glEnableClientState(GL_TEXTURE_COORD_ARRAY);
        glVertexPointer(2, GL_FLOAT, sizeof(float4), nullptr);
        glTexCoordPointer(2, GL_FLOAT, sizeof(float4), reinterpret_cast<void*>(2 * sizeof(float)));

        glGenTextures(1, &texture);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, side, side, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glEnable(GL_TEXTURE_2D);
        glDisable(GL_DITHER);
        checkGL("VBO and texture setup");

        checkCuda(cudaGraphicsGLRegisterBuffer(&resources[0], vbo, cudaGraphicsRegisterFlagsWriteDiscard),
                  "cudaGraphicsGLRegisterBuffer");
        checkCuda(cudaGraphicsGLRegisterImage(&resources[1], texture, GL_TEXTURE_2D,
                                              cudaGraphicsRegisterFlagsSurfaceLoadStore),
                  "cudaGraphicsGLRegisterImage");
    }

    void update(int frame) {
        checkCuda(cudaGraphicsMapResources(2, resources), "cudaGraphicsMapResources");
        mapped = true;
        void* vertices = nullptr;
        std::size_t bytes = 0;
        checkCuda(cudaGraphicsResourceGetMappedPointer(&vertices, &bytes, resources[0]),
                  "cudaGraphicsResourceGetMappedPointer");
        if (bytes < vertexCount * sizeof(float4)) throw std::runtime_error("VBO too small");

        cudaResourceDesc desc{};
        desc.resType = cudaResourceTypeArray;
        checkCuda(cudaGraphicsSubResourceGetMappedArray(&desc.res.array.array, resources[1], 0, 0),
                  "cudaGraphicsSubResourceGetMappedArray");
        checkCuda(cudaCreateSurfaceObject(&surface, &desc), "cudaCreateSurfaceObject");
        writeFrame<<<1, dim3(side, side)>>>(static_cast<float4*>(vertices), surface, frame);
        checkCuda(cudaGetLastError(), "writeFrame");
        checkCuda(cudaDeviceSynchronize(), "writeFrame execution");
        checkCuda(cudaDestroySurfaceObject(surface), "cudaDestroySurfaceObject");
        surface = 0;
        checkCuda(cudaGraphicsUnmapResources(2, resources), "cudaGraphicsUnmapResources");
        mapped = false;
    }

    ~SharedFrame() {
        if (surface) cudaDestroySurfaceObject(surface);
        if (mapped) cudaGraphicsUnmapResources(2, resources);
        for (auto resource : resources)
            if (resource) cudaGraphicsUnregisterResource(resource);
        glDeleteTextures(1, &texture);
        glDeleteBuffers(1, &vbo);
    }

private:
    GLuint vbo = 0, texture = 0;
    cudaGraphicsResource_t resources[2]{};
    cudaSurfaceObject_t surface = 0;
    bool mapped = false;
};

void drawAndVerify(int frame) {
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, vertexCount);
    // Read back only the finished image, never the resources passed between CUDA and GL.
    std::array<uchar4, side * side> pixels{};
    glReadPixels(0, 0, side, side, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    checkGL("OpenGL draw and readback");
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const auto pixel = pixels[y * side + x];
            const int expectedX = frame == 0 ? x : side - 1 - x;
            if (pixel.x != 16 * expectedX || pixel.y != 16 * y ||
                pixel.z != 50 + 150 * frame || pixel.w != 255)
                throw std::runtime_error("Pixel mismatch at " + std::to_string(x) + "," +
                                         std::to_string(y) + " in frame " + std::to_string(frame));
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_ALPHA);
    glutInitWindowSize(side, side);
    const int window = glutCreateWindow("CUDA / OpenGL interop check");
    glutHideWindow();
    try {
        const GLenum status = glewInit();
        if (status != GLEW_OK)
            throw std::runtime_error(reinterpret_cast<const char*>(glewGetErrorString(status)));
        selectGlDevice();
        glViewport(0, 0, side, side);
        glReadBuffer(GL_BACK);
        SharedFrame shared;
        shared.initialize();
        for (int frame = 0; frame < 2; ++frame) {
            shared.update(frame);
            drawAndVerify(frame);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        glutDestroyWindow(window);
        return 1;
    }
    glutDestroyWindow(window);
    std::cout << "PASS: VBO + RGBA8 texture, 2 frames, " << 2 * side * side << " pixels verified\n";
}
