#include <GL/glew.h>
#include <GL/freeglut.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

constexpr int count = 150, side = 512;
constexpr float a = 15, k = 50, gravity = 20, shiftZ = 0.75f;
constexpr float dt = 0.01f, damping = 0.99f, epsilon = 0.001f;
constexpr float pi = 3.14159265f, speed = 10;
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

__global__ void publish(const Body* b, Source pulse, Source* vbo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) vbo[i] = {b[i].p, 1};
    if (i == count) vbo[i] = pulse;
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

struct Camera {
    Vec p;
    float yaw, pitch;
    Camera(Vec eye = {23, -49, 39}, float height = 11)
        : p(eye), yaw(atan2f(-p.y, -p.x)),
          pitch(atan2f(height - p.z, hypotf(p.x, p.y))) {}

    static Camera floorView() { return Camera({17, -37, 24}, 2); }

    Vec look() const {
        return {cosf(yaw) * cosf(pitch), sinf(yaw) * cosf(pitch),
                sinf(pitch)};
    }
};

struct World {
    Camera camera;
    Source pulse{};
    Vec velocity{};
    decltype(allocate(count)) bodies = allocate(count), next = allocate(count);

    void reset() {
        camera = Camera{};
        pulse = {};
        velocity = {};
        const auto start = initial(count);
        check(cudaMemcpy(bodies.get(), start.data(), count * sizeof(Body),
                         cudaMemcpyHostToDevice));
    }

    void launch() {
        velocity = camera.look() * speed;
        pulse = {camera.p + velocity, 50};
    }

    void step() {
        const Source player{camera.p, 30};
        integrate<<<5, 32>>>(bodies.get(), next.get(), count, player, pulse);
        check(cudaGetLastError());
        bodies.swap(next);
        pulse.p = pulse.p + velocity * dt;
    }
};

GLuint program(const char* vertex, const char* fragment) {
    GLuint id = glCreateProgram();
    const auto attach = [id](GLenum type, const char* code) {
        const char* src[] = {"#version 330 compatibility\n", code};
        GLuint shader = glCreateShader(type);
        glShaderSource(shader, 2, src, nullptr);
        glCompileShader(shader);
        glAttachShader(id, shader);
        glDeleteShader(shader);
        GLint ok;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024]{};
            glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
            glDeleteProgram(id);
            throw std::runtime_error(log);
        }
    };
    attach(GL_VERTEX_SHADER, vertex);
    attach(GL_FRAGMENT_SHADER, fragment);
    glLinkProgram(id);
    GLint ok;
    glGetProgramiv(id, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024]{};
        glGetProgramInfoLog(id, sizeof(log), nullptr, log);
        glDeleteProgram(id);
        throw std::runtime_error(log);
    }
    return id;
}

const char* floorVS = R"(
out vec2 uv;
void main() {
    uv = gl_MultiTexCoord0.xy;
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
})";

const char* floorFS = R"(
in vec2 uv;
uniform sampler2D field;
out vec4 color;
void main() {
    float e = texture(field, uv).r;
    float t = 1. - exp(-e / 125.);
    vec3 c = mix(vec3(.033,.023,.13), vec3(.33,.16,.68), smoothstep(0.,.48,t));
    c = mix(c, vec3(.99,.31,.39), smoothstep(.36,.78,t));
    c = mix(c, vec3(1.,.94,.76), smoothstep(.70,1.,t));
    // Keep the contours thin, even at grazing angles.
    float level = t * 10.;
    float width = max(fwidth(level), .001);
    float dist = abs(level - clamp(floor(level + .5), 1., 9.));
    float line = 1. - smoothstep(0., width, dist);
    c += .11 * line * (1. - smoothstep(.25,.55,width));
    color = vec4(c,1);
})";

// One strip of 18 latitude bands, 32 sectors. Adjacent ends coincide.
const char* sphereVS = R"(
layout(location=1) in vec4 body;
out vec2 uv;
out vec3 normal, position;
flat out float charge;
void main() {
    int i = gl_VertexID;
    uv = vec2(float((i%66)/2)/32., float(i/66 + i%2)/18.);
    float u = 6.2831853 * uv.x, v = 3.14159265 * (uv.y - .5);
    normal = vec3(cos(u)*cos(v),sin(u)*cos(v),sin(v));
    uv.x += fract(float(gl_InstanceID) * .618034);
    charge = body.w;
    position = body.xyz + (charge > 1. ? .82 : .54) * normal;
    gl_Position = gl_ModelViewProjectionMatrix * vec4(position,1);
})";

const char* sphereFS = R"(
in vec2 uv;
in vec3 normal, position;
flat in float charge;
uniform sampler2D marble;
uniform vec3 eye;
out vec4 color;
void main() {
    vec3 n = normalize(normal), v = normalize(eye - position);
    vec3 l = normalize(vec3(-.45,-.58,1));
    float h = max(dot(n,normalize(l+v)),0.);
    float rim = pow(max(1.-abs(dot(n,v)),0.),3.);
    float stone = min(texture(marble, uv).r, 1.);
    vec3 base = mix(vec3(.01,.27,.38), vec3(.08,.99,.84), stone);
    base = mix(base, vec3(.86,1.,.96), smoothstep(.72,1.,stone));
    if (charge > 1.) base = mix(vec3(1.,.19,.02), vec3(1.,.95,.32), stone);
    vec3 c = base * (.40 + .67*max(dot(l,n),0.));
    c += vec3(.31,.10,.39) * max(-n.z,0.) + vec3(.48,.83,1.) * rim;
    c += .23*pow(h,12.) + .85*pow(h,96.);
    color = vec4(c,1);
})";

void makeTexture(GLuint id, int w, int h, const float* pixels) {
    glBindTexture(GL_TEXTURE_2D, id);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, w, h, 0, GL_RED, GL_FLOAT, pixels);
    if (pixels) glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                    pixels ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S,
                    pixels ? GL_REPEAT : GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void makeMarble(GLuint id) {
    constexpr int width = 512, height = 256;
    std::vector<float> tex(width * height);
    // Sample a 3D pattern on the sphere to match the seam and the poles.
    for (int j = 0; j < height; ++j) {
        const float v = pi * ((j + .5f) / height - .5f);
        for (int i = 0; i < width; ++i) {
            const float u = 2 * pi * (i + .5f) / width;
            const float x = cosf(u)*cosf(v), y = sinf(u)*cosf(v), z = sinf(v);
            const float warp = sinf(4*x + 3*y) + .4f*sinf(9*y - 5*z + 2*x);
            const float phase = 7*z + 4*x + 2*warp + .22f*sinf(18*x + 11*y);
            const float vein = fabsf(sinf(phase));
            tex[j*width + i] = .48f + .27f*cosf(phase) + .52f*expf(-12*vein);
        }
    }
    makeTexture(id, width, height, tex.data());
}

struct Mapping {
    cudaGraphicsResource** pair;
    cudaSurfaceObject_t surface{};

    explicit Mapping(cudaGraphicsResource** resources) : pair(resources) {
        check(cudaGraphicsMapResources(2, pair));
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    void finish() {
        check(cudaDeviceSynchronize());
        check(cudaDestroySurfaceObject(surface));
        surface = 0;
        check(cudaGraphicsUnmapResources(2, std::exchange(pair, nullptr)));
    }
    ~Mapping() {
        if (surface) cudaDestroySurfaceObject(surface);
        if (pair) cudaGraphicsUnmapResources(2, pair);
    }
};

struct Scene {
    World world;
    GLuint vbo{}, map{}, marble{}, floorProgram{}, spheres{};
    cudaGraphicsResource* resources[2]{};

    void setup() {
        world.reset();
        floorProgram = program(floorVS, floorFS);
        spheres = program(sphereVS, sphereFS);
        glGenTextures(1, &marble);
        makeMarble(marble);
        glGenTextures(1, &map);
        makeTexture(map, side, side, nullptr);
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, (count + 1) * sizeof(Source),
                     nullptr, GL_DYNAMIC_DRAW);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Source), nullptr);
        glVertexAttribDivisor(1, 1);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        check(cudaGraphicsGLRegisterBuffer(&resources[0], vbo,
                                            cudaGraphicsRegisterFlagsWriteDiscard));
        check(cudaGraphicsGLRegisterImage(&resources[1], map, GL_TEXTURE_2D,
                                           cudaGraphicsRegisterFlagsSurfaceLoadStore));
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_MULTISAMPLE);
        glClearColor(.012f, .027f, .067f, 1);
    }

    ~Scene() {
        for (auto* r : resources)
            if (r) cudaGraphicsUnregisterResource(r);
        glDeleteBuffers(1, &vbo);
        glDeleteTextures(1, &marble);
        glDeleteTextures(1, &map);
        glDeleteProgram(floorProgram);
        glDeleteProgram(spheres);
    }

    void update() {
        Mapping mapped(resources);
        void* ptr;
        size_t bytes;
        check(cudaGraphicsResourceGetMappedPointer(&ptr, &bytes, resources[0]));
        if (bytes < (count + 1) * sizeof(Source))
            throw std::runtime_error("VBO too small");
        cudaResourceDesc desc{};
        desc.resType = cudaResourceTypeArray;
        check(cudaGraphicsSubResourceGetMappedArray(
            &desc.res.array.array, resources[1], 0, 0));
        check(cudaCreateSurfaceObject(&mapped.surface, &desc));
        publish<<<2, 128>>>(world.bodies.get(), world.pulse,
                            static_cast<Source*>(ptr));
        check(cudaGetLastError());
        field<<<dim3(32,32), dim3(16,16)>>>(world.bodies.get(), count,
                                            world.pulse, mapped.surface, side);
        check(cudaGetLastError());
        mapped.finish();
    }

    void draw() {
        update();
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glLoadIdentity();
        const Vec p = world.camera.p, c = p + world.camera.look();
        gluLookAt(p.x,p.y,p.z, c.x,c.y,c.z, 0,0,1);
        glUseProgram(floorProgram);
        glBindTexture(GL_TEXTURE_2D, map);
        glBegin(GL_QUADS);
        glTexCoord2f(0,0); glVertex3f(-a,-a,0);
        glTexCoord2f(1,0); glVertex3f( a,-a,0);
        glTexCoord2f(1,1); glVertex3f( a, a,0);
        glTexCoord2f(0,1); glVertex3f(-a, a,0);
        glEnd();
        glUseProgram(spheres);
        glUniform3f(glGetUniformLocation(spheres,"eye"), p.x,p.y,p.z);
        glBindTexture(GL_TEXTURE_2D, marble);
        glEnableVertexAttribArray(1);
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 66 * 18,
                              count + (world.pulse.q > 0));
        glDisableVertexAttribArray(1);
        glBindTexture(GL_TEXTURE_2D, 0);
        glUseProgram(0);
        glColor3f(.32f,.63f,.86f);
        glBegin(GL_LINES);
        for (float x : {-a, a})
            for (float y : {-a, a}) {
                glVertex3f(x,y,0); glVertex3f(x,y,2*a);
                for (float z : {0.f, 2*a}) {
                    glVertex3f(x,y,z); glVertex3f(-y,x,z);
                }
            }
        glEnd();
        if (glGetError() != GL_NO_ERROR) throw std::runtime_error("GL draw");
    }
};

std::unique_ptr<Scene> scene;
std::array<bool, 256> keys{};
bool down{}, dragging{}, paused{}, quit{}, resetRequested{};
int mouseX, mouseY;

void resize(int width, int height) {
    glViewport(0, 0, width, height);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    const double ratio = double(std::max(width,1)) / std::max(height,1);
    gluPerspective(54, ratio, 0.05, 2000);
    glMatrixMode(GL_MODELVIEW);
}

void mouse(int button, int state, int x, int y) {
    if (button == GLUT_LEFT_BUTTON && state == GLUT_DOWN)
        scene->world.launch();
    if (button == GLUT_RIGHT_BUTTON) {
        dragging = state == GLUT_DOWN;
        mouseX = x;
        mouseY = y;
    }
}

void motion(int x, int y) {
    if (!dragging) return;
    auto& camera = scene->world.camera;
    camera.yaw -= (x - mouseX) * .005f;
    camera.pitch = std::clamp(camera.pitch - (y - mouseY) * .005f,
                              -1.56f, 1.56f);
    mouseX = x;
    mouseY = y;
}

void moveCamera(float seconds) {
    auto& camera = scene->world.camera;
    const Vec right{sinf(camera.yaw), -cosf(camera.yaw), 0};
    Vec d = camera.look() * (keys['w'] - keys['s'])
          + right * (keys['d'] - keys['a']);
    d.z += (keys[' '] || keys['e']) - (down || keys['q']);
    camera.p = camera.p + d * (12 * seconds / std::max(1.f, sqrtf(d.norm2())));
}

void openWindow(int argc, char** argv) {
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH | GLUT_MULTISAMPLE);
    glutInitWindowSize(1280, 800);
    glutSetOption(GLUT_ACTION_ON_WINDOW_CLOSE, GLUT_ACTION_CONTINUE_EXECUTION);
    glutCreateWindow("CUDA | N-body");
    if (glewInit() != GLEW_OK || !GLEW_VERSION_3_3)
        throw std::runtime_error("OpenGL 3.3 compatibility required");
    unsigned int n = 0;
    int device;
    check(cudaGLGetDevices(&n, &device, 1, cudaGLDeviceListCurrentFrame));
    if (!n) throw std::runtime_error("No CUDA device for OpenGL");
    check(cudaSetDevice(device));
    scene = std::make_unique<Scene>();
    scene->setup();
    glutDisplayFunc([] {});
    glutReshapeFunc(resize);
    glutCloseFunc([] { scene.reset(); quit = true; });
    glutIgnoreKeyRepeat(1);
    glutKeyboardFunc([](unsigned char key, int, int) {
        const int letter = std::tolower(key);
        keys[letter] = true;
        if (key == 27) quit = true;
        if (key == '1') scene->world.camera = Camera{};
        if (key == '2') scene->world.camera = Camera::floorView();
        if (letter == 'p') paused = !paused;
        if (letter == 'r') resetRequested = true;
    });
    glutKeyboardUpFunc([](unsigned char key, int, int) {
        keys[std::tolower(key)] = false;
    });
    glutSpecialFunc([](int key, int, int) {
        if (key == GLUT_KEY_SHIFT_L || key == GLUT_KEY_SHIFT_R) down = true;
    });
    glutSpecialUpFunc([](int key, int, int) {
        if (key == GLUT_KEY_SHIFT_L || key == GLUT_KEY_SHIFT_R) down = false;
    });
    glutMouseFunc(mouse);
    glutMotionFunc(motion);
}

void closeWindow() {
    scene.reset();
    if (glutGetWindow()) glutDestroyWindow(glutGetWindow());
}

#ifndef LAB6_NO_MAIN
int main(int argc, char** argv) {
    try {
        openWindow(argc, argv);
        using Clock = std::chrono::steady_clock;
        auto last = Clock::now(), title = last;
        float rest = 0;
        int frames = 0;
        while (!quit) {
            glutMainLoopEvent();
            if (quit) break;
            auto now = Clock::now();
            const float elapsed = std::chrono::duration<float>(now-last).count();
            last = now;
            if (resetRequested) {
                scene->world.reset();
                rest = 0;
                resetRequested = paused = down = false;
            }
            moveCamera(std::min(elapsed, .1f));
            if (!paused) rest += std::min(elapsed, .1f);
            while (rest >= dt) {
                scene->world.step();
                rest -= dt;
            }
            scene->draw();
            glutSwapBuffers();
            ++frames;
            const float span = std::chrono::duration<float>(now-title).count();
            if (span >= .5f) {
                std::string text = "CUDA | N-body   " + std::to_string(int(frames/span));
                text += " FPS   |   1/2: views  WASD  Space/Shift";
                text += "  RMB: look  LMB: fire";
                text += paused ? "   |   PAUSED" : "   |   P: pause  R: reset";
                glutSetWindowTitle(text.c_str());
                title = now;
                frames = 0;
            }
        }
        closeWindow();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        closeWindow();
        return 1;
    }
}
#endif
