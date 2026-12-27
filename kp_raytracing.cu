#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define HD __host__ __device__
constexpr double pi = 3.14159265358979323846;
constexpr float bias = 0.0001f;
using Count = unsigned long long;

struct Vec {
    float x, y, z;
    HD Vec operator+(Vec v) const { return {x+v.x,y+v.y,z+v.z}; }
    HD Vec operator-(Vec v) const { return {x-v.x,y-v.y,z-v.z}; }
    HD Vec operator*(Vec v) const { return {x*v.x,y*v.y,z*v.z}; }
    HD Vec operator*(float s) const { return {x*s,y*s,z*s}; }
};
HD inline Vec white() { return {1,1,1}; }
HD inline float dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
HD inline Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
HD inline float len2(Vec v) { return dot(v,v); }
HD inline Vec unit(Vec v) { return v*(1.f/sqrtf(len2(v))); }
HD inline float sat(float x) { return fminf(1.f,fmaxf(0.f,x)); }
HD inline float sq(float x) { return x*x; }
HD inline Vec mix(Vec a, Vec b, float t) { return a+(b-a)*t; }

struct Triangle { Vec a, e, f, normal; };
struct Solid {
    Vec center, color;
    float radius, mirror, pass;
    int lamps, begin, end, offset;
};
struct Light { Vec p, color; };
struct Texture { int w, h; const uchar4* pixels; };
struct Scene {
    Solid body[4];
    Triangle tri[26];
    Light light[4];
    int lights, depth, samples, w, h;
    const Vec* lamps;
    Texture floor;
};
struct Camera { Vec eye, front, right, up; float focal; };
struct Ray { Vec p, d, weight; int left; };
struct Hit { float t, u, v; int obj, face; };

// Two-sided Moller-Trumbore test, including rays leaving a solid.
HD inline bool intersect(const Triangle& t, Vec p, Vec d, Hit& h) {
    Vec a = cross(d,t.f);
    float det = dot(t.e,a);
    if (fabsf(det) < 1e-9f) return false;
    Vec b = p-t.a;
    float inv = 1.f/det, u = dot(b,a)*inv;
    if (u < 0 || u > 1) return false;
    Vec c = cross(b,t.e);
    float v = dot(c,d)*inv;
    if (v < 0 || u+v > 1) return false;
    float time = dot(c,t.f)*inv;
    if (time <= bias || time >= h.t) return false;
    h.t = time; h.u = u; h.v = v;
    return true;
}

HD inline bool hitsBall(const Solid& s, Vec p, Vec d, float limit) {
    Vec v = s.center-p;
    float t = fmaxf(0.f,fminf(limit,dot(v,d)));
    return len2(v-d*t) <= sq(s.radius*1.022f+bias);
}

HD inline Hit closest(const Scene& s, Vec p, Vec d) {
    Hit h{1e30f,0,0,-1,-1};
    for (int i=0; i<4; ++i) {
        const Solid& b = s.body[i];
        if (i<3 && !hitsBall(b,p,d,h.t)) continue;
        // Small luminous spheres make the edge lights visible from either side.
        if (i<3) {
            float radius = b.radius*.018f;
            for (int j=b.offset; j<s.body[i+1].offset; ++j) {
                Vec v = s.lamps[j]-p;
                float t = dot(v,d);
                if (t<=0 || t>=h.t+radius) continue;
                float q = sq(radius)-len2(v-d*t);
                if (q<0) continue;
                float near = t-sqrtf(q);
                if (near>bias && near<h.t) h = {near,q/sq(radius),0,i,-1};
            }
        }
        for (int j=b.begin; j<b.end; ++j)
            if (intersect(s.tri[j],p,d,h)) {
                h.obj = i;
                h.face = j;
            }
    }
    return h;
}

HD inline Vec visibility(const Scene& s, Vec p, Vec d, float limit) {
    Vec vis = white();
    for (int i=0; i<4; ++i) {
        const Solid& b = s.body[i];
        if (i<3 && !hitsBall(b,p,d,limit)) continue;
        Hit h{limit-bias,0,0,-1,-1};
        for (int j=b.begin; j<b.end; ++j) {
            if (!intersect(s.tri[j],p,d,h)) continue;
            if (b.pass == 0) return {};
            vis = vis * mix(white(),b.color,.68f) * b.pass;
            break;
        }
    }
    return vis;
}

HD inline Vec texel(Texture im, int x, int y) {
    uchar4 c = im.pixels[y*im.w+x];
    return Vec{float(c.x),float(c.y),float(c.z)}*(1.f/255.f);
}
HD inline Vec sample(Texture im, float u, float v) {
    float x = sat(u)*(im.w-1), y = sat(1-v)*(im.h-1);
    int i = int(x), j = int(y);
    int a = i+1<im.w ? i+1 : i, b = j+1<im.h ? j+1 : j;
    return mix(mix(texel(im,i,j),texel(im,a,j),x-i),
               mix(texel(im,i,b),texel(im,a,b),x-i),y-j);
}

// Each rail has equally spaced light centres. Measure distance in 3D.
struct Rail { float edge, lamp; };
HD inline void rail(Rail& r, Vec p, Vec a, Vec e, int count) {
    float t = sat(dot(p-a,e)/len2(e));
    r.edge = fminf(r.edge,len2(p-a-e*t));
    if (count==0) return;
    float n = float(count);
    float j = fminf(n,fmaxf(1.f,floorf(t*(n+1)+.5f)));
    r.lamp = fminf(r.lamp,len2(p-a-e*(j/(n+1))));
}

HD inline Vec floorLight(const Scene& s, Vec p, Vec n) {
    Vec sum{};
    for (int i=0; i<3; ++i) {
        const Solid& b = s.body[i];
        float light = 0;
        for (int j=b.offset; j<s.body[i+1].offset; ++j) {
            Vec delta = s.lamps[j]-p;
            float d2 = len2(delta)+.025f;
            light += fmaxf(0.f,dot(n,delta))/(d2*sqrtf(d2));
        }
        sum = sum+b.color*(light*.042f);
    }
    return sum;
}

HD inline Vec sky(Vec d) {
    float t = sat(.5f+.5f*d.z);
    Vec base = mix({.0003f,.0006f,.0012f},{.005f,.011f,.023f},t);
    float strip = sat(1.f-8.f*fabsf(d.z-.35f));
    return base+Vec{.08f,.115f,.16f}*sq(strip);
}

// Shift blue edge lights toward cyan and amber lights toward gold.
HD inline Vec lampColor(Vec c) {
    float blue = fmaxf(0.f,c.z-fmaxf(c.x,c.y));
    return {c.x,sat(c.y+(.55f*blue+.58f*c.x*c.y)*(1-c.y)),c.z};
}

struct Surface { Vec light, reflection, transmission; };
HD inline Surface shade(const Scene& s, Hit h, Vec p, Vec n, Vec reflected,
                        Count& shadows) {
    const Solid& b = s.body[h.obj];
    const Triangle& face = s.tri[h.face];
    Vec tint = b.color, emission{}, ambient = white()*.075f;
    float kr = b.mirror, kt = b.pass;
    if (h.obj==3) {
        float u = h.face==24 ? h.v : h.u+h.v;
        float v = h.face==24 ? h.u+h.v : h.u;
        tint = tint*sample(s.floor,u,v);
        ambient = ambient+floorLight(s,p,n);
    } else {
        Rail r{1e30f,1e30f};
        rail(r,p,face.a,face.e,b.lamps);
        rail(r,p,face.a,face.f,b.lamps);
        // The side opposite vertex a is the artificial cube diagonal.
        if (h.obj!=1)
            rail(r,p,face.a+face.e,face.f-face.e,b.lamps);
        float edge = sqrtf(r.edge)/b.radius;
        float l = r.lamp/sq(b.radius);
        Vec led = lampColor(tint);
        ambient = ambient+tint*.38f;
        emission = led*(.65f/(1.f+1700.f*l));
        if (edge < .048f) {
            tint = led*(.025f+.23f*sq(edge/.048f));
            float rim = sat(1-fabsf(edge-.042f)*190);
            emission = emission*.72f+led*(.50f*rim+.07f*sat(1-edge*85));
            kr = .18f; kt = 0;
        }
    }
    Vec highlight{};
    for (int i=0; i<s.lights; ++i) {
        Vec v = s.light[i].p-p;
        float d2 = len2(v);
        if (d2 < bias*bias) continue;
        Vec d = v*(1.f/sqrtf(d2));
        float cosNL = dot(d,n);
        if (cosNL <= 0) continue;
        ++shadows;
        Vec power = s.light[i].color*visibility(s,p+n*bias,d,sqrtf(d2));
        power = power*(1.9f/(1.f+.012f*d2));
        ambient = ambient+power*cosNL;
        float spec = sq(sq(sq(sat(dot(reflected,d)))));
        float lobe = sq(sq(spec))*(h.obj==3 ? .22f : .57f);
        highlight = highlight+power*(lobe*(.05f+kr));
    }
    Vec local = tint*ambient*fmaxf(0.f,1-kr-kt)+highlight+emission;
    return {local,mix(white(),b.color,.13f)*kr,mix(white(),b.color,.23f)*kt};
}

struct Stats {
    Count rays{}, shadows{};
    HD Count total() const { return rays+shadows; }
};
struct Stack {
    Ray* data;
    size_t stride;
    HD Ray& operator[](int level) const { return data[level*stride]; }
};

// Depth first. Only the second child at each split needs a stack entry.
HD inline Vec trace(const Scene& s, Ray r, Stack stack, Stats& stats) {
    Vec color{};
    int top = 0;
    for (;;) {
        ++stats.rays;
        Hit h = closest(s,r.p,r.d);
        if (h.obj<0) {
            color = color+r.weight*sky(r.d);
        } else if (h.face<0) {
            Vec led = lampColor(s.body[h.obj].color)*5.f+white()*(.14f+1.1f*sq(h.u));
            color = color+r.weight*led;
        } else {
            Vec p = r.p+r.d*h.t;
            Vec n = s.tri[h.face].normal;
            if (dot(n,r.d)>0) n = n*(-1);
            Vec dir = unit(r.d-n*(2*dot(n,r.d)));
            Surface m = shade(s,h,p,n,dir,stats.shadows);
            color = color+r.weight*m.light;
            if (r.left>0) {
                Vec wr = r.weight*m.reflection;
                Vec wt = r.weight*m.transmission;
                if (len2(wt)>0)
                    stack[top++] = {p-n*bias,r.d,wt,r.left-1};
                if (len2(wr)>0) {
                    r = {p+n*bias,dir,wr,r.left-1};
                    continue;
                }
            }
        }
        if (!top) return color;
        r = stack[--top];
    }
}

HD inline Ray primary(const Scene& s, Camera c, int x, int y, int i, int j) {
    float u = x+(i+.5f)/s.samples-.5f*s.w;
    float v = .5f*s.h-y-(j+.5f)/s.samples;
    Vec d = unit(c.front*c.focal+c.right*u+c.up*v);
    return {c.eye,d,white(),s.depth};
}
HD inline unsigned char channel(float v) {
    v = fmaxf(0.f,v);
    float film = v*(2.51f*v+.03f)/(v*(2.43f*v+.59f)+.14f);
    return static_cast<unsigned char>(255.f*sqrtf(sat(film))+.5f);
}
HD inline uchar4 encode(Vec v, int samples) {
    v = v*(1.f/sq(float(samples)));
    return {channel(v.x),channel(v.y),channel(v.z),255};
}
HD inline uchar4 pixel(const Scene& s, Camera c, int x, int y,
                       Stack stack, Stats& stats) {
    Vec sum{};
    for (int j=0; j<s.samples; ++j)
        for (int i=0; i<s.samples; ++i)
            sum = sum+trace(s,primary(s,c,x,y,i,j),stack,stats);
    return encode(sum,s.samples);
}

template<int Limit>
__global__ void __launch_bounds__(Limit)
render(const Scene* scene, Camera camera, uchar4* output,
       Ray* scratch, unsigned lanes, Stats* count) {
    unsigned lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane>=lanes) return;
    const Scene& s = *scene;
    Stats stats{};
    for (size_t i=lane; i<size_t(s.w)*s.h; i+=lanes)
        output[i] = pixel(s,camera,i%s.w,i/s.w,{scratch+lane,lanes},stats);
    atomicAdd(&count->rays,stats.rays);
    atomicAdd(&count->shadows,stats.shadows);
}

// Consecutive lanes handle nearby samples of the same pixel.
__global__ void subsamples(const Scene* scene, Camera camera, Vec* colors,
                           Ray* stack, unsigned lanes, Stats* count,
                           size_t first, int pixels) {
    unsigned lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane>=lanes) return;
    const Scene& s = *scene;
    Stats stats{};
    int spp = s.samples*s.samples;
    for (unsigned i=lane; i<unsigned(pixels)*spp; i+=lanes) {
        size_t pix = first+i/spp;
        Ray r = primary(s,camera,pix%s.w,pix/s.w,i%s.samples,(i%spp)/s.samples);
        colors[i] = trace(s,r,{stack+lane,lanes},stats);
    }
    atomicAdd(&count->rays,stats.rays);
    atomicAdd(&count->shadows,stats.shadows);
}

__global__ void resolve(const Vec* colors, uchar4* out, int pixels, int samples) {
    int step = blockDim.x*gridDim.x;
    for (int i=blockDim.x*blockIdx.x+threadIdx.x; i<pixels; i+=step) {
        Vec sum{};
        int spp = samples*samples;
        for (int j=0; j<spp; ++j) sum = sum+colors[i*spp+j];
        out[i] = encode(sum,samples);
    }
}

constexpr char defaults[] = R"(240
out/img_%d.data
960 720 50
8.0 8.2 -1.570796327 0.6 1.5 2 1 1 0 1.570796327
0.18 -0.18 0 0 0.08 0 2 1 0 0
-1.94 -1.10 -0.30 1.0 0.39 0.014 1.37 0.66 0.28 6
0 2.12 0 0.01 0.16 1.0 1.37 0.73 0.22 8
1.94 -1.10 0.30 1.0 0.008 0.064 1.13 0.62 0.32 5
-6 -6 -1.05 -6 6 -1.05 6 6 -1.05 6 -6 -1.05 floor.data 0.87 0.94 1.0 0.31
2
-3.5 -4 8 1.0 0.93 0.85
3.5 2.5 6 0.40 0.62 1.0
10 3
)";

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
std::istream& operator>>(std::istream& in, Vec& p) {
    return in >> p.x >> p.y >> p.z;
}
struct Orbit {
    double r,z,phi,ar,az,wr,wz,wp,pr,pz;
    void read(std::istream& in) {
        in >> r >> z >> phi >> ar >> az >> wr >> wz >> wp >> pr >> pz;
    }
    Vec at(double t) const {
        double radius = r+ar*std::sin(wr*t+pr);
        return {float(radius*std::cos(phi+wp*t)),float(radius*std::sin(phi+wp*t)),
                float(z+az*std::sin(wz*t+pz))};
    }
};

std::string expand(std::string path) {
    if (path.compare(0,2,"~/")==0) {
        const char* home = std::getenv("HOME");
        require(home,"HOME is not set");
        path.replace(0,1,home);
    }
    return path;
}

using Pixels = std::vector<uchar4>;
static_assert(sizeof(uchar4)==4 && sizeof(int)==4);

void writeFrame(const std::string& path, int w, int h, const Pixels& pixels) {
    auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<const char*>(&w),4);
    out.write(reinterpret_cast<const char*>(&h),4);
    out.write(reinterpret_cast<const char*>(pixels.data()),pixels.size()*4);
    out.close();
    require(bool(out),"Cannot write frame");
}

// Built-in marble for the self-contained default scene.
float noise(float x, float y) {
    auto value = [](unsigned i, unsigned j) {
        unsigned v = i*0x9e3779b9u+j*0x85ebca6bu;
        v = (v^(v>>16))*0x7feb352du;
        v = (v^(v>>15))*0x846ca68bu;
        return float(v^(v>>16))/4294967296.f;
    };
    int i = int(floorf(x)), j = int(floorf(y));
    float a = x-i, b = y-j;
    a *= a*(3-2*a); b *= b*(3-2*b);
    return (1-b)*((1-a)*value(i,j)+a*value(i+1,j))+
             b*((1-a)*value(i,j+1)+a*value(i+1,j+1));
}
float turbulence(float x, float y) {
    float result = 0;
    for (float scale=1; scale<=128; scale*=2)
        result += (noise(x*scale,y*scale)-.5f)/scale;
    return result;
}

Pixels marble() {
    Pixels data(1024*1024);
    for (int j=0; j<1024; ++j)
        for (int i=0; i<1024; ++i) {
            float x = i/256.f, y = j/256.f;
            float f = turbulence(x,y), g = turbulence(2*x+17,2*y+8);
            float phase = 3.7f*x+1.6f*y+2.8f*f+.56f*g;
            float a = sinf(phase), b = sinf(phase+.15f+.55f*g);
            float c = sinf(1.3f*x-3.9f*y+1.6f*f+1.45f*g);
            float grain = noise(i,j);
            float veins = (12+42*sat(.46f+1.65f*g))/(1+sq(63*a))
                          + (8-7*f)/(1+sq(50*b)) + (12+10*f)/(1+sq(50*c));
            veins *= .58f+.62f*grain;
            float stone = 5+4*f+2*g+1.4f*grain+3/(1+sq(5*a));
            data[j*1024+i] = {uint8_t(stone+veins),uint8_t(stone*1.08f+veins),
                              uint8_t(stone*1.25f+veins),255};
        }
    return data;
}

struct Input {
    Scene s{};
    Orbit camera{}, target{};
    int frames{};
    float fov{};
    std::string output, texture;
    Pixels pixels;
    std::vector<Vec> lamps;
    std::array<Vec,4> floor{};
    int triangles = 0;

    void loadTexture() {
        auto& im = s.floor;
        if (texture=="floor.data" && !std::filesystem::exists(texture)) {
            im.w = im.h = 1024;
            pixels = marble();
        } else {
            std::ifstream in(expand(texture),std::ios::binary|std::ios::ate);
            auto bytes = in.tellg();
            in.seekg(0);
            in.read(reinterpret_cast<char*>(&im.w),4);
            in.read(reinterpret_cast<char*>(&im.h),4);
            require(in && im.w>0 && im.h>0 && int64_t(im.w)*im.h<=INT32_MAX &&
                    bytes==8+4LL*im.w*im.h,"Invalid texture");
            pixels.resize(size_t(im.w)*im.h);
            in.read(reinterpret_cast<char*>(pixels.data()),pixels.size()*4);
            require(bool(in),"Truncated texture");
        }
        im.pixels = pixels.data();
    }

    void triangle(Vec a, Vec b, Vec c, Vec center, bool orient=true) {
        Vec e = b-a, f = c-a, n = cross(e,f);
        require(len2(n)>0,"Degenerate triangle");
        if (orient && dot(n,a-center)<0) n = n*(-1);
        s.tri[triangles++] = {a,e,f,unit(n)};
    }

    void solid(int id, std::vector<Vec> p) {
        Solid& b = s.body[id];
        b.begin = triangles;
        b.offset = int(lamps.size());
        for (auto& v:p) v = b.center+unit(v)*b.radius;
        int n = int(p.size());
        if (id==1) {
            for (int axis : {1,2,4}) {
                int u = axis==1 ? 2 : 1, v = axis==4 ? 2 : 4;
                for (int i : {0,axis}) {
                    triangle(p[i],p[i^u],p[i^v],b.center);
                    triangle(p[i^u^v],p[i^u],p[i^v],b.center);
                }
            }
        }
        auto edge = [id](int i, int j) {
            if (id==0) return true;
            if (id==2) return i/2!=j/2;
            int bits = i^j;
            return (bits&(bits-1))==0;
        };
        for (int i=0; i<n; ++i)
            for (int j=i+1; j<n; ++j) {
                if (!edge(i,j)) continue;
                for (int m=0; m<b.lamps; ++m)
                    lamps.push_back(mix(p[i],p[j],(m+1.f)/(b.lamps+1.f)));
                if (id!=1)
                    for (int k=j+1; k<n; ++k)
                        if (edge(i,k) && edge(j,k))
                            triangle(p[i],p[j],p[k],b.center);
            }
        b.end = triangles;
    }

    void geometry() {
        float a = sqrtf(8.f)/3, h = -1.f/3, y = sqrtf(2.f/3);
        solid(0,{{a,0,h},{-a/2,y,h},{-a/2,-y,h},{0,0,1}});
        std::vector<Vec> cube;
        for (int i=0; i<8; ++i)
            cube.push_back({i&1?1.f:-1.f,i&2?1.f:-1.f,i&4?1.f:-1.f});
        solid(1,cube);
        solid(2,{{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}});
        s.body[3].offset = int(lamps.size());
        s.lamps = lamps.data();
        s.body[3].begin = triangles;
        triangle(floor[0],floor[1],floor[2],{},false);
        triangle(floor[0],floor[2],floor[3],{},false);
        s.body[3].end = triangles;
    }

    void read(std::istream& in) {
        in >> frames >> output >> s.w >> s.h >> fov;
        require(in && frames>0 && s.w>0 && s.h>0 && fov>0 && fov<180 &&
                output.find("%d")!=std::string::npos,"Invalid frame settings");
        output = expand(output);
        camera.read(in);
        target.read(in);
        long long count = 0;
        for (int i=0; i<3; ++i) {
            auto& b = s.body[i];
            in >> b.center >> b.color >> b.radius >> b.mirror >> b.pass >> b.lamps;
            count += (i==0 ? 6LL : 12LL)*b.lamps;
            require(in && b.radius>0 && b.lamps>=0 && count<=INT32_MAX &&
                    b.mirror>=0 && b.mirror<=1 && b.pass>=0 && b.pass<=1,
                    "Invalid solid");
        }
        for (auto& p:floor) in >> p;
        in >> texture >> s.body[3].color >> s.body[3].mirror >> s.lights;
        require(in && s.lights>=0 && s.lights<=4 &&
                s.body[3].mirror>=0 && s.body[3].mirror<=1,"Invalid floor or lights");
        for (int i=0; i<s.lights; ++i) in >> s.light[i].p >> s.light[i].color;
        in >> s.depth >> s.samples;
        require(in && s.depth>=0 && s.samples>0,"Invalid depth or SSAA");
        geometry();
        loadTexture();
    }

    Camera view(int index) const {
        double t = 2*pi*index/frames;
        Vec eye = camera.at(t), dir = target.at(t)-eye;
        require(len2(dir)>0,"Camera and target coincide");
        Vec front = unit(dir);
        Vec axis = fabsf(front.z)>.99999f ? Vec{0,1,0} : Vec{0,0,1};
        Vec right = unit(cross(front,axis));
        float focal = float(s.w/(2*std::tan(fov*pi/360)));
        return {eye,front,right,cross(right,front),focal};
    }
};

struct Result { double ms; Stats stats; };

class Cpu {
    const Scene& scene;
    std::vector<Ray> stack;
public:
    explicit Cpu(const Scene& s):scene(s),stack(s.depth) {}
    Result frame(Camera c, Pixels& out) {
        Stats stats{};
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        for (int y=0; y<scene.h; ++y)
            for (int x=0; x<scene.w; ++x)
                out[size_t(y)*scene.w+x] =
                    pixel(scene,c,x,y,{stack.data(),1},stats);
        double ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        return {ms,stats};
    }
};

void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T>
class Buffer {
    T* data = nullptr;
public:
    explicit Buffer(size_t size, const T* init=nullptr) {
        require(size<=SIZE_MAX/sizeof(T),"Buffer too large");
        if (!size) return;
        check(cudaMalloc(&data,size*sizeof(T)));
        if (init) {
            auto err = cudaMemcpy(data,init,size*sizeof(T),cudaMemcpyHostToDevice);
            if (err!=cudaSuccess) {
                cudaFree(data);
                check(err);
            }
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data) cudaFree(data); }
    T* get() const { return data; }
};

struct Event {
    cudaEvent_t id{};
    Event() { check(cudaEventCreate(&id)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(id); }
};

class Gpu {
    Buffer<uchar4> texture, image;
    Buffer<Vec> lights;
    Buffer<Scene> scene{1};
    Buffer<Stats> counters{1};
    Event start,stop;
    unsigned lanes;
    Buffer<Ray> scratch;
    int samples;
    size_t chunk;
    Buffer<Vec> colors;

    static size_t tile(const Scene& s, bool compare) {
        if (s.samples==1 && !compare) return 0;
        size_t spp = size_t(s.samples)*s.samples;
        return std::min(size_t(s.w)*s.h,(size_t(8)<<20)/spp);
    }
    static unsigned capacity(const Scene& s) {
        constexpr size_t budget = 192u<<20;
        size_t bytes = sizeof(Ray)*size_t(std::max(1,s.depth));
        return unsigned(std::min({size_t(s.w)*s.h,size_t(1048576),
                                  std::max(size_t(1),budget/bytes)}));
    }
public:
    explicit Gpu(Scene s, bool compare=false):
        texture(size_t(s.floor.w)*s.floor.h,s.floor.pixels),
        image(size_t(s.w)*s.h),lights(s.body[3].offset,s.lamps),
        lanes(capacity(s)),scratch(size_t(lanes)*std::max(1,s.depth)),
        samples(s.samples),chunk(tile(s,compare)),colors(chunk*samples*samples) {
        s.lamps = lights.get();
        s.floor.pixels = texture.get();
        check(cudaMemcpy(scene.get(),&s,sizeof(s),cudaMemcpyHostToDevice));
    }

    Result frame(Camera c, Pixels& out, int blocks=0, int threads=128,
                 bool split=true) {
        if (!blocks) blocks = (lanes+threads-1)/threads;
        unsigned active = std::min(lanes,unsigned(blocks*threads));
        check(cudaMemset(counters.get(),0,sizeof(Stats)));
        check(cudaEventRecord(start.id));
        if (split && chunk && threads<=512) {
            for (size_t first=0; first<out.size(); first+=chunk) {
                int n = int(std::min(chunk,out.size()-first));
                subsamples<<<blocks,threads>>>(scene.get(),c,colors.get(),
                    scratch.get(),active,counters.get(),first,n);
                check(cudaGetLastError());
                resolve<<<blocks,threads>>>(colors.get(),image.get()+first,n,samples);
                check(cudaGetLastError());
            }
        } else if (threads<=512)
            render<512><<<blocks,threads>>>(scene.get(),c,image.get(),
                                           scratch.get(),active,counters.get());
        else
            render<1024><<<blocks,threads>>>(scene.get(),c,image.get(),
                                            scratch.get(),active,counters.get());
        check(cudaEventRecord(stop.id));
        check(cudaGetLastError());
        check(cudaEventSynchronize(stop.id));
        float ms = 0;
        check(cudaEventElapsedTime(&ms,start.id,stop.id));
        Stats stats{};
        check(cudaMemcpy(&stats,counters.get(),sizeof(stats),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(out.data(),image.get(),out.size()*4,cudaMemcpyDeviceToHost));
        return {ms,stats};
    }
};

template<class Renderer>
void run(const Input& input) {
    Pixels pixels(size_t(input.s.w)*input.s.h);
    Renderer renderer(input.s);
    for (int i=0; i<input.frames; ++i) {
        auto result = renderer.frame(input.view(i),pixels);
        auto path = input.output;
        path.replace(path.find("%d"),2,std::to_string(i));
        writeFrame(path,input.s.w,input.s.h,pixels);
        std::cout << i << '\t' << std::setprecision(9) << result.ms << '\t'
                  << result.stats.total() << '\n' << std::flush;
    }
}

#ifndef KP_NO_MAIN
int main(int argc, char** argv) try {
    std::string mode = argc==1 ? "--gpu" : argv[1];
    require(argc<=2,"Expected --cpu, --gpu or --default");
    if (mode=="--default") {
        std::cout << defaults;
        return 0;
    }
    require(mode=="--cpu" || mode=="--gpu","Unknown mode");
    Input input;
    input.read(std::cin);
    if (mode=="--cpu") run<Cpu>(input);
    else run<Gpu>(input);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
