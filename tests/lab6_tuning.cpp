// CPU parameter study. Stop at the first uncorrected boundary crossing.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

struct Vec {
    float x,y,z;
    Vec operator+(Vec r) const { return {x+r.x, y+r.y, z+r.z}; }
    Vec operator-(Vec r) const { return {x-r.x, y-r.y, z-r.z}; }
    Vec operator*(float s) const { return {x*s,y*s,z*s}; }
    float norm2() const { return x*x + y*y + z*z; }
};
struct Body { Vec p,v; };
struct Params {
    int n = 150;
    float a=15, dt=.01f, w=.99f, eps=.001f, k=50, g=20;
    float q=1, qc=30, qb=50, speed=10, shift=.75f;
};

float fieldPeak(const std::vector<Body>& b, Params p) {
    float peak=0;
    for (int y=0; y<128; ++y)
        for (int x=0; x<128; ++x) {
            Vec r{p.a*(2*x/127.f-1),p.a*(2*y/127.f-1),p.shift};
            float e=0;
            for (auto body : b) e+=p.q/((body.p-r).norm2()+p.eps);
            peak=std::max(peak,p.k*e);
        }
    return peak;
}

void run(Params p) {
    std::mt19937 rng(0x2060);
    std::uniform_real_distribution<float> random(-p.a,p.a);
    std::vector<Body> b(p.n), next(p.n);
    for (auto& body : b) body = {{random(rng),random(rng),p.a+random(rng)},{}};
    const auto wall = [&](float d) { return p.q*d/(d*d*std::abs(d)+p.eps); };
    const auto interaction = [&](Vec r, float charge) {
        float d=r.norm2();
        return r*(charge/(d*std::sqrt(d)+p.eps));
    };
    float maxSpeed=0, meanZ=0, peak=0, nearest=0;
    for (int step=0; step<=std::lround(24/p.dt); ++step) {
        const float t=step*p.dt;
        Vec camera{17,-37,24}, charge{(t-14)*p.speed,0,1.7f};
        if (t>=17) camera={0,std::min(0.f,(t-19)*10),2};
        float vmax=0, z=0, dist=100;
        for (int i=0; i<p.n; ++i) {
            const Vec r=b[i].p;
            Vec f{wall(r.x-p.a)+wall(r.x+p.a),wall(r.y-p.a)+wall(r.y+p.a),
                  wall(r.z-2*p.a)+wall(r.z)};
            for (const auto& other : b) f=f+interaction(r-other.p,p.q);
            f=f+interaction(r-camera,p.qc)+interaction(r-charge,t>=12 ? p.qb : 0);
            Vec v=b[i].v*p.w+f*(p.k*p.q*p.dt);
            v.z-=p.g*p.dt;
            Vec pos=r+v*p.dt;
            if (!(std::abs(pos.x)<p.a && std::abs(pos.y)<p.a && pos.z>0 && pos.z<2*p.a)) {
                std::cout << "crossing," << t+p.dt << ",,,,\n";
                return;
            }
            next[i]={pos,v};
            z+=pos.z;
            vmax=std::max(vmax,std::sqrt(v.norm2()));
            dist=std::min(dist,std::sqrt((pos-camera).norm2()));
        }
        b.swap(next);
        if (step+1==std::lround(12/p.dt)) {
            maxSpeed=vmax;
            meanZ=z/p.n;
            peak=fieldPeak(b,p);
        }
        if (step+1==std::lround(23/p.dt)) nearest=dist;
    }
    std::cout << "ok,," << maxSpeed << ',' << meanZ << ',' << peak << ',' << nearest << '\n';
}

int main() {
    std::cout << "n,a,dt,w,epsilon,K,g,q,qc,qb,speed,shift,status,crossing_s,"
                 "vmax12,mean_z12,peak12,nearest23\n";
    auto sample=[](Params p) {
        std::cout << p.n;
        for (auto v : {p.a,p.dt,p.w,p.eps,p.k,p.g,p.q,p.qc,p.qb,p.speed,p.shift})
            std::cout << ',' << v;
        std::cout << ',';
        run(p);
    };
    for (float eps : {.001f,.01f,.025f,.05f,.1f,.2f})
        for (float dt : {.01f,.005f,.0025f}) sample({150,15,dt,1-dt,eps});
    for (float factor : {.8f,1.2f}) {
        sample({int(150*factor)});
        for (auto key : {&Params::a,&Params::k,&Params::g,&Params::q,&Params::qc,
                         &Params::qb,&Params::speed,&Params::shift}) {
            Params p;
            p.*key *= factor;
            sample(p);
        }
    }
}
