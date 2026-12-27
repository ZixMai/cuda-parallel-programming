#define KP_NO_MAIN
#include "../kp_raytracing.cu"
#include <sstream>

int main(int argc, char** argv) try {
    std::istringstream cfg(defaults);
    Input in;
    in.read(cfg);
    const Scene& scene=in.s;
    require(in.triangles==26 && in.lamps.size()==192,"Wrong topology");
    if (argc==2) writeFrame(argv[1],1024,1024,marble());
    constexpr int triangles[]={4,12,8}, edges[]={6,12,12};
    for (int j=0; j<3; ++j) {
        const auto& b=scene.body[j];
        require(b.end-b.begin==triangles[j],"Wrong triangle count");
        require(scene.body[j+1].offset-b.offset==edges[j]*b.lamps,"Wrong light count");
        for (int idx=b.begin; idx<b.end; ++idx) {
            const auto& t=scene.tri[idx];
            for (auto v:{t.a,t.a+t.e,t.a+t.f})
                require(fabsf(len2(v-b.center)-sq(b.radius))<1e-5f,"Radius");
            require(dot(t.a-b.center,t.normal)>0,"Normal points inside");
        }
        for (int k=b.offset; k<scene.body[j+1].offset; ++k) {
            Vec p=scene.lamps[k];
            for (int l=b.offset;l<k;++l)
                require(len2(p-scene.lamps[l])>1e-10f,"Duplicate lamps");
            if (j==1) {
                Vec v=p-b.center;
                int fixed=0;
                for (auto c:{v.x,v.y,v.z})
                    fixed+=fabsf(fabsf(c)-b.radius/sqrtf(3))<1e-5f;
                require(fixed==2,"A light was placed on a cube diagonal");
            }
        }
    }
    const Triangle tri{{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    Hit h{2,0,0,-1,-1};
    require(intersect(tri,{.2f,.3f,1},{0,0,-1},h) && h.t==1 && h.u==.2f && h.v==.3f,
            "Barycentric solution");
    require(!intersect(tri,{0,0,1},{1,0,0},h),"Parallel intersection");
    require(!intersect(tri,{.8f,.8f,1},{0,0,-1},h),"Outside triangle");
    require(!intersect(Triangle{},{0,0,1},{0,0,-1},h),"Degenerate triangle");
    require(intersect(tri,{.5f,.5f,-.5f},{0,0,1},h),"Two-sided edge");
    auto center=scene.body[1].center;
    Hit hit=closest(scene,center,{0,1,0});
    require(hit.obj==1 && hit.face>=0 && fabsf(hit.t-1.37f/sqrtf(3))<1e-5f,
            "Ray from the centre of the cube");
    Camera start=in.view(0), end=in.view(in.frames);
    require(len2(start.eye-end.eye)<1e-9f && len2(start.front-end.front)<1e-9f,
            "Orbit does not close");
    std::cout << "26 triangles, 192 lights, normals, intersections and closed orbit OK\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
