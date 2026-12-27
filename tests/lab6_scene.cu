#define LAB6_NO_MAIN
#include "../lab6_nbody.cu"

#include <fstream>
#include <iomanip>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using Point = std::array<double,3>;
Point xyz(Vec v) { return {v.x,v.y,v.z}; }

std::vector<Body> readBodies() {
    std::vector<Body> b(count);
    check(cudaMemcpy(b.data(), scene->world.bodies.get(), sizeof(Body)*count,
                     cudaMemcpyDeviceToHost));
    return b;
}

double distance2(Point p, Point q) {
    double sum = 0;
    for (int j = 0; j < 3; ++j) sum += (p[j]-q[j])*(p[j]-q[j]);
    return sum;
}

// Independent double precision reference for the assignment's equations.
double stepError(const std::vector<Body>& b, const std::vector<Body>& result,
                 Point eye, Point pulse) {
    double error = 0;
    for (int i = 0; i < count; ++i) {
        const Point p = xyz(b[i].p);
        for (int j = 0; j < 3; ++j) {
            double force = 0;
            auto add = [&](Point other, double q) {
                force += q*(p[j]-other[j]) / (std::pow(distance2(p,other),1.5)+.001);
            };
            for (const Body& body : b) add(xyz(body.p),1);
            add(eye,30);
            add(pulse,50);
            for (double wallPos : {-15.,15.}) {
                const double r = p[j] - (j == 2 ? wallPos+15 : wallPos);
                force += r / (std::pow(std::abs(r),3)+.001);
            }
            const double v = .99*xyz(b[i].v)[j] + .5*force - (j == 2 ? .2 : 0.);
            const double pos = p[j] + v*.01;
            const double dv = std::abs(xyz(result[i].v)[j]-v);
            const double dx = std::abs(xyz(result[i].p)[j]-pos);
            require(dv < 5e-5*std::max(1.,std::abs(v)) &&
                    dx < 5e-5*std::max(1.,std::abs(pos)), "step mismatch");
            error = std::max({error, dv, dx});
        }
    }
    return error;
}

void validateStep() {
    auto& w = scene->world;
    w.camera = Camera::floorView();
    auto b = initial(count);
    auto step = [&]() {
        const auto eye = xyz(w.camera.p);
        const auto pulse = xyz(w.pulse.p);
        check(cudaMemcpy(w.bodies.get(), b.data(), count*sizeof(Body), cudaMemcpyHostToDevice));
        w.step();
        const auto result = readBodies();
        return std::pair{result.front(), stepError(b, result, eye, pulse)};
    };
    for (int i = 0; i < count; ++i) b[i].v = {i*.01f, -.7f, .4f};
    w.pulse = {{.25f,1,1.7f},50};
    const double error = step().second;
    require(error < 5e-5, "ordinary step accuracy");
    std::cout << "step max absolute error vs double = " << error << '\n';

    // A large impulse must still obey the position and velocity equations.
    b[0] = {{14,0,15},{}};
    b[1] = b[2];
    w.pulse = {{13.92f,0,15},50};
    w.velocity = {10,0,0};
    const auto [contact, contactError] = step();
    require(contact.p.x > a && contact.v.x > 0, "unexpected wall clamp");
    std::cout << "contact x=" << contact.p.x << " vx=" << contact.v.x
              << " max absolute error vs double=" << contactError << '\n';
    w.reset();
}

void validateInterop() {
    const auto b = readBodies();
    const Source pulse = scene->world.pulse;
    std::array<Source,count+1> instances;
    glBindBuffer(GL_ARRAY_BUFFER, scene->vbo);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(instances), instances.data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    for (int i = 0; i <= count; ++i) {
        const Source expected = i == count ? pulse : Source{b[i].p,1};
        require(instances[i].q == expected.q && xyz(instances[i].p) == xyz(expected.p),
                "incorrect instance data");
    }
    std::vector<float> texture(side*side);
    glBindTexture(GL_TEXTURE_2D, scene->map);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, texture.data());
    glBindTexture(GL_TEXTURE_2D, 0);
    require(glGetError() == GL_NO_ERROR,"GL readback failed");
    double error = 0;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            Point p{30.*x/(side-1)-15., 30.*y/(side-1)-15., .75};
            double value = pulse.q / (distance2(p,xyz(pulse.p))+.001);
            for (const auto& body : b) value += 1./(distance2(p,xyz(body.p))+.001);
            value *= 50;
            const double diff = std::abs(texture[y*side+x]-value) / std::max(1.,value);
            require(diff <= 5e-5,"incorrect floor field");
            error = std::max(error,diff);
        }
    std::cout << "VBO OK, max scaled field error vs double = " << error << '\n';
}

struct State { float minZ=30, maxZ=0, vmax=0, nearest=100; };
State stats(Vec point) {
    State state;
    for (const auto& body : readBodies()) {
        Vec p = body.p;
        require(std::abs(p.x)<15 && std::abs(p.y)<15 && p.z>0 && p.z<30 &&
                std::isfinite(body.v.norm2()),"nonfinite or escaped body");
        state.minZ = std::min(state.minZ,p.z);
        state.maxZ = std::max(state.maxZ,p.z);
        state.vmax = std::max(state.vmax,sqrtf(body.v.norm2()));
        state.nearest = std::min(state.nearest,sqrtf((p-point).norm2()));
    }
    return state;
}

void frame(const std::string& path, const char* label) {
    scene->draw();
    const State s = stats(scene->world.camera.p);
    std::cout << label << " height=" << s.minZ << ".." << s.maxZ
              << " vmax=" << s.vmax << " nearest=" << s.nearest << '\n';
    if (!path.empty()) {
        const int width = glutGet(GLUT_WINDOW_WIDTH), height = glutGet(GLUT_WINDOW_HEIGHT);
        std::vector<unsigned char> data(3*width*height);
        glReadBuffer(GL_BACK);
        glPixelStorei(GL_PACK_ALIGNMENT,1);
        glReadPixels(0,0,width,height,GL_RGB,GL_UNSIGNED_BYTE,data.data());
        require(glGetError()==GL_NO_ERROR,"glReadPixels failed");
        std::ofstream out;
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out.open(path + "/" + label + ".ppm",std::ios::binary);
        out << "P6\n" << width << " " << height << "\n255\n";
        for (int y = height-1; y >= 0; --y)
            out.write(reinterpret_cast<char*>(data.data()+y*width*3),width*3);
    }
    glutSwapBuffers();
}

void advanceSteps(int n) {
    for (int i=0; i<n; ++i) {
        scene->world.step();
        stats(scene->world.camera.p);
    }
}

void validateCamera() {
    auto& c = scene->world.camera;
    c.yaw = c.pitch = 0;
    for (const auto& test : std::array<std::pair<char,Vec>,7>{{
            {'w',{1,0,0}}, {'a',{0,1,0}}, {'s',{-1,0,0}}, {'d',{0,-1,0}},
            {' ',{0,0,1}}, {'e',{0,0,1}}, {'q',{0,0,-1}}}}) {
        c.p = {};
        keys[test.first] = true;
        moveCamera(.25f);
        keys[test.first] = false;
        require((c.p-test.second*3).norm2()<1e-10f, "camera direction");
    }
    c.p = {0,0,1};
    down = true;
    moveCamera(.25f);
    down = false;
    require(c.p.z == -2, "camera cannot cross floor");
    c = Camera{};
}

void scenarios(const std::string& path) {
    auto& w = scene->world;
    frame(path,"initial");
    w.camera = Camera::floorView();
    advanceSteps(2000);
    frame(path,"settled");
    validateInterop();
    require(stats(w.camera.p).vmax < 1.f,"did not settle");
    const Vec target{0,0,2};
    const float before = stats(target).nearest;
    mouse(GLUT_LEFT_BUTTON,GLUT_DOWN,0,0);
    const Vec start = w.pulse.p, v = w.velocity;
    require(std::abs(sqrtf(v.norm2())-10)<1e-5 &&
            (start - w.camera.p - v).norm2()<1e-9, "launch");
    const int steps = std::lround((sqrtf((target-w.camera.p).norm2())-10)/.1);
    advanceSteps(steps);
    require((w.pulse.p - start - v*(steps*.01f)).norm2() < 1e-6 &&
            (w.pulse.p-target).norm2()<.003, "pulse trajectory");
    frame(path,"pulse");
    validateInterop();
    const float after = stats(target).nearest;
    std::cout << "pulse at step " << steps << ", nearest to target " << before << " -> " << after << '\n';
    require(after > before,"no response to pulse");
    mouse(GLUT_RIGHT_BUTTON,GLUT_DOWN,15,20);
    const auto heading = w.camera.look();
    motion(125,39);
    mouse(GLUT_RIGHT_BUTTON,GLUT_UP,125,39);
    mouse(GLUT_LEFT_BUTTON,GLUT_DOWN,1,1);
    require((w.camera.look()-heading).norm2()>.01f &&
            (w.pulse.p-w.camera.p-w.camera.look()*10).norm2()<1e-9,"second launch");
    w.reset();
    w.camera = Camera::floorView();
    advanceSteps(2000);
    w.camera.p = {0,-21,6};
    w.camera.yaw = pi/2;
    w.camera.pitch = 0;
    const Vec focus{0,0,6};
    const float prior = stats(focus).nearest;
    keys['w'] = true;
    for (int i=0; i<175; ++i) {
        moveCamera(dt);
        advanceSteps(1);
    }
    keys.fill(false);
    w.camera.pitch = -.60f;
    advanceSteps(75);
    frame(path,"camera");
    const float near = stats(focus).nearest;
    std::cout << "distance to camera destination " << prior << " -> " << near << '\n';
    require((w.camera.p-focus).norm2()<1e-7 && near>prior+1,"camera movement or charge");
    validateInterop();
    w.reset();
}

void measureFrames() {
    using Clock = std::chrono::steady_clock;
    auto draw = [] {
        glutMainLoopEvent();
        require(!quit,"window closed");
        scene->world.step();
        scene->draw();
        glutSwapBuffers();
    };
    for (int i = 0; i < 60; ++i) draw();
    glFinish();
    auto begin = Clock::now();
    for (int i = 0; i < 360; ++i) draw();
    glFinish();
    const double seconds = std::chrono::duration<double>(Clock::now()-begin).count();
    std::cout << "360 frames in " << seconds << " s, " << 360/seconds << " FPS, "
              << 1000*seconds/360 << " ms/frame\n";
}
}

int main(int argc, char** argv) try {
    const std::string path = argc == 2 ? argv[1] : "";
    openWindow(argc,argv);
    glutMainLoopEvent();
    require(!quit,"window closed");
    if (path.empty() || path == "--profile") glutHideWindow();
    if (path == "--profile") {
        scene->world.step();
        scene->draw();
        glFinish();
        validateInterop();
        closeWindow();
        return 0;
    }
    std::cout << std::setprecision(8) << glGetString(GL_RENDERER) << " | " << glGetString(GL_VERSION)
              << " | " << glutGet(GLUT_WINDOW_WIDTH) << "x" << glutGet(GLUT_WINDOW_HEIGHT)
              << " samples=" << glutGet(GLUT_WINDOW_NUM_SAMPLES) << '\n';
    validateStep();
    validateCamera();
    scenarios(path);
    if (!path.empty()) measureFrames();
    closeWindow();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    closeWindow();
    return 1;
}
