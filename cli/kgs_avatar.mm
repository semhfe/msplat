// kgs-avatar: KineticGS avatar tool (contract v1.1).
//   kgs-avatar toy   --out DIR                 toy take (§11): DIR/{avatar_gt,pose,views}
//   kgs-avatar check [--out DIR]               gradient + cross-render checks (exit 1 on failure)
//   kgs-avatar train --views DIR --pose DIR --out AVATAR_DIR [options]
#include "kgs_avatar.hpp"
#include "msplat.hpp"

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>

using namespace kgs;
namespace fs = std::filesystem;
using json = nlohmann::json;

static const double C0 = 0.28209479177387814;

// ---------------------------------------------------------------- utilities

struct Rng {
    uint64_t s;
    double u() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    }
    double n() { return std::sqrt(-2 * std::log(std::max(u(), 1e-12))) * std::cos(2 * M_PI * u()); }
    double r(double a, double b) { return a + (b - a) * u(); }
};

static Quat axisAngle(double ax, double ay, double az, double deg) {
    double n = std::sqrt(ax * ax + ay * ay + az * az), h = 0.5 * deg * M_PI / 180.0;
    return {std::cos(h), std::sin(h) * ax / n, std::sin(h) * ay / n, std::sin(h) * az / n};
}

// Symmetric 3x3 eigen-decomposition (cyclic Jacobi), V columns = eigenvectors.
static void eigSym(const double S[9], double ev[3], double V[9]) {
    double A[9];
    memcpy(A, S, sizeof(A));
    for (int i = 0; i < 9; i++) V[i] = (i % 4 == 0) ? 1 : 0;
    for (int sweep = 0; sweep < 50; sweep++) {
        double off = A[1] * A[1] + A[2] * A[2] + A[5] * A[5];
        if (off < 1e-30) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                double apq = A[p * 3 + q];
                if (std::fabs(apq) < 1e-300) continue;
                double th = (A[q * 3 + q] - A[p * 3 + p]) / (2 * apq);
                double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
                double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 3; k++) {  // A = Jᵀ A J
                    double akp = A[k * 3 + p], akq = A[k * 3 + q];
                    A[k * 3 + p] = c * akp - s * akq;
                    A[k * 3 + q] = s * akp + c * akq;
                }
                for (int k = 0; k < 3; k++) {
                    double apk = A[p * 3 + k], aqk = A[q * 3 + k];
                    A[p * 3 + k] = c * apk - s * aqk;
                    A[q * 3 + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 3; k++) {
                    double vkp = V[k * 3 + p], vkq = V[k * 3 + q];
                    V[k * 3 + p] = c * vkp - s * vkq;
                    V[k * 3 + q] = s * vkp + c * vkq;
                }
            }
    }
    for (int i = 0; i < 3; i++) ev[i] = A[i * 4];
}

// Pose Gaussians on the CPU (double), convert Σ' to scale+rotation and render
// with the production renderer (msplat_render). Independent of the kgs kernels.
// color_mode 0: SH; 1: aux (channel 0 = Σ w z / zs, channel 1 = α) via substituted DC colors.
static std::vector<float> referenceRender(const Gaussians &g, const std::vector<float> &bones, const KgsView &v,
                                          int color_mode, float zs, const float bg[3], int degUse) {
    std::vector<double> mo, co;
    lbsReference(g, bones, mo, co);
    const int64_t N = g.N;
    std::vector<float> mean(N * 3), sc(N * 3), qu(N * 4), dc(g.f_dc), rest(g.f_rest);
    const float *vm = v.viewmat.data<float>();
    for (int64_t i = 0; i < N; i++) {
        double S[9] = {co[i * 6], co[i * 6 + 1], co[i * 6 + 2], co[i * 6 + 1], co[i * 6 + 3], co[i * 6 + 4],
                       co[i * 6 + 2], co[i * 6 + 4], co[i * 6 + 5]};
        double ev[3], V[9];
        eigSym(S, ev, V);
        double det = V[0] * (V[4] * V[8] - V[5] * V[7]) - V[1] * (V[3] * V[8] - V[5] * V[6]) + V[2] * (V[3] * V[7] - V[4] * V[6]);
        if (det < 0) for (int r = 0; r < 3; r++) V[r * 3 + 2] = -V[r * 3 + 2];
        Quat q = matToQuat(V);
        for (int k = 0; k < 3; k++) {
            mean[i * 3 + k] = (float)mo[i * 3 + k];
            sc[i * 3 + k] = (float)(0.5 * std::log(std::max(ev[k], 1e-30)));
        }
        for (int k = 0; k < 4; k++) qu[i * 4 + k] = (float)q[k];
        if (color_mode == 1) {
            double z = vm[8] * mo[i * 3] + vm[9] * mo[i * 3 + 1] + vm[10] * mo[i * 3 + 2] + vm[11];
            dc[i * 3 + 0] = (float)((z / zs - 0.5) / C0);
            dc[i * 3 + 1] = (float)(0.5 / C0);
            dc[i * 3 + 2] = (float)(-0.5 / C0);
            for (int k = 0; k < g.restBases * 3; k++) rest[i * g.restBases * 3 + k] = 0;
        }
    }
    const int K = std::max(g.restBases, 1);
    if (g.restBases == 0) rest.assign(N * 3, 0.f);
    MTensor tm = gpu_empty({N, 3}, DType::Float32), ts = gpu_empty({N, 3}, DType::Float32), tq = gpu_empty({N, 4}, DType::Float32);
    MTensor td = gpu_empty({N, 3}, DType::Float32), tr = gpu_empty({N, K, 3}, DType::Float32), to = gpu_empty({N}, DType::Float32);
    MTensor tb = gpu_empty({3}, DType::Float32);
    memcpy(tm.data_ptr(), mean.data(), tm.nbytes()); memcpy(ts.data_ptr(), sc.data(), ts.nbytes());
    memcpy(tq.data_ptr(), qu.data(), tq.nbytes()); memcpy(td.data_ptr(), dc.data(), td.nbytes());
    memcpy(tr.data_ptr(), rest.data(), tr.nbytes()); memcpy(to.data_ptr(), g.opacities.data(), to.nbytes());
    float zero[3] = {0, 0, 0};
    memcpy(tb.data_ptr(), color_mode == 1 ? zero : bg, 12);
    MTensor vmT = v.viewmat, pmT = v.projmat;
    float cam[3] = {v.cam_pos[0], v.cam_pos[1], v.cam_pos[2]};
    int deg = g.restBases == 0 ? 0 : g.restBases <= 3 ? 1 : g.restBases <= 8 ? 2 : 3;
    MTensor img = msplat_render((int)N, tm, ts, 1.0f, tq, vmT, pmT, v.fx, v.fy, v.cx, v.cy, v.height, v.width,
                                 std::make_tuple((v.width + 15) / 16, (v.height + 15) / 16, 1), 0.01f,
                                 color_mode == 1 ? 0 : deg, color_mode == 1 ? 0 : std::min(deg, degUse), cam, td, tr, to, tb);
    msplat_gpu_sync();
    return std::vector<float>(img.data<float>(), img.data<float>() + 3 * v.width * v.height);
}

static double psnr(const std::vector<float> &a, const std::vector<uint8_t> &gt, const std::vector<uint8_t> *mask) {
    double se = 0;
    int64_t n = 0;
    for (size_t p = 0; p < gt.size() / 3; p++) {
        if (mask && !(*mask)[p]) continue;
        for (int c = 0; c < 3; c++) { double d = a[3 * p + c] - gt[3 * p + c] / 255.0; se += d * d; }
        n += 3;
    }
    return n ? 10 * std::log10(1.0 / std::max(se / n, 1e-20)) : 0;
}

static std::vector<float> posedBones(const Skeleton &s, const PoseStream &p, int t) {
    auto G = forwardKinematics(s, &p.local_rotations[(size_t)t * s.J() * 4], &p.root_translation[(size_t)t * 3]);
    return boneMatrices(G, restWorld(s));
}

// ---------------------------------------------------------------- toy (§11)

static Skeleton toySkeleton() {
    Skeleton s;
    s.model = "toy";
    s.scale_chain = {"root", "elbow", "tip"};
    Joint r; r.name = "root"; r.parent = -1; r.rest_t[0] = -0.35; r.rest_t[1] = 0.05; r.rest_t[2] = -2.3;
    Joint e; e.name = "elbow"; e.parent = 0; e.rest_t[0] = 0.4; e.rest_q = axisAngle(0, 0, 1, 10);
    Joint t; t.name = "tip"; t.parent = 1; t.rest_t[0] = 0.4;
    s.joints = {r, e, t};
    return s;
}

static Gaussians toyGaussians(const Skeleton &s, int perBone, Rng &R) {
    auto G = restWorld(s);
    Gaussians g;
    g.restBases = 3;  // SH degree 1
    for (int bone = 0; bone < 2; bone++) {
        for (int k = 0; k < perBone; k++) {
            double x = R.r(0.0, 0.4), th = R.r(0, 2 * M_PI), rho = 0.06 * (0.75 + 0.25 * R.u());
            double pl[3] = {x, rho * std::cos(th), rho * std::sin(th)};
            const Mat34 &M = G[bone];
            for (int r = 0; r < 3; r++)
                g.means.push_back((float)(M[r * 4] * pl[0] + M[r * 4 + 1] * pl[1] + M[r * 4 + 2] * pl[2] + M[r * 4 + 3]));
            Quat q = {R.n(), R.n(), R.n(), R.n()};
            double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            for (int c = 0; c < 4; c++) g.quats.push_back((float)(q[c] / qn));
            for (int c = 0; c < 3; c++) g.scales.push_back((float)std::log(R.r(0.008, 0.018)));
            g.opacities.push_back((float)R.r(1.5, 3.0));
            double sArc = bone * 0.4 + x;
            for (int c = 0; c < 3; c++) {
                double col = 0.5 + 0.35 * std::sin(2 * M_PI * sArc / 0.12 + 2.1 * c) * (0.6 + 0.4 * std::cos(th + c));
                g.f_dc.push_back((float)((col - 0.5) / C0));
            }
            for (int c = 0; c < 9; c++) g.f_rest.push_back((float)(0.05 * R.n()));
            double wr = std::min(1.0, std::max(0.0, (0.45 - sArc) / 0.1));
            int i0 = wr > 0 ? 0 : 0, i1 = (1 - wr) > 0 ? 1 : 0;
            g.skin_idx.insert(g.skin_idx.end(), {i0, i1, 0, 0});
            g.skin_w.insert(g.skin_w.end(), {(float)wr, (float)(1 - wr), 0.f, 0.f});
            g.N++;
        }
    }
    return g;
}

static Views toyCamera(const std::string &dir) {
    Views v;
    v.dir = dir;
    v.width = 512; v.height = 424;
    v.fx = 365.6; v.fy = 365.6; v.cx = 512 - 254.9; v.cy = 205.4;  // Kinect v2-like (estimate)
    return v;
}

static int cmdToy(const std::string &out, int T, int perBone, uint64_t seed) {
    Rng R{seed};
    Skeleton s = toySkeleton();
    Avatar gt;
    gt.skel = s;
    gt.g = toyGaussians(s, perBone, R);
    writeAvatar(out + "/avatar_gt", gt);

    PoseStream p;
    p.skel = s;
    p.T = T;
    for (int t = 0; t < T; t++) {
        double a = 2 * M_PI * t / T;
        p.times.push_back(t / 30.0);
        p.source_depth_index.push_back(t);
        Quat qr = quatMul(s.joints[0].rest_q,
                          quatMul(axisAngle(0, 1, 0, 35 * std::sin(a) + 8 * R.n()),
                                  quatMul(axisAngle(1, 0, 0, 25 * std::sin(2 * a + 1) + 6 * R.n()),
                                          axisAngle(0, 0, 1, 30 * std::cos(a) + 6 * R.n()))));
        Quat qe = quatMul(s.joints[1].rest_q, quatMul(axisAngle(0, 0, 1, 55 + 55 * std::sin(1.5 * a + 0.3)),
                                                      axisAngle(1, 0, 0, 20 * std::sin(3 * a))));
        Quat qt = s.joints[2].rest_q;
        for (const Quat &q : {qr, qe, qt}) for (int c = 0; c < 4; c++) p.local_rotations.push_back((float)q[c]);
        p.root_translation.push_back((float)(s.joints[0].rest_t[0] + 0.10 * std::sin(a)));
        p.root_translation.push_back((float)(s.joints[0].rest_t[1] + 0.05 * std::cos(a)));
        p.root_translation.push_back((float)(s.joints[0].rest_t[2] + 0.10 * std::sin(2 * a)));
        p.valid.push_back(t == 7 ? 0 : 1);  // one solver failure, exercises §4 filling / valid skip
    }
    writePose(out + "/pose", p);

    Views v = toyCamera(out + "/views");
    for (const char *d : {"rgb", "mask", "depth"}) fs::create_directories(v.dir + "/" + d);
    KgsView kv = makeView(v);
    const int HW = v.width * v.height;
    float bg[3] = {0, 0, 0};
    for (int t = 0; t < T; t++) {
        auto bones = posedBones(s, p, t);  // true pose, also for the invalid frame
        auto rgb = referenceRender(gt.g, bones, kv, 0, 10.f, bg, 1);
        auto aux = referenceRender(gt.g, bones, kv, 1, 10.f, bg, 1);
        std::vector<uint8_t> rgb8(3 * HW), m8(HW);
        std::vector<float> dep(HW, 0.f);
        for (int i = 0; i < HW; i++) {
            for (int c = 0; c < 3; c++) rgb8[3 * i + c] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, rgb[3 * i + c])) * 255);
            float a = aux[3 * i + 1];
            m8[i] = a > 0.5f ? 255 : 0;
            if (a > 0.5f && R.u() > 0.03) {
                double z = 10.0 * aux[3 * i] / a;
                dep[i] = (float)(z + 0.002 * z * z * R.n());  // Kinect-like noise, σ = 2 mm·z²
            }
        }
        char name[32];
        snprintf(name, sizeof(name), "%06d", t);
        ViewFrame F;
        F.index = t; F.pose_index = t; F.source_depth_index = t; F.time_s = t / 30.0;
        F.rgb = std::string("rgb/") + name + ".png";
        F.mask = std::string("mask/") + name + ".png";
        F.depth = std::string("depth/") + name + ".npy";
        writePng(v.dir + "/" + F.rgb, rgb8.data(), v.width, v.height, 3);
        writePng(v.dir + "/" + F.mask, m8.data(), v.width, v.height, 1);
        writeNpy(v.dir + "/" + F.depth, "<f4", {v.height, v.width}, dep.data());
        v.frames.push_back(F);
    }
    writeViews(v);
    fprintf(stderr, "toy: %lld Gaussians, %d frames -> %s\n", (long long)gt.g.N, T, out.c_str());
    return 0;
}

// ---------------------------------------------------------------- checks

static bool report(json &js, const std::string &name, double value, double limit, bool lessIsGood = true) {
    bool ok = lessIsGood ? value <= limit : value >= limit;
    js[name] = {{"value", value}, {"limit", limit}, {"pass", ok}};
    fprintf(stderr, "  %-34s %.4g (%s %.3g) %s\n", name.c_str(), value, lessIsGood ? "<=" : ">=", limit, ok ? "PASS" : "FAIL");
    return ok;
}

static MTensor gcopy(const std::vector<float> &v, std::vector<int64_t> shape) {
    MTensor t = gpu_empty(shape, DType::Float32);
    memcpy(t.data_ptr(), v.data(), t.nbytes());
    return t;
}
static MTensor gcopyi(const std::vector<int32_t> &v, std::vector<int64_t> shape) {
    MTensor t = gpu_empty(shape, DType::Int32);
    memcpy(t.data_ptr(), v.data(), t.nbytes());
    return t;
}

// Random blended (non-rigid) bones and Gaussians around the toy skeleton.
static std::vector<float> randomBones(int J, Rng &R, double jitter) {
    std::vector<float> b(12 * J);
    for (int j = 0; j < J; j++) {
        Quat q = axisAngle(R.n(), R.n(), R.n(), R.r(-60, 60));
        double t[3] = {R.r(-0.2, 0.2), R.r(-0.2, 0.2), R.r(-0.2, 0.2)};
        Mat34 M = quatToMat(q, t);
        for (int k = 0; k < 12; k++) b[12 * j + k] = (float)(M[k] + (k % 4 != 3 ? jitter * R.n() : 0));
    }
    return b;
}

// LBS kernels vs. double reference with central differences.
static bool checkLbs(json &js) {
    Rng R{7};
    const int N = 64, J = 3;
    Gaussians g;
    g.restBases = 0;
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < 3; k++) { g.means.push_back((float)R.r(-0.5, 0.5)); g.scales.push_back((float)std::log(R.r(0.01, 0.08))); }
        for (int k = 0; k < 4; k++) g.quats.push_back((float)(R.n() * 0.7));  // unnormalized on purpose
        double w0 = R.u(), w1 = R.u() * (1 - w0);
        g.skin_idx.insert(g.skin_idx.end(), {0, 1, 2, 0});
        g.skin_w.insert(g.skin_w.end(), {(float)w0, (float)w1, (float)(1 - w0 - w1), 0.f});
        g.N++;
    }
    auto bones = randomBones(J, R, 0.05);  // affine jitter: tests the non-rigid case
    std::vector<float> vm(N * 3), vc(N * 6);
    for (auto &x : vm) x = (float)R.n();
    for (auto &x : vc) x = (float)R.n();
    MTensor m = gcopy(g.means, {N, 3}), s = gcopy(g.scales, {N, 3}), q = gcopy(g.quats, {N, 4});
    MTensor si = gcopyi(g.skin_idx, {N, 4}), sw = gcopy(g.skin_w, {N, 4}), b = gcopy(bones, {J, 12});
    MTensor mo = gpu_zeros({N, 3}, DType::Float32), co = gpu_zeros({N, 6}, DType::Float32);
    MTensor tvm = gcopy(vm, {N, 3}), tvc = gcopy(vc, {N, 6});
    MTensor gm = gpu_zeros({N, 3}, DType::Float32), gs = gpu_zeros({N, 3}, DType::Float32), gq = gpu_zeros({N, 4}, DType::Float32);
    MTensor gb = gpu_zeros({J, 12}, DType::Float32);
    kgs_lbs_forward(N, m, s, q, si, sw, b, mo, co);
    kgs_lbs_backward(N, m, s, q, si, sw, b, tvm, tvc, gm, gs, gq, &gb);
    msplat_gpu_sync();
    // forward vs reference
    std::vector<double> rm, rc;
    lbsReference(g, bones, rm, rc);
    double fe = 0;
    for (int i = 0; i < N * 3; i++) fe = std::max(fe, std::fabs(rm[i] - mo.data<float>()[i]));
    for (int i = 0; i < N * 6; i++) fe = std::max(fe, std::fabs(rc[i] - co.data<float>()[i]) / 1e-3);  // cov ~1e-3
    bool ok = report(js, "lbs_forward_max_err_rel", fe, 1e-3);

    auto loss = [&](const Gaussians &gg, const std::vector<float> &bb) {
        std::vector<double> a, c;
        lbsReference(gg, bb, a, c);
        double L = 0;
        for (int i = 0; i < N * 3; i++) L += vm[i] * a[i];
        for (int i = 0; i < N * 6; i++) L += vc[i] * c[i];
        return L;
    };
    auto fd = [&](std::vector<float> &param, int idx, double h, bool isBone) {
        float keep = param[idx];
        param[idx] = keep + (float)h;
        double lp = isBone ? loss(g, param) : loss(g, bones);
        param[idx] = keep - (float)h;
        double lm = isBone ? loss(g, param) : loss(g, bones);
        param[idx] = keep;
        double hp = (double)(keep + (float)h) - (double)(keep - (float)h);
        return (lp - lm) / hp;
    };
    auto relerr = [](const std::vector<double> &a, const std::vector<double> &n) {
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); i++) { num += (a[i] - n[i]) * (a[i] - n[i]); den += n[i] * n[i]; }
        return std::sqrt(num / std::max(den, 1e-30));
    };
    struct G { const char *name; std::vector<float> *p; MTensor *grad; int n; bool bone; };
    std::vector<float> bcopy = bones;
    G groups[] = {{"means", &g.means, &gm, N * 3, false}, {"log_scales", &g.scales, &gs, N * 3, false},
                  {"quats_raw", &g.quats, &gq, N * 4, false}, {"bones", &bcopy, &gb, J * 12, true}};
    for (auto &G : groups) {
        std::vector<double> a, n;
        for (int i = 0; i < G.n; i++) {
            a.push_back(G.grad->data<float>()[i]);
            n.push_back(G.bone ? fd(bcopy, i, 1e-3, true) : fd(*G.p, i, 1e-3, false));
        }
        ok &= report(js, std::string("lbs_grad_relerr_") + G.name, relerr(a, n), 2e-3);
    }
    return ok;
}

// Full pipeline: L = Σ r·rgb + Σ r_aux·aux  vs central differences through the GPU renderer.
static bool checkPipeline(json &js, bool smooth) {
    Rng R{11};
    const std::string tag = smooth ? "pipeline_smooth_" : "pipeline_random_";
    Views v = toyCamera("");
    KgsView kv = makeView(v);
    const int N = 24, J = 3, HW = v.width * v.height;
    Skeleton sk = toySkeleton();
    Gaussians g;
    g.restBases = 3;
    for (int i = 0; i < N; i++) {
        g.means.push_back((float)R.r(-0.5, 0.5)); g.means.push_back((float)R.r(-0.35, 0.35)); g.means.push_back((float)R.r(-2.6, -1.9));
        for (int k = 0; k < 3; k++) g.scales.push_back((float)std::log(R.r(0.03, 0.09)));
        for (int k = 0; k < 4; k++) g.quats.push_back((float)R.n());
        for (int k = 0; k < 3; k++) g.f_dc.push_back((float)(R.r(-0.8, 0.8)));
        for (int k = 0; k < 9; k++) g.f_rest.push_back((float)(0.2 * R.n()));
        g.opacities.push_back(smooth ? (float)R.r(2.0, 4.0) : (float)R.r(-1.0, 1.5));
        double w0 = R.u();
        g.skin_idx.insert(g.skin_idx.end(), {0, 1, 0, 0});
        g.skin_w.insert(g.skin_w.end(), {(float)w0, (float)(1 - w0), 0.f, 0.f});
        g.N++;
    }
    std::vector<float> bones(12 * J);
    {
        Rng R2{5};
        auto rb = randomBones(J, R2, 0.03);
        // keep the posed cloud in front of the camera: small rotations about the cloud centre
        for (int j = 0; j < J; j++) {
            Quat q = axisAngle(R2.n(), R2.n(), R2.n(), R2.r(-20, 20));
            double c[3] = {0, 0, -2.25};
            Mat34 Rm = quatToMat(q, c);
            for (int r = 0; r < 3; r++) {
                for (int k = 0; k < 3; k++) bones[12 * j + r * 4 + k] = (float)(Rm[r * 4 + k] + 0.03 * R2.n());
                bones[12 * j + r * 4 + 3] = (float)(c[r] - (Rm[r * 4] * c[0] + Rm[r * 4 + 1] * c[1] + Rm[r * 4 + 2] * c[2]) + 0.03 * R2.n());
            }
        }
        (void)rb;
    }
    std::vector<float> rw(3 * HW), raux(3 * HW, 0.f);
    for (auto &x : rw) x = (float)R.r(-1, 1);
    for (int i = 0; i < HW; i++) { raux[3 * i] = (float)R.r(-1, 1); raux[3 * i + 1] = (float)R.r(-1, 1); }
    if (smooth) {  // low-frequency weights: the interior gradient dominates the 1/255 cut-off ring
        for (int i = 0; i < HW; i++) {
            double x = i % v.width, y = i / v.width;
            for (int c = 0; c < 3; c++) rw[3 * i + c] = (float)(std::sin(x / 37.0 + c) * std::cos(y / 53.0 + 0.7 * c) + 0.3);
            raux[3 * i] = (float)std::cos(x / 41.0 - y / 67.0);
            raux[3 * i + 1] = (float)std::sin(y / 45.0 + x / 90.0);
        }
    }
    const float zs = 10.f;
    float bgv[3] = {0.1f, 0.2f, 0.3f};
    MTensor bg = gcopy(std::vector<float>(bgv, bgv + 3), {3}), bg0 = gpu_zeros({3}, DType::Float32);
    MTensor trw = gcopy(rw, {v.height, v.width, 3}), traux = gcopy(raux, {v.height, v.width, 3});
    const unsigned deg = 1, degUse = 1;

    // forward-only scalar loss with the kgs path
    auto evalL = [&](const Gaussians &gg) {
        MTensor m = gcopy(gg.means, {N, 3}), s = gcopy(gg.scales, {N, 3}), q = gcopy(gg.quats, {N, 4});
        MTensor dc = gcopy(gg.f_dc, {N, 3}), rest = gcopy(gg.f_rest, {N, 3, 3}), op = gcopy(gg.opacities, {N});
        MTensor si = gcopyi(gg.skin_idx, {N, 4}), sw = gcopy(gg.skin_w, {N, 4}), b = gcopy(bones, {J, 12});
        MTensor mp = gpu_zeros({N, 3}, DType::Float32), cp = gpu_zeros({N, 6}, DType::Float32);
        kgs_lbs_forward(N, m, s, q, si, sw, b, mp, cp);
        MTensor &aux = kgs_avatar_forward(kv, 1, N, mp, cp, op, dc, rest, deg, degUse, bg0, zs);
        msplat_gpu_sync();
        double L = 0;
        for (int i = 0; i < 3 * HW; i++) L += (double)raux[i] * aux.data<float>()[i];
        MTensor &img = kgs_avatar_forward(kv, 0, N, mp, cp, op, dc, rest, deg, degUse, bg, zs);
        msplat_gpu_sync();
        for (int i = 0; i < 3 * HW; i++) L += (double)rw[i] * img.data<float>()[i];
        return L;
    };
    // analytic
    MTensor m = gcopy(g.means, {N, 3}), s = gcopy(g.scales, {N, 3}), q = gcopy(g.quats, {N, 4});
    MTensor dc = gcopy(g.f_dc, {N, 3}), rest = gcopy(g.f_rest, {N, 3, 3}), op = gcopy(g.opacities, {N});
    MTensor si = gcopyi(g.skin_idx, {N, 4}), sw = gcopy(g.skin_w, {N, 4}), b = gcopy(bones, {J, 12});
    MTensor mp = gpu_zeros({N, 3}, DType::Float32), cp = gpu_zeros({N, 6}, DType::Float32);
    MTensor vxy = gpu_zeros({N, 2}, DType::Float32), vcon = gpu_zeros({N, 3}, DType::Float32), vop = gpu_zeros({N}, DType::Float32);
    MTensor vcr = gpu_zeros({N, 3}, DType::Float32), vca = gpu_zeros({N, 3}, DType::Float32);
    MTensor vmp = gpu_zeros({N, 3}, DType::Float32), vcp = gpu_zeros({N, 6}, DType::Float32);
    MTensor vdc = gpu_zeros({N, 3}, DType::Float32), vrest = gpu_zeros({N, 3, 3}, DType::Float32);
    MTensor gm = gpu_zeros({N, 3}, DType::Float32), gs = gpu_zeros({N, 3}, DType::Float32), gq = gpu_zeros({N, 4}, DType::Float32);
    kgs_lbs_forward(N, m, s, q, si, sw, b, mp, cp);
    kgs_avatar_forward(kv, 1, N, mp, cp, op, dc, rest, deg, degUse, bg0, zs);
    kgs_raster_backward(bg0, traux, vxy, vcon, vca, vop);
    kgs_avatar_forward(kv, 0, N, mp, cp, op, dc, rest, deg, degUse, bg, zs);
    kgs_raster_backward(bg, trw, vxy, vcon, vcr, vop);
    kgs_project_backward(kv, N, mp, cp, deg, degUse, vxy, vcon, vcr, vca, zs, vmp, vcp, vdc, vrest);
    kgs_lbs_backward(N, m, s, q, si, sw, b, vmp, vcp, gm, gs, gq, nullptr);
    msplat_gpu_sync();
    int visible = 0;
    for (int i = 0; i < N; i++) visible += kgs_last_radii().data<int32_t>()[i] > 0;

    struct Gp { const char *name; std::vector<float> *p; MTensor *grad; int width; double h; };
    Gp groups[] = {{"means", &g.means, &gm, 3, 1e-3}, {"log_scales", &g.scales, &gs, 3, 1e-3},
                   {"quats_raw", &g.quats, &gq, 4, 1e-3}, {"f_dc", &g.f_dc, &vdc, 3, 1e-2},
                   {"f_rest", &g.f_rest, &vrest, 9, 1e-2}, {"opacity", &g.opacities, &vop, 1, 1e-2}};
    bool ok = report(js, tag + "visible_gaussians", visible, N, false);
    for (auto &G : groups) {
        double dot = 0, na = 0, nn = 0;
        std::vector<double> rel;
        for (int i = 0; i < N; i++)
            for (int k = 0; k < G.width; k++) {
                int idx = i * G.width + k;
                float keep = (*G.p)[idx];
                (*G.p)[idx] = keep + (float)G.h;
                double lp = evalL(g);
                (*G.p)[idx] = keep - (float)G.h;
                double lm = evalL(g);
                (*G.p)[idx] = keep;
                double num = (lp - lm) / (2 * G.h);
                double an = G.grad->data<float>()[idx];
                dot += an * num; na += an * an; nn += num * num;
            }
        double cosv = dot / std::sqrt(std::max(na * nn, 1e-30));
        double ratio = std::sqrt(na / std::max(nn, 1e-30));
        ok &= report(js, tag + "grad_cos_" + G.name, cosv, 0.99, false);
        // Reported, not gating: the production rasterizer backward omits the boundary term of the
        // alpha >= 1/255 cut-off, so |analytic| differs from central differences by a few percent
        // (measured 4-5.5 % for geometry on 2026-11-09). checkProductionBackward shows the kgs
        // chain matches the production backward to ~1e-7, i.e. the gap is inherited.
        json r = {{"value", std::fabs(ratio - 1.0)}, {"limit_preset", 0.05}, {"pass", std::fabs(ratio - 1.0) <= 0.05}, {"gating", false}};
        js[tag + "grad_norm_ratio_" + G.name] = r;
        fprintf(stderr, "  %-34s %.4g (preset <= 0.05, not gating) %s\n", (tag + "grad_norm_ratio_" + G.name).c_str(),
                std::fabs(ratio - 1.0), std::fabs(ratio - 1.0) <= 0.05 ? "pass" : "over");
    }
    (void)sk;
    return ok;
}

// Exact equivalence with the production backward: identity bones, same Gaussians,
// production msplat_train_step (all learning rates 0) vs the kgs chain fed with the
// production loss gradient image. Isolates the kgs code from rasterizer properties.
static bool checkProductionBackward(json &js) {
    Rng R{21};
    Views v = toyCamera("");
    KgsView kv = makeView(v);
    const int N = 400, HW = v.width * v.height;
    Gaussians g;
    g.restBases = 3;
    for (int i = 0; i < N; i++) {
        g.means.push_back((float)R.r(-0.6, 0.6)); g.means.push_back((float)R.r(-0.45, 0.45)); g.means.push_back((float)R.r(-2.8, -1.8));
        for (int k = 0; k < 3; k++) g.scales.push_back((float)std::log(R.r(0.01, 0.06)));
        Quat q = {R.n(), R.n(), R.n(), R.n()};
        double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        for (int k = 0; k < 4; k++) g.quats.push_back((float)(q[k] / qn));
        for (int k = 0; k < 3; k++) g.f_dc.push_back((float)R.r(-1, 1));
        for (int k = 0; k < 9; k++) g.f_rest.push_back((float)(0.2 * R.n()));
        g.opacities.push_back((float)R.r(-2, 3));
        g.skin_idx.insert(g.skin_idx.end(), {0, 0, 0, 0});
        g.skin_w.insert(g.skin_w.end(), {1.f, 0.f, 0.f, 0.f});
        g.N++;
    }
    std::vector<uint8_t> gt8(3 * HW);
    for (int i = 0; i < HW; i++) for (int c = 0; c < 3; c++) gt8[3 * i + c] = (uint8_t)(127 + 100 * std::sin((i % v.width) / 23.0 + c));
    MTensor m = gcopy(g.means, {N, 3}), s = gcopy(g.scales, {N, 3}), q = gcopy(g.quats, {N, 4});
    MTensor dc = gcopy(g.f_dc, {N, 3}), rest = gcopy(g.f_rest, {N, 3, 3}), op = gcopy(g.opacities, {N});
    MTensor gt = gpu_empty({v.height, v.width, 3}, DType::UInt8);
    memcpy(gt.data_ptr(), gt8.data(), gt8.size());
    float bgv[3] = {0.1f, 0.2f, 0.3f};
    MTensor bg = gcopy(std::vector<float>(bgv, bgv + 3), {3});
    // production step, learning rates 0
    MTensor P[6] = {m, s, q, dc, rest, op}, EA[6], EAS[6];
    for (int k = 0; k < 6; k++) { EA[k] = gpu_zeros(P[k].shape(), DType::Float32); EAS[k] = gpu_zeros(P[k].shape(), DType::Float32); }
    float ss[6] = {0, 0, 0, 0, 0, 0}, bc[6] = {1, 1, 1, 1, 1, 1};
    MTensor win = gpu_zeros({11, 11}, DType::Float32);
    MTensor vm = kv.viewmat, pm = kv.projmat;
    float cam[3] = {kv.cam_pos[0], kv.cam_pos[1], kv.cam_pos[2]};
    msplat_train_step(N, m, s, 1.0f, q, vm, pm, kv.fx, kv.fy, kv.cx, kv.cy, v.height, v.width,
                      std::make_tuple((v.width + 15) / 16, (v.height + 15) / 16, 1), 0.01f, 1, 1, cam, dc, rest, op, bg, gt,
                      gt, 0, win, 0.2f, 1.0f / (3.0f * HW), 3, 6, P, EA, EAS, ss, bc, 0.9f, 0.999f, 1e-15f, 0.f, 0.f, 1.f);
    msplat_gpu_sync();
    const std::string dump = "/tmp/kgs_prod_dump";
    fs::create_directories(dump);
    msplat_dump_step_buffers(dump.c_str());
    auto rd = [&](const char *name, size_t n) {
        std::vector<float> x(n);
        FILE *f = fopen((dump + "/" + name + ".bin").c_str(), "rb");
        if (!f || fread(x.data(), 4, n, f) != n) throw std::runtime_error(std::string("dump read ") + name);
        fclose(f);
        return x;
    };
    auto pv_rend = rd("v_rendered", 3 * HW), pv_mean = rd("v_mean3d", 3 * N), pv_scale = rd("v_scale", 3 * N),
         pv_quat = rd("v_quat", 4 * N), pv_op = rd("v_opacity", N);
    // kgs chain with identity bones and the production loss gradient
    std::vector<float> idb = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    MTensor si = gcopyi(g.skin_idx, {N, 4}), sw = gcopy(g.skin_w, {N, 4}), b = gcopy(idb, {1, 12});
    MTensor mp = gpu_zeros({N, 3}, DType::Float32), cp = gpu_zeros({N, 6}, DType::Float32);
    MTensor vxy = gpu_zeros({N, 2}, DType::Float32), vcon = gpu_zeros({N, 3}, DType::Float32), vop = gpu_zeros({N}, DType::Float32);
    MTensor vcr = gpu_zeros({N, 3}, DType::Float32), vca = gpu_zeros({N, 3}, DType::Float32);
    MTensor vmp = gpu_zeros({N, 3}, DType::Float32), vcp = gpu_zeros({N, 6}, DType::Float32);
    MTensor vdc = gpu_zeros({N, 3}, DType::Float32), vrest = gpu_zeros({N, 3, 3}, DType::Float32);
    MTensor gm = gpu_zeros({N, 3}, DType::Float32), gs = gpu_zeros({N, 3}, DType::Float32), gq = gpu_zeros({N, 4}, DType::Float32);
    MTensor vr = gcopy(pv_rend, {v.height, v.width, 3});
    kgs_lbs_forward(N, m, s, q, si, sw, b, mp, cp);
    kgs_avatar_forward(kv, 0, N, mp, cp, op, dc, rest, 1, 1, bg, 10.f);
    kgs_raster_backward(bg, vr, vxy, vcon, vcr, vop);
    kgs_project_backward(kv, N, mp, cp, 1, 1, vxy, vcon, vcr, vca, 10.f, vmp, vcp, vdc, vrest);
    kgs_lbs_backward(N, m, s, q, si, sw, b, vmp, vcp, gm, gs, gq, nullptr);
    msplat_gpu_sync();
    auto rel = [](const float *a, const std::vector<float> &bb, size_t n) {
        double num = 0, den = 0;
        for (size_t i = 0; i < n; i++) { num += (a[i] - bb[i]) * (a[i] - bb[i]); den += (double)bb[i] * bb[i]; }
        return std::sqrt(num / std::max(den, 1e-30));
    };
    // production v_quat is w.r.t. the normalized quaternion; project to the tangent space (|q| = 1 here)
    for (int i = 0; i < N; i++) {
        double d = 0;
        for (int k = 0; k < 4; k++) d += pv_quat[4 * i + k] * g.quats[4 * i + k];
        for (int k = 0; k < 4; k++) pv_quat[4 * i + k] -= (float)(d * g.quats[4 * i + k]);
    }
    // means: not gating since the kgs path uses the exact projection VJP (kgs_project_pix_vjp);
    // the production helper drops the depth row, so a difference is expected here.
    {
        double e = rel(gm.data<float>(), pv_mean, 3 * N);
        js["prod_equiv_relerr_means"] = {{"value", e}, {"gating", false}};
        fprintf(stderr, "  %-34s %.4g (not gating: production project_pix_vjp drops the w row)\n", "prod_equiv_relerr_means", e);
    }
    bool ok = report(js, "prod_equiv_relerr_log_scales", rel(gs.data<float>(), pv_scale, 3 * N), 1e-4);
    ok &= report(js, "prod_equiv_relerr_quats", rel(gq.data<float>(), pv_quat, 4 * N), 1e-4);
    ok &= report(js, "prod_equiv_relerr_opacity", rel(vop.data<float>(), pv_op, N), 1e-4);
    return ok;
}

// kgs path vs CPU-posed + production renderer on the toy avatar.
static bool checkCrossRender(json &js, const std::string &dumpDir) {
    Rng R{3};
    Skeleton s = toySkeleton();
    Gaussians g = toyGaussians(s, 1500, R);
    Views v = toyCamera("");
    KgsView kv = makeView(v);
    TrainConfig cfg;
    cfg.sh_degree = 1;
    Trainer tr(s, g, kv, cfg);
    std::vector<float> lq = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    Quat qr = quatMul(s.joints[0].rest_q, axisAngle(0.3, 1, 0.2, 30));
    Quat qe = quatMul(s.joints[1].rest_q, axisAngle(0, 0.2, 1, 70));
    for (int c = 0; c < 4; c++) { lq[c] = (float)qr[c]; lq[4 + c] = (float)qe[c]; }
    float rt[3] = {-0.3f, 0.1f, -2.2f};
    auto bones = boneMatrices(forwardKinematics(s, lq.data(), rt), restWorld(s));
    std::vector<float> rgb, alpha, depth;
    tr.render(bones, rgb, &alpha, &depth);
    float bg[3] = {0, 0, 0};
    auto ref = referenceRender(g, bones, kv, 0, 10.f, bg, 1);
    auto refa = referenceRender(g, bones, kv, 1, 10.f, bg, 1);
    double maxd = 0, maxa = 0, maxz = 0;
    int64_t cover = 0;
    for (int i = 0; i < v.width * v.height; i++) {
        for (int c = 0; c < 3; c++) maxd = std::max(maxd, (double)std::fabs(rgb[3 * i + c] - ref[3 * i + c]));
        maxa = std::max(maxa, (double)std::fabs(alpha[i] - refa[3 * i + 1]));
        if (refa[3 * i + 1] > 0.5f) {
            cover++;
            maxz = std::max(maxz, (double)std::fabs(depth[i] - 10.f * refa[3 * i] / refa[3 * i + 1]));
        }
    }
    bool ok = report(js, "cross_render_covered_pixels", (double)cover, 1000, false);
    ok &= report(js, "cross_render_rgb_max_abs", maxd, 2e-3);
    ok &= report(js, "cross_render_alpha_max_abs", maxa, 2e-3);
    ok &= report(js, "cross_render_depth_max_abs_m", maxz, 2e-3);
    // rest pose must reproduce the canonical avatar (M = I)
    auto restB = boneMatrices(restWorld(s), restWorld(s));
    double mi = 0;
    for (int j = 0; j < s.J(); j++)
        for (int k = 0; k < 12; k++) mi = std::max(mi, std::fabs(restB[12 * j + k] - ((k == 0 || k == 5 || k == 10) ? 1.0 : 0.0)));
    ok &= report(js, "rest_pose_bone_identity_err", mi, 1e-6);
    if (!dumpDir.empty()) {
        fs::create_directories(dumpDir);
        std::vector<uint8_t> a8(3 * v.width * v.height), b8(a8.size());
        for (size_t i = 0; i < a8.size(); i++) {
            a8[i] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, rgb[i])) * 255);
            b8[i] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, ref[i])) * 255);
        }
        writePng(dumpDir + "/cross_kgs.png", a8.data(), v.width, v.height, 3);
        writePng(dumpDir + "/cross_reference.png", b8.data(), v.width, v.height, 3);
    }
    return ok;
}

// Contract readers: hashes, §1 quaternion test, npy/ply/avatar round trips.
static bool checkContract(json &js, const std::string &tmp) {
    bool ok = true;
    Quat q = {std::sqrt(0.5), 0, 0, std::sqrt(0.5)};
    double z[3] = {0, 0, 0};
    Mat34 M = quatToMat(q, z);
    ok &= report(js, "contract_quat_test_err", std::fabs(M[0] - 0) + std::fabs(M[4] - 1) + std::fabs(M[8] - 0), 1e-12);
    // hash cross-check against the Blender session's reader (Python implementation of §3)
    const char *blenderSkel = "/Users/semhfe/Documents/kineticgs/blender/toy_data/avatar_gray/skeleton.json";
    if (fs::exists(blenderSkel)) {
        bool same = true;
        try { readSkeleton(blenderSkel); } catch (const std::exception &e) { same = false; fprintf(stderr, "  %s\n", e.what()); }
        ok &= report(js, "contract_hash_matches_blender_toy", same ? 1 : 0, 1, false);
    }
    fs::create_directories(tmp);
    Rng R{1};
    Skeleton s = toySkeleton();
    Avatar a;
    a.skel = s;
    a.g = toyGaussians(s, 50, R);
    writeAvatar(tmp + "/rt_avatar", a);
    skeletonHashes(a.skel, a.skel.topology_id, a.skel.skeleton_id);
    Avatar b = readAvatar(tmp + "/rt_avatar");
    double e = 0;
    auto cmp = [&](const std::vector<float> &x, const std::vector<float> &y) {
        if (x.size() != y.size()) { e += 1; return; }
        for (size_t i = 0; i < x.size(); i++) e = std::max(e, (double)std::fabs(x[i] - y[i]));
    };
    cmp(a.g.means, b.g.means); cmp(a.g.scales, b.g.scales); cmp(a.g.quats, b.g.quats); cmp(a.g.f_dc, b.g.f_dc);
    cmp(a.g.f_rest, b.g.f_rest); cmp(a.g.opacities, b.g.opacities); cmp(a.g.skin_w, b.g.skin_w);
    if (a.g.skin_idx != b.g.skin_idx) e += 1;
    if (a.skel.topology_id != b.skel.topology_id || a.skel.skeleton_id != b.skel.skeleton_id) e += 1;
    ok &= report(js, "contract_avatar_roundtrip_err_all_fields", e, 0);
    return ok;
}

static int cmdCheck(const std::string &out) {
    json js;
    fprintf(stderr, "[check] contract\n");
    bool ok = checkContract(js, out.empty() ? "/tmp/kgs_check" : out);
    fprintf(stderr, "[check] LBS kernels vs double reference (finite differences)\n");
    ok &= checkLbs(js);
    fprintf(stderr, "[check] full pipeline gradients (finite differences through the GPU renderer)\n");
    ok &= checkPipeline(js, true);
    fprintf(stderr, "[check] (diagnostic, not gating) random per-pixel weights, low opacity\n");
    json diag;
    checkPipeline(diag, false);
    js["diagnostic_random_weights"] = diag;
    fprintf(stderr, "[check] kgs backward vs production backward (identity bones)\n");
    ok &= checkProductionBackward(js);
    fprintf(stderr, "[check] kgs render vs CPU-posed production render\n");
    ok &= checkCrossRender(js, out);
    js["all_pass"] = ok;
    if (!out.empty()) { fs::create_directories(out); std::ofstream(out + "/check.json") << js.dump(1) << "\n"; }
    fprintf(stderr, "[check] %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------- init from depth

// Back-project masked depth of a few frames to world points, skin them by bone
// proximity in the posed frame and move them to the canonical pose (M⁻¹).
static Gaussians initFromDepth(const Skeleton &s, const Views &v, const PoseStream &p, const std::vector<int> &frameIds,
                               int target, float sigma, Rng &R) {
    Gaussians g;
    g.restBases = 3;
    const int J = s.J(), HW = v.width * v.height;
    std::vector<std::array<double, 3>> pts;
    std::vector<std::array<float, 3>> cols;
    std::vector<int> owner;
    for (int fi : frameIds) {
        FrameData d = loadFrame(v, v.frames[fi]);
        for (int i = 0; i < HW; i++) {
            if (!d.mask[i] || d.depth[i] <= 0) continue;
            double zc = d.depth[i];
            double u = (i % v.width) + 0.5, vv = (i / v.width) + 0.5;
            double xc = (u - v.cx) * zc / v.fx, yc = -(vv - v.cy) * zc / v.fy;  // OpenGL camera: z = −depth
            double pc[3] = {xc, yc, -zc}, pw[3];
            for (int r = 0; r < 3; r++)
                pw[r] = v.world_from_camera[r * 4] * pc[0] + v.world_from_camera[r * 4 + 1] * pc[1] + v.world_from_camera[r * 4 + 2] * pc[2] + v.world_from_camera[r * 4 + 3];
            pts.push_back({pw[0], pw[1], pw[2]});
            cols.push_back({d.rgb[3 * i] / 255.f, d.rgb[3 * i + 1] / 255.f, d.rgb[3 * i + 2] / 255.f});
            owner.push_back(fi);
        }
    }
    if (pts.empty()) throw std::runtime_error("init: no masked depth");
    std::vector<size_t> order(pts.size());
    std::iota(order.begin(), order.end(), 0);
    for (size_t i = order.size(); i > 1; i--) std::swap(order[i - 1], order[(size_t)(R.u() * i) % i]);
    order.resize(std::min<size_t>(order.size(), (size_t)target));
    auto Grest = restWorld(s);
    // segments: joint j → each child c (bone carries joint j's transform); leaf joints get none
    for (size_t oi : order) {
        const auto &P = pts[oi];
        int fi = owner[oi];
        auto G = forwardKinematics(s, &p.local_rotations[(size_t)v.frames[fi].pose_index * J * 4],
                                   &p.root_translation[(size_t)v.frames[fi].pose_index * 3]);
        std::vector<std::pair<double, int>> dist;  // (distance, joint)
        for (int c = 1; c < J; c++) {
            int j = s.joints[c].parent;
            double a[3] = {G[j][3], G[j][7], G[j][11]}, b[3] = {G[c][3], G[c][7], G[c][11]};
            double ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, ap[3] = {P[0] - a[0], P[1] - a[1], P[2] - a[2]};
            double L2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            double t = L2 > 0 ? std::min(1.0, std::max(0.0, (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / L2)) : 0;
            double dx = ap[0] - t * ab[0], dy = ap[1] - t * ab[1], dz = ap[2] - t * ab[2];
            dist.push_back({std::sqrt(dx * dx + dy * dy + dz * dz), j});
        }
        // best distance per joint, top 4, Gaussian falloff relative to the nearest
        std::sort(dist.begin(), dist.end());
        std::vector<std::pair<double, int>> best;
        for (auto &d : dist) {
            bool seen = false;
            for (auto &b2 : best) seen |= b2.second == d.second;
            if (!seen) best.push_back(d);
            if (best.size() == 4) break;
        }
        double wsum = 0, w[4] = {0, 0, 0, 0};
        int ix[4] = {0, 0, 0, 0};
        for (size_t k = 0; k < best.size(); k++) {
            double dd = best[k].first - best[0].first;
            w[k] = std::exp(-dd * dd / (2.0 * sigma * sigma));
            ix[k] = best[k].second;
            wsum += w[k];
        }
        for (int k = 0; k < 4; k++) { w[k] /= wsum; if (w[k] < 1e-3) { w[k] = 0; ix[k] = 0; } }
        wsum = w[0] + w[1] + w[2] + w[3];
        Mat34 A{};
        for (int k = 0; k < 4; k++) {
            w[k] /= wsum;
            if (w[k] == 0) continue;
            Mat34 Mk = mul(G[ix[k]], invAffine(Grest[ix[k]]));
            for (int e = 0; e < 12; e++) A[e] += w[k] * Mk[e];
        }
        // blended A can be (near) singular, e.g. opposite rotations; reject ill-conditioned points
        double detA = A[0] * (A[5] * A[10] - A[6] * A[9]) - A[1] * (A[4] * A[10] - A[6] * A[8]) + A[2] * (A[4] * A[9] - A[5] * A[8]);
        if (!(detA > 0.2)) continue;
        Mat34 Ai = invAffine(A);
        for (int r = 0; r < 3; r++) g.means.push_back((float)(Ai[r * 4] * P[0] + Ai[r * 4 + 1] * P[1] + Ai[r * 4 + 2] * P[2] + Ai[r * 4 + 3]));
        for (int k = 0; k < 4; k++) { g.skin_idx.push_back(ix[k]); g.skin_w.push_back((float)w[k]); }
        for (int c = 0; c < 3; c++) g.f_dc.push_back((float)((cols[oi][c] - 0.5) / C0));
        for (int c = 0; c < 9; c++) g.f_rest.push_back(0.f);
        for (int c = 0; c < 3; c++) g.scales.push_back(std::log(0.01f));
        g.quats.insert(g.quats.end(), {1.f, 0.f, 0.f, 0.f});
        g.opacities.push_back(std::log(0.3f / 0.7f));
        g.N++;
    }
    return g;
}

// ---------------------------------------------------------------- train

static int cmdTrain(const std::string &viewsDir, const std::string &poseDir, const std::string &initDir,
                    const std::string &outDir, const std::string &gtDir, TrainConfig cfg, int testEvery,
                    int initFrames, int initPoints, bool perturbInit, const std::string &label) {
    auto t0 = std::chrono::steady_clock::now();
    Views v = readViews(viewsDir);
    PoseStream p = readPose(poseDir);
    Skeleton s = p.skel;
    Rng R{cfg.seed + 100};
    Gaussians init;
    if (!initDir.empty()) {
        Avatar a = readAvatar(initDir);
        if (a.skel.topology_id != s.topology_id) throw std::runtime_error("init avatar and pose stream topology_id differ (§3)");
        if (a.skel.skeleton_id != s.skeleton_id) {
            // §3 different character: local rotations copied, root mapped a_rest + s·(p − s_rest)
            auto chainLen = [](const Skeleton &k) {
                double L = 0;
                for (auto &n : k.scale_chain)
                    for (auto &J : k.joints)
                        if (J.name == n && J.parent >= 0) L += std::sqrt(J.rest_t[0] * J.rest_t[0] + J.rest_t[1] * J.rest_t[1] + J.rest_t[2] * J.rest_t[2]);
                return L;
            };
            double ls = chainLen(s), la = chainLen(a.skel);
            if (!(ls > 0 && la > 0)) throw std::runtime_error("§3 retarget needs non-empty scale_chain in both skeletons");
            double sc = la / ls;
            for (int t = 0; t < p.T; t++)
                for (int k = 0; k < 3; k++)
                    p.root_translation[(size_t)t * 3 + k] =
                        (float)(a.skel.joints[0].rest_t[k] + sc * (p.root_translation[(size_t)t * 3 + k] - s.joints[0].rest_t[k]));
            fprintf(stderr, "[kgs] skeleton_id differs: root retargeted (scale %.4f)\n", sc);
        }
        s = a.skel;  // the avatar's bone lengths
        init = a.g;
    }
    // frames: valid poses only; every testEvery-th valid frame held out
    std::vector<int> trainV, testV;
    for (size_t i = 0; i < v.frames.size(); i++) {
        int pi = v.frames[i].pose_index;
        if (pi < 0 || pi >= p.T) throw std::runtime_error("views: pose_index out of range");
        // §2/§9: the view and its pose row must come from the same depth frame
        if (v.frames[i].source_depth_index != p.source_depth_index[pi] || std::fabs(v.frames[i].time_s - p.times[pi]) > 1e-6)
            throw std::runtime_error("views: frame " + std::to_string(v.frames[i].index) + " does not match pose row " +
                                     std::to_string(pi) + " (source_depth_index/time_s)");
        if (!p.valid[pi]) continue;
        if (testEvery > 0 && (int)(trainV.size() + testV.size()) % testEvery == 0) testV.push_back((int)i);
        else trainV.push_back((int)i);
    }
    if (trainV.empty()) throw std::runtime_error("no valid training frames (check --test-every)");
    if (initDir.empty()) {
        std::vector<int> ids;
        for (int k = 0; k < initFrames; k++) ids.push_back(trainV[(size_t)k * trainV.size() / initFrames]);
        init = initFromDepth(s, v, p, ids, initPoints, 0.05f, R);
    }
    if (perturbInit) {  // parameter-recovery experiment: same N, corrupted start
        for (auto &x : init.means) x += (float)(0.01 * R.n());
        for (auto &x : init.scales) x += 0.3f;
        for (auto &x : init.f_dc) x = 0.f;
        for (auto &x : init.f_rest) x = 0.f;
        for (auto &x : init.opacities) x = 0.f;
    }
    std::string err = checkSkin(init, s.J());
    if (!err.empty()) throw std::runtime_error("init skin: " + err);
    KgsView kv = makeView(v);
    Trainer tr(s, init, kv, cfg);
    auto loadF = [&](int vi) {
        Frame F;
        F.view_index = vi;
        F.pose_index = v.frames[vi].pose_index;
        F.bones = posedBones(s, p, F.pose_index);
        FrameData d = loadFrame(v, v.frames[vi]);
        F.gt = gpu_empty({v.height, v.width, 3}, DType::UInt8);
        memcpy(F.gt.data_ptr(), d.rgb.data(), d.rgb.size());
        F.mask = gpu_empty({v.height, v.width}, DType::UInt8);
        memcpy(F.mask.data_ptr(), d.mask.data(), d.mask.size());
        F.mask_cpu = d.mask;
        for (auto m : d.mask) F.mask_count += m ? 1 : 0;
        F.depth = d.depth;
        return F;
    };
    for (int vi : trainV) { tr.train_ids.push_back((int)tr.frames.size()); tr.addFrame(loadF(vi)); }
    fprintf(stderr, "[kgs] %s: %zu train / %zu test frames, N0=%lld, J=%d\n", label.c_str(), trainV.size(), testV.size(),
            (long long)init.N, s.J());
    auto t1 = std::chrono::steady_clock::now();
    tr.train();
    auto t2 = std::chrono::steady_clock::now();

    Avatar out;
    out.skel = s;
    out.g = tr.download();
    writeAvatar(outDir, out);

    // evaluation on held-out poses (and train frames for reference)
    json js;
    js["label"] = label;
    js["iters"] = cfg.iters;
    js["N_init"] = init.N;
    js["N_final"] = out.g.N;
    js["train_seconds"] = std::chrono::duration<double>(t2 - t1).count();
    js["load_seconds"] = std::chrono::duration<double>(t1 - t0).count();
    js["train_frames"] = trainV.size();
    js["test_frames"] = testV.size();
    fs::create_directories(outDir + "/eval");
    auto evalSet = [&](const std::vector<int> &ids, const char *name, int dumpFirst) {
        std::vector<double> pf, pm, dz, iou, cov;
        int dumped = 0;
        for (int vi : ids) {
            FrameData d = loadFrame(v, v.frames[vi]);
            std::vector<float> rgb, alpha, depth;
            tr.render(posedBones(s, p, v.frames[vi].pose_index), rgb, &alpha, &depth);
            std::vector<uint8_t> mb(d.mask.size());
            for (size_t i = 0; i < mb.size(); i++) mb[i] = d.mask[i] ? 1 : 0;
            pf.push_back(psnr(rgb, d.rgb, nullptr));
            pm.push_back(psnr(rgb, d.rgb, &mb));
            double ae = 0, inter = 0, uni = 0;
            int64_t nz = 0, ntarget = 0;
            for (size_t i = 0; i < mb.size(); i++) {
                bool a = alpha[i] > 0.5f;
                inter += a && mb[i];
                uni += a || mb[i];
                if (mb[i] && d.depth[i] > 0) ntarget++;
                if (mb[i] && d.depth[i] > 0 && depth[i] > 0) { ae += std::fabs(depth[i] - d.depth[i]); nz++; }
            }
            dz.push_back(nz ? ae / nz : std::nan(""));
            cov.push_back(ntarget ? (double)nz / ntarget : std::nan(""));
            iou.push_back(uni > 0 ? inter / uni : 0);
            if (dumped < dumpFirst) {
                std::vector<uint8_t> side(6 * v.width * v.height);
                for (int y = 0; y < v.height; y++)
                    for (int x = 0; x < v.width; x++)
                        for (int c = 0; c < 3; c++) {
                            int i = y * v.width + x;
                            side[(y * 2 * v.width + x) * 3 + c] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, rgb[3 * i + c])) * 255);
                            side[(y * 2 * v.width + v.width + x) * 3 + c] = d.rgb[3 * i + c];
                        }
                char nm[64];
                snprintf(nm, sizeof(nm), "/eval/%s_%06d_render_vs_gt.png", name, v.frames[vi].index);
                writePng(outDir + nm, side.data(), 2 * v.width, v.height, 3);
                dumped++;
            }
        }
        auto mean = [](const std::vector<double> &x) { return x.empty() ? 0.0 : std::accumulate(x.begin(), x.end(), 0.0) / x.size(); };
        js[name] = {{"psnr_full_db", mean(pf)}, {"psnr_mask_db", mean(pm)}, {"depth_mae_m", mean(dz)}, {"depth_mae_definition", "mean over frames of MAE on pixels with mask, target depth > 0 and predicted alpha > 1e-3"},
                    {"depth_coverage", mean(cov)}, {"mask_iou", mean(iou)},
                    {"per_frame_psnr_mask_db", pm}};
        fprintf(stderr, "[eval] %s: PSNR full %.2f dB, mask %.2f dB, depth MAE %.4f m, IoU %.4f (n=%zu)\n", name, mean(pf),
                mean(pm), mean(dz), mean(iou), ids.size());
    };
    evalSet(testV, "test", 3);
    evalSet(trainV, "train", 1);

    if (!gtDir.empty()) {
        Avatar gt = readAvatar(gtDir);
        if (gt.g.N == out.g.N && !cfg.densify) {
            std::vector<double> pe, ce, oe, se;
            for (int64_t i = 0; i < gt.g.N; i++) {
                double d2 = 0;
                for (int k = 0; k < 3; k++) { double d = out.g.means[i * 3 + k] - gt.g.means[i * 3 + k]; d2 += d * d; }
                pe.push_back(std::sqrt(d2));
                for (int k = 0; k < 3; k++) {
                    ce.push_back(std::fabs(C0 * (out.g.f_dc[i * 3 + k] - gt.g.f_dc[i * 3 + k])));
                    se.push_back(std::fabs(out.g.scales[i * 3 + k] - gt.g.scales[i * 3 + k]));
                }
                auto sig = [](double x) { return 1 / (1 + std::exp(-x)); };
                oe.push_back(std::fabs(sig(out.g.opacities[i]) - sig(gt.g.opacities[i])));
            }
            auto med = [](std::vector<double> x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
            auto rms = [](const std::vector<double> &x) { double s2 = 0; for (double a : x) s2 += a * a; return std::sqrt(s2 / x.size()); };
            js["param_error"] = {{"pos_rmse_m", rms(pe)}, {"pos_median_m", med(pe)}, {"dc_color_mae", std::accumulate(ce.begin(), ce.end(), 0.0) / ce.size()},
                                 {"opacity_mae", std::accumulate(oe.begin(), oe.end(), 0.0) / oe.size()},
                                 {"log_scale_mae", std::accumulate(se.begin(), se.end(), 0.0) / se.size()}};
            // initial error for reference
            std::vector<double> pe0;
            for (int64_t i = 0; i < gt.g.N; i++) {
                double d2 = 0;
                for (int k = 0; k < 3; k++) { double d = init.means[i * 3 + k] - gt.g.means[i * 3 + k]; d2 += d * d; }
                pe0.push_back(std::sqrt(d2));
            }
            js["param_error_init"] = {{"pos_rmse_m", rms(pe0)}, {"pos_median_m", med(pe0)}};
            fprintf(stderr, "[eval] params: pos RMSE %.4f m (init %.4f), median %.4f m, dc color MAE %.4f, opacity MAE %.4f\n",
                    rms(pe), rms(pe0), med(pe), (double)js["param_error"]["dc_color_mae"], (double)js["param_error"]["opacity_mae"]);
        }
    }
    std::ofstream(outDir + "/eval/report.json") << js.dump(1) << "\n";
    return 0;
}

int main(int argc, char **argv) {
    CLI::App app{"kgs-avatar: KineticGS avatar (canonical Gaussians + LBS) on msplat"};
    app.require_subcommand(1);
    std::string out, views, pose, init, gt, label = "run";
    int T = 40, perBone = 2500, testEvery = 5, initFrames = 4, initPoints = 20000;
    uint64_t seed = 1;
    bool perturb = false, noDensify = false;
    TrainConfig cfg;
    auto *toy = app.add_subcommand("toy", "write a toy take (two-bone skeleton) in contract format");
    toy->add_option("--out", out)->required();
    toy->add_option("--frames", T);
    toy->add_option("--per-bone", perBone);
    toy->add_option("--seed", seed);
    auto *chk = app.add_subcommand("check", "gradient / cross-render / contract checks");
    chk->add_option("--out", out);
    auto *trn = app.add_subcommand("train", "train an avatar from views + pose");
    trn->add_option("--views", views)->required();
    trn->add_option("--pose", pose)->required();
    trn->add_option("--out", out)->required();
    trn->add_option("--init", init, "avatar/ folder to start from (default: back-projected depth)");
    trn->add_option("--gt-avatar", gt, "ground-truth avatar for parameter errors (toy)");
    trn->add_option("--label", label);
    trn->add_option("-n,--iters", cfg.iters);
    trn->add_option("--test-every", testEvery);
    trn->add_option("--init-frames", initFrames);
    trn->add_option("--init-points", initPoints);
    trn->add_flag("--perturb-init", perturb);
    trn->add_flag("--no-densify", noDensify);
    trn->add_option("--w-mask", cfg.w_mask);
    trn->add_option("--w-depth", cfg.w_depth);
    trn->add_option("--ssim-weight", cfg.ssim_weight);
    trn->add_option("--grad-thresh", cfg.grad_thresh);
    trn->add_option("--densify-until", cfg.densify_until);
    trn->add_option("--sh-interval", cfg.sh_interval);
    trn->add_option("--seed", cfg.seed);
    CLI11_PARSE(app, argc, argv);
    try {
        if (*toy) return cmdToy(out, T, perBone, seed);
        if (*chk) return cmdCheck(out);
        if (*trn) {
            cfg.densify = !noDensify;
            return cmdTrain(views, pose, init, out, gt, cfg, testEvery, initFrames, initPoints, perturb, label);
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "kgs-avatar: %s\n", e.what());
        return 2;
    }
    return 0;
}
