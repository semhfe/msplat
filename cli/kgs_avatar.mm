// kgs-avatar: KineticGS avatar tool (contract v1.2).
//   kgs-avatar toy   --out DIR                 toy take (§11): DIR/{avatar_gt,pose,views}
//   kgs-avatar check [--out DIR]               gradient + cross-render checks (exit 1 on failure)
//   kgs-avatar train --views DIR --pose DIR --out AVATAR_DIR [--init-mesh NAME_mhr/body_mesh] [options]
//   kgs-avatar render --avatar DIR --views DIR --pose DIR --out PREFIX --frames i,j,k [--repeat N]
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
#include <set>
#include <sstream>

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
    kgs_project_backward(kv, N, mp, cp, rest, deg, degUse, vxy, vcon, vcr, vca, zs, vmp, vcp, vdc, vrest);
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
    kgs_project_backward(kv, N, mp, cp, rest, 1, 1, vxy, vcon, vcr, vca, 10.f, vmp, vcp, vdc, vrest);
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

// §3.1 normative examples A/B/C, §3 validity and compatibility rules.
static Skeleton exampleA() {
    Skeleton s;
    const double r = std::sqrt(0.5);
    Joint a; a.name = "root"; a.parent = -1; a.rest_t[1] = 0.95; a.rest_q = {1, 0, 0, 0};
    Joint b; b.name = "spine"; b.parent = 0; b.rest_t[1] = 0.5; b.rest_q = {-r, 0, 0, -r};
    s.joints = {a, b};
    s.scale_chain = {"root", "spine"};
    return s;
}

static bool checkIds(json &js) {
    bool ok = true;
    auto hit = [&](const char *name, bool cond) { ok &= report(js, name, cond ? 1 : 0, 1, false); };
    Skeleton A = exampleA(), B = exampleA(), C = exampleA();
    B.joints[0].rest_t[0] = 0.95; B.joints[0].rest_t[1] = 0;
    C.joints[1].rest_q = {0.1234565, 0, 0, std::sqrt(1 - 0.1234565 * 0.1234565)};
    std::string ta, a2, a1, tb, b2, b1, tc, c2;
    skeletonHashes(A, ta, a2, &a1);
    skeletonHashes(B, tb, b2, &b1);
    skeletonHashes(C, tc, c2);
    hit("ids_3_1_A_topology", ta == "669c18488033448507ad12c096ead839ea3045eef7d29d30a772710852f1d648" && tb == ta);
    hit("ids_3_1_AB_v1_collision", a1 == "cd5f0a73e5f3336d8a156fdb374b4a7313e18f64d12306b80037498e3d32f3a5" && b1 == a1);
    hit("ids_3_1_A_v2", a2 == "682eabe998e9c898909e2306748d8836e49b45635a23479e2e8430c03ef96126");
    hit("ids_3_1_B_v2", b2 == "646312479173e0f08e68f97fa4db3c95e5126232659464add6f6c0c39a53b34c");
    hit("ids_3_1_C_topology", tc == "968c0c18e9f60b6353ffe95b9b8ab010353b0fae4b9cb08fb75c80fdc3078f91");
    hit("ids_3_1_C_v2", c2 == "7b0557d6be5bf021714dbeca5bdd152090dc0a59f98591e669a03eea9fd63140");
    // C read back from JSON text (the double literal of §3.1): parsing must not change the id
    {
        json j = json::parse(R"({"schema_version":1,"id_version":2,"units":"m","topology_id":"968c0c18e9f60b6353ffe95b9b8ab010353b0fae4b9cb08fb75c80fdc3078f91",
            "skeleton_id":"7b0557d6be5bf021714dbeca5bdd152090dc0a59f98591e669a03eea9fd63140","scale_chain":["root","spine"],
            "joints":[{"name":"root","parent":-1,"rest_translation":[0,0.95,0],"rest_rotation":[1,0,0,0]},
                      {"name":"spine","parent":0,"rest_translation":[0,0.5,0],"rest_rotation":[0.1234565,0,0,0.9923499849386556]}]})");
        std::string p = "/tmp/kgs_check_ids_C.json";
        std::ofstream(p) << j.dump();
        bool good = true;
        try { readSkeleton(p); } catch (const std::exception &e) { good = false; fprintf(stderr, "  C: %s\n", e.what()); }
        hit("ids_3_1_C_json_roundtrip", good);
        Skeleton C32 = C;
        for (auto &x : C32.joints[1].rest_q) x = (double)(float)x;
        std::string t32, s32;
        skeletonHashes(C32, t32, s32);
        hit("ids_3_1_C_float32_is_wrong_id", s32 == "4ca54648a0bc5e4a5e60a19f1bef5b97ebbca4474ec6af04f461a37d3781d52e");
    }
    hit("valid_A", skeletonError(A).empty() && scaleChainError(A).empty());
    const char *badNames[] = {"sp|ine", "sp\nine", "sp\rine", "", "root"};
    bool rej = true;
    for (const char *n : badNames) { Skeleton X = exampleA(); X.joints[1].name = n; rej &= !skeletonError(X).empty(); }
    { Skeleton X = exampleA(); X.joints[1].parent = -1; rej &= !skeletonError(X).empty(); }
    { Skeleton X = exampleA(); X.joints[1].parent = 1; rej &= !skeletonError(X).empty(); }
    { Skeleton X = exampleA(); X.joints[1].rest_t[0] = NAN; rej &= !skeletonError(X).empty(); }
    hit("validity_rejects_bad_skeletons", rej);
    { Skeleton X = exampleA(); X.scale_chain = {"spine"}; bool r1 = !scaleChainError(X).empty();
      X.scale_chain = {"root"}; bool r2 = !scaleChainError(X).empty();
      hit("scale_chain_validity", r1 && r2); }
    for (Skeleton *k : {&A, &B, &C}) skeletonHashes(*k, k->topology_id, k->skeleton_id);
    bool same = true;
    hit("compat_A_B_retarget", compatError(A, B, &same).empty() && !same);
    { Skeleton X = B; X.scale_chain = {"root"}; hit("compat_rejects_chain_mismatch", !compatError(A, X).empty()); }
    { Skeleton X = A; Joint h; h.name = "head"; h.parent = 1; h.rest_t[1] = 0.2; X.joints.push_back(h);
      skeletonHashes(X, X.topology_id, X.skeleton_id);
      hit("compat_rejects_joint_count", compatError(A, X).find("joint count") == 0); }
    hit("compat_rejects_topology", compatError(A, C) == "topology_id differs");
    return ok;
}

// Contract readers: hashes, §1 quaternion test, npy/ply/avatar round trips.
static bool checkContract(json &js, const std::string &tmp) {
    bool ok = checkIds(js);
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

// ---------------------------------------------------------------- engine-fix checks (2026-11-14)
// Targeted scenes for the three rasterizer/projection backward branches and the intersection
// capacity overflow (knowledge/23-gradyan-tanisal.md §3.7, knowledge/25-motor-duzeltme.md).
// Gaussians are centred on pixel centres; the loss is linear in the rendered image,
// L = sum w * rgb, over a few pixels. Reference = central differences through the GPU renderer.
//
// Acceptance per parameter group: |an - fd| <= floor + tol * max(|fd|, |an|), floor = float32
// FD resolution (4 ulp of pixel values summed over |w|, / 2h, times sqrt(entries)).
// Threshold crossings (alpha >= 1/255, sigma cut, 0.999 cap, output clamp) make L piecewise
// smooth: an entry whose difference quotient changes between h and h/2 beyond noise is not
// compared and is reported as inconclusive. This is a heuristic (curvature also triggers it), so
// every targeted scene names KEY groups that carry the fixed derivative: a key group must have no
// inconclusive entry and a signal |fd| >= 10 * floor, otherwise the scene fails.
struct FixScene {
    std::string name;
    Gaussians g;
    std::vector<float> rw;  // [H*W*3] loss weights (kgs runs); static runs use the mask rw != 0
    double h_means = 1e-3;
    std::set<std::string> keys;            // groups that must be resolved and carry signal
    std::set<std::string> static_report;   // groups reported but not gating on the static path
    bool adam_probe = false;               // static: SH position term must not see the Adam update
};

static void fixPlace(const Views &v, double j, double i, double Z, float out[3]) {
    // inverse of pix = f * Xc / Zc + c - 0.5 (identity world_from_camera: Xc = x, Yc = -y, Zc = -z)
    out[0] = (float)((j - v.cx + 0.5) * Z / v.fx);
    out[1] = (float)(-(i - v.cy + 0.5) * Z / v.fy);
    out[2] = (float)(-Z);
}

static void fixAdd(FixScene &s, const Views &v, double j, double i, double Z, double scale, double logit,
                   float r, float gg, float b) {
    float p[3];
    fixPlace(v, j, i, Z, p);
    Gaussians &g = s.g;
    for (int k = 0; k < 3; k++) { g.means.push_back(p[k]); g.scales.push_back((float)std::log(scale)); }
    g.quats.insert(g.quats.end(), {1.f, 0.f, 0.f, 0.f});
    g.f_dc.insert(g.f_dc.end(), {r, gg, b});
    for (int k = 0; k < 3 * g.restBases; k++) g.f_rest.push_back(0.f);
    g.opacities.push_back((float)logit);
    g.skin_idx.insert(g.skin_idx.end(), {0, 0, 0, 0});
    g.skin_w.insert(g.skin_w.end(), {1.f, 0.f, 0.f, 0.f});
    g.N++;
}

static unsigned fixDegree(int restBases) { return restBases >= 15 ? 3u : restBases >= 8 ? 2u : restBases >= 3 ? 1u : 0u; }

// One parameter group: analytic vs FD(h) with the FD(h/2) branch guard. Returns pass.
static bool fixCompare(json &jsc, const std::string &scene, const std::string &group, const std::vector<double> &an,
                       const std::vector<double> &f1, const std::vector<double> &f2, double res_h, double res_h2,
                       double tol, bool key, bool gating) {
    const int n = (int)an.size();
    double gmax = 0;
    for (double x : f1) gmax = std::max(gmax, std::fabs(x));  // from FD only (independent of the backward)
    double num = 0, nf = 0, na = 0, dot = 0;
    int excl = 0;
    json per = json::array();
    for (int i = 0; i < n; i++) {
        const bool branch = std::fabs(f1[i] - f2[i]) > 0.02 * std::max(std::fabs(f1[i]), std::fabs(f2[i])) + 1e-4 * gmax + 2.0 * res_h2;
        per.push_back({{"an", an[i]}, {"fd_h", f1[i]}, {"fd_h2", f2[i]}, {"inconclusive", branch}});
        if (branch) { excl++; continue; }
        num += (an[i] - f1[i]) * (an[i] - f1[i]); nf += f1[i] * f1[i]; na += an[i] * an[i]; dot += an[i] * f1[i];
    }
    const int inc = n - excl;
    const double err = std::sqrt(num), floor_ = res_h * std::sqrt((double)std::max(inc, 1));
    const double allowed = floor_ + tol * std::max(std::sqrt(nf), std::sqrt(na));
    const double cosv = dot / std::sqrt(std::max(na * nf, 1e-30));
    bool ok = err <= allowed && excl * 2 <= n;
    bool signal = std::sqrt(nf) >= 10.0 * floor_;
    if (key) ok = ok && excl == 0 && signal;
    const char *status = !ok ? "FAIL" : excl ? "pass_partial" : "PASS";
    fprintf(stderr, "  %-22s %-10s err %.2e allowed %.2e (floor %.2e) cos %.6f |an| %.3e |fd| %.3e inconcl %d/%d%s %s%s\n",
            scene.c_str(), group.c_str(), err, allowed, floor_, cosv, std::sqrt(na), std::sqrt(nf), excl, n,
            key ? " KEY" : "", gating ? status : "report", (gating && !ok) ? "" : "");
    jsc[group] = {{"abs_err", err}, {"allowed", allowed}, {"fd_resolution_floor", floor_}, {"tol", tol}, {"cos", cosv},
                  {"norm_an", std::sqrt(na)}, {"norm_fd", std::sqrt(nf)}, {"inconclusive", excl}, {"entries", n},
                  {"key", key}, {"signal_ok", signal}, {"gating", gating}, {"status", gating ? status : "report"},
                  {"entries_detail", per}};
    return gating ? ok : true;
}

static double fixWeightSum(const std::vector<float> &w) { double s = 0; for (float x : w) s += std::fabs(x); return s; }
static double fixRes(double wsum, double h) { return 4.0 * 5.96e-8 * wsum / (2.0 * h); }

struct FixGroup { const char *name; std::vector<float> *p; int width; double h; };

static std::vector<FixGroup> fixGroups(Gaussians &g, const FixScene &sc) {
    return {{"means", &g.means, 3, sc.h_means}, {"log_scales", &g.scales, 3, 1e-3}, {"f_dc", &g.f_dc, 3, 1e-2},
            {"f_rest", &g.f_rest, 3 * g.restBases, 1e-2}, {"opacity", &g.opacities, 1, 1e-2}};
}

// Avatar (kgs) path: LBS (identity bone) + kgs projection + monolithic rasterizer.
static bool fixGradScene(json &js, const FixScene &sc, const Views &v, const KgsView &kv, double tol) {
    const int N = (int)sc.g.N, HW = v.width * v.height, K = sc.g.restBases;
    const unsigned deg = fixDegree(K), degUse = deg;
    const float zs = 10.f;
    float bgv[3] = {0.1f, 0.2f, 0.3f};
    MTensor bg = gcopy(std::vector<float>(bgv, bgv + 3), {3});
    std::vector<float> idb = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    MTensor b = gcopy(idb, {1, 12});
    MTensor trw = gcopy(sc.rw, {v.height, v.width, 3});
    auto evalL = [&](const Gaussians &gg) {
        MTensor m = gcopy(gg.means, {N, 3}), s = gcopy(gg.scales, {N, 3}), q = gcopy(gg.quats, {N, 4});
        MTensor dc = gcopy(gg.f_dc, {N, 3}), rest = gcopy(gg.f_rest, {N, K, 3}), op = gcopy(gg.opacities, {N});
        MTensor si = gcopyi(gg.skin_idx, {N, 4}), sw = gcopy(gg.skin_w, {N, 4});
        MTensor mp = gpu_zeros({N, 3}, DType::Float32), cp = gpu_zeros({N, 6}, DType::Float32);
        kgs_lbs_forward(N, m, s, q, si, sw, b, mp, cp);
        MTensor &img = kgs_avatar_forward(kv, 0, N, mp, cp, op, dc, rest, deg, degUse, bg, zs);
        msplat_gpu_sync();
        double L = 0;
        for (int i = 0; i < 3 * HW; i++) if (sc.rw[i] != 0.f) L += (double)sc.rw[i] * img.data<float>()[i];
        return L;
    };
    Gaussians g = sc.g;
    MTensor m = gcopy(g.means, {N, 3}), s = gcopy(g.scales, {N, 3}), q = gcopy(g.quats, {N, 4});
    MTensor dc = gcopy(g.f_dc, {N, 3}), rest = gcopy(g.f_rest, {N, K, 3}), op = gcopy(g.opacities, {N});
    MTensor si = gcopyi(g.skin_idx, {N, 4}), sw = gcopy(g.skin_w, {N, 4});
    MTensor mp = gpu_zeros({N, 3}, DType::Float32), cp = gpu_zeros({N, 6}, DType::Float32);
    MTensor vxy = gpu_zeros({N, 2}, DType::Float32), vcon = gpu_zeros({N, 3}, DType::Float32), vop = gpu_zeros({N}, DType::Float32);
    MTensor vcr = gpu_zeros({N, 3}, DType::Float32), vca = gpu_zeros({N, 3}, DType::Float32);
    MTensor vmp = gpu_zeros({N, 3}, DType::Float32), vcp = gpu_zeros({N, 6}, DType::Float32);
    MTensor vdc = gpu_zeros({N, 3}, DType::Float32), vrest = gpu_zeros({N, K, 3}, DType::Float32);
    MTensor gm = gpu_zeros({N, 3}, DType::Float32), gs = gpu_zeros({N, 3}, DType::Float32), gq = gpu_zeros({N, 4}, DType::Float32);
    kgs_lbs_forward(N, m, s, q, si, sw, b, mp, cp);
    kgs_avatar_forward(kv, 0, N, mp, cp, op, dc, rest, deg, degUse, bg, zs);
    kgs_raster_backward(bg, trw, vxy, vcon, vcr, vop);
    kgs_project_backward(kv, N, mp, cp, rest, deg, degUse, vxy, vcon, vcr, vca, zs, vmp, vcp, vdc, vrest);
    kgs_lbs_backward(N, m, s, q, si, sw, b, vmp, vcp, gm, gs, gq, nullptr);
    msplat_gpu_sync();
    MTensor *grads[5] = {&gm, &gs, &vdc, &vrest, &vop};
    const double wsum = fixWeightSum(sc.rw);
    bool ok = true;
    json jsc;
    auto groups = fixGroups(g, sc);
    for (size_t k = 0; k < groups.size(); k++) {
        auto &G = groups[k];
        const int n = N * G.width;
        std::vector<double> f1(n), f2(n), an(n);
        for (int i = 0; i < n; i++) {
            auto fd = [&](double h) {
                float keep = (*G.p)[i];
                (*G.p)[i] = keep + (float)h; double lp = evalL(g);
                (*G.p)[i] = keep - (float)h; double lm = evalL(g);
                (*G.p)[i] = keep;
                return (lp - lm) / ((double)(keep + (float)h) - (double)(keep - (float)h));
            };
            f1[i] = fd(G.h); f2[i] = fd(0.5 * G.h); an[i] = grads[k]->data<float>()[i];
        }
        ok &= fixCompare(jsc, sc.name + " [kgs]", G.name, an, f1, f2, fixRes(wsum, G.h), fixRes(wsum, 0.5 * G.h), tol,
                         sc.keys.count(G.name) > 0, true);
    }
    js["fix_kgs_" + sc.name] = jsc;
    return ok;
}

// Static path: production msplat_train_step (all learning rates 0) with an L1-only loss against
// gt = 0 on a mask. The loss gradient image (dumped v_rendered) is constant there, so the
// reference is FD of sum(v_rendered * msplat_render). mode: "mono" (>= 400 tiles, monolithic),
// "chunked" (< 400 tiles), "groups" (fixed intersection buffers small enough to force tile groups).
static bool fixStaticScene(json &js, const FixScene &sc, const Views &v, const KgsView &kv, double tol,
                           const std::string &mode, const std::string &dumpDir) {
    const int N = (int)sc.g.N, H = v.height, W = v.width, HW = W * H, K = sc.g.restBases;
    const unsigned deg = fixDegree(K);
    float bgv[3] = {0.1f, 0.2f, 0.3f};
    MTensor bg = gcopy(std::vector<float>(bgv, bgv + 3), {3});
    MTensor gt = gpu_zeros({H, W, 3}, DType::UInt8);
    MTensor mask = gpu_zeros({H, W}, DType::UInt8);
    int64_t nmask = 0;
    for (int i = 0; i < HW; i++)
        if (sc.rw[3 * i] != 0.f || sc.rw[3 * i + 1] != 0.f || sc.rw[3 * i + 2] != 0.f) { mask.data<uint8_t>()[i] = 255; nmask++; }
    MTensor win = gpu_zeros({11, 11}, DType::Float32);
    MTensor vm = kv.viewmat, pm = kv.projmat;
    float cam[3] = {kv.cam_pos[0], kv.cam_pos[1], kv.cam_pos[2]};
    auto tb = std::make_tuple((W + 15) / 16, (H + 15) / 16, 1);
    if (mode == "groups") msplat_set_isect_budget(64, 64);
    uint64_t st0 = 0, gr0 = 0, st1 = 0, gr1 = 0; uint32_t mx = 0;
    msplat_isect_group_stats(&st0, &gr0, &mx);
    auto step = [&](const Gaussians &gg, float rest_lr, std::vector<float> *v_mean, std::vector<float> *v_scale,
                    std::vector<float> *v_op, std::vector<float> *v_dc, std::vector<float> *v_rest, std::vector<float> *v_rend) {
        MTensor m = gcopy(gg.means, {N, 3}), s = gcopy(gg.scales, {N, 3}), q = gcopy(gg.quats, {N, 4});
        MTensor dc = gcopy(gg.f_dc, {N, 3}), rest = gcopy(gg.f_rest, {N, K, 3}), op = gcopy(gg.opacities, {N});
        MTensor P[6] = {m, s, q, dc, rest, op}, EA[6], EAS[6];
        for (int k = 0; k < 6; k++) { EA[k] = gpu_zeros(P[k].shape(), DType::Float32); EAS[k] = gpu_zeros(P[k].shape(), DType::Float32); }
        float ss[6] = {0, 0, 0, 0, rest_lr, 0}, bc[6] = {1, 1, 1, 1, 1, 1};
        msplat_train_step(N, m, s, 1.0f, q, vm, pm, kv.fx, kv.fy, kv.cx, kv.cy, H, W, tb, 0.01f, deg, deg, cam, dc, rest, op,
                          bg, gt, mask, 1, win, 0.0f, 1.0f / (3.0f * (float)std::max<int64_t>(nmask, 1)), K, 6, P, EA, EAS, ss, bc,
                          0.9f, 0.999f, 1e-15f, 0.f, 0.f, 1.f);
        msplat_gpu_sync();
        fs::create_directories(dumpDir);
        msplat_dump_step_buffers(dumpDir.c_str());
        auto rd = [&](const char *name, size_t n) {
            std::vector<float> x(n);
            FILE *f = fopen((dumpDir + "/" + name + ".bin").c_str(), "rb");
            if (!f || fread(x.data(), 4, n, f) != n) throw std::runtime_error(std::string("dump read ") + name);
            fclose(f);
            return x;
        };
        if (v_mean) *v_mean = rd("v_mean3d", 3 * N);
        if (v_scale) *v_scale = rd("v_scale", 3 * N);
        if (v_op) *v_op = rd("v_opacity", N);
        if (v_rend) *v_rend = rd("v_rendered", 3 * HW);
        if (v_dc) { v_dc->resize(3 * N); for (int i = 0; i < 3 * N; i++) (*v_dc)[i] = EA[3].data<float>()[i] / 0.1f; }
        if (v_rest) { v_rest->resize(3 * K * N); for (int i = 0; i < 3 * K * N; i++) (*v_rest)[i] = EA[4].data<float>()[i] / 0.1f; }
    };
    std::vector<float> gmn, gsc, gop, gdc, grs, vr;
    Gaussians g = sc.g;
    step(g, 0.f, &gmn, &gsc, &gop, &gdc, &grs, &vr);
    msplat_isect_group_stats(&st1, &gr1, &mx);
    auto evalL = [&](const Gaussians &gg) {
        MTensor m = gcopy(gg.means, {N, 3}), s = gcopy(gg.scales, {N, 3}), q = gcopy(gg.quats, {N, 4});
        MTensor dc = gcopy(gg.f_dc, {N, 3}), rest = gcopy(gg.f_rest, {N, K, 3}), op = gcopy(gg.opacities, {N});
        MTensor img = msplat_render(N, m, s, 1.0f, q, vm, pm, kv.fx, kv.fy, kv.cx, kv.cy, H, W, tb, 0.01f, deg, deg, cam,
                                    dc, rest, op, bg);
        msplat_gpu_sync();
        double L = 0;
        for (int i = 0; i < 3 * HW; i++) if (vr[i] != 0.f) L += (double)vr[i] * img.data<float>()[i];
        return L;
    };
    double wsum = fixWeightSum(vr);
    bool ok = true;
    json jsc;
    const std::string tag = sc.name + " [static " + mode + "]";
    jsc["mask_pixels"] = nmask;
    if (mode == "groups") {
        const uint64_t groups = gr1 - gr0, steps = st1 - st0;
        jsc["tile_groups"] = groups; jsc["steps"] = steps;
        fprintf(stderr, "  %-22s tile groups in the step: %llu\n", tag.c_str(), (unsigned long long)groups);
        ok &= steps == 1 && groups >= 2;
    }
    std::vector<float> *grads[5] = {&gmn, &gsc, &gdc, &grs, &gop};
    auto groups = fixGroups(g, sc);
    for (size_t k = 0; k < groups.size(); k++) {
        auto &G = groups[k];
        const int n = N * G.width;
        std::vector<double> f1(n), f2(n), an(n);
        for (int i = 0; i < n; i++) {
            auto fd = [&](double h) {
                float keep = (*G.p)[i];
                (*G.p)[i] = keep + (float)h; double lp = evalL(g);
                (*G.p)[i] = keep - (float)h; double lm = evalL(g);
                (*G.p)[i] = keep;
                return (lp - lm) / ((double)(keep + (float)h) - (double)(keep - (float)h));
            };
            f1[i] = fd(G.h); f2[i] = fd(0.5 * G.h); an[i] = (*grads[k])[i];
        }
        const bool gating = !sc.static_report.count(G.name);
        ok &= fixCompare(jsc, tag, G.name, an, f1, f2, fixRes(wsum, G.h), fixRes(wsum, 0.5 * G.h), tol,
                         gating && sc.keys.count(G.name) > 0, gating);
    }
    if (sc.adam_probe) {
        // same step with a non-zero rest-coefficient learning rate: the fused SH position term must
        // read the coefficients before their in-kernel Adam update, so v_mean3d must not change
        std::vector<float> gmn2;
        step(sc.g, 1e-1f, &gmn2, nullptr, nullptr, nullptr, nullptr, nullptr);
        double num = 0, den = 0;
        for (int i = 0; i < 3 * N; i++) { num += (gmn2[i] - gmn[i]) * (gmn2[i] - gmn[i]); den += (double)gmn[i] * gmn[i]; }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        fprintf(stderr, "  %-22s adam-order probe: rel change of v_mean3d with rest lr 0.1: %.3e\n", tag.c_str(), rel);
        jsc["adam_order_probe_rel_change"] = rel;
        ok &= rel <= 1e-6;
    }
    if (mode == "groups") msplat_set_isect_budget(0, 0);
    jsc["pass"] = ok;
    js["fix_static_" + mode + "_" + sc.name] = jsc;
    return ok;
}

static bool checkFixCapacity(json &js) {
    // G0: small, one tile near the top-left; G1: large, ~180 tiles around the centre. Capacity
    // 2 * 48 = 96 slots; every non-empty tile pads to >= 32 slots, so G0's tile and the first two
    // of G1's tiles fit and the rest are dropped (row-major order: G0's tile comes first). The
    // exact total (~180 one-entry lists) exceeds 96, so unclamped tile ranges would end past the
    // packed buffers (the out-of-bounds read this fix closes).
    Views v = toyCamera("");
    KgsView kv = makeView(v);
    FixScene sc;
    sc.g.restBases = 3;
    fixAdd(sc, v, 40, 40, 2.0, 0.005, 2.0, 0.6f, 0.4f, 0.2f);
    fixAdd(sc, v, 256, 212, 2.25, 0.2, 1.5, 0.2f, 0.1f, 0.0f);
    const int N = 2, W = v.width, HW = v.width * v.height;
    Gaussians &g = sc.g;
    std::vector<float> idb = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    MTensor b = gcopy(idb, {1, 12});
    MTensor m = gcopy(g.means, {N, 3}), s = gcopy(g.scales, {N, 3}), q = gcopy(g.quats, {N, 4});
    MTensor dc = gcopy(g.f_dc, {N, 3}), rest = gcopy(g.f_rest, {N, 3, 3}), op = gcopy(g.opacities, {N});
    MTensor si = gcopyi(g.skin_idx, {N, 4}), sw = gcopy(g.skin_w, {N, 4});
    MTensor mp = gpu_zeros({N, 3}, DType::Float32), cp = gpu_zeros({N, 6}, DType::Float32);
    float bgv[3] = {0.1f, 0.2f, 0.3f};
    MTensor bg = gcopy(std::vector<float>(bgv, bgv + 3), {3});
    msplat_gpu_sync();
    const KgsIsectStats before = kgs_isect_stats();
    kgs_set_capacity_multiplier(48);
    kgs_lbs_forward(N, m, s, q, si, sw, b, mp, cp);
    MTensor &img = kgs_avatar_forward(kv, 0, N, mp, cp, op, dc, rest, 1, 1, bg, 10.f);
    msplat_gpu_sync();
    const KgsIsectStats st = kgs_isect_stats();
    bool finite = true;
    for (int i = 0; i < 3 * HW; i++) finite &= std::isfinite(img.data<float>()[i]);
    auto px = [&](int j, int i, int c) { return img.data<float>()[3 * (i * W + j) + c]; };
    double kept = 0, dropped = 0;
    for (int c = 0; c < 3; c++) { kept = std::max(kept, (double)std::fabs(px(40, 40, c) - bgv[c])); dropped = std::max(dropped, (double)std::fabs(px(256, 212, c) - bgv[c])); }
    MTensor vxy = gpu_zeros({N, 2}, DType::Float32), vcon = gpu_zeros({N, 3}, DType::Float32), vop = gpu_zeros({N}, DType::Float32);
    MTensor vcr = gpu_zeros({N, 3}, DType::Float32);
    std::vector<float> ones(3 * HW, 1.f);
    MTensor tw = gcopy(ones, {v.height, v.width, 3});
    kgs_raster_backward(bg, tw, vxy, vcon, vcr, vop);
    msplat_gpu_sync();
    bool gfinite = true;
    for (int i = 0; i < N; i++) {
        gfinite &= std::isfinite(vop.data<float>()[i]);
        for (int k = 0; k < 2; k++) gfinite &= std::isfinite(vxy.data<float>()[2 * i + k]);
        for (int k = 0; k < 3; k++) gfinite &= std::isfinite(vcr.data<float>()[3 * i + k]) && std::isfinite(vcon.data<float>()[3 * i + k]);
    }
    const uint32_t ndrop = st.dropped_tiles - before.dropped_tiles;
    fprintf(stderr, "  capacity %lld, max tile range end %lld, dropped tiles %u (isect %u); kept-tile |px-bg| %.3g, "
            "dropped-tile |px-bg| %.3g, G0 dL/dcolor %.3g\n", (long long)st.capacity, (long long)st.max_range_end, ndrop,
            st.dropped_isect - before.dropped_isect, kept, dropped, (double)vcr.data<float>()[0]);
    bool ok = report(js, "fix_capacity_range_end_minus_capacity", (double)(st.max_range_end - st.capacity), 0.0);
    ok &= report(js, "fix_capacity_dropped_tiles_flagged", ndrop, 1, false);
    ok &= report(js, "fix_capacity_image_finite", finite ? 1 : 0, 1, false);
    ok &= report(js, "fix_capacity_grad_finite", gfinite ? 1 : 0, 1, false);
    ok &= report(js, "fix_capacity_kept_tile_rendered_abs", kept, 0.05, false);
    ok &= report(js, "fix_capacity_dropped_tile_is_background_abs", dropped, 0.0);
    ok &= report(js, "fix_capacity_kept_gaussian_color_grad_abs", std::fabs(vcr.data<float>()[0]), 1e-3, false);
    kgs_set_capacity_multiplier(4096);  // same scene with room: nothing dropped
    kgs_avatar_forward(kv, 0, N, mp, cp, op, dc, rest, 1, 1, bg, 10.f);
    msplat_gpu_sync();
    const KgsIsectStats st2 = kgs_isect_stats();
    ok &= report(js, "fix_capacity_roomy_dropped", (double)(st2.dropped_tiles - st.dropped_tiles), 0.0);
    ok &= report(js, "fix_capacity_roomy_centre_rendered_abs", std::fabs(img.data<float>()[3 * (212 * W + 256)] - bgv[0]), 0.01, false);
    kgs_set_capacity_multiplier(48);
    return ok;
}

// Scenes on the given camera (pixel coordinates relative to the image centre).
static std::vector<FixScene> fixScenes(const Views &v) {
    const int W = v.width, HW = v.width * v.height, cj = v.width / 2, ci = v.height / 2;
    std::vector<FixScene> out;
    auto centreW = [&](FixScene &s, int j, int i) { s.rw.assign(3 * HW, 0.f); for (int c = 0; c < 3; c++) s.rw[3 * (i * W + j) + c] = 1.f + 0.5f * c; };
    auto windowW = [&](FixScene &s, uint64_t seed) {
        Rng R{seed};
        s.rw.assign(3 * HW, 0.f);
        for (int di = -3; di <= 3; di++) for (int dj = -3; dj <= 3; dj++)
            for (int c = 0; c < 3; c++) s.rw[3 * ((ci + di) * W + cj + dj) + c] = (float)R.r(0.2, 1);
    };
    // (a) alpha cap: capped Gaussian (sigmoid(12) * ~1 > 0.999) in front / behind; control logit 6.5
    for (int variant = 0; variant < 4; variant++) {
        FixScene s;
        s.g.restBases = 3;
        const bool back = variant & 1, control = variant & 2;
        const double capLogit = control ? 6.5 : 12.0;
        s.name = std::string(back ? "clampback" : "clamp") + (control ? "_ctrl" : "");
        if (!back) {
            fixAdd(s, v, cj, ci, 2.20, 0.003, capLogit, 0.3f, -0.2f, 0.1f);
            fixAdd(s, v, cj, ci, 2.35, 0.02, 1.0, -0.4f, 0.2f, 0.3f);
        } else {
            fixAdd(s, v, cj, ci, 2.20, 0.02, 1.0, -0.4f, 0.2f, 0.3f);
            fixAdd(s, v, cj, ci, 2.35, 0.003, capLogit, 0.3f, -0.2f, 0.1f);
        }
        s.h_means = 1e-4;  // 0.016 px: keeps the capped pixel capped (sigma ~ 2e-4)
        if (!control) s.keys = back ? std::set<std::string>{"f_dc", "opacity"} : std::set<std::string>{"f_dc"};
        centreW(s, cj, ci);
        out.push_back(s);
    }
    // (b) saturated output (colour ~ 2.2 > 1) and control (dc = 1)
    for (int control = 0; control < 2; control++) {
        FixScene s;
        s.g.restBases = 3;
        s.name = control ? "sat_ctrl" : "sat";
        const float d = control ? 1.f : 6.f;
        fixAdd(s, v, cj, ci, 2.20, 0.01, 1.4, d, d, d);
        fixAdd(s, v, cj + 2, ci - 1, 2.35, 0.02, 1.0, 0.5f * d, 0.5f * d, 0.5f * d);
        windowW(s, 31);
        s.h_means = 1e-4;  // fewer pixels cross the saturation kink
        if (!control) s.keys = {"f_dc", "opacity"};
        s.static_report = {"means"};  // production project_pix_vjp drops the w row (23 §3.6): not this fix
        out.push_back(s);
    }
    // (c) SH view direction -> position, degree 1 at the image centre and degree 3 off-centre;
    // centre-pixel weight: the screen-space term vanishes at the peak, the SH term remains
    for (int variant = 0; variant < 3; variant++) {
        FixScene s;
        const bool control = variant == 1, d3 = variant == 2;
        s.g.restBases = d3 ? 15 : 3;
        s.name = d3 ? "sh3" : control ? "sh_ctrl" : "sh";
        // degree 3: off-centre (general view direction), on a tile corner so its footprint spans
        // several tiles (>= 2 tile groups in the "groups" mode)
        const int off = v.width >= 256 ? 64 : 16;
        const int j = d3 ? 16 * ((cj + off) / 16) : cj, i = d3 ? 16 * ((ci - off) / 16) : ci;
        fixAdd(s, v, j, i, 2.0, 0.01, 1.5, 0.f, 0.f, 0.f);
        if (!control) {
            Rng R{d3 ? 77ull : 55ull};
            for (auto &x : s.g.f_rest) x = (float)R.r(-0.8, 0.8);
            s.keys = {"means"};
        }
        s.adam_probe = d3;
        centreW(s, j, i);
        out.push_back(s);
    }
    return out;
}

static bool checkFix(json &js, const std::string &dumpDir) {
    bool ok = true;
    kgs_set_capacity_multiplier(4096);  // N <= 2: the legacy N*48 cannot hold the >= 32-slot tile lists
    {
        Views v = toyCamera("");
        KgsView kv = makeView(v);
        fprintf(stderr, "[check-fix] avatar (kgs) path, 512x424, monolithic rasterizer\n");
        for (auto &s : fixScenes(v)) ok &= fixGradScene(js, s, v, kv, 2e-2);
        fprintf(stderr, "[check-fix] static path, 512x424, monolithic rasterizer\n");
        for (auto &s : fixScenes(v)) ok &= fixStaticScene(js, s, v, kv, 2e-2, "mono", dumpDir);
        fprintf(stderr, "[check-fix] static path, 512x424, fixed intersection buffers (64 key / 64 output slots: tile groups)\n");
        for (auto &s : fixScenes(v)) ok &= fixStaticScene(js, s, v, kv, 2e-2, "groups", dumpDir);
    }
    {
        Views v = toyCamera("");
        v.width = 128; v.height = 128; v.fx = 91.4; v.fy = 91.4; v.cx = 64.3; v.cy = 63.6;  // 64 tiles < 400: chunked
        KgsView kv = makeView(v);
        fprintf(stderr, "[check-fix] static path, 128x128 (64 tiles), chunked rasterizer\n");
        for (auto &s : fixScenes(v)) ok &= fixStaticScene(js, s, v, kv, 2e-2, "chunked", dumpDir);
    }
    kgs_set_capacity_multiplier(48);
    fprintf(stderr, "[check-fix] intersection capacity overflow (avatar path)\n");
    ok &= checkFixCapacity(js);
    return ok;
}

static int cmdCheckFix(const std::string &out) {
    json js;
    const std::string dump = (out.empty() ? std::string("/tmp/kgs_check_fix") : out) + "/dump";
    bool ok = checkFix(js, dump);
    js["all_pass"] = ok;
    if (!out.empty()) { fs::create_directories(out); std::ofstream(out + "/check_fix.json") << js.dump(1) << "\n"; }
    fprintf(stderr, "[check-fix] %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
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
    fprintf(stderr, "[check] engine fixes: alpha cap, saturate, SH view direction, capacity overflow\n");
    ok &= checkFix(js, (out.empty() ? std::string("/tmp/kgs_check") : out) + "/fix_dump");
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
    auto Grest = restWorld(s);
    // segments: joint j → each child c (bone carries joint j's transform); leaf joints get none
    for (size_t oi : order) {
        if (g.N >= target) break;  // refill: rejected points are replaced by the next shuffled ones (N0 = target)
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

// ---------------------------------------------------------------- init from the §5.1 body mesh

// §5.1 4-influence rule: merge repeated joints, top 4 by weight (ties: lower index), renormalise, pad 0/0.
static void reduce4(std::vector<std::pair<int, double>> acc, int32_t *ix, float *w) {
    std::sort(acc.begin(), acc.end(), [](auto &a, auto &b) { return a.first < b.first; });
    std::vector<std::pair<int, double>> m;
    for (auto &e : acc) {
        if (!(e.second > 0)) continue;
        if (!m.empty() && m.back().first == e.first) m.back().second += e.second;
        else m.push_back(e);
    }
    std::stable_sort(m.begin(), m.end(), [](auto &a, auto &b) { return a.second > b.second; });  // ties keep lower index
    if (m.size() > 4) m.resize(4);
    double sum = 0;
    for (auto &e : m) sum += e.second;
    if (!(sum > 0)) throw std::runtime_error("init-mesh: vertex without positive skin weight");
    for (int k = 0; k < 4; k++) {
        ix[k] = k < (int)m.size() ? m[k].first : 0;
        w[k] = k < (int)m.size() ? (float)(m[k].second / sum) : 0.f;
    }
}

// Gaussians sampled on the MHR helper mesh (area-weighted, uniform barycentric), skin = barycentric blend of
// the vertex weights (§5.1 rule), flat discs tangent to the surface, colour from visible training views.
static Gaussians initFromMesh(const Skeleton &s, const std::string &dir, const Views &v, const PoseStream &p,
                              const std::vector<int> &colorFrames, int target, float opacity0, double sigmaScale, json &info, Rng &R) {
    Skeleton ms = readSkeleton(dir + "/skeleton.json");
    std::ifstream mf(dir + "/mesh.json");
    if (!mf) throw std::runtime_error("init-mesh: no mesh.json in " + dir);
    json mj = json::parse(mf);
    if (mj.value("schema_version", 0) != 1) throw std::runtime_error("init-mesh: mesh.json schema_version != 1");
    if (mj.value("skeleton_id", std::string()) != ms.skeleton_id)
        throw std::runtime_error("init-mesh: mesh.json skeleton_id != v2 id of body_mesh/skeleton.json (§5.1)");
    if (ms.skeleton_id != s.skeleton_id)
        throw std::runtime_error("init-mesh: body mesh skeleton_id != pose stream skeleton_id (fit the take with --shape-from)");
    // consumer gate (Codex avatar-baglama-2 #1): body_mesh.py's sampled-Gaussian skin error must be measured and <= 10 mm
    {
        const json &gs = mj.value("diagnostics", json::object()).value("gaussian_sample_skin", json());
        if (!gs.is_object() || !gs.contains("max_m") || !(gs["max_m"].get<double>() <= 0.010))
            throw std::runtime_error("init-mesh: mesh.json diagnostics.gaussian_sample_skin.max_m missing or > 10 mm");
        if (mj.value("rebind_threshold_m", 0.0) != 0.010 || !(mj.value("rebind_error_max_m", 1.0) <= 0.010))
            throw std::runtime_error("init-mesh: §5.1 gate rebind_error_max_m missing or > 10 mm");
    }
    Npy Vn = readNpy(dir + "/rest_vertices.npy"), Fn = readNpy(dir + "/faces.npy");
    Npy SI = readNpy(dir + "/skin_indices.npy"), SW = readNpy(dir + "/skin_weights.npy");
    if (Vn.descr != "<f4" || Fn.descr != "<i4" || SI.descr != "<i4" || SW.descr != "<f4" || Vn.shape.size() != 2 ||
        Vn.shape[1] != 3 || Fn.shape.size() != 2 || Fn.shape[1] != 3 || SI.shape != SW.shape || SI.shape.size() != 2 ||
        SI.shape[0] != Vn.shape[0] || SI.shape[1] < 1 || SI.shape[1] > 8)
        throw std::runtime_error("init-mesh: body_mesh arrays do not match §5.1 dtypes/shapes");
    const int64_t NV = Vn.shape[0], NF = Fn.shape[0], K = SI.shape[1];
    auto V = Vn.f32();
    std::vector<int32_t> F(NF * 3), si(NV * K);
    memcpy(F.data(), Fn.bytes.data(), F.size() * 4);
    memcpy(si.data(), SI.bytes.data(), si.size() * 4);
    auto sw = SW.f32();
    for (auto f : F) if (f < 0 || f >= NV) throw std::runtime_error("init-mesh: face index out of range");
    for (int64_t i = 0; i < NV * K; i++)
        if (!std::isfinite(sw[i]) || sw[i] < 0 || si[i] < 0 || si[i] >= s.J() || (sw[i] == 0 && si[i] != 0))
            throw std::runtime_error("init-mesh: bad skin slot (§5.1: finite, >= 0, index < J, unused slot 0/0)");
    for (int64_t i = 0; i < NV; i++) {  // §5.1 row sum 1, same tolerance as check_contract.py (Codex avatar-baglama-4 #3)
        double t = 0;
        for (int k = 0; k < K; k++) t += sw[i * K + k];
        if (std::abs(t - 1) > 1e-4) throw std::runtime_error("init-mesh: skin row weights do not sum to 1");
    }
    // per-vertex 4-slot form
    std::vector<int32_t> vi4(NV * 4);
    std::vector<float> vw4(NV * 4);
    for (int64_t i = 0; i < NV; i++) {
        std::vector<std::pair<int, double>> acc;
        for (int k = 0; k < K; k++) acc.push_back({si[i * K + k], sw[i * K + k]});
        reduce4(acc, &vi4[i * 4], &vw4[i * 4]);
    }
    // area CDF
    std::vector<double> cdf(NF);
    std::vector<std::array<double, 3>> nrm(NF);
    double total = 0;
    for (int64_t f = 0; f < NF; f++) {
        const float *a = &V[F[f * 3] * 3], *b = &V[F[f * 3 + 1] * 3], *c = &V[F[f * 3 + 2] * 3];
        double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        total += 0.5 * l;
        cdf[f] = total;
        nrm[f] = l > 0 ? std::array<double, 3>{n[0] / l, n[1] / l, n[2] / l} : std::array<double, 3>{0, 0, 0};
    }
    if (NF == 0 || !std::isfinite(total) || !(total > 0) || target <= 0 || !(sigmaScale > 0))
        throw std::runtime_error("init-mesh: empty or zero-area mesh, or bad --init-points/--mesh-sigma");
    const double sig_t = sigmaScale * std::sqrt(total / target), sig_n = 0.1 * sig_t;
    if (!std::isfinite(sig_t) || !(sig_n > 0)) throw std::runtime_error("init-mesh: non-finite or zero Gaussian scale (--mesh-sigma)");
    Gaussians g;
    g.restBases = 3;
    std::vector<std::array<double, 3>> normals;
    for (int n = 0; n < target; n++) {
        int64_t f = std::lower_bound(cdf.begin(), cdf.end(), R.u() * total) - cdf.begin();
        f = std::min<int64_t>(f, NF - 1);
        if (nrm[f][0] == 0 && nrm[f][1] == 0 && nrm[f][2] == 0) { n--; continue; }  // degenerate face (zero area)
        double r1 = std::sqrt(R.u()), r2 = R.u();
        double bc[3] = {1 - r1, r1 * (1 - r2), r1 * r2};
        const int32_t *tri = &F[f * 3];
        std::vector<std::pair<int, double>> acc;
        for (int k = 0; k < 3; k++) {
            for (int c = 0; c < 4; c++) acc.push_back({vi4[tri[k] * 4 + c], bc[k] * vw4[tri[k] * 4 + c]});
        }
        int32_t ix[4];
        float w[4];
        reduce4(acc, ix, w);
        for (int c = 0; c < 3; c++)
            g.means.push_back((float)(bc[0] * V[tri[0] * 3 + c] + bc[1] * V[tri[1] * 3 + c] + bc[2] * V[tri[2] * 3 + c]));
        for (int k = 0; k < 4; k++) { g.skin_idx.push_back(ix[k]); g.skin_w.push_back(w[k]); }
        const float *a = &V[tri[0] * 3], *b = &V[tri[1] * 3];
        double t1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const auto &nn = nrm[f];
        double dt = t1[0] * nn[0] + t1[1] * nn[1] + t1[2] * nn[2];
        for (int c = 0; c < 3; c++) t1[c] -= dt * nn[c];
        double lt = std::sqrt(t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]);
        for (auto &x : t1) x /= lt;
        double t2[3] = {nn[1] * t1[2] - nn[2] * t1[1], nn[2] * t1[0] - nn[0] * t1[2], nn[0] * t1[1] - nn[1] * t1[0]};
        double Rm[9] = {t1[0], t2[0], nn[0], t1[1], t2[1], nn[1], t1[2], t2[2], nn[2]};  // columns t1, t2, n
        Quat q = matToQuat(Rm);
        g.quats.insert(g.quats.end(), {(float)q[0], (float)q[1], (float)q[2], (float)q[3]});
        g.scales.insert(g.scales.end(), {(float)std::log(sig_t), (float)std::log(sig_t), (float)std::log(sig_n)});
        g.opacities.push_back(std::log(opacity0 / (1 - opacity0)));
        for (int c = 0; c < 9; c++) g.f_rest.push_back(0.f);
        normals.push_back(nn);
        g.N++;
    }
    // colour: mean sRGB over training views where the posed point is visible (mask, depth within 3 cm, facing)
    std::vector<double> csum(g.N * 3, 0);
    std::vector<int> ccount(g.N, 0);
    auto Grest = restWorld(s);
    const double *W = v.world_from_camera;  // camera->world (rigid); world->camera = transpose
    for (int fi : colorFrames) {
        FrameData d = loadFrame(v, v.frames[fi]);
        const int pi = v.frames[fi].pose_index;
        auto G = forwardKinematics(s, &p.local_rotations[(size_t)pi * s.J() * 4], &p.root_translation[(size_t)pi * 3]);
        std::vector<Mat34> M(s.J());
        for (int j = 0; j < s.J(); j++) M[j] = mul(G[j], invAffine(Grest[j]));
        for (int64_t i = 0; i < g.N; i++) {
            Mat34 A{};
            for (int k = 0; k < 4; k++) {
                float w = g.skin_w[i * 4 + k];
                if (w == 0) continue;
                for (int e = 0; e < 12; e++) A[e] += w * M[g.skin_idx[i * 4 + k]][e];
            }
            const float *mu = &g.means[i * 3];
            double pw[3], nw[3];
            for (int r = 0; r < 3; r++) {
                pw[r] = A[r * 4] * mu[0] + A[r * 4 + 1] * mu[1] + A[r * 4 + 2] * mu[2] + A[r * 4 + 3];
            }
            // posed normal of the local tangent plane: A^-T n (A is a general affine blend, §8; Codex #8);
            // near-singular blends (det <= 0.2, as in the heuristic init) give no colour sample for this frame
            double detA = A[0] * (A[5] * A[10] - A[6] * A[9]) - A[1] * (A[4] * A[10] - A[6] * A[8]) + A[2] * (A[4] * A[9] - A[5] * A[8]);
            if (!(detA > 0.2)) continue;
            Mat34 Ai = invAffine(A);
            for (int r = 0; r < 3; r++) nw[r] = Ai[r] * normals[i][0] + Ai[4 + r] * normals[i][1] + Ai[8 + r] * normals[i][2];
            double rel[3] = {pw[0] - W[3], pw[1] - W[7], pw[2] - W[11]}, pc[3];
            for (int r = 0; r < 3; r++) pc[r] = W[r] * rel[0] + W[4 + r] * rel[1] + W[8 + r] * rel[2];
            if (!(pc[2] < -0.1)) continue;
            if (nw[0] * rel[0] + nw[1] * rel[1] + nw[2] * rel[2] >= 0) continue;  // back-facing
            double u = v.fx * pc[0] / (-pc[2]) + v.cx, vv = v.fy * pc[1] / pc[2] + v.cy;
            int col = (int)std::floor(u), row = (int)std::floor(vv);
            if (col < 0 || row < 0 || col >= v.width || row >= v.height) continue;
            int px = row * v.width + col;
            if (!d.mask[px] || !(d.depth[px] > 0) || std::fabs(d.depth[px] + pc[2]) > 0.03) continue;
            for (int c = 0; c < 3; c++) csum[i * 3 + c] += d.rgb[3 * px + c] / 255.0;
            ccount[i]++;
        }
    }
    int64_t colored = 0, nb[3] = {0, 0, 0}, cb[3] = {0, 0, 0};  // canonical normal: front (+z) / side / back (-z)
    for (int64_t i = 0; i < g.N; i++) {
        for (int c = 0; c < 3; c++) g.f_dc.push_back(ccount[i] ? (float)((csum[i * 3 + c] / ccount[i] - 0.5) / C0) : 0.f);
        colored += ccount[i] > 0;
        int b = normals[i][2] > 0.5 ? 0 : normals[i][2] < -0.5 ? 2 : 1;
        nb[b]++;
        cb[b] += ccount[i] > 0;
    }
    info = {{"source", dir}, {"mesh_V", NV}, {"mesh_F", NF}, {"mesh_K", K}, {"area_m2", total},
            {"sigma_tangent_m", sig_t}, {"sigma_normal_m", sig_n}, {"opacity0", opacity0},
            {"color_frames", colorFrames.size()}, {"colored_fraction", g.N ? (double)colored / g.N : 0.0},
            {"colored_fraction_front_side_back", {nb[0] ? (double)cb[0] / nb[0] : 0.0, nb[1] ? (double)cb[1] / nb[1] : 0.0,
                                                  nb[2] ? (double)cb[2] / nb[2] : 0.0}},
            {"count_front_side_back", {nb[0], nb[1], nb[2]}}, {"sigma_scale", sigmaScale},
            {"visibility", "in image, mask, sensor depth > 0, |depth - z| < 3 cm, A^-T n facing the camera"}};
    fprintf(stderr, "[kgs] init-mesh: N=%lld, area %.3f m2, sigma_t %.4f m, colored %.1f%%\n", (long long)g.N, total, sig_t,
            100.0 * colored / std::max<int64_t>(1, g.N));
    return g;
}

// ---------------------------------------------------------------- train

static int cmdTrain(const std::string &viewsDir, const std::string &poseDir, const std::string &initDir,
                    const std::string &outDir, const std::string &gtDir, TrainConfig cfg, int testEvery,
                    int initFrames, int initPoints, bool perturbInit, const std::string &label,
                    const std::string &initMesh, double tailFrac, int colorFrames, float meshOpacity, double meshSigma) {
    auto t0 = std::chrono::steady_clock::now();
    Views v = readViews(viewsDir);
    PoseStream p = readPose(poseDir);
    Skeleton s = p.skel;
    Rng R{cfg.seed + 100};
    Gaussians init;
    if (!initDir.empty()) {
        Avatar a = readAvatar(initDir);
        bool same = false;
        std::string ce = compatError(s, a.skel, &same);
        if (!ce.empty()) throw std::runtime_error("init avatar vs pose stream (§3): " + ce);
        if (!same) {
            // §3 different rest: local rotations copied, root p_avatar = a_rest + s·(p − s_rest), s over the shared chain
            const double sc = scaleChainLength(a.skel) / scaleChainLength(s);
            for (int t = 0; t < p.T; t++)
                for (int k = 0; k < 3; k++)
                    p.root_translation[(size_t)t * 3 + k] =
                        (float)(a.skel.joints[0].rest_t[k] + sc * (p.root_translation[(size_t)t * 3 + k] - s.joints[0].rest_t[k]));
            fprintf(stderr, "[kgs] skeleton_id differs: root retargeted over the shared scale_chain (scale %.4f)\n", sc);
        }
        s = a.skel;  // the avatar's bone lengths
        init = a.g;
    }
    // frames: valid poses only; the last tailFrac of valid views (time block) is excluded from training AND the
    // in-training test set; of the rest every testEvery-th valid frame is held out
    std::vector<int> trainV, testV, tailV;
    int nvalid = 0;
    for (auto &fr : v.frames) nvalid += (fr.pose_index >= 0 && fr.pose_index < p.T && p.valid[fr.pose_index]) ? 1 : 0;
    const int ntail = (int)std::floor(tailFrac * nvalid + 0.5);  // half up, same as fit.py (Codex avatar-baglama-4 #4)
    int seenValid = 0;
    for (size_t i = 0; i < v.frames.size(); i++) {
        int pi = v.frames[i].pose_index;
        if (pi < 0 || pi >= p.T) throw std::runtime_error("views: pose_index out of range");
        // §2/§9: the view and its pose row must come from the same depth frame
        if (v.frames[i].source_depth_index != p.source_depth_index[pi] || std::fabs(v.frames[i].time_s - p.times[pi]) > 1e-6)
            throw std::runtime_error("views: frame " + std::to_string(v.frames[i].index) + " does not match pose row " +
                                     std::to_string(pi) + " (source_depth_index/time_s)");
        if (!p.valid[pi]) continue;
        if (seenValid++ >= nvalid - ntail) { tailV.push_back((int)i); continue; }
        if (testEvery > 0 && (int)(trainV.size() + testV.size()) % testEvery == 0) testV.push_back((int)i);
        else trainV.push_back((int)i);
    }
    if (trainV.empty()) throw std::runtime_error("no valid training frames (check --test-every)");
    json initInfo;
    if (!initMesh.empty()) {
        if (!initDir.empty()) throw std::runtime_error("--init and --init-mesh are exclusive");
        std::vector<int> ids;
        for (int k = 0; k < colorFrames; k++) ids.push_back(trainV[(size_t)k * trainV.size() / colorFrames]);
        init = initFromMesh(s, initMesh, v, p, ids, initPoints, meshOpacity, meshSigma, initInfo, R);
    } else if (initDir.empty()) {
        std::vector<int> ids;
        for (int k = 0; k < initFrames; k++) ids.push_back(trainV[(size_t)k * trainV.size() / initFrames]);
        init = initFromDepth(s, v, p, ids, initPoints, 0.05f, R);
        initInfo = {{"source", "depth (heuristic bone-proximity skin)"}, {"frames", ids}};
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
    if (initDir.empty() && init.N != initPoints)  // both recipes must start from the same N0 (Codex avatar-baglama-2 #4)
        throw std::runtime_error("init: N0 = " + std::to_string(init.N) + " != --init-points " + std::to_string(initPoints));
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
    js["tail_frames"] = tailV.size();
    js["config"] = {{"seed", cfg.seed}, {"iters", cfg.iters}, {"densify", cfg.densify}, {"init_points", initPoints},
                    {"init_frames", initFrames}, {"test_every", testEvery}, {"holdout_tail_frac", tailFrac},
                    {"init_mesh", initMesh}, {"color_frames", colorFrames}, {"mesh_opacity", meshOpacity},
                    {"mesh_sigma", meshSigma}, {"w_mask", cfg.w_mask}, {"w_depth", cfg.w_depth}, {"ssim_weight", cfg.ssim_weight},
                    {"grad_thresh", cfg.grad_thresh}, {"sh_degree", cfg.sh_degree}, {"views", viewsDir}, {"pose", poseDir},
                    {"skeleton_id", s.skeleton_id}};
    js["init"] = initInfo;
    js["mount_rotate_deg"] = v.mount_rotate_deg;
    js["view_size"] = {v.width, v.height};
    js["split"] = {{"train", trainV}, {"test", testV}, {"tail", tailV}, {"tail_frac", tailFrac}, {"test_every", testEvery},
                   {"note", "view indices (views.json frames[].index order); tail = last tail_frac of valid views, "
                            "excluded from training and from the in-training test set"}};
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
        js[name] = {{"psnr_full_db", mean(pf)}, {"psnr_mask_db", mean(pm)}, {"depth_mae_m", mean(dz)}, {"depth_mae_definition", "in-training diagnostic only: mean over frames of MAE on pixels with mask, target depth > 0 and predicted alpha > 1e-3 (the pre-registered metric is eval_avatar.py, alpha > 0.5)"},
                    {"depth_coverage", mean(cov)}, {"mask_iou", mean(iou)},
                    {"per_frame_psnr_mask_db", pm}};
        fprintf(stderr, "[eval] %s: PSNR full %.2f dB, mask %.2f dB, depth MAE %.4f m, IoU %.4f (n=%zu)\n", name, mean(pf),
                mean(pm), mean(dz), mean(iou), ids.size());
    };
    evalSet(testV, "test", 3);
    evalSet(trainV, "train", 1);
    if (!tailV.empty()) evalSet(tailV, "tail", 3);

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

// ---------------------------------------------------------------- render (for external evaluation)

// Renders the avatar for chosen views of a take: PREFIX_{rgb,alpha,depth,index}.npy. With --repeat N the first
// view is also drawn N times and the max 8-bit difference between consecutive draws is printed (§12).
static int cmdRender(const std::string &avatarDir, const std::string &viewsDir, const std::string &poseDir,
                     const std::string &prefix, const std::string &frameList, int repeat, bool allowRetarget) {
    Avatar a = readAvatar(avatarDir);
    Views v = readViews(viewsDir);
    PoseStream p = readPose(poseDir);
    bool same = false;
    std::string ce = compatError(p.skel, a.skel, &same);
    if (!ce.empty()) throw std::runtime_error("render: pose stream vs avatar (§3): " + ce);
    if (!same && !allowRetarget) throw std::runtime_error("render: skeleton_id differs (pass --allow-retarget to retarget)");
    if (!same) {
        const double sc = scaleChainLength(a.skel) / scaleChainLength(p.skel);
        for (int t = 0; t < p.T; t++)
            for (int k = 0; k < 3; k++)
                p.root_translation[(size_t)t * 3 + k] =
                    (float)(a.skel.joints[0].rest_t[k] + sc * (p.root_translation[(size_t)t * 3 + k] - p.skel.joints[0].rest_t[k]));
    }
    std::vector<int> ids;
    {
        std::stringstream ss(frameList);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) ids.push_back(std::stoi(tok));
    }
    if (ids.empty()) throw std::runtime_error("render: empty --frames");
    TrainConfig cfg;
    cfg.sh_degree = 3;  // use every SH band the avatar has
    KgsView kv = makeView(v);
    Trainer tr(a.skel, a.g, kv, cfg);
    const int64_t n = ids.size(), H = v.height, Wd = v.width;
    std::vector<uint8_t> rgb8(n * H * Wd * 3);
    std::vector<float> al(n * H * Wd), dp(n * H * Wd);
    std::vector<int64_t> idx;
    for (int64_t k = 0; k < n; k++) {
        const ViewFrame &f = v.frames.at(ids[k]);
        if (f.index != ids[k]) throw std::runtime_error("render: views.json frames not indexed 0..N-1");
        if (f.pose_index < 0 || f.pose_index >= p.T) throw std::runtime_error("render: pose_index out of range");
        if (f.source_depth_index != p.source_depth_index[f.pose_index]) throw std::runtime_error("render: view/pose mismatch");
        std::vector<float> rgb, alpha, depth;
        tr.render(posedBones(a.skel, p, f.pose_index), rgb, &alpha, &depth);
        for (float x : rgb) if (!std::isfinite(x)) throw std::runtime_error("render: non-finite RGB");
        for (size_t i = 0; i < alpha.size(); i++)
            if (!std::isfinite(alpha[i]) || !std::isfinite(depth[i])) throw std::runtime_error("render: non-finite alpha/depth");
        for (int64_t i = 0; i < H * Wd * 3; i++) rgb8[k * H * Wd * 3 + i] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, rgb[i])) * 255);
        memcpy(&al[k * H * Wd], alpha.data(), H * Wd * 4);
        memcpy(&dp[k * H * Wd], depth.data(), H * Wd * 4);
        idx.push_back(ids[k]);
    }
    writeNpy(prefix + "_rgb.npy", "<u1", {n, H, Wd, 3}, rgb8.data());
    writeNpy(prefix + "_alpha.npy", "<f4", {n, H, Wd}, al.data());
    writeNpy(prefix + "_depth.npy", "<f4", {n, H, Wd}, dp.data());
    writeNpy(prefix + "_index.npy", "<i8", {n}, idx.data());
    if (repeat > 1) {
        const ViewFrame &f = v.frames.at(ids[0]);
        auto bones = posedBones(a.skel, p, f.pose_index);
        // §12: 8-bit RGBA of consecutive draws; max abs difference and fraction of differing pixels
        auto rgba8 = [&](std::vector<uint8_t> &o) {
            std::vector<float> c, al;
            tr.render(bones, c, &al);
            o.resize((size_t)H * Wd * 4);
            for (int64_t i = 0; i < H * Wd; i++) {
                for (int k = 0; k < 3; k++) o[i * 4 + k] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, c[i * 3 + k])) * 255);
                o[i * 4 + 3] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, al[i])) * 255);
            }
        };
        std::vector<uint8_t> prev, cur;
        int maxd = 0;
        int64_t diffpx = 0;
        rgba8(prev);
        for (int r = 1; r < repeat; r++) {
            rgba8(cur);
            for (int64_t i = 0; i < H * Wd; i++) {
                bool dif = false;
                for (int k = 0; k < 4; k++) {
                    int d = std::abs((int)cur[i * 4 + k] - (int)prev[i * 4 + k]);
                    maxd = std::max(maxd, d);
                    dif |= d > 0;
                }
                diffpx += dif;
            }
            prev.swap(cur);
        }
        fprintf(stdout, "{\"repeat\": %d, \"view\": %d, \"max_abs_diff_rgba8\": %d, \"differing_pixel_fraction\": %.9f}\n", repeat,
                ids[0], maxd, (double)diffpx / ((double)(repeat - 1) * H * Wd));
    }
    fprintf(stderr, "[render] %lld views -> %s_*.npy\n", (long long)n, prefix.c_str());
    msplat_gpu_sync();
    const KgsIsectStats ist = kgs_isect_stats();
    if (ist.dropped_tiles)
        fprintf(stderr, "[render] WARNING: intersection capacity exceeded: %u tiles (%u intersections) dropped (transparent)\n",
                ist.dropped_tiles, ist.dropped_isect);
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
    auto *chkf = app.add_subcommand("check-fix", "targeted backward-branch and capacity-overflow checks only");
    chkf->add_option("--out", out);
    std::string initMesh, frames;
    double tailFrac = 0;
    int colorFrames = 24, repeat = 0;
    float meshOpacity = 0.7f;
    double meshSigma = 0.7;
    auto *trn = app.add_subcommand("train", "train an avatar from views + pose");
    trn->add_option("--init-mesh", initMesh, "NAME_mhr/body_mesh (§5.1): Gaussians sampled on the MHR mesh with its skin");
    trn->add_option("--holdout-tail-frac", tailFrac, "last fraction of valid views excluded from training (time block)");
    trn->add_option("--color-frames", colorFrames, "training views used to colour the mesh init");
    trn->add_option("--mesh-opacity", meshOpacity, "initial opacity of mesh-init Gaussians");
    trn->add_option("--mesh-sigma", meshSigma, "tangent sigma = this x sqrt(mesh area / N)");
    std::string ravatar;
    auto *rnd = app.add_subcommand("render", "render an avatar for given views of a take (npy output)");
    rnd->add_option("--avatar", ravatar)->required();
    rnd->add_option("--views", views)->required();
    rnd->add_option("--pose", pose)->required();
    rnd->add_option("--out", out, "output prefix")->required();
    rnd->add_option("--frames", frames, "comma-separated view indices")->required();
    rnd->add_option("--repeat", repeat, "draw the first view N times and report differences (§12)");
    bool allowRetarget = false;
    rnd->add_flag("--allow-retarget", allowRetarget, "retarget a different skeleton_id (§3) instead of refusing");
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
        if (*chkf) return cmdCheckFix(out);
        if (*trn) {
            cfg.densify = !noDensify;
            return cmdTrain(views, pose, init, out, gt, cfg, testEvery, initFrames, initPoints, perturb, label, initMesh,
                            tailFrac, colorFrames, meshOpacity, meshSigma);
        }
        if (*rnd) return cmdRender(ravatar, views, pose, out, frames, repeat, allowRetarget);
    } catch (const std::exception &e) {
        fprintf(stderr, "kgs-avatar: %s\n", e.what());
        return 2;
    }
    return 0;
}
