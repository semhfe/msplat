// kgs-face: mesh-bound Gaussian head avatar on msplat (KineticGS face path).
// Input is an "ftake" (kineticgs knowledge/39 §2): take.json + images + masks + mesh/{triangles,rest,vertices}.npy.
//   kgs-face check  --out DIR                         synthetic take → train → held-out PSNR (exit 1 on failure)
//   kgs-face train  --take DIR --out DIR [options]    train, write avatar + eval renders of the test splits
//   kgs-face render --take DIR --avatar DIR --out DIR --split test_view|test_expr|train [--max N]
// Every Gaussian is bound to one triangle; the per-frame bone of a triangle is [A_t | c_t]·[A_0 | c_0]^-1 with
// A = k·[e1, n×e1, n] (k = mean edge length), so the existing LBS kernels are used with J = number of triangles.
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
#include <map>
#include <numeric>

using namespace kgs;
namespace fs = std::filesystem;
using json = nlohmann::json;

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
};

// ---------------------------------------------------------------- ftake

struct TFrame {
    std::string image, mask, split, camera, sequence;
    int mesh_index = 0, time_index = 0;
    CamCPU cam;
};
struct Take {
    std::string dir;
    int W = 0, H = 0, T = 0, V = 0, F = 0;
    bool hasBg = false;
    float bg[3] = {0, 0, 0};
    std::vector<TFrame> frames;
    std::vector<int32_t> tris;      // F*3
    std::vector<float> rest;        // V*3
    std::vector<float> verts;       // T*V*3
    std::vector<double> restFrames; // F*12
    std::vector<uint8_t> restEdge;  // per triangle: edge used for the rest frame (longest at rest)
    TriRings rings;                 // per triangle: neighbourhood used for the per-frame bone
    std::vector<uint8_t> carrier;   // per triangle: 1 = carries a rigid transform only, no start Gaussian of its own
    int restDegenerate = 0;
    std::string topoHash;           // FNV-1a over triangles + rest vertices
    // optional extra start Gaussians in rest space, each bound to a triangle (e.g. hair/ears bound to a rigid anchor)
    // optional drivers: [T,D] coefficients per mesh frame (e.g. ARKit blendshapes + a constant 1) for the learned
    // mesh correction V'_t = V_t + corr·w_t on the first driverVerts vertices (the real mesh, not carriers)
    std::vector<float> drivers;
    int D = 0, driverVerts = 0;
    std::vector<float> initPts, initRgb, initSigma;   // initSigma [P] optional (m)
    std::vector<int32_t> initTri;
};

static void finishMesh(struct Take &t);
static std::vector<float> npyF32(const std::string &p, std::vector<int64_t> &shape) {
    Npy a = readNpy(p);
    shape = a.shape;
    return a.f32();
}

static Take readTake(const std::string &dir, const std::string &jsonName) {
    Take t;
    t.dir = dir;
    std::ifstream f(dir + "/" + jsonName);
    if (!f) throw std::runtime_error("ftake: cannot open " + dir + "/" + jsonName);
    json j = json::parse(f);
    if (j.value("schema", "") != "kgs_ftake") throw std::runtime_error("ftake: schema is not kgs_ftake");
    if (j.value("version", 0) != 1) throw std::runtime_error("ftake: unsupported version");
    if (j.value("units", "") != "m") throw std::runtime_error("ftake: units must be \"m\"");
    t.W = j.at("width"); t.H = j.at("height");
    if (j.contains("background") && j["background"].is_array()) {
        t.hasBg = true;
        for (int k = 0; k < 3; k++) {
            t.bg[k] = j["background"][k];
            if (!(t.bg[k] >= 0 && t.bg[k] <= 1)) throw std::runtime_error("ftake: background must be in [0,1]");
        }
    }
    for (auto &e : j.at("frames")) {
        TFrame fr;
        fr.image = e.at("image");
        fr.mask = (e.contains("mask") && e["mask"].is_string()) ? e["mask"].get<std::string>() : "";
        fr.split = e.at("split");
        if (fr.split != "train" && fr.split != "test_view" && fr.split != "test_expr" && fr.split != "unused")
            throw std::runtime_error("ftake: unknown split \"" + fr.split + "\"");
        fr.camera = e.value("camera", "");
        fr.sequence = e.value("sequence", "");
        fr.mesh_index = e.at("mesh_index");
        fr.time_index = e.value("time_index", fr.mesh_index);
        double w[16];
        auto &m = e.at("world_from_camera");
        if (m.size() != 16) throw std::runtime_error("ftake: world_from_camera must have 16 numbers");
        for (int k = 0; k < 16; k++) w[k] = m[k];
        // rigid world_from_camera, positive focal lengths
        double orth = 0;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            double d = 0;
            for (int k = 0; k < 3; k++) d += w[k * 4 + a] * w[k * 4 + b];
            orth = std::max(orth, std::fabs(d - (a == b ? 1.0 : 0.0)));
        }
        if (orth > 1e-3 || std::fabs(w[12]) + std::fabs(w[13]) + std::fabs(w[14]) + std::fabs(w[15] - 1) > 1e-6)
            throw std::runtime_error("ftake: world_from_camera is not a rigid transform (frame " + fr.image + ")");
        if (!(e.at("fx").get<double>() > 0 && e.at("fy").get<double>() > 0)) throw std::runtime_error("ftake: fx, fy must be > 0");
        fr.cam = makeCam(t.W, t.H, e.at("fx"), e.at("fy"), e.at("cx"), e.at("cy"), w);
        t.frames.push_back(std::move(fr));
    }
    Npy tri = readNpy(dir + "/mesh/triangles.npy");
    if (tri.shape.size() != 2 || tri.shape[1] != 3) throw std::runtime_error("ftake: triangles.npy must be [F,3]");
    t.F = (int)tri.shape[0];
    {
        std::vector<double> d = tri.f64();
        t.tris.resize(d.size());
        for (size_t i = 0; i < d.size(); i++) t.tris[i] = (int32_t)d[i];
    }
    std::vector<int64_t> sh;
    t.rest = npyF32(dir + "/mesh/rest.npy", sh);
    if (sh.size() != 2 || sh[1] != 3) throw std::runtime_error("ftake: rest.npy must be [V,3]");
    t.V = (int)sh[0];
    t.verts = npyF32(dir + "/mesh/vertices.npy", sh);
    if (sh.size() != 3 || sh[1] != t.V || sh[2] != 3) throw std::runtime_error("ftake: vertices.npy must be [T,V,3]");
    t.T = (int)sh[0];
    for (int32_t i : t.tris) if (i < 0 || i >= t.V) throw std::runtime_error("ftake: triangle index out of range");
    for (auto &fr : t.frames) if (fr.mesh_index < 0 || fr.mesh_index >= t.T) throw std::runtime_error("ftake: mesh_index out of range");
    for (float x : t.rest) if (!std::isfinite(x)) throw std::runtime_error("ftake: non-finite rest vertex");
    for (float x : t.verts) if (!std::isfinite(x)) throw std::runtime_error("ftake: non-finite vertex in vertices.npy");
    t.carrier.assign(t.F, 0);
    if (j.contains("carrier_triangles"))
        for (auto &c : j["carrier_triangles"]) {
            const int f = c;
            if (f < 0 || f >= t.F) throw std::runtime_error("ftake: carrier_triangles out of range");
            t.carrier[f] = 1;
        }
    finishMesh(t);
    if (fs::exists(dir + "/mesh/drivers.npy")) {
        t.drivers = npyF32(dir + "/mesh/drivers.npy", sh);
        if (sh.size() != 2 || sh[0] != t.T) throw std::runtime_error("ftake: drivers.npy must be [T,D]");
        t.D = (int)sh[1];
        t.driverVerts = j.value("driver_vertices", t.V);
        if (t.driverVerts < 1 || t.driverVerts > t.V) throw std::runtime_error("ftake: driver_vertices out of range");
        for (float x : t.drivers) if (!std::isfinite(x)) throw std::runtime_error("ftake: non-finite driver");
    }
    if (fs::exists(dir + "/mesh/init_points.npy")) {
        t.initPts = npyF32(dir + "/mesh/init_points.npy", sh);
        if (sh.size() != 2 || sh[1] != 3) throw std::runtime_error("ftake: init_points.npy must be [P,3]");
        const int64_t P = sh[0];
        std::vector<double> d = readNpy(dir + "/mesh/init_points_tri.npy").f64();
        if ((int64_t)d.size() != P) throw std::runtime_error("ftake: init_points_tri.npy must be [P]");
        for (double x : d) { if (x < 0 || x >= t.F) throw std::runtime_error("ftake: init_points_tri out of range"); t.initTri.push_back((int32_t)x); }
        if (fs::exists(dir + "/mesh/init_points_rgb.npy")) {
            t.initRgb = npyF32(dir + "/mesh/init_points_rgb.npy", sh);
            if (sh.size() != 2 || sh[0] != P || sh[1] != 3) throw std::runtime_error("ftake: init_points_rgb.npy must be [P,3]");
        }
        if (fs::exists(dir + "/mesh/init_points_sigma.npy")) {
            t.initSigma = npyF32(dir + "/mesh/init_points_sigma.npy", sh);
            if ((int64_t)t.initSigma.size() != P) throw std::runtime_error("ftake: init_points_sigma.npy must be [P]");
            for (float x : t.initSigma) if (!(x > 0)) throw std::runtime_error("ftake: init_points_sigma must be > 0");
        }
    }
    return t;
}

static void finishMesh(Take &t) {
    t.restEdge = restEdges(t.rest.data(), t.tris.data(), t.F);
    t.rings = triangleRings(t.tris.data(), t.F);
    t.restFrames = triangleFrames(t.rest.data(), t.V, t.tris.data(), t.F, t.restEdge.data(), &t.restDegenerate);
    if (t.carrier.empty()) t.carrier.assign(t.F, 0);
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void *p, size_t n) { const uint8_t *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } };
    mix(t.tris.data(), t.tris.size() * sizeof(int32_t));
    mix(t.rest.data(), t.rest.size() * sizeof(float));
    char buf[32];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
    t.topoHash = buf;
}

// Identity of the tracked performance (all mesh frames): ptv.npy only fits the performance it was trained on.
static std::string vertsHash(const Take &t) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t *b = (const uint8_t *)t.verts.data();
    for (size_t i = 0, n = t.verts.size() * sizeof(float); i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    char buf[32];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
    return buf;
}

static std::string fnvHex(const void *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    char buf[32];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
    return buf;
}

// Learned mesh correction: per-vertex offsets linear in the drivers, corr [Vn,3,D] (Vn = driverVerts).
// Per-time refinement (--ptv-lr): free offsets P [T,Vn,3], one set per mesh frame, trained only for mesh frames that
// have training views (the counterpart of GaussianAvatars' per-timestep FLAME fine-tuning, but in vertex space with
// L2 + Laplacian regularisation; mesh frames without training views keep the tracked mesh).
struct Corr {
    std::vector<float> B, m, v;
    int steps = 0, ptvSteps = 0;
    std::vector<float> P, pm, pv;
    std::vector<int> pn;   // Adam step count per mesh frame
    int Vn = 0;            // vertices P covers (the real mesh, not carriers)
    bool on() const { return !B.empty() || !P.empty(); }
};

// Vertices of mesh frame `mi` with the correction applied.
static std::vector<float> vertsOf(const Take &t, int mi, const Corr *c) {
    std::vector<float> V(t.verts.begin() + (size_t)mi * t.V * 3, t.verts.begin() + (size_t)(mi + 1) * t.V * 3);
    if (c && !c->B.empty()) {
        const float *w = &t.drivers[(size_t)mi * t.D];
        for (int i = 0; i < t.driverVerts * 3; i++) {
            const float *b = &c->B[(size_t)i * t.D];
            float d = 0;
            for (int k = 0; k < t.D; k++) d += b[k] * w[k];
            V[i] += d;
        }
    }
    if (c && !c->P.empty()) {
        const float *q = &c->P[(size_t)mi * c->Vn * 3];
        for (int i = 0; i < c->Vn * 3; i++) V[i] += q[i];
    }
    return V;
}

static std::vector<float> bonesOf(const Take &t, int mesh_index, int *degenerate = nullptr, const Corr *c = nullptr) {
    if (c && c->on()) {
        std::vector<float> V = vertsOf(t, mesh_index, c);
        return ringBones(t.rest.data(), V.data(), t.tris.data(), t.F, t.rings, degenerate);
    }
    return ringBones(t.rest.data(), &t.verts[(size_t)mesh_index * t.V * 3], t.tris.data(), t.F, t.rings, degenerate);
}

// ---------------------------------------------------------------- init on the rest mesh

static Gaussians initOnMesh(const Take &t, int perTri, int shDegree, float opacity, Rng &R, float initPointSigma = 0.004f,
                            float localScale = 0) {
    Gaussians g;
    g.restBases = (shDegree + 1) * (shDegree + 1) - 1;
    const float logit = std::log(opacity / (1 - opacity));
    for (int f = 0; f < t.F; f++) {
        const double *B = &t.restFrames[(size_t)f * 12];
        const double k = std::sqrt(B[0] * B[0] + B[4] * B[4] + B[8] * B[8]);
        if (!(k > 0) || t.carrier[f]) continue;  // degenerate rest triangle or pure carrier: no start Gaussian
        double Rm[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Rm[i * 3 + j] = B[i * 4 + j] / k;
        const Quat q = matToQuat(Rm);
        const float *a = &t.rest[3 * t.tris[3 * f]], *b = &t.rest[3 * t.tris[3 * f + 1]], *c = &t.rest[3 * t.tris[3 * f + 2]];
        for (int s = 0; s < perTri; s++) {
            double u = 1.0 / 3, v = 1.0 / 3;
            if (perTri > 1) { u = R.u(); v = R.u(); if (u + v > 1) { u = 1 - u; v = 1 - v; } }
            for (int k3 = 0; k3 < 3; k3++) g.means.push_back((float)(a[k3] + u * (b[k3] - a[k3]) + v * (c[k3] - a[k3])));
            const double sig = 0.5 * k / std::sqrt((double)perTri);
            if (localScale > 0)  // GaussianAvatars start: isotropic, localScale × triangle scale (theirs: 1)
                for (int k3 = 0; k3 < 3; k3++) g.scales.push_back((float)std::log(localScale * k));
            else { g.scales.push_back((float)std::log(sig)); g.scales.push_back((float)std::log(sig)); g.scales.push_back((float)std::log(0.3 * sig)); }
            for (int k4 = 0; k4 < 4; k4++) g.quats.push_back((float)q[k4]);
            for (int k3 = 0; k3 < 3; k3++) g.f_dc.push_back(0.f);
            for (int k3 = 0; k3 < g.restBases * 3; k3++) g.f_rest.push_back(0.f);
            g.opacities.push_back(logit);
            g.skin_idx.push_back(f); g.skin_idx.push_back(0); g.skin_idx.push_back(0); g.skin_idx.push_back(0);
            g.skin_w.push_back(1.f); g.skin_w.push_back(0.f); g.skin_w.push_back(0.f); g.skin_w.push_back(0.f);
            g.N++;
        }
    }
    // extra start points: isotropic, size = initPointSigma
    const int64_t P = (int64_t)t.initPts.size() / 3;
    for (int64_t i = 0; i < P; i++) {
        for (int k3 = 0; k3 < 3; k3++) g.means.push_back(t.initPts[3 * i + k3]);
        for (int k3 = 0; k3 < 3; k3++) g.scales.push_back(std::log(t.initSigma.empty() ? initPointSigma : t.initSigma[i]));
        g.quats.push_back(1.f); g.quats.push_back(0.f); g.quats.push_back(0.f); g.quats.push_back(0.f);
        for (int k3 = 0; k3 < 3; k3++) g.f_dc.push_back(t.initRgb.empty() ? 0.f : (t.initRgb[3 * i + k3] - 0.5f) / 0.28209479f);
        for (int k3 = 0; k3 < g.restBases * 3; k3++) g.f_rest.push_back(0.f);
        g.opacities.push_back(logit);
        g.skin_idx.push_back(t.initTri[i]); g.skin_idx.push_back(0); g.skin_idx.push_back(0); g.skin_idx.push_back(0);
        g.skin_w.push_back(1.f); g.skin_w.push_back(0.f); g.skin_w.push_back(0.f); g.skin_w.push_back(0.f);
        g.N++;
    }
    return g;
}

// ---------------------------------------------------------------- frames on demand

struct Decoded { std::vector<uint8_t> rgb, mask; int64_t mask_count = 0; };

struct FrameSource {
    const Take &t;
    bool applyMaskToGt;                 // composite mode: GT pixels outside the mask are replaced by bg
    float bg[3] = {0, 0, 0};
    int64_t cacheBudget, cacheUsed = 0; // bytes of decoded frames kept in RAM
    std::map<int, Decoded> cache;
    const Corr *corr = nullptr;
    FrameSource(const Take &take, bool m, int64_t budget) : t(take), applyMaskToGt(m), cacheBudget(budget) {}

    Decoded decode(int id) const {
        const TFrame &fr = t.frames[id];
        Decoded d;
        int w, h;
        d.rgb = readImage8(t.dir + "/" + fr.image, 3, w, h);
        if (w != t.W || h != t.H) throw std::runtime_error("ftake: image size mismatch: " + fr.image);
        if (!fr.mask.empty()) {
            d.mask = readImage8(t.dir + "/" + fr.mask, 1, w, h);
            if (w != t.W || h != t.H) throw std::runtime_error("ftake: mask size mismatch: " + fr.mask);
            for (auto &m : d.mask) { m = m >= 128 ? 255 : 0; d.mask_count += m ? 1 : 0; }
            if (applyMaskToGt)
                for (size_t i = 0; i < d.mask.size(); i++)
                    if (!d.mask[i]) for (int c = 0; c < 3; c++) d.rgb[3 * i + c] = (uint8_t)std::lround(bg[c] * 255.f);
        }
        return d;
    }
    const Decoded &get(int id, Decoded &tmp) {
        auto it = cache.find(id);
        if (it != cache.end()) return it->second;
        tmp = decode(id);
        const int64_t sz = (int64_t)(tmp.rgb.size() + tmp.mask.size());
        if (cacheUsed + sz <= cacheBudget) { cacheUsed += sz; return cache.emplace(id, std::move(tmp)).first->second; }
        return tmp;
    }
    // Fills F for frame id. GPU must be idle.
    void fill(int id, Frame &F) {
        const TFrame &fr = t.frames[id];
        Decoded tmp;
        const Decoded &d = get(id, tmp);
        if (F.gt.numel() == 0) {
            F.gt = gpu_empty({t.H, t.W, 3}, DType::UInt8);
            F.mask = gpu_zeros({t.H, t.W}, DType::UInt8);
        }
        memcpy(F.gt.data_ptr(), d.rgb.data(), d.rgb.size());
        if (!d.mask.empty()) memcpy(F.mask.data_ptr(), d.mask.data(), d.mask.size());
        F.mask_cpu = d.mask;
        F.mask_count = d.mask_count;
        F.depth.clear();
        F.bones = bonesOf(t, fr.mesh_index, nullptr, corr);
        F.has_cam = true;
        F.cam = fr.cam;
        F.view_index = id;
        F.pose_index = fr.mesh_index;
    }
};

static KgsView viewOf(const Take &t) {
    KgsView kv;
    kv.width = t.W; kv.height = t.H;
    kv.viewmat = gpu_zeros({4, 4}, DType::Float32);
    kv.projmat = gpu_zeros({4, 4}, DType::Float32);
    return kv;
}

static Skeleton dummySkeleton(int J) {
    Skeleton s;
    s.joints.resize(J);
    return s;
}

static void setTriRest(Trainer &tr, const Take &t) {
    tr.tri_c0.resize((size_t)t.F * 3);
    tr.tri_k0.resize(t.F);
    for (int f = 0; f < t.F; f++) {
        const double *B = &t.restFrames[(size_t)f * 12];
        tr.tri_c0[3 * f] = (float)B[3]; tr.tri_c0[3 * f + 1] = (float)B[7]; tr.tri_c0[3 * f + 2] = (float)B[11];
        const double k = std::sqrt(B[0] * B[0] + B[4] * B[4] + B[8] * B[8]);
        tr.tri_k0[f] = (float)(k > 0 ? k : 1.0);
    }
}

// ---------------------------------------------------------------- evaluation

struct EvalStat { int n = 0; double psnr = 0, psnr_mask = 0; };

// Renders frames `ids`, writes render/gt/mask PNGs into outDir and returns mean PSNR over the whole image (GT as
// the training loss saw it: composited on bg in composite mode) and inside the mask when there is one.
static EvalStat evalFrames(Trainer &tr, const Take &t, FrameSource &src, const std::vector<int> &ids,
                           const std::string &outDir, json *perFrame, bool alphaOnly = false) {
    EvalStat st;
    if (!outDir.empty() && !alphaOnly) { fs::create_directories(outDir + "/render"); fs::create_directories(outDir + "/gt"); fs::create_directories(outDir + "/mask"); }
    if (alphaOnly) {  // only the rendered coverage, named like the take's images (for mask refinement)
        fs::create_directories(outDir + "/alpha");
        std::vector<float> rgb, alpha;
        std::vector<uint8_t> a8((size_t)t.W * t.H);
        for (int id : ids) {
            const TFrame &fr = t.frames[id];
            msplat_gpu_sync();
            tr.setCam(fr.cam);
            tr.render(bonesOf(t, fr.mesh_index, nullptr, src.corr), rgb, &alpha);
            for (size_t i = 0; i < a8.size(); i++) a8[i] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, alpha[i])) * 255.f);
            writePng(outDir + "/alpha/" + fs::path(fr.image).stem().string() + ".png", a8.data(), t.W, t.H, 1);
            st.n++;
        }
        return st;
    }
    std::vector<float> rgb;
    std::vector<uint8_t> out((size_t)t.W * t.H * 3), gt((size_t)t.W * t.H * 3);
    for (int id : ids) {
        const TFrame &fr = t.frames[id];
        Decoded tmp = src.decode(id);
        msplat_gpu_sync();
        tr.setCam(fr.cam);
        tr.render(bonesOf(t, fr.mesh_index, nullptr, src.corr), rgb);
        double se = 0, sem = 0;
        int64_t nm = 0;
        const bool hasMask = !tmp.mask.empty();
        for (size_t i = 0; i < (size_t)t.W * t.H; i++) {
            const bool in = !hasMask || tmp.mask[i];
            for (int c = 0; c < 3; c++) {
                const float r = std::min(1.f, std::max(0.f, rgb[3 * i + c]));
                const float g = tmp.rgb[3 * i + c] / 255.f;  // composite mode: already bg outside the mask
                out[3 * i + c] = (uint8_t)std::lround(r * 255.f);
                gt[3 * i + c] = (uint8_t)std::lround(g * 255.f);
                const double d = (double)r - g;
                se += d * d;
                if (hasMask && in) sem += d * d;
            }
            nm += (hasMask && in) ? 1 : 0;
        }
        const double mse = se / ((double)t.W * t.H * 3);
        const double p = mse > 0 ? -10 * std::log10(mse) : 99.0;
        const double pm = nm > 0 ? (sem > 0 ? -10 * std::log10(sem / (nm * 3.0)) : 99.0) : 0.0;
        st.psnr += p; st.psnr_mask += pm; st.n++;
        if (!outDir.empty()) {
            char name[64];
            snprintf(name, sizeof(name), "%06d.png", id);
            writePng(outDir + "/render/" + name, out.data(), t.W, t.H, 3);
            writePng(outDir + "/gt/" + name, gt.data(), t.W, t.H, 3);
            if (hasMask) writePng(outDir + "/mask/" + name, tmp.mask.data(), t.W, t.H, 1);
        }
        if (perFrame) perFrame->push_back({{"frame", id}, {"camera", fr.camera}, {"sequence", fr.sequence}, {"time_index", fr.time_index},
                                           {"psnr", p}, {"psnr_mask", pm}});
    }
    if (st.n) { st.psnr /= st.n; st.psnr_mask /= st.n; }
    return st;
}

static std::vector<int> pick(const std::vector<int> &ids, int maxN) {
    if (maxN <= 0 || (int)ids.size() <= maxN) return ids;
    std::vector<int> o;
    for (int k = 0; k < maxN; k++) o.push_back(ids[(size_t)k * ids.size() / maxN]);
    return o;
}

// ---------------------------------------------------------------- avatar io

static void writeFaceAvatar(const std::string &dir, const Gaussians &g, const Take &t, const json &info) {
    fs::create_directories(dir);
    writePly(dir + "/gaussians.ply", g);
    std::vector<int32_t> bind(g.N);
    for (int64_t i = 0; i < g.N; i++) bind[i] = g.skin_idx[4 * i];
    writeNpy(dir + "/binding.npy", "<i4", {g.N}, bind.data());
    json j = info;
    j["schema"] = "kgs_face_avatar"; j["version"] = 1; j["N"] = g.N; j["triangles"] = t.F; j["vertices"] = t.V;
    j["topology_hash"] = t.topoHash;
    std::ofstream(dir + "/face_avatar.json") << j.dump(1);
}

static Gaussians readFaceAvatar(const std::string &dir, const Take &t, json *info = nullptr) {
    const int F = t.F;
    json j = json::parse(std::ifstream(dir + "/face_avatar.json"));
    if (j.value("schema", "") != "kgs_face_avatar") throw std::runtime_error("face avatar: bad face_avatar.json");
    if (j.value("topology_hash", "") != t.topoHash)
        throw std::runtime_error("face avatar: mesh topology/rest of the take differs from the one the avatar was trained on");
    if (info) *info = j;
    Gaussians g;
    readPly(dir + "/gaussians.ply", g);
    Npy b = readNpy(dir + "/binding.npy");
    if (b.numel() != g.N) throw std::runtime_error("face avatar: binding.npy size != N");
    std::vector<double> d = b.f64();
    g.skin_idx.assign((size_t)g.N * 4, 0);
    g.skin_w.assign((size_t)g.N * 4, 0.f);
    for (int64_t i = 0; i < g.N; i++) {
        if (d[i] < 0 || d[i] >= F) throw std::runtime_error("face avatar: binding out of range");
        g.skin_idx[4 * i] = (int32_t)d[i];
        g.skin_w[4 * i] = 1.f;
    }
    return g;
}

// ---------------------------------------------------------------- train

struct FaceOpts {
    std::string take, takeJson = "take.json", out, label = "run";
    int perTri = 1, shDegree = 3, evalMax = 0;   // evalMax 0 = every test frame
    float initOpacity = 0.3f, initPointSigma = 0.004f, initLocalScale = 0;
    // learned mesh correction (needs mesh/drivers.npy): 0 = off
    float corrLr = 0, corrL2 = 1e-2f, corrSmooth = 1.0f, ptvLr = 0;
    int corrFrom = 3000;
    double cacheGB = 6.0;
    // composite: GT outside the mask := background, RGB loss over the whole image + alpha-vs-mask loss (default)
    // masked:    RGB loss only inside the mask + alpha-vs-mask loss
    // full:      RGB loss over the whole image as stored (the take's background is already baked in)
    std::string loss = "composite";
    std::vector<float> bg;   // background colour override (3 numbers); default: take.json background, else black
};

static void resolveLoss(const FaceOpts &o, const Take &t, TrainConfig &cfg) {
    if (o.loss != "composite" && o.loss != "masked" && o.loss != "full") throw std::runtime_error("--loss must be composite|masked|full");
    for (float x : o.bg) if (!(x >= 0 && x <= 1)) throw std::runtime_error("--bg must be in [0,1]");
    if (o.bg.size() == 3) for (int k = 0; k < 3; k++) cfg.bg[k] = o.bg[k];
    else if (t.hasBg) for (int k = 0; k < 3; k++) cfg.bg[k] = t.bg[k];
    else if (o.loss == "full") throw std::runtime_error("--loss full needs a background (take.json or --bg)");
    cfg.rgb_full = o.loss != "masked";
}

static int cmdTrain(FaceOpts o, TrainConfig cfg) {
    auto t0 = std::chrono::steady_clock::now();
    Take t = readTake(o.take, o.takeJson);
    resolveLoss(o, t, cfg);
    cfg.sh_degree = o.shDegree;
    cfg.w_depth = 0;
    cfg.keep_one_per_bone = true;
    Rng R{cfg.seed + 100};
    Gaussians init = initOnMesh(t, o.perTri, o.shDegree, o.initOpacity, R, o.initPointSigma, o.initLocalScale);
    std::string err = checkSkin(init, t.F);
    if (!err.empty()) throw std::runtime_error("init binding: " + err);

    std::map<std::string, std::vector<int>> split;
    for (size_t i = 0; i < t.frames.size(); i++) split[t.frames[i].split].push_back((int)i);
    if (split["train"].empty()) throw std::runtime_error("ftake: no train frames");

    KgsView kv = viewOf(t);
    Trainer tr(dummySkeleton(t.F), init, kv, cfg);
    setTriRest(tr, t);
    FrameSource src(t, o.loss == "composite", (int64_t)(o.cacheGB * 1e9));
    for (int k = 0; k < 3; k++) src.bg[k] = cfg.bg[k];
    tr.frames.resize(t.frames.size());
    tr.train_ids = split["train"];
    tr.loader = [&](int id, Frame &F) { src.fill(id, F); };
    // ---- learned mesh correction: V'_t = V_t + corr·w_t. Gradient: the bone translation gradient dL/dc_f of each
    // triangle is shared by its three vertices (the rotation/scale dependence of the bone on the vertices is ignored);
    // plus L2 and a graph-Laplacian smoothness penalty on the applied offsets. Adam on corr.
    Corr corr;
    std::vector<std::pair<int, int>> edges;
    int itNow = 0;
    // vertices of the real mesh (carrier vertices are appended after them and are never corrected)
    int faceVerts = 0;
    for (int f = 0; f < t.F; f++) if (!t.carrier[f]) for (int k = 0; k < 3; k++) faceVerts = std::max(faceVerts, t.tris[3 * f + k] + 1);
    const int corrVn = t.D > 0 ? t.driverVerts : faceVerts;
    if (o.corrLr > 0 || o.ptvLr > 0) {
        if (o.corrLr > 0) {
            if (t.D == 0) throw std::runtime_error("--corr-lr needs mesh/drivers.npy in the ftake");
            corr.B.assign((size_t)t.driverVerts * 3 * t.D, 0.f);
            corr.m = corr.B; corr.v = corr.B;
        }
        if (o.ptvLr > 0) {
            corr.Vn = corrVn;
            corr.P.assign((size_t)t.T * corrVn * 3, 0.f);
            corr.pm = corr.P; corr.pv = corr.P; corr.pn.assign(t.T, 0);
        }
        src.corr = &corr;
        std::map<std::pair<int, int>, int> es;
        for (int f = 0; f < t.F; f++) for (int k = 0; k < 3; k++) {
            int a = t.tris[3 * f + k], b = t.tris[3 * f + (k + 1) % 3];
            if (a < corrVn && b < corrVn) es[std::minmax(a, b)] = 1;
        }
        for (auto &e : es) edges.push_back(e.first);
        tr.on_bone_grad = [&](int fid, const float *gb) {
            itNow++;
            if (itNow < o.corrFrom) return;
            const int mi = t.frames[fid].mesh_index, Vn = corrVn, D = t.D;
            const float *w = D > 0 ? &t.drivers[(size_t)mi * D] : nullptr;
            std::vector<double> g((size_t)t.V * 3, 0.0), d((size_t)Vn * 3, 0.0);
            {   // image gradient through the whole bone fit (rotation, scale and centroid), not just the centroid
                const std::vector<float> Vc = vertsOf(t, mi, &corr);
                const std::vector<float> Mc = ringBones(t.rest.data(), Vc.data(), t.tris.data(), t.F, t.rings);
                ringBonesBackward(t.rest.data(), Vc.data(), t.tris.data(), t.F, t.rings, Mc.data(), gb, g.data());
            }
            if (!corr.B.empty())
                for (int i = 0; i < Vn * 3; i++) { const float *b = &corr.B[(size_t)i * D]; for (int k = 0; k < D; k++) d[i] += b[k] * w[k]; }
            float *P = corr.P.empty() ? nullptr : &corr.P[(size_t)mi * Vn * 3];
            if (P) for (int i = 0; i < Vn * 3; i++) d[i] += P[i];
            for (int i = 0; i < Vn * 3; i++) g[i] += o.corrL2 * d[i];
            for (auto &e : edges) for (int c = 0; c < 3; c++) {
                const double df = o.corrSmooth * (d[3 * e.first + c] - d[3 * e.second + c]);
                g[3 * e.first + c] += df; g[3 * e.second + c] -= df;
            }
            const double b1 = 0.9, b2 = 0.999;
            if (P) {  // Adam on this mesh frame's own offsets (own step count: frames are visited at different rates)
                const int n = ++corr.pn[mi];
                corr.ptvSteps++;
                const double c1 = 1 - std::pow(b1, n), c2 = 1 - std::pow(b2, n);
                float *pm = &corr.pm[(size_t)mi * Vn * 3], *pv = &corr.pv[(size_t)mi * Vn * 3];
                for (int i = 0; i < Vn * 3; i++) {
                    pm[i] = (float)(b1 * pm[i] + (1 - b1) * g[i]);
                    pv[i] = (float)(b2 * pv[i] + (1 - b2) * g[i] * g[i]);
                    P[i] -= (float)(o.ptvLr * (pm[i] / c1) / (std::sqrt(pv[i] / c2) + 1e-12));
                }
            }
            if (corr.B.empty()) return;
            corr.steps++;
            const double bc1 = 1 - std::pow(b1, corr.steps), bc2 = 1 - std::pow(b2, corr.steps);
            for (int i = 0; i < Vn * 3; i++)
                for (int k = 0; k < D; k++) {
                    if (w[k] == 0) continue;  // this driver is inactive in this frame: no gradient, moments untouched
                    const size_t q = (size_t)i * D + k;
                    const double gr = g[i] * w[k];
                    corr.m[q] = (float)(b1 * corr.m[q] + (1 - b1) * gr);
                    corr.v[q] = (float)(b2 * corr.v[q] + (1 - b2) * gr * gr);
                    corr.B[q] -= (float)(o.corrLr * (corr.m[q] / bc1) / (std::sqrt(corr.v[q] / bc2) + 1e-12));
                }
        };
    }
    int deg = 0, degMax = 0;
    for (int m = 0; m < t.T; m += std::max(1, t.T / 50)) { bonesOf(t, m, &deg); degMax = std::max(degMax, deg); }
    fprintf(stderr, "[kgs-face] %s: %zu train / %zu test_view / %zu test_expr frames, %dx%d, mesh V=%d F=%d T=%d, N0=%lld, "
                    "degenerate triangles rest=%d, max per sampled frame=%d, %s loss\n",
            o.label.c_str(), split["train"].size(), split["test_view"].size(), split["test_expr"].size(), t.W, t.H, t.V, t.F,
            t.T, (long long)init.N, t.restDegenerate, degMax, o.loss.c_str());
    auto t1 = std::chrono::steady_clock::now();
    tr.train();
    auto t2 = std::chrono::steady_clock::now();

    Gaussians g = tr.download();
    json js;
    js["label"] = o.label; js["take"] = o.take; js["take_json"] = o.takeJson; js["iters"] = cfg.iters; js["seed"] = cfg.seed;
    js["N0"] = init.N; js["N"] = g.N; js["width"] = t.W; js["height"] = t.H;
    js["train_frames"] = split["train"].size();
    js["loss"] = o.loss; js["bg"] = {cfg.bg[0], cfg.bg[1], cfg.bg[2]}; js["init_points"] = t.initPts.size() / 3; js["sh_degree"] = o.shDegree; js["per_tri"] = o.perTri;
    js["w_pos"] = cfg.w_pos; js["w_scale"] = cfg.w_scale; js["pos_thresh"] = cfg.pos_thresh; js["scale_thresh"] = cfg.scale_thresh;
    js["grad_thresh"] = cfg.grad_thresh; js["densify_contrib"] = cfg.densify_contrib; js["densify_contrib_eps"] = cfg.densify_contrib_eps; js["percent_dense"] = cfg.percent_dense; js["max_gaussians"] = cfg.max_gaussians;
    js["densify_until"] = cfg.densify_until; js["lr_means"] = cfg.lr_means; js["ssim_weight"] = cfg.ssim_weight; js["w_mask"] = cfg.w_mask;
    js["reg_ga"] = cfg.reg_ga; js["opacity_reset_every"] = cfg.opacity_reset_every; js["opacity_reset_first"] = cfg.opacity_reset_first;
    js["prune_screen"] = cfg.prune_screen; js["prune_world"] = cfg.prune_world; js["lr_scales"] = cfg.lr_scales;
    js["densify_from"] = cfg.densify_from; js["densify_every"] = cfg.densify_every;
    js["lr_means_final"] = cfg.lr_means_final; js["sh_interval"] = cfg.sh_interval; js["init_opacity"] = o.initOpacity;
    js["init_local_scale"] = o.initLocalScale; js["init_point_sigma"] = o.initPointSigma; js["epoch_sampling"] = cfg.epoch_sampling;
    js["min_opacity"] = cfg.min_opacity; js["lr_opac"] = cfg.lr_opac; js["lr_quats"] = cfg.lr_quats; js["lr_dc"] = cfg.lr_dc;
    js["load_s"] = std::chrono::duration<double>(t1 - t0).count();
    js["train_s"] = std::chrono::duration<double>(t2 - t1).count();
    js["degenerate_rest_triangles"] = t.restDegenerate;
    js["carrier_triangles"] = std::count(t.carrier.begin(), t.carrier.end(), 1);
    if (corr.on()) {
        double mx = 0, rms = 0;
        // size of the correction over the training mesh frames
        std::vector<char> seen(t.T, 0);
        int64_t nn = 0;
        for (int id : split["train"]) {
            const int mi = t.frames[id].mesh_index;
            if (seen[mi]) continue;
            seen[mi] = 1;
            const std::vector<float> V1 = vertsOf(t, mi, &corr);   // applied offset = corrected − tracked
            const float *V0 = &t.verts[(size_t)mi * t.V * 3];
            for (int i = 0; i < corrVn; i++) {
                double dd = 0;
                for (int c = 0; c < 3; c++) { const double d1 = V1[3 * i + c] - V0[3 * i + c]; dd += d1 * d1; }
                mx = std::max(mx, std::sqrt(dd)); rms += dd; nn++;
            }
        }
        js["corr"] = {{"lr", o.corrLr}, {"ptv_lr", o.ptvLr}, {"l2", o.corrL2}, {"smooth", o.corrSmooth}, {"from", o.corrFrom}, {"steps", corr.steps}, {"ptv_steps", corr.ptvSteps}, {"verts_hash", corr.P.empty() ? std::string() : vertsHash(t)},
                      {"ptv_verts", corr.P.empty() ? 0 : corr.Vn}, {"ptv_hash", corr.P.empty() ? std::string() : fnvHex(corr.P.data(), corr.P.size() * sizeof(float))},
                      {"offset_rms_mm", std::sqrt(rms / std::max<int64_t>(nn, 1)) * 1000}, {"offset_max_mm", mx * 1000}};
        fprintf(stderr, "[kgs-face] mesh correction: offset RMS %.2f mm, max %.2f mm over training frames\n",
                std::sqrt(rms / std::max<int64_t>(nn, 1)) * 1000, mx * 1000);
    }
    writeFaceAvatar(o.out, g, t, js);
    if (!corr.B.empty()) writeNpy(o.out + "/corr.npy", "<f4", {t.driverVerts, 3, t.D}, corr.B.data());
    if (!corr.P.empty()) writeNpy(o.out + "/ptv.npy", "<f4", {t.T, corr.Vn, 3}, corr.P.data());
    else fs::remove(o.out + "/ptv.npy");   // a stale file from an earlier run in this folder must not survive
    if (corr.B.empty()) fs::remove(o.out + "/corr.npy");

    for (const char *sp : {"test_view", "test_expr", "train"}) {
        const std::vector<int> ids = pick(split[sp], std::string(sp) == "train" ? 20 : o.evalMax);
        if (ids.empty()) continue;
        json pf = json::array();
        EvalStat st = evalFrames(tr, t, src, ids, o.out + "/eval/" + sp, &pf);
        js["eval"][sp] = {{"frames", st.n}, {"of", split[sp].size()}, {"psnr", st.psnr}, {"psnr_mask", st.psnr_mask}, {"per_frame", pf}};
        fprintf(stderr, "[kgs-face] %s: %d frames, PSNR %.2f dB (in mask %.2f)\n", sp, st.n, st.psnr, st.psnr_mask);
    }
    std::ofstream(o.out + "/report.json") << js.dump(1);
    return 0;
}

static int cmdRender(const FaceOpts &o, const std::string &avatar, const std::string &splitName, int maxN, TrainConfig cfg, bool lossGiven,
                     bool alphaOnly = false, bool noPtv = false) {
    Take t = readTake(o.take, o.takeJson);
    json info;
    Gaussians g = readFaceAvatar(avatar, t, &info);
    FaceOpts o2 = o;                       // loss mode and background as trained, unless overridden on the command line
    if (!lossGiven && info.contains("loss")) o2.loss = info["loss"];
    if (o2.bg.empty() && info.contains("bg")) for (auto &x : info["bg"]) o2.bg.push_back(x);
    resolveLoss(o2, t, cfg);
    cfg.sh_degree = info.value("sh_degree", 3);
    KgsView kv = viewOf(t);
    Trainer tr(dummySkeleton(t.F), g, kv, cfg);
    FrameSource src(t, o2.loss == "composite", 0);
    for (int k = 0; k < 3; k++) src.bg[k] = cfg.bg[k];
    Corr corr;
    if (fs::exists(avatar + "/corr.npy")) {
        std::vector<int64_t> sh;
        corr.B = npyF32(avatar + "/corr.npy", sh);
        if (sh.size() != 3 || sh[0] != t.driverVerts || sh[1] != 3 || sh[2] != t.D) throw std::runtime_error("face avatar: corr.npy does not match the take's drivers");
        src.corr = &corr;
    }
    const bool ptvTrained = info.contains("corr") && info["corr"].value("ptv_lr", 0.0) > 0;
    if (ptvTrained && !noPtv) {   // the manifest decides, not the presence of a file
        if (!fs::exists(avatar + "/ptv.npy")) throw std::runtime_error("face avatar: trained with --ptv-lr but ptv.npy is missing (pass --no-ptv to render without it)");
        const json &jc = info["corr"];
        const std::string vh = jc.value("verts_hash", std::string()), ph = jc.value("ptv_hash", std::string());
        if (!vh.empty() && vh != vertsHash(t))
            throw std::runtime_error("face avatar: ptv.npy belongs to another tracked performance (pass --no-ptv for a new performance)");
        std::vector<int64_t> sh;
        corr.P = npyF32(avatar + "/ptv.npy", sh);
        const int64_t wantVn = jc.value("ptv_verts", 0);
        if (sh.size() != 3 || sh[0] != t.T || sh[1] > t.V || sh[2] != 3 || (wantVn > 0 && sh[1] != wantVn))
            throw std::runtime_error("face avatar: ptv.npy does not match the take's mesh frames");
        if (!ph.empty() && ph != fnvHex(corr.P.data(), corr.P.size() * sizeof(float)))
            throw std::runtime_error("face avatar: ptv.npy is not the file this avatar was trained with");
        corr.Vn = (int)sh[1];
        src.corr = &corr;
    }
    std::vector<int> ids;
    for (size_t i = 0; i < t.frames.size(); i++)
        if (t.frames[i].split == splitName || splitName == "all") ids.push_back((int)i);
    ids = pick(ids, maxN);
    json pf = json::array();
    if (alphaOnly) {
        EvalStat sa = evalFrames(tr, t, src, ids, o.out, nullptr, true);
        fprintf(stderr, "[kgs-face] alpha written for %d frames\n", sa.n);
        return 0;
    }
    EvalStat st = evalFrames(tr, t, src, ids, o.out, &pf);
    json js = {{"split", splitName}, {"frames", st.n}, {"psnr", st.psnr}, {"psnr_mask", st.psnr_mask}, {"per_frame", pf}};
    std::ofstream(o.out + "/render.json") << js.dump(1);
    fprintf(stderr, "[kgs-face] %s: %d frames, PSNR %.2f dB (in mask %.2f)\n", splitName.c_str(), st.n, st.psnr, st.psnr_mask);
    return 0;
}

// ---------------------------------------------------------------- check (synthetic take)

// Icosphere-like mesh: subdivided octahedron, radius r.
static void octaSphere(int sub, double r, std::vector<float> &V, std::vector<int32_t> &T) {
    std::vector<std::array<double, 3>> v = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    std::vector<std::array<int, 3>> f = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
    for (int s = 0; s < sub; s++) {
        std::map<std::pair<int, int>, int> mid;
        auto m = [&](int a, int b) {
            auto key = std::minmax(a, b);
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            std::array<double, 3> p;
            double n = 0;
            for (int k = 0; k < 3; k++) { p[k] = v[a][k] + v[b][k]; n += p[k] * p[k]; }
            n = std::sqrt(n);
            for (int k = 0; k < 3; k++) p[k] /= n;
            v.push_back(p);
            return mid[key] = (int)v.size() - 1;
        };
        std::vector<std::array<int, 3>> g;
        for (auto &t : f) {
            int a = m(t[0], t[1]), b = m(t[1], t[2]), c = m(t[2], t[0]);
            g.push_back({t[0], a, c}); g.push_back({a, t[1], b}); g.push_back({c, b, t[2]}); g.push_back({a, b, c});
        }
        f = g;
    }
    for (auto &p : v) for (int k = 0; k < 3; k++) V.push_back((float)(r * p[k]));
    for (auto &t : f) for (int k = 0; k < 3; k++) T.push_back(t[k]);
}

static double boneAngleDeg(const float *m) {  // rotation angle of the linear part (scale removed)
    const double k = std::sqrt((double)m[0] * m[0] + (double)m[4] * m[4] + (double)m[8] * m[8]);
    return std::acos(std::min(1.0, std::max(-1.0, ((m[0] + m[5] + m[10]) / k - 1) / 2))) * 180 / M_PI;
}

static bool checkBones() {
    std::vector<float> V;
    std::vector<int32_t> T;
    octaSphere(2, 0.1, V, T);
    const int F = (int)T.size() / 3;
    TriRings rg = triangleRings(T.data(), F);
    // 1. rest → current by a known similarity: every bone must equal it
    const double c = std::cos(0.7), s = std::sin(0.7), k = 1.3, tr[3] = {0.02, -0.01, 0.05};
    std::vector<float> W(V.size());
    for (size_t i = 0; i < V.size() / 3; i++) {
        const double x = V[3 * i], y = V[3 * i + 1], z = V[3 * i + 2];
        W[3 * i] = (float)(k * (c * x - s * y) + tr[0]); W[3 * i + 1] = (float)(k * (s * x + c * y) + tr[1]); W[3 * i + 2] = (float)(k * z + tr[2]);
    }
    std::vector<float> M = ringBones(V.data(), W.data(), T.data(), F, rg);
    const double ref[12] = {k * c, -k * s, 0, tr[0], k * s, k * c, 0, tr[1], 0, 0, k, tr[2]};
    double e = 0;
    for (int f = 0; f < F; f++) for (int i = 0; i < 12; i++) e = std::max(e, std::fabs(M[(size_t)f * 12 + i] - ref[i]));
    // 2. an isolated (carrier) triangle moved rigidly: exact, although its ring is planar
    std::vector<float> V1 = {0, 0, 0, 0.2f, 0, 0, 0, 0.2f, 0}, W1(9);
    std::vector<int32_t> T1 = {0, 1, 2};
    for (int i = 0; i < 3; i++) { const double x = V1[3 * i], y = V1[3 * i + 1], z = V1[3 * i + 2]; W1[3 * i] = (float)(c * x - s * y + tr[0]); W1[3 * i + 1] = (float)(s * x + c * y + tr[1]); W1[3 * i + 2] = (float)(z + tr[2]); }
    std::vector<float> Mc = ringBones(V1.data(), W1.data(), T1.data(), 1, triangleRings(T1.data(), 1));
    const double refc[12] = {c, -s, 0, tr[0], s, c, 0, tr[1], 0, 0, 1, tr[2]};
    double ec = 0;
    for (int i = 0; i < 12; i++) ec = std::max(ec, std::fabs(Mc[i] - refc[i]));
    // 3. triangle 0 collapses to a sliver (height x0.02) and then folds through its base (height x-0.3): its bone
    //    must keep roughly the orientation of the neighbourhood instead of spinning
    double worst = 0;
    for (float hgt : {0.02f, -0.3f}) {
        std::vector<float> S2 = V;
        const int a0 = T[0], b0 = T[1], c0 = T[2];
        for (int kk = 0; kk < 3; kk++) S2[3 * c0 + kk] = 0.5f * (V[3 * a0 + kk] + V[3 * b0 + kk]) + hgt * (V[3 * c0 + kk] - 0.5f * (V[3 * a0 + kk] + V[3 * b0 + kk]));
        std::vector<float> M3 = ringBones(V.data(), S2.data(), T.data(), F, rg);
        worst = std::max(worst, boneAngleDeg(M3.data()));
    }
    // 4. every vertex of a triangle at one point: finite, counted
    std::vector<float> D(9, 0.05f);
    int bad = 0;
    std::vector<float> M2 = ringBones(V1.data(), D.data(), T1.data(), 1, triangleRings(T1.data(), 1), &bad);
    bool fin = true;
    for (float x : M2) fin = fin && std::isfinite(x);
    // 5. adjoint of the fit against central differences of L = Σ gM·M (random gM), on the deformed sphere
    double gerr = 0;
    {
        std::vector<float> gM((size_t)F * 12), Wd = W;
        uint32_t rs = 12345;
        auto rnd = [&]() { rs = rs * 1664525u + 1013904223u; return (double)(rs >> 8) / (1 << 24) - 0.5; };
        for (float &x : gM) x = (float)rnd();
        for (float &x : Wd) x += (float)(0.01 * rnd());                    // non-similarity deformation
        std::vector<double> gV(Wd.size(), 0.0);
        std::vector<float> M0 = ringBones(V.data(), Wd.data(), T.data(), F, rg);
        ringBonesBackward(V.data(), Wd.data(), T.data(), F, rg, M0.data(), gM.data(), gV.data());
        auto L = [&](const std::vector<float> &X) {
            std::vector<float> Mx = ringBones(V.data(), X.data(), T.data(), F, rg);
            double l = 0;
            for (size_t i = 0; i < Mx.size(); i++) l += (double)gM[i] * Mx[i];
            return l;
        };
        for (int trial = 0; trial < 8; trial++) {                          // 8 random directions
            std::vector<float> dir(Wd.size()), Xp = Wd, Xn = Wd;
            double an = 0;
            const double h = 2e-3;
            for (size_t i = 0; i < dir.size(); i++) { dir[i] = (float)rnd(); an += gV[i] * dir[i]; Xp[i] += (float)(h * dir[i]); Xn[i] -= (float)(h * dir[i]); }
            const double fd = (L(Xp) - L(Xn)) / (2 * h);
            gerr = std::max(gerr, std::fabs(fd - an) / std::max(1e-9, std::fabs(fd)));
        }
    }
    // 6. forward fallback (scale 0.0005 is outside the accepted range, A = I): the adjoint must give no ring gradient
    double gfb = 0;
    {
        std::vector<float> Wf(9), gM1(12, 0.f);
        for (int i = 0; i < 9; i++) Wf[i] = 0.0005f * V1[i];
        gM1[0] = gM1[5] = gM1[10] = 1.f;   // L = trace(A)
        TriRings r1 = triangleRings(T1.data(), 1);
        std::vector<float> Mf = ringBones(V1.data(), Wf.data(), T1.data(), 1, r1);
        std::vector<double> gVf(9, 0.0);
        ringBonesBackward(V1.data(), Wf.data(), T1.data(), 1, r1, Mf.data(), gM1.data(), gVf.data());
        for (double x : gVf) gfb = std::max(gfb, std::fabs(x));
    }
    fprintf(stderr, "[check] bones: known similarity max abs err %.2e (limit 1e-5); rigid carrier triangle %.2e (limit 1e-5); "
                    "collapsing/folding triangle rotates %.1f deg (limit 35); point-collapse degenerate %d (=1), finite %d; "
                    "fit adjoint vs central difference rel err %.2e (limit 2e-2), in the fallback branch %.1e (=0)\n", e, ec, worst, bad, (int)fin, gerr, gfb);
    return e < 1e-5 && ec < 1e-5 && worst < 35 && bad == 1 && fin && gerr < 2e-2 && gfb == 0;
}

static bool checkProjectionCase(int W, int H, double cx, double cy) {
    Take t;
    t.W = W; t.H = H; t.T = 1;
    t.rest = {0, 0, 0, 0.01f, 0, 0, 0, 0.01f, 0};
    t.tris = {0, 1, 2};
    t.V = 3; t.F = 1;
    t.verts = t.rest;
    finishMesh(t);
    Rng R{3};
    Gaussians g = initOnMesh(t, 1, 0, 0.99f, R);
    const double P[3] = {0.031, -0.047, -0.52};  // camera-frame point (OpenGL: −z forward)
    for (int k = 0; k < 3; k++) { g.means[k] = (float)P[k]; g.scales[k] = std::log(0.0015f); g.f_dc[k] = 1.5f; }
    const double fx = 1310.5, fy = 1295.25;
    const double I[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    TrainConfig cfg;
    cfg.sh_degree = 0;
    KgsView kv = viewOf(t);
    Trainer tr(dummySkeleton(1), g, kv, cfg);
    std::vector<float> rgb;
    msplat_gpu_sync();
    kgs_set_capacity_multiplier(4096);  // N = 1: the default N*48 intersection capacity cannot hold one tile list
    tr.setCam(makeCam(W, H, fx, fy, cx, cy, I));
    std::vector<float> ident = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    tr.render(ident, rgb);
    kgs_set_capacity_multiplier(48);
    double sw = 0, su = 0, sv = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { const double w = rgb[3 * ((size_t)y * W + x)]; sw += w; su += w * (x + 0.5); sv += w * (y + 0.5); }
    const double u = fx * P[0] / (-P[2]) + cx, v = -fy * P[1] / (-P[2]) + cy;
    const double du = su / sw - u, dv = sv / sw - v;
    fprintf(stderr, "[check] projection %dx%d cx=%.2f cy=%.2f: centroid error (%.3f, %.3f) px (limit 0.1), mass %.1f\n", W, H, cx, cy, du, dv, sw);
    return sw > 0 && std::fabs(du) < 0.1 && std::fabs(dv) < 0.1;
}

// One small opaque Gaussian: the image centroid must sit where the pinhole model of the contract puts it
// (u = fx·x/(−z) + cx, v = −fy·y/(−z) + cy; pixel centres at +0.5), also for non-square, off-centre cameras.
static bool checkProjection() {
    bool ok = true;
    ok = checkProjectionCase(560, 800, 280, 400) && ok;
    ok = checkProjectionCase(560, 800, 306.75, 376.4) && ok;
    ok = checkProjectionCase(550, 802, 275, 401) && ok;
    ok = checkProjectionCase(550, 802, 301.75, 377.4) && ok;
    return ok;
}

static int cmdCheck(const std::string &outDir) {
    bool ok = checkBones();
    ok = checkProjection() && ok;
    // synthetic take: sphere mesh deforming over T frames, 8 cameras on a ring + 1 held-out, GT rendered from a
    // ground-truth avatar (random colours per triangle) with the same engine; trained from a grey init.
    const int W = 320, H = 320, T = 10;
    Take t;
    t.dir = outDir + "/take";
    t.W = W; t.H = H; t.T = T;
    octaSphere(3, 0.1, t.rest, t.tris);
    t.V = (int)t.rest.size() / 3; t.F = (int)t.tris.size() / 3;
    Rng R{7};
    for (int k = 0; k < T; k++) {  // stretch + bend + translate
        const double sy = 1 + 0.25 * std::sin(k * 0.9), bend = 0.6 * std::sin(k * 0.5), tx = 0.01 * std::cos(k * 1.3);
        for (int i = 0; i < t.V; i++) {
            const double x = t.rest[3 * i], y = t.rest[3 * i + 1] * sy, z = t.rest[3 * i + 2];
            const double a = bend * y / 0.1 * 0.5;
            t.verts.push_back((float)(std::cos(a) * x - std::sin(a) * z + tx));
            t.verts.push_back((float)y);
            t.verts.push_back((float)(std::sin(a) * x + std::cos(a) * z));
        }
    }
    finishMesh(t);
    const int NC = 9;
    std::vector<CamCPU> cams;
    std::vector<std::array<double, 16>> c2w;
    for (int c = 0; c < NC; c++) {
        const double az = 2 * M_PI * c / NC, el = 0.25 * std::sin(c * 2.1), d = 0.45;
        const double eye[3] = {d * std::sin(az) * std::cos(el), d * std::sin(el), d * std::cos(az) * std::cos(el)};
        double zc[3] = {eye[0] / d, eye[1] / d, eye[2] / d};  // camera +z (backward) points away from the origin
        double xc[3] = {zc[2], 0, -zc[0]};                    // up × z
        const double nx = std::sqrt(xc[0] * xc[0] + xc[2] * xc[2]);
        for (double &x : xc) x /= nx;
        double yc[3] = {zc[1] * xc[2] - zc[2] * xc[1], zc[2] * xc[0] - zc[0] * xc[2], zc[0] * xc[1] - zc[1] * xc[0]};
        std::array<double, 16> m = {xc[0], yc[0], zc[0], eye[0], xc[1], yc[1], zc[1], eye[1], xc[2], yc[2], zc[2], eye[2], 0, 0, 0, 1};
        c2w.push_back(m);
        cams.push_back(makeCam(W, H, 380, 380, W / 2.0, H / 2.0, m.data()));
    }
    // ground-truth avatar
    Gaussians gt = initOnMesh(t, 2, 0, 0.95f, R);
    std::vector<float> triCol((size_t)t.F * 3);
    for (auto &x : triCol) x = (float)R.u();
    for (int64_t i = 0; i < gt.N; i++) for (int c = 0; c < 3; c++) gt.f_dc[3 * i + c] = (triCol[3 * gt.skin_idx[4 * i] + c] - 0.5f) / 0.28209479f;
    TrainConfig cfg;
    cfg.sh_degree = 0; cfg.w_depth = 0;
    KgsView kv = viewOf(t);
    fs::create_directories(t.dir + "/images"); fs::create_directories(t.dir + "/masks"); fs::create_directories(t.dir + "/mesh");
    json frames = json::array();
    {
        Trainer gtr(dummySkeleton(t.F), gt, kv, cfg);
        std::vector<float> rgb, alpha;
        std::vector<uint8_t> img((size_t)W * H * 3), msk((size_t)W * H);
        for (int k = 0; k < T; k++) for (int c = 0; c < NC; c++) {
            msplat_gpu_sync();
            gtr.setCam(cams[c]);
            gtr.render(bonesOf(t, k), rgb, &alpha);
            for (size_t i = 0; i < (size_t)W * H; i++) {
                msk[i] = alpha[i] > 0.5f ? 255 : 0;
                for (int ch = 0; ch < 3; ch++) img[3 * i + ch] = (uint8_t)std::lround(std::min(1.f, std::max(0.f, rgb[3 * i + ch])) * 255.f);
            }
            char name[64];
            snprintf(name, sizeof(name), "t%02d_c%d.png", k, c);
            writePng(t.dir + "/images/" + name, img.data(), W, H, 3);
            writePng(t.dir + "/masks/" + name, msk.data(), W, H, 1);
            const char *sp = k >= T - 2 ? "test_expr" : (c == NC - 1 ? "test_view" : "train");
            frames.push_back({{"image", std::string("images/") + name}, {"mask", std::string("masks/") + name}, {"fx", 380}, {"fy", 380},
                              {"cx", W / 2.0}, {"cy", H / 2.0}, {"world_from_camera", c2w[c]}, {"mesh_index", k}, {"time_index", k},
                              {"camera", std::to_string(c)}, {"sequence", "synthetic"}, {"split", sp}});
        }
    }
    msplat_gpu_sync();
    json tj = {{"schema", "kgs_ftake"}, {"version", 1}, {"width", W}, {"height", H}, {"units", "m"}, {"source", "kgs-face check (synthetic)"},
               {"background", {0, 0, 0}}, {"frames", frames}};
    std::ofstream(t.dir + "/take.json") << tj.dump(1);
    writeNpy(t.dir + "/mesh/triangles.npy", "<i4", {t.F, 3}, t.tris.data());
    writeNpy(t.dir + "/mesh/rest.npy", "<f4", {t.V, 3}, t.rest.data());
    writeNpy(t.dir + "/mesh/vertices.npy", "<f4", {T, t.V, 3}, t.verts.data());

    json rep;
    for (const char *mode : {"composite", "masked", "full"}) {
        FaceOpts o;
        o.take = t.dir; o.out = outDir + "/avatar_" + mode; o.label = std::string("check-") + mode;
        o.shDegree = 0; o.perTri = 1; o.loss = mode; o.evalMax = 20;
        TrainConfig c2;
        c2.iters = 1500; c2.percent_dense = 0.0025f; c2.w_pos = 0.01f; c2.w_scale = 0.01f; c2.log_every = 500;
        cmdTrain(o, c2);
        json r = json::parse(std::ifstream(o.out + "/report.json"));
        const double pv = r["eval"]["test_view"]["psnr"], pe = r["eval"]["test_expr"]["psnr"];
        const bool pass = pv >= 26.0 && pe >= 24.0;
        fprintf(stderr, "[check] %s: held-out camera PSNR %.2f (limit 26), held-out deformation %.2f (limit 24): %s\n", o.label.c_str(), pv,
                pe, pass ? "ok" : "FAIL");
        rep[o.label] = {{"test_view_psnr", pv}, {"test_expr_psnr", pe}, {"pass", pass}};
        ok = ok && pass;
        if (std::string(mode) == "composite") {  // written avatar, loaded again, renders the same eval frames
            FaceOpts o3 = o;
            o3.out = outDir + "/reload";
            cmdRender(o3, o.out, "test_view", 0, TrainConfig(), false);
            json r2 = json::parse(std::ifstream(o3.out + "/render.json"));
            const double d = std::fabs(r2["psnr"].get<double>() - pv);
            fprintf(stderr, "[check] save -> load -> render: PSNR difference %.4f dB (limit 0.01)\n", d);
            rep["reload_psnr_diff"] = d;
            ok = ok && d < 0.01;
        }
    }
    rep["all_pass"] = ok;
    std::ofstream(outDir + "/check.json") << rep.dump(1);
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------- main

int main(int argc, char **argv) {
    CLI::App app{"kgs-face: mesh-bound Gaussian head avatar (KineticGS face path) on msplat"};
    app.require_subcommand(1);
    FaceOpts o;
    TrainConfig cfg;
    cfg.iters = 30000;
    cfg.percent_dense = 0.0025f;   // 1% of a ~0.25 m head
    cfg.grad_thresh = 1e-3f;
    cfg.w_pos = 0.01f; cfg.w_scale = 0.01f;
    bool noDensify = false, alphaOnly = false, noPtv = false;
    std::string avatar, splitName = "test_view";
    int maxN = 0;
    auto *chk = app.add_subcommand("check", "synthetic take: bones, train, held-out PSNR");
    chk->add_option("--out", o.out)->required();
    auto *trn = app.add_subcommand("train", "train a mesh-bound avatar from an ftake");
    auto *rnd = app.add_subcommand("render", "render a split of an ftake with a trained avatar");
    for (auto *c : {trn, rnd}) {
        c->add_option("--take", o.take)->required();
        c->add_option("--take-json", o.takeJson, "alternative take.json inside the ftake (other splits / camera subsets)");
        c->add_option("--out", o.out)->required();
        c->add_option("--loss", o.loss, "composite (default) | masked | full");
        c->add_option("--bg", o.bg, "background colour r g b in [0,1] (default: take.json background, else black)")->expected(3);
    }
    trn->add_option("-n,--iters", cfg.iters);
    trn->add_option("--label", o.label);
    trn->add_option("--per-tri", o.perTri, "initial Gaussians per triangle");
    trn->add_option("--sh-degree", o.shDegree);
    trn->add_option("--init-opacity", o.initOpacity);
    trn->add_option("--init-local-scale", o.initLocalScale, "isotropic start scale in triangle units (GaussianAvatars: 1); 0 = flat 0.5/0.5/0.15");
    bool noEpoch = false;
    trn->add_flag("--sample-with-replacement", noEpoch, "old behaviour: draw training frames with replacement instead of shuffled epochs");
    trn->add_option("--init-point-sigma", o.initPointSigma, "start size (m) of mesh/init_points Gaussians");
    trn->add_option("--corr-lr", o.corrLr, "learn mesh correction linear in mesh/drivers.npy (Adam step in m; 0 = off)");
    trn->add_option("--ptv-lr", o.ptvLr, "learn free per-mesh-frame vertex offsets for mesh frames with training views (Adam step in m; 0 = off); uses --corr-l2/--corr-smooth/--corr-from");
    trn->add_option("--corr-l2", o.corrL2);
    trn->add_option("--corr-smooth", o.corrSmooth);
    trn->add_option("--corr-from", o.corrFrom, "first iteration with mesh correction updates");
    trn->add_option("--eval-max", o.evalMax, "frames rendered per test split after training");
    trn->add_option("--cache-gb", o.cacheGB, "RAM for decoded training frames");
    trn->add_option("--max-gaussians", cfg.max_gaussians);
    trn->add_option("--grad-thresh", cfg.grad_thresh);
    trn->add_flag("--densify-contrib", cfg.densify_contrib, "densification counts only views with a screen gradient above --densify-contrib-eps");
    trn->add_option("--densify-contrib-eps", cfg.densify_contrib_eps, "per-view screen-gradient floor for --densify-contrib (default 0: any non-zero)");
    trn->add_option("--percent-dense", cfg.percent_dense);
    trn->add_option("--densify-until", cfg.densify_until);
    trn->add_option("--densify-from", cfg.densify_from);
    trn->add_option("--densify-every", cfg.densify_every);
    trn->add_flag("--no-densify", noDensify);
    trn->add_option("--ssim-weight", cfg.ssim_weight);
    trn->add_option("--w-mask", cfg.w_mask);
    trn->add_option("--w-pos", cfg.w_pos, "triangle-local position hinge weight (0 = off)");
    trn->add_option("--pos-thresh", cfg.pos_thresh);
    trn->add_option("--w-scale", cfg.w_scale, "triangle-local scale hinge weight (0 = off)");
    trn->add_option("--scale-thresh", cfg.scale_thresh);
    trn->add_option("--lr-means", cfg.lr_means);
    trn->add_option("--lr-scales", cfg.lr_scales);
    trn->add_flag("--reg-ga", cfg.reg_ga, "GaussianAvatars form of the hinges: mean over visible, linear (use --w-pos 0.01 --w-scale 1)");
    trn->add_option("--opacity-reset-every", cfg.opacity_reset_every);
    trn->add_flag("--opacity-reset-first", cfg.opacity_reset_first, "also reset opacity at --densify-from (GaussianAvatars does this on white background)");
    trn->add_option("--prune-screen", cfg.prune_screen, "KGS-only experiment (the reference's screen test never fires): prune above this screen radius, px; needs --opacity-reset-every");
    trn->add_option("--prune-world", cfg.prune_world, "prune Gaussians with world scale above this many metres (after the first opacity reset interval; needs --opacity-reset-every)");
    trn->add_option("--lr-means-final", cfg.lr_means_final);
    trn->add_option("--sh-interval", cfg.sh_interval);
    trn->add_option("--seed", cfg.seed);
    trn->add_option("--log-every", cfg.log_every);
    rnd->add_option("--avatar", avatar)->required();
    rnd->add_option("--split", splitName, "train | test_view | test_expr | all");
    rnd->add_flag("--alpha-only", alphaOnly, "write only OUT/alpha/<image stem>.png (rendered coverage)");
    rnd->add_option("--max", maxN);
    rnd->add_flag("--no-ptv", noPtv, "ignore the per-time mesh refinement (new performance, or ablation)");
    CLI11_PARSE(app, argc, argv);
    try {
        cfg.densify = !noDensify;
        cfg.epoch_sampling = !noEpoch;
        if (*chk) return cmdCheck(o.out);
        if (*trn) return cmdTrain(o, cfg);
        if (*rnd) return cmdRender(o, avatar, splitName, maxN, cfg, rnd->count("--loss") > 0, alphaOnly, noPtv);
    } catch (const std::exception &e) {
        fprintf(stderr, "kgs-face: %s\n", e.what());
        return 2;
    }
    return 0;
}
