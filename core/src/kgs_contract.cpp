// KineticGS interface contract v1.2 (+ v1.2.1 portrait views): .npy, skeleton.json, pose/, views.json,
// avatar/ (PLY dialect + skinning), kinematics. See kgs_avatar.hpp.
#include "kgs_avatar.hpp"
#include "loaders.hpp"
#include "msplat.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <atomic>
#include <cmath>
#include <dispatch/dispatch.h>
#include <map>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace kgs {

// ============================== .npy ==========================================

static size_t descrSize(const std::string &d) {
    if (d.size() < 3) throw std::runtime_error("npy: bad descr " + d);
    return (size_t)std::stoi(d.substr(2));
}

int64_t Npy::numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
}

std::vector<double> Npy::f64() const {
    const int64_t n = numel();
    std::vector<double> out(n);
    const char kind = descr[1];
    const size_t sz = descrSize(descr);
    const uint8_t *p = bytes.data();
    for (int64_t i = 0; i < n; i++, p += sz) {
        if (kind == 'f' && sz == 4) { float v; memcpy(&v, p, 4); out[i] = v; }
        else if (kind == 'f' && sz == 8) { double v; memcpy(&v, p, 8); out[i] = v; }
        else if (kind == 'i' && sz == 8) { int64_t v; memcpy(&v, p, 8); out[i] = (double)v; }
        else if (kind == 'i' && sz == 4) { int32_t v; memcpy(&v, p, 4); out[i] = v; }
        else if (kind == 'u' && sz == 4) { uint32_t v; memcpy(&v, p, 4); out[i] = v; }
        else if (kind == 'u' && sz == 1) { out[i] = *p; }
        else if (kind == 'b' && sz == 1) { out[i] = *p; }
        else throw std::runtime_error("npy: unsupported dtype " + descr);
    }
    return out;
}

std::vector<float> Npy::f32() const {
    if (descr == "<f4") {
        std::vector<float> out(numel());
        memcpy(out.data(), bytes.data(), out.size() * 4);
        return out;
    }
    auto d = f64();
    return std::vector<float>(d.begin(), d.end());
}

Npy readNpy(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npy: cannot open " + path);
    char magic[6];
    f.read(magic, 6);
    if (!f || memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("npy: bad magic " + path);
    uint8_t ver[2];
    f.read((char *)ver, 2);
    uint32_t hlen = 0;
    if (ver[0] == 1) { uint16_t h; f.read((char *)&h, 2); hlen = h; }
    else { f.read((char *)&hlen, 4); }
    std::string header(hlen, '\0');
    f.read(&header[0], hlen);
    if (!f) throw std::runtime_error("npy: short header " + path);

    auto field = [&](const std::string &key) -> std::string {
        auto k = header.find("'" + key + "'");
        if (k == std::string::npos) throw std::runtime_error("npy: no " + key + " in " + path);
        return header.substr(header.find(':', k) + 1);
    };
    Npy n;
    {
        std::string d = field("descr");
        auto a = d.find('\''), b = d.find('\'', a + 1);
        n.descr = d.substr(a + 1, b - a - 1);
        if (n.descr[0] == '|') n.descr[0] = '<';  // single-byte types
        if (n.descr[0] != '<') throw std::runtime_error("npy: not little-endian " + path + " " + n.descr);
    }
    if (field("fortran_order").find("True") < field("fortran_order").find(','))
        throw std::runtime_error("npy: fortran order unsupported " + path);
    {
        std::string s = field("shape");
        auto a = s.find('('), b = s.find(')');
        std::stringstream ss(s.substr(a + 1, b - a - 1));
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok.find_first_not_of(" ") == std::string::npos) continue;
            n.shape.push_back(std::stoll(tok));
        }
    }
    n.bytes.resize((size_t)n.numel() * descrSize(n.descr));
    f.read((char *)n.bytes.data(), n.bytes.size());
    if ((size_t)f.gcount() != n.bytes.size()) throw std::runtime_error("npy: short data " + path);
    return n;
}

void writeNpy(const std::string &path, const std::string &descr, const std::vector<int64_t> &shape,
              const void *data) {
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); i++) sh += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
    sh += ")";
    std::string d = descr;
    if (descrSize(d) == 1) d[0] = '|';
    std::string header = "{'descr': '" + d + "', 'fortran_order': False, 'shape': " + sh + ", }";
    size_t total = 10 + header.size() + 1;
    header += std::string((64 - total % 64) % 64, ' ') + "\n";
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npy: cannot write " + path);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)header.size();
    f.write((const char *)&hl, 2);
    f.write(header.data(), header.size());
    int64_t n = 1;
    for (auto s : shape) n *= s;
    f.write((const char *)data, n * descrSize(descr));
}

// ============================== rotations =====================================

Mat34 quatToMat(const Quat &q0, const double t[3]) {
    double n = std::sqrt(q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2] + q0[3] * q0[3]);
    if (!(n > 0)) throw std::runtime_error("zero quaternion");
    double w = q0[0] / n, x = q0[1] / n, y = q0[2] / n, z = q0[3] / n;
    return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), t[0],
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), t[1],
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), t[2]};
}

Mat34 mul(const Mat34 &a, const Mat34 &b) {
    Mat34 c{};
    for (int r = 0; r < 3; r++) {
        for (int k = 0; k < 4; k++) {
            double s = 0;
            for (int m = 0; m < 3; m++) s += a[r * 4 + m] * b[m * 4 + k];
            c[r * 4 + k] = s + (k == 3 ? a[r * 4 + 3] : 0.0);
        }
    }
    return c;
}

Mat34 invAffine(const Mat34 &a) {
    // general 3x3 inverse (bone matrices of blended poses are affine, not always rigid)
    const double *m = a.data();
    double A[9] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]};
    double det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
    if (std::fabs(det) < 1e-12) throw std::runtime_error("singular transform");
    double I[9] = {(A[4] * A[8] - A[5] * A[7]) / det, (A[2] * A[7] - A[1] * A[8]) / det, (A[1] * A[5] - A[2] * A[4]) / det,
                   (A[5] * A[6] - A[3] * A[8]) / det, (A[0] * A[8] - A[2] * A[6]) / det, (A[2] * A[3] - A[0] * A[5]) / det,
                   (A[3] * A[7] - A[4] * A[6]) / det, (A[1] * A[6] - A[0] * A[7]) / det, (A[0] * A[4] - A[1] * A[3]) / det};
    Mat34 r{};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) r[i * 4 + j] = I[i * 3 + j];
        r[i * 4 + 3] = -(I[i * 3 + 0] * m[3] + I[i * 3 + 1] * m[7] + I[i * 3 + 2] * m[11]);
    }
    return r;
}

Quat quatMul(const Quat &a, const Quat &b) {
    return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}

Quat matToQuat(const double R[9]) {
    double tr = R[0] + R[4] + R[8];
    Quat q;
    if (tr > 0) {
        double s = std::sqrt(tr + 1.0) * 2;
        q = {0.25 * s, (R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s};
    } else if (R[0] > R[4] && R[0] > R[8]) {
        double s = std::sqrt(1.0 + R[0] - R[4] - R[8]) * 2;
        q = {(R[7] - R[5]) / s, 0.25 * s, (R[1] + R[3]) / s, (R[2] + R[6]) / s};
    } else if (R[4] > R[8]) {
        double s = std::sqrt(1.0 + R[4] - R[0] - R[8]) * 2;
        q = {(R[2] - R[6]) / s, (R[1] + R[3]) / s, 0.25 * s, (R[5] + R[7]) / s};
    } else {
        double s = std::sqrt(1.0 + R[8] - R[0] - R[4]) * 2;
        q = {(R[3] - R[1]) / s, (R[2] + R[6]) / s, (R[5] + R[7]) / s, 0.25 * s};
    }
    if (q[0] < 0) for (auto &c : q) c = -c;
    return q;
}

// ============================== skeleton ======================================

static std::string f6(double v) {
    std::string b(std::snprintf(nullptr, 0, "%.6f", v), '\0');  // full width: |v| up to ~1e308 (Codex avatar-baglama-4 #10)
    std::snprintf(b.data(), b.size() + 1, "%.6f", v);
    return b == "-0.000000" ? "0.000000" : b;
}

static std::string sha256hex(const std::string &s) {
    unsigned char d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(s.data(), (CC_LONG)s.size(), d);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(hex + 2 * i, 3, "%02x", d[i]);
    return hex;
}

void skeletonHashes(const Skeleton &s, std::string &topo, std::string &skel, std::string *skel_v1) {
    // §3 v1.2: binary64 inputs, no normalisation/downcast; v2 = root line carries |tx,ty,tz
    std::string a, b, c;
    for (size_t i = 0; i < s.joints.size(); i++) {
        const Joint &j = s.joints[i];
        Quat q = j.rest_q;
        double first_nz = 0;
        for (int k = 1; k < 4; k++) if (q[k] != 0) { first_nz = q[k]; break; }
        if (q[0] < 0 || (q[0] == 0 && first_nz < 0)) for (auto &x : q) x = -x;
        double L = std::sqrt(j.rest_t[0] * j.rest_t[0] + j.rest_t[1] * j.rest_t[1] + j.rest_t[2] * j.rest_t[2]);
        double d[3] = {0, 0, 0};
        if (j.parent >= 0 && L > 0) for (int k = 0; k < 3; k++) d[k] = j.rest_t[k] / L;
        std::string line = j.name + "|" + std::to_string(j.parent) + "|" + f6(q[0]) + "," + f6(q[1]) + "," + f6(q[2]) +
                           "," + f6(q[3]) + "|" + f6(d[0]) + "," + f6(d[1]) + "," + f6(d[2]);
        if (i) { a += "\n"; b += "\n"; c += "\n"; }
        a += line;
        b += line + "|" + f6(L);
        c += line + "|" + (j.parent < 0 ? f6(j.rest_t[0]) + "," + f6(j.rest_t[1]) + "," + f6(j.rest_t[2]) : f6(L));
    }
    topo = sha256hex(a);
    skel = sha256hex(c);
    if (skel_v1) *skel_v1 = sha256hex(b);
}

std::string skeletonError(const Skeleton &s) {
    if (s.joints.empty()) return "no joints";
    for (size_t i = 0; i < s.joints.size(); i++) {
        const Joint &J = s.joints[i];
        if (J.name.empty()) return "empty joint name at " + std::to_string(i);
        for (unsigned char ch : J.name)
            if (ch == '|' || ch < 32 || ch == 127) return "forbidden character in joint name at " + std::to_string(i);
        if (i == 0 ? J.parent != -1 : !(J.parent >= 0 && J.parent < (int)i)) return "bad parent at joint " + J.name;
        for (int k = 0; k < 3; k++) if (!std::isfinite(J.rest_t[k])) return "non-finite rest_translation at " + J.name;
        for (int k = 0; k < 4; k++) if (!std::isfinite(J.rest_q[k])) return "non-finite rest_rotation at " + J.name;
        for (size_t b = 0; b < i; b++) if (s.joints[b].name == J.name) return "duplicate joint name " + J.name;
    }
    return "";
}

int jointIndex(const Skeleton &s, const std::string &name) {
    for (int j = 0; j < s.J(); j++) if (s.joints[j].name == name) return j;
    return -1;
}

std::string scaleChainError(const Skeleton &s) {
    const auto &c = s.scale_chain;
    if (c.empty()) return "scale_chain empty";
    if (c[0] != s.joints[0].name) return "scale_chain must start at the root";
    double L = 0;
    for (size_t k = 0; k < c.size(); k++) {
        int j = jointIndex(s, c[k]);
        if (j < 0) return "scale_chain name not a joint: " + c[k];
        if (k && s.joints[j].parent != jointIndex(s, c[k - 1])) return "scale_chain not a parent->child path at " + c[k];
        if (k) L += std::sqrt(s.joints[j].rest_t[0] * s.joints[j].rest_t[0] + s.joints[j].rest_t[1] * s.joints[j].rest_t[1] +
                              s.joints[j].rest_t[2] * s.joints[j].rest_t[2]);
    }
    if (!(L > 0)) return "scale_chain length is 0";
    return "";
}

double scaleChainLength(const Skeleton &s) {
    double L = 0;
    for (size_t k = 1; k < s.scale_chain.size(); k++) {
        const double *t = s.joints[jointIndex(s, s.scale_chain[k])].rest_t;
        L += std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    }
    return L;
}

std::string compatError(const Skeleton &stream, const Skeleton &target, bool *same) {
    std::string e = skeletonError(stream);
    if (e.empty()) e = skeletonError(target);
    if (!e.empty()) return e;
    if (stream.J() != target.J()) return "joint count differs (" + std::to_string(stream.J()) + " vs " + std::to_string(target.J()) + ")";
    if (stream.topology_id != target.topology_id) return "topology_id differs";
    bool eq = stream.skeleton_id == target.skeleton_id;
    if (same) *same = eq;
    e = scaleChainError(stream);  // validated unconditionally, as check_contract.py does (Codex avatar-baglama-4 #5)
    if (e.empty()) e = scaleChainError(target);
    if (!e.empty() || eq) return e;
    if (stream.scale_chain != target.scale_chain) return "skeleton_id differs and the scale_chain lists differ";
    return "";
}

Skeleton readSkeleton(const std::string &path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("skeleton: cannot open " + path);
    json j = json::parse(f);
    if (j.value("schema_version", 0) != 1) throw std::runtime_error("skeleton: schema_version != 1 in " + path);
    for (const char *k : {"units", "topology_id", "skeleton_id", "joints"})
        if (!j.contains(k)) throw std::runtime_error(std::string("skeleton: missing ") + k + " in " + path);
    if (j.at("units") != "m") throw std::runtime_error("skeleton: units must be m");
    const int idv = j.value("id_version", 1);
    if (idv != 1 && idv != 2) throw std::runtime_error("skeleton: unknown id_version in " + path);
    Skeleton s;
    s.model = j.value("model", std::string("?"));
    s.topology_id = j.value("topology_id", std::string());
    s.skeleton_id = j.value("skeleton_id", std::string());
    for (auto &n : j.value("scale_chain", json::array())) s.scale_chain.push_back(n.get<std::string>());
    for (auto &jj : j.at("joints")) {
        Joint J;
        J.name = jj.at("name").get<std::string>();
        J.parent = jj.at("parent").get<int>();
        for (int k = 0; k < 3; k++) J.rest_t[k] = jj.at("rest_translation")[k].get<double>();
        for (int k = 0; k < 4; k++) J.rest_q[k] = jj.at("rest_rotation")[k].get<double>();
        s.joints.push_back(J);
    }
    std::string err = skeletonError(s);
    if (!err.empty()) throw std::runtime_error("skeleton: " + err + " (" + path + ")");
    err = scaleChainError(s);
    if (!err.empty()) throw std::runtime_error("skeleton: " + err + " (" + path + ")");
    std::string t, k2, k1;
    skeletonHashes(s, t, k2, &k1);
    if (s.topology_id != t) throw std::runtime_error("skeleton: topology_id does not match the joints (" + path + ")");
    if (s.skeleton_id != (idv == 2 ? k2 : k1))
        throw std::runtime_error("skeleton: skeleton_id (id_version " + std::to_string(idv) + ") does not match the joints (" + path + ")");
    s.topology_id = t;
    s.skeleton_id = k2;  // decisions always use v2 (§3)
    return s;
}

void writeSkeleton(const std::string &path, Skeleton s) {
    std::string err = skeletonError(s);
    if (!err.empty()) throw std::runtime_error("skeleton export refused: " + err);
    skeletonHashes(s, s.topology_id, s.skeleton_id);
    json j;
    j["schema_version"] = 1;
    j["id_version"] = 2;
    j["model"] = s.model;
    j["units"] = "m";
    j["topology_id"] = s.topology_id;
    j["skeleton_id"] = s.skeleton_id;
    j["scale_chain"] = s.scale_chain;
    j["joints"] = json::array();
    for (auto &J : s.joints)
        j["joints"].push_back({{"name", J.name}, {"parent", J.parent},
                               {"rest_translation", {J.rest_t[0], J.rest_t[1], J.rest_t[2]}},
                               {"rest_rotation", {J.rest_q[0], J.rest_q[1], J.rest_q[2], J.rest_q[3]}}});
    std::ofstream(path) << j.dump(1) << "\n";
}

std::vector<Mat34> forwardKinematics(const Skeleton &s, const float *lq, const float *root_t) {
    std::vector<Mat34> G(s.J());
    for (int j = 0; j < s.J(); j++) {
        Quat q = {lq[4 * j], lq[4 * j + 1], lq[4 * j + 2], lq[4 * j + 3]};
        if (j == 0) {
            double t[3] = {root_t[0], root_t[1], root_t[2]};
            G[0] = quatToMat(q, t);
        } else {
            G[j] = mul(G[s.joints[j].parent], quatToMat(q, s.joints[j].rest_t));
        }
    }
    return G;
}

std::vector<Mat34> restWorld(const Skeleton &s) {
    std::vector<Mat34> G(s.J());
    for (int j = 0; j < s.J(); j++)
        G[j] = j == 0 ? quatToMat(s.joints[0].rest_q, s.joints[0].rest_t)
                      : mul(G[s.joints[j].parent], quatToMat(s.joints[j].rest_q, s.joints[j].rest_t));
    return G;
}

std::vector<float> boneMatrices(const std::vector<Mat34> &G, const std::vector<Mat34> &Grest) {
    std::vector<float> out(12 * G.size());
    for (size_t j = 0; j < G.size(); j++) {
        Mat34 M = mul(G[j], invAffine(Grest[j]));
        for (int k = 0; k < 12; k++) out[12 * j + k] = (float)M[k];
    }
    return out;
}

// ============================== pose ==========================================

static void needDtype(const Npy &n, std::initializer_list<const char *> ok, const std::string &what) {
    for (const char *d : ok) if (n.descr == d) return;
    throw std::runtime_error(what + ": unexpected dtype " + n.descr);
}

PoseStream readPose(const std::string &dir) {
    PoseStream p;
    p.skel = readSkeleton(dir + "/skeleton.json");
    const int J = p.skel.J();
    Npy times = readNpy(dir + "/times.npy");
    Npy lr = readNpy(dir + "/local_rotations.npy");
    Npy rt = readNpy(dir + "/root_translation.npy");
    Npy va = readNpy(dir + "/valid.npy");
    Npy si = readNpy(dir + "/source_depth_index.npy");
    needDtype(times, {"<f8"}, "times.npy");
    needDtype(lr, {"<f4"}, "local_rotations.npy");
    needDtype(rt, {"<f4"}, "root_translation.npy");
    needDtype(va, {"<u1"}, "valid.npy");
    needDtype(si, {"<i8"}, "source_depth_index.npy");
    p.T = (int)times.numel();
    if (times.shape.size() != 1 || va.shape.size() != 1 || si.shape.size() != 1)
        throw std::runtime_error("pose: 1-D arrays expected in " + dir);
    if (lr.shape != std::vector<int64_t>{p.T, J, 4} || rt.shape != std::vector<int64_t>{p.T, 3} ||
        va.numel() != p.T || si.numel() != p.T)
        throw std::runtime_error("pose: inconsistent array shapes in " + dir);
    p.times = times.f64();
    for (int t = 0; t < p.T; t++) {
        if (!std::isfinite(p.times[t]) || (t > 0 && !(p.times[t] > p.times[t - 1])))
            throw std::runtime_error("pose: times not finite / strictly increasing in " + dir);
    }
    for (double v : si.f64()) p.source_depth_index.push_back((int64_t)v);
    p.local_rotations = lr.f32();
    p.root_translation = rt.f32();
    for (double v : va.f64()) p.valid.push_back(v != 0 ? 1 : 0);
    for (int t = 0; t < p.T; t++) {
        if (!p.valid[t]) continue;
        for (int k = 0; k < 3; k++)
            if (!std::isfinite(p.root_translation[(size_t)t * 3 + k])) throw std::runtime_error("pose: non-finite root translation (valid frame)");
        for (int j = 0; j < J; j++) {
            const float *q = &p.local_rotations[((size_t)t * J + j) * 4];
            double n2 = (double)q[0] * q[0] + (double)q[1] * q[1] + (double)q[2] * q[2] + (double)q[3] * q[3];
            if (!std::isfinite(n2) || std::fabs(n2 - 1.0) > 1e-3) throw std::runtime_error("pose: non-unit quaternion (valid frame)");
        }
    }
    // §4 fill: leading invalid frames take the first valid one, later ones the previous valid one
    int first = -1;
    for (int t = 0; t < p.T; t++) if (p.valid[t]) { first = t; break; }
    if (first < 0) throw std::runtime_error("pose: no valid frame in " + dir);
    int last = first;
    for (int t = 0; t < p.T; t++) {
        if (p.valid[t]) { last = t; continue; }
        int src = t < first ? first : last;
        memcpy(&p.local_rotations[(size_t)t * J * 4], &p.local_rotations[(size_t)src * J * 4], J * 4 * sizeof(float));
        memcpy(&p.root_translation[(size_t)t * 3], &p.root_translation[(size_t)src * 3], 3 * sizeof(float));
    }
    return p;
}

void writePose(const std::string &dir, const PoseStream &p) {
    fs::create_directories(dir);
    writeSkeleton(dir + "/skeleton.json", p.skel);
    const int64_t T = p.T, J = p.skel.J();
    writeNpy(dir + "/times.npy", "<f8", {T}, p.times.data());
    writeNpy(dir + "/source_depth_index.npy", "<i8", {T}, p.source_depth_index.data());
    std::vector<uint32_t> ts(T);
    for (int64_t t = 0; t < T; t++) ts[t] = (uint32_t)llround(p.times[t] / 0.125e-3);
    writeNpy(dir + "/source_depth_ts.npy", "<u4", {T}, ts.data());
    writeNpy(dir + "/local_rotations.npy", "<f4", {T, J, 4}, p.local_rotations.data());
    writeNpy(dir + "/root_translation.npy", "<f4", {T, 3}, p.root_translation.data());
    writeNpy(dir + "/valid.npy", "<u1", {T}, p.valid.data());
}

// ============================== views =========================================

Views readViews(const std::string &dir) {
    std::ifstream f(dir + "/views.json");
    if (!f) throw std::runtime_error("views: cannot open " + dir + "/views.json");
    json j = json::parse(f);
    if (j.value("schema_version", 0) != 1) throw std::runtime_error("views: schema_version != 1");
    Views v;
    v.dir = dir;
    auto &c = j.at("camera");
    if (c.value("model", std::string("pinhole")) != "pinhole") throw std::runtime_error("views: camera model must be pinhole");
    v.width = c.at("width").get<int>();
    v.height = c.at("height").get<int>();
    v.fx = c.at("fx").get<double>();
    v.fy = c.at("fy").get<double>();
    v.cx = c.at("cx").get<double>();
    v.cy = c.at("cy").get<double>();
    v.mount_rotate_deg = j.value("mount_rotate_deg", 0);
    if (v.mount_rotate_deg != 0 && v.mount_rotate_deg != 90 && v.mount_rotate_deg != 270)
        throw std::runtime_error("views: mount_rotate_deg must be 0, 90 or 270");
    auto &w = j.at("world_from_camera");
    for (int r = 0; r < 4; r++) for (int k = 0; k < 4; k++) v.world_from_camera[r * 4 + k] = w[r][k].get<double>();
    for (auto &fr : j.at("frames")) {
        ViewFrame F;
        F.index = fr.at("index").get<int>();
        F.pose_index = fr.at("pose_index").get<int>();
        F.source_depth_index = fr.at("source_depth_index").get<int64_t>();
        F.time_s = fr.at("time_s").get<double>();
        F.rgb = fr.at("rgb").get<std::string>();
        F.mask = fr.at("mask").get<std::string>();
        F.depth = fr.at("depth").get<std::string>();
        v.frames.push_back(F);
    }
    return v;
}

void writeViews(const Views &v) {
    json j;
    j["schema_version"] = 1;
    j["camera"] = {{"model", "pinhole"}, {"width", v.width}, {"height", v.height}, {"fx", v.fx}, {"fy", v.fy},
                   {"cx", v.cx}, {"cy", v.cy}, {"distortion", "none (synthetic)"}};
    json w = json::array();
    for (int r = 0; r < 4; r++) w.push_back({v.world_from_camera[r * 4], v.world_from_camera[r * 4 + 1],
                                             v.world_from_camera[r * 4 + 2], v.world_from_camera[r * 4 + 3]});
    j["world_from_camera"] = w;
    j["frames"] = json::array();
    for (auto &F : v.frames)
        j["frames"].push_back({{"index", F.index}, {"source_depth_index", F.source_depth_index}, {"time_s", F.time_s},
                               {"rgb", F.rgb}, {"mask", F.mask}, {"depth", F.depth}, {"pose_index", F.pose_index}});
    std::ofstream(v.dir + "/views.json") << j.dump(1) << "\n";
}

// 8-bit PNG → interleaved uint8 (channels 1 or 3), drawn into an sRGB (or gray)
// context so sRGB-tagged or untagged files are copied without colour conversion.
static std::vector<uint8_t> readPng8(const std::string &path, int channels, int &w, int &h) {
    CFStringRef p = CFStringCreateWithCString(nullptr, path.c_str(), kCFStringEncodingUTF8);
    CFURLRef url = CFURLCreateWithFileSystemPath(nullptr, p, kCFURLPOSIXPathStyle, false);
    CFRelease(p);
    CGImageSourceRef src = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    if (!src) throw std::runtime_error("png: cannot open " + path);
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) throw std::runtime_error("png: cannot decode " + path);
    w = (int)CGImageGetWidth(img);
    h = (int)CGImageGetHeight(img);
    const int bpp = channels == 1 ? 1 : 4;
    std::vector<uint8_t> buf((size_t)w * h * bpp);
    CGColorSpaceRef cs = channels == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(buf.data(), w, h, 8, (size_t)w * bpp, cs,
                                             channels == 1 ? (CGBitmapInfo)kCGImageAlphaNone : (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CGImageRelease(img);
    if (channels == 1) return buf;
    std::vector<uint8_t> out((size_t)w * h * 3);
    for (size_t i = 0; i < (size_t)w * h; i++) for (int c = 0; c < 3; c++) out[3 * i + c] = buf[4 * i + c];
    return out;
}

FrameData loadFrame(const Views &v, const ViewFrame &f) {
    FrameData d;
    int w, h, mw, mh;
    d.rgb = readPng8(v.dir + "/" + f.rgb, 3, w, h);
    d.mask = readPng8(v.dir + "/" + f.mask, 1, mw, mh);
    if (w != v.width || h != v.height || mw != v.width || mh != v.height)
        throw std::runtime_error("views: image size mismatch at frame " + std::to_string(f.index));
    for (auto &m : d.mask) m = m >= 128 ? 255 : 0;
    Npy dep = readNpy(v.dir + "/" + f.depth);
    if (dep.shape != std::vector<int64_t>{v.height, v.width}) throw std::runtime_error("views: depth shape mismatch");
    d.depth = dep.f32();
    for (auto &z : d.depth) if (!std::isfinite(z) || z < 0) z = 0;
    return d;
}

void writePng(const std::string &path, const uint8_t *data, int w, int h, int channels) {
    CGColorSpaceRef cs = channels == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    std::vector<uint8_t> buf((size_t)w * h * (channels == 1 ? 1 : 4));
    for (size_t i = 0; i < (size_t)w * h; i++) {
        if (channels == 1) buf[i] = data[i];
        else { for (int c = 0; c < 3; c++) buf[4 * i + c] = data[3 * i + c]; buf[4 * i + 3] = 255; }
    }
    CGContextRef ctx = CGBitmapContextCreate(buf.data(), w, h, 8, w * (channels == 1 ? 1 : 4), cs,
                                             channels == 1 ? (CGBitmapInfo)kCGImageAlphaNone : (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CFStringRef p = CFStringCreateWithCString(nullptr, path.c_str(), kCFStringEncodingUTF8);
    CFURLRef url = CFURLCreateWithFileSystemPath(nullptr, p, kCFURLPOSIXPathStyle, false);
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    if (!dst) throw std::runtime_error("png: cannot write " + path);
    CGImageDestinationAddImage(dst, img, nullptr);
    bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst); CFRelease(url); CFRelease(p); CGImageRelease(img); CGContextRelease(ctx); CGColorSpaceRelease(cs);
    if (!ok) throw std::runtime_error("png: finalize failed " + path);
}

// ============================== avatar / PLY ==================================

void readPly(const std::string &path, Gaussians &g) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("ply: cannot open " + path);
    std::string line;
    std::getline(f, line);
    if (line != "ply") throw std::runtime_error("ply: not a PLY " + path);
    std::vector<std::string> props;
    int64_t n = -1;
    bool binle = false;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string a, b, c;
        ss >> a >> b >> c;
        if (a == "format") binle = (b == "binary_little_endian");
        else if (a == "element") { if (b != "vertex" || n >= 0) throw std::runtime_error("ply: single vertex element only"); n = std::stoll(c); }
        else if (a == "property") { if (b != "float" && b != "float32") throw std::runtime_error("ply: non-float property " + c); props.push_back(c); }
        else if (a == "end_header") break;
    }
    if (!binle || n < 0) throw std::runtime_error("ply: need binary_little_endian vertex data " + path);
    auto col = [&](const std::string &name) -> int {
        for (size_t i = 0; i < props.size(); i++) if (props[i] == name) return (int)i;
        return -1;
    };
    int nrest = 0;
    while (col("f_rest_" + std::to_string(nrest)) >= 0) nrest++;
    if (nrest != 0 && nrest != 9 && nrest != 24 && nrest != 45) throw std::runtime_error("ply: f_rest count not in {0,9,24,45}");
    const int K = nrest / 3;
    int nrestAll = 0;
    for (auto &pn : props) nrestAll += pn.rfind("f_rest_", 0) == 0;
    if (nrestAll != nrest) throw std::runtime_error("ply: f_rest_* names are not 0..n-1");
    std::vector<int> restCol(nrest);
    for (int k = 0; k < nrest; k++) restCol[k] = col("f_rest_" + std::to_string(k));
    std::vector<float> raw((size_t)n * props.size());
    f.read((char *)raw.data(), raw.size() * 4);
    if ((size_t)f.gcount() != raw.size() * 4) throw std::runtime_error("ply: short data " + path);
    const char *req[] = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
                         "rot_0", "rot_1", "rot_2", "rot_3"};
    int ci[14];
    for (int i = 0; i < 14; i++) if ((ci[i] = col(req[i])) < 0) throw std::runtime_error(std::string("ply: missing ") + req[i]);
    g.N = n;
    g.restBases = K;
    g.means.resize(n * 3); g.scales.resize(n * 3); g.quats.resize(n * 4); g.f_dc.resize(n * 3);
    g.f_rest.resize(n * K * 3); g.opacities.resize(n);
    const size_t P = props.size();
    for (int64_t i = 0; i < n; i++) {
        const float *r = &raw[i * P];
        for (int k = 0; k < 3; k++) { g.means[i * 3 + k] = r[ci[k]]; g.f_dc[i * 3 + k] = r[ci[3 + k]]; g.scales[i * 3 + k] = r[ci[7 + k]]; }
        g.opacities[i] = r[ci[6]];
        for (int k = 0; k < 4; k++) g.quats[i * 4 + k] = r[ci[10 + k]];
        for (int c = 0; c < 3; c++)
            for (int k = 0; k < K; k++) g.f_rest[(i * K + k) * 3 + c] = r[restCol[c * K + k]];  // §7 channel-major
    }
}

void writePly(const std::string &path, const Gaussians &g) {
    std::ofstream o(path, std::ios::binary);
    if (!o) throw std::runtime_error("ply: cannot write " + path);
    const int K = g.restBases;
    o << "ply\nformat binary_little_endian 1.0\ncomment KineticGS avatar (canonical pose), contract v1.1 section 7\n";
    o << "element vertex " << g.N << "\n";
    for (const char *p : {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"}) o << "property float " << p << "\n";
    for (int i = 0; i < 3 * K; i++) o << "property float f_rest_" << i << "\n";
    for (const char *p : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}) o << "property float " << p << "\n";
    o << "end_header\n";
    std::vector<float> row(9 + 3 * K + 8);
    for (int64_t i = 0; i < g.N; i++) {
        int c = 0;
        for (int k = 0; k < 3; k++) row[c++] = g.means[i * 3 + k];
        row[c++] = 0; row[c++] = 0; row[c++] = 0;
        for (int k = 0; k < 3; k++) row[c++] = g.f_dc[i * 3 + k];
        for (int ch = 0; ch < 3; ch++) for (int k = 0; k < K; k++) row[c++] = g.f_rest[(i * K + k) * 3 + ch];
        row[c++] = g.opacities[i];
        for (int k = 0; k < 3; k++) row[c++] = g.scales[i * 3 + k];
        for (int k = 0; k < 4; k++) row[c++] = g.quats[i * 4 + k];
        o.write((const char *)row.data(), row.size() * 4);
    }
}

std::string checkSkin(const Gaussians &g, int J) {
    if ((int64_t)g.skin_idx.size() != g.N * 4 || (int64_t)g.skin_w.size() != g.N * 4) return "skin arrays are not [N,4]";
    for (int64_t i = 0; i < g.N; i++) {
        double s = 0;
        for (int k = 0; k < 4; k++) {
            float w = g.skin_w[i * 4 + k];
            int ix = g.skin_idx[i * 4 + k];
            if (!std::isfinite(w) || w < 0) return "non-finite or negative weight at row " + std::to_string(i);
            if (ix < 0 || ix >= J) return "index out of [0,J) at row " + std::to_string(i);
            if (w == 0 && ix != 0) return "unused slot must have index 0 at row " + std::to_string(i);
            s += w;
        }
        if (std::fabs(s - 1.0) > 1e-4) return "weights do not sum to 1 at row " + std::to_string(i);
    }
    return "";
}

Avatar readAvatar(const std::string &dir) {
    Avatar a;
    a.skel = readSkeleton(dir + "/skeleton.json");
    readPly(dir + "/gaussians.ply", a.g);
    Npy si = readNpy(dir + "/skin_indices.npy"), sw = readNpy(dir + "/skin_weights.npy");
    needDtype(si, {"<i4"}, "skin_indices.npy");
    needDtype(sw, {"<f4"}, "skin_weights.npy");
    if (si.shape != std::vector<int64_t>{a.g.N, 4} || sw.shape != std::vector<int64_t>{a.g.N, 4})
        throw std::runtime_error("avatar: skin arrays must be [N,4] with N = PLY vertex count");
    for (double v : si.f64()) a.g.skin_idx.push_back((int32_t)v);
    a.g.skin_w = sw.f32();
    std::string err = checkSkin(a.g, a.skel.J());
    if (!err.empty()) throw std::runtime_error("avatar: " + err);
    return a;
}

void writeAvatar(const std::string &dir, const Avatar &a) {
    std::string err = checkSkin(a.g, a.skel.J());
    if (!err.empty()) throw std::runtime_error("avatar export refused: " + err);
    fs::create_directories(dir);
    writeSkeleton(dir + "/skeleton.json", a.skel);
    writePly(dir + "/gaussians.ply", a.g);
    writeNpy(dir + "/skin_indices.npy", "<i4", {a.g.N, 4}, a.g.skin_idx.data());
    writeNpy(dir + "/skin_weights.npy", "<f4", {a.g.N, 4}, a.g.skin_w.data());
}

// ============================== CPU LBS reference =============================

void lbsReference(const Gaussians &g, const std::vector<float> &bones, std::vector<double> &mo, std::vector<double> &co) {
    mo.assign(g.N * 3, 0);
    co.assign(g.N * 6, 0);
    for (int64_t i = 0; i < g.N; i++) {
        double A[9] = {0}, b[3] = {0};
        for (int k = 0; k < 4; k++) {
            double w = g.skin_w[i * 4 + k];
            if (w == 0) continue;
            const float *m = &bones[12 * g.skin_idx[i * 4 + k]];
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) A[r * 3 + c] += w * m[r * 4 + c];
                b[r] += w * m[r * 4 + 3];
            }
        }
        for (int r = 0; r < 3; r++)
            mo[i * 3 + r] = A[r * 3] * g.means[i * 3] + A[r * 3 + 1] * g.means[i * 3 + 1] + A[r * 3 + 2] * g.means[i * 3 + 2] + b[r];
        Quat q = {g.quats[i * 4], g.quats[i * 4 + 1], g.quats[i * 4 + 2], g.quats[i * 4 + 3]};
        double z[3] = {0, 0, 0};
        Mat34 R = quatToMat(q, z);
        double s[3];
        for (int k = 0; k < 3; k++) s[k] = std::exp(std::min(15.0, std::max(-15.0, (double)g.scales[i * 3 + k])));
        double V[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) {
                double acc = 0;
                for (int k = 0; k < 3; k++) acc += R[r * 4 + k] * s[k] * s[k] * R[c * 4 + k];
                V[r * 3 + c] = acc;
            }
        double AV[9], P[9];
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { double acc = 0; for (int k = 0; k < 3; k++) acc += A[r * 3 + k] * V[k * 3 + c]; AV[r * 3 + c] = acc; }
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { double acc = 0; for (int k = 0; k < 3; k++) acc += AV[r * 3 + k] * A[c * 3 + k]; P[r * 3 + c] = acc; }
        double six[6] = {P[0], P[1], P[2], P[4], P[5], P[8]};
        for (int k = 0; k < 6; k++) co[i * 6 + k] = six[k];
    }
}

// ============================== camera ========================================

CamCPU makeCam(int width, int height, double fx, double fy, double cx, double cy, const double d[16]) {
    CamCPU c;
    c.fx = (float)fx; c.fy = (float)fy; c.cx = (float)cx; c.cy = (float)cy;
    // Same math as Model::prepareCam: camToWorld is OpenGL (y up, z back); flip y,z to OpenCV.
    double R[3][3], Rinv[3][3], T[3], Tinv[3];
    for (int i = 0; i < 3; i++) { R[i][0] = d[i * 4]; R[i][1] = -d[i * 4 + 1]; R[i][2] = -d[i * 4 + 2]; T[i] = d[i * 4 + 3]; }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Rinv[i][j] = R[j][i];
    for (int i = 0; i < 3; i++) Tinv[i] = -(Rinv[i][0] * T[0] + Rinv[i][1] * T[1] + Rinv[i][2] * T[2]);
    float vm[16] = {(float)Rinv[0][0], (float)Rinv[0][1], (float)Rinv[0][2], (float)Tinv[0],
                    (float)Rinv[1][0], (float)Rinv[1][1], (float)Rinv[1][2], (float)Tinv[1],
                    (float)Rinv[2][0], (float)Rinv[2][1], (float)Rinv[2][2], (float)Tinv[2], 0, 0, 0, 1};
    float fovX = 2.0f * std::atan(width / (2.0f * (float)fx));
    float fovY = 2.0f * std::atan(height / (2.0f * (float)fy));
    float t_p = 0.001f * std::tan(0.5f * fovY), r_p = 0.001f * std::tan(0.5f * fovX);
    float pm[16] = {0.001f / r_p, 0, 0, 0, 0, 0.001f / t_p, 0, 0,
                    0, 0, (1000.0f + 0.001f) / (1000.0f - 0.001f), -1000.0f * 0.001f / (1000.0f - 0.001f), 0, 0, 1, 0};
    memcpy(c.viewmat, vm, sizeof(vm));
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) c.projmat[i * 4 + j] += pm[i * 4 + k] * vm[k * 4 + j];
    for (int i = 0; i < 3; i++) c.cam_pos[i] = (float)T[i];
    return c;
}

KgsView makeView(const Views &v) {
    KgsView kv;
    kv.width = v.width; kv.height = v.height;
    const CamCPU c = makeCam(v.width, v.height, v.fx, v.fy, v.cx, v.cy, v.world_from_camera);
    kv.fx = c.fx; kv.fy = c.fy; kv.cx = c.cx; kv.cy = c.cy;
    kv.viewmat = gpu_empty({4, 4}, DType::Float32);
    memcpy(kv.viewmat.data_ptr(), c.viewmat, sizeof(c.viewmat));
    kv.projmat = gpu_empty({4, 4}, DType::Float32);
    memcpy(kv.projmat.data_ptr(), c.projmat, sizeof(c.projmat));
    for (int i = 0; i < 3; i++) kv.cam_pos[i] = c.cam_pos[i];
    return kv;
}

std::vector<uint8_t> readImage8(const std::string &path, int channels, int &w, int &h) { return readPng8(path, channels, w, h); }

std::vector<uint8_t> restEdges(const float *V, const int32_t *tri, int F) {
    std::vector<uint8_t> e(F, 0);
    for (int f = 0; f < F; f++) {
        double best = -1;
        for (int k = 0; k < 3; k++) {
            const float *a = V + 3 * tri[3 * f + k], *b = V + 3 * tri[3 * f + (k + 1) % 3];
            const double l = std::pow((double)b[0] - a[0], 2) + std::pow((double)b[1] - a[1], 2) + std::pow((double)b[2] - a[2], 2);
            if (l > best) { best = l; e[f] = (uint8_t)k; }
        }
    }
    return e;
}

std::vector<double> triangleFrames(const float *V, int nV, const int32_t *tri, int F, const uint8_t *edge, int *degenerate) {
    std::vector<double> out((size_t)F * 12, 0.0);
    std::vector<double> vn((size_t)nV * 3, 0.0), fn((size_t)F * 3);
    for (int f = 0; f < F; f++) {  // un-normalised face normal = 2·area·n: area-weighted vertex normals
        const float *a = V + 3 * tri[3 * f], *b = V + 3 * tri[3 * f + 1], *c = V + 3 * tri[3 * f + 2];
        const double u[3] = {(double)b[0] - a[0], (double)b[1] - a[1], (double)b[2] - a[2]};
        const double w[3] = {(double)c[0] - a[0], (double)c[1] - a[1], (double)c[2] - a[2]};
        double *n = &fn[(size_t)f * 3];
        n[0] = u[1] * w[2] - u[2] * w[1]; n[1] = u[2] * w[0] - u[0] * w[2]; n[2] = u[0] * w[1] - u[1] * w[0];
        for (int k = 0; k < 3; k++) for (int i = 0; i < 3; i++) vn[(size_t)tri[3 * f + k] * 3 + i] += n[i];
    }
    int bad = 0;
    for (int f = 0; f < F; f++) {
        const int e0 = edge ? edge[f] : 0;
        const float *a = V + 3 * tri[3 * f + e0], *b = V + 3 * tri[3 * f + (e0 + 1) % 3];
        double *o = &out[(size_t)f * 12];
        double e[3], n[3] = {0, 0, 0};
        for (int i = 0; i < 3; i++) {
            o[i * 4 + 3] = ((double)V[3 * tri[3 * f] + i] + V[3 * tri[3 * f + 1] + i] + V[3 * tri[3 * f + 2] + i]) / 3.0;
            e[i] = (double)b[i] - a[i];
            for (int k = 0; k < 3; k++) n[i] += vn[(size_t)tri[3 * f + k] * 3 + i];
        }
        const double le = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
        const double *g = &fn[(size_t)f * 3];
        const double area2 = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        if (!(le > 1e-9) || !std::isfinite(le + area2)) { bad++; continue; }
        for (double &x : e) x /= le;
        const double d = n[0] * e[0] + n[1] * e[1] + n[2] * e[2];
        for (int i = 0; i < 3; i++) n[i] -= d * e[i];
        const double ln = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(ln > 1e-12) || !std::isfinite(ln)) { bad++; continue; }
        for (double &x : n) x /= ln;
        const double e2[3] = {n[1] * e[2] - n[2] * e[1], n[2] * e[0] - n[0] * e[2], n[0] * e[1] - n[1] * e[0]};
        const double k = 0.5 * (le + area2 / le);   // height over the chosen edge = 2·area / |e|
        for (int i = 0; i < 3; i++) { o[i * 4] = k * e[i]; o[i * 4 + 1] = k * e2[i]; o[i * 4 + 2] = k * n[i]; }
    }
    if (degenerate) *degenerate = bad;
    return out;
}

std::vector<float> triangleBones(const std::vector<double> &cur, const std::vector<double> &rest, const std::vector<float> *prev) {
    const size_t F = cur.size() / 12;
    std::vector<float> M(F * 12, 0.f);
    for (size_t f = 0; f < F; f++) {
        const double *A = &cur[f * 12], *B = &rest[f * 12];
        float *m = &M[f * 12];
        const double k2 = B[0] * B[0] + B[4] * B[4] + B[8] * B[8];        // k0^2 (columns of B are k0·orthonormal)
        const double a2 = A[0] * A[0] + A[4] * A[4] + A[8] * A[8];
        if (k2 <= 0 || a2 <= 0) {
            (void)prev;
            m[0] = m[5] = m[10] = 1.f;                                    // rest orientation and size, current centroid
            m[3] = (float)(A[3] - B[3]); m[7] = (float)(A[7] - B[7]); m[11] = (float)(A[11] - B[11]);
            continue;
        }
        double L[9];  // A_cur · B^-1, B^-1 = B^T / k0^2
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
            L[i * 3 + j] = (A[i * 4] * B[j * 4] + A[i * 4 + 1] * B[j * 4 + 1] + A[i * 4 + 2] * B[j * 4 + 2]) / k2;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) m[i * 4 + j] = (float)L[i * 3 + j];
            m[i * 4 + 3] = (float)(A[i * 4 + 3] - (L[i * 3] * B[3] + L[i * 3 + 1] * B[7] + L[i * 3 + 2] * B[11]));
        }
    }
    return M;
}

TriRings triangleRings(const int32_t *tri, int F) {
    std::map<std::pair<int32_t, int32_t>, std::vector<int>> edges;  // undirected edge -> triangles
    for (int f = 0; f < F; f++)
        for (int k = 0; k < 3; k++) {
            int32_t a = tri[3 * f + k], b = tri[3 * f + (k + 1) % 3];
            edges[std::minmax(a, b)].push_back(f);
        }
    TriRings r;
    r.off.push_back(0);
    for (int f = 0; f < F; f++) {
        int32_t v[6];
        int n = 0;
        for (int k = 0; k < 3; k++) v[n++] = tri[3 * f + k];
        for (int k = 0; k < 3; k++) {
            int32_t a = tri[3 * f + k], b = tri[3 * f + (k + 1) % 3];
            for (int g : edges[std::minmax(a, b)]) {
                if (g == f) continue;
                for (int j = 0; j < 3; j++) {
                    const int32_t w = tri[3 * g + j];
                    bool seen = false;
                    for (int i = 0; i < n; i++) seen = seen || v[i] == w;
                    if (!seen && n < 6) v[n++] = w;
                }
                break;  // one neighbour per edge
            }
        }
        for (int i = 0; i < n; i++) r.idx.push_back(v[i]);
        r.off.push_back((int32_t)r.idx.size());
    }
    return r;
}

// Eigen-decomposition of a symmetric 3x3 (cyclic Jacobi); columns of V are eigenvectors, descending eigenvalues.
static void jacobi3(double A[3][3], double V[3][3], double ev[3]) {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) V[i][j] = i == j;
    for (int sweep = 0; sweep < 12; sweep++) {
        const double off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
        if (off <= 1e-15 * (std::fabs(A[0][0]) + std::fabs(A[1][1]) + std::fabs(A[2][2]))) break;
        for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
            if (std::fabs(A[p][q]) < 1e-300) continue;
            const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
            const double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1), s2 = t * c;
            for (int k = 0; k < 3; k++) { const double a = A[k][p], b = A[k][q]; A[k][p] = c * a - s2 * b; A[k][q] = s2 * a + c * b; }
            for (int k = 0; k < 3; k++) { const double a = A[p][k], b = A[q][k]; A[p][k] = c * a - s2 * b; A[q][k] = s2 * a + c * b; }
            for (int k = 0; k < 3; k++) { const double a = V[k][p], b = V[k][q]; V[k][p] = c * a - s2 * b; V[k][q] = s2 * a + c * b; }
        }
    }
    int o[3] = {0, 1, 2};
    std::sort(o, o + 3, [&](int a, int b) { return A[a][a] > A[b][b]; });
    double Vs[3][3];
    for (int k = 0; k < 3; k++) { ev[k] = A[o[k]][o[k]]; for (int i = 0; i < 3; i++) Vs[i][k] = V[i][o[k]]; }
    memcpy(V, Vs, sizeof(Vs));
}

std::vector<float> ringBones(const float *rest, const float *cur, const int32_t *tri, int F, const TriRings &rings, int *degenerate) {
    std::vector<float> M((size_t)F * 12, 0.f);
    std::atomic<int> badCount{0};
    std::atomic<int> *bc = &badCount;   // blocks capture by const copy: go through a pointer
    float *Mp = M.data();
    const int CH = 256;  // triangles per block; blocks run on all cores
    dispatch_apply((size_t)((F + CH - 1) / CH), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
    int bad = 0;
    for (int f = (int)blk * CH; f < std::min(F, ((int)blk + 1) * CH); f++) {
        const int32_t *ix = &rings.idx[rings.off[f]];
        const int n = rings.off[f + 1] - rings.off[f];
        double Xm[3] = {0, 0, 0}, xm[3] = {0, 0, 0}, c0[3], c[3];
        for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) { Xm[k] += rest[3 * ix[i] + k]; xm[k] += cur[3 * ix[i] + k]; }
        for (int k = 0; k < 3; k++) {
            Xm[k] /= n; xm[k] /= n;
            c0[k] = ((double)rest[3 * tri[3 * f] + k] + rest[3 * tri[3 * f + 1] + k] + rest[3 * tri[3 * f + 2] + k]) / 3.0;
            c[k] = ((double)cur[3 * tri[3 * f] + k] + cur[3 * tri[3 * f + 1] + k] + cur[3 * tri[3 * f + 2] + k]) / 3.0;
        }
        double H[3][3] = {}, XX = 0;  // H = Σ x Xᵀ (rest → current)
        for (int i = 0; i < n; i++) {
            double X[3], x[3];
            for (int k = 0; k < 3; k++) { X[k] = rest[3 * ix[i] + k] - Xm[k]; x[k] = cur[3 * ix[i] + k] - xm[k]; XX += X[k] * X[k]; }
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) H[a][b] += x[a] * X[b];
        }
        float *m = Mp + (size_t)f * 12;
        double K[3][3], V[3][3], ev[3];
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { K[a][b] = 0; for (int k = 0; k < 3; k++) K[a][b] += H[k][a] * H[k][b]; }
        jacobi3(K, V, ev);
        const double s1 = std::sqrt(std::max(ev[0], 0.0)), s2 = std::sqrt(std::max(ev[1], 0.0));
        bool ok = std::isfinite(s1 + s2 + XX) && XX > 1e-18 && s2 > 1e-6 * s1 && s1 > 0;
        double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, sc = 1;
        if (ok) {
            double u1[3], u2[3], u3[3], v1[3], v2[3], v3[3];
            for (int k = 0; k < 3; k++) { v1[k] = V[k][0]; v2[k] = V[k][1]; }
            v3[0] = v1[1] * v2[2] - v1[2] * v2[1]; v3[1] = v1[2] * v2[0] - v1[0] * v2[2]; v3[2] = v1[0] * v2[1] - v1[1] * v2[0];
            for (int a = 0; a < 3; a++) { u1[a] = 0; u2[a] = 0; for (int k = 0; k < 3; k++) { u1[a] += H[a][k] * v1[k]; u2[a] += H[a][k] * v2[k]; } u1[a] /= s1; u2[a] /= s2; }
            // re-orthonormalise u2 against u1 (numerical), u3 = u1 × u2 keeps det(R) = +1
            double d = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2], l = 0;
            for (int a = 0; a < 3; a++) { u2[a] -= d * u1[a]; l += u2[a] * u2[a]; }
            l = std::sqrt(l);
            ok = l > 1e-9;
            if (ok) {
                for (double &x : u2) x /= l;
                u3[0] = u1[1] * u2[2] - u1[2] * u2[1]; u3[1] = u1[2] * u2[0] - u1[0] * u2[2]; u3[2] = u1[0] * u2[1] - u1[1] * u2[0];
                double s3 = 0;  // signed third singular value along (u3, v3)
                for (int a = 0; a < 3; a++) for (int k = 0; k < 3; k++) s3 += u3[a] * H[a][k] * v3[k];
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) R[a][b] = u1[a] * v1[b] + u2[a] * v2[b] + u3[a] * v3[b];
                sc = (s1 + s2 + s3) / XX;
                ok = std::isfinite(sc) && sc > 1e-3 && sc < 1e3;
            }
        }
        if (!ok) { bad++; sc = 1; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) R[a][b] = a == b; }
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) m[a * 4 + b] = (float)(sc * R[a][b]);
            m[a * 4 + 3] = (float)(c[a] - sc * (R[a][0] * c0[0] + R[a][1] * c0[1] + R[a][2] * c0[2]));
        }
    }
    *bc += bad;
    });
    const int bad = badCount.load();
    if (degenerate) *degenerate = bad;
    return M;
}

// Adjoint of ringBones: gM [F,12] (dL/dM, same layout) → gV [V,3] += dL/d(cur).
// With H = Σ x Xᵀ, S = RᵀH (symmetric), s = tr(S)/ΣX², A = sR, b = c − A c0:
//   dR = R[ω]×, (tr(S)I − S) ω = axial(RᵀdH − dHᵀR), ds = tr(RᵀdH)/ΣX²
//   ⇒ dL/dH = (⟨G,R⟩/ΣX²) R + R[p]×,  G = g_A − g_b c0ᵀ,  p = s (tr(S)I − S)⁻¹ axial(RᵀG − GᵀR)
// A ring whose fit is not differentiable (degenerate fallback) passes only the centroid term.
void ringBonesBackward(const float *rest, const float *cur, const int32_t *tri, int F, const TriRings &rings, const float *M,
                       const float *gM, double *gV) {
    for (int f = 0; f < F; f++) {
        const float *m = M + (size_t)f * 12, *g = gM + (size_t)f * 12;
        for (int k = 0; k < 3; k++) for (int a = 0; a < 3; a++) gV[3 * tri[3 * f + k] + a] += g[a * 4 + 3] / 3.0;
        const int32_t *ix = &rings.idx[rings.off[f]];
        const int n = rings.off[f + 1] - rings.off[f];
        double Xm[3] = {0, 0, 0}, xm[3] = {0, 0, 0}, c0[3];
        for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) { Xm[k] += rest[3 * ix[i] + k]; xm[k] += cur[3 * ix[i] + k]; }
        for (int k = 0; k < 3; k++) {
            Xm[k] /= n; xm[k] /= n;
            c0[k] = ((double)rest[3 * tri[3 * f] + k] + rest[3 * tri[3 * f + 1] + k] + rest[3 * tri[3 * f + 2] + k]) / 3.0;
        }
        double H[3][3] = {}, XX = 0;
        for (int i = 0; i < n; i++) {
            double X[3], x[3];
            for (int k = 0; k < 3; k++) { X[k] = rest[3 * ix[i] + k] - Xm[k]; x[k] = cur[3 * ix[i] + k] - xm[k]; XX += X[k] * X[k]; }
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) H[a][b] += x[a] * X[b];
        }
        const double det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
        if (!(det > 0) || !(XX > 1e-18)) continue;
        const double sc = std::cbrt(det);
        double R[3][3], G[3][3], S[3][3], Q[3][3], GR = 0, trS = 0;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { R[a][b] = m[a * 4 + b] / sc; G[a][b] = g[a * 4 + b] - g[a * 4 + 3] * c0[b]; GR += G[a][b] * R[a][b]; }
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            S[a][b] = 0; Q[a][b] = 0;
            for (int k = 0; k < 3; k++) { S[a][b] += R[k][a] * H[k][b]; Q[a][b] += R[k][a] * G[k][b]; }
        }
        for (int a = 0; a < 3; a++) trS += S[a][a];
        // the forward pass fell back to A = I (no usable fit, or scale outside its accepted range): then A is not
        // tr(S)/ΣX² · R and does not depend on the ring; only the centroid term above applies
        if (!(std::fabs(trS / XX - sc) <= 1e-3 * sc)) continue;
        double B[3][3];
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) B[a][b] = (a == b ? trS : 0) - 0.5 * (S[a][b] + S[b][a]);
        const double q[3] = {Q[2][1] - Q[1][2], Q[0][2] - Q[2][0], Q[1][0] - Q[0][1]};
        double C[3][3];  // cofactors of B
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            const int a1 = (a + 1) % 3, a2 = (a + 2) % 3, b1 = (b + 1) % 3, b2 = (b + 2) % 3;
            C[a][b] = B[a1][b1] * B[a2][b2] - B[a1][b2] * B[a2][b1];
        }
        const double dB = B[0][0] * C[0][0] + B[0][1] * C[0][1] + B[0][2] * C[0][2];
        if (!(std::fabs(dB) > 1e-9 * std::fabs(trS * trS * trS)) || !(trS > 0)) continue;   // no unique rotation: skip
        double pv[3];
        for (int a = 0; a < 3; a++) pv[a] = sc * (C[0][a] * q[0] + C[1][a] * q[1] + C[2][a] * q[2]) / dB;   // B⁻¹ = Cᵀ/det
        const double Px[3][3] = {{0, -pv[2], pv[1]}, {pv[2], 0, -pv[0]}, {-pv[1], pv[0], 0}};
        double GH[3][3];
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            GH[a][b] = GR / XX * R[a][b];
            for (int k = 0; k < 3; k++) GH[a][b] += R[a][k] * Px[k][b];
        }
        for (int i = 0; i < n; i++)
            for (int a = 0; a < 3; a++) {
                double v = 0;
                for (int b = 0; b < 3; b++) v += GH[a][b] * (rest[3 * ix[i] + b] - Xm[b]);
                gV[3 * ix[i] + a] += v;
            }
    }
}

}  // namespace kgs
