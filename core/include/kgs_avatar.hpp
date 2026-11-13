// KineticGS avatar path: interface-contract readers/writers (kineticgs
// knowledge/10-arayuz-sozlesmesi.md v1.2), kinematics and the avatar trainer.
#ifndef KGS_AVATAR_HPP
#define KGS_AVATAR_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "metal_tensor.hpp"
#include "kgs_avatar_metal.h"

namespace kgs {

// ---- .npy (format v1.0–3.0, little-endian, C order) -------------------------
struct Npy {
    std::string descr;            // e.g. "<f4"
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
    int64_t numel() const;
    std::vector<double> f64() const;  // any numeric dtype, converted
    std::vector<float> f32() const;
};
Npy readNpy(const std::string &path);
void writeNpy(const std::string &path, const std::string &descr, const std::vector<int64_t> &shape,
              const void *data);

// ---- §1 rotations: (w,x,y,z), Hamilton, active, column vectors ----------------
using Quat = std::array<double, 4>;
using Mat34 = std::array<double, 12>;  // row-major [R | t]
Mat34 quatToMat(const Quat &q, const double t[3]);  // T(t)·R(q); q is normalized
Mat34 mul(const Mat34 &a, const Mat34 &b);
Mat34 invAffine(const Mat34 &a);
Quat quatMul(const Quat &a, const Quat &b);
Quat matToQuat(const double R[9]);  // row-major rotation

// ---- §3 skeleton -------------------------------------------------------------
struct Joint {
    std::string name;
    int parent = -1;
    double rest_t[3] = {0, 0, 0};
    Quat rest_q = {1, 0, 0, 0};
};
struct Skeleton {
    std::string model = "toy", topology_id, skeleton_id;
    std::vector<std::string> scale_chain;
    std::vector<Joint> joints;
    int J() const { return (int)joints.size(); }
};
// §3 v1.2: skeleton_id is the v2 id (root line carries the full rest translation); v1 optional.
void skeletonHashes(const Skeleton &s, std::string &topology_id, std::string &skeleton_id,
                    std::string *skeleton_id_v1 = nullptr);
std::string skeletonError(const Skeleton &s);     // §3 validity; "" when valid
std::string scaleChainError(const Skeleton &s);   // §3 scale_chain validity; "" when valid
double scaleChainLength(const Skeleton &s);       // Σ|rest_translation| along scale_chain (root excluded)
int jointIndex(const Skeleton &s, const std::string &name);
// §3 compatibility of a pose stream skeleton with the avatar/target skeleton: validity, joint count, topology_id,
// and when skeleton_id differs identical valid scale_chain lists. "" when compatible; *same = skeleton_id equal.
std::string compatError(const Skeleton &stream, const Skeleton &target, bool *same = nullptr);
Skeleton readSkeleton(const std::string &path);   // validity, id_version 1|2 hash check; skeleton_id := v2
void writeSkeleton(const std::string &path, Skeleton s);  // writes id_version 2, recomputes the ids

// §4 world transforms: G_0 = T(root_t)·R(q_0), G_j = G_parent·T(rest_t_j)·R(q_j).
std::vector<Mat34> forwardKinematics(const Skeleton &s, const float *local_q /*J*4*/, const float *root_t);
std::vector<Mat34> restWorld(const Skeleton &s);  // rest rotations, root at its rest_translation
// §8: M_j = G_j · B_j, B_j = (G_j^rest)^-1; packed [J,12] float row-major.
std::vector<float> boneMatrices(const std::vector<Mat34> &G, const std::vector<Mat34> &Grest);

// ---- §4 pose stream ------------------------------------------------------------
struct PoseStream {
    Skeleton skel;
    int T = 0;
    std::vector<double> times;
    std::vector<int64_t> source_depth_index;
    std::vector<float> local_rotations;  // T*J*4
    std::vector<float> root_translation; // T*3
    std::vector<uint8_t> valid;          // as read (before filling)
};
PoseStream readPose(const std::string &dir);  // invalid frames filled per §4; rejects all-invalid
void writePose(const std::string &dir, const PoseStream &p);

// ---- §9 training views ---------------------------------------------------------
struct ViewFrame {
    int index = 0, pose_index = 0;
    int64_t source_depth_index = 0;
    double time_s = 0;
    std::string rgb, mask, depth;  // relative to the views folder
};
struct Views {
    std::string dir;
    int width = 0, height = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0;
    int mount_rotate_deg = 0;  // v1.2.1: informational; size/K already rotated, no extra rotation applied
    double world_from_camera[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::vector<ViewFrame> frames;
};
Views readViews(const std::string &dir);
void writeViews(const Views &v);

// One loaded frame: rgb uint8 [H,W,3], mask uint8 [H,W] (255 person), depth float [H,W] metres.
struct FrameData {
    std::vector<uint8_t> rgb, mask;
    std::vector<float> depth;
};
FrameData loadFrame(const Views &v, const ViewFrame &f);
void writePng(const std::string &path, const uint8_t *data, int w, int h, int channels);

// ---- §6/§7 avatar --------------------------------------------------------------
struct Gaussians {
    int64_t N = 0;
    int restBases = 0;              // (d+1)^2 - 1
    std::vector<float> means;       // N*3
    std::vector<float> scales;      // N*3 log
    std::vector<float> quats;       // N*4 (w,x,y,z)
    std::vector<float> f_dc;        // N*3
    std::vector<float> f_rest;      // N*restBases*3, msplat layout [N, K, 3]
    std::vector<float> opacities;   // N logit
    std::vector<int32_t> skin_idx;  // N*4
    std::vector<float> skin_w;      // N*4
};
struct Avatar {
    Skeleton skel;
    Gaussians g;
};
void readPly(const std::string &path, Gaussians &g);   // §7 dialect
void writePly(const std::string &path, const Gaussians &g);
// §6 invariants; returns an empty string when valid, else the first violation.
std::string checkSkin(const Gaussians &g, int J);
Avatar readAvatar(const std::string &dir);
void writeAvatar(const std::string &dir, const Avatar &a);

// ---- CPU reference (double) of the GPU LBS kernels, for tests ------------------
void lbsReference(const Gaussians &g, const std::vector<float> &bones, std::vector<double> &means_out,
                  std::vector<double> &cov_out);

// ---- camera ---------------------------------------------------------------------
// msplat view for the contract camera (§9): OpenGL camera frame, u = fx·x/(−z)+cx.
KgsView makeView(const Views &v);

}  // namespace kgs

#endif

#ifndef KGS_TRAINER_DECL
#define KGS_TRAINER_DECL
namespace kgs {

struct TrainConfig {
    int iters = 3000;
    int sh_degree = 1, sh_interval = 1000;
    // Adam learning rates (3DGS defaults; positions in metres, extent ~1 m)
    float lr_means = 1.6e-4f, lr_means_final = 1.6e-6f;
    float lr_scales = 5e-3f, lr_quats = 1e-3f, lr_dc = 2.5e-3f, lr_rest = 2.5e-3f / 20.f, lr_opac = 5e-2f;
    // losses
    float ssim_weight = 0.2f, w_mask = 0.5f, w_depth = 1.0f, depth_scale = 10.0f;
    float bg[3] = {0, 0, 0};
    // densification (canonical space)
    bool densify = true;
    int densify_from = 500, densify_until = -1 /* -1: iters/2 */, densify_every = 100;
    // mean |dL/d ndc|. 3DGS uses 2e-4 with a full-image mean loss; our RGB loss is a mask mean, so
    // gradients are larger. 1e-3: one exploratory toy run (2026-11-09): N 34k vs 110k, same test PSNR.
    float grad_thresh = 1e-3f;
    float percent_dense = 0.01f;   // clone below / split above this scale (m)
    float min_opacity = 0.005f;
    int max_gaussians = 300000;
    uint32_t seed = 1;
    int log_every = 100;
};

// Training frame: view + pose; GPU copies of targets.
struct Frame {
    int view_index = -1, pose_index = -1;
    std::vector<float> bones;     // [J*12]
    MTensor gt, mask;             // uint8 GPU [H,W,3], [H,W]
    std::vector<float> depth;     // [H*W] metres, 0 = invalid
    std::vector<uint8_t> mask_cpu;
    int64_t mask_count = 0;
};

class Trainer {
public:
    Trainer(const Skeleton &skel, const Gaussians &init, const KgsView &view, const TrainConfig &cfg);
    // Adds a frame; returns false (and skips) when the pose is invalid.
    void addFrame(Frame f) { frames.push_back(std::move(f)); }
    std::vector<Frame> frames;
    std::vector<int> train_ids;   // indices into frames

    void step(int it);            // one optimisation step on a random training frame
    void train();
    // Renders frame (or explicit bones) with the current avatar; rgb [H,W,3] float, aux alpha/depth.
    void render(const std::vector<float> &bones, std::vector<float> &rgb, std::vector<float> *alpha = nullptr,
                std::vector<float> *depth = nullptr);
    Gaussians download() const;   // canonical parameters + skin
    int numGaussians() const { return N; }
    double lastLoss = 0, lastAux = 0;

private:
    void upload(const Gaussians &g);
    void allocWork();
    void densifyAndPrune(int it);
    Skeleton skel;
    KgsView view;
    TrainConfig cfg;
    int N = 0, restBases = 0;
    MTensor means, scales, quats, fdc, frest, opac, skin_idx, skin_w;
    MTensor m_[6], v_[6];
    MTensor bones_gpu, bg_rgb, bg_zero;
    // per-step work buffers
    MTensor mp, cp, v_xy, v_conic, v_opac, v_col_rgb, v_col_aux, v_mp, v_cp, v_dc, v_rest, g_means, g_scales, g_quats;
    MTensor v_aux_img;
    std::vector<double> grad_accum;
    std::vector<int> grad_count;
    int adam_t = 0;
    uint64_t rng = 1;        // densification sampling
    uint64_t rng_frames = 1; // training-frame order, independent of densification (Codex avatar-baglama-1 #6)
};

}  // namespace kgs
#endif
