// KineticGS avatar path: interface-contract readers/writers (kineticgs
// knowledge/10-arayuz-sozlesmesi.md v1.2), kinematics and the avatar trainer.
#ifndef KGS_AVATAR_HPP
#define KGS_AVATAR_HPP

#include <array>
#include <cstdint>
#include <functional>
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

// Face path (ftake): one camera per frame, kept on the CPU and copied into the trainer's view per step.
struct CamCPU {
    float fx = 0, fy = 0, cx = 0, cy = 0;
    float viewmat[16] = {}, projmat[16] = {}, cam_pos[3] = {};
};
// Same math as makeView. world_from_camera: row-major 4x4, OpenGL camera frame (contract §9).
CamCPU makeCam(int width, int height, double fx, double fy, double cx, double cy, const double world_from_camera[16]);
// PNG or JPEG → interleaved uint8 (channels 1 or 3), no colour conversion.
std::vector<uint8_t> readImage8(const std::string &path, int channels, int &w, int &h);

// Mesh-bound Gaussians: per-triangle frame [A | c] (row-major 3x4), c = centroid, A = k·[e, n×e, n]:
//   e = direction of the edge chosen per triangle by `edge` (0: v0→v1, 1: v1→v2, 2: v2→v0; use restEdges() so that
//       the same, longest-at-rest edge is used in every frame; nullptr = edge 0),
//   n = smoothed normal: sum of the three vertex normals (area-weighted over incident triangles), made orthogonal
//       to e. A sliver that folds keeps the orientation of its neighbourhood instead of flipping (Codex #3),
//   k = (|e| + height over e)/2, the GaussianAvatars scale.
// Triangles with no usable edge/normal get A = 0 and are counted in *degenerate.
std::vector<double> triangleFrames(const float *verts, int V, const int32_t *tris, int F, const uint8_t *edge = nullptr,
                                   int *degenerate = nullptr);
std::vector<uint8_t> restEdges(const float *restVerts, const int32_t *tris, int F);  // index of the longest edge
// Bones M_f = [A | c]·[A0 | c0]^-1, packed [F,12] float. A degenerate current or rest triangle keeps the rest
// orientation and size and follows the current centroid (`prev` is unused).
std::vector<float> triangleBones(const std::vector<double> &cur, const std::vector<double> &rest,
                                 const std::vector<float> *prev = nullptr);

// Per-triangle neighbourhood (CSR): the triangle's three vertices plus the opposite vertex of each edge-adjacent
// triangle (3 to 6 vertices).
struct TriRings { std::vector<int32_t> off, idx; };
TriRings triangleRings(const int32_t *tris, int F);
// Bones by a local similarity fit (Kabsch with scale) of the rest ring onto the current ring:
// M_f = [s·R | c − s·R·c0], c/c0 = current/rest centroid of the triangle itself. Unlike a single-triangle frame, a
// triangle that collapses or folds (eyelids on a blink) keeps the rotation of its neighbourhood (Codex #3).
// A ring with no usable fit gets the rest orientation and size at the current centroid, counted in *degenerate.
std::vector<float> ringBones(const float *rest, const float *cur, const int32_t *tris, int F, const TriRings &rings,
                             int *degenerate = nullptr);
// Adjoint of ringBones: accumulates dL/d(cur) [V,3] into gV from dL/dM [F,12]; M = ringBones(...) of the same inputs.
void ringBonesBackward(const float *rest, const float *cur, const int32_t *tris, int F, const TriRings &rings, const float *M,
                       const float *gM, double *gV);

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
    // densification statistics count only views where the Gaussian's screen gradient exceeds densify_contrib_eps (0: it
    // reached a pixel before the transmittance cut-off), not every view where it projects on screen: a mouth interior hidden behind
    // closed lips in most frames otherwise has its gradient averaged down below grad_thresh and never densifies.
    bool densify_contrib = false;
    float densify_contrib_eps = 0.f;   // with densify_contrib: a view counts only if its screen gradient exceeds this (0 = any non-zero)
    float percent_dense = 0.01f;   // clone below / split above this scale (m)
    float min_opacity = 0.005f;
    int max_gaussians = 300000;
    uint32_t seed = 1;
    int log_every = 100;
    // face path
    bool rgb_full = false;        // RGB loss over the whole image (GT has cfg.bg baked in) instead of mask-normalised
    // triangle-local regularisers (GaussianAvatars-style hinges; 0 = off). Local = (x − c0) / k0 of the bound triangle.
    float w_pos = 0, pos_thresh = 1.0f, w_scale = 0, scale_thresh = 0.6f;
    bool keep_one_per_bone = false;   // a bone whose Gaussians would all be pruned keeps all of them (GaussianAvatars prune_points)
    bool epoch_sampling = false;      // training frames in shuffled epochs (each once per epoch) instead of with replacement
    // GaussianAvatars (train.py) form of the two hinges: mean over the Gaussians visible in the sampled view of
    // relu(|u| − pos_thresh) and of |relu(s/k0 − scale_thresh)|₂ (linear, not squared; their weights: 0.01 and 1).
    bool reg_ga = false;
    // GaussianAvatars schedule pieces (0 = off): opacity clamp to 0.01 every N iterations while densifying (and once
    // at densify_from when opacity_reset_first); after the first opacity_reset_every iterations, pruning of Gaussians
    // whose largest world scale exceeds prune_world metres (theirs: 0.1 × scene extent). prune_screen (largest screen
    // radius since the last densification, px) is NOT what the reference does: its screen test reads a counter that
    // was just zeroed (gaussian_model.py densification_postfix), so it never prunes. Kept as a KGS-only experiment.
    // Their window is strict (it > from, it < until); ours is inclusive: pass from+1 / until−1 to match.
    int opacity_reset_every = 0;
    bool opacity_reset_first = false;
    float prune_screen = 0, prune_world = 0;
};

// Training frame: view + pose; GPU copies of targets.
struct Frame {
    int view_index = -1, pose_index = -1;
    std::vector<float> bones;     // [J*12]
    MTensor gt, mask;             // uint8 GPU [H,W,3], [H,W]
    std::vector<float> depth;     // [H*W] metres, 0 = invalid
    std::vector<uint8_t> mask_cpu;
    int64_t mask_count = 0;
    bool has_cam = false;         // face path: per-frame camera (else the trainer's fixed view)
    CamCPU cam;
};

class Trainer {
public:
    Trainer(const Skeleton &skel, const Gaussians &init, const KgsView &view, const TrainConfig &cfg);
    // Adds a frame; returns false (and skips) when the pose is invalid.
    void addFrame(Frame f) { frames.push_back(std::move(f)); }
    std::vector<Frame> frames;
    // Face path. loader(id, F): fills F (bones, cam, gt/mask tensors of the right size, mask_cpu, mask_count) for
    // frames[id] on demand, so a large take does not have to live on the GPU; frames[id] then only needs to exist.
    std::function<void(int, Frame &)> loader;
    void setCam(const CamCPU &c);                 // camera used by the next render()/step()
    // per-bone rest triangle centroid [J*3] and size [J] for the local regularisers
    std::vector<float> tri_c0, tri_k0;
    double lastReg = 0;
    // When set, the step also computes dL/dM_j ([J,12], row-major 3x4) and calls this with (frame id, gradient)
    // after the backward pass, GPU idle. Used by the face path to learn mesh corrections.
    std::function<void(int, const float *)> on_bone_grad;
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
    MTensor v_aux_img, v_bones;
    std::vector<double> grad_accum;
    std::vector<int> grad_count;
    std::vector<int32_t> max_radii;   // largest screen radius per Gaussian since the last densification
    void resetOpacity();
    int adam_t = 0;
    uint64_t rng = 1;        // densification sampling
    std::vector<int> epoch_order;
    size_t epoch_pos = 0;
    uint64_t rng_frames = 1; // training-frame order, independent of densification (Codex avatar-baglama-1 #6)
    Frame scratch;           // loader target (face path)
};

}  // namespace kgs
#endif
