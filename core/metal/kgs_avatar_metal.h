#ifndef KGS_AVATAR_METAL_H
#define KGS_AVATAR_METAL_H

// KineticGS avatar path: GPU entry points (implemented in msplat_metal.mm).
// Every function encodes into the shared current command buffer without
// committing; call msplat_gpu_sync() before reading results on the CPU.

#include "metal_tensor.hpp"

// One camera view in msplat conventions (OpenCV-style view matrix, row-major).
struct KgsView {
    int width = 0, height = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;
    MTensor viewmat, projmat;  // [4,4] GPU, row-major
    float cam_pos[3] = {0, 0, 0};
};

void kgs_fill_zero(MTensor &t);
// Releases the Metal buffer of t. MTensor::reset() only releases inside Objective-C++ translation units, so C++
// callers (kgs_avatar.cpp) must free through this (Codex yuz-e2-tasarim #15: every densify round leaked its buffers).
void kgs_release(MTensor &t);

// Posed means [N,3] and covariances [N,6] from canonical params + skinning.
void kgs_lbs_forward(int num_points, MTensor &means, MTensor &scales, MTensor &quats,
                     MTensor &skin_idx, MTensor &skin_w, MTensor &bones,
                     MTensor &means_out, MTensor &cov_out);
// Canonical gradients; v_bones (optional, [J,12], caller zero-fills) accumulates dL/dM_j.
void kgs_lbs_backward(int num_points, MTensor &means, MTensor &scales, MTensor &quats,
                      MTensor &skin_idx, MTensor &skin_w, MTensor &bones,
                      MTensor &v_means_posed, MTensor &v_cov_posed,
                      MTensor &v_means, MTensor &v_scales, MTensor &v_quats,
                      MTensor *v_bones);

// Projection (precomputed covariance) + sort + rasterize. color_mode 0 = SH,
// 1 = auxiliary (channel 0 = sum w z / depth_scale, channel 1 = alpha; use a
// zero background). Returns the image buffer [H,W,3] (owned by the engine).
MTensor &kgs_avatar_forward(const KgsView &v, int color_mode, int num_points,
                            MTensor &means_posed, MTensor &cov_posed, MTensor &opacities,
                            MTensor &features_dc, MTensor &features_rest,
                            unsigned degree, unsigned degrees_to_use,
                            MTensor &background, float depth_scale);
MTensor &kgs_last_radii();
MTensor &kgs_last_final_Ts();

// Intersection capacity = num_points * multiplier (default 48) on the legacy path.
void kgs_set_capacity_multiplier(int64_t m);
// Read after msplat_gpu_sync(). dropped_* are cumulative over the process (tiles whose packed
// range did not fit are rendered transparent); max_range_end is the largest tile_bins range end
// of the last build, never above capacity.
struct KgsIsectStats { int64_t capacity = 0, max_range_end = 0; uint32_t dropped_tiles = 0, dropped_isect = 0; };
KgsIsectStats kgs_isect_stats();
MTensor &kgs_loss_sum();
MTensor &kgs_rgb_v_rendered();

// Masked L1 + SSIM on the last forward image; gradient into kgs_rgb_v_rendered().
void kgs_rgb_loss(MTensor &gt_u8, MTensor &mask_u8, int has_mask, float ssim_weight, float inv_n);

// Rasterizer backward for the last forward; accumulates (atomic add) into the
// caller's v_xy [N,2], v_conic [N,3], v_colors [N,3], v_opacity [N] (logit).
void kgs_raster_backward(MTensor &background, MTensor &v_rendered,
                         MTensor &v_xy, MTensor &v_conic, MTensor &v_colors, MTensor &v_opacity);

// Projection backward (radii/conics of the last forward). Writes v_means_posed,
// v_cov_posed, v_features_* for visible Gaussians; caller zero-fills.
void kgs_project_backward(const KgsView &v, int num_points, MTensor &means_posed, MTensor &cov_posed,
                          MTensor &features_rest, unsigned degree, unsigned degrees_to_use,
                          MTensor &v_xy, MTensor &v_conic, MTensor &v_colors_rgb, MTensor &v_colors_aux,
                          float depth_scale,
                          MTensor &v_means_posed, MTensor &v_cov_posed,
                          MTensor &v_features_dc, MTensor &v_features_rest);

void kgs_adam(MTensor &param, MTensor &grad, MTensor &exp_avg, MTensor &exp_avg_sq,
              float step_size, float bc2_sqrt, float beta1, float beta2, float eps, uint32_t group_idx);

#endif
