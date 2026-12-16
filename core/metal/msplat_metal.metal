#include <metal_stdlib>

using namespace metal;

#define BLOCK_X 16
#define BLOCK_Y 16
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define RAST_BLOCK_X 8
#define RAST_BLOCK_Y 8
#define RAST_BLOCK_SIZE (RAST_BLOCK_X * RAST_BLOCK_Y)
#define CHANNELS 3
#define MAX_REGISTER_CHANNELS 3

constant float SH_C0 = 0.28209479177387814f;
constant float SH_C1 = 0.4886025119029199f;
constant float SH_C2[] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f};
constant float SH_C3[] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f};
constant float SH_C4[] = {
    2.5033429417967046f,
    -1.7701307697799304,
    0.9461746957575601f,
    -0.6690465435572892f,
    0.10578554691520431f,
    -0.6690465435572892f,
    0.47308734787878004f,
    -1.7701307697799304f,
    0.6258357354491761f};

inline uint num_sh_bases(const uint degree) {
    if (degree == 0)
        return 1;
    if (degree == 1)
        return 4;
    if (degree == 2)
        return 9;
    if (degree == 3)
        return 16;
    return 25;
}

inline float ndc2pix(const float x, const float W, const float cx) {
    return 0.5f * W * x + cx - 0.5;
}

inline void get_bbox(
    const float2 center,
    const float2 dims,
    const int3 img_size,
    thread uint2 &bb_min,
    thread uint2 &bb_max
) {
    // Clamp axis-aligned bounding box to valid range [0, img_size).
    // Returns inclusive min, exclusive max.
    bb_min.x = min(max(0, (int)(center.x - dims.x)), img_size.x);
    bb_max.x = min(max(0, (int)(center.x + dims.x + 1)), img_size.x);
    bb_min.y = min(max(0, (int)(center.y - dims.y)), img_size.y);
    bb_max.y = min(max(0, (int)(center.y + dims.y + 1)), img_size.y);
}

inline void get_tile_bbox(
    const float2 pix_center,
    const float2 pix_radius,
    const int3 tile_bounds,
    thread uint2 &tile_min,
    thread uint2 &tile_max
) {
    // Convert pixel-space center/radius to tile coordinates and compute AABB.
    float2 tile_center = {
        pix_center.x / (float)BLOCK_X, pix_center.y / (float)BLOCK_Y
    };
    float2 tile_radius = {
        pix_radius.x / (float)BLOCK_X, pix_radius.y / (float)BLOCK_Y
    };
    get_bbox(tile_center, tile_radius, tile_bounds, tile_min, tile_max);
}

// Affine transform: mat (row-major 4x3) applied to point p.
inline float3 transform_4x3(constant float *mat, const float3 p) {
    float3 out = {
        mat[0] * p.x + mat[1] * p.y + mat[2] * p.z + mat[3],
        mat[4] * p.x + mat[5] * p.y + mat[6] * p.z + mat[7],
        mat[8] * p.x + mat[9] * p.y + mat[10] * p.z + mat[11],
    };
    return out;
}

// Full 4x4 row-major transform, returns homogeneous coordinates.
inline float4 transform_4x4(constant float *mat, const float3 p) {
    float4 out = {
        mat[0] * p.x + mat[1] * p.y + mat[2] * p.z + mat[3],
        mat[4] * p.x + mat[5] * p.y + mat[6] * p.z + mat[7],
        mat[8] * p.x + mat[9] * p.y + mat[10] * p.z + mat[11],
        mat[12] * p.x + mat[13] * p.y + mat[14] * p.z + mat[15],
    };
    return out;
}

// Fast-math-proof finiteness tests. isfinite()/isnan() may legally be folded
// to constants under fast-math (default for this metallib), and whether that
// happens is a per-GPU-family backend decision — the M1 NaN epidemic showed
// containment must not depend on it. A bit test on the exponent field cannot
// be folded: exponent all-ones ⇔ Inf or NaN.
inline bool finite_bits(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}
inline bool finite_bits3(float3 v) {
    return finite_bits(v.x) && finite_bits(v.y) && finite_bits(v.z);
}
inline bool finite_bits4(float4 v) {
    return finite_bits(v.x) && finite_bits(v.y) && finite_bits(v.z) && finite_bits(v.w);
}

// Clamped log-scale → linear scale. |log s| ≤ 15 covers any physically
// meaningful gaussian (e^±15) while keeping exp() finite when the optimizer
// or SGLD noise drives a parameter out of range. Under fast-math a single
// Inf here propagates NaN through cov3d with no downstream containment.
inline float3 exp_scale_clamped(const float3 log_scale) {
    return exp(clamp(log_scale, -15.f, 15.f));
}

// Normalized quaternion → 3x3 rotation matrix (column-major for Metal).
inline float3x3 quat_to_rotmat(const float4 quat) {
    // Epsilon floor: rsqrt(0) = Inf for a degenerate/zeroed quaternion.
    float s = rsqrt(max(
        quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z,
        1e-8f
    ));
    float w = quat.x * s;
    float x = quat.y * s;
    float y = quat.z * s;
    float z = quat.w * s;

    return float3x3(
        1.f - 2.f * (y * y + z * z),
        2.f * (x * y + w * z),
        2.f * (x * z - w * y),
        2.f * (x * y - w * z),
        1.f - 2.f * (x * x + z * z),
        2.f * (y * z + w * x),
        2.f * (x * z + w * y),
        2.f * (y * z - w * x),
        1.f - 2.f * (x * x + y * y)
    );
}

// Returns true if point is behind the near plane (should be culled).
inline bool clip_near_plane(
    const float3 p, 
    constant float *viewmat, 
    thread float3 &p_view, 
    float thresh
) {
    p_view = transform_4x3(viewmat, p);
    if (p_view.z <= thresh) {
        return true;
    }
    return false;
}

inline float3x3 scale_to_mat(const float3 scale, const float glob_scale) {
    float3x3 S = float3x3(1.f);
    S[0][0] = glob_scale * scale.x;
    S[1][1] = glob_scale * scale.y;
    S[2][2] = glob_scale * scale.z;
    return S;
}

// Build 3D covariance matrix from scale + quaternion: cov = R*S*S^T*R^T.
// Stores upper triangle (6 floats) since the matrix is symmetric.
inline void scale_rot_to_cov3d(
    const float3 scale, const float glob_scale, const float4 quat, device float *cov3d
) {
    float3x3 R = quat_to_rotmat(quat);
    float3x3 S = scale_to_mat(scale, glob_scale);

    float3x3 M = R * S;
    float3x3 tmp = M * transpose(M);

    cov3d[0] = tmp[0][0];
    cov3d[1] = tmp[0][1];
    cov3d[2] = tmp[0][2];
    cov3d[3] = tmp[1][1];
    cov3d[4] = tmp[1][2];
    cov3d[5] = tmp[2][2];
}

// Thread-local overload: writes cov3d to registers instead of device memory
inline void scale_rot_to_cov3d(
    const float3 scale, const float glob_scale, const float4 quat, thread float *cov3d
) {
    float3x3 R = quat_to_rotmat(quat);
    float3x3 S = scale_to_mat(scale, glob_scale);
    float3x3 M = R * S;
    float3x3 tmp = M * transpose(M);
    cov3d[0] = tmp[0][0];
    cov3d[1] = tmp[0][1];
    cov3d[2] = tmp[0][2];
    cov3d[3] = tmp[1][1];
    cov3d[4] = tmp[1][2];
    cov3d[5] = tmp[2][2];
}

// Project 3D covariance to 2D via EWA splatting.
// Takes pre-computed view-space position; exploits J sparsity (5/9 nonzero).
float3 project_cov3d_ewa(
    device float* cov3d,
    constant float* viewmat,
    const float fx,
    const float fy,
    const float tan_fovx,
    const float tan_fovy,
    float3 p_view
) {
    // Clamp view-space position to avoid extreme covariance at FOV edges
    float lim_x = 1.3f * tan_fovx;
    float lim_y = 1.3f * tan_fovy;
    p_view.x = p_view.z * min(lim_x, max(-lim_x, p_view.x / p_view.z));
    p_view.y = p_view.z * min(lim_y, max(-lim_y, p_view.y / p_view.z));

    float rz = 1.f / p_view.z;
    float rz2 = rz * rz;

    // T = J * W where J has only 5 nonzero entries.
    // Instead of full 3x3 matmul, compute T rows directly.
    // T_row0 = j00 * M_row0 + j20 * M_row2 (viewmat is row-major)
    // T_row1 = j11 * M_row1 + j21 * M_row2
    float j00 = fx * rz;
    float j11 = fy * rz;
    float j20 = -fx * p_view.x * rz2;
    float j21 = -fy * p_view.y * rz2;

    float3 mr0 = float3(viewmat[0], viewmat[1], viewmat[2]);
    float3 mr1 = float3(viewmat[4], viewmat[5], viewmat[6]);
    float3 mr2 = float3(viewmat[8], viewmat[9], viewmat[10]);

    float3 t0 = j00 * mr0 + j20 * mr2;  // T row 0
    float3 t1 = j11 * mr1 + j21 * mr2;  // T row 1

    // cov2d = T * V * T^T, upper-left 2x2 only (3 values)
    float v00 = cov3d[0], v01 = cov3d[1], v02 = cov3d[2];
    float v11 = cov3d[3], v12 = cov3d[4], v22 = cov3d[5];

    float3 tv0 = float3(t0.x*v00 + t0.y*v01 + t0.z*v02,
                         t0.x*v01 + t0.y*v11 + t0.z*v12,
                         t0.x*v02 + t0.y*v12 + t0.z*v22);
    float3 tv1 = float3(t1.x*v00 + t1.y*v01 + t1.z*v02,
                         t1.x*v01 + t1.y*v11 + t1.z*v12,
                         t1.x*v02 + t1.y*v12 + t1.z*v22);

    return float3(dot(tv0, t0) + 0.3f, dot(tv0, t1), dot(tv1, t1) + 0.3f);
}

// Thread-local overload: reads cov3d from registers
float3 project_cov3d_ewa(
    thread float* cov3d,
    constant float* viewmat,
    const float fx,
    const float fy,
    const float tan_fovx,
    const float tan_fovy,
    float3 p_view
) {
    float lim_x = 1.3f * tan_fovx;
    float lim_y = 1.3f * tan_fovy;
    p_view.x = p_view.z * min(lim_x, max(-lim_x, p_view.x / p_view.z));
    p_view.y = p_view.z * min(lim_y, max(-lim_y, p_view.y / p_view.z));

    float rz = 1.f / p_view.z;
    float rz2 = rz * rz;

    float j00 = fx * rz;
    float j11 = fy * rz;
    float j20 = -fx * p_view.x * rz2;
    float j21 = -fy * p_view.y * rz2;

    float3 mr0 = float3(viewmat[0], viewmat[1], viewmat[2]);
    float3 mr1 = float3(viewmat[4], viewmat[5], viewmat[6]);
    float3 mr2 = float3(viewmat[8], viewmat[9], viewmat[10]);

    float3 t0 = j00 * mr0 + j20 * mr2;
    float3 t1 = j11 * mr1 + j21 * mr2;

    float v00 = cov3d[0], v01 = cov3d[1], v02 = cov3d[2];
    float v11 = cov3d[3], v12 = cov3d[4], v22 = cov3d[5];

    float3 tv0 = float3(t0.x*v00 + t0.y*v01 + t0.z*v02,
                         t0.x*v01 + t0.y*v11 + t0.z*v12,
                         t0.x*v02 + t0.y*v12 + t0.z*v22);
    float3 tv1 = float3(t1.x*v00 + t1.y*v01 + t1.z*v02,
                         t1.x*v01 + t1.y*v11 + t1.z*v12,
                         t1.x*v02 + t1.y*v12 + t1.z*v22);

    return float3(dot(tv0, t0) + 0.3f, dot(tv0, t1), dot(tv1, t1) + 0.3f);
}

inline bool compute_cov2d_bounds(
    const float3 cov2d, 
    thread float3 &conic, 
    thread float &radius
) {
    // Invert 2x2 covariance (upper triangle in cov2d.xyz) to get the conic,
    // and compute the gaussian's screen-space radius from eigenvalues (3-sigma).
    // A valid (blurred) covariance has det ≥ ~0.09; reject near-zero, negative,
    // and NaN dets (the `!(>)` form catches NaN) — 1/tiny → Inf conic under fast-math.
    float det = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
    if (!(det > 1e-6f))
        return false;
    float inv_det = 1.f / det;

    // Conic = inverse of 2x2 covariance
    conic.x = cov2d.z * inv_det;
    conic.y = -cov2d.y * inv_det;
    conic.z = cov2d.x * inv_det;

    float b = 0.5f * (cov2d.x + cov2d.z);
    float disc = sqrt(max(0.1f, b * b - det));
    // 3-sigma radius from the larger eigenvalue
    radius = ceil(3.f * sqrt(b + disc));
    return true;
}

// Project 3D point to pixel coordinates via projection matrix.
inline float2 project_pix(
    constant float *mat, const float3 p, const uint2 img_size, const float2 pp
) {
    float4 p_hom = transform_4x4(mat, p);
    float rw = 1.f / (p_hom.w + 1e-6f);
    float3 p_proj = {p_hom.x * rw, p_hom.y * rw, p_hom.z * rw};
    return {
        ndc2pix(p_proj.x, (int)img_size.x, pp.x), ndc2pix(p_proj.y, (int)img_size.y, pp.y)
    };
}

// Metal pads vector types in arrays (e.g. float3 → 16 bytes). These helpers
// read/write contiguous packed data by indexing into the underlying scalar buffer.

inline int2 read_packed_int2(constant int* arr, int idx) {
    return int2(arr[2*idx], arr[2*idx+1]);
}

inline void write_packed_int2(device int* arr, int idx, int2 val) {
    arr[2*idx] = val.x;
    arr[2*idx+1] = val.y;
}

inline void write_packed_int2x(device int* arr, int idx, int x) {
    arr[2*idx] = x;
}

inline void write_packed_int2y(device int* arr, int idx, int y) {
    arr[2*idx+1] = y;
}

inline float2 read_packed_float2(constant float* arr, int idx) {
    return float2(arr[2*idx], arr[2*idx+1]);
}

inline float2 read_packed_float2(device float* arr, int idx) {
    return float2(arr[2*idx], arr[2*idx+1]);
}

inline void write_packed_float2(device float* arr, int idx, float2 val) {
    arr[2*idx] = val.x;
    arr[2*idx+1] = val.y;
}

inline int3 read_packed_int3(constant int* arr, int idx) {
    return int3(arr[3*idx], arr[3*idx+1], arr[3*idx+2]);
}

inline void write_packed_int3(device int* arr, int idx, int3 val) {
    arr[3*idx] = val.x;
    arr[3*idx+1] = val.y;
    arr[3*idx+2] = val.z;
}

inline float3 read_packed_float3(constant float* arr, int idx) {
    return float3(arr[3*idx], arr[3*idx+1], arr[3*idx+2]);
}

inline float3 read_packed_float3(device float* arr, int idx) {
    return float3(arr[3*idx], arr[3*idx+1], arr[3*idx+2]);
}

inline float3 read_packed_float3(device const float* arr, int idx) {
    return float3(arr[3*idx], arr[3*idx+1], arr[3*idx+2]);
}

inline void write_packed_float3(device float* arr, int idx, float3 val) {
    arr[3*idx] = val.x;
    arr[3*idx+1] = val.y;
    arr[3*idx+2] = val.z;
}

inline float4 read_packed_float4(constant float* arr, int idx) {
    return float4(arr[4*idx], arr[4*idx+1], arr[4*idx+2], arr[4*idx+3]);
}

inline void write_packed_float4(device float* arr, int idx, float4 val) {
    arr[4*idx] = val.x;
    arr[4*idx+1] = val.y;
    arr[4*idx+2] = val.z;
    arr[4*idx+3] = val.w;
}

// Forward projection: one thread per gaussian. Computes 2D position, conic, radius.
kernel void project_gaussians_forward_kernel(
    constant int& num_points,
    constant float* means3d, // float3
    constant float* scales, // float3
    constant float& glob_scale,
    constant float* quats, // float4
    constant float* viewmat,
    constant float* projmat,
    constant float4& intrins,
    constant uint2& img_size,
    constant uint3& tile_bounds,
    constant float& clip_thresh,
    device float* covs3d,
    device float* xys, // float2
    device float* depths,
    device int* radii,
    device float* conics, // float3
    device int32_t* num_tiles_hit,
    device float* aabb, // float2: per-axis pixel extents
    uint3 gp [[thread_position_in_grid]]
) {
    uint idx = gp.x;
    if (idx >= num_points) {
        return;
    }
    radii[idx] = 0;
    num_tiles_hit[idx] = 0;

    float3 p_world = read_packed_float3(means3d, idx);
    float3 p_view;
    if (clip_near_plane(p_world, viewmat, p_view, clip_thresh)) {
        return;
    }

    // compute the projected covariance
    // scales are in log-space; exp() here to avoid a separate MPS dispatch
    float3 scale = exp_scale_clamped(read_packed_float3(scales, idx));
    float4 quat = read_packed_float4(quats, idx);
    device float *cur_cov3d = &(covs3d[6 * idx]);
    scale_rot_to_cov3d(scale, glob_scale, quat, cur_cov3d);

    // project to 2d with ewa approximation
    float fx = intrins.x;
    float fy = intrins.y;
    float cx = intrins.z;
    float cy = intrins.w;
    float tan_fovx = 0.5f * img_size.x / fx;
    float tan_fovy = 0.5f * img_size.y / fy;
    float3 cov2d = project_cov3d_ewa(
        cur_cov3d, viewmat, fx, fy, tan_fovx, tan_fovy, p_view
    );

    float3 conic;
    float radius;
    bool ok = compute_cov2d_bounds(cov2d, conic, radius);
    if (!ok) {
        return; // zero determinant
    }
    write_packed_float3(conics, idx, conic);

    float aabb_x = ceil(3.0f * sqrt(cov2d.x));
    float aabb_y = ceil(3.0f * sqrt(cov2d.z));

    // compute the projected mean
    float2 center = project_pix(projmat, p_world, img_size, {cx, cy});
    uint2 tile_min, tile_max;
    get_tile_bbox(center, float2(aabb_x, aabb_y), (int3)tile_bounds, tile_min, tile_max);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) {
        return;
    }

    num_tiles_hit[idx] = tile_area;
    depths[idx] = p_view.z;
    radii[idx] = (int)radius;
    write_packed_float2(xys, idx, center);
    aabb[idx * 2] = aabb_x;
    aabb[idx * 2 + 1] = aabb_y;
}

kernel void nd_rasterize_forward_kernel(
    constant uint3& tile_bounds,
    constant uint3& img_size,
    constant uint& channels,
    constant int* tile_bins, // int2
    constant float* packed_xy_opac, // float3: (x, y, sigmoid(opacity))
    constant float* packed_conic,   // float3
    constant float* packed_rgb,     // float3: raw SH (NOT clamped)
    device float* final_Ts,
    device int* final_index,
    device float* out_img,
    constant float* background,
    constant uint2& blockDim,
    constant uint2& tile_range,  // tile group [x, y): other pixels are left untouched
    uint2 blockIdx [[threadgroup_position_in_grid]],
    uint2 threadIdx [[thread_position_in_threadgroup]],
    uint tr [[thread_index_in_threadgroup]]
) {
    // Threadgroup-batched forward rasterization: all threads in a tile
    // cooperatively load Gaussian data into shared memory, then read from it.
    int32_t i = blockIdx.y * blockDim.y + threadIdx.y;
    int32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    // Map pixel coords back to parent 16x16 tile for tile_bins lookup
    int32_t tile_id = ((int)i / BLOCK_Y) * tile_bounds.x + ((int)j / BLOCK_X);
    // an 8x8 threadgroup lies inside one 16x16 tile: uniform exit, before any barrier
    if ((uint)tile_id < tile_range.x || (uint)tile_id >= tile_range.y) return;
    float px = (float)j;
    float py = (float)i;
    int32_t pix_id = i * (int)img_size.x + j;

    const bool inside = (i < (int)img_size.y && j < (int)img_size.x);

    // which gaussians to look through in this tile
    int2 range = read_packed_int2(tile_bins, tile_id);
    const int num_batches = (range.y - range.x + RAST_BLOCK_SIZE - 1) / RAST_BLOCK_SIZE;

    // threadgroup shared memory for batch loading
    threadgroup float3 xy_opacity_batch[RAST_BLOCK_SIZE];
    threadgroup float3 conic_batch[RAST_BLOCK_SIZE];
    threadgroup float3 rgbs_batch[RAST_BLOCK_SIZE];

    float T = 1.f;
    float3 pix_out = {0.f, 0.f, 0.f};
    int last_contributor = range.x - 1;
    bool done = false;

    for (int b = 0; b < num_batches; ++b) {
        // sync before loading next batch
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // each thread loads one gaussian into shared memory
        int batch_start = range.x + RAST_BLOCK_SIZE * b;
        int idx = batch_start + tr;
        if (idx < range.y) {
            // Sequential reads from packed sorted-order buffers
            xy_opacity_batch[tr] = read_packed_float3(packed_xy_opac, idx);
            conic_batch[tr] = read_packed_float3(packed_conic, idx);
            // packed_rgb has raw SH output — clamp_min(raw + 0.5, 0)
            const float3 raw_c = read_packed_float3(packed_rgb, idx);
            rgbs_batch[tr] = max(raw_c + 0.5f, 0.0f);
        }
        // wait for all threads to finish loading
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (done || !inside) continue;

        int batch_size = min(RAST_BLOCK_SIZE, range.y - batch_start);

        // process gaussians in this batch
        for (int t = 0; t < batch_size; ++t) {
            const float3 conic_local = conic_batch[t];
            const float3 xy_opac = xy_opacity_batch[t];
            const float2 delta = {xy_opac.x - px, xy_opac.y - py};

            const float sigma = fma(0.5f,
                fma(conic_local.x, delta.x * delta.x, conic_local.z * delta.y * delta.y),
                conic_local.y * delta.x * delta.y);
            // Early-out: skip exp() when the result is guaranteed to be discarded.
            // alpha = min(0.999, opacity * exp(-sigma)), discarded when alpha < 1/255.
            // opacity = sigmoid(raw) ∈ [0,1], so alpha ≤ exp(-sigma).
            // exp(-5.55) ≈ 0.00389 < 1/255 ≈ 0.00392, so sigma ≥ 5.55 ⟹ alpha < 1/255.
            // Empirically 94% of evaluations have sigma ≥ 5.55 (garden scene, mipnerf360).
            // NaN passes both range checks below (all comparisons false) and
            // min() may leak it into the pixel under fast-math — a per-family
            // codegen choice (the Apple7 NaN-pixel seed). Bit-test first.
            if (!finite_bits(sigma) || sigma < 0.f || sigma >= 5.55f) {
                continue;
            }

            const float alpha = min(0.999f, xy_opac.z * exp(-sigma));
            if (alpha < 1.f / 255.f) {
                continue;
            }

            const float next_T = T * (1.f - alpha);
            if (next_T <= 1e-4f) {
                last_contributor = batch_start + t - 1;
                done = true;
                break;
            }

            const float vis = alpha * T;
            const float3 rgb = rgbs_batch[t];
            pix_out = fma(rgb, vis, pix_out);
            T = next_T;
            last_contributor = batch_start + t;
        }
    }

    if (inside) {
        final_Ts[pix_id] = T;
        final_index[pix_id] = last_contributor;
        // Fused clamp_max(output, 1.0) — saturate clamps to [0,1]
        float3 bg = {background[0], background[1], background[2]};
        float3 final_rgb = saturate(fma(bg, T, pix_out));
        out_img[CHANNELS * pix_id + 0] = final_rgb.x;
        out_img[CHANNELS * pix_id + 1] = final_rgb.y;
        out_img[CHANNELS * pix_id + 2] = final_rgb.z;
    }
}

void sh_coeffs_to_color(
    const uint degree,
    const float3 viewdir,
    constant float *dc_coeffs,
    constant float *rest_coeffs,
    device float *colors
) {
    for (int c = 0; c < CHANNELS; ++c) {
        colors[c] = SH_C0 * dc_coeffs[c];
    }
    if (degree < 1) {
        return;
    }

    // viewdir is already normalized by caller (normalize() in project_and_sh_forward_kernel etc.)
    float x = viewdir.x;
    float y = viewdir.y;
    float z = viewdir.z;

    float xx = x * x;
    float xy = x * y;
    float xz = x * z;
    float yy = y * y;
    float yz = y * z;
    float zz = z * z;
    for (int c = 0; c < CHANNELS; ++c) {
        colors[c] += SH_C1 * (-y * rest_coeffs[0 * CHANNELS + c] +
                              z * rest_coeffs[1 * CHANNELS + c] -
                              x * rest_coeffs[2 * CHANNELS + c]);
        if (degree < 2) {
            continue;
        }
        colors[c] +=
            (SH_C2[0] * xy * rest_coeffs[3 * CHANNELS + c] +
             SH_C2[1] * yz * rest_coeffs[4 * CHANNELS + c] +
             SH_C2[2] * (2.f * zz - xx - yy) * rest_coeffs[5 * CHANNELS + c] +
             SH_C2[3] * xz * rest_coeffs[6 * CHANNELS + c] +
             SH_C2[4] * (xx - yy) * rest_coeffs[7 * CHANNELS + c]);
        if (degree < 3) {
            continue;
        }
        colors[c] +=
            (SH_C3[0] * y * (3.f * xx - yy) * rest_coeffs[8 * CHANNELS + c] +
             SH_C3[1] * xy * z * rest_coeffs[9 * CHANNELS + c] +
             SH_C3[2] * y * (4.f * zz - xx - yy) * rest_coeffs[10 * CHANNELS + c] +
             SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy) *
                 rest_coeffs[11 * CHANNELS + c] +
             SH_C3[4] * x * (4.f * zz - xx - yy) * rest_coeffs[12 * CHANNELS + c] +
             SH_C3[5] * z * (xx - yy) * rest_coeffs[13 * CHANNELS + c] +
             SH_C3[6] * x * (xx - 3.f * yy) * rest_coeffs[14 * CHANNELS + c]);
        if (degree < 4) {
            continue;
        }
        colors[c] +=
            (SH_C4[0] * xy * (xx - yy) * rest_coeffs[15 * CHANNELS + c] +
             SH_C4[1] * yz * (3.f * xx - yy) * rest_coeffs[16 * CHANNELS + c] +
             SH_C4[2] * xy * (7.f * zz - 1.f) * rest_coeffs[17 * CHANNELS + c] +
             SH_C4[3] * yz * (7.f * zz - 3.f) * rest_coeffs[18 * CHANNELS + c] +
             SH_C4[4] * (zz * (35.f * zz - 30.f) + 3.f) *
                 rest_coeffs[19 * CHANNELS + c] +
             SH_C4[5] * xz * (7.f * zz - 3.f) * rest_coeffs[20 * CHANNELS + c] +
             SH_C4[6] * (xx - yy) * (7.f * zz - 1.f) *
                 rest_coeffs[21 * CHANNELS + c] +
             SH_C4[7] * xz * (xx - 3.f * yy) * rest_coeffs[22 * CHANNELS + c] +
             SH_C4[8] * (xx * (xx - 3.f * yy) - yy * (3.f * xx - yy)) *
                 rest_coeffs[23 * CHANNELS + c]);
    }
}

void sh_coeffs_to_color_vjp(
    const uint degree,
    const float3 viewdir,
    constant float *v_colors,
    device float *v_dc_coeffs,
    device float *v_rest_coeffs
) {
    #pragma unroll
    for (int c = 0; c < CHANNELS; ++c) {
        v_dc_coeffs[c] = SH_C0 * v_colors[c];
    }
    if (degree < 1) {
        return;
    }

    // viewdir is already normalized by caller
    float x = viewdir.x;
    float y = viewdir.y;
    float z = viewdir.z;

    float xx = x * x;
    float xy = x * y;
    float xz = x * z;
    float yy = y * y;
    float yz = y * z;
    float zz = z * z;

    #pragma unroll
    for (int c = 0; c < CHANNELS; ++c) {
        float v1 = -SH_C1 * y;
        float v2 = SH_C1 * z;
        float v3 = -SH_C1 * x;
        v_rest_coeffs[0 * CHANNELS + c] = v1 * v_colors[c];
        v_rest_coeffs[1 * CHANNELS + c] = v2 * v_colors[c];
        v_rest_coeffs[2 * CHANNELS + c] = v3 * v_colors[c];
        if (degree < 2) {
            continue;
        }
        float v4 = SH_C2[0] * xy;
        float v5 = SH_C2[1] * yz;
        float v6 = SH_C2[2] * (2.f * zz - xx - yy);
        float v7 = SH_C2[3] * xz;
        float v8 = SH_C2[4] * (xx - yy);
        v_rest_coeffs[3 * CHANNELS + c] = v4 * v_colors[c];
        v_rest_coeffs[4 * CHANNELS + c] = v5 * v_colors[c];
        v_rest_coeffs[5 * CHANNELS + c] = v6 * v_colors[c];
        v_rest_coeffs[6 * CHANNELS + c] = v7 * v_colors[c];
        v_rest_coeffs[7 * CHANNELS + c] = v8 * v_colors[c];
        if (degree < 3) {
            continue;
        }
        float v9 = SH_C3[0] * y * (3.f * xx - yy);
        float v10 = SH_C3[1] * xy * z;
        float v11 = SH_C3[2] * y * (4.f * zz - xx - yy);
        float v12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
        float v13 = SH_C3[4] * x * (4.f * zz - xx - yy);
        float v14 = SH_C3[5] * z * (xx - yy);
        float v15 = SH_C3[6] * x * (xx - 3.f * yy);
        v_rest_coeffs[8 * CHANNELS + c] = v9 * v_colors[c];
        v_rest_coeffs[9 * CHANNELS + c] = v10 * v_colors[c];
        v_rest_coeffs[10 * CHANNELS + c] = v11 * v_colors[c];
        v_rest_coeffs[11 * CHANNELS + c] = v12 * v_colors[c];
        v_rest_coeffs[12 * CHANNELS + c] = v13 * v_colors[c];
        v_rest_coeffs[13 * CHANNELS + c] = v14 * v_colors[c];
        v_rest_coeffs[14 * CHANNELS + c] = v15 * v_colors[c];
        if (degree < 4) {
            continue;
        }
        float v16 = SH_C4[0] * xy * (xx - yy);
        float v17 = SH_C4[1] * yz * (3.f * xx - yy);
        float v18 = SH_C4[2] * xy * (7.f * zz - 1.f);
        float v19 = SH_C4[3] * yz * (7.f * zz - 3.f);
        float v20 = SH_C4[4] * (zz * (35.f * zz - 30.f) + 3.f);
        float v21 = SH_C4[5] * xz * (7.f * zz - 3.f);
        float v22 = SH_C4[6] * (xx - yy) * (7.f * zz - 1.f);
        float v23 = SH_C4[7] * xz * (xx - 3.f * yy);
        float v24 = SH_C4[8] * (xx * (xx - 3.f * yy) - yy * (3.f * xx - yy));
        v_rest_coeffs[15 * CHANNELS + c] = v16 * v_colors[c];
        v_rest_coeffs[16 * CHANNELS + c] = v17 * v_colors[c];
        v_rest_coeffs[17 * CHANNELS + c] = v18 * v_colors[c];
        v_rest_coeffs[18 * CHANNELS + c] = v19 * v_colors[c];
        v_rest_coeffs[19 * CHANNELS + c] = v20 * v_colors[c];
        v_rest_coeffs[20 * CHANNELS + c] = v21 * v_colors[c];
        v_rest_coeffs[21 * CHANNELS + c] = v22 * v_colors[c];
        v_rest_coeffs[22 * CHANNELS + c] = v23 * v_colors[c];
        v_rest_coeffs[23 * CHANNELS + c] = v24 * v_colors[c];
    }
}

// Gradient of the degree 1..3 SH basis polynomials of sh_coeffs_to_color w.r.t. the (unit) view
// direction components (x, y, z), treated as free variables. b = 0..14 indexes rest bases.
inline float3 sh_rest_basis_grad(uint b, float3 d) {
    const float x = d.x, y = d.y, z = d.z;
    switch (b) {
        case 0:  return float3(0.f, -SH_C1, 0.f);
        case 1:  return float3(0.f, 0.f, SH_C1);
        case 2:  return float3(-SH_C1, 0.f, 0.f);
        case 3:  return SH_C2[0] * float3(y, x, 0.f);
        case 4:  return SH_C2[1] * float3(0.f, z, y);
        case 5:  return SH_C2[2] * float3(-2.f * x, -2.f * y, 4.f * z);
        case 6:  return SH_C2[3] * float3(z, 0.f, x);
        case 7:  return SH_C2[4] * float3(2.f * x, -2.f * y, 0.f);
        case 8:  return SH_C3[0] * float3(6.f * x * y, 3.f * x * x - 3.f * y * y, 0.f);
        case 9:  return SH_C3[1] * float3(y * z, x * z, x * y);
        case 10: return SH_C3[2] * float3(-2.f * x * y, 4.f * z * z - x * x - 3.f * y * y, 8.f * y * z);
        case 11: return SH_C3[3] * float3(-6.f * x * z, -6.f * y * z, 6.f * z * z - 3.f * x * x - 3.f * y * y);
        case 12: return SH_C3[4] * float3(4.f * z * z - 3.f * x * x - y * y, -2.f * x * y, 8.f * x * z);
        case 13: return SH_C3[5] * float3(2.f * x * z, -2.f * y * z, x * x - y * y);
        case 14: return SH_C3[6] * float3(3.f * x * x - 3.f * y * y, -6.f * x * y, 0.f);
    }
    return float3(0.f);
}

// d(colour)/d(position) contracted with the colour gradient, through viewdir = normalize(p - cam).
// wb[b] = dot(v_color, rest coefficients of basis b); nb = number of rest bases in use (<= 15).
inline float3 sh_view_dir_vjp_pos(uint nb, float3 p_minus_cam, thread const float* wb) {
    const float len = length(p_minus_cam);
    if (!(len > 0.f)) return float3(0.f);
    const float3 d = p_minus_cam / len;
    float3 vd = float3(0.f);
    for (uint b = 0; b < nb; ++b) vd += wb[b] * sh_rest_basis_grad(b, d);
    return (vd - d * dot(d, vd)) / len;
}

kernel void compute_sh_forward_kernel(
    constant uint& num_points,
    constant uint& degree,
    constant uint& degrees_to_use,
    constant float* means3d, // float3
    constant float3& cam_pos,
    constant float* coeffs,
    device float* colors,
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= num_points) {
        return;
    }
    // Compute view direction from means and camera position (fused, avoids 3 MPS ops)
    float3 viewdir = normalize(read_packed_float3(means3d, idx) - cam_pos);

    const uint num_channels = 3;
    uint num_bases = num_sh_bases(degree);
    uint idx_sh = num_bases * num_channels * idx;
    uint idx_col = num_channels * idx;

    sh_coeffs_to_color(
        degrees_to_use, viewdir, &(coeffs[idx_sh]), &(coeffs[idx_sh + CHANNELS]), &(colors[idx_col])
    );
}

kernel void compute_sh_backward_kernel(
    constant uint& num_points,
    constant uint& degree,
    constant uint& degrees_to_use,
    constant float* means3d, // float3
    constant float3& cam_pos,
    constant float* v_colors,
    device float* v_coeffs,
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= num_points) {
        return;
    }
    // Recompute view direction (same as forward)
    float3 viewdir = normalize(read_packed_float3(means3d, idx) - cam_pos);

    const uint num_channels = 3;
    uint num_bases = num_sh_bases(degree);
    uint idx_sh = num_bases * num_channels * idx;
    uint idx_col = num_channels * idx;

    sh_coeffs_to_color_vjp(
        degrees_to_use, viewdir, &(v_colors[idx_col]), &(v_coeffs[idx_sh]), &(v_coeffs[idx_sh + CHANNELS])
    );
}

// Build (tile_id, depth) pairs for each gaussian-tile intersection.
kernel void map_gaussian_to_intersects_kernel(
    constant int& num_points,
    constant float* xys, // float2
    constant float* depths,
    constant int* radii,
    constant int32_t* num_tiles_hit,
    constant uint3& tile_bounds,
    constant uint& capacity,
    device int64_t* isect_ids,
    device int32_t* gaussian_ids,
    constant float* aabb, // float2: per-axis pixel extents
    device atomic_uint* overflow_flag, // set to 1 if any intersection exceeds capacity
    uint3 gp [[thread_position_in_grid]]
) {
    uint idx = gp.x;
    if (idx >= num_points)
        return;
    if (radii[idx] <= 0)
        return;
    // get the tile bbox for gaussian using AABB extents
    uint2 tile_min, tile_max;
    float2 center = read_packed_float2(xys, idx);
    get_tile_bbox(center, read_packed_float2(aabb, idx), (int3)tile_bounds, tile_min, tile_max);

    // update the intersection info for all tiles this gaussian hits
    int32_t cur_idx = (idx == 0) ? 0 : num_tiles_hit[idx - 1];
    // Compressed sort key: tile_id in bits [16:31], upper 16 bits of float depth in bits [0:15].
    // Upper 16 bits of positive float preserve ordering (sign+exponent+7 mantissa bits).
    // Reduces effective key width from ~48 to ~28 bits → 4 radix passes instead of 6.
    int64_t depth_16 = ((int64_t) * (constant int32_t *)&(depths[idx])) >> 16;
    for (int i = tile_min.y; i < tile_max.y; ++i) {
        for (int j = tile_min.x; j < tile_max.x; ++j) {
            if ((uint)cur_idx >= capacity) {
                atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
                return;
            }
            int64_t tile_id = i * tile_bounds.x + j;
            isect_ids[cur_idx] = (tile_id << 16) | (depth_16 & 0xFFFF);
            gaussian_ids[cur_idx] = idx;                     // 3D gaussian id
            ++cur_idx; // handles gaussians that hit more than one tile
        }
    }
}

// Find start/end offsets for each tile in the sorted intersection array.
kernel void get_tile_bin_edges_kernel(
    constant uint& capacity,
    constant int64_t* isect_ids_sorted,
    device int* tile_bins, // int2
    device const int32_t* cum_tiles_hit,
    constant uint& num_points,
    uint idx [[thread_position_in_grid]]
) {
    // Read actual intersection count from GPU-resident prefix sum
    uint num_intersects = min(capacity, (uint)cum_tiles_hit[num_points - 1]);
    if (idx >= num_intersects)
        return;
    // save the indices where the tile_id changes
    // Extract tile_id from compressed key: tile_id is in bits [16:]
    int32_t cur_tile_idx = (int32_t)(isect_ids_sorted[idx] >> 16);
    if (idx == 0 || idx == num_intersects - 1) {
        if (idx == 0)
            write_packed_int2x(tile_bins, cur_tile_idx, 0);
        if (idx == num_intersects - 1)
            write_packed_int2y(tile_bins, cur_tile_idx, num_intersects);
        return;
    }
    int32_t prev_tile_idx = (int32_t)(isect_ids_sorted[idx - 1] >> 16);
    if (prev_tile_idx != cur_tile_idx) {
        write_packed_int2y(tile_bins, prev_tile_idx, idx);
        write_packed_int2x(tile_bins, cur_tile_idx, idx);
        return;
    }
}

inline int warp_reduce_all_max(int val, const int warp_size) {
    return simd_max(val);
}

inline int warp_reduce_all_or(int val, const int warp_size) {
    return simd_or(val);
}

inline float3 warpSum3(float3 val, const int warp_size, const uint lane) {
    val.x = simd_sum(val.x);
    val.y = simd_sum(val.y);
    val.z = simd_sum(val.z);
    return val;
}

inline float2 warpSum2(float2 val, const int warp_size, const uint lane) {
    val.x = simd_sum(val.x);
    val.y = simd_sum(val.y);
    return val;
}

inline float warpSum(float val, const int warp_size, const uint lane) {
    return simd_sum(val);
}

kernel void rasterize_backward_kernel(
    constant uint3& tile_bounds,
    constant uint2& img_size,
    constant int32_t* gaussian_ids_sorted,
    constant int* tile_bins, // int2
    constant float* packed_xy_opac, // float3: (x, y, sigmoid(opacity))
    constant float* packed_conic,   // float3
    constant float* packed_rgb,     // float3: raw SH
    constant float* background, // single float3
    constant float* final_Ts,
    constant int* final_index,
    constant float* v_output, // float3
    device atomic_float* v_xy, // float2
    device atomic_float* v_conic, // float3
    device atomic_float* v_rgb, // float3
    device atomic_float* v_opacity,
    constant uint2& tile_range,  // tile group [x, y)
    constant float* out_img,     // forward output (saturated); d saturate / dx = 0 where it is 0 or 1
    uint3 gp [[thread_position_in_grid]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint tr [[thread_index_in_threadgroup]],
    uint warp_size [[threads_per_simdgroup]],
    uint wr [[thread_index_in_simdgroup]]
) {
    uint i = gp.y;
    uint j = gp.x;
    // Map pixel coords back to parent 16x16 tile for tile_bins lookup
    int32_t tile_id = ((int)i / BLOCK_Y) * tile_bounds.x + ((int)j / BLOCK_X);
    // an 8x8 threadgroup lies inside one 16x16 tile: uniform exit, before any barrier
    if ((uint)tile_id < tile_range.x || (uint)tile_id >= tile_range.y) return;

    const float px = (float)j;
    const float py = (float)i;
    // clamp this value to the last pixel
    const int32_t pix_id = min((int32_t)(i * img_size.x + j), (int32_t)(img_size.x * img_size.y - 1));

    // keep not rasterizing threads around for reading data
    const bool inside = (i < img_size.y && j < img_size.x);

    // this is the T AFTER the last gaussian in this pixel
    float T_final = final_Ts[pix_id];
    float T = T_final;
    // the contribution from gaussians behind the current one
    float3 buffer = {0.f, 0.f, 0.f};
    // index of last gaussian to contribute to this pixel
    const int bin_final = inside? final_index[pix_id] : 0;

    // have all threads in tile process the same gaussians in batches
    // first collect gaussians between range.x and range.y in batches
    // which gaussians to look through in this tile
    const int2 range = read_packed_int2(tile_bins, tile_id);
    const int num_batches = (range.y - range.x + RAST_BLOCK_SIZE - 1) / RAST_BLOCK_SIZE;

    threadgroup int32_t id_batch[RAST_BLOCK_SIZE];
    threadgroup float3 xy_opacity_batch[RAST_BLOCK_SIZE];
    threadgroup float3 conic_batch[RAST_BLOCK_SIZE];
    threadgroup float3 rgbs_batch[RAST_BLOCK_SIZE];

    // df/d_out for this pixel; the forward output is saturate()d, so channels at 0 or 1 pass no gradient
    float3 v_out = read_packed_float3(v_output, pix_id);
    {
        const float3 o = read_packed_float3(out_img, pix_id);
        v_out = select(v_out, float3(0.f), (o >= 1.f) | (o <= 0.f));
    }
    // Hoist loop-invariant background load and T_final * bg product
    const float3 bg = {background[0], background[1], background[2]};
    const float3 T_final_bg = T_final * bg;

    // collect and process batches of gaussians
    // each thread loads one gaussian at a time before rasterizing
    const int warp_bin_final = warp_reduce_all_max(bin_final, warp_size);

    // Subtile-level early exit: compute max bin_final across all warps,
    // skip leading batches where all gaussians are beyond any pixel's bin_final.
    const uint warp_id = tr / warp_size;
    constexpr uint NUM_WARPS = RAST_BLOCK_SIZE / 32;
    threadgroup int warp_max_finals[NUM_WARPS];
    if (wr == 0) warp_max_finals[warp_id] = warp_bin_final;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int tile_max_bin_final = warp_max_finals[0];
    for (uint w = 1; w < NUM_WARPS; w++)
        tile_max_bin_final = max(tile_max_bin_final, warp_max_finals[w]);
    int dead_count = max(0, (int)(range.y - 1) - tile_max_bin_final);
    int first_batch = dead_count / RAST_BLOCK_SIZE;

    for (int b = first_batch; b < num_batches; ++b) {
        // resync all threads before writing next batch of shared mem
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // each thread fetch 1 gaussian from back to front
        // 0 index will be furthest back in batch
        // index of gaussian to load
        // batch end is the index of the last gaussian in the batch
        const int batch_end = range.y - 1 - RAST_BLOCK_SIZE * b;
        int batch_size = min(RAST_BLOCK_SIZE, batch_end + 1 - range.x);
        const int idx = batch_end - tr;
        if (idx >= range.x) {
            id_batch[tr] = gaussian_ids_sorted[idx];
            // Sequential reads from packed sorted-order buffers
            xy_opacity_batch[tr] = read_packed_float3(packed_xy_opac, idx);
            conic_batch[tr] = read_packed_float3(packed_conic, idx);
            rgbs_batch[tr] = read_packed_float3(packed_rgb, idx);
        }
        // wait for other threads to collect the gaussians in batch
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // process gaussians in the current batch for this pixel
        // 0 index is the furthest back gaussian in the batch
        for (int t = max(0,batch_end - warp_bin_final); t < batch_size; ++t) {
            // Broadcast batch data from lane 0 → all lanes in SIMD group.
            // All threads read the same index t, so one threadgroup read +
            // simd_broadcast replaces 32 redundant threadgroup reads.
            float3 b_conic, b_xy_opac, b_rgb;
            int32_t b_id;
            if (wr == 0) {
                b_conic = conic_batch[t];
                b_xy_opac = xy_opacity_batch[t];
                b_rgb = rgbs_batch[t];
                b_id = id_batch[t];
            }
            b_conic = simd_broadcast(b_conic, 0);
            b_xy_opac = simd_broadcast(b_xy_opac, 0);
            b_rgb = simd_broadcast(b_rgb, 0);
            b_id = simd_broadcast(b_id, 0);

            int valid = inside;
            if (batch_end - t > bin_final) {
                valid = 0;
            }
            float alpha;
            float opac;
            float2 delta;
            float vis;
            bool clamped = false;  // forward alpha = min(0.999, opac*vis) hit the cap
            if(valid){
                opac = b_xy_opac.z;
                delta = {b_xy_opac.x - px, b_xy_opac.y - py};
                float sigma = fma(0.5f,
                    fma(b_conic.x, delta.x * delta.x, b_conic.z * delta.y * delta.y),
                    b_conic.y * delta.x * delta.y);
                if (sigma < 0.f || sigma >= 5.55f) {
                    valid = 0;
                } else {
                    vis = exp(-sigma);
                    const float raw_alpha = opac * vis;
                    alpha = min(0.999f, raw_alpha);
                    clamped = raw_alpha >= 0.999f;
                    if (alpha < 1.f / 255.f) {
                        valid = 0;
                    }
                }
            }
            // if all threads are inactive in this warp, skip this loop
            if (!warp_reduce_all_or(valid, warp_size)) {
                continue;
            }

            float3 v_rgb_local = {0.f, 0.f, 0.f};
            float3 v_conic_local = {0.f, 0.f, 0.f};
            float2 v_xy_local = {0.f, 0.f};
            float v_opacity_local = 0.f;
            //initialize everything to 0, only set if the lane is valid
            if(valid){
                // compute the current T for this gaussian (forward used this same alpha,
                // including the 0.999 cap, so T and the colour buffer stay consistent)
                float ra = 1.f / (1.f - alpha);
                T *= ra;
                const float fac = alpha * T;
                float v_alpha = 0.f;
                v_rgb_local = fac * v_out;

                // b_rgb has raw SH output; clamp inline: max(raw + 0.5, 0)
                const float3 rgb = max(b_rgb + 0.5f, 0.f);
                // contribution from this pixel + background
                v_alpha += dot(fma(rgb, T, fma(-buffer, ra, -ra * T_final_bg)), v_out);
                // update the running sum
                buffer = fma(rgb, fac, buffer);

                // v_sigma = d(loss)/d(sigma) = -alpha * v_alpha; alpha is constant (0.999) when
                // capped, so the geometry/opacity terms vanish (colour and T terms remain)
                const float v_sigma = clamped ? 0.f : -alpha * v_alpha;
                v_conic_local = (0.5f * v_sigma) * float3(delta.x * delta.x,
                                                           delta.x * delta.y,
                                                           delta.y * delta.y);
                v_xy_local = v_sigma * float2(
                    fma(b_conic.x, delta.x, b_conic.y * delta.y),
                    fma(b_conic.y, delta.x, b_conic.z * delta.y));
                // Fused sigmoid derivative: dL/d(logit) = -v_sigma * (1 - opac)
                v_opacity_local = -v_sigma * (1.f - opac);
            }

            v_rgb_local = warpSum3(v_rgb_local, warp_size, wr);
            v_conic_local = warpSum3(v_conic_local, warp_size, wr);
            v_xy_local = warpSum2(v_xy_local, warp_size, wr);
            v_opacity_local = warpSum(v_opacity_local, warp_size, wr);

            if (wr == 0) {
                // Fused clamp_min backward: zero gradient where raw_color + 0.5 < 0
                if (b_rgb.x + 0.5f >= 0.f) atomic_fetch_add_explicit(v_rgb + 3*b_id + 0, v_rgb_local.x, memory_order_relaxed);
                if (b_rgb.y + 0.5f >= 0.f) atomic_fetch_add_explicit(v_rgb + 3*b_id + 1, v_rgb_local.y, memory_order_relaxed);
                if (b_rgb.z + 0.5f >= 0.f) atomic_fetch_add_explicit(v_rgb + 3*b_id + 2, v_rgb_local.z, memory_order_relaxed);

                atomic_fetch_add_explicit(v_conic + 3*b_id + 0, v_conic_local.x, memory_order_relaxed);
                atomic_fetch_add_explicit(v_conic + 3*b_id + 1, v_conic_local.y, memory_order_relaxed);
                atomic_fetch_add_explicit(v_conic + 3*b_id + 2, v_conic_local.z, memory_order_relaxed);

                atomic_fetch_add_explicit(v_xy + 2*b_id + 0, v_xy_local.x, memory_order_relaxed);
                atomic_fetch_add_explicit(v_xy + 2*b_id + 1, v_xy_local.y, memory_order_relaxed);

                atomic_fetch_add_explicit(v_opacity + b_id, v_opacity_local, memory_order_relaxed);
            }
        }
    }
}

kernel void nd_rasterize_backward_kernel(
    constant uint3& tile_bounds,
    constant uint3& img_size,
    constant uint& channels,
    constant int32_t* gaussians_ids_sorted,
    constant int* tile_bins, // int2
    constant float* xys, // float2
    constant float* conics, // float3
    constant float* rgbs,
    constant float* opacities,
    constant float* background,
    constant float* final_Ts,
    constant int* final_index,
    constant float* v_output,
    device atomic_float* v_xy, // float2
    device atomic_float* v_conic, // float3
    device atomic_float* v_rgb,
    device atomic_float* v_opacity,
    device float* workspace,
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 threadIdx [[thread_position_in_threadgroup]]
) {
    if (channels > MAX_REGISTER_CHANNELS && workspace == nullptr) {
        return;
    }
    // Per-pixel backward pass (no shared-memory batching)
    uint i = blockIdx.y * blockDim.y + threadIdx.y;
    uint j = blockIdx.x * blockDim.x + threadIdx.x;
    // Map pixel coords back to parent 16x16 tile for tile_bins lookup
    int32_t tile_id = ((int)i / BLOCK_Y) * tile_bounds.x + ((int)j / BLOCK_X);
    float px = (float)j;
    float py = (float)i;
    int32_t pix_id = i * img_size.x + j;

    // return if out of bounds
    if (i >= img_size.y || j >= img_size.x) {
        return;
    }

    // which gaussians get gradients for this pixel
    int2 range = read_packed_int2(tile_bins, tile_id);
    // df/d_out for this pixel
    constant float *v_out = &(v_output[channels * pix_id]);
    // this is the T AFTER the last gaussian in this pixel
    float T_final = final_Ts[pix_id];
    float T = T_final;
    // the contribution from gaussians behind the current one
    device float *S = &workspace[channels * pix_id];
    int bin_final = final_index[pix_id];

    // iterate backward to compute the jacobians wrt rgb, opacity, mean2d, and
    // conic recursively compute T_{n-1} from T_n, where T_i = prod(j < i) (1 -
    // alpha_j), and S_{n-1} from S_n, where S_j = sum_{i > j}(rgb_i * alpha_i *
    // T_i) df/dalpha_i = rgb_i * T_i - S_{i+1| / (1 - alpha_i)
    for (int idx = bin_final - 1; idx >= range.x; --idx) {
        const int32_t g = gaussians_ids_sorted[idx];
        const float3 conic = read_packed_float3(conics, g);
        const float2 center = read_packed_float2(xys, g);
        const float2 delta = {center.x - px, center.y - py};
        const float sigma =
            0.5f * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y) +
            conic.y * delta.x * delta.y;
        // Early-out: skip exp() when the result is guaranteed to be discarded.
        // alpha = min(0.99, opacity * exp(-sigma)), discarded when alpha < 1/255.
        // opacity = sigmoid(raw) ∈ [0,1], so alpha ≤ exp(-sigma).
        // exp(-5.55) ≈ 0.00389 < 1/255 ≈ 0.00392, so sigma ≥ 5.55 ⟹ alpha < 1/255.
        if (sigma < 0.f || sigma >= 5.55f) {
            continue;
        }
        const float opac = opacities[g];
        const float vis = exp(-sigma);
        const float alpha = min(0.99f, opac * vis);
        if (alpha < 1.f / 255.f) {
            continue;
        }

        // compute the current T for this gaussian
        const float ra = 1.f / (1.f - alpha);
        T *= ra;
        // rgb = rgbs[g];
        // update v_rgb for this gaussian
        const float fac = alpha * T;
        float v_alpha = 0.f;
        for (int c = 0; c < channels; ++c) {
            // gradient wrt rgb
            atomic_fetch_add_explicit(v_rgb + channels * g + c, fac * v_out[c], memory_order_relaxed);
            // contribution from this pixel
            v_alpha += (rgbs[channels * g + c] * T - S[c] * ra) * v_out[c];
            // contribution from background pixel
            v_alpha += -T_final * ra * background[c] * v_out[c];
            // update the running sum
            S[c] += rgbs[channels * g + c] * fac;
        }
        // update v_opacity for this gaussian
        atomic_fetch_add_explicit(v_opacity + g, vis * v_alpha, memory_order_relaxed);

        // compute vjps for conics and means
        // d_sigma / d_delta = conic * delta
        // d_sigma / d_conic = delta * delta.T
        const float v_sigma = -opac * vis * v_alpha;

        atomic_fetch_add_explicit(v_conic + 3*g + 0, 0.5f * v_sigma * delta.x * delta.x, memory_order_relaxed);
        atomic_fetch_add_explicit(v_conic + 3*g + 1, 0.5f * v_sigma * delta.x * delta.y, memory_order_relaxed);
        atomic_fetch_add_explicit(v_conic + 3*g + 2, 0.5f * v_sigma * delta.y * delta.y, memory_order_relaxed);
        atomic_fetch_add_explicit(
            v_xy + 2*g + 0, v_sigma * (conic.x * delta.x + conic.y * delta.y), memory_order_relaxed
        );
        atomic_fetch_add_explicit(
            v_xy + 2*g + 1, v_sigma * (conic.y * delta.x + conic.z * delta.y), memory_order_relaxed
        );
    }
}

// given v_xy_pix, get v_xyz
inline float3 project_pix_vjp(
    constant float *mat, const float3 p, const uint2 img_size, const float2 v_xy
) {
    // ROW MAJOR mat
    float4 p_hom = transform_4x4(mat, p);
    float rw = 1.f / (p_hom.w + 1e-6f);

    float3 v_ndc = {0.5f * img_size.x * v_xy.x, 0.5f * img_size.y * v_xy.y, 0.0f};
    float4 v_proj = {
        v_ndc.x * rw, v_ndc.y * rw, 0., -(v_ndc.x + v_ndc.y) * rw * rw
    };
    // df / d_world = df / d_cam * d_cam / d_world
    // = v_proj * P[:3, :3]
    return {
        mat[0] * v_proj.x + mat[4] * v_proj.y + mat[8] * v_proj.z,
        mat[1] * v_proj.x + mat[5] * v_proj.y + mat[9] * v_proj.z,
        mat[2] * v_proj.x + mat[6] * v_proj.y + mat[10] * v_proj.z
    };
}

// compute vjp from df/d_conic to df/c_cov2d
inline void cov2d_to_conic_vjp(
    float3 conic, 
    float3 v_conic, 
    device float* v_cov2d // float3
) {
    // conic = inverse cov2d
    // df/d_cov2d = -conic * df/d_conic * conic
    float2x2 X = float2x2(conic.x, conic.y, conic.y, conic.z);
    float2x2 G = float2x2(v_conic.x, v_conic.y, v_conic.y, v_conic.z);
    float2x2 v_Sigma = -1. * X * G * X;
    v_cov2d[0] = v_Sigma[0][0];
    v_cov2d[1] = v_Sigma[1][0] + v_Sigma[0][1];
    v_cov2d[2] = v_Sigma[1][1];
}

// Thread-local overload
inline void cov2d_to_conic_vjp(
    float3 conic,
    float3 v_conic,
    thread float* v_cov2d
) {
    float2x2 X = float2x2(conic.x, conic.y, conic.y, conic.z);
    float2x2 G = float2x2(v_conic.x, v_conic.y, v_conic.y, v_conic.z);
    float2x2 v_Sigma = -1. * X * G * X;
    v_cov2d[0] = v_Sigma[0][0];
    v_cov2d[1] = v_Sigma[1][0] + v_Sigma[0][1];
    v_cov2d[2] = v_Sigma[1][1];
}

// output space: 2D covariance, input space: cov3d
void project_cov3d_ewa_vjp(
    constant float* cov3d,
    constant float* viewmat,
    const float fx,
    const float fy,
    const float tan_fovx,
    const float tan_fovy,
    float3 v_cov2d,
    device float* v_mean3d,
    device float* v_cov3d,
    float3 p_view
) {
    // Apply same fov clipping as forward
    float lim_x = 1.3f * tan_fovx;
    float lim_y = 1.3f * tan_fovy;
    p_view.x = p_view.z * min(lim_x, max(-lim_x, p_view.x / p_view.z));
    p_view.y = p_view.z * min(lim_y, max(-lim_y, p_view.y / p_view.z));

    float rz = 1.f / p_view.z;
    float rz2 = rz * rz;

    float3x3 W = float3x3(
        viewmat[0], viewmat[4], viewmat[8],
        viewmat[1], viewmat[5], viewmat[9],
        viewmat[2], viewmat[6], viewmat[10]
    );

    float3x3 J = float3x3(
        fx * rz,                0.f,                0.f,
        0.f,                    fy * rz,            0.f,
        -fx * p_view.x * rz2,  -fy * p_view.y * rz2, 0.f
    );
    float3x3 V = float3x3(
        cov3d[0], cov3d[1], cov3d[2],
        cov3d[1], cov3d[3], cov3d[4],
        cov3d[2], cov3d[4], cov3d[5]
    );
    float3x3 v_cov = float3x3(
        v_cov2d.x,        0.5f * v_cov2d.y, 0.f,
        0.5f * v_cov2d.y, v_cov2d.z,        0.f,
        0.f,              0.f,              0.f
    );

    float3x3 T = J * W;
    float3x3 Tt = transpose(T);
    float3x3 Vt = transpose(V);
    float3x3 v_V = Tt * v_cov * T;
    float3x3 v_T = v_cov * T * Vt + transpose(v_cov) * T * V;

    v_cov3d[0] = v_V[0][0];
    v_cov3d[1] = v_V[0][1] + v_V[1][0];
    v_cov3d[2] = v_V[0][2] + v_V[2][0];
    v_cov3d[3] = v_V[1][1];
    v_cov3d[4] = v_V[1][2] + v_V[2][1];
    v_cov3d[5] = v_V[2][2];

    float3x3 v_J = v_T * transpose(W);
    float fx_rz2 = fx * rz2;
    float fy_rz2 = fy * rz2;
    float rz3 = rz2 * rz;
    float3 v_t = float3(
        -fx_rz2 * v_J[2][0],
        -fy_rz2 * v_J[2][1],
        -fx_rz2 * v_J[0][0] + 2.f * fx * p_view.x * rz3 * v_J[2][0] -
            fy_rz2 * v_J[1][1] + 2.f * fy * p_view.y * rz3 * v_J[2][1]
    );
    v_mean3d[0] += (float)dot(v_t, W[0]);
    v_mean3d[1] += (float)dot(v_t, W[1]);
    v_mean3d[2] += (float)dot(v_t, W[2]);
}

// Thread-local overload: reads cov3d from registers, writes v_cov3d to registers
void project_cov3d_ewa_vjp(
    thread float* cov3d,
    constant float* viewmat,
    const float fx,
    const float fy,
    const float tan_fovx,
    const float tan_fovy,
    float3 v_cov2d,
    device float* v_mean3d,
    thread float* v_cov3d,
    float3 p_view
) {
    float lim_x = 1.3f * tan_fovx;
    float lim_y = 1.3f * tan_fovy;
    p_view.x = p_view.z * min(lim_x, max(-lim_x, p_view.x / p_view.z));
    p_view.y = p_view.z * min(lim_y, max(-lim_y, p_view.y / p_view.z));

    float rz = 1.f / p_view.z;
    float rz2 = rz * rz;

    float3x3 W = float3x3(
        viewmat[0], viewmat[4], viewmat[8],
        viewmat[1], viewmat[5], viewmat[9],
        viewmat[2], viewmat[6], viewmat[10]
    );

    float3x3 J = float3x3(
        fx * rz,                0.f,                0.f,
        0.f,                    fy * rz,            0.f,
        -fx * p_view.x * rz2,  -fy * p_view.y * rz2, 0.f
    );
    float3x3 V = float3x3(
        cov3d[0], cov3d[1], cov3d[2],
        cov3d[1], cov3d[3], cov3d[4],
        cov3d[2], cov3d[4], cov3d[5]
    );
    float3x3 v_cov = float3x3(
        v_cov2d.x,        0.5f * v_cov2d.y, 0.f,
        0.5f * v_cov2d.y, v_cov2d.z,        0.f,
        0.f,              0.f,              0.f
    );

    float3x3 T = J * W;
    float3x3 Tt = transpose(T);
    float3x3 Vt = transpose(V);
    float3x3 v_V = Tt * v_cov * T;
    float3x3 v_T = v_cov * T * Vt + transpose(v_cov) * T * V;

    v_cov3d[0] = v_V[0][0];
    v_cov3d[1] = v_V[0][1] + v_V[1][0];
    v_cov3d[2] = v_V[0][2] + v_V[2][0];
    v_cov3d[3] = v_V[1][1];
    v_cov3d[4] = v_V[1][2] + v_V[2][1];
    v_cov3d[5] = v_V[2][2];

    float3x3 v_J = v_T * transpose(W);
    float fx_rz2 = fx * rz2;
    float fy_rz2 = fy * rz2;
    float rz3 = rz2 * rz;
    float3 v_t = float3(
        -fx_rz2 * v_J[2][0],
        -fy_rz2 * v_J[2][1],
        -fx_rz2 * v_J[0][0] + 2.f * fx * p_view.x * rz3 * v_J[2][0] -
            fy_rz2 * v_J[1][1] + 2.f * fy * p_view.y * rz3 * v_J[2][1]
    );
    v_mean3d[0] += (float)dot(v_t, W[0]);
    v_mean3d[1] += (float)dot(v_t, W[1]);
    v_mean3d[2] += (float)dot(v_t, W[2]);
}

inline float4 quat_to_rotmat_vjp(const float4 quat, const float3x3 v_R) {
    // Same epsilon floor as quat_to_rotmat: rsqrt(0) = Inf.
    float s = rsqrt(max(
        quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z,
        1e-8f
    ));
    float w = quat.x * s;
    float x = quat.y * s;
    float y = quat.z * s;
    float z = quat.w * s;

    float4 v_quat;
    // v_R is COLUMN MAJOR
    // w element stored in x field
    v_quat.x =
        2.f * (
                  // v_quat.w = 2.f * (
                  x * (v_R[1][2] - v_R[2][1]) + y * (v_R[2][0] - v_R[0][2]) +
                  z * (v_R[0][1] - v_R[1][0])
              );
    // x element in y field
    v_quat.y =
        2.f *
        (
            // v_quat.x = 2.f * (
            -2.f * x * (v_R[1][1] + v_R[2][2]) + y * (v_R[0][1] + v_R[1][0]) +
            z * (v_R[0][2] + v_R[2][0]) + w * (v_R[1][2] - v_R[2][1])
        );
    // y element in z field
    v_quat.z =
        2.f *
        (
            // v_quat.y = 2.f * (
            x * (v_R[0][1] + v_R[1][0]) - 2.f * y * (v_R[0][0] + v_R[2][2]) +
            z * (v_R[1][2] + v_R[2][1]) + w * (v_R[2][0] - v_R[0][2])
        );
    // z element in w field
    v_quat.w =
        2.f *
        (
            // v_quat.z = 2.f * (
            x * (v_R[0][2] + v_R[2][0]) + y * (v_R[1][2] + v_R[2][1]) -
            2.f * z * (v_R[0][0] + v_R[1][1]) + w * (v_R[0][1] - v_R[1][0])
        );
    return v_quat;
}

// given cotangent v in output space (e.g. d_L/d_cov3d) in R(6)
// compute vJp for scale and rotation
void scale_rot_to_cov3d_vjp(
    const float3 scale,
    const float glob_scale,
    const float4 quat,
    const device float* v_cov3d,
    device float* v_scale, // float3
    device float* v_quat // float4
) {
    // cov3d is upper triangular elements of matrix
    // off-diagonal elements count grads from both ij and ji elements,
    // must halve when expanding back into symmetric matrix
    float3x3 v_V = float3x3(
        v_cov3d[0],
        0.5 * v_cov3d[1],
        0.5 * v_cov3d[2],
        0.5 * v_cov3d[1],
        v_cov3d[3],
        0.5 * v_cov3d[4],
        0.5 * v_cov3d[2],
        0.5 * v_cov3d[4],
        v_cov3d[5]
    );
    float3x3 R = quat_to_rotmat(quat);
    float3x3 S = scale_to_mat(scale, glob_scale);
    float3x3 M = R * S;
    // https://math.stackexchange.com/a/3850121
    // for D = W * X, G = df/dD
    // df/dW = G * XT, df/dX = WT * G
    float3x3 v_M = 2.f * v_V * M;
    v_scale[0] = (float)dot(R[0], v_M[0]);
    v_scale[1] = (float)dot(R[1], v_M[1]);
    v_scale[2] = (float)dot(R[2], v_M[2]);

    float3x3 v_R = v_M * S;
    float4 out_v_quat = quat_to_rotmat_vjp(quat, v_R);
    v_quat[0] = out_v_quat.x;
    v_quat[1] = out_v_quat.y;
    v_quat[2] = out_v_quat.z;
    v_quat[3] = out_v_quat.w;
}

// Thread-local overload: reads v_cov3d from registers
void scale_rot_to_cov3d_vjp(
    const float3 scale,
    const float glob_scale,
    const float4 quat,
    const thread float* v_cov3d,
    device float* v_scale,
    device float* v_quat
) {
    float3x3 v_V = float3x3(
        v_cov3d[0],
        0.5 * v_cov3d[1],
        0.5 * v_cov3d[2],
        0.5 * v_cov3d[1],
        v_cov3d[3],
        0.5 * v_cov3d[4],
        0.5 * v_cov3d[2],
        0.5 * v_cov3d[4],
        v_cov3d[5]
    );
    float3x3 R = quat_to_rotmat(quat);
    float3x3 S = scale_to_mat(scale, glob_scale);
    float3x3 M = R * S;
    float3x3 v_M = 2.f * v_V * M;
    v_scale[0] = (float)dot(R[0], v_M[0]);
    v_scale[1] = (float)dot(R[1], v_M[1]);
    v_scale[2] = (float)dot(R[2], v_M[2]);

    float3x3 v_R = v_M * S;
    float4 out_v_quat = quat_to_rotmat_vjp(quat, v_R);
    v_quat[0] = out_v_quat.x;
    v_quat[1] = out_v_quat.y;
    v_quat[2] = out_v_quat.z;
    v_quat[3] = out_v_quat.w;
}

kernel void project_gaussians_backward_kernel(
    constant int& num_points,
    constant float* means3d, // float3
    constant float* scales, // float3
    constant float& glob_scale,
    constant float* quats, // float4
    constant float* viewmat,
    constant float* projmat,
    constant float4& intrins,
    constant uint2& img_size,
    constant float* cov3d,
    constant int* radii,
    constant float* conics, // float3
    constant float* v_xy, // float2
    constant float* v_depth,
    constant float* v_conic, // float3
    device float* v_cov2d, // float3
    device float* v_cov3d,
    device float* v_mean3d, // float3
    device float* v_scale, // float3
    device float* v_quat, // float4
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= num_points || radii[idx] <= 0) {
        return;
    }
    float3 p_world = read_packed_float3(means3d, idx);
    float fx = intrins.x;
    float fy = intrins.y;
    // get v_mean3d from v_xy
    write_packed_float3(
        v_mean3d, idx, 
        project_pix_vjp(projmat, p_world, img_size, read_packed_float2(v_xy, idx))
    );

    // get z gradient contribution to mean3d gradient
    // z = viemwat[8] * mean3d.x + viewmat[9] * mean3d.y + viewmat[10] *
    // mean3d.z + viewmat[11]
    float v_z = v_depth[idx];
    write_packed_float3(
        v_mean3d, idx, 
        read_packed_float3(v_mean3d, idx) + float3(viewmat[8], viewmat[9], viewmat[10]) * v_z
    );

    // get v_cov2d
    cov2d_to_conic_vjp(
        read_packed_float3(conics, idx), 
        read_packed_float3(v_conic, idx), 
        &(v_cov2d[3*idx])
    );
    // get v_cov3d (and v_mean3d contribution)
    float tan_fovx = 0.5f * (float)img_size.x / fx;
    float tan_fovy = 0.5f * (float)img_size.y / fy;
    float3 p_view = transform_4x3(viewmat, p_world);
    project_cov3d_ewa_vjp(
        &(cov3d[6 * idx]),
        viewmat,
        fx,
        fy,
        tan_fovx,
        tan_fovy,
        read_packed_float3(v_cov2d, idx),
        &(v_mean3d[3*idx]),
        &(v_cov3d[6 * idx]),
        p_view
    );
    // get v_scale and v_quat
    // scales are in log-space; exp() here and apply chain rule for dL/d(log_scale)
    float3 exp_scale = exp_scale_clamped(read_packed_float3(scales, idx));
    scale_rot_to_cov3d_vjp(
        exp_scale,
        glob_scale,
        read_packed_float4(quats, idx),
        &(v_cov3d[6 * idx]),
        &(v_scale[3*idx]),
        &(v_quat[4*idx])
    );
    // chain rule: dL/d(log_s) = dL/d(exp_s) * exp(log_s)
    v_scale[3*idx + 0] *= exp_scale.x;
    v_scale[3*idx + 1] *= exp_scale.y;
    v_scale[3*idx + 2] *= exp_scale.z;
}

kernel void compute_cov2d_bounds_kernel(
    constant uint& num_pts, 
    constant float* covs2d, 
    device float* conics, 
    device float* radii,
    uint row [[thread_index_in_threadgroup]]
) {
    if (row >= num_pts) {
        return;
    }
    int index = row * 3;
    float3 conic;
    float radius;
    float3 cov2d{
        (float)covs2d[index], (float)covs2d[index + 1], (float)covs2d[index + 2]
    };
    compute_cov2d_bounds(cov2d, conic, radius);
    conics[index] = conic.x;
    conics[index + 1] = conic.y;
    conics[index + 2] = conic.z;
    radii[row] = radius;
}

// Fused Adam optimizer kernel: single-pass update for params, exp_avg, exp_avg_sq.
// Precomputed on CPU: step_size = lr / (1 - beta1^t), bc2_sqrt = sqrt(1 - beta2^t)

kernel void fused_adam_kernel(
    device float * params [[buffer(0)]],
    device const float * grads [[buffer(1)]],
    device float * exp_avg [[buffer(2)]],
    device float * exp_avg_sq [[buffer(3)]],
    constant float & step_size [[buffer(4)]],
    constant float & beta1 [[buffer(5)]],
    constant float & beta2 [[buffer(6)]],
    constant float & bc2_sqrt [[buffer(7)]],
    constant float & eps [[buffer(8)]],
    constant uint & n [[buffer(9)]],
    device atomic_uint * nan_counts [[buffer(10)]],  // per-param-group counters
    constant uint & group_idx [[buffer(11)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= n) return;

    float g = grads[tid];
    // Adam boundary gate: a nonfinite gradient must never reach the parameter
    // or the moment accumulators — one poisoned element becomes a permanently
    // NaN parameter and seeds the whole-Gaussian epidemic. Skip the update,
    // count it per group so the CPU log can localize the producing kernel.
    if (!finite_bits(g)) {
        atomic_fetch_add_explicit(nan_counts + group_idx, 1u, memory_order_relaxed);
        return;
    }
    float m = fma(beta1, exp_avg[tid], (1.0f - beta1) * g);
    float v = fma(beta2, exp_avg_sq[tid], (1.0f - beta2) * g * g);

    params[tid] -= step_size * m / (sqrt(v) / bc2_sqrt + eps);

    exp_avg[tid] = m;
    exp_avg_sq[tid] = v;
}

// ===== Fused Projection + SH Kernels =====
// Combines project_gaussians_forward_kernel + compute_sh_forward_kernel into one dispatch.
// Saves 1 kernel dispatch + 1 read of means3d per direction. Skips SH for culled gaussians.

kernel void project_and_sh_forward_kernel(
    // Projection args
    constant int& num_points,
    constant float* means3d,
    constant float* scales,
    constant float& glob_scale,
    constant float* quats,
    constant float* viewmat,
    constant float* projmat,
    constant float4& intrins,
    constant uint2& img_size,
    constant uint3& tile_bounds,
    constant float& clip_thresh,
    device float* xys,
    device float* depths,
    device int* radii,
    device float* conics,
    device int32_t* num_tiles_hit,
    // SH args
    constant uint& degree,
    constant uint& degrees_to_use,
    constant float3& cam_pos,
    constant float* features_dc,
    constant float* features_rest,
    device float* colors,
    device float* aabb, // float2: per-axis pixel extents
    device atomic_uint* nan_counts, // zombie-gate telemetry: 7=total, 8=center, 9=depth, 10=aabb, 11=conic, 12=rgb
    uint3 gp [[thread_position_in_grid]]
) {
    uint idx = gp.x;
    if (idx >= (uint)num_points) {
        return;
    }
    radii[idx] = 0;
    num_tiles_hit[idx] = 0;

    float3 p_world = read_packed_float3(means3d, idx);
    float3 p_view;
    if (clip_near_plane(p_world, viewmat, p_view, clip_thresh)) {
        return;
    }

    float3 scale = exp_scale_clamped(read_packed_float3(scales, idx));
    float4 quat = read_packed_float4(quats, idx);
    // Compute cov3d in thread-local registers (no device memory round-trip)
    float local_cov3d[6];
    scale_rot_to_cov3d(scale, glob_scale, quat, local_cov3d);

    float fx = intrins.x;
    float fy = intrins.y;
    float cx = intrins.z;
    float cy = intrins.w;
    float tan_fovx = 0.5f * img_size.x / fx;
    float tan_fovy = 0.5f * img_size.y / fy;
    float3 cov2d = project_cov3d_ewa(
        local_cov3d, viewmat, fx, fy, tan_fovx, tan_fovy, p_view
    );

    float3 conic;
    float radius;
    bool ok = compute_cov2d_bounds(cov2d, conic, radius);
    if (!ok) {
        return;
    }
    write_packed_float3(conics, idx, conic);

    float2 center = project_pix(projmat, p_world, img_size, {cx, cy});

    float aabb_x = ceil(3.0f * sqrt(cov2d.x));
    float aabb_y = ceil(3.0f * sqrt(cov2d.z));
    uint2 tile_min, tile_max;
    get_tile_bbox(center, float2(aabb_x, aabb_y), (int3)tile_bounds, tile_min, tile_max);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);

    if (tile_area <= 0) {
        return;
    }

    num_tiles_hit[idx] = tile_area;
    depths[idx] = p_view.z;
    radii[idx] = (int)radius;
    write_packed_float2(xys, idx, center);
    aabb[idx * 2] = aabb_x;
    aabb[idx * 2 + 1] = aabb_y;

    // SH: compute colors for non-culled gaussians (reuse p_world from registers)
    float3 viewdir = normalize(p_world - cam_pos);
    const uint num_channels = 3;
    uint num_bases = num_sh_bases(degree);
    uint dc_idx = num_channels * idx;
    uint rest_idx = (num_bases - 1) * num_channels * idx;
    uint idx_col = num_channels * idx;
    sh_coeffs_to_color(degrees_to_use, viewdir, &(features_dc[dc_idx]), &(features_rest[rest_idx]), &(colors[idx_col]));

    // Zombie gate: parameters can be nonfinite for up to 99 steps between CPU
    // culls, and one NaN attribute entering a tile poisons the gradients of
    // every gaussian sharing a pixel (the whole-class NaN death signature).
    // If any projection output is nonfinite, cull the gaussian for this step
    // (radii=0 excludes it from count/scatter/rasterize).
    float3 out_rgb = read_packed_float3(colors, idx);
    bool ok_center = finite_bits(center.x) && finite_bits(center.y);
    bool ok_depth  = finite_bits(p_view.z);
    bool ok_aabb   = finite_bits(aabb_x) && finite_bits(aabb_y);
    bool ok_conic  = finite_bits3(conic);
    bool ok_rgb    = finite_bits3(out_rgb);
    if (!(ok_center && ok_depth && ok_aabb && ok_conic && ok_rgb)) {
        radii[idx] = 0;
        num_tiles_hit[idx] = 0;
        atomic_fetch_add_explicit(nan_counts + 7, 1u, memory_order_relaxed);
        if (!ok_center) atomic_fetch_add_explicit(nan_counts + 8,  1u, memory_order_relaxed);
        if (!ok_depth)  atomic_fetch_add_explicit(nan_counts + 9,  1u, memory_order_relaxed);
        if (!ok_aabb)   atomic_fetch_add_explicit(nan_counts + 10, 1u, memory_order_relaxed);
        if (!ok_conic)  atomic_fetch_add_explicit(nan_counts + 11, 1u, memory_order_relaxed);
        if (!ok_rgb)    atomic_fetch_add_explicit(nan_counts + 12, 1u, memory_order_relaxed);
    }
}

// Adam update helper — applies one Adam step to a single element.
// Computes in registers, writes param/exp_avg/exp_avg_sq back to device memory.
inline void adam_update_element(
    device float& param, device float& ea, device float& eas,
    float grad, float step_size, float beta1, float beta2, float bc2_sqrt, float eps
) {
    float m = fma(beta1, ea, (1.0f - beta1) * grad);
    float v = fma(beta2, eas, (1.0f - beta2) * grad * grad);
    param -= step_size * m / (sqrt(v) / bc2_sqrt + eps);
    ea = m;
    eas = v;
}

// Packed Adam hyperparameters for SH groups (passed via setBytes)
struct SHAdamParams {
    float dc_step_size;
    float dc_bc2_sqrt;
    float rest_step_size;
    float rest_bc2_sqrt;
    float beta1;
    float beta2;
    float eps;
};

kernel void project_and_sh_backward_kernel(
    // Projection backward args
    constant int& num_points,
    constant float* means3d,
    constant float* scales,
    constant float& glob_scale,
    constant float* quats,
    constant float* viewmat,
    constant float* projmat,
    constant float4& intrins,
    constant uint2& img_size,
    constant int* radii,
    constant float* conics,
    constant float* v_xy,
    constant float* v_depth,
    constant float* v_conic,
    device float* v_mean3d,
    device float* v_scale,
    device float* v_quat,
    // SH backward + fused Adam args
    constant uint& degree,
    constant uint& degrees_to_use,
    constant float3& cam_pos,
    constant float* v_colors,
    device float* features_dc,         // params (read-write for Adam)
    device float* features_rest,       // params (read-write for Adam)
    device float* dc_exp_avg,          // Adam state
    device float* dc_exp_avg_sq,
    device float* rest_exp_avg,
    device float* rest_exp_avg_sq,
    constant SHAdamParams& adam_hp,
    device atomic_uint* nan_counts,    // slot 3: nonfinite v_colors (SH grads skipped)
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= (uint)num_points || radii[idx] <= 0) {
        return;
    }
    float3 p_world = read_packed_float3(means3d, idx);
    float fx = intrins.x;
    float fy = intrins.y;

    // Projection backward: v_mean3d from v_xy
    write_packed_float3(
        v_mean3d, idx,
        project_pix_vjp(projmat, p_world, img_size, read_packed_float2(v_xy, idx))
    );

    // z gradient contribution to mean3d
    float v_z = v_depth[idx];
    write_packed_float3(
        v_mean3d, idx,
        read_packed_float3(v_mean3d, idx) + float3(viewmat[8], viewmat[9], viewmat[10]) * v_z
    );

    // v_cov2d from v_conic (thread-local, no device memory round-trip)
    float local_v_cov2d[3];
    cov2d_to_conic_vjp(
        read_packed_float3(conics, idx),
        read_packed_float3(v_conic, idx),
        local_v_cov2d
    );

    // Recompute cov3d from scales+quats (avoids saving/reading 3.6MB tensor)
    float3 exp_scale = exp_scale_clamped(read_packed_float3(scales, idx));
    float4 quat = read_packed_float4(quats, idx);
    float local_cov3d[6];
    scale_rot_to_cov3d(exp_scale, glob_scale, quat, local_cov3d);

    // v_cov3d (thread-local) and v_mean3d contribution
    float tan_fovx = 0.5f * (float)img_size.x / fx;
    float tan_fovy = 0.5f * (float)img_size.y / fy;
    float3 p_view = transform_4x3(viewmat, p_world);
    float local_v_cov3d[6];
    project_cov3d_ewa_vjp(
        local_cov3d,
        viewmat,
        fx,
        fy,
        tan_fovx,
        tan_fovy,
        float3(local_v_cov2d[0], local_v_cov2d[1], local_v_cov2d[2]),
        &(v_mean3d[3*idx]),
        local_v_cov3d,
        p_view
    );

    // v_scale and v_quat (reads v_cov3d from thread-local)
    scale_rot_to_cov3d_vjp(
        exp_scale,
        glob_scale,
        quat,
        local_v_cov3d,
        &(v_scale[3*idx]),
        &(v_quat[4*idx])
    );
    // Chain rule: dL/d(log_s) = dL/d(exp_s) * exp(log_s)
    v_scale[3*idx + 0] *= exp_scale.x;
    v_scale[3*idx + 1] *= exp_scale.y;
    v_scale[3*idx + 2] *= exp_scale.z;

    // ---- Fused SH backward + Adam ----
    // Compute SH gradients in registers and apply Adam inline.
    // Eliminates v_features_dc/v_features_rest write+read round-trip (~600 MB/iter at 1.6M gaussians).
    float3 viewdir = normalize(p_world - cam_pos);
    const uint num_channels = 3;
    uint num_bases = num_sh_bases(degree);
    uint dc_idx = num_channels * idx;
    uint rest_idx = (num_bases - 1) * num_channels * idx;
    uint idx_col = num_channels * idx;

    float vc[3] = { v_colors[idx_col], v_colors[idx_col + 1], v_colors[idx_col + 2] };

    // Adam boundary gate for the inline SH updates: every SH grad below is a
    // multiple of vc, so one nonfinite component would poison features_dc AND
    // features_rest for this gaussian. Skip all SH updates this step, count it.
    if (!(finite_bits(vc[0]) && finite_bits(vc[1]) && finite_bits(vc[2]))) {
        atomic_fetch_add_explicit(nan_counts + 3, 1u, memory_order_relaxed);
        return;
    }

    // View-direction term of d(colour)/d(position). Uses the rest coefficients BEFORE the
    // Adam updates below touch them; adds into v_mean3d written above.
    if (degrees_to_use >= 1) {
        uint nb = degrees_to_use >= 3 ? 15u : (degrees_to_use == 2 ? 8u : 3u);
        nb = min(nb, num_bases - 1u);
        float wb[15];
        for (uint b = 0; b < nb; ++b) {
            uint i = rest_idx + b * 3;
            wb[b] = vc[0] * features_rest[i] + vc[1] * features_rest[i + 1] + vc[2] * features_rest[i + 2];
        }
        float3 vsh = sh_view_dir_vjp_pos(nb, p_world - cam_pos, wb);
        if (finite_bits3(vsh)) {
            write_packed_float3(v_mean3d, idx, read_packed_float3(v_mean3d, idx) + vsh);
        }
    }

    // DC: grad = SH_C0 * v_colors[c]
    for (int c = 0; c < 3; c++) {
        float g = SH_C0 * vc[c];
        adam_update_element(features_dc[dc_idx + c], dc_exp_avg[dc_idx + c], dc_exp_avg_sq[dc_idx + c],
                           g, adam_hp.dc_step_size, adam_hp.beta1, adam_hp.beta2, adam_hp.dc_bc2_sqrt, adam_hp.eps);
    }

    if (degrees_to_use < 1) return;

    float x = viewdir.x, y = viewdir.y, z = viewdir.z;
    float xx = x*x, xy = x*y, xz = x*z, yy = y*y, yz = y*z, zz = z*z;

    // SH degree 1 (3 bases)
    float sh1[3] = { -SH_C1 * y, SH_C1 * z, -SH_C1 * x };
    for (int b = 0; b < 3; b++) {
        for (int c = 0; c < 3; c++) {
            uint i = rest_idx + b * 3 + c;
            float g = sh1[b] * vc[c];
            adam_update_element(features_rest[i], rest_exp_avg[i], rest_exp_avg_sq[i],
                               g, adam_hp.rest_step_size, adam_hp.beta1, adam_hp.beta2, adam_hp.rest_bc2_sqrt, adam_hp.eps);
        }
    }

    if (degrees_to_use < 2) return;

    // SH degree 2 (5 bases)
    float sh2[5] = {
        SH_C2[0] * xy,
        SH_C2[1] * yz,
        SH_C2[2] * (2.f * zz - xx - yy),
        SH_C2[3] * xz,
        SH_C2[4] * (xx - yy)
    };
    for (int b = 0; b < 5; b++) {
        for (int c = 0; c < 3; c++) {
            uint i = rest_idx + (3 + b) * 3 + c;
            float g = sh2[b] * vc[c];
            adam_update_element(features_rest[i], rest_exp_avg[i], rest_exp_avg_sq[i],
                               g, adam_hp.rest_step_size, adam_hp.beta1, adam_hp.beta2, adam_hp.rest_bc2_sqrt, adam_hp.eps);
        }
    }

    if (degrees_to_use < 3) return;

    // SH degree 3 (7 bases)
    float sh3[7] = {
        SH_C3[0] * y * (3.f * xx - yy),
        SH_C3[1] * xy * z,
        SH_C3[2] * y * (4.f * zz - xx - yy),
        SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy),
        SH_C3[4] * x * (4.f * zz - xx - yy),
        SH_C3[5] * z * (xx - yy),
        SH_C3[6] * x * (xx - 3.f * yy)
    };
    for (int b = 0; b < 7; b++) {
        for (int c = 0; c < 3; c++) {
            uint i = rest_idx + (8 + b) * 3 + c;
            float g = sh3[b] * vc[c];
            adam_update_element(features_rest[i], rest_exp_avg[i], rest_exp_avg_sq[i],
                               g, adam_hp.rest_step_size, adam_hp.beta1, adam_hp.beta2, adam_hp.rest_bc2_sqrt, adam_hp.eps);
        }
    }
}

// ===== Pack Sorted Gaussians Kernel =====

kernel void pack_sorted_gaussians_kernel(
    constant int32_t* gaussian_ids_sorted [[buffer(0)]],
    constant float* xys              [[buffer(1)]],
    constant float* conics           [[buffer(2)]],
    constant float* colors           [[buffer(3)]],
    constant float* opacities        [[buffer(4)]],
    device float* packed_xy_opac     [[buffer(5)]],
    device float* packed_conic       [[buffer(6)]],
    device float* packed_rgb         [[buffer(7)]],
    constant uint& N                 [[buffer(8)]],
    constant int32_t* cum_tiles_hit  [[buffer(9)]],
    constant uint& num_points        [[buffer(10)]],
    uint idx [[thread_position_in_grid]]
) {
    uint actual_N = min(N, (uint)cum_tiles_hit[num_points - 1]);
    if (idx >= actual_N) return;
    int32_t g_id = gaussian_ids_sorted[idx];
    float2 xy = read_packed_float2(xys, g_id);
    float opac = 1.f / (1.f + exp(-opacities[g_id]));
    float3 conic = read_packed_float3(conics, g_id);
    float3 rgb = read_packed_float3(colors, g_id);
    write_packed_float3(packed_xy_opac, idx, {xy.x, xy.y, opac});
    write_packed_float3(packed_conic, idx, conic);
    write_packed_float3(packed_rgb, idx, rgb);
}

// ===== Radix Sort Kernels =====
// 8-bit LSB radix sort for int64 keys + int32 values.
// 3 kernels per pass: histogram, scan, scatter.
// TG_SIZE = 256 = RS_RADIX (one element per thread, one histogram bin per thread).

#define RS_RADIX 256
#define RS_TG_SIZE 256

kernel void radix_sort_histogram_kernel(
    constant uint& capacity        [[buffer(0)]],
    device const int64_t* keys_in  [[buffer(1)]],
    device uint* counts            [[buffer(2)]],
    constant uint& shift           [[buffer(3)]],
    device const int32_t* cum_tiles_hit [[buffer(4)]],
    constant uint& num_points      [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]]
) {
    // Read actual element count from GPU-resident prefix sum
    uint N = min(capacity, (uint)cum_tiles_hit[num_points - 1]);

    // Early exit for threadgroups entirely beyond N — write zero and return
    if (bid * RS_TG_SIZE >= N) {
        counts[bid * RS_RADIX + tid] = 0;
        return;
    }

    threadgroup atomic_uint local_hist[RS_RADIX];

    // Each thread zeros one histogram bin
    atomic_store_explicit(&local_hist[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Count digit for this thread's element
    uint global_idx = bid * RS_TG_SIZE + tid;
    if (global_idx < N) {
        uint digit = extract_bits((uint64_t)keys_in[global_idx], shift, 8);
        atomic_fetch_add_explicit(&local_hist[digit], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write histogram to global memory (row-major: counts[block_id * 256 + digit])
    counts[bid * RS_RADIX + tid] = atomic_load_explicit(&local_hist[tid], memory_order_relaxed);
}

kernel void radix_sort_scan_kernel(
    device uint* counts                     [[buffer(0)]],
    constant uint& num_blocks               [[buffer(1)]],
    device const int32_t* cum_tiles_hit     [[buffer(2)]],
    constant uint& capacity                 [[buffer(3)]],
    constant uint& num_points               [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    // Read actual element count and compute actual block count
    uint actual_N = min(capacity, (uint)cum_tiles_hit[num_points - 1]);
    uint actual_num_blocks = (actual_N + RS_TG_SIZE - 1) / RS_TG_SIZE;

    // Each thread handles one digit value (tid = digit d)
    uint d = tid;

    // Phase 1: Exclusive prefix sum across actual blocks only
    uint running = 0;
    for (uint b = 0; b < actual_num_blocks; b++) {
        uint idx = b * RS_RADIX + d;
        uint count = counts[idx];
        counts[idx] = running;
        running += count;
    }

    // Phase 2: Cross-digit prefix sum to get global offsets
    threadgroup uint digit_totals[RS_RADIX];
    digit_totals[d] = running;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 does sequential exclusive prefix sum of 256 digit totals
    if (d == 0) {
        uint accum = 0;
        for (uint i = 0; i < RS_RADIX; i++) {
            uint t = digit_totals[i];
            digit_totals[i] = accum;
            accum += t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Add global digit offset to actual blocks only
    uint global_offset = digit_totals[d];
    for (uint b = 0; b < actual_num_blocks; b++) {
        counts[b * RS_RADIX + d] += global_offset;
    }
}

kernel void radix_sort_scatter_kernel(
    constant uint& capacity            [[buffer(0)]],
    device const int64_t* keys_in      [[buffer(1)]],
    device const int32_t* vals_in      [[buffer(2)]],
    device int64_t* keys_out           [[buffer(3)]],
    device int32_t* vals_out           [[buffer(4)]],
    device const uint* counts          [[buffer(5)]],
    constant uint& shift               [[buffer(6)]],
    device const int32_t* cum_tiles_hit [[buffer(7)]],
    constant uint& num_points          [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]]
) {
    // Read actual element count from GPU-resident prefix sum
    uint N = min(capacity, (uint)cum_tiles_hit[num_points - 1]);

    // Early exit for threadgroups entirely beyond N
    if (bid * RS_TG_SIZE >= N) return;

    threadgroup uchar shared_digits[RS_TG_SIZE];

    uint global_idx = bid * RS_TG_SIZE + tid;

    // Load element
    int64_t my_key = 0;
    int32_t my_val = 0;
    uint my_digit = 0;
    bool valid = (global_idx < N);

    if (valid) {
        my_key = keys_in[global_idx];
        my_val = vals_in[global_idx];
        my_digit = extract_bits((uint64_t)my_key, shift, 8);
    }

    // Store digits for cross-simdgroup rank computation
    shared_digits[tid] = (uchar)my_digit;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hybrid rank: SIMD broadcast for intra-simdgroup, shared memory for cross-simdgroup.
    // Intra-simdgroup: all 32 lanes call simd_broadcast uniformly, each accumulates
    // only matches from lanes with lower index.
    uint sg_rank = 0;
    for (ushort l = 0; l < 32; l++) {
        uint other = simd_broadcast(my_digit, l);
        if (l < sg_lane && other == my_digit) sg_rank++;
    }

    // Cross-simdgroup: vectorized scan of preceding simdgroups via shared memory
    uint cross_rank = 0;
    uint preceding_end = sg_id * 32;
    uint full_words = preceding_end / 4;
    threadgroup uint* digits_u32 = (threadgroup uint*)shared_digits;
    for (uint i = 0; i < full_words; i++) {
        uint four = digits_u32[i];
        if (((four >>  0) & 0xFF) == my_digit) cross_rank++;
        if (((four >>  8) & 0xFF) == my_digit) cross_rank++;
        if (((four >> 16) & 0xFF) == my_digit) cross_rank++;
        if (((four >> 24) & 0xFF) == my_digit) cross_rank++;
    }
    uint rank = cross_rank + sg_rank;

    // Write to global output at computed position
    if (valid) {
        uint global_pos = counts[bid * RS_RADIX + my_digit] + rank;
        keys_out[global_pos] = my_key;
        vals_out[global_pos] = my_val;
    }
}

// ===== Hybrid Per-Tile Bitonic Sort Kernels =====
// Replaces the 16-dispatch global radix sort with a 4-dispatch group-then-sort pipeline.
// Architecture: count → prefix_sum → scatter → hybrid_sort_pack
// MSPLAT_SORT_KERNELS_VERSION = "hybrid-v2-2026-06"
constant constexpr int MSPLAT_SORT_KERNELS_VERSION = 0x20260600;

#define BITONIC_TG_CAP 2048u
#define HYBRID_SORT_TG_THREADS 1024u
constant constexpr uint64_t SORT_KEY_SENTINEL = 0xFFFFFFFFFFFFFFFFULL;

// --- Helper functions ---

inline uint next_pow2(uint x) {
    if (x <= 1u) return 1u;  // explicit: avoids clz(0) which is undefined
    return 1u << (32u - clz(x - 1u));
}

inline uint pad_count(uint c) {
    if (c == 0u) return 0u;  // empty tiles stay empty — no padding, no slot
    return next_pow2(max(c, 32u));
}

inline uint64_t make_sort_key(float depth, uint gaussian_id) {
    // Reinterpreting a positive IEEE float as uint preserves ordering.
    // (smaller float → smaller uint for non-negative values)
    uint depth_u = as_type<uint>(depth);
    return (uint64_t(depth_u) << 32) | uint64_t(gaussian_id);
}

// Shared filter: must be identical in count and scatter kernels to avoid
// count mismatches. Uses aabb extents (matching project_and_sh_forward_kernel).
inline bool gaussian_is_active(
    uint gid,
    constant int* radii,
    constant float* depths
) {
    if (radii[gid] <= 0) return false;
    float d = depths[gid];
    if (!finite_bits(d) || d <= 0.0f) return false;
    return true;
}

// Hillis-Steele exclusive scan over threadgroup memory.
// Operates on exactly HYBRID_SORT_TG_THREADS (1024) elements.
inline void exclusive_scan_hillis_steele(
    threadgroup uint* data,
    uint tid
) {
    // Convert inclusive → exclusive at the end.
    // First, compute inclusive scan (Hillis-Steele up-sweep).
    for (uint offset = 1; offset < HYBRID_SORT_TG_THREADS; offset <<= 1) {
        uint val = 0;
        if (tid >= offset) {
            val = data[tid - offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= offset) {
            data[tid] += val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Convert inclusive to exclusive: shift right by 1, slot 0 = 0.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prev = (tid == 0) ? 0u : data[tid - 1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    data[tid] = prev;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Bitonic sort in threadgroup memory. n must be a power of 2.
inline void bitonic_sort_tg(threadgroup uint64_t* a, uint n, uint tid) {
    for (uint k = 2; k <= n; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint idx = tid; idx < n; idx += HYBRID_SORT_TG_THREADS) {
                uint ixj = idx ^ j;
                if (ixj > idx) {
                    bool ascending = ((idx & k) == 0);
                    uint64_t va = a[idx], vb = a[ixj];
                    if ((va > vb) == ascending) { a[idx] = vb; a[ixj] = va; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Bitonic sort in device memory. n must be a power of 2.
inline void bitonic_sort_device(device uint64_t* a, uint n, uint tid) {
    for (uint k = 2; k <= n; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint idx = tid; idx < n; idx += HYBRID_SORT_TG_THREADS) {
                uint ixj = idx ^ j;
                if (ixj > idx) {
                    bool ascending = ((idx & k) == 0);
                    uint64_t va = a[idx], vb = a[ixj];
                    if ((va > vb) == ascending) { a[idx] = vb; a[ixj] = va; }
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
}

// --- Kernel 1: count_intersections_kernel ---
// One thread per Gaussian. Atomically counts per-tile intersections.

kernel void count_intersections_kernel(
    constant float*       xys            [[buffer(0)]],    // float2, packed
    constant int*         radii          [[buffer(1)]],
    constant float*       depths         [[buffer(2)]],
    constant uint3&       tile_bounds    [[buffer(3)]],
    device   atomic_uint* tile_counts    [[buffer(4)]],
    constant uint&        num_points     [[buffer(5)]],
    constant float*       aabb           [[buffer(6)]],    // float2: per-axis pixel extents
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_points) return;
    if (!gaussian_is_active(gid, radii, depths)) return;

    float2 center = read_packed_float2(xys, gid);
    uint2 tile_min, tile_max;
    get_tile_bbox(center, read_packed_float2(aabb, gid), (int3)tile_bounds, tile_min, tile_max);

    for (uint y = tile_min.y; y < tile_max.y; ++y) {
        for (uint x = tile_min.x; x < tile_max.x; ++x) {
            uint tile_id = y * tile_bounds.x + x;
            atomic_fetch_add_explicit(&tile_counts[tile_id], 1u, memory_order_relaxed);
        }
    }
}

// --- Kernel 2: prefix_sum_tiles_kernel ---
// Single threadgroup, 1024 threads. Cooperative strided scan over tile_counts.
// Handles up to 1024 * MAX_STRIDE tiles (practically unlimited).

// max_total_threads_per_threadgroup guarantees this kernel can launch all
// HYBRID_SORT_TG_THREADS threads on every GPU family: the scan is hardwired
// to 1024 lanes, and a per-device PSO limit below that (register pressure on
// older families) would silently corrupt every sort offset downstream.
[[max_total_threads_per_threadgroup(1024)]]
kernel void prefix_sum_tiles_kernel(
    constant uint*   tile_counts_in     [[buffer(0)]],   // size num_tiles
    device   uint*   exact_offsets      [[buffer(1)]],   // size num_tiles
    device   uint*   sort_offsets       [[buffer(2)]],   // size num_tiles + 1
    device   int*    tile_bins          [[buffer(3)]],   // int2, size num_tiles
    constant uint&   num_tiles          [[buffer(4)]],
    constant uint&   capacity           [[buffer(5)]],   // isect/packed buffer size (clamp target)
    constant uint2&  tile_range         [[buffer(6)]],   // tile group [x, y); tiles outside get empty bins
    uint tid [[thread_position_in_threadgroup]]
) {
    // Allocate threadgroup memory for the scan.
    threadgroup uint tg_exact_scan[HYBRID_SORT_TG_THREADS];
    threadgroup uint tg_padded_scan[HYBRID_SORT_TG_THREADS];
    
    threadgroup uint block_total_exact;
    threadgroup uint block_total_padded;

    uint running_exact = 0;
    uint running_padded = 0;

    uint num_chunks = (num_tiles + HYBRID_SORT_TG_THREADS - 1) / HYBRID_SORT_TG_THREADS;

    for (uint c = 0; c < num_chunks; ++c) {
        uint t = c * HYBRID_SORT_TG_THREADS + tid;
        
        uint val = (t < num_tiles && t >= tile_range.x && t < tile_range.y) ? tile_counts_in[t] : 0;
        uint pad_val = pad_count(val);

        tg_exact_scan[tid] = val;
        tg_padded_scan[tid] = pad_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exclusive scan over the 1024 elements
        exclusive_scan_hillis_steele(tg_exact_scan, tid);
        exclusive_scan_hillis_steele(tg_padded_scan, tid);

        if (t < num_tiles) {
            uint ex = running_exact + tg_exact_scan[tid];
            uint pd = running_padded + tg_padded_scan[tid];

            exact_offsets[t] = ex;
            sort_offsets[t] = pd;
            // The rasterizers read packed_*[range] without a bounds check. A tile whose range
            // reaches past the packed buffers is dropped whole by hybrid_sort_pack (region_ok);
            // clamp its range to `capacity` so the rasterizers never read beyond the buffers.
            write_packed_int2(tile_bins, t, int2(int(min(ex, capacity)), int(min(ex + val, capacity))));
        }

        // Thread 1023 has the last exclusive prefix and the last value
        if (tid == HYBRID_SORT_TG_THREADS - 1) {
            block_total_exact = tg_exact_scan[tid] + val;
            block_total_padded = tg_padded_scan[tid] + pad_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        running_exact += block_total_exact;
        running_padded += block_total_padded;
    }

    if (tid == 0) {
        sort_offsets[num_tiles] = running_padded;
    }
}

// --- Kernel 3: scatter_intersections_kernel ---
// One thread per Gaussian. Scatters sort keys into per-tile buckets.

kernel void scatter_intersections_kernel(
    constant float*       xys            [[buffer(0)]],    // float2, packed
    constant float*       depths         [[buffer(1)]],
    constant int*         radii          [[buffer(2)]],
    constant uint3&       tile_bounds    [[buffer(3)]],
    constant uint*        sort_offsets   [[buffer(4)]],
    device   atomic_uint* tile_write_counters [[buffer(5)]],
    device   uint64_t*    isect_keys_unsorted [[buffer(6)]],
    constant uint&        num_points     [[buffer(7)]],
    constant float*       aabb           [[buffer(8)]],    // float2: per-axis pixel extents
    constant uint&        capacity       [[buffer(9)]],    // isect_keys_unsorted size (bounds guard)
    constant uint2&       tile_range     [[buffer(10)]],   // tile group [x, y)
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_points) return;
    if (!gaussian_is_active(gid, radii, depths)) return;

    float d = depths[gid];
    uint64_t key = make_sort_key(d, gid);

    float2 center = read_packed_float2(xys, gid);
    uint2 tile_min, tile_max;
    get_tile_bbox(center, read_packed_float2(aabb, gid), (int3)tile_bounds, tile_min, tile_max);

    // only rows of the tile group; Gaussians outside them loop zero times
    uint row_lo = tile_range.x / tile_bounds.x, row_hi = (tile_range.y + tile_bounds.x - 1) / tile_bounds.x;
    for (uint y = max(tile_min.y, row_lo); y < min(tile_max.y, row_hi); ++y) {
        for (uint x = tile_min.x; x < tile_max.x; ++x) {
            uint tile_id = y * tile_bounds.x + x;
            if (tile_id < tile_range.x || tile_id >= tile_range.y) continue;
            uint pos = atomic_fetch_add_explicit(&tile_write_counters[tile_id], 1u, memory_order_relaxed);
            // Durable hardening: drop intersections that would overflow the buffer
            // instead of writing out of bounds (which faults the GPU). Healthy scenes
            // never reach capacity, so this is a no-op there.
            uint dst_idx = sort_offsets[tile_id] + pos;
            if (dst_idx < capacity) {
                isect_keys_unsorted[dst_idx] = key;
            }
        }
    }
}

// --- Kernel 4: hybrid_sort_pack_kernel ---
// One threadgroup per tile. Bitonic sort (threadgroup mem for sparse, device mem for dense),
// then pack results into rasterizer-consumed output arrays.

// Guarantees 1024 launchable threads on every GPU family (see prefix_sum_tiles_kernel).
// This kernel is the top register-pressure suspect: 16 KB threadgroup memory + uint64 bitonic.
[[max_total_threads_per_threadgroup(1024)]]
kernel void hybrid_sort_pack_kernel(
    constant uint*      tile_counts_in       [[buffer(0)]],
    constant uint*      sort_offsets         [[buffer(1)]],   // size num_tiles+1
    constant uint*      exact_offsets        [[buffer(2)]],
    device   uint64_t*  isect_keys_unsorted  [[buffer(3)]],
    constant float*     xys_in               [[buffer(4)]],   // float2, packed
    constant float*     conics_in            [[buffer(5)]],   // float3, packed
    constant float*     opacities_in         [[buffer(6)]],
    constant float*     colors_in            [[buffer(7)]],   // float3, packed (raw SH)
    device   float*     packed_xy_opac       [[buffer(8)]],   // float3, packed
    device   float*     packed_conic         [[buffer(9)]],   // float3, packed
    device   float*     packed_rgb           [[buffer(10)]],  // float3, packed
    device   int*       gaussian_ids         [[buffer(11)]],
    constant uint&      capacity             [[buffer(12)]],  // isect/packed buffer size
    constant uint&      num_points           [[buffer(13)]],  // decoded-id bounds guard
    device atomic_uint* nan_counts           [[buffer(14)]],  // 13=pack-gate total, 14=nonfinite opacity
    constant uint2&     tile_range           [[buffer(15)]],  // tile group [x, y)
    constant uint&      key_capacity         [[buffer(16)]],  // isect_keys_unsorted size; capacity = output size
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    if (tg_id < tile_range.x || tg_id >= tile_range.y) return;  // uniform per threadgroup
    uint count  = tile_counts_in[tg_id];
    if (count == 0) return;
    uint padded = sort_offsets[tg_id + 1] - sort_offsets[tg_id];
    uint src    = sort_offsets[tg_id];
    uint dst    = exact_offsets[tg_id];

    // Durable hardening: if this tile's padded sort region would spill past the key
    // buffer, the bitonic networks below would read/write out of bounds. Emit
    // transparent splats for the tile's output range so the rasterizer reads valid
    // invisible data instead of stale garbage. region_ok is uniform across the
    // threadgroup (sort_offsets[tg_id+1] == src + padded), so all threads return
    // together — no barrier divergence. No-op on healthy scenes.
    bool region_ok = (sort_offsets[tg_id + 1] <= key_capacity) && (dst + count <= capacity);
    if (!region_ok) {
        // counters (cumulative, never reset): 16 = dropped tiles, 17 = dropped intersections
        if (tid == 0) {
            atomic_fetch_add_explicit(nan_counts + 16, 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(nan_counts + 17, count, memory_order_relaxed);
        }
        for (uint i = tid; i < count; i += HYBRID_SORT_TG_THREADS) {
            uint d = dst + i;
            if (d < capacity) {
                gaussian_ids[d] = 0;
                write_packed_float3(packed_xy_opac, d, float3(0.0f, 0.0f, 0.0f)); // opac 0 → invisible
                write_packed_float3(packed_conic, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_rgb, d, float3(0.0f, 0.0f, 0.0f));
            }
        }
        return;
    }

    if (count <= BITONIC_TG_CAP) {
        // ----- Sparse path: bitonic in threadgroup memory -----
        threadgroup uint64_t tg_data[BITONIC_TG_CAP];

        // Load keys into threadgroup memory, padding with UINT64_MAX
        for (uint i = tid; i < padded; i += HYBRID_SORT_TG_THREADS) {
            tg_data[i] = (i < count) ? isect_keys_unsorted[src + i] : SORT_KEY_SENTINEL;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bitonic_sort_tg(tg_data, padded, tid);

        // Pack sorted results into output arrays
        for (uint i = tid; i < count; i += HYBRID_SORT_TG_THREADS) {
            uint gidx = uint(tg_data[i] & 0xFFFFFFFFu);
            uint d = dst + i;
            // Defense-in-depth: a stale/garbage key decodes out of range → transparent.
            if (gidx >= num_points) {
                gaussian_ids[d] = 0;
                write_packed_float3(packed_xy_opac, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_conic, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_rgb, d, float3(0.0f, 0.0f, 0.0f));
                continue;
            }
            gaussian_ids[d] = int(gidx);
            float2 xy = read_packed_float2(xys_in, gidx);
            float opac = 1.f / (1.f + exp(-opacities_in[gidx]));
            float3 conic = read_packed_float3(conics_in, gidx);
            float3 rgb = read_packed_float3(colors_in, gidx);
            // Zombie containment at the pack choke point: opacity never passes
            // through projection, so a nonfinite opacity (or any attribute that
            // slipped past the projection gate) is packed fully transparent —
            // same fate as the out-of-range branch above.
            if (!(finite_bits(xy.x) && finite_bits(xy.y) && finite_bits(opac)
                  && finite_bits3(conic) && finite_bits3(rgb))) {
                atomic_fetch_add_explicit(nan_counts + 13, 1u, memory_order_relaxed);
                if (!finite_bits(opac)) atomic_fetch_add_explicit(nan_counts + 14, 1u, memory_order_relaxed);
                write_packed_float3(packed_xy_opac, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_conic, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_rgb, d, float3(0.0f, 0.0f, 0.0f));
                continue;
            }
            write_packed_float3(packed_xy_opac, d, float3(xy.x, xy.y, opac));
            write_packed_float3(packed_conic, d, conic);
            write_packed_float3(packed_rgb, d, rgb);
        }
    } else {
        // ----- Dense path: bitonic in device memory -----
        device uint64_t* arr = isect_keys_unsorted + src;

        // Initialize padding slots with UINT64_MAX
        for (uint i = tid + count; i < padded; i += HYBRID_SORT_TG_THREADS) {
            arr[i] = SORT_KEY_SENTINEL;
        }
        threadgroup_barrier(mem_flags::mem_device);

        bitonic_sort_device(arr, padded, tid);

        // Pack sorted results into output arrays
        for (uint i = tid; i < count; i += HYBRID_SORT_TG_THREADS) {
            uint gidx = uint(arr[i] & 0xFFFFFFFFu);
            uint d = dst + i;
            // Defense-in-depth: a stale/garbage key decodes out of range → transparent.
            if (gidx >= num_points) {
                gaussian_ids[d] = 0;
                write_packed_float3(packed_xy_opac, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_conic, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_rgb, d, float3(0.0f, 0.0f, 0.0f));
                continue;
            }
            gaussian_ids[d] = int(gidx);
            float2 xy = read_packed_float2(xys_in, gidx);
            float opac = 1.f / (1.f + exp(-opacities_in[gidx]));
            float3 conic = read_packed_float3(conics_in, gidx);
            float3 rgb = read_packed_float3(colors_in, gidx);
            // Zombie containment: see sparse path above.
            if (!(finite_bits(xy.x) && finite_bits(xy.y) && finite_bits(opac)
                  && finite_bits3(conic) && finite_bits3(rgb))) {
                atomic_fetch_add_explicit(nan_counts + 13, 1u, memory_order_relaxed);
                if (!finite_bits(opac)) atomic_fetch_add_explicit(nan_counts + 14, 1u, memory_order_relaxed);
                write_packed_float3(packed_xy_opac, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_conic, d, float3(0.0f, 0.0f, 0.0f));
                write_packed_float3(packed_rgb, d, float3(0.0f, 0.0f, 0.0f));
                continue;
            }
            write_packed_float3(packed_xy_opac, d, float3(xy.x, xy.y, opac));
            write_packed_float3(packed_conic, d, conic);
            write_packed_float3(packed_rgb, d, rgb);
        }
    }
}

// ===== Prefix Sum Kernel =====
// Single-dispatch inclusive prefix sum (cumsum) for int32 arrays.
// Uses one threadgroup: each thread serially sums its chunk, thread 0 scans
// block totals, then all threads write inclusive prefix sums.
// Used for small N (≤ PS_TG_SIZE) only; large N uses multi-threadgroup path.

#define PS_TG_SIZE 1024

kernel void prefix_sum_kernel(
    constant uint& N,
    constant int* input,
    device int* output,
    uint tg_tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]],
    uint sg_size [[threads_per_simdgroup]]
) {
    // Phase 1: Each thread serially sums its chunk
    uint chunk = (N + tg_size - 1) / tg_size;
    uint start = tg_tid * chunk;
    uint end = min(start + chunk, N);

    int my_sum = 0;
    for (uint i = start; i < end; i++) {
        my_sum += input[i];
    }

    // Phase 2: Two-level parallel prefix sum using SIMD
    // Level 1: intra-simdgroup exclusive prefix sum (hardware-accelerated)
    int sg_prefix = simd_prefix_exclusive_sum(my_sum);
    int sg_total = simd_sum(my_sum);

    // Level 2: cross-simdgroup scan (max 32 simdgroups for 1024 threads)
    uint num_sg = (tg_size + sg_size - 1) / sg_size;
    threadgroup int sg_totals[PS_TG_SIZE / 32];
    if (sg_lane == 0) {
        sg_totals[sg_id] = sg_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 scans simdgroup totals (max 32 iterations)
    threadgroup int sg_offsets[PS_TG_SIZE / 32];
    if (tg_tid == 0) {
        sg_offsets[0] = 0;
        for (uint i = 1; i < num_sg; i++) {
            sg_offsets[i] = sg_offsets[i - 1] + sg_totals[i - 1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final prefix = cross-simdgroup offset + intra-simdgroup prefix
    int my_prefix = sg_offsets[sg_id] + sg_prefix;

    // Phase 3: Each thread writes inclusive prefix sum for its chunk
    int running = my_prefix;
    for (uint i = start; i < end; i++) {
        running += input[i];
        output[i] = running;
    }
}

// Multi-threadgroup prefix sum, pass 1: each threadgroup reduces its block of
// 1024 elements to a single total. Coalesced reads, 1 write per threadgroup.
kernel void block_reduce_kernel(
    constant uint& N,
    constant int* input,
    device int* block_totals,
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]]
) {
    uint idx = tg_id * PS_TG_SIZE + tg_tid;
    int val = (idx < N) ? input[idx] : 0;

    // Two-level reduction: SIMD sum → cross-SIMD sum
    int sg_total = simd_sum(val);

    threadgroup int sg_sums[PS_TG_SIZE / 32];
    if (sg_lane == 0) sg_sums[sg_id] = sg_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_tid == 0) {
        int total = 0;
        for (uint i = 0; i < PS_TG_SIZE / 32; i++) total += sg_sums[i];
        block_totals[tg_id] = total;
    }
}

// Multi-threadgroup prefix sum, pass 2: each threadgroup computes its block
// offset from block_totals, then writes inclusive prefix sums with coalesced access.
kernel void block_scan_propagate_kernel(
    constant uint& N,
    constant int* input,
    device int* output,
    constant int* block_totals,
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]],
    uint sg_size [[threads_per_simdgroup]]
) {
    // Step 1: Compute block offset (sum of all preceding block totals)
    int block_offset = 0;
    for (uint i = 0; i < tg_id; i++) {
        block_offset += block_totals[i];
    }

    // Step 2: Load element (coalesced)
    uint idx = tg_id * PS_TG_SIZE + tg_tid;
    int val = (idx < N) ? input[idx] : 0;

    // Step 3: Intra-block inclusive prefix sum (SIMD + cross-SIMD)
    int sg_prefix = simd_prefix_exclusive_sum(val);
    int sg_total = simd_sum(val);

    uint num_sg = PS_TG_SIZE / 32;
    threadgroup int sg_totals[PS_TG_SIZE / 32];
    threadgroup int sg_offsets[PS_TG_SIZE / 32];
    if (sg_lane == 0) sg_totals[sg_id] = sg_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_tid == 0) {
        int acc = 0;
        for (uint i = 0; i < num_sg; i++) {
            sg_offsets[i] = acc;
            acc += sg_totals[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Write inclusive prefix sum (coalesced)
    int inclusive = block_offset + sg_offsets[sg_id] + sg_prefix + val;
    if (idx < N) output[idx] = inclusive;
}

// ===== Fused Loss Kernels =====
// Combines SSIM (with 11×11 Gaussian window) + L1 into a single forward pass,
// and computes the full backward (dL/d_rendered) in a single backward pass.
// Replaces ~15 MPS dispatches (5 conv2d + elementwise SSIM formula + conv2d_backward + L1 ops).

#define SSIM_WIN 11
#define SSIM_HALF_WIN 5
#define SSIM_C1 0.0001f
#define SSIM_C2 0.0009f

kernel void fused_loss_forward_kernel(
    constant float* rendered,       // (H, W, 3) HWC
    constant uchar* gt,             // (H, W, 3) HWC — uint8, cast to float on read
    constant float* window,         // (121,) precomputed 2D Gaussian window
    constant uint2& img_size,       // (W, H)
    constant float& ssim_weight,
    device float* intermediates,    // (H, W, 15) — 5 values × 3 channels per pixel
    device atomic_float* loss_sum,  // scalar: atomic sum of all pixel losses
    uint2 gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    uint W = img_size.x;
    uint H = img_size.y;
    uint px = gid.x;
    uint py = gid.y;

    float pixel_loss = 0.0f;

    if (px < W && py < H) {
        float ssim_sum = 0.0f;
        float l1_sum = 0.0f;

        // Clamp loop bounds once to avoid per-iteration boundary checks
        int dy_min = max(-SSIM_HALF_WIN, -(int)py);
        int dy_max = min(SSIM_HALF_WIN, (int)(H - 1) - (int)py);
        int dx_min = max(-SSIM_HALF_WIN, -(int)px);
        int dx_max = min(SSIM_HALF_WIN, (int)(W - 1) - (int)px);

        for (uint c = 0; c < 3; c++) {
            float mu_x = 0, mu_y = 0, sq_x = 0, sq_y = 0, cross_xy = 0;

            for (int dy = dy_min; dy <= dy_max; dy++) {
                int ny = (int)py + dy;
                for (int dx = dx_min; dx <= dx_max; dx++) {
                    int nx = (int)px + dx;
                    float w = window[(dy + SSIM_HALF_WIN) * SSIM_WIN + (dx + SSIM_HALF_WIN)];
                    float x_val = (float)gt[(ny * W + nx) * 3 + c] * (1.0f/255.0f);
                    float y_val = rendered[(ny * W + nx) * 3 + c];
                    mu_x += w * x_val;
                    mu_y += w * y_val;
                    sq_x += w * x_val * x_val;
                    sq_y += w * y_val * y_val;
                    cross_xy += w * x_val * y_val;
                }
            }

            // Clamp cancellation artifacts — variances are ≥ 0 by definition
            // (see ssim_fused_v_fwd_h_bwd_kernel).
            float sigma_x_sq = max(sq_x - mu_x * mu_x, 0.0f);
            float sigma_y_sq = max(sq_y - mu_y * mu_y, 0.0f);
            float sigma_xy = cross_xy - mu_x * mu_y;

            uint iidx = (py * W + px) * 15 + c * 5;
            intermediates[iidx + 0] = mu_x;
            intermediates[iidx + 1] = mu_y;
            intermediates[iidx + 2] = sigma_x_sq;
            intermediates[iidx + 3] = sigma_y_sq;
            intermediates[iidx + 4] = sigma_xy;

            float A = 2.0f * mu_x * mu_y + SSIM_C1;
            float B = 2.0f * sigma_xy + SSIM_C2;
            float C_d = mu_x * mu_x + mu_y * mu_y + SSIM_C1;
            float D = sigma_x_sq + sigma_y_sq + SSIM_C2;

            ssim_sum += (A * B) / (C_d * D);

            float gt_val = (float)gt[(py * W + px) * 3 + c] * (1.0f/255.0f);
            float rend_val = rendered[(py * W + px) * 3 + c];
            l1_sum += fabs(gt_val - rend_val);
        }

        pixel_loss = ssim_weight * (1.0f - ssim_sum / 3.0f) + (1.0f - ssim_weight) * l1_sum / 3.0f;
    }

    // Threadgroup reduction then single atomic add to device memory
    threadgroup float tg_sum[256];
    tg_sum[tid] = pixel_loss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tg_total = tg_size.x * tg_size.y;
    for (uint s = tg_total / 2; s > 0; s >>= 1) {
        if (tid < s) tg_sum[tid] += tg_sum[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        atomic_fetch_add_explicit(loss_sum, tg_sum[0], memory_order_relaxed);
    }
}

kernel void fused_loss_backward_kernel(
    constant float* rendered,       // (H, W, 3) HWC
    constant uchar* gt,             // (H, W, 3) HWC — uint8, cast to float on read
    constant float* window,         // (121,) 2D Gaussian window
    constant uint2& img_size,       // (W, H)
    constant float* intermediates,  // (H, W, 15) from forward
    constant float& ssim_weight,
    constant float& inv_n,          // 1.0 / (H * W * 3)
    device float* v_rendered,       // (H, W, 3) output gradient
    uint2 gid [[thread_position_in_grid]]
) {
    uint W = img_size.x;
    uint H = img_size.y;
    uint px = gid.x;
    uint py = gid.y;
    if (px >= W || py >= H) return;

    // Clamp loop bounds once to avoid per-iteration boundary checks
    int dy_min = max(-SSIM_HALF_WIN, (int)py - (int)(H - 1));
    int dy_max = min(SSIM_HALF_WIN, (int)py);
    int dx_min = max(-SSIM_HALF_WIN, (int)px - (int)(W - 1));
    int dx_max = min(SSIM_HALF_WIN, (int)px);

    for (uint c = 0; c < 3; c++) {
        float rend_val = rendered[(py * W + px) * 3 + c];
        float gt_val = (float)gt[(py * W + px) * 3 + c] * (1.0f/255.0f);

        // L1 gradient: d|gt-rend|/d(rend) = -sign(gt-rend)
        float v_l1 = (gt_val > rend_val) ? -1.0f : ((gt_val < rend_val) ? 1.0f : 0.0f);

        // SSIM gradient: sum contributions from all windows containing this pixel
        float v_ssim = 0.0f;

        for (int dy = dy_min; dy <= dy_max; dy++) {
            int cy = (int)py - dy;  // center of neighboring window
            for (int dx = dx_min; dx <= dx_max; dx++) {
                int cx = (int)px - dx;

                float w = window[(dy + SSIM_HALF_WIN) * SSIM_WIN + (dx + SSIM_HALF_WIN)];

                // Read intermediates at window center (cy, cx)
                uint iidx = (cy * W + cx) * 15 + c * 5;
                float mu_x = intermediates[iidx + 0];
                float mu_y = intermediates[iidx + 1];
                float sigma_x_sq = intermediates[iidx + 2];
                float sigma_y_sq = intermediates[iidx + 3];
                float sigma_xy = intermediates[iidx + 4];

                float A = 2.0f * mu_x * mu_y + SSIM_C1;
                float B = 2.0f * sigma_xy + SSIM_C2;
                float C_d = mu_x * mu_x + mu_y * mu_y + SSIM_C1;
                float D = sigma_x_sq + sigma_y_sq + SSIM_C2;

                // Partial derivatives of SSIM w.r.t. mu_y, sigma_y_sq, sigma_xy
                float inv_CD = 1.0f / (C_d * D);
                float dSSIM_dmu_y = 2.0f * B * (mu_x * C_d - A * mu_y) / (C_d * C_d * D);
                float dSSIM_dsigma_y_sq = -A * B * inv_CD / D;
                float dSSIM_dsigma_xy = 2.0f * A * inv_CD;

                // Chain: d(rendered[py,px])/d(mu_y) = w, etc.
                v_ssim += w * (dSSIM_dmu_y
                    + 2.0f * (rend_val - mu_y) * dSSIM_dsigma_y_sq
                    + (gt_val - mu_x) * dSSIM_dsigma_xy);
            }
        }

        // Combined: loss = ssim_weight*(1-mean(ssim)) + (1-ssim_weight)*mean(l1)
        // dL/d(rendered) = -ssim_weight * inv_n * v_ssim + (1-ssim_weight) * inv_n * v_l1
        v_rendered[(py * W + px) * 3 + c] = inv_n * (
            -ssim_weight * v_ssim + (1.0f - ssim_weight) * v_l1
        );
    }
}

// ============================================================================
// Depth-chunked rasterization kernels
// ============================================================================

#define CHUNK_SIZE 512

// Reduce max tile count: find max(bin_end - bin_start) across all tiles.
kernel void reduce_max_tile_count_kernel(
    constant uint& num_tiles,
    constant int* tile_bins, // int2 packed
    device atomic_uint* max_count,
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= num_tiles) return;
    int2 range = read_packed_int2(tile_bins, (int)idx);
    uint count = (uint)max(0, range.y - range.x);
    atomic_fetch_max_explicit(max_count, count, memory_order_relaxed);
}

// Forward chunked rasterization: each threadgroup processes one (tile, chunk) pair.
// Grid: (tile_x, tile_y, K_max). blockIdx.z = chunk index k.
kernel void rasterize_forward_chunked_kernel(
    constant uint3& tile_bounds,
    constant uint3& img_size,
    constant uint& channels,
    constant int* tile_bins,
    constant float* packed_xy_opac,
    constant float* packed_conic,
    constant float* packed_rgb,
    device float* chunk_T,        // [K_max, H, W]
    device float* chunk_C,        // [K_max, H, W, 3]
    device int* chunk_final_idx,  // [K_max, H, W]
    constant uint& chunk_size,
    constant uint& K_max,
    constant uint2& blockDim,
    device atomic_uint* nan_counts, // slot 15: nonfinite sigma (NaN-pixel births prevented)
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint tr [[thread_index_in_threadgroup]]
) {
    uint k = blockIdx.z; // chunk index
    // Reconstruct 2D thread position from 1D thread index
    uint threadIdx_x = tr % RAST_BLOCK_X;
    uint threadIdx_y = tr / RAST_BLOCK_X;
    int32_t i = blockIdx.y * blockDim.y + threadIdx_y;
    int32_t j = blockIdx.x * blockDim.x + threadIdx_x;
    // Map pixel coords back to parent 16x16 tile for tile_bins lookup
    int32_t tile_id = ((int)i / BLOCK_Y) * tile_bounds.x + ((int)j / BLOCK_X);
    float px = (float)j;
    float py = (float)i;
    uint num_pixels = img_size.x * img_size.y;
    int32_t pix_id = i * (int)img_size.x + j;
    const bool inside = (i < (int)img_size.y && j < (int)img_size.x);

    // Full tile range from tile_bins
    int2 full_range = read_packed_int2(tile_bins, tile_id);
    // Chunk sub-range
    int chunk_start = full_range.x + (int)(k * chunk_size);
    int chunk_end = min(full_range.x + (int)((k + 1) * chunk_size), full_range.y);

    // Output offset: k * num_pixels + pix_id
    uint out_offset = k * num_pixels + (uint)pix_id;

    if (chunk_start >= chunk_end) {
        // Empty chunk — write defaults
        if (inside) {
            chunk_T[out_offset] = 1.f;
            chunk_C[out_offset * 3 + 0] = 0.f;
            chunk_C[out_offset * 3 + 1] = 0.f;
            chunk_C[out_offset * 3 + 2] = 0.f;
            chunk_final_idx[out_offset] = -1;
        }
        return;
    }

    int num_batches = (chunk_end - chunk_start + RAST_BLOCK_SIZE - 1) / RAST_BLOCK_SIZE;

    threadgroup float3 xy_opacity_batch[RAST_BLOCK_SIZE];
    threadgroup float3 conic_batch[RAST_BLOCK_SIZE];
    threadgroup float3 rgbs_batch[RAST_BLOCK_SIZE];

    float T = 1.f;
    float3 pix_out = {0.f, 0.f, 0.f};
    int last_contributor = chunk_start - 1;
    bool done = false;

    for (int b = 0; b < num_batches; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int batch_start = chunk_start + RAST_BLOCK_SIZE * b;
        int idx = batch_start + tr;
        if (idx < chunk_end) {
            xy_opacity_batch[tr] = read_packed_float3(packed_xy_opac, idx);
            conic_batch[tr] = read_packed_float3(packed_conic, idx);
            const float3 raw_c = read_packed_float3(packed_rgb, idx);
            rgbs_batch[tr] = max(raw_c + 0.5f, 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (done || !inside) continue;

        int batch_size = min(RAST_BLOCK_SIZE, chunk_end - batch_start);
        for (int t = 0; t < batch_size; ++t) {
            const float3 conic_local = conic_batch[t];
            const float3 xy_opac = xy_opacity_batch[t];
            const float2 delta = {xy_opac.x - px, xy_opac.y - py};
            const float sigma = fma(0.5f,
                fma(conic_local.x, delta.x * delta.x, conic_local.z * delta.y * delta.y),
                conic_local.y * delta.x * delta.y);
            // NaN sigma passes both range checks (comparisons false) and min()
            // may leak it into the pixel under fast-math on some GPU families
            // (the Apple7 NaN-pixel seed). Bit-test first; count the births.
            if (!finite_bits(sigma)) {
                atomic_fetch_add_explicit(nan_counts + 15, 1u, memory_order_relaxed);
                continue;
            }
            if (sigma < 0.f || sigma >= 5.55f) continue;
            const float alpha = min(0.999f, xy_opac.z * exp(-sigma));
            if (alpha < 1.f / 255.f) continue;
            const float next_T = T * (1.f - alpha);
            if (next_T <= 1e-4f) {
                last_contributor = batch_start + t - 1;
                done = true;
                break;
            }
            const float vis = alpha * T;
            pix_out = fma(rgbs_batch[t], vis, pix_out);
            T = next_T;
            last_contributor = batch_start + t;
        }
    }

    if (inside) {
        chunk_T[out_offset] = T;
        chunk_C[out_offset * 3 + 0] = pix_out.x;
        chunk_C[out_offset * 3 + 1] = pix_out.y;
        chunk_C[out_offset * 3 + 2] = pix_out.z;
        chunk_final_idx[out_offset] = last_contributor;
    }
}

// Forward merge: scan K chunks per pixel, produce final out_img/final_Ts/final_idx.
// Also applies absolute transmittance cutoff: when T_running drops below 1e-4,
// zeros out chunk_final_idx for remaining chunks so the backward skips them.
kernel void rasterize_forward_merge_kernel(
    constant uint& num_pixels, // H * W
    constant uint& K_max,
    constant float* chunk_T,        // [K_max, H, W]
    constant float* chunk_C,        // [K_max, H, W, 3]
    device int* chunk_final_idx,    // [K_max, H, W] — device (not constant) for cutoff fixup
    device float* final_Ts,         // [H, W]
    device int* final_index,        // [H, W]
    device float* out_img,          // [H, W, 3]
    constant float* background,
    constant uint2& img_size,       // (W, H)
    uint2 gp [[thread_position_in_grid]]
) {
    uint px = gp.x;
    uint py = gp.y;
    if (px >= img_size.x || py >= img_size.y) return;
    uint pix_id = py * img_size.x + px;

    float T_running = 1.f;
    float3 C_running = {0.f, 0.f, 0.f};
    int last_idx = -1;
    uint cutoff_k = K_max; // chunk index where absolute T cutoff triggered

    for (uint k = 0; k < K_max; ++k) {
        uint offset = k * num_pixels + pix_id;
        int cfidx = chunk_final_idx[offset];
        if (cfidx < 0 && k > 0) break; // empty chunk after first real one = done
        // Even if cfidx == chunk_start-1 (no contribution), chunk_T=1 and chunk_C=0
        float cT = chunk_T[offset];
        float3 cC = {chunk_C[offset * 3 + 0], chunk_C[offset * 3 + 1], chunk_C[offset * 3 + 2]};
        C_running = fma(cC, T_running, C_running);
        T_running *= cT;
        if (cfidx >= 0) last_idx = cfidx;
        // Absolute transmittance cutoff: stop when pixel is fully opaque
        if (T_running <= 1e-4f) {
            cutoff_k = k + 1;
            break;
        }
    }

    // Zero out chunk_final_idx for chunks past the absolute cutoff
    // so the backward kernel skips them (bin_final < chunk_start → return)
    for (uint k = cutoff_k; k < K_max; ++k) {
        chunk_final_idx[k * num_pixels + pix_id] = -1;
    }

    final_Ts[pix_id] = T_running;
    final_index[pix_id] = last_idx;
    float3 bg = {background[0], background[1], background[2]};
    float3 final_rgb = saturate(fma(bg, T_running, C_running));
    out_img[CHANNELS * pix_id + 0] = final_rgb.x;
    out_img[CHANNELS * pix_id + 1] = final_rgb.y;
    out_img[CHANNELS * pix_id + 2] = final_rgb.z;
}

// Compute prefix transmittance and suffix color for backward chunked rasterization.
// prefix_T[k] = product of chunk_T[0..k-1] (transmittance before chunk k)
// after_C[k] = sum_{j>k} prefix_T[j] * chunk_C[j] (color contribution after chunk k)
kernel void compute_chunk_prefix_suffix_kernel(
    constant uint& num_pixels,
    constant uint& K_max,
    constant float* chunk_T,        // [K_max, H, W]
    constant float* chunk_C,        // [K_max, H, W, 3]
    constant int* chunk_final_idx,  // [K_max, H, W]
    device float* prefix_T,         // [K_max, H, W]
    device float* after_C,          // [K_max, H, W, 3]
    constant uint2& img_size,
    uint2 gp [[thread_position_in_grid]]
) {
    uint px = gp.x;
    uint py = gp.y;
    if (px >= img_size.x || py >= img_size.y) return;
    uint pix_id = py * img_size.x + px;

    // Forward scan: compute prefix transmittance products
    float pT = 1.f;
    for (uint k = 0; k < K_max; ++k) {
        uint offset = k * num_pixels + pix_id;
        prefix_T[offset] = pT;
        pT *= chunk_T[offset];
    }

    // Backward scan: compute suffix color contribution
    // after_C[k] = sum_{j=k+1}^{K-1} prefix_T[j] * chunk_C[j]
    float3 aC = {0.f, 0.f, 0.f};
    for (int k = (int)K_max - 1; k >= 0; --k) {
        uint offset = (uint)k * num_pixels + pix_id;
        after_C[offset * 3 + 0] = aC.x;
        after_C[offset * 3 + 1] = aC.y;
        after_C[offset * 3 + 2] = aC.z;
        float pT_k = prefix_T[offset];
        float3 cC = {chunk_C[offset * 3 + 0], chunk_C[offset * 3 + 1], chunk_C[offset * 3 + 2]};
        aC += pT_k * cC;
    }
}

// Backward chunked rasterization: each threadgroup processes one (tile, chunk) pair.
// Grid: (tile_x, tile_y, K_max). blockIdx.z = chunk index k.
kernel void rasterize_backward_chunked_kernel(
    constant uint3& tile_bounds,
    constant uint2& img_size,
    constant int32_t* gaussian_ids_sorted,
    constant int* tile_bins,
    constant float* packed_xy_opac,
    constant float* packed_conic,
    constant float* packed_rgb,
    constant float* background,
    constant float* final_Ts,       // [H, W] — global final transmittance
    constant int* chunk_final_idx,  // [K_max, H, W]
    constant float* prefix_T_buf,   // [K_max, H, W]
    constant float* chunk_T_buf,    // [K_max, H, W]
    constant float* after_C_buf,    // [K_max, H, W, 3]
    constant float* v_output,
    device atomic_float* v_xy,
    device atomic_float* v_conic,
    device atomic_float* v_rgb,
    device atomic_float* v_opacity,
    constant uint& chunk_size,
    constant uint& K_max,
    constant float* out_img,        // forward output (saturated); d saturate / dx = 0 where it is 0 or 1
    uint3 gp [[thread_position_in_grid]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint tr [[thread_index_in_threadgroup]],
    uint warp_size [[threads_per_simdgroup]],
    uint wr [[thread_index_in_simdgroup]]
) {
    uint k = blockIdx.z;
    uint i = gp.y;
    uint j = gp.x;
    // Map pixel coords back to parent 16x16 tile for tile_bins lookup
    int32_t tile_id = ((int)i / BLOCK_Y) * tile_bounds.x + ((int)j / BLOCK_X);
    const float px = (float)j;
    const float py = (float)i;
    const int32_t pix_id = min((int32_t)(i * img_size.x + j), (int32_t)(img_size.x * img_size.y - 1));
    const bool inside = (i < img_size.y && j < img_size.x);
    uint num_pixels = img_size.x * img_size.y;
    uint chunk_offset = k * num_pixels + (uint)pix_id;

    // Read per-pixel, per-chunk data
    float pT_k = prefix_T_buf[chunk_offset];       // transmittance before chunk k
    float cT_k = chunk_T_buf[chunk_offset];         // local transmittance of chunk k
    float3 aC_k = {after_C_buf[chunk_offset * 3 + 0],
                    after_C_buf[chunk_offset * 3 + 1],
                    after_C_buf[chunk_offset * 3 + 2]};

    // Initialize T and buffer as if monolithic backward just finished all chunks > k
    // T = prefix_T[k] * chunk_T[k] = absolute transmittance after chunk k
    float T = pT_k * cT_k;
    // buffer = after_C[k] = weighted color contribution from all chunks after k
    float3 buffer = aC_k;

    float T_final = final_Ts[pix_id];
    const float3 bg = {background[0], background[1], background[2]};
    const float3 T_final_bg = T_final * bg;
    float3 v_out = read_packed_float3(v_output, pix_id);
    {
        const float3 o = read_packed_float3(out_img, pix_id);
        v_out = select(v_out, float3(0.f), (o >= 1.f) | (o <= 0.f));
    }

    const int bin_final = inside ? chunk_final_idx[chunk_offset] : -1;

    // Chunk sub-range
    int2 full_range = read_packed_int2(tile_bins, tile_id);
    int chunk_start = full_range.x + (int)(k * chunk_size);
    int chunk_end = min(full_range.x + (int)((k + 1) * chunk_size), full_range.y);

    // Uniform per threadgroup only: pixels without contributors in this chunk (bin_final <
    // chunk_start) stay in for the barriers and SIMD reductions below and are masked by
    // `batch_end - t > bin_final`. (A per-pixel return here left warp_max_finals unwritten.)
    if (chunk_start >= chunk_end) {
        return; // empty chunk
    }

    const int num_batches = (chunk_end - chunk_start + RAST_BLOCK_SIZE - 1) / RAST_BLOCK_SIZE;

    threadgroup int32_t id_batch[RAST_BLOCK_SIZE];
    threadgroup float3 xy_opacity_batch[RAST_BLOCK_SIZE];
    threadgroup float3 conic_batch[RAST_BLOCK_SIZE];
    threadgroup float3 rgbs_batch[RAST_BLOCK_SIZE];

    // Warp-level early exit
    const int warp_bin_final = warp_reduce_all_max(bin_final, warp_size);

    // Subtile-level early exit: skip leading batches beyond any pixel's bin_final
    const uint warp_id = tr / warp_size;
    constexpr uint NUM_WARPS = RAST_BLOCK_SIZE / 32;
    threadgroup int warp_max_finals[NUM_WARPS];
    if (wr == 0) warp_max_finals[warp_id] = warp_bin_final;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int tile_max_bin_final = warp_max_finals[0];
    for (uint w = 1; w < NUM_WARPS; w++)
        tile_max_bin_final = max(tile_max_bin_final, warp_max_finals[w]);
    int dead_count = max(0, (int)(chunk_end - 1) - tile_max_bin_final);
    int first_batch = dead_count / RAST_BLOCK_SIZE;

    for (int b = first_batch; b < num_batches; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load batch from back to front within this chunk
        const int batch_end = chunk_end - 1 - RAST_BLOCK_SIZE * b;
        int batch_size = min(RAST_BLOCK_SIZE, batch_end + 1 - chunk_start);
        const int idx = batch_end - tr;
        if (idx >= chunk_start) {
            id_batch[tr] = gaussian_ids_sorted[idx];
            xy_opacity_batch[tr] = read_packed_float3(packed_xy_opac, idx);
            conic_batch[tr] = read_packed_float3(packed_conic, idx);
            rgbs_batch[tr] = read_packed_float3(packed_rgb, idx);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = max(0, batch_end - warp_bin_final); t < batch_size; ++t) {
            float3 b_conic, b_xy_opac, b_rgb;
            int32_t b_id;
            if (wr == 0) {
                b_conic = conic_batch[t];
                b_xy_opac = xy_opacity_batch[t];
                b_rgb = rgbs_batch[t];
                b_id = id_batch[t];
            }
            b_conic = simd_broadcast(b_conic, 0);
            b_xy_opac = simd_broadcast(b_xy_opac, 0);
            b_rgb = simd_broadcast(b_rgb, 0);
            b_id = simd_broadcast(b_id, 0);

            int valid = inside;
            if (batch_end - t > bin_final) valid = 0;

            float alpha;
            float opac;
            float2 delta;
            float vis;
            bool clamped = false;  // forward alpha = min(0.999, opac*vis) hit the cap
            if (valid) {
                opac = b_xy_opac.z;
                delta = {b_xy_opac.x - px, b_xy_opac.y - py};
                float sigma = fma(0.5f,
                    fma(b_conic.x, delta.x * delta.x, b_conic.z * delta.y * delta.y),
                    b_conic.y * delta.x * delta.y);
                if (sigma < 0.f || sigma >= 5.55f) {
                    valid = 0;
                } else {
                    vis = exp(-sigma);
                    const float raw_alpha = opac * vis;
                    alpha = min(0.999f, raw_alpha);
                    clamped = raw_alpha >= 0.999f;
                    if (alpha < 1.f / 255.f) valid = 0;
                }
            }

            if (!warp_reduce_all_or(valid, warp_size)) continue;

            float3 v_rgb_local = {0.f, 0.f, 0.f};
            float3 v_conic_local = {0.f, 0.f, 0.f};
            float2 v_xy_local = {0.f, 0.f};
            float v_opacity_local = 0.f;

            if (valid) {
                float ra = 1.f / (1.f - alpha);
                T *= ra;
                const float fac = alpha * T;
                float v_alpha = 0.f;
                v_rgb_local = fac * v_out;

                const float3 rgb = max(b_rgb + 0.5f, 0.f);
                v_alpha += dot(fma(rgb, T, fma(-buffer, ra, -ra * T_final_bg)), v_out);
                buffer = fma(rgb, fac, buffer);

                // alpha is constant (0.999) when capped: geometry/opacity terms vanish
                const float v_sigma = clamped ? 0.f : -alpha * v_alpha;
                v_conic_local = (0.5f * v_sigma) * float3(delta.x * delta.x,
                                                           delta.x * delta.y,
                                                           delta.y * delta.y);
                v_xy_local = v_sigma * float2(
                    fma(b_conic.x, delta.x, b_conic.y * delta.y),
                    fma(b_conic.y, delta.x, b_conic.z * delta.y));
                v_opacity_local = -v_sigma * (1.f - opac);
            }

            v_rgb_local = warpSum3(v_rgb_local, warp_size, wr);
            v_conic_local = warpSum3(v_conic_local, warp_size, wr);
            v_xy_local = warpSum2(v_xy_local, warp_size, wr);
            v_opacity_local = warpSum(v_opacity_local, warp_size, wr);

            if (wr == 0) {
                if (b_rgb.x + 0.5f >= 0.f) atomic_fetch_add_explicit(v_rgb + 3*b_id + 0, v_rgb_local.x, memory_order_relaxed);
                if (b_rgb.y + 0.5f >= 0.f) atomic_fetch_add_explicit(v_rgb + 3*b_id + 1, v_rgb_local.y, memory_order_relaxed);
                if (b_rgb.z + 0.5f >= 0.f) atomic_fetch_add_explicit(v_rgb + 3*b_id + 2, v_rgb_local.z, memory_order_relaxed);
                atomic_fetch_add_explicit(v_conic + 3*b_id + 0, v_conic_local.x, memory_order_relaxed);
                atomic_fetch_add_explicit(v_conic + 3*b_id + 1, v_conic_local.y, memory_order_relaxed);
                atomic_fetch_add_explicit(v_conic + 3*b_id + 2, v_conic_local.z, memory_order_relaxed);
                atomic_fetch_add_explicit(v_xy + 2*b_id + 0, v_xy_local.x, memory_order_relaxed);
                atomic_fetch_add_explicit(v_xy + 2*b_id + 1, v_xy_local.y, memory_order_relaxed);
                atomic_fetch_add_explicit(v_opacity + b_id, v_opacity_local, memory_order_relaxed);
            }
        }
    }
}

// ============================================================================
// Separable SSIM loss kernels (v29)
// Decompose 11×11 2D Gaussian convolution into 1D horizontal + vertical passes.
// Reduces per-pixel work from O(121) to O(22).
// ============================================================================

// 1D Gaussian window (sigma=1.5, size=11) — matches ssim.cpp:gaussian(1.5f)
// The 2D window is the outer product: w2d[i][j] = GAUSS_1D[i] * GAUSS_1D[j]
constant float GAUSS_1D[11] = {
    0.0010283801f, 0.0075987581f, 0.0360007721f, 0.1093606895f, 0.2130055377f,
    0.2660117249f,
    0.2130055377f, 0.1093606895f, 0.0360007721f, 0.0075987581f, 0.0010283801f
};

#define SSIM_TG 16   // threadgroup dimension (16×16 = 256 threads)

// Forward pass 1: horizontal convolution of rendered and gt.
// For each pixel, computes 5 horizontal partial sums per channel:
//   h_mu_x, h_mu_y, h_sq_x, h_sq_y, h_cross_xy
// Output: ssim_h_buf (H, W, 15) — 5 values × 3 channels
kernel void ssim_h_fwd_kernel(
    constant float* rendered,       // (H, W, 3) HWC
    constant uchar* gt,             // (H, W, 3) HWC — uint8, cast to float on read
    constant uint2& img_size,       // (W, H)
    device float* ssim_h_buf,       // (H, W, 15)
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint tr [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint W = img_size.x;
    const uint H = img_size.y;
    const uint px = gid.x;
    const uint py = gid.y;
    const int base_gx = (int)(tgid.x * SSIM_TG) - SSIM_HALF_WIN;
    const int base_gy = (int)(tgid.y * SSIM_TG);
    constexpr uint TILE_W = SSIM_TG + 2 * SSIM_HALF_WIN;  // 26
    constexpr uint TILE_PIXELS = SSIM_TG * TILE_W;         // 416

    // Load all 3 channels at once: 6 × 16×26 × 4B = 9.75KB shared memory
    threadgroup float tg_gt[3][SSIM_TG][TILE_W];
    threadgroup float tg_rd[3][SSIM_TG][TILE_W];

    for (uint c = 0; c < 3; c++) {
        for (uint i = tr; i < TILE_PIXELS; i += SSIM_TG * SSIM_TG) {
            uint sy = i / TILE_W;
            uint sx = i % TILE_W;
            int gy = base_gy + (int)sy;
            int gx = base_gx + (int)sx;
            float gv = 0.0f, rv = 0.0f;
            if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
                uint idx = (gy * W + gx) * 3 + c;
                gv = (float)gt[idx] * (1.0f/255.0f);
                rv = rendered[idx];
            }
            tg_gt[c][sy][sx] = gv;
            tg_rd[c][sy][sx] = rv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (px < W && py < H) {
        for (uint c = 0; c < 3; c++) {
            float mu_x = 0, mu_y = 0, sq_x = 0, sq_y = 0, cross_xy = 0;
            for (uint dx = 0; dx < SSIM_WIN; dx++) {
                float w = GAUSS_1D[dx];
                float gv = tg_gt[c][lid.y][lid.x + dx];
                float rv = tg_rd[c][lid.y][lid.x + dx];
                mu_x += w * gv;
                mu_y += w * rv;
                sq_x += w * gv * gv;
                sq_y += w * rv * rv;
                cross_xy += w * gv * rv;
            }
            uint out = (py * W + px) * 15 + c * 5;
            ssim_h_buf[out + 0] = mu_x;
            ssim_h_buf[out + 1] = mu_y;
            ssim_h_buf[out + 2] = sq_x;
            ssim_h_buf[out + 3] = sq_y;
            ssim_h_buf[out + 4] = cross_xy;
        }
    }
}

// Forward pass 2: vertical convolution + SSIM/L1 computation + loss reduction.
// Reads ssim_h_buf, processes 1 channel at a time for occupancy.
// Output: intermediates (H, W, 15) — same format as fused_loss_forward_kernel
kernel void ssim_v_fwd_kernel(
    constant float* rendered,       // (H, W, 3) for L1
    constant uchar* gt,             // (H, W, 3) for L1 — uint8, cast to float on read
    constant float* ssim_h_buf,     // (H, W, 15)
    constant uint2& img_size,       // (W, H)
    constant float& ssim_weight,
    device float* intermediates,    // (H, W, 15)
    device atomic_float* loss_sum,
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint tr [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint W = img_size.x;
    const uint H = img_size.y;
    const uint px = gid.x;
    const uint py = gid.y;
    const int base_gx = (int)(tgid.x * SSIM_TG);
    const int base_gy = (int)(tgid.y * SSIM_TG) - SSIM_HALF_WIN;
    constexpr uint TILE_H = SSIM_TG + 2 * SSIM_HALF_WIN;  // 26
    constexpr uint TILE_PIXELS = TILE_H * SSIM_TG;         // 416

    // Load all 3 channels at once: 3 × 26×16×5 × 4B = 24.96KB shared memory
    threadgroup float tg_hp[3][TILE_H][SSIM_TG][5];

    for (uint c = 0; c < 3; c++) {
        for (uint i = tr; i < TILE_PIXELS; i += SSIM_TG * SSIM_TG) {
            uint sy = i / SSIM_TG;
            uint sx = i % SSIM_TG;
            int gy = base_gy + (int)sy;
            int gx = base_gx + (int)sx;
            if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
                uint hp = (gy * W + gx) * 15 + c * 5;
                for (uint f = 0; f < 5; f++) tg_hp[c][sy][sx][f] = ssim_h_buf[hp + f];
            } else {
                for (uint f = 0; f < 5; f++) tg_hp[c][sy][sx][f] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ssim_sum = 0.0f;
    float l1_sum = 0.0f;

    if (px < W && py < H) {
        for (uint c = 0; c < 3; c++) {
            float mu_x = 0, mu_y = 0, sq_x = 0, sq_y = 0, cross_xy = 0;
            for (uint dy = 0; dy < SSIM_WIN; dy++) {
                float w = GAUSS_1D[dy];
                mu_x     += w * tg_hp[c][lid.y + dy][lid.x][0];
                mu_y     += w * tg_hp[c][lid.y + dy][lid.x][1];
                sq_x     += w * tg_hp[c][lid.y + dy][lid.x][2];
                sq_y     += w * tg_hp[c][lid.y + dy][lid.x][3];
                cross_xy += w * tg_hp[c][lid.y + dy][lid.x][4];
            }

            // Clamp cancellation artifacts — variances are ≥ 0 by definition
            // (see ssim_fused_v_fwd_h_bwd_kernel).
            float sigma_x_sq = max(sq_x - mu_x * mu_x, 0.0f);
            float sigma_y_sq = max(sq_y - mu_y * mu_y, 0.0f);
            float sigma_xy = cross_xy - mu_x * mu_y;

            // Store intermediates (same format as fused_loss_forward_kernel)
            uint iidx = (py * W + px) * 15 + c * 5;
            intermediates[iidx + 0] = mu_x;
            intermediates[iidx + 1] = mu_y;
            intermediates[iidx + 2] = sigma_x_sq;
            intermediates[iidx + 3] = sigma_y_sq;
            intermediates[iidx + 4] = sigma_xy;

            // SSIM for this channel
            float A  = 2.0f * mu_x * mu_y + SSIM_C1;
            float B  = 2.0f * sigma_xy + SSIM_C2;
            float Cd = mu_x * mu_x + mu_y * mu_y + SSIM_C1;
            float D  = sigma_x_sq + sigma_y_sq + SSIM_C2;
            ssim_sum += (A * B) / (Cd * D);

            // L1 for this channel
            float gt_v  = (float)gt[(py * W + px) * 3 + c] * (1.0f/255.0f);
            float rd_v  = rendered[(py * W + px) * 3 + c];
            l1_sum += fabs(gt_v - rd_v);
        }
    }

    // Pixel loss
    float pixel_loss = 0.0f;
    if (px < W && py < H) {
        pixel_loss = ssim_weight * (1.0f - ssim_sum / 3.0f) + (1.0f - ssim_weight) * l1_sum / 3.0f;
    }

    // Threadgroup reduction → atomic add to loss_sum
    threadgroup float tg_sum[256];
    tg_sum[tr] = pixel_loss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tg_total = tg_size.x * tg_size.y;
    for (uint s = tg_total / 2; s > 0; s >>= 1) {
        if (tr < s) tg_sum[tr] += tg_sum[tr + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tr == 0) {
        atomic_fetch_add_explicit(loss_sum, tg_sum[0], memory_order_relaxed);
    }
}

// Fused V-forward + H-backward: recomputes SSIM stats from ssim_h_buf (V conv),
// computes loss + derivative fields, then H convs derivatives to output buffer.
// Eliminates loss_intermediates round-trip (130 MB/iter bandwidth saved).
kernel void ssim_fused_v_fwd_h_bwd_kernel(
    constant float* rendered, constant uchar* gt,
    constant float* ssim_h_buf, constant uint2& img_size,
    constant float& ssim_weight, constant float& inv_n,
    device float* deriv_h_buf, device atomic_float* loss_sum,
    device atomic_uint* nan_counts, // slot 4: nonfinite-moment windows (fields zeroed)
    constant uchar* mask,           // (H, W) training mask, 255=use 0=ignore; read only when has_mask
    constant int& has_mask,
    uint2 gid [[thread_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]],
    uint tr [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint W = img_size.x, H = img_size.y;
    const uint px = gid.x, py = gid.y;
    const int base_gx = (int)(tgid.x * SSIM_TG) - SSIM_HALF_WIN;
    const int base_gy = (int)(tgid.y * SSIM_TG) - SSIM_HALF_WIN;
    constexpr uint TILE_DIM = SSIM_TG + 2 * SSIM_HALF_WIN;
    constexpr uint TILE_PIXELS = TILE_DIM * TILE_DIM;
    float ssim_sum = 0.0f, l1_sum = 0.0f;

    for (uint c = 0; c < 3; c++) {
        threadgroup float tg_hp[TILE_DIM][TILE_DIM][5];
        for (uint i = tr; i < TILE_PIXELS; i += SSIM_TG * SSIM_TG) {
            uint sy = i / TILE_DIM, sx = i % TILE_DIM;
            int gy = base_gy + (int)sy, gx = base_gx + (int)sx;
            if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
                uint hp = (gy * W + gx) * 15 + c * 5;
                for (uint f = 0; f < 5; f++) tg_hp[sy][sx][f] = ssim_h_buf[hp + f];
            } else {
                for (uint f = 0; f < 5; f++) tg_hp[sy][sx][f] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float tg_f1[SSIM_TG][TILE_DIM], tg_f2[SSIM_TG][TILE_DIM], tg_f3[SSIM_TG][TILE_DIM];
        constexpr uint DERIV_PIXELS = SSIM_TG * TILE_DIM;
        for (uint i = tr; i < DERIV_PIXELS; i += SSIM_TG * SSIM_TG) {
            uint dy = i / TILE_DIM, dx = i % TILE_DIM;
            uint tile_y = dy + SSIM_HALF_WIN;
            // Training mask: a masked-out center pixel owns no loss. Zeroing
            // its derivative fields makes the transpose convolutions (H here,
            // V in pass 3) propagate exactly zero of its SSIM gradient — while
            // unmasked neighbors' windows still train normally.
            int mgx = base_gx + (int)dx, mgy = base_gy + (int)tile_y;
            float mval = 1.0f;
            if (has_mask && mgx >= 0 && mgx < (int)W && mgy >= 0 && mgy < (int)H
                && mask[mgy * W + mgx] < 128) {
                mval = 0.0f;
            }
            float mu_x=0, mu_y=0, sq_x=0, sq_y=0, cross_xy=0;
            for (uint k = 0; k < SSIM_WIN; k++) {
                float w = GAUSS_1D[k];
                mu_x += w*tg_hp[tile_y-SSIM_HALF_WIN+k][dx][0];
                mu_y += w*tg_hp[tile_y-SSIM_HALF_WIN+k][dx][1];
                sq_x += w*tg_hp[tile_y-SSIM_HALF_WIN+k][dx][2];
                sq_y += w*tg_hp[tile_y-SSIM_HALF_WIN+k][dx][3];
                cross_xy += w*tg_hp[tile_y-SSIM_HALF_WIN+k][dx][4];
            }
            // A nonfinite moment (NaN pixel inside the window) must invalidate
            // the WHOLE window: under fast-math, max(NaN,0) can launder the
            // variance to 0 while the covariance stays NaN — the derivative
            // fields then mix NaN (sanitized downstream) with finite values
            // ~1/C2 too large (invisible to every gate), silently detraining
            // every gaussian blended nearby. Zero this window's fields instead.
            if (!(finite_bits(mu_x) && finite_bits(mu_y) && finite_bits(sq_x)
                  && finite_bits(sq_y) && finite_bits(cross_xy))) {
                tg_f1[dy][dx] = 0.0f;
                tg_f2[dy][dx] = 0.0f;
                tg_f3[dy][dx] = 0.0f;
                atomic_fetch_add_explicit(nan_counts + 4, 1u, memory_order_relaxed);
                continue;
            }
            // Variances are mathematically ≥ 0; negatives are cancellation
            // artifacts (worse on some GPU-family FMA contractions) that can
            // push D = σx²+σy²+C2 ≤ 0 and blow up every division below into
            // the loss-gradient image. Clamp at the definition.
            float sigma_x_sq = max(sq_x - mu_x*mu_x, 0.0f), sigma_y_sq = max(sq_y - mu_y*mu_y, 0.0f);
            float sigma_xy = cross_xy - mu_x*mu_y;
            float A = 2.0f*mu_x*mu_y + SSIM_C1, B = 2.0f*sigma_xy + SSIM_C2;
            float Cd = mu_x*mu_x + mu_y*mu_y + SSIM_C1, D = sigma_x_sq + sigma_y_sq + SSIM_C2;
            float iCD = 1.0f / (Cd * D);
            float dmu = 2.0f*B*(mu_x*Cd - A*mu_y) / (Cd*Cd*D);
            float dsyq = -A*B*iCD/D, dsxy = 2.0f*A*iCD;
            tg_f1[dy][dx] = mval * (dmu - 2.0f*mu_y*dsyq - mu_x*dsxy);
            tg_f2[dy][dx] = mval * (2.0f*dsyq);
            tg_f3[dy][dx] = mval * dsxy;
            if (dx >= SSIM_HALF_WIN && dx < SSIM_HALF_WIN + SSIM_TG) {
                int gpx = base_gx + (int)dx, gpy = base_gy + (int)(dy + SSIM_HALF_WIN);
                if (gpx >= 0 && gpx < (int)W && gpy >= 0 && gpy < (int)H) {
                    ssim_sum += mval * (A * B) / (Cd * D);
                    l1_sum += mval * fabs((float)gt[(gpy*W+gpx)*3+c] * (1.0f/255.0f) - rendered[(gpy*W+gpx)*3+c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (px < W && py < H) {
            float h1=0, h2=0, h3=0;
            for (uint dx = 0; dx < SSIM_WIN; dx++) {
                float w = GAUSS_1D[SSIM_WIN-1-dx];
                h1 += w*tg_f1[lid.y][lid.x+dx]; h2 += w*tg_f2[lid.y][lid.x+dx]; h3 += w*tg_f3[lid.y][lid.x+dx];
            }
            uint out = (py*W+px)*15 + c*5;
            deriv_h_buf[out+0]=h1; deriv_h_buf[out+1]=h2; deriv_h_buf[out+2]=h3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float pixel_loss = (px < W && py < H) ? ssim_weight*(1.0f-ssim_sum/3.0f) + (1.0f-ssim_weight)*l1_sum/3.0f : 0.0f;
    threadgroup float tg_sum[256];
    tg_sum[tr] = pixel_loss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tg_total = tg_size.x * tg_size.y;
    for (uint s = tg_total/2; s > 0; s >>= 1) {
        if (tr < s) tg_sum[tr] += tg_sum[tr+s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tr == 0) atomic_fetch_add_explicit(loss_sum, tg_sum[0], memory_order_relaxed);
}

// Backward pass 1: compute derivative fields + horizontal convolution.
// For each pixel, computes F1, F2, F3 from intermediates, then convolves horizontally.
// Output: ssim_h_buf (H, W, 15) — 3 values per channel at stride 5
kernel void ssim_h_bwd_kernel(
    constant float* intermediates,  // (H, W, 15) from forward
    constant uint2& img_size,       // (W, H)
    device float* ssim_h_buf,       // (H, W, 15) — reused from forward
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint tr [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint W = img_size.x;
    const uint H = img_size.y;
    const uint px = gid.x;
    const uint py = gid.y;
    const int base_gx = (int)(tgid.x * SSIM_TG) - SSIM_HALF_WIN;
    const int base_gy = (int)(tgid.y * SSIM_TG);
    constexpr uint TILE_W = SSIM_TG + 2 * SSIM_HALF_WIN;  // 26
    constexpr uint TILE_PIXELS = SSIM_TG * TILE_W;         // 416

    // Compute derivative fields for all 3 channels: 9 × 16×26 × 4B = 14.6KB
    threadgroup float tg_f1[3][SSIM_TG][TILE_W];
    threadgroup float tg_f2[3][SSIM_TG][TILE_W];
    threadgroup float tg_f3[3][SSIM_TG][TILE_W];

    for (uint c = 0; c < 3; c++) {
        for (uint i = tr; i < TILE_PIXELS; i += SSIM_TG * SSIM_TG) {
            uint sy = i / TILE_W;
            uint sx = i % TILE_W;
            int gy = base_gy + (int)sy;
            int gx = base_gx + (int)sx;
            float f1 = 0, f2 = 0, f3 = 0;
            if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
                uint ii = (gy * W + gx) * 15 + c * 5;
                float mu_x  = intermediates[ii + 0];
                float mu_y  = intermediates[ii + 1];
                float sx_sq = intermediates[ii + 2];
                float sy_sq = intermediates[ii + 3];
                float sxy   = intermediates[ii + 4];

                float A   = 2.0f * mu_x * mu_y + SSIM_C1;
                float B   = 2.0f * sxy + SSIM_C2;
                float Cd  = mu_x * mu_x + mu_y * mu_y + SSIM_C1;
                float D   = sx_sq + sy_sq + SSIM_C2;
                float iCD = 1.0f / (Cd * D);

                float dmu  = 2.0f * B * (mu_x * Cd - A * mu_y) / (Cd * Cd * D);
                float dsyq = -A * B * iCD / D;
                float dsxy = 2.0f * A * iCD;

                f1 = dmu - 2.0f * mu_y * dsyq - mu_x * dsxy;
                f2 = 2.0f * dsyq;
                f3 = dsxy;
            }
            tg_f1[c][sy][sx] = f1;
            tg_f2[c][sy][sx] = f2;
            tg_f3[c][sy][sx] = f3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (px < W && py < H) {
        for (uint c = 0; c < 3; c++) {
            float h1 = 0, h2 = 0, h3 = 0;
            for (uint dx = 0; dx < SSIM_WIN; dx++) {
                float w = GAUSS_1D[SSIM_WIN - 1 - dx];
                h1 += w * tg_f1[c][lid.y][lid.x + dx];
                h2 += w * tg_f2[c][lid.y][lid.x + dx];
                h3 += w * tg_f3[c][lid.y][lid.x + dx];
            }
            uint out = (py * W + px) * 15 + c * 5;
            ssim_h_buf[out + 0] = h1;
            ssim_h_buf[out + 1] = h2;
            ssim_h_buf[out + 2] = h3;
        }
    }
}

// Backward pass 2: vertical convolution + combine to produce v_rendered.
// Output: v_rendered (H, W, 3)
kernel void ssim_v_bwd_kernel(
    constant float* rendered,       // (H, W, 3)
    constant uchar* gt,             // (H, W, 3) — uint8, cast to float on read
    constant float* ssim_h_buf,     // (H, W, 15)
    constant uint2& img_size,       // (W, H)
    constant float& ssim_weight,
    constant float& inv_n,          // 1.0 / (unmasked_pixels * 3)
    device float* v_rendered,       // (H, W, 3)
    device atomic_uint* nan_counts, // slot 6: nonfinite loss-gradient pixels (sanitized to 0)
    constant uchar* mask,           // (H, W) training mask, 255=use 0=ignore; read only when has_mask
    constant int& has_mask,
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint tr [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint W = img_size.x;
    const uint H = img_size.y;
    const uint px = gid.x;
    const uint py = gid.y;
    const int base_gx = (int)(tgid.x * SSIM_TG);
    const int base_gy = (int)(tgid.y * SSIM_TG) - SSIM_HALF_WIN;
    constexpr uint TILE_H = SSIM_TG + 2 * SSIM_HALF_WIN;  // 26
    constexpr uint TILE_PIXELS = TILE_H * SSIM_TG;         // 416

    // Load all 3 channels at once: 9 × 26×16 × 4B = 14.6KB
    threadgroup float tg_h1[3][TILE_H][SSIM_TG];
    threadgroup float tg_h2[3][TILE_H][SSIM_TG];
    threadgroup float tg_h3[3][TILE_H][SSIM_TG];

    for (uint c = 0; c < 3; c++) {
        for (uint i = tr; i < TILE_PIXELS; i += SSIM_TG * SSIM_TG) {
            uint sy = i / SSIM_TG;
            uint sx = i % SSIM_TG;
            int gy = base_gy + (int)sy;
            int gx = base_gx + (int)sx;
            float v1 = 0, v2 = 0, v3 = 0;
            if (gx >= 0 && gx < (int)W && gy >= 0 && gy < (int)H) {
                uint hp = (gy * W + gx) * 15 + c * 5;
                v1 = ssim_h_buf[hp + 0];
                v2 = ssim_h_buf[hp + 1];
                v3 = ssim_h_buf[hp + 2];
            }
            tg_h1[c][sy][sx] = v1;
            tg_h2[c][sy][sx] = v2;
            tg_h3[c][sy][sx] = v3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (px < W && py < H) {
        // Masked pixel: its own L1 gradient is dropped here; its SSIM-loss
        // contributions were already zeroed at the derivative fields in pass 2.
        // v_ssim below legitimately keeps gradients flowing FROM unmasked
        // neighbors' windows THROUGH this pixel's rendered value.
        float m_center = 1.0f;
        if (has_mask && mask[py * W + px] < 128) m_center = 0.0f;
        for (uint c = 0; c < 3; c++) {
            float conv_f1 = 0, conv_f2 = 0, conv_f3 = 0;
            for (uint dy = 0; dy < SSIM_WIN; dy++) {
                float w = GAUSS_1D[SSIM_WIN - 1 - dy];
                conv_f1 += w * tg_h1[c][lid.y + dy][lid.x];
                conv_f2 += w * tg_h2[c][lid.y + dy][lid.x];
                conv_f3 += w * tg_h3[c][lid.y + dy][lid.x];
            }

            float rend_val = rendered[(py * W + px) * 3 + c];
            float gt_val = (float)gt[(py * W + px) * 3 + c] * (1.0f/255.0f);

            float v_ssim = conv_f1 + rend_val * conv_f2 + gt_val * conv_f3;
            float v_l1 = m_center * ((gt_val > rend_val) ? -1.0f : ((gt_val < rend_val) ? 1.0f : 0.0f));

            float v_px = inv_n * (
                -ssim_weight * v_ssim + (1.0f - ssim_weight) * v_l1
            );
            // One nonfinite loss-gradient pixel poisons v_rgb+v_conic+v_xy+
            // v_opacity of EVERY gaussian blended at that pixel in the same
            // backward pass (the whole-class death signature). Sanitize to 0
            // (drop this pixel's contribution for one step) and count it.
            if (!finite_bits(v_px)) {
                atomic_fetch_add_explicit(nan_counts + 6, 1u, memory_order_relaxed);
                v_px = 0.0f;
            }
            v_rendered[(py * W + px) * 3 + c] = v_px;
        }
    }
}

// ============================================================
// MCMC Kernels: SGLD Noise Injection + Regularization
// ============================================================

// SGLD noise injection: perturb Gaussian positions by covariance-weighted noise.
// Implements: xyz += Σ @ (noise_lr * xyz_lr * op_weight * randn)
// where Σ = R @ diag(exp(s)²) @ R^T is the 3D covariance.
// Fill `noise` with N*3 standard-normal samples via Box-Muller over a PCG-hashed
// counter. Seed varies per iteration so successive calls give independent samples.
// Replaces the CPU std::mt19937 loop that previously cost ~10–50 ms/iter at 1M splats.
static inline uint pcg_hash32(uint seed, uint idx) {
    uint x = seed * 747796405u + idx * 2891336453u;
    x = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
    return (x >> 22) ^ x;
}
static inline float pcg_unit(uint h) {
    // Map to (0, 1): +0.5 keeps us off the log(0) edge for Box-Muller.
    return (float(h >> 9) + 0.5f) * (1.0f / float(1u << 23));
}
kernel void sgld_noise_gen_kernel(
    device float* noise   [[buffer(0)]],
    constant int& N       [[buffer(1)]],
    constant uint& seed   [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= (uint)N) return;
    uint base = idx * 4u;
    float u0 = pcg_unit(pcg_hash32(seed, base + 0u));
    float u1 = pcg_unit(pcg_hash32(seed, base + 1u));
    float u2 = pcg_unit(pcg_hash32(seed, base + 2u));
    float u3 = pcg_unit(pcg_hash32(seed, base + 3u));
    float r01 = sqrt(-2.0f * log(u0));
    float r23 = sqrt(-2.0f * log(u2));
    float ang01 = 6.283185307179586f * u1;
    float ang23 = 6.283185307179586f * u3;
    noise[idx*3 + 0] = r01 * cos(ang01);
    noise[idx*3 + 1] = r01 * sin(ang01);
    noise[idx*3 + 2] = r23 * cos(ang23);
}

kernel void sgld_noise_kernel(
    device float* means       [[buffer(0)]],   // [N, 3] positions to perturb
    constant float* scales    [[buffer(1)]],   // [N, 3] log-scale
    constant float* quats     [[buffer(2)]],   // [N, 4] quaternions
    constant float* opacities [[buffer(3)]],   // [N, 1] logit-opacity
    constant float* noise     [[buffer(4)]],   // [N, 3] randn samples (CPU-generated)
    constant int& N           [[buffer(5)]],
    constant float& noise_lr  [[buffer(6)]],
    constant float& xyz_lr    [[buffer(7)]],   // current position learning rate
    constant float& max_disp  [[buffer(8)]],   // per-step displacement cap (scene-relative)
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= (uint)N) return;

    // 1. Opacity weight: reference MCMC applies noise only to near-dead Gaussians.
    // op_sigmoid(1 - sigmoid(opacity), k=100, x0=0.995):
    //   opacity < 0.005 → weight ≈ 0.5 (noise applied)
    //   opacity > 0.01  → weight ≈ 0   (no noise, converging surface)
    float op_sig = 1.0f / (1.0f + exp(-opacities[idx]));
    float weight = 1.0f / (1.0f + exp(-100.0f * ((1.0f - op_sig) - 0.995f)));

    // 2. Scale noise
    float noise_scale = noise_lr * xyz_lr * weight;
    float n0 = noise[idx*3]   * noise_scale;
    float n1 = noise[idx*3+1] * noise_scale;
    float n2 = noise[idx*3+2] * noise_scale;

    // 3. Build rotation matrix from quaternion (normalize first)
    // Epsilon floor: a zeroed quaternion would divide by 0 → NaN displacement.
    float qw = quats[idx*4], qx = quats[idx*4+1], qy = quats[idx*4+2], qz = quats[idx*4+3];
    float qlen = sqrt(max(qw*qw + qx*qx + qy*qy + qz*qz, 1e-8f));
    qw /= qlen; qx /= qlen; qy /= qlen; qz /= qlen;

    // Clamp log-scales (see exp_scale_clamped): s² noise amplification must stay
    // finite — belt for the finite_bits containment below.
    float sx = exp(clamp(scales[idx*3],   -15.0f, 15.0f)),
          sy = exp(clamp(scales[idx*3+1], -15.0f, 15.0f)),
          sz = exp(clamp(scales[idx*3+2], -15.0f, 15.0f));

    // Σ @ noise = R @ diag(s²) @ R^T @ noise
    // Step A: R^T @ noise
    float rt0 = (1-2*(qy*qy+qz*qz))*n0 + 2*(qx*qy+qw*qz)*n1 + 2*(qx*qz-qw*qy)*n2;
    float rt1 = 2*(qx*qy-qw*qz)*n0 + (1-2*(qx*qx+qz*qz))*n1 + 2*(qy*qz+qw*qx)*n2;
    float rt2 = 2*(qx*qz+qw*qy)*n0 + 2*(qy*qz-qw*qx)*n1 + (1-2*(qx*qx+qy*qy))*n2;

    // Step B: diag(s²) @ result
    rt0 *= sx * sx;
    rt1 *= sy * sy;
    rt2 *= sz * sz;

    // Step C: R @ result
    float v0 = (1-2*(qy*qy+qz*qz))*rt0 + 2*(qx*qy-qw*qz)*rt1 + 2*(qx*qz+qw*qy)*rt2;
    float v1 = 2*(qx*qy+qw*qz)*rt0 + (1-2*(qx*qx+qz*qz))*rt1 + 2*(qy*qz-qw*qx)*rt2;
    float v2 = 2*(qx*qz-qw*qy)*rt0 + 2*(qy*qz+qw*qx)*rt1 + (1-2*(qx*qx+qy*qy))*rt2;

    // 4. Bound the displacement and reject non-finite values.
    //    The Σ-weighted noise is quadratic in splat scale (diag(s²)): a near-dead
    //    Gaussian with an inflated scale (common on sparse-SfM / low-density scenes)
    //    would otherwise random-walk its position toward ±∞ over many steps, going
    //    NaN and producing the floaters/PSNR-collapse measured on the bicycle scene
    //    (4.3% non-finite Gaussians vs 0.0% on dense scenes). max_disp is computed on
    //    the CPU relative to the scene's cull_radius, so the bound is correct under
    //    any normalization (no scene bounding box is needed inside the kernel).
    if (!finite_bits(v0) || !finite_bits(v1) || !finite_bits(v2)) return;
    float len2 = v0*v0 + v1*v1 + v2*v2;
    if (!finite_bits(len2)) return;           // s² overflowed — skip this perturbation
    if (len2 > max_disp * max_disp) {
        float inv = max_disp / sqrt(len2);
        v0 *= inv; v1 *= inv; v2 *= inv;
    }

    // 5. Add to position
    means[idx*3]   += v0;
    means[idx*3+1] += v1;
    means[idx*3+2] += v2;
}

// MCMC reg-parity (TRUE routing): add the regularizer's gradient to the photometric
// gradient buffers BEFORE fused Adam, exactly like reference 3dgs-mcmc's
//   loss += op_reg * |sigmoid(op)|.mean() + sc_reg * |exp(s)|.mean()
// Per-element grads (torch mean() normalization): op_reg*sig*(1-sig)/N and
// sc_reg*exp(s)/(3N). Adam's scale-invariance then gives never-rendered Gaussians
// (photometric grad exactly 0) a near-full-LR death march: with eps=1e-8 they cross
// the 0.005 death threshold in ~500 steps at N=1M — junk is mortal again. Trained
// Gaussians are unaffected to first order (photometric grads dominate the tiny /N term).
// Visibility duty-cycle correction (measured necessity, room 360-rig A/B 2026-08-01):
// reference semantics assume dense per-step visibility (each image sees ~half the
// scene). In sparse-visibility captures (360 crop rigs: ~7% of the scene per image) a
// LIVE Gaussian takes ~12 Adam-normalized reg-down steps per photometric step → mass
// opacity starvation (population median crashed to 0.008 in 3k steps), quality loss,
// and unbounded blend-depth/pace growth. Correction: currently-VISIBLE Gaussians
// (radii > 0 this view) get full reg — 1:1 tension with their photometric gradient;
// invisible ones get reg × invis_scale, where invis_scale = the scene's visibility
// duty cycle f = M̄/nImages (measured by tools/metrics/cap_formula.py; 1.0 = exact
// reference behavior). Never-rendered junk still dies in ~500/f steps.
kernel void mcmc_reg_grad_kernel(
    device const float* opacities [[buffer(0)]],  // [N] logit-opacity (params)
    device const float* scales    [[buffer(1)]],  // [N,3] log-scale (params)
    device float* v_opacity       [[buffer(2)]],  // [N] opacity grad (+=)
    device float* v_scale         [[buffer(3)]],  // [N,3] scale grad (+=)
    constant int& N               [[buffer(4)]],
    constant float& op_reg        [[buffer(5)]],
    constant float& sc_reg        [[buffer(6)]],
    device const int* radii       [[buffer(7)]],  // [N] projected radius this view (0 = invisible)
    constant float& invis_scale   [[buffer(8)]],  // reg for TRAINED Gaussians (1.0 = reference, 0.0 = junk-only)
    device const float* v_dc_sq   [[buffer(9)]],  // [N,3] features_dc Adam exp_avg_sq: sum==0 ⟺ never effectively rendered
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= (uint)N) return;
    // Duty rule (4th iteration — each prior discriminator was falsified by a measured
    // room 360-rig A/B): junk-mortality-only reg. "Junk" = never EFFECTIVELY rendered,
    // detected by the DC-color Adam moments, which (a) reg never writes — unpoisonable
    // (the opacity-moment variant self-poisoned), and (b) every Gaussian that
    // contributes any alpha to any pixel receives — unlike quat moments, which are
    // IDENTICALLY zero for isotropic Gaussians (rotating a sphere changes nothing), so
    // the quat variant permanently branded every still-isotropic seed/clone as junk
    // and crushed the population (median 0.5 → 0.0075-0.010). Never-rendered slots get
    // full reg (Adam-normalized death — mortality proven, 49.3%→0.0003% frozen);
    // trained Gaussians get reg × invis_scale (0.0 = none, the project's historically
    // healthy operating mode; 1.0 = reference semantics). Host additionally gates reg
    // to step ≥ growth-start (junk cannot exist before cloning; early Adam bias
    // correction amplifies steps ~10× and crushed ungated seeds).
    float vdc = v_dc_sq[idx * 3] + v_dc_sq[idx * 3 + 1] + v_dc_sq[idx * 3 + 2];
    float duty = (vdc == 0.0f) ? 1.0f : invis_scale;
    (void)radii;
    float invN = duty / (float)N;
    float sig = 1.0f / (1.0f + exp(-opacities[idx]));
    v_opacity[idx] += op_reg * sig * (1.0f - sig) * invN;
    float inv3N = invN * (1.0f / 3.0f);
    for (int i = 0; i < 3; i++) {
        float s = scales[idx*3 + i];
        // Clamp the exp input (an overflowed exp would poison the Adam state).
        v_scale[idx*3 + i] += sc_reg * exp(clamp(s, -15.0f, 15.0f)) * inv3N;
    }
}

// LEGACY post-Adam nudge (superseded by mcmc_reg_grad_kernel above; kept for ABI/PSO
// stability, no longer dispatched from the training loop).
// Equivalent to one SGD step on: loss_reg = opacity_reg * |sigmoid(op)| + scale_reg * |exp(s)|
// Gradients: d/d_logit(sigmoid(x)) = sigmoid(x)*(1-sigmoid(x)),  d/d_log_s(exp(s)) = exp(s)
kernel void mcmc_regularization_kernel(
    device float* opacities   [[buffer(0)]],   // [N, 1] logit-opacity
    device float* scales      [[buffer(1)]],   // [N, 3] log-scale
    constant int& N           [[buffer(2)]],
    constant float& op_lr     [[buffer(3)]],   // opacity Adam LR (adam_lr[5])
    constant float& op_reg    [[buffer(4)]],   // opacity regularization weight
    constant float& sc_reg    [[buffer(5)]],   // scale regularization weight
    constant float& sc_lr     [[buffer(6)]],   // scale Adam LR (adam_lr[1])
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= (uint)N) return;

    // Opacity regularization: nudge toward lower opacity
    float op = opacities[idx];
    float sig = 1.0f / (1.0f + exp(-op));
    opacities[idx] -= op_lr * op_reg * sig * (1.0f - sig);

    // Scale regularization: nudge toward smaller scale.
    // Clamp the exp input: this writes straight back into the parameter, so an
    // overflowed exp(s) would turn the scale -Inf permanently (NaN epidemic seed).
    for (int i = 0; i < 3; i++) {
        float s = scales[idx*3 + i];
        scales[idx*3 + i] -= sc_lr * sc_reg * exp(clamp(s, -15.0f, 15.0f));
    }
}


// ============================================================================
// KineticGS avatar path (kgs_*): canonical Gaussians + linear blend skinning.
// Separate kernels; the static 3DGS path above is untouched.
// Bones: [J, 12] row-major 3x4 matrices M_j = G_j(t) * B_j (contract §8).
// Skin: 4 (index, weight) slots per Gaussian; unused slots have weight 0.
// cov6 layout everywhere: (xx, xy, xz, yy, yz, zz). Gradients w.r.t. cov6 use
// the msplat convention: off-diagonal entries carry dL/dS_ij + dL/dS_ji.
// ============================================================================

inline void kgs_blend(uint idx, constant int* skin_idx, constant float* skin_w,
                      constant float* bones, thread float3x3 &A, thread float3 &b) {
    A = float3x3(0.f);
    b = float3(0.f);
    for (uint k = 0; k < 4; ++k) {
        float w = skin_w[4 * idx + k];
        if (w == 0.f) continue;
        constant float* m = bones + 12 * skin_idx[4 * idx + k];
        // Metal float3x3 is column-major: columns are (m0,m4,m8), (m1,m5,m9), (m2,m6,m10)
        A += w * float3x3(float3(m[0], m[4], m[8]), float3(m[1], m[5], m[9]), float3(m[2], m[6], m[10]));
        b += w * float3(m[3], m[7], m[11]);
    }
}

inline float3x3 kgs_cov6_to_mat(thread const float* c) {
    return float3x3(float3(c[0], c[1], c[2]), float3(c[1], c[3], c[4]), float3(c[2], c[4], c[5]));
}

kernel void kgs_lbs_forward_kernel(
    constant uint& num_points,
    constant float* means,      // [N,3] canonical
    constant float* scales,     // [N,3] log scale
    constant float* quats,      // [N,4] (w,x,y,z), unnormalized
    constant int* skin_idx,     // [N,4]
    constant float* skin_w,     // [N,4]
    constant float* bones,      // [J,12]
    device float* means_out,    // [N,3] posed
    device float* cov_out,      // [N,6] posed
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= num_points) return;
    float3x3 A; float3 b;
    kgs_blend(idx, skin_idx, skin_w, bones, A, b);
    float3 mu = read_packed_float3(means, idx);
    write_packed_float3(means_out, idx, A * mu + b);
    float c[6];
    scale_rot_to_cov3d(exp_scale_clamped(read_packed_float3(scales, idx)), 1.f, read_packed_float4(quats, idx), c);
    float3x3 Vp = A * kgs_cov6_to_mat(c) * transpose(A);
    cov_out[6 * idx + 0] = Vp[0][0];
    cov_out[6 * idx + 1] = Vp[1][0];
    cov_out[6 * idx + 2] = Vp[2][0];
    cov_out[6 * idx + 3] = Vp[1][1];
    cov_out[6 * idx + 4] = Vp[2][1];
    cov_out[6 * idx + 5] = Vp[2][2];
}

kernel void kgs_lbs_backward_kernel(
    constant uint& num_points,
    constant float* means,
    constant float* scales,
    constant float* quats,
    constant int* skin_idx,
    constant float* skin_w,
    constant float* bones,
    constant float* v_means_posed,  // [N,3]
    constant float* v_cov_posed,    // [N,6] msplat off-diagonal convention
    device float* v_means,          // [N,3] canonical
    device float* v_scales,         // [N,3] w.r.t. log scale
    device float* v_quats,          // [N,4] w.r.t. raw (unnormalized) quaternion
    device atomic_float* v_bones,   // [J,12], accumulated; only when bone_grads != 0
    constant uint& bone_grads,
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= num_points) return;
    float3x3 A; float3 b;
    kgs_blend(idx, skin_idx, skin_w, bones, A, b);
    float3 mu = read_packed_float3(means, idx);
    float3 log_s = read_packed_float3(scales, idx);
    float3 s = exp_scale_clamped(log_s);
    float4 q = read_packed_float4(quats, idx);

    float3 vmp = read_packed_float3(v_means_posed, idx);
    float g[6];
    for (int k = 0; k < 6; ++k) g[k] = v_cov_posed[6 * idx + k];
    if (!(finite_bits3(vmp) && finite_bits3(float3(g[0], g[1], g[2])) && finite_bits3(float3(g[3], g[4], g[5])))) {
        write_packed_float3(v_means, idx, float3(0.f));
        write_packed_float3(v_scales, idx, float3(0.f));
        write_packed_float4(v_quats, idx, float4(0.f));
        return;
    }
    // G: symmetric matrix with dL = <G, dS'> for symmetric dS'
    float3x3 G = float3x3(float3(g[0], 0.5f * g[1], 0.5f * g[2]),
                          float3(0.5f * g[1], g[3], 0.5f * g[4]),
                          float3(0.5f * g[2], 0.5f * g[4], g[5]));

    write_packed_float3(v_means, idx, transpose(A) * vmp);

    float3x3 Gc = transpose(A) * G * A;   // dL/dS (canonical), symmetric
    float vc[6] = {Gc[0][0], 2.f * Gc[1][0], 2.f * Gc[2][0], Gc[1][1], 2.f * Gc[2][1], Gc[2][2]};
    scale_rot_to_cov3d_vjp(s, 1.f, q, vc, &(v_scales[3 * idx]), &(v_quats[4 * idx]));
    // d/d(log s) = d/ds * s. At the clamp of exp_scale_clamped the gradient that pushes further out is dropped
    // (projected gradient): treating the clamp as identity let Adam drive log-scales to -350 with no way back.
    for (int k = 0; k < 3; ++k) {
        float gk = v_scales[3 * idx + k] * s[k];
        if ((log_s[k] <= -15.f && gk > 0.f) || (log_s[k] >= 15.f && gk < 0.f)) gk = 0.f;
        v_scales[3 * idx + k] = gk;
    }
    // scale_rot_to_cov3d_vjp differentiates w.r.t. the normalized quaternion q̂;
    // chain through q̂ = q/|q|: dL/dq = (I − q̂ q̂ᵀ) dL/dq̂ / |q|
    float qn2 = max(dot(q, q), 1e-8f);
    float rq = rsqrt(qn2);
    float4 qh = q * rq;
    float4 gq = float4(v_quats[4 * idx], v_quats[4 * idx + 1], v_quats[4 * idx + 2], v_quats[4 * idx + 3]);
    write_packed_float4(v_quats, idx, (gq - dot(gq, qh) * qh) * rq);

    if (bone_grads == 0) return;
    float c[6];
    scale_rot_to_cov3d(s, 1.f, q, c);
    float3x3 V = kgs_cov6_to_mat(c);
    // dL/dA = v_mu' muᵀ + 2 G A V ; dL/db = v_mu'
    float3x3 vA = float3x3(vmp * mu.x, vmp * mu.y, vmp * mu.z) + 2.f * (G * A * V);
    for (uint k = 0; k < 4; ++k) {
        float w = skin_w[4 * idx + k];
        if (w == 0.f) continue;
        device atomic_float* vb = v_bones + 12 * skin_idx[4 * idx + k];
        for (int r = 0; r < 3; ++r) {
            atomic_fetch_add_explicit(vb + 4 * r + 0, w * vA[0][r], memory_order_relaxed);
            atomic_fetch_add_explicit(vb + 4 * r + 1, w * vA[1][r], memory_order_relaxed);
            atomic_fetch_add_explicit(vb + 4 * r + 2, w * vA[2][r], memory_order_relaxed);
            atomic_fetch_add_explicit(vb + 4 * r + 3, w * vmp[r], memory_order_relaxed);
        }
    }
}

// Projection with a precomputed world covariance. color_mode 0: SH colors (raw,
// the rasterizer adds 0.5 and clamps). color_mode 1: auxiliary pass, raw colors
// chosen so the rasterized pixel is (sum w z / depth_scale, alpha, 0) with a
// zero background.
kernel void kgs_project_cov_forward_kernel(
    constant int& num_points,
    constant float* means3d,     // [N,3] posed (world)
    constant float* cov3d,       // [N,6] posed (world)
    constant float* viewmat,
    constant float* projmat,
    constant float4& intrins,
    constant uint2& img_size,
    constant uint3& tile_bounds,
    constant float& clip_thresh,
    device float* xys,
    device float* depths,
    device int* radii,
    device float* conics,
    device int32_t* num_tiles_hit,
    constant uint& degree,
    constant uint& degrees_to_use,
    constant float3& cam_pos,
    constant float* features_dc,
    constant float* features_rest,
    device float* colors,
    device float* aabb,
    constant uint& color_mode,
    constant float& depth_scale,
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= (uint)num_points) return;
    radii[idx] = 0;
    num_tiles_hit[idx] = 0;

    float3 p_world = read_packed_float3(means3d, idx);
    float3 p_view;
    if (clip_near_plane(p_world, viewmat, p_view, clip_thresh)) return;

    float c[6];
    for (int k = 0; k < 6; ++k) c[k] = cov3d[6 * idx + k];
    float fx = intrins.x, fy = intrins.y, cx = intrins.z, cy = intrins.w;
    float tan_fovx = 0.5f * img_size.x / fx;
    float tan_fovy = 0.5f * img_size.y / fy;
    float3 cov2d = project_cov3d_ewa(c, viewmat, fx, fy, tan_fovx, tan_fovy, p_view);

    float3 conic;
    float radius;
    if (!compute_cov2d_bounds(cov2d, conic, radius)) return;

    float2 center = project_pix(projmat, p_world, img_size, {cx, cy});
    float aabb_x = ceil(3.0f * sqrt(cov2d.x));
    float aabb_y = ceil(3.0f * sqrt(cov2d.z));
    uint2 tile_min, tile_max;
    get_tile_bbox(center, float2(aabb_x, aabb_y), (int3)tile_bounds, tile_min, tile_max);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) return;

    float3 rgb;
    if (color_mode == 0) {
        float3 viewdir = normalize(p_world - cam_pos);
        uint num_bases = num_sh_bases(degree);
        sh_coeffs_to_color(degrees_to_use, viewdir, &(features_dc[3 * idx]),
                           &(features_rest[(num_bases - 1) * 3 * idx]), &(colors[3 * idx]));
        rgb = read_packed_float3(colors, idx);
    } else {
        rgb = float3(p_view.z / depth_scale - 0.5f, 0.5f, -0.5f);
        write_packed_float3(colors, idx, rgb);
    }
    if (!(finite_bits(center.x) && finite_bits(center.y) && finite_bits(p_view.z) &&
          finite_bits(aabb_x) && finite_bits(aabb_y) && finite_bits3(conic) && finite_bits3(rgb))) {
        return;  // culled for this step (radii stays 0)
    }
    write_packed_float3(conics, idx, conic);
    num_tiles_hit[idx] = tile_area;
    depths[idx] = p_view.z;
    radii[idx] = (int)radius;
    write_packed_float2(xys, idx, center);
    aabb[idx * 2] = aabb_x;
    aabb[idx * 2 + 1] = aabb_y;
}

// Backward of kgs_project_cov_forward_kernel. v_xy / v_conic hold the summed
// rasterizer gradients of all passes of this step (geometry is identical across
// passes). v_colors_rgb comes from the SH pass, v_colors_aux from the aux pass.
// Writes (does not accumulate) v_means_posed, v_cov_posed, v_features_*; the
// caller zero-fills them so culled Gaussians read 0.
// Exact VJP of project_pix: pix = ndc2pix(h.xy / (h.w + 1e-6)), h = P [p; 1].
// (project_pix_vjp above drops the h.w row, i.e. the depth dependence of the
// projected centre; Codex 2026-11-09. The static path keeps its helper unchanged.)
inline float3 kgs_project_pix_vjp(constant float *P, const float3 p, const uint2 img_size, const float2 v_xy) {
    float4 h = transform_4x4(P, p);
    float rw = 1.f / (h.w + 1e-6f);
    float ax = 0.5f * img_size.x * v_xy.x, ay = 0.5f * img_size.y * v_xy.y;
    float4 hb = float4(ax * rw, ay * rw, 0.f, -(ax * h.x + ay * h.y) * rw * rw);
    return float3(P[0] * hb.x + P[4] * hb.y + P[8] * hb.z + P[12] * hb.w,
                  P[1] * hb.x + P[5] * hb.y + P[9] * hb.z + P[13] * hb.w,
                  P[2] * hb.x + P[6] * hb.y + P[10] * hb.z + P[14] * hb.w);
}

kernel void kgs_project_cov_backward_kernel(
    constant int& num_points,
    constant float* means3d,
    constant float* cov3d,
    constant float* viewmat,
    constant float* projmat,
    constant float4& intrins,
    constant uint2& img_size,
    constant int* radii,
    constant float* conics,
    constant float* v_xy,
    constant float* v_conic,
    constant uint& degree,
    constant uint& degrees_to_use,
    constant float3& cam_pos,
    constant float* v_colors_rgb,
    constant float* v_colors_aux,
    constant float& depth_scale,
    device float* v_means_posed,
    device float* v_cov_posed,
    device float* v_features_dc,
    device float* v_features_rest,
    constant float* features_rest,   // current SH rest coefficients [N, K, 3] (view-direction term)
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= (uint)num_points || radii[idx] <= 0) return;
    float3 p_world = read_packed_float3(means3d, idx);
    float fx = intrins.x, fy = intrins.y;

    float3 vm = kgs_project_pix_vjp(projmat, p_world, img_size, read_packed_float2(v_xy, idx));
    // aux pass: raw color x = z / depth_scale − 0.5, z = viewmat row 2 · p + t
    float v_z = v_colors_aux[3 * idx] / depth_scale;
    if (finite_bits(v_z)) vm += float3(viewmat[8], viewmat[9], viewmat[10]) * v_z;
    write_packed_float3(v_means_posed, idx, vm);

    float v_cov2d[3];
    cov2d_to_conic_vjp(read_packed_float3(conics, idx), read_packed_float3(v_conic, idx), v_cov2d);
    float c[6];
    for (int k = 0; k < 6; ++k) c[k] = cov3d[6 * idx + k];
    float tan_fovx = 0.5f * (float)img_size.x / fx;
    float tan_fovy = 0.5f * (float)img_size.y / fy;
    float3 p_view = transform_4x3(viewmat, p_world);
    float vc[6];
    project_cov3d_ewa_vjp(c, viewmat, fx, fy, tan_fovx, tan_fovy,
                          float3(v_cov2d[0], v_cov2d[1], v_cov2d[2]),
                          &(v_means_posed[3 * idx]), vc, p_view);
    for (int k = 0; k < 6; ++k) v_cov_posed[6 * idx + k] = vc[k];

    float3 vcol = read_packed_float3(v_colors_rgb, idx);
    if (!finite_bits3(vcol)) return;
    uint num_bases = num_sh_bases(degree);
    uint rest = (num_bases - 1) * 3 * idx;
    for (int ch = 0; ch < 3; ++ch) v_features_dc[3 * idx + ch] = SH_C0 * vcol[ch];
    if (degrees_to_use < 1) return;
    float3 d = normalize(p_world - cam_pos);
    float x = d.x, y = d.y, z = d.z;
    float xx = x * x, xy = x * y, xz = x * z, yy = y * y, yz = y * z, zz = z * z;
    float basis[15] = {
        -SH_C1 * y, SH_C1 * z, -SH_C1 * x,
        SH_C2[0] * xy, SH_C2[1] * yz, SH_C2[2] * (2.f * zz - xx - yy), SH_C2[3] * xz, SH_C2[4] * (xx - yy),
        SH_C3[0] * y * (3.f * xx - yy), SH_C3[1] * xy * z, SH_C3[2] * y * (4.f * zz - xx - yy),
        SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy), SH_C3[4] * x * (4.f * zz - xx - yy),
        SH_C3[5] * z * (xx - yy), SH_C3[6] * x * (xx - 3.f * yy)};
    uint nb = degrees_to_use >= 3 ? 15 : (degrees_to_use == 2 ? 8 : 3);
    nb = min(nb, num_bases - 1);
    for (uint bb = 0; bb < nb; ++bb)
        for (int ch = 0; ch < 3; ++ch) v_features_rest[rest + bb * 3 + ch] = basis[bb] * vcol[ch];
    // d(colour)/d(position) through the view direction (v_means_posed already holds the other terms)
    float wb[15];
    for (uint bb = 0; bb < nb; ++bb)
        wb[bb] = vcol.x * features_rest[rest + bb * 3] + vcol.y * features_rest[rest + bb * 3 + 1] +
                 vcol.z * features_rest[rest + bb * 3 + 2];
    float3 vsh = sh_view_dir_vjp_pos(nb, p_world - cam_pos, wb);
    if (finite_bits3(vsh)) write_packed_float3(v_means_posed, idx, read_packed_float3(v_means_posed, idx) + vsh);
}
