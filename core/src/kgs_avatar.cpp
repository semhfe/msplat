#include <cstdlib>
// KineticGS avatar trainer: canonical Gaussians + LBS, trained from one fixed
// Kinect view per frame (contract §9) with masked RGB, alpha and depth losses.
#include "kgs_avatar.hpp"
#include "msplat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace kgs {

static double urand(uint64_t &s) {  // splitmix64 → [0,1)
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (z >> 11) * (1.0 / 9007199254740992.0);
}
static double nrand(uint64_t &s) {
    double u = std::max(urand(s), 1e-12), v = urand(s);
    return std::sqrt(-2 * std::log(u)) * std::cos(2 * M_PI * v);
}

static MTensor gpuCopy(const void *src, std::vector<int64_t> shape, DType dt) {
    MTensor t = gpu_empty(std::move(shape), dt);
    memcpy(t.data_ptr(), src, t.nbytes());
    return t;
}

Trainer::Trainer(const Skeleton &s, const Gaussians &init, const KgsView &v, const TrainConfig &c)
    : skel(s), view(v), cfg(c) {
    rng = cfg.seed;
    rng_frames = cfg.seed ^ 0x5DEECE66DULL;
    upload(init);
    bones_gpu = gpu_zeros({(int64_t)skel.J(), 12}, DType::Float32);
    bg_rgb = gpuCopy(cfg.bg, {3}, DType::Float32);
    float z[3] = {0, 0, 0};
    bg_zero = gpuCopy(z, {3}, DType::Float32);
    v_aux_img = gpu_zeros({view.height, view.width, 3}, DType::Float32);
}

void Trainer::upload(const Gaussians &g) {
    if (g.N <= 0) throw std::runtime_error("avatar has no Gaussians (all pruned or empty init)");
    msplat_gpu_sync();
    for (MTensor *t : {&means, &scales, &quats, &fdc, &frest, &opac, &skin_idx, &skin_w}) kgs_release(*t);
    for (int i = 0; i < 6; i++) { kgs_release(m_[i]); kgs_release(v_[i]); }
    N = (int)g.N;
    restBases = g.restBases;
    means = gpuCopy(g.means.data(), {N, 3}, DType::Float32);
    scales = gpuCopy(g.scales.data(), {N, 3}, DType::Float32);
    quats = gpuCopy(g.quats.data(), {N, 4}, DType::Float32);
    fdc = gpuCopy(g.f_dc.data(), {N, 3}, DType::Float32);
    // keep at least one rest basis so buffers are never empty
    std::vector<float> rest = g.f_rest;
    if (restBases == 0) { rest.assign((size_t)N * 3, 0.f); }
    frest = gpuCopy(rest.data(), {N, std::max(restBases, 1), 3}, DType::Float32);
    opac = gpuCopy(g.opacities.data(), {N}, DType::Float32);
    skin_idx = gpuCopy(g.skin_idx.data(), {N, 4}, DType::Int32);
    skin_w = gpuCopy(g.skin_w.data(), {N, 4}, DType::Float32);
    MTensor *p[6] = {&means, &scales, &quats, &fdc, &frest, &opac};
    for (int i = 0; i < 6; i++) {
        m_[i] = gpu_zeros(p[i]->shape(), DType::Float32);
        v_[i] = gpu_zeros(p[i]->shape(), DType::Float32);
    }
    allocWork();
    grad_accum.assign(N, 0.0);
    grad_count.assign(N, 0);
    max_radii.assign(N, 0);
}

void Trainer::allocWork() {
    for (MTensor *t : {&mp, &cp, &v_xy, &v_conic, &v_opac, &v_col_rgb, &v_col_aux, &v_mp, &v_cp, &v_dc, &v_rest,
                       &g_means, &g_scales, &g_quats}) kgs_release(*t);
    mp = gpu_zeros({N, 3}, DType::Float32);
    cp = gpu_zeros({N, 6}, DType::Float32);
    v_xy = gpu_zeros({N, 2}, DType::Float32);
    v_conic = gpu_zeros({N, 3}, DType::Float32);
    v_opac = gpu_zeros({N}, DType::Float32);
    v_col_rgb = gpu_zeros({N, 3}, DType::Float32);
    v_col_aux = gpu_zeros({N, 3}, DType::Float32);
    v_mp = gpu_zeros({N, 3}, DType::Float32);
    v_cp = gpu_zeros({N, 6}, DType::Float32);
    v_dc = gpu_zeros({N, 3}, DType::Float32);
    v_rest = gpu_zeros(frest.shape(), DType::Float32);
    g_means = gpu_zeros({N, 3}, DType::Float32);
    g_scales = gpu_zeros({N, 3}, DType::Float32);
    g_quats = gpu_zeros({N, 4}, DType::Float32);
}

static unsigned degreeOf(int restBases) {
    int b = restBases + 1;
    return b <= 1 ? 0 : b <= 4 ? 1 : b <= 9 ? 2 : 3;
}

void Trainer::setCam(const CamCPU &c) {  // GPU must be idle (after msplat_gpu_sync)
    view.fx = c.fx; view.fy = c.fy; view.cx = c.cx; view.cy = c.cy;
    memcpy(view.viewmat.data_ptr(), c.viewmat, sizeof(c.viewmat));
    memcpy(view.projmat.data_ptr(), c.projmat, sizeof(c.projmat));
    for (int i = 0; i < 3; i++) view.cam_pos[i] = c.cam_pos[i];
}

void Trainer::step(int it) {
    if (train_ids.empty()) throw std::runtime_error("no training frames");
    int fid;
    if (cfg.epoch_sampling) {
        if (epoch_pos >= epoch_order.size()) {
            epoch_order = train_ids;
            for (size_t i = epoch_order.size(); i > 1; i--)
                std::swap(epoch_order[i - 1], epoch_order[(size_t)(urand(rng_frames) * i) % i]);
            epoch_pos = 0;
        }
        fid = epoch_order[epoch_pos++];
    } else {
        fid = train_ids[(size_t)(urand(rng_frames) * train_ids.size()) % train_ids.size()];
    }
    if (loader) loader(fid, scratch);
    const Frame &F = loader ? scratch : frames[fid];
    if (F.has_cam) setCam(F.cam);
    const bool hasDepth = !F.depth.empty(), hasMask = !F.mask_cpu.empty();
    const int H = view.height, W = view.width;
    const unsigned deg = degreeOf(restBases);
    const unsigned degUse = std::min<unsigned>({deg, (unsigned)cfg.sh_degree, (unsigned)(it / std::max(1, cfg.sh_interval))});

    memcpy(bones_gpu.data_ptr(), F.bones.data(), F.bones.size() * sizeof(float));  // GPU idle here
    kgs_lbs_forward(N, means, scales, quats, skin_idx, skin_w, bones_gpu, mp, cp);
    for (MTensor *t : {&v_xy, &v_conic, &v_opac, &v_col_rgb, &v_col_aux, &v_mp, &v_cp, &v_dc, &v_rest})
        kgs_fill_zero(*t);

    // ---- aux pass: channel 0 = sum w z / zs, channel 1 = alpha ----
    MTensor &aux = kgs_avatar_forward(view, 1, N, mp, cp, opac, fdc, frest, deg, degUse, bg_zero, cfg.depth_scale);
    msplat_gpu_sync();
    {
        const float *a = aux.data<float>();
        float *g = v_aux_img.data<float>();
        memset(g, 0, v_aux_img.nbytes());
        const double inv_all = 1.0 / ((double)H * W);
        int64_t nd = 0;
        if (hasDepth) for (int i = 0; i < H * W; i++) nd += (F.mask_cpu[i] && F.depth[i] > 0) ? 1 : 0;
        const double inv_d = nd > 0 ? 1.0 / nd : 0.0;
        double lm = 0, ld = 0;
        for (int i = 0; i < H * W; i++) {
            const float alpha = a[3 * i + 1];
            if (hasMask) {
                const float m = F.mask_cpu[i] ? 1.f : 0.f;
                const float r = alpha - m;
                lm += std::fabs(r);
                g[3 * i + 1] = (float)(cfg.w_mask * inv_all * (r > 0 ? 1 : (r < 0 ? -1 : 0)));
            }
            if (hasDepth && F.mask_cpu[i] && F.depth[i] > 0 && alpha > 0.05f) {
                // normalized expected depth zbar = D / alpha, D = zs * channel0
                const double D = cfg.depth_scale * a[3 * i];
                const double zbar = D / alpha;
                const double rd = zbar - F.depth[i];
                ld += std::fabs(rd);
                const double sg = rd > 0 ? 1 : (rd < 0 ? -1 : 0);
                g[3 * i + 0] += (float)(cfg.w_depth * inv_d * sg * cfg.depth_scale / alpha);
                g[3 * i + 1] += (float)(-cfg.w_depth * inv_d * sg * D / ((double)alpha * alpha));
            }
        }
        lastAux = cfg.w_mask * lm * inv_all + cfg.w_depth * ld * inv_d;
    }
    kgs_raster_backward(bg_zero, v_aux_img, v_xy, v_conic, v_col_aux, v_opac);

    // ---- RGB pass ----
    MTensor gt = F.gt, mask = F.mask;
    kgs_avatar_forward(view, 0, N, mp, cp, opac, fdc, frest, deg, degUse, bg_rgb, cfg.depth_scale);
    const bool full = cfg.rgb_full || !hasMask;
    kgs_rgb_loss(gt, mask, full ? 0 : 1, cfg.ssim_weight,
                 1.0f / (float)((full ? (int64_t)H * W : std::max<int64_t>(F.mask_count, 1)) * 3));
    kgs_raster_backward(bg_rgb, kgs_rgb_v_rendered(), v_xy, v_conic, v_col_rgb, v_opac);

    // ---- geometry backward ----
    kgs_project_backward(view, N, mp, cp, frest, deg, degUse, v_xy, v_conic, v_col_rgb, v_col_aux, cfg.depth_scale,
                         v_mp, v_cp, v_dc, v_rest);
    if (on_bone_grad) {
        if (v_bones.numel() == 0) v_bones = gpu_zeros({(int64_t)skel.J(), 12}, DType::Float32);
        kgs_fill_zero(v_bones);
    }
    kgs_lbs_backward(N, means, scales, quats, skin_idx, skin_w, bones_gpu, v_mp, v_cp, g_means, g_scales, g_quats,
                     on_bone_grad ? &v_bones : nullptr);
    if (on_bone_grad) {
        msplat_gpu_sync();
        on_bone_grad(fid, v_bones.data<float>());
    }

    // ---- triangle-local regularisers (face path): hinge^2 on local position and local scale ----
    lastReg = 0;
    if ((cfg.w_pos > 0 || cfg.w_scale > 0) && !tri_k0.empty()) {
        msplat_gpu_sync();
        const float *mu = means.data<float>(), *ls = scales.data<float>();
        const int32_t *si = skin_idx.data<int32_t>();
        float *gm = g_means.data<float>(), *gs = g_scales.data<float>();
        // Soft box per Gaussian, summed (not a mean): L = w_pos·Σ_i max(|u_i| − pos_thresh, 0)^2
        //                                               + w_scale·Σ_i Σ_c max(s_ic/k0 − scale_thresh, 0)^2,
        // u = (μ − c0)/k0 in rest space. lastReg is exactly the L whose gradient is added below.
        double sum = 0;
        if (cfg.reg_ga) {
            const int32_t *rad = kgs_last_radii().data<int32_t>();
            int nv = 0;
            for (int i = 0; i < N; i++) nv += rad[i] > 0;
            const double inv = 1.0 / std::max(nv, 1);
            for (int i = 0; i < N; i++) {
                if (rad[i] <= 0) continue;
                const int b = si[4 * i];
                const double ik = 1.0 / tri_k0[b];
                if (cfg.w_pos > 0) {
                    double d[3], len = 0;
                    for (int c = 0; c < 3; c++) { d[c] = (mu[3 * i + c] - tri_c0[3 * b + c]) * ik; len += d[c] * d[c]; }
                    len = std::sqrt(len);
                    if (len > cfg.pos_thresh) {
                        sum += cfg.w_pos * inv * (len - cfg.pos_thresh);
                        for (int c = 0; c < 3; c++) gm[3 * i + c] += (float)(cfg.w_pos * inv * (d[c] / len) * ik);
                    }
                }
                if (cfg.w_scale > 0) {
                    double sc[3], r[3], n2 = 0;
                    for (int c = 0; c < 3; c++) {
                        sc[c] = std::exp((double)ls[3 * i + c]) * ik;
                        r[c] = std::max(sc[c] - cfg.scale_thresh, 0.0);
                        n2 += r[c] * r[c];
                    }
                    if (n2 > 0) {
                        const double n = std::sqrt(n2);
                        sum += cfg.w_scale * inv * n;
                        for (int c = 0; c < 3; c++) gs[3 * i + c] += (float)(cfg.w_scale * inv * (r[c] / n) * sc[c]);
                    }
                }
            }
        } else
        for (int i = 0; i < N; i++) {
            const int b = si[4 * i];
            const double ik = 1.0 / tri_k0[b];
            if (cfg.w_pos > 0) {
                double d[3], len = 0;
                for (int c = 0; c < 3; c++) { d[c] = (mu[3 * i + c] - tri_c0[3 * b + c]) * ik; len += d[c] * d[c]; }
                len = std::sqrt(len);
                const double ex = len - cfg.pos_thresh;
                if (ex > 0) {
                    sum += cfg.w_pos * ex * ex;
                    for (int c = 0; c < 3; c++) gm[3 * i + c] += (float)(cfg.w_pos * 2 * ex * (d[c] / len) * ik);
                }
            }
            if (cfg.w_scale > 0)
                for (int c = 0; c < 3; c++) {
                    const double sc = std::exp((double)ls[3 * i + c]) * ik, ex = sc - cfg.scale_thresh;
                    if (ex > 0) { sum += cfg.w_scale * ex * ex; gs[3 * i + c] += (float)(cfg.w_scale * 2 * ex * sc); }
                }
        }
        lastReg = sum;
    }

    // ---- Adam ----
    adam_t++;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
    const float bc1 = 1.f - std::pow(b1, (float)adam_t), bc2s = std::sqrt(1.f - std::pow(b2, (float)adam_t));
    const float tfrac = std::min(1.f, (float)it / (float)std::max(1, cfg.iters));
    const float lr_m = std::exp((1 - tfrac) * std::log(cfg.lr_means) + tfrac * std::log(cfg.lr_means_final));
    MTensor *P[6] = {&means, &scales, &quats, &fdc, &frest, &opac};
    MTensor *Gr[6] = {&g_means, &g_scales, &g_quats, &v_dc, &v_rest, &v_opac};
    const float lr[6] = {lr_m, cfg.lr_scales, cfg.lr_quats, cfg.lr_dc, cfg.lr_rest, cfg.lr_opac};
    for (int i = 0; i < 6; i++) kgs_adam(*P[i], *Gr[i], m_[i], v_[i], lr[i] / bc1, bc2s, b1, b2, eps, (uint32_t)i);
    msplat_gpu_sync();
    // the SSIM kernel adds ssim_weight for every masked-out pixel (its gradient is masked); remove that constant
    lastLoss = full ? *kgs_loss_sum().data<float>() / ((double)H * W)
                    : (*kgs_loss_sum().data<float>() - cfg.ssim_weight * (double)((int64_t)H * W - F.mask_count)) /
                          (double)std::max<int64_t>(F.mask_count, 1);

    // ---- densification statistics (screen-space gradient in 3DGS NDC units) ----
    if (cfg.densify) {
        const int32_t *rad = kgs_last_radii().data<int32_t>();
        const float *vxy = v_xy.data<float>();
        for (int i = 0; i < N; i++) {
            if (rad[i] <= 0) continue;
            double gx = vxy[2 * i] * 0.5 * W, gy = vxy[2 * i + 1] * 0.5 * H;
            if (cfg.densify_contrib && std::sqrt(gx * gx + gy * gy) <= cfg.densify_contrib_eps) continue;
            grad_accum[i] += std::sqrt(gx * gx + gy * gy);
            grad_count[i]++;
            max_radii[i] = std::max(max_radii[i], rad[i]);
        }
    }
}

void Trainer::train() {
    msplat_gpu_sync();
    const KgsIsectStats st0 = kgs_isect_stats();
    const int until = cfg.densify_until < 0 ? cfg.iters / 2 : cfg.densify_until;
    for (int it = 1; it <= cfg.iters; it++) {
        step(it);
        if (cfg.densify && it >= cfg.densify_from && it <= until && it % cfg.densify_every == 0)
            densifyAndPrune(it);
        if (cfg.densify && it < until &&
            ((cfg.opacity_reset_every > 0 && it % cfg.opacity_reset_every == 0) || (cfg.opacity_reset_first && it == cfg.densify_from)))
            resetOpacity();
        if (cfg.log_every > 0 && (it % cfg.log_every == 0 || it == 1))
            fprintf(stderr, "[kgs] it=%d N=%d rgb_loss=%.5f aux_loss=%.5f reg=%.5f\n", it, N, lastLoss, lastAux, lastReg);
    }
    msplat_gpu_sync();
    const KgsIsectStats st = kgs_isect_stats();
    if (st.dropped_tiles != st0.dropped_tiles)
        fprintf(stderr, "[kgs] WARNING: intersection capacity exceeded: %u tiles (%u intersections) were dropped "
                        "(rendered transparent) during training\n", st.dropped_tiles - st0.dropped_tiles,
                st.dropped_isect - st0.dropped_isect);
}

// 3DGS reset_opacity: opacity = min(opacity, 0.01); its Adam moments restart.
void Trainer::resetOpacity() {
    msplat_gpu_sync();
    const float cap = std::log(0.01f / 0.99f);
    float *o = opac.data<float>();
    for (int i = 0; i < N; i++) o[i] = std::min(o[i], cap);
    memset(m_[5].data<float>(), 0, m_[5].numel() * sizeof(float));
    memset(v_[5].data<float>(), 0, v_[5].numel() * sizeof(float));
    fprintf(stderr, "[kgs] opacity reset (N=%d)\n", N);
}

Gaussians Trainer::download() const {
    msplat_gpu_sync();
    Gaussians g;
    g.N = N;
    g.restBases = restBases;
    auto cp_ = [&](const MTensor &t, auto &v, size_t n) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        v.resize(n);
        memcpy(v.data(), t.data<T>(), n * sizeof(T));
    };
    cp_(means, g.means, (size_t)N * 3);
    cp_(scales, g.scales, (size_t)N * 3);
    cp_(quats, g.quats, (size_t)N * 4);
    cp_(fdc, g.f_dc, (size_t)N * 3);
    cp_(frest, g.f_rest, (size_t)N * restBases * 3);
    cp_(opac, g.opacities, (size_t)N);
    cp_(skin_idx, g.skin_idx, (size_t)N * 4);
    cp_(skin_w, g.skin_w, (size_t)N * 4);
    return g;
}

void Trainer::densifyAndPrune(int it) {
    Gaussians g = download();
    // Adam moments travel with surviving Gaussians; new ones start at zero.
    std::vector<float> mom[12];
    MTensor *ms[12] = {&m_[0], &m_[1], &m_[2], &m_[3], &m_[4], &m_[5], &v_[0], &v_[1], &v_[2], &v_[3], &v_[4], &v_[5]};
    const int width[6] = {3, 3, 4, 3, std::max(restBases, 1) * 3, 1};
    for (int k = 0; k < 12; k++) {
        mom[k].resize(ms[k]->numel());
        memcpy(mom[k].data(), ms[k]->data<float>(), mom[k].size() * 4);
    }
    Gaussians o;
    o.restBases = restBases;
    std::vector<float> om[12];
    auto push = [&](int i, bool keepMoments) {
        o.N++;
        for (int k = 0; k < 3; k++) { o.means.push_back(g.means[i * 3 + k]); o.scales.push_back(g.scales[i * 3 + k]); o.f_dc.push_back(g.f_dc[i * 3 + k]); }
        for (int k = 0; k < 4; k++) { o.quats.push_back(g.quats[i * 4 + k]); o.skin_idx.push_back(g.skin_idx[i * 4 + k]); o.skin_w.push_back(g.skin_w[i * 4 + k]); }
        for (int k = 0; k < restBases * 3; k++) o.f_rest.push_back(g.f_rest[(size_t)i * restBases * 3 + k]);
        o.opacities.push_back(g.opacities[i]);
        for (int k = 0; k < 12; k++) {
            int w = width[k % 6];
            for (int c = 0; c < w; c++) om[k].push_back(keepMoments ? mom[k][(size_t)i * w + c] : 0.f);
        }
    };
    int nclone = 0, nsplit = 0, nprune = 0;
    int survivors = 0;
    // size pruning starts after the first opacity reset interval, as in the reference (train.py size_threshold)
    const bool sizeOn = cfg.opacity_reset_every > 0 && it > cfg.opacity_reset_every;
    int why[3] = {0, 0, 0};  // candidates by cause: opacity, screen, world (may overlap)
    std::vector<uint8_t> cand(N, 0);
    for (int i = 0; i < N; i++) {
        const bool lowOp = (1.f / (1.f + std::exp(-g.opacities[i]))) < cfg.min_opacity;
        const bool bigS = sizeOn && cfg.prune_screen > 0 && max_radii[i] > cfg.prune_screen;
        const bool bigW = sizeOn && cfg.prune_world > 0 &&
                          std::exp(std::max({g.scales[i * 3], g.scales[i * 3 + 1], g.scales[i * 3 + 2]})) > cfg.prune_world;
        why[0] += lowOp; why[1] += bigS; why[2] += bigW;
        cand[i] = lowOp || bigS || bigW;
    }
    // face path: a triangle that loses all its Gaussians could never get one again (children come from parents),
    // so such a triangle keeps all its candidates (GaussianAvatars prune_points; Codex yuz-e2-tasarim #9)
    std::vector<int> alive;
    if (cfg.keep_one_per_bone) {
        alive.assign(skel.J(), 0);
        for (int i = 0; i < N; i++) alive[g.skin_idx[4 * i]] += !cand[i];
    }
    auto pruned = [&](int i) { return cand[i] && !(cfg.keep_one_per_bone && alive[g.skin_idx[4 * i]] == 0); };
    for (int i = 0; i < N; i++) survivors += pruned(i) ? 0 : 1;
    int budget = std::max(0, cfg.max_gaussians - survivors);  // extra rows allowed this round
    if (const char *dbg = std::getenv("KGS_DBG_BONES")) {   // tani: verilen kemik araligindaki Gaussian'larin cogalma sinyali
        int b0 = 0, b1 = 0; sscanf(dbg, "%d:%d", &b0, &b1);
        int n = 0, hot = 0, seen = 0; double sum = 0, cnt = 0; std::vector<double> av;
        for (int i = 0; i < N; i++) {
            const int b = g.skin_idx[4 * i]; if (b < b0 || b > b1) continue;
            n++; const double a = grad_count[i] > 0 ? grad_accum[i] / grad_count[i] : 0.0; av.push_back(a);
            hot += a >= cfg.grad_thresh; seen += grad_count[i] > 0; cnt += grad_count[i];
        }
        std::sort(av.begin(), av.end());
        if (n) fprintf(stderr, "[kgs-dbg] it=%d bones %d-%d: n=%d counted=%d mean_count=%.1f avg_grad med %.2e p90 %.2e max %.2e hot=%d (thresh %.1e)\n", it, b0, b1, n, seen,
                       cnt / n, av[n / 2], av[(n * 9) / 10], av.back(), hot, cfg.grad_thresh);
    }
    for (int i = 0; i < N; i++) {
        if (pruned(i)) { nprune++; continue; }
        const double avg = grad_count[i] > 0 ? grad_accum[i] / grad_count[i] : 0.0;
        const float smax = std::exp(std::max({g.scales[i * 3], g.scales[i * 3 + 1], g.scales[i * 3 + 2]}));
        const bool hot = avg >= cfg.grad_thresh && budget >= 1;
        if (hot && smax <= cfg.percent_dense) {
            push(i, true);
            push(i, false);  // clone: identical copy, skin inherited
            nclone++;
            budget -= 1;
        } else if (hot) {
            // split into two samples of the parent's canonical distribution, scale / 1.6
            Quat q = {g.quats[i * 4], g.quats[i * 4 + 1], g.quats[i * 4 + 2], g.quats[i * 4 + 3]};
            double z[3] = {0, 0, 0};
            Mat34 R = quatToMat(q, z);
            for (int c = 0; c < 2; c++) {
                double e[3];
                for (int k = 0; k < 3; k++) e[k] = nrand(rng) * std::exp(g.scales[i * 3 + k]);
                push(i, false);
                for (int k = 0; k < 3; k++) {
                    o.means[(o.N - 1) * 3 + k] += (float)(R[k * 4] * e[0] + R[k * 4 + 1] * e[1] + R[k * 4 + 2] * e[2]);
                    o.scales[(o.N - 1) * 3 + k] -= std::log(1.6f);
                }
            }
            nsplit++;
            budget -= 1;
        } else {
            push(i, true);
        }
    }
    upload(o);
    for (int k = 0; k < 12; k++) memcpy(ms[k]->data<float>(), om[k].data(), om[k].size() * 4);
    {   // health monitor: largest share of Gaussians on one bone, and Gaussians with all three axes under the rasteriser's floor
        std::vector<int> per(std::max(skel.J(), 1), 0);
        int64_t tiny = 0;
        int top = 0;
        for (int64_t i = 0; i < o.N; i++) {
            const int b = o.skin_idx[i * 4];
            if (b >= 0 && b < (int)per.size()) top = std::max(top, ++per[b]);
            tiny += std::max({o.scales[i * 3], o.scales[i * 3 + 1], o.scales[i * 3 + 2]}) < -15.f;
        }
        fprintf(stderr, "[kgs] densify it=%d clone=%d split=%d prune=%d (opacity %d, screen %d, world %d) -> N=%d, top bone %.1f%%, tiny %lld\n", it, nclone, nsplit,
                nprune, why[0], why[1], why[2], N, 100.0 * top / std::max<int64_t>(o.N, 1), (long long)tiny);
    }
}

void Trainer::render(const std::vector<float> &bones, std::vector<float> &rgb, std::vector<float> *alpha,
                     std::vector<float> *depth) {
    const int HW = view.height * view.width;
    const unsigned deg = degreeOf(restBases);
    const unsigned degUse = std::min<unsigned>(deg, (unsigned)cfg.sh_degree);
    msplat_gpu_sync();
    memcpy(bones_gpu.data_ptr(), bones.data(), bones.size() * sizeof(float));
    kgs_lbs_forward(N, means, scales, quats, skin_idx, skin_w, bones_gpu, mp, cp);
    MTensor &img = kgs_avatar_forward(view, 0, N, mp, cp, opac, fdc, frest, deg, degUse, bg_rgb, cfg.depth_scale);
    msplat_gpu_sync();
    rgb.assign(img.data<float>(), img.data<float>() + 3 * HW);
    if (alpha || depth) {
        MTensor &aux = kgs_avatar_forward(view, 1, N, mp, cp, opac, fdc, frest, deg, degUse, bg_zero, cfg.depth_scale);
        msplat_gpu_sync();
        const float *a = aux.data<float>();
        if (alpha) { alpha->resize(HW); for (int i = 0; i < HW; i++) (*alpha)[i] = a[3 * i + 1]; }
        if (depth) {
            depth->resize(HW);
            for (int i = 0; i < HW; i++) (*depth)[i] = a[3 * i + 1] > 1e-3f ? cfg.depth_scale * a[3 * i] / a[3 * i + 1] : 0.f;
        }
    }
}

}  // namespace kgs
