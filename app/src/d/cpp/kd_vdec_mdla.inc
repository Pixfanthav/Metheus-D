/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_vdec_mdla.inc (included by kd_engine.c) -- FP16 MDLA VAE decoder with 3-stage cached graphs
 * and automatic CPU fallback for Metheus-D.
 *
 * Reuses <dir>/vdec.w and <dir>/vdec.prm directly (zero extra model downloads) for both:
 *   - qw=1 (16-channel Wan/Qwen VAE, Channel RMSNorm via L2_NORMALIZATION)
 *   - qw=0 (32-channel FLUX.2 VAE, 32-group GroupNorm via 3-step single-axis MEAN + RSQRT)
 *
 * Per-tile pipeline (latent [C, H, W] -> RGB [8H, 8W]):
 *   - g0 (mid):     [1,  H,  W,  32] -> [1,  H,  W, 384]  (pqc, conv_in, mid res+attn+res, u0 res x3)
 *   - g1 (up0+up1): [1,  H,  W, 384] -> [1, 4H, 4W, 192]  (up0 + u1 res x3, up1 + u2 res x3)
 *   - g2 (up2+out): [1, 4H, 4W, 192] -> [1, 8H, 8W,   3]  (up2 + u3 res x3, norm_out, conv_out)
 *
 * qw=2 is the 32-channel VAE's encoder (fvenc.w, fvenc.prm; RGB [3, 8H, 8W] -> the latent's mean [32, H, W]) on the same machinery:
 *   - g0: [1, 8H, 8W,  32] -> [1, 4H, 4W, 128]  (conv_in, level 0, stride 2)
 *   - g1: [1, 4H, 4W, 128] -> [1,  H,  W, 512]  (levels 1 and 2, a stride 2 after each)
 *   - g2: [1,  H,  W, 512] -> [1,  H,  W,  32]  (level 3, mid res+attn+res, norm_out, conv_out, quant_conv)
 * A set of graphs, 1024 x 1024 or 1344 x 1344, takes every picture up to that size: it lies at the top left, and masks (inputs, one a level) keep
 * the rest out of the norms' means, the convolutions and the attention, so that the latent is the picture's own.
 *
 * All ops are standard NNAPI FP16 ops with zero SLICE and zero asymmetric CONCAT.
 * Peak AHWB memory is ~38 MB at 72x72 tiles (< 150 MB target), and kd_vdec_mdla_drop() is called
 * when DiT opens so VAE and DiT allocations never overlap.
 */
#ifndef KD_VDEC_MDLA_INC
#define KD_VDEC_MDLA_INC

/* ---------------- Constant Weight Pool (outlives NeuronModel until compile/free) ---------------- */
typedef struct {
    void **ptrs;
    int count;
    int cap;
} VdPool;

static void *vd_pool_alloc(VdPool *pool, size_t bytes) {
    if (!pool || bytes == 0) return NULL;
    if (pool->count >= pool->cap) {
        int ncap = pool->cap ? pool->cap * 2 : 64;
        void **np = (void **)realloc(pool->ptrs, (size_t)ncap * sizeof(void *));
        if (!np) return NULL;
        pool->ptrs = np;
        pool->cap = ncap;
    }
    void *p = malloc(bytes);
    if (!p) return NULL;
    pool->ptrs[pool->count++] = p;
    return p;
}

static void vd_pool_free(VdPool *pool) {
    if (!pool) return;
    for (int i = 0; i < pool->count; i++) free(pool->ptrs[i]);
    free(pool->ptrs);
    pool->ptrs = NULL;
    pool->count = 0;
    pool->cap = 0;
}

/* ---------------- Weight/Param Reader & Graph Builder Wrapper ---------------- */
typedef struct {
    const uint8_t *w;
    const uint8_t *w_end;
    const float *p;
    const float *p_end;
    int err;
} VdReader;

typedef struct {
    MBuilder mb;
    VdPool *pool;
    int n_ops;
    /* Shared scalar/small constants cached per graph */
    uint32_t act_none;
    uint32_t i0, i1, i2, i3, ax_neg1;
    uint32_t f0, t1;
    uint32_t beta1;
    uint32_t ax_d0, ax_d1, ax_d3;
    uint32_t c_rms_pre;   /* 0.125f for Channel RMSNorm L2 pre-scale */
    uint32_t c_gn_pre;    /* 0.25f  for GroupNorm32 variance pre-scale (c > 96) */
    uint32_t c_gn_pre96;  /* 0.125f for GroupNorm32 variance pre-scale at u3/norm_out (c == 96, peak |x| ~300+) */
    uint32_t c_gn_eps;    /* 1e-4f  (> FP16 min normal 6.1e-5f, FTZ-safe) */
    uint32_t ax_d2;
    int enc;              /* the encoder: its own GroupNorm pre-scales */
    uint32_t mk[4], mk_n;   /* the encoder's masks [1, h, w, 1], 1 in the picture; at mk_h rows each */
    int mk_h[4];
    uint32_t mk_r;          /* [1,1,1,1] the canvas over the picture: a mean over the canvas times this is the picture's */
    uint32_t mk_a;          /* [1,1,h w] added to the attention's scores: 0 in the picture, far below outside */
    uint32_t c_gn_lo, c_gn_hi;   /* 2.0f up to 256 channels, 0.5f for 512 */
    int gn_flat;          /* GroupNorm without the [H,W,32,gs] reshape of the whole tensor (vd_gn_flat) */
} VdBuilder;

static void vd_b_init(VdBuilder *b, NeuronAPI *api, VdPool *pool) {
    memset(b, 0, sizeof(*b));
    mb_init(&b->mb, api);
    b->pool = pool;
    b->act_none = mb_i32(&b->mb, ANEURALNETWORKS_FUSED_NONE);
    b->i0 = mb_i32(&b->mb, 0);
    b->i1 = mb_i32(&b->mb, 1);
    b->i2 = mb_i32(&b->mb, 2);
    b->i3 = mb_i32(&b->mb, 3);
    b->ax_neg1 = mb_i32(&b->mb, -1);
    b->f0 = mb_bool(&b->mb, 0);
    b->t1 = mb_bool(&b->mb, 1);
    b->beta1 = mb_f16_scalar(&b->mb, 1.0f);
    int32_t v0 = 0, v1 = 1, v3 = 3;
    b->ax_d0 = mb_i32_1d(&b->mb, &v0, 1);
    b->ax_d1 = mb_i32_1d(&b->mb, &v1, 1);
    b->ax_d3 = mb_i32_1d(&b->mb, &v3, 1);
    int32_t v2 = 2;
    b->ax_d2 = mb_i32_1d(&b->mb, &v2, 1);
    b->c_rms_pre = mb_const_f16_s(&b->mb, 0.125f, 4);
    b->c_gn_pre  = mb_const_f16_s(&b->mb, 0.25f, 4);
    b->c_gn_pre96 = mb_const_f16_s(&b->mb, 0.125f, 4);
    b->c_gn_eps  = mb_const_f16_s(&b->mb, 1e-4f, 4);
}

static uint32_t vd_gn_pre(const VdBuilder *b, int c) {
    if (b->enc) return c <= 256 ? b->c_gn_lo : b->c_gn_hi;
    return c <= 96 ? b->c_gn_pre96 : b->c_gn_pre;
}

static uint32_t vd_f16_4d(VdBuilder *b, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    uint32_t d[4] = { d0, d1, d2, d3 };
    return mb_t(&b->mb, ANEURALNETWORKS_TENSOR_FLOAT16, 4, d);
}

static uint32_t vd_const_f16(VdBuilder *b, uint32_t nd, const uint32_t *dims, const uint16_t *data, size_t count) {
    uint32_t id = mb_t(&b->mb, ANEURALNETWORKS_TENSOR_FLOAT16, nd, dims);
    if (!b->mb.err) {
        b->mb.err = b->mb.api->Model_setOperandValue(b->mb.mdl, (int32_t)id, data, count * 2);
    }
    return id;
}

static void vd_op(VdBuilder *b, int32_t op, uint32_t ni, const uint32_t *ins, uint32_t no, const uint32_t *outs) {
    if (b->mb.err) return;
    mb_op(&b->mb, op, ni, ins, no, outs);
    if (!b->mb.err) b->n_ops++;
}

static uint32_t vd_bin4(VdBuilder *b, int32_t op, uint32_t a, uint32_t c, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    uint32_t y = vd_f16_4d(b, d0, d1, d2, d3);
    uint32_t ins[3] = { a, c, b->act_none }, outs[1] = { y };
    vd_op(b, op, 3, ins, 1, outs);
    return y;
}

static int g_vd_gn_flat = 0;   /* set per decode, under g_vdec_mtx (KD_VAE_GN: 1 flat, the default; 0 reshaped) */

/* ---------------- Layer Builders (when b == NULL, strictly advance rd->w and rd->p) ---------------- */
/* down: stride 2, padded below and right only */
static uint32_t vd_conv_st(
    VdBuilder *b, VdReader *rd, uint32_t x, int h, int w,
    int ci, int co, int kz, int co_out, float w_scale, int down
) {
    const int K = (kz == 3) ? 9 * ci : ci;
    const int cp = kd_vd_cp(co);
    const size_t w_bytes = (size_t)K * (size_t)cp * 2;
    if (rd->err || (size_t)(rd->w_end - rd->w) < w_bytes || (size_t)(rd->p_end - rd->p) < (size_t)co) {
        rd->err = -1;
        return 0;
    }
    const uint8_t *w_raw = rd->w;
    const float *bias_f32 = rd->p;
    rd->w += w_bytes;
    rd->p += co;
    if (!b) return 0;

    const int ng_need = (co_out + 63) / 64;
    uint16_t *w_tmp = (uint16_t *)malloc((size_t)ng_need * 64 * (size_t)K * 2);
    uint16_t *w_dst = (uint16_t *)vd_pool_alloc(b->pool, (size_t)co_out * (size_t)K * 2);
    uint16_t *b_dst = (uint16_t *)vd_pool_alloc(b->pool, (size_t)co_out * 2);
    if (!w_tmp || !w_dst || !b_dst) {
        free(w_tmp);
        b->mb.err = -12;
        return 0;
    }
    for (int g = 0; g < ng_need; g++) {
        kd_unpack_group_f16(w_raw, w_tmp + (size_t)g * 64 * (size_t)K, cp, K, g, 0);
    }
    const size_t n_we = (size_t)co_out * (size_t)K;
    if (w_scale == 1.0f) {
        memcpy(w_dst, w_tmp, n_we * 2);
        for (int o = 0; o < co_out; o++) b_dst[o] = f2h(bias_f32[o]);
    } else {
        for (size_t i = 0; i < n_we; i++) w_dst[i] = f2h(h2f(w_tmp[i]) * w_scale);
        for (int o = 0; o < co_out; o++) b_dst[o] = f2h(bias_f32[o] * w_scale);
    }
    free(w_tmp);

    uint32_t wd[4] = { (uint32_t)co_out, (uint32_t)kz, (uint32_t)kz, (uint32_t)ci };
    uint32_t bd[1] = { (uint32_t)co_out };
    uint32_t tw = vd_const_f16(b, 4, wd, w_dst, n_we);
    uint32_t tb = vd_const_f16(b, 1, bd, b_dst, (size_t)co_out);
    uint32_t pad = (kz == 3) ? b->i1 : b->i0;
    uint32_t y = vd_f16_4d(b, 1, (uint32_t)(down ? h / 2 : h), (uint32_t)(down ? w / 2 : w), (uint32_t)co_out);
    uint32_t p0 = down ? b->i0 : pad, st = down ? b->i2 : b->i1;
    uint32_t ins[10] = { x, tw, tb, p0, pad, p0, pad, st, st, b->act_none };
    uint32_t outs[1] = { y };
    vd_op(b, ANEURALNETWORKS_CONV_2D, 10, ins, 1, outs);
    return y;
}

static uint32_t vd_conv_ex(
    VdBuilder *b, VdReader *rd, uint32_t x, int h, int w,
    int ci, int co, int kz, int co_out, float w_scale
) {
    return vd_conv_st(b, rd, x, h, w, ci, co, kz, co_out, w_scale, 0);
}

static inline uint32_t vd_conv(VdBuilder *b, VdReader *rd, uint32_t x, int h, int w, int ci, int co, int kz) {
    return vd_conv_ex(b, rd, x, h, w, ci, co, kz, co, 1.0f);
}

static uint32_t vd_mask(VdBuilder *b, uint32_t x, int h, int w, int c) {
    if (!b || !b->mk_n) return x;
    for (uint32_t i = 0; i < b->mk_n; i++) if (b->mk_h[i] == h) return vd_bin4(b, ANEURALNETWORKS_MUL, x, b->mk[i], 1, (uint32_t)h, (uint32_t)w, (uint32_t)c);
    b->mb.err = -14;
    return x;
}

static uint32_t vd_silu4(VdBuilder *b, uint32_t x, uint32_t h, uint32_t w, uint32_t c) {
    uint32_t sg = vd_f16_4d(b, 1, h, w, c);
    uint32_t ins[1] = { x }, outs[1] = { sg };
    vd_op(b, ANEURALNETWORKS_LOGISTIC, 1, ins, 1, outs);
    return vd_bin4(b, ANEURALNETWORKS_MUL, x, sg, 1, h, w, c);
}

/* the mean over a group of channels and the whole picture of a [1,h,w,c] tensor, back as [1,1,1,c]: each channel's own mean first
 * (W, then H), then the group's, so the large tensor never leaves its shape */
static uint32_t vd_group_mean(VdBuilder *b, uint32_t x, uint32_t h, uint32_t c, uint32_t t_sg, uint32_t t_sc, uint32_t ones, uint32_t add) {
    const uint32_t G = 32, gs = c / 32;
    uint32_t a = vd_f16_4d(b, 1, h, 1, c);
    { uint32_t ins[3] = { x, b->ax_d2, b->i1 }, outs[1] = { a }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }
    uint32_t m = vd_f16_4d(b, 1, 1, 1, c);
    { uint32_t ins[3] = { a, b->ax_d1, b->i1 }, outs[1] = { m }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }
    uint32_t g = vd_f16_4d(b, 1, 1, G, gs);
    { uint32_t ins[2] = { m, t_sg }, outs[1] = { g }; vd_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }
    uint32_t gm = vd_f16_4d(b, 1, 1, G, 1);
    { uint32_t ins[3] = { g, b->ax_d3, b->i1 }, outs[1] = { gm }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }
    if (b->mk_n) gm = vd_bin4(b, ANEURALNETWORKS_MUL, gm, b->mk_r, 1, 1, G, 1);
    if (add) {   /* the variance: 1/sqrt(v + eps) while it is still one value a group */
        uint32_t ve = vd_bin4(b, ANEURALNETWORKS_ADD, gm, add, 1, 1, G, 1);
        gm = vd_f16_4d(b, 1, 1, G, 1);
        { uint32_t ins[1] = { ve }, outs[1] = { gm }; vd_op(b, ANEURALNETWORKS_RSQRT, 1, ins, 1, outs); }
    }
    uint32_t e = vd_bin4(b, ANEURALNETWORKS_MUL, ones, gm, 1, 1, G, gs);
    uint32_t o = vd_f16_4d(b, 1, 1, 1, c);
    { uint32_t ins[2] = { e, t_sc }, outs[1] = { o }; vd_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }
    return o;
}

/* Channel RMSNorm (qw=1, via L2_NORMALIZATION) or 32-group GroupNorm (qw=0, 3-step 1-axis MEAN) + optional SiLU */
static uint32_t vd_norm(VdBuilder *b, VdReader *rd, uint32_t x, int h, int w, int c, int qw, int silu) {
    if (qw) {
        if (rd->err || (size_t)(rd->p_end - rd->p) < (size_t)c) { rd->err = -1; return 0; }
        const float *gam = rd->p;
        rd->p += c;
        if (!b) return 0;

        uint16_t *g_dst = (uint16_t *)vd_pool_alloc(b->pool, (size_t)c * 2);
        if (!g_dst) { b->mb.err = -12; return 0; }
        const float sc = sqrtf((float)c);
        for (int k = 0; k < c; k++) g_dst[k] = f2h(gam[k] * sc);
        uint32_t gd[4] = { 1, 1, 1, (uint32_t)c };
        uint32_t tg = vd_const_f16(b, 4, gd, g_dst, (size_t)c);

        uint32_t xs = vd_bin4(b, ANEURALNETWORKS_MUL, x, b->c_rms_pre, 1, (uint32_t)h, (uint32_t)w, (uint32_t)c);
        uint32_t xl2 = vd_f16_4d(b, 1, (uint32_t)h, (uint32_t)w, (uint32_t)c);
        { uint32_t ins[2] = { xs, b->ax_neg1 }, outs[1] = { xl2 }; vd_op(b, ANEURALNETWORKS_L2_NORMALIZATION, 2, ins, 1, outs); }
        uint32_t y = vd_bin4(b, ANEURALNETWORKS_MUL, xl2, tg, 1, (uint32_t)h, (uint32_t)w, (uint32_t)c);
        if (silu) y = vd_silu4(b, y, (uint32_t)h, (uint32_t)w, (uint32_t)c);
        return y;
    }

    if (rd->err || (size_t)(rd->p_end - rd->p) < (size_t)(2 * c)) { rd->err = -1; return 0; }
    const float *gam = rd->p;
    const float *bet = rd->p + c;
    rd->p += 2 * c;
    if (!b) return 0;

    const uint32_t G = 32, gs = (uint32_t)(c / 32);
    const uint32_t uh = (uint32_t)h, uw = (uint32_t)w, uc = (uint32_t)c;
    uint16_t *g_dst = (uint16_t *)vd_pool_alloc(b->pool, (size_t)c * 2);
    uint16_t *b_dst = (uint16_t *)vd_pool_alloc(b->pool, (size_t)c * 2);
    if (!g_dst || !b_dst) { b->mb.err = -12; return 0; }
    for (int k = 0; k < c; k++) { g_dst[k] = f2h(gam[k]); b_dst[k] = f2h(bet[k]); }
    uint32_t gd[4] = { 1, 1, 1, uc };
    uint32_t tg = vd_const_f16(b, 4, gd, g_dst, (size_t)c);
    uint32_t tb = vd_const_f16(b, 4, gd, b_dst, (size_t)c);

    if (b->gn_flat) {   /* the same GroupNorm as the reshaped form below */
        uint16_t *o_dst = (uint16_t *)vd_pool_alloc(b->pool, (size_t)c * 2);
        if (!o_dst) { b->mb.err = -12; return 0; }
        for (int k = 0; k < c; k++) o_dst[k] = f2h(1.0f);
        uint32_t od[4] = { 1, 1, G, gs };
        uint32_t ones = vd_const_f16(b, 4, od, o_dst, (size_t)c);
        int32_t sg[4] = { 1, 1, (int32_t)G, (int32_t)gs }, sc[4] = { 1, 1, 1, c };
        uint32_t t_sg = mb_i32_1d(&b->mb, sg, 4), t_sc = mb_i32_1d(&b->mb, sc, 4);
        uint32_t xp = vd_bin4(b, ANEURALNETWORKS_MUL, x, vd_gn_pre(b, c), 1, uh, uw, uc);
        xp = vd_mask(b, xp, h, w, c);
        uint32_t mu = vd_group_mean(b, xp, uh, uc, t_sg, t_sc, ones, 0);
        uint32_t xc = vd_mask(b, vd_bin4(b, ANEURALNETWORKS_SUB, xp, mu, 1, uh, uw, uc), h, w, c);
        uint32_t x2 = vd_bin4(b, ANEURALNETWORKS_MUL, xc, xc, 1, uh, uw, uc);
        uint32_t iv = vd_group_mean(b, x2, uh, uc, t_sg, t_sc, ones, b->c_gn_eps);
        uint32_t xn = vd_bin4(b, ANEURALNETWORKS_MUL, xc, iv, 1, uh, uw, uc);
        uint32_t y = vd_bin4(b, ANEURALNETWORKS_ADD, vd_bin4(b, ANEURALNETWORKS_MUL, xn, tg, 1, uh, uw, uc), tb, 1, uh, uw, uc);
        if (silu) y = vd_silu4(b, y, uh, uw, uc);
        return y;
    }

    int32_t sh_g[4] = { h, w, (int32_t)G, (int32_t)gs };
    int32_t sh_4[4] = { 1, h, w, c };
    uint32_t t_shg = mb_i32_1d(&b->mb, sh_g, 4);
    uint32_t t_sh4 = mb_i32_1d(&b->mb, sh_4, 4);

    uint32_t xr = vd_f16_4d(b, uh, uw, G, gs);
    { uint32_t ins[2] = { x, t_shg }, outs[1] = { xr }; vd_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }
    uint32_t gn_pre = vd_gn_pre(b, c);
    uint32_t xs = vd_bin4(b, ANEURALNETWORKS_MUL, xr, gn_pre, uh, uw, G, gs);

    /* 3-step hierarchical MEAN (axis 3 -> axis 1 -> axis 0) keeps every reduction <= max(H, W) and avoids FP16 sum loss */
    uint32_t m0 = vd_f16_4d(b, uh, uw, G, 1);
    { uint32_t ins[3] = { xs, b->ax_d3, b->i1 }, outs[1] = { m0 }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }
    uint32_t m1 = vd_f16_4d(b, uh, 1, G, 1);
    { uint32_t ins[3] = { m0, b->ax_d1, b->i1 }, outs[1] = { m1 }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }
    uint32_t mu = vd_f16_4d(b, 1, 1, G, 1);
    { uint32_t ins[3] = { m1, b->ax_d0, b->i1 }, outs[1] = { mu }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }

    uint32_t xc = vd_bin4(b, ANEURALNETWORKS_SUB, xs, mu, uh, uw, G, gs);
    uint32_t x2 = vd_bin4(b, ANEURALNETWORKS_MUL, xc, xc, uh, uw, G, gs);

    uint32_t v0 = vd_f16_4d(b, uh, uw, G, 1);
    { uint32_t ins[3] = { x2, b->ax_d3, b->i1 }, outs[1] = { v0 }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }
    uint32_t v1 = vd_f16_4d(b, uh, 1, G, 1);
    { uint32_t ins[3] = { v0, b->ax_d1, b->i1 }, outs[1] = { v1 }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }
    uint32_t va = vd_f16_4d(b, 1, 1, G, 1);
    { uint32_t ins[3] = { v1, b->ax_d0, b->i1 }, outs[1] = { va }; vd_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }

    uint32_t ve = vd_bin4(b, ANEURALNETWORKS_ADD, va, b->c_gn_eps, 1, 1, G, 1);
    uint32_t inv = vd_f16_4d(b, 1, 1, G, 1);
    { uint32_t ins[1] = { ve }, outs[1] = { inv }; vd_op(b, ANEURALNETWORKS_RSQRT, 1, ins, 1, outs); }

    uint32_t xn = vd_bin4(b, ANEURALNETWORKS_MUL, xc, inv, uh, uw, G, gs);
    uint32_t x4 = vd_f16_4d(b, 1, uh, uw, uc);
    { uint32_t ins[2] = { xn, t_sh4 }, outs[1] = { x4 }; vd_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }
    uint32_t y = vd_bin4(b, ANEURALNETWORKS_ADD, vd_bin4(b, ANEURALNETWORKS_MUL, x4, tg, 1, uh, uw, uc), tb, 1, uh, uw, uc);
    if (silu) y = vd_silu4(b, y, uh, uw, uc);
    return y;
}

static uint32_t vd_res(VdBuilder *b, VdReader *rd, uint32_t x, int h, int w, int ci, int co, int qw) {
    uint32_t n1 = vd_mask(b, vd_norm(b, rd, x, h, w, ci, qw, 1), h, w, ci);
    uint32_t c1 = vd_conv(b, rd, n1, h, w, ci, co, 3);
    uint32_t n2 = vd_mask(b, vd_norm(b, rd, c1, h, w, co, qw, 1), h, w, co);
    uint32_t c2 = vd_conv(b, rd, n2, h, w, co, co, 3);
    uint32_t sc = (ci == co) ? x : vd_conv(b, rd, x, h, w, ci, co, 1);
    if (!b) return 0;
    return vd_bin4(b, ANEURALNETWORKS_ADD, c2, sc, 1, (uint32_t)h, (uint32_t)w, (uint32_t)co);
}

static int vd_pick_attn_nq(uint32_t H, uint32_t W, uint32_t l1_kb) {
    const uint32_t M = H * W;
    const double l1_b = (double)(l1_kb > 0 ? l1_kb : 2048) * 1024.0 * 0.85;
    if ((double)M * (double)M * 2.0 <= l1_b) return 1;
    for (int nq = 2; nq <= 16; nq++) {
        if ((H % (uint32_t)nq) == 0 && (double)(M / (uint32_t)nq) * (double)M * 2.0 <= l1_b) return nq;
    }
    for (int nq = 2; nq <= 32; nq++) {
        if ((M % (uint32_t)nq) == 0 && (double)(M / (uint32_t)nq) * (double)M * 2.0 <= l1_b) return nq;
    }
    for (int nq = 16; nq >= 2; nq--) {
        if ((M % (uint32_t)nq) == 0) return nq;
    }
    return 1;
}

static uint32_t vd_attn(VdBuilder *b, VdReader *rd, uint32_t x, int h, int w, int ch, int qw, uint32_t l1_kb) {
    uint32_t nh = vd_norm(b, rd, x, h, w, ch, qw, 0);
    const float q_scale = 1.0f / sqrtf((float)ch);
    uint32_t q4 = vd_conv_ex(b, rd, nh, h, w, ch, ch, 1, ch, q_scale);
    uint32_t k4 = vd_conv(b, rd, nh, h, w, ch, ch, 1);
    uint32_t v4 = vd_conv(b, rd, nh, h, w, ch, ch, 1);
    uint32_t ao4 = 0;
    if (b) {
        const uint32_t M = (uint32_t)(h * w), uc = (uint32_t)ch;
        int32_t sh_3[3] = { 1, (int32_t)M, ch };
        int32_t sh_4[4] = { 1, h, w, ch };
        uint32_t t_sh3 = mb_i32_1d(&b->mb, sh_3, 3);
        uint32_t t_sh4 = mb_i32_1d(&b->mb, sh_4, 4);
        uint32_t q = mb_f16_3d(&b->mb, 1, M, uc);
        uint32_t k = mb_f16_3d(&b->mb, 1, M, uc);
        uint32_t v = mb_f16_3d(&b->mb, 1, M, uc);
        { uint32_t ins[2] = { q4, t_sh3 }, outs[1] = { q }; vd_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }
        { uint32_t ins[2] = { k4, t_sh3 }, outs[1] = { k }; vd_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }
        { uint32_t ins[2] = { v4, t_sh3 }, outs[1] = { v }; vd_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }

        const int nq = vd_pick_attn_nq((uint32_t)h, (uint32_t)w, l1_kb);
        uint32_t o3 = 0;
        if (nq <= 1) {
            uint32_t sc = mb_f16_3d(&b->mb, 1, M, M);
            { uint32_t ins[4] = { q, k, b->f0, b->t1 }, outs[1] = { sc }; vd_op(b, ANEURALNETWORKS_BATCH_MATMUL, 4, ins, 1, outs); }
            if (b->mk_n) { uint32_t sm = mb_f16_3d(&b->mb, 1, M, M), ins[3] = { sc, b->mk_a, b->act_none }, outs[1] = { sm }; vd_op(b, ANEURALNETWORKS_ADD, 3, ins, 1, outs); sc = sm; }
            uint32_t pr = mb_f16_3d(&b->mb, 1, M, M);
            { uint32_t ins[3] = { sc, b->beta1, b->ax_neg1 }, outs[1] = { pr }; vd_op(b, ANEURALNETWORKS_SOFTMAX, 3, ins, 1, outs); }
            o3 = mb_f16_3d(&b->mb, 1, M, uc);
            { uint32_t ins[4] = { pr, v, b->f0, b->f0 }, outs[1] = { o3 }; vd_op(b, ANEURALNETWORKS_BATCH_MATMUL, 4, ins, 1, outs); }
        } else {
            const uint32_t ql = M / (uint32_t)nq;
            uint32_t nq_c = mb_i32(&b->mb, nq);
            uint32_t qp[32], op[33];
            for (int c = 0; c < nq; c++) qp[c] = mb_f16_3d(&b->mb, 1, ql, uc);
            { uint32_t ins[3] = { q, b->i1, nq_c }; vd_op(b, ANEURALNETWORKS_SPLIT, 3, ins, (uint32_t)nq, qp); }
            for (int c = 0; c < nq; c++) {
                uint32_t sc = mb_f16_3d(&b->mb, 1, ql, M);
                { uint32_t ins[4] = { qp[c], k, b->f0, b->t1 }, outs[1] = { sc }; vd_op(b, ANEURALNETWORKS_BATCH_MATMUL, 4, ins, 1, outs); }
                if (b->mk_n) { uint32_t sm = mb_f16_3d(&b->mb, 1, ql, M), ins[3] = { sc, b->mk_a, b->act_none }, outs[1] = { sm }; vd_op(b, ANEURALNETWORKS_ADD, 3, ins, 1, outs); sc = sm; }
                uint32_t pr = mb_f16_3d(&b->mb, 1, ql, M);
                { uint32_t ins[3] = { sc, b->beta1, b->ax_neg1 }, outs[1] = { pr }; vd_op(b, ANEURALNETWORKS_SOFTMAX, 3, ins, 1, outs); }
                op[c] = mb_f16_3d(&b->mb, 1, ql, uc);
                { uint32_t ins[4] = { pr, v, b->f0, b->f0 }, outs[1] = { op[c] }; vd_op(b, ANEURALNETWORKS_BATCH_MATMUL, 4, ins, 1, outs); }
            }
            op[nq] = b->i1;
            o3 = mb_f16_3d(&b->mb, 1, M, uc);
            { uint32_t outs[1] = { o3 }; vd_op(b, ANEURALNETWORKS_CONCATENATION, (uint32_t)nq + 1, op, 1, outs); }
        }
        ao4 = vd_f16_4d(b, 1, (uint32_t)h, (uint32_t)w, uc);
        { uint32_t ins[2] = { o3, t_sh4 }, outs[1] = { ao4 }; vd_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }
    }
    uint32_t proj = vd_conv(b, rd, ao4, h, w, ch, ch, 1);
    if (!b) return 0;
    return vd_bin4(b, ANEURALNETWORKS_ADD, x, proj, 1, (uint32_t)h, (uint32_t)w, (uint32_t)ch);
}

static uint32_t vd_up(VdBuilder *b, VdReader *rd, uint32_t x, int h, int w, int ci, int co) {
    uint32_t up = 0;
    if (b) {
        const uint32_t oh = (uint32_t)(2 * h), ow = (uint32_t)(2 * w);
        uint32_t tw = mb_i32(&b->mb, (int32_t)ow); /* NNAPI RESIZE_NEAREST_NEIGHBOR: width first, height second */
        uint32_t th = mb_i32(&b->mb, (int32_t)oh);
        up = vd_f16_4d(b, 1, oh, ow, (uint32_t)ci);
        uint32_t ins[4] = { x, tw, th, b->f0 };
        uint32_t outs[1] = { up };
        vd_op(b, ANEURALNETWORKS_RESIZE_NEAREST_NEIGHBOR, 4, ins, 1, outs);
    }
    return vd_conv(b, rd, up, 2 * h, 2 * w, ci, co, 3);
}

/* ---------------- 3-Stage Topology (shared by build & skip so weight offsets cannot drift) ---------------- */
/* Stage 0 (mid): [1, H, W, 32] -> [1, H, W, 384] */
static uint32_t vd_walk_stage0(VdBuilder *b, VdReader *rd, uint32_t x, int H, int W, int qw, uint32_t l1_kb) {
    x = vd_conv(b, rd, x, H, W, 32, 32, 1);
    x = vd_conv(b, rd, x, H, W, 32, 384, 3);
    x = vd_res(b, rd, x, H, W, 384, 384, qw);
    x = vd_attn(b, rd, x, H, W, 384, qw, l1_kb);
    x = vd_res(b, rd, x, H, W, 384, 384, qw);
    x = vd_res(b, rd, x, H, W, 384, 384, qw);
    x = vd_res(b, rd, x, H, W, 384, 384, qw);
    x = vd_res(b, rd, x, H, W, 384, 384, qw);
    return x;
}

/* Stage 1 (up0+up1): [1, H, W, 384] -> [1, 4H, 4W, 192] */
static uint32_t vd_walk_stage1(VdBuilder *b, VdReader *rd, uint32_t x, int H, int W, int qw) {
    const int H2 = 2 * H, W2 = 2 * W;
    const int H4 = 4 * H, W4 = 4 * W;
    if (qw) {
        x = vd_up(b, rd, x, H, W, 384, 192);
        x = vd_res(b, rd, x, H2, W2, 192, 384, 1);
        x = vd_res(b, rd, x, H2, W2, 384, 384, 1);
        x = vd_res(b, rd, x, H2, W2, 384, 384, 1);
        x = vd_up(b, rd, x, H2, W2, 384, 192);
        x = vd_res(b, rd, x, H4, W4, 192, 192, 1);
        x = vd_res(b, rd, x, H4, W4, 192, 192, 1);
        x = vd_res(b, rd, x, H4, W4, 192, 192, 1);
    } else {
        x = vd_up(b, rd, x, H, W, 384, 384);
        x = vd_res(b, rd, x, H2, W2, 384, 384, 0);
        x = vd_res(b, rd, x, H2, W2, 384, 384, 0);
        x = vd_res(b, rd, x, H2, W2, 384, 384, 0);
        x = vd_up(b, rd, x, H2, W2, 384, 384);
        x = vd_res(b, rd, x, H4, W4, 384, 192, 0);
        x = vd_res(b, rd, x, H4, W4, 192, 192, 0);
        x = vd_res(b, rd, x, H4, W4, 192, 192, 0);
    }
    return x;
}

/* Stage 2 (up2+out): [1, 4H, 4W, 192] -> [1, 8H, 8W, 3] */
static uint32_t vd_walk_stage2(VdBuilder *b, VdReader *rd, uint32_t x, int H, int W, int qw) {
    const int H4 = 4 * H, W4 = 4 * W;
    const int H8 = 8 * H, W8 = 8 * W;
    if (qw) {
        x = vd_up(b, rd, x, H4, W4, 192, 96);
        x = vd_res(b, rd, x, H8, W8, 96, 96, 1);
        x = vd_res(b, rd, x, H8, W8, 96, 96, 1);
        x = vd_res(b, rd, x, H8, W8, 96, 96, 1);
        x = vd_norm(b, rd, x, H8, W8, 96, 1, 1);
        x = vd_conv_ex(b, rd, x, H8, W8, 96, 64, 3, 3, 1.0f);
    } else {
        x = vd_up(b, rd, x, H4, W4, 192, 192);
        x = vd_res(b, rd, x, H8, W8, 192, 96, 0);
        x = vd_res(b, rd, x, H8, W8, 96, 96, 0);
        x = vd_res(b, rd, x, H8, W8, 96, 96, 0);
        x = vd_norm(b, rd, x, H8, W8, 96, 0, 1);
        x = vd_conv_ex(b, rd, x, H8, W8, 96, 64, 3, 3, 1.0f);
    }
    return x;
}

/* The encoder's three stages: x at the stage's own input size */
static uint32_t vd_walk_enc(VdBuilder *b, VdReader *rd, uint32_t x, int H, int W, int stage, uint32_t l1_kb) {
    if (stage == 0) {
        const int h = 8 * H, w = 8 * W;
        x = vd_conv(b, rd, x, h, w, 32, 128, 3);
        x = vd_res(b, rd, x, h, w, 128, 128, 0);
        x = vd_res(b, rd, x, h, w, 128, 128, 0);
        return vd_conv_st(b, rd, vd_mask(b, x, h, w, 128), h, w, 128, 128, 3, 128, 1.0f, 1);
    }
    if (stage == 1) {
        x = vd_res(b, rd, x, 4 * H, 4 * W, 128, 256, 0);
        x = vd_res(b, rd, x, 4 * H, 4 * W, 256, 256, 0);
        x = vd_conv_st(b, rd, vd_mask(b, x, 4 * H, 4 * W, 256), 4 * H, 4 * W, 256, 256, 3, 256, 1.0f, 1);
        x = vd_res(b, rd, x, 2 * H, 2 * W, 256, 512, 0);
        x = vd_res(b, rd, x, 2 * H, 2 * W, 512, 512, 0);
        return vd_conv_st(b, rd, vd_mask(b, x, 2 * H, 2 * W, 512), 2 * H, 2 * W, 512, 512, 3, 512, 1.0f, 1);
    }
    x = vd_res(b, rd, x, H, W, 512, 512, 0);
    x = vd_res(b, rd, x, H, W, 512, 512, 0);
    x = vd_res(b, rd, x, H, W, 512, 512, 0);
    x = vd_attn(b, rd, x, H, W, 512, 0, l1_kb);
    x = vd_res(b, rd, x, H, W, 512, 512, 0);
    x = vd_mask(b, vd_norm(b, rd, x, H, W, 512, 0, 1), H, W, 512);
    x = vd_conv(b, rd, x, H, W, 512, 64, 3);
    return vd_conv_ex(b, rd, x, H, W, 64, 64, 1, 32, 1.0f);
}

static int vd_build_stage_model(
    NeuronAPI *api, const uint8_t *wbuf, size_t wsz, const float *pbuf, size_t psz,
    int H, int W, int qw, int stage, uint32_t l1_kb,
    NeuronModel **out_mdl, VdPool *out_pool, int *out_n_ops, int32_t **out_op_codes
) {
    VdReader rd = { wbuf, wbuf + wsz, pbuf, pbuf + psz / 4, 0 };
    VdBuilder b;
    vd_b_init(&b, api, out_pool);
    b.gn_flat = g_vd_gn_flat;

    uint32_t t_in = 0, t_out = 0, ins[4], n_in = 1;
    if (qw == 2) {
        b.enc = 1;
        b.c_gn_lo = mb_const_f16_s(&b.mb, 2.0f, 4);
        b.c_gn_hi = mb_const_f16_s(&b.mb, 0.5f, 4);
        static const int MUL[3] = { 8, 4, 1 }, CI[3] = { 32, 128, 512 };
        for (int s = 0; s < 3; s++) {
            if (s == stage) {
                t_in = vd_f16_4d(&b, 1, (uint32_t)(MUL[s] * H), (uint32_t)(MUL[s] * W), (uint32_t)CI[s]);
                const int lv[2] = { MUL[s], 2 };
                for (int k = 0; k < (s == 1 ? 2 : 1); k++) {
                    b.mk_h[k] = lv[k] * H;
                    b.mk[k] = vd_f16_4d(&b, 1, (uint32_t)(lv[k] * H), (uint32_t)(lv[k] * W), 1);
                    b.mk_n++;
                    ins[n_in++] = b.mk[k];
                }
                ins[n_in++] = b.mk_r = vd_f16_4d(&b, 1, 1, 1, 1);
                if (s == 2) ins[n_in++] = b.mk_a = mb_f16_3d(&b.mb, 1, 1, (uint32_t)(H * W));
            }
            const uint32_t o = vd_walk_enc(s == stage ? &b : NULL, &rd, t_in, H, W, s, l1_kb);
            if (s == stage) t_out = o;
        }
    } else if (stage == 0) {
        t_in = vd_f16_4d(&b, 1, (uint32_t)H, (uint32_t)W, 32);
        t_out = vd_walk_stage0(&b, &rd, t_in, H, W, qw, l1_kb);
        vd_walk_stage1(NULL, &rd, 0, H, W, qw);
        vd_walk_stage2(NULL, &rd, 0, H, W, qw);
    } else if (stage == 1) {
        vd_walk_stage0(NULL, &rd, 0, H, W, qw, l1_kb);
        t_in = vd_f16_4d(&b, 1, (uint32_t)H, (uint32_t)W, 384);
        t_out = vd_walk_stage1(&b, &rd, t_in, H, W, qw);
        vd_walk_stage2(NULL, &rd, 0, H, W, qw);
    } else {
        vd_walk_stage0(NULL, &rd, 0, H, W, qw, l1_kb);
        vd_walk_stage1(NULL, &rd, 0, H, W, qw);
        t_in = vd_f16_4d(&b, 1, (uint32_t)(4 * H), (uint32_t)(4 * W), 192);
        t_out = vd_walk_stage2(&b, &rd, t_in, H, W, qw);
    }

    if (rd.err || rd.w != rd.w_end || rd.p != rd.p_end) {
        LOGE("vae mdla weight size mismatch (stage=%d qw=%d w=%td/%zu p=%td/%zu)",
             stage, qw, rd.w - wbuf, wsz, (rd.p - pbuf) * 4, psz);
        if (b.mb.mdl) api->Model_free(b.mb.mdl);
        mb_free_meta(&b.mb);
        vd_pool_free(out_pool);
        return -10;
    }

    uint32_t outs[1] = { t_out };
    ins[0] = t_in;
    if (!b.mb.err) b.mb.err = api->Model_identifyInputsAndOutputs(b.mb.mdl, n_in, ins, 1, outs);
    int r = b.mb.err ? b.mb.err : api->Model_finish(b.mb.mdl);
    if (r) {
        if (b.mb.mdl) api->Model_free(b.mb.mdl);
        mb_free_meta(&b.mb);
        vd_pool_free(out_pool);
        return r;
    }
    *out_mdl = b.mb.mdl;
    if (out_n_ops) *out_n_ops = b.n_ops;
    if (out_op_codes) { *out_op_codes = b.mb.op_codes; b.mb.op_codes = NULL; }
    mb_free_meta(&b.mb);
    return 0;
}

/* ---------------- Environment / Config Knobs & Weight Fingerprint ---------------- */
static int kd_vdec_read_knob(const char *dir, const char *key, int def_val) {
    const char *ev = getenv(key);
    if (ev && ev[0]) return atoi(ev);
    if (!dir || !dir[0]) return def_val;
    /* Check <dir>/kd_env.txt, then parent, then grandparent (covers onnx/qvae and klein_bundle/vae) */
    char cur[640];
    snprintf(cur, sizeof(cur), "%s", dir);
    for (int up = 0; up < 3; up++) {
        char p[700], line[256];
        snprintf(p, sizeof(p), "%s/kd_env.txt", cur);
        FILE *f = fopen(p, "r");
        if (f) {
            size_t klen = strlen(key);
            while (fgets(line, sizeof(line), f)) {
                if (strncmp(line, key, klen) == 0 && line[klen] == '=') {
                    int v = atoi(line + klen + 1);
                    fclose(f);
                    return v;
                }
            }
            fclose(f);
        }
        char *sl = strrchr(cur, '/');
        if (!sl || sl == cur) break;
        *sl = '\0';
    }
    return def_val;
}

static uint64_t vd_fnv_sample(uint64_t h, const char *path, size_t sz) {
    h ^= (uint64_t)sz; h *= 1099511628211ULL;
    FILE *f = fopen(path, "rb");
    if (!f) return h;
    uint8_t buf[4096];
    const size_t offs[3] = { 0, sz > 4096 ? sz / 2 : 0, sz > 4096 ? sz - 4096 : 0 };
    for (int k = 0; k < 3; k++) {
        if (fseek(f, (long)offs[k], SEEK_SET) == 0) {
            size_t n = fread(buf, 1, sizeof(buf), f);
            for (size_t i = 0; i < n; i++) { h ^= buf[i]; h *= 1099511628211ULL; }
        }
    }
    fclose(f);
    return h;
}

static uint64_t vd_weight_hash(const char *wp, size_t wsz, const char *pp, size_t psz) {
    uint64_t h = 14695981039346656037ULL;
    h = vd_fnv_sample(h, wp, wsz);
    h = vd_fnv_sample(h, pp, psz);
    return h;
}

/* ---------------- Persistent Single-Slot MDLA State (freed on DiT open via kd_vdec_mdla_drop) ---------------- */
#define KD_VDEC_CACHE_VER 2
#define KD_VDEC_CACHE_END "_v2.bin"

typedef struct {
    int api_ready;
    NeuronAPI api;
    CreateFromAHWB_t createAHWB;
    uint32_t l1_kb;

    int loaded;
    char dir[512];
    int H, W, qw, opt_level;
    uint64_t whash;

    NeuronModel *mdl[3];
    NeuronCompilation *cmp[3];
    VdPool pool[3];
    size_t cache_bytes[3];

    /* Deferred cache blobs kept in memory until tile-0 CPU cross-check passes */
    void *pending_cbuf[3];
    size_t pending_csz[3];
    char pending_cpath[3][720];
    int need_verify;

    AhwbMem in_mem;   /* [1,  H,  W,  32] */
    AhwbMem mid_mem;  /* [1,  H,  W, 384] */
    AhwbMem up1_mem;  /* [1, 4H, 4W, 192] */
    AhwbMem out_mem;  /* [1, 8H, 8W,   3] */
    AhwbMem msk[6];   /* the encoder's masks at 8, 4, 2 and 1 times H x W, the ratio, the attention's */
} KdVdecMdla;

static pthread_mutex_t g_vdec_mtx = PTHREAD_MUTEX_INITIALIZER;
static KdVdecMdla g_vd;
static _Atomic int g_vdec_mdla_disabled[2];          /* [0] the decoders, [1] the encoder: one failing leaves the other on */
static char g_vdec_disable_reason[2][128];
static int g_vd_enc;                                  /* which of the two is running, under g_vdec_mtx */

static void vd_pending_free_locked(void) {
    for (int s = 0; s < 3; s++) {
        free(g_vd.pending_cbuf[s]);
        g_vd.pending_cbuf[s] = NULL;
        g_vd.pending_csz[s] = 0;
        g_vd.pending_cpath[s][0] = '\0';
    }
    g_vd.need_verify = 0;
}

static void vd_state_free_locked(void) {
    vd_pending_free_locked();
    for (int s = 0; s < 3; s++) {
        if (g_vd.cmp[s]) { g_vd.api.Compilation_free(g_vd.cmp[s]); g_vd.cmp[s] = NULL; }
        if (g_vd.mdl[s]) { g_vd.api.Model_free(g_vd.mdl[s]); g_vd.mdl[s] = NULL; }
        vd_pool_free(&g_vd.pool[s]);
        g_vd.cache_bytes[s] = 0;
    }
    if (g_vd.api_ready) {
        ahwb_free(&g_vd.api, &g_vd.in_mem);
        ahwb_free(&g_vd.api, &g_vd.mid_mem);
        ahwb_free(&g_vd.api, &g_vd.up1_mem);
        ahwb_free(&g_vd.api, &g_vd.out_mem);
        for (int k = 0; k < 6; k++) ahwb_free(&g_vd.api, &g_vd.msk[k]);
    }
    g_vd.loaded = 0;
    g_vd.dir[0] = '\0';
    g_vd.H = g_vd.W = g_vd.qw = 0;
    g_vd.whash = 0;
}

static const char *vd_tag(int qw) {
    return qw == 2 ? (g_vd_gn_flat ? "fluxencm" : "fluxenc") : qw ? "qwen" : g_vd_gn_flat ? "flux2f" : "flux2";
}

static void vd_format_cache_path(
    char *out, size_t out_sz, const char *dir, int qw, int stage,
    const char *mdla_tag, uint32_t l1_kb, int opt_level, int H, int W, uint64_t whash
) {
    snprintf(out, out_sz, "%s/kd_vdec_%s_g%d_%s_l1%u_o%d_%dx%d_%016llx_v%d.bin",
             dir, vd_tag(qw), stage, mdla_tag, l1_kb, opt_level,
             H, W, (unsigned long long)whash, KD_VDEC_CACHE_VER);
}

static void vd_format_bad_path(
    char *out, size_t out_sz, const char *dir, int qw,
    const NeuronAPI *api, uint32_t l1_kb, int opt_level, int H, int W, uint64_t whash
) {
    snprintf(out, out_sz, "%s/kd_vdec_%s_%s_nv%u.%u.%u_l1%u_o%d_%dx%d_%016llx_v%d.bad",
             dir, vd_tag(qw), api->mdla_tag,
             (unsigned)api->version.major, (unsigned)api->version.minor, (unsigned)api->version.patch,
             l1_kb, opt_level, H, W, (unsigned long long)whash, KD_VDEC_CACHE_VER);
}

/* Compare two ARGB8888 decoded tiles in [0..255] units:
 * global MAE, max row/col signed mean bias, and max 64x64 patch MAE (catches localized corruption). */
static void vd_compare_tiles_argb(
    const uint32_t *a, const uint32_t *b, int PH, int PW,
    double *out_mae, double *out_rc_bias, double *out_patch64
) {
    double total_abs = 0.0;
    double max_rc = 0.0;
    double *col_sum = (double *)calloc((size_t)PW, sizeof(double));
    for (int y = 0; y < PH; y++) {
        double row_sum = 0.0;
        const size_t roff = (size_t)y * (size_t)PW;
        for (int x = 0; x < PW; x++) {
            uint32_t pa = a[roff + (size_t)x];
            uint32_t pb = b[roff + (size_t)x];
            int dr = (int)((pa >> 16) & 0xFFu) - (int)((pb >> 16) & 0xFFu);
            int dg = (int)((pa >> 8)  & 0xFFu) - (int)((pb >> 8)  & 0xFFu);
            int db = (int)( pa        & 0xFFu) - (int)( pb        & 0xFFu);
            total_abs += (double)(abs(dr) + abs(dg) + abs(db));
            double s = (double)(dr + dg + db);
            row_sum += s;
            if (col_sum) col_sum[x] += s;
        }
        double rb = fabs(row_sum) / ((double)PW * 3.0);
        if (rb > max_rc) max_rc = rb;
    }
    if (col_sum) {
        for (int x = 0; x < PW; x++) {
            double cb = fabs(col_sum[x]) / ((double)PH * 3.0);
            if (cb > max_rc) max_rc = cb;
        }
        free(col_sum);
    }
    double max_p64 = 0.0;
    for (int by = 0; by < PH; by += 64) {
        int y1 = (by + 64 < PH) ? (by + 64) : PH;
        for (int bx = 0; bx < PW; bx += 64) {
            int x1 = (bx + 64 < PW) ? (bx + 64) : PW;
            double pabs = 0.0;
            size_t cnt = 0;
            for (int y = by; y < y1; y++) {
                const size_t roff = (size_t)y * (size_t)PW;
                for (int x = bx; x < x1; x++) {
                    uint32_t pa = a[roff + (size_t)x];
                    uint32_t pb = b[roff + (size_t)x];
                    int dr = (int)((pa >> 16) & 0xFFu) - (int)((pb >> 16) & 0xFFu);
                    int dg = (int)((pa >> 8)  & 0xFFu) - (int)((pb >> 8)  & 0xFFu);
                    int db = (int)( pa        & 0xFFu) - (int)( pb        & 0xFFu);
                    pabs += (double)(abs(dr) + abs(dg) + abs(db));
                    cnt++;
                }
            }
            double pm = cnt ? (pabs / ((double)cnt * 3.0)) : 0.0;
            if (pm > max_p64) max_p64 = pm;
        }
    }
    const size_t npix = (size_t)PH * (size_t)PW;
    if (out_mae) *out_mae = npix ? (total_abs / ((double)npix * 3.0)) : 0.0;
    if (out_rc_bias) *out_rc_bias = max_rc;
    if (out_patch64) *out_patch64 = max_p64;
}

static void kd_vdec_mdla_drop(void) {
    pthread_mutex_lock(&g_vdec_mtx);
    vd_state_free_locked();
    pthread_mutex_unlock(&g_vdec_mtx);
}

static void vd_mark_disabled_locked(const char *reason) {
    vd_state_free_locked();
    snprintf(g_vdec_disable_reason[g_vd_enc], sizeof(g_vdec_disable_reason[0]), "%s", reason ? reason : "error");
    atomic_store(&g_vdec_mdla_disabled[g_vd_enc], 1);
}

/* Compile or restore one stage graph; frees unpacked weight pool immediately via cache restore when supported.
 * When defer_cache_write != 0, compiled cache bytes are held in memory until tile-0 CPU cross-check passes. */
static int vd_prepare_stage_locked(
    const char *dir, const uint8_t **wbuf_io, size_t wsz, const float **pbuf_io, size_t psz,
    const char *wp, const char *pp, int H, int W, int qw, int opt_level, uint64_t whash,
    int stage, int force_fail, int defer_cache_write, int *out_hit, char *reason_out, size_t reason_sz
) {
    char cpath[720];
    vd_format_cache_path(cpath, sizeof(cpath), dir, qw, stage, g_vd.api.mdla_tag, g_vd.l1_kb, opt_level, H, W, whash);

    if (force_fail == 1) {
        snprintf(reason_out, reason_sz, "compile_fail(forced)");
        return -101;
    }

    /* 1. Try disk cache restore (unlink corrupt/unrestorable cache files) */
    struct stat st;
    if (force_fail != 2 && g_vd.api.Model_restoreFromCompiledNetwork && stat(cpath, &st) == 0) {
        if (st.st_size <= 1024) {
            LOGI("vae g%d removing tiny corrupt cache %s (%lld B)", stage, cpath, (long long)st.st_size);
            unlink(cpath);
        } else {
            void *cbuf = malloc((size_t)st.st_size);
            if (cbuf) {
                int rd_ok = (read_exact(cpath, cbuf, (size_t)st.st_size) == 0);
                NeuronModel *m = NULL;
                NeuronCompilation *c = NULL;
                int rr = rd_ok ? g_vd.api.Model_restoreFromCompiledNetwork(&m, &c, cbuf, (size_t)st.st_size) : -1;
                if (rr == 0 && m && c) {
                    g_vd.mdl[stage] = m;
                    g_vd.cmp[stage] = c;
                    g_vd.cache_bytes[stage] = (size_t)st.st_size;
                    *out_hit = 1;
                    free(cbuf);
                    return 0;
                }
                if (c) g_vd.api.Compilation_free(c);
                if (m) g_vd.api.Model_free(m);
                LOGI("vae g%d cache restore failed (rd=%d rr=%d) -> unlinking %s", stage, rd_ok, rr, cpath);
                unlink(cpath);
                free(cbuf);
            }
        }
    }

    /* 2. Lazy-load vdec.w & vdec.prm only when at least one stage misses cache */
    if (!*wbuf_io || !*pbuf_io) {
        uint8_t *wb = (uint8_t *)malloc(wsz);
        float *pb = (float *)malloc(psz);
        if (!wb || !pb || read_exact(wp, wb, wsz) != 0 || read_exact(pp, pb, psz) != 0) {
            free(wb); free(pb);
            snprintf(reason_out, reason_sz, "weight_read_fail");
            return -2;
        }
        *wbuf_io = wb;
        *pbuf_io = pb;
    }

    /* 3. Build NNAPI FP16 graph for this stage */
    NeuronModel *mdl = NULL;
    VdPool pool = {0};
    int n_ops = 0;
    int32_t *op_codes = NULL;
    int r = vd_build_stage_model(&g_vd.api, *wbuf_io, wsz, *pbuf_io, psz, H, W, qw, stage, g_vd.l1_kb,
                                 &mdl, &pool, &n_ops, &op_codes);
    if (r != 0 || !mdl) {
        free(op_codes);
        snprintf(reason_out, reason_sz, "graph_build_rc=%d", r);
        return r ? r : -10;
    }

    /* 4. Check op support on MDLA device */
    const NeuronDevice *dev = g_vd.api.mdla;
    if (force_fail == 2) {
        free(op_codes);
        g_vd.api.Model_free(mdl);
        vd_pool_free(&pool);
        snprintf(reason_out, reason_sz, "unsupported_op(forced)");
        return -102;
    }
    {
        char gname[16];
        snprintf(gname, sizeof(gname), "vae_g%d", stage);
        r = kd_check_model_supported(&g_vd.api, mdl, op_codes, n_ops, gname);
        free(op_codes);
        if (r != 0) {
            g_vd.api.Model_free(mdl);
            vd_pool_free(&pool);
            snprintf(reason_out, reason_sz, "unsupported_op(g%d rc=%d)", stage, r);
            return -11;
        }
    }

    /* 5. Compile for MDLA */
    NeuronCompilation *cmp = NULL;
    r = g_vd.api.Compilation_createForDevices(mdl, &dev, 1, &cmp);
    if (!r) g_vd.api.Compilation_setPreference(cmp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
    if (!r && g_vd.api.Compilation_setPriority) g_vd.api.Compilation_setPriority(cmp, ANEURALNETWORKS_PRIORITY_HIGH);
    if (!r && g_vd.api.Compilation_setL1MemorySizeKb) g_vd.api.Compilation_setL1MemorySizeKb(cmp, g_vd.l1_kb);
    if (!r && g_vd.api.Compilation_setOptimizationString && opt_level > 0) {
        char ostr[16];
        snprintf(ostr, sizeof(ostr), "--opt %d", opt_level);
        g_vd.api.Compilation_setOptimizationString(cmp, ostr);
    }
    if (!r && g_vd.api.Compilation_setOptimizationHint && kd_vdec_read_knob(g_vd.dir, "KD_CORES", kd_parts_known(&g_vd.api))) g_vd.api.Compilation_setOptimizationHint(cmp, 1);      /* one run over the NPU's cores */
    if (!r) r = kd_finish(&g_vd.api, cmp);
    if (r) {
        if (cmp) g_vd.api.Compilation_free(cmp);
        g_vd.api.Model_free(mdl);
        vd_pool_free(&pool);
        snprintf(reason_out, reason_sz, "compile_fail(g%d rc=%d)", stage, r);
        return r;
    }

    /* 6. Capture compiled cache; immediately restore lean network to drop cold weight pool.
     *    If defer_cache_write != 0, persist to disk only after tile-0 CPU verification passes. */
    size_t csz = 0;
    if (g_vd.api.Compilation_getCompiledNetworkSize && g_vd.api.Compilation_storeCompiledNetwork &&
        g_vd.api.Compilation_getCompiledNetworkSize(cmp, &csz) == 0 && csz > 0) {
        void *cbuf = malloc(csz);
        int keep_cbuf = 0;
        if (cbuf && g_vd.api.Compilation_storeCompiledNetwork(cmp, cbuf, csz) == 0) {
            g_vd.cache_bytes[stage] = csz;

            if (g_vd.api.Model_restoreFromCompiledNetwork) {
                NeuronModel *rm = NULL;
                NeuronCompilation *rc = NULL;
                if (g_vd.api.Model_restoreFromCompiledNetwork(&rm, &rc, cbuf, csz) == 0 && rm && rc) {
                    g_vd.api.Compilation_free(cmp);
                    g_vd.api.Model_free(mdl);
                    vd_pool_free(&pool);
                    mdl = rm;
                    cmp = rc;
                } else {
                    if (rc) g_vd.api.Compilation_free(rc);
                    if (rm) g_vd.api.Model_free(rm);
                }
            }

            if (defer_cache_write) {
                g_vd.pending_cbuf[stage] = cbuf;
                g_vd.pending_csz[stage] = csz;
                snprintf(g_vd.pending_cpath[stage], sizeof(g_vd.pending_cpath[stage]), "%s", cpath);
                keep_cbuf = 1;
            } else {
                int wr = kd_write_file_atomic(cpath, cbuf, csz);
                if (wr != 0) LOGI("vae g%d cache write failed rc=%d (%s)", stage, wr, cpath);
            }
        }
        if (!keep_cbuf) free(cbuf);
    }

    g_vd.mdl[stage] = mdl;
    g_vd.cmp[stage] = cmp;
    g_vd.pool[stage] = pool;
    *out_hit = 0;
    return 0;
}

/* more: the inputs after the first, up to a NULL (NULL: none) */
static int vd_run_stage(NeuronAPI *api, NeuronCompilation *cmp, const AhwbMem *in_m, const AhwbMem *const *more, const AhwbMem *out_m) {
    NeuronExecution *exe = NULL;
    int r = api->Execution_create(cmp, &exe);
    if (!r && api->Execution_setBoostHint) api->Execution_setBoostHint(exe, 100);
    if (!r && api->Execution_setPreference) api->Execution_setPreference(exe, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
    if (!r) r = api->Execution_setInputFromMemory(exe, 0, NULL, in_m->mem, 0, in_m->bytes);
    for (int k = 0; !r && more && more[k]; k++) r = api->Execution_setInputFromMemory(exe, k + 1, NULL, more[k]->mem, 0, more[k]->bytes);
    if (!r) r = api->Execution_setOutputFromMemory(exe, 0, NULL, out_m->mem, 0, out_m->bytes);
    if (!r) r = api->Execution_compute(exe);
    if (exe) api->Execution_free(exe);
    return r;
}

static void vd_diag_buf(const char *tag, AhwbMem *m, size_t n_elems, int *out_nan) {
    void *p = NULL;
    if (AHardwareBuffer_lock(m->buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL, &p) != 0 || !p) return;
    const uint16_t *h = (const uint16_t *)p;
    double s2 = 0.0;
    float mx = 0.0f;
    int bad = 0;
    for (size_t i = 0; i < n_elems; i++) {
        float v = h2f(h[i]);
        if (!isfinite(v)) { bad++; continue; }
        float av = fabsf(v);
        if (av > mx) mx = av;
        s2 += (double)v * (double)v;
    }
    AHardwareBuffer_unlock(m->buf, NULL);
    double rms = (n_elems > (size_t)bad) ? sqrt(s2 / (double)(n_elems - (size_t)bad)) : 0.0;
    LOGI("DIAG vae %s: rms=%.3f max=%.3f nan=%d", tag, rms, mx, bad);
    if (out_nan) *out_nan = bad;
}

static size_t vd_mask_len(int k, int H, int W) { static const int M[4] = { 8, 4, 2, 1 }; return k < 4 ? (size_t)(M[k] * H) * (size_t)(M[k] * W) : k == 4 ? 1u : (size_t)H * (size_t)W; }
static int vd_masks_alloc(int H, int W) {
    for (int k = 0; k < 6; k++) if (ahwb_alloc(&g_vd.api, g_vd.createAHWB, &g_vd.msk[k], vd_mask_len(k, H, W) * 2u) != 0) return -1;
    return 0;
}
/* the masks for a picture of ph x pw latent cells on the canvas of H x W */
static int vd_masks_set(int H, int W, int ph, int pw) {
    static const int M[4] = { 8, 4, 2, 1 };
    for (int k = 0; k < 6; k++) {
        void *p = NULL;
        if (AHardwareBuffer_lock(g_vd.msk[k].buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &p) != 0 || !p) return -1;
        uint16_t *o = (uint16_t *)p;
        const int m = k < 4 ? M[k] : 1, h = m * H, w = m * W;
        const uint16_t in = k == 5 ? 0 : f2h(1.0f), off = k == 5 ? f2h(-1e4f) : 0;
        if (k == 4) o[0] = f2h((float)(H * W) / (float)(ph * pw));
        else for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) o[(size_t)y * (size_t)w + (size_t)x] = y < m * ph && x < m * pw ? in : off;
        AHardwareBuffer_unlock(g_vd.msk[k].buf, NULL);
    }
    return 0;
}

/* how far a is from the reference b, |a - b| / |b| */
static double vd_rel_err(const float *a, const float *b, size_t n) {
    double d = 0.0, q = 0.0;
    for (size_t i = 0; i < n; i++) { const double e = (double)a[i] - b[i]; d += e * e; q += (double)b[i] * b[i]; }
    return sqrt(d / (q > 1e-12 ? q : 1e-12));
}

/* Try decoding one tile on MDLA (qw=2: z the RGB of ph x pw latent cells, H x W the canvas, the latent's mean into mean, px unused). Returns 0 on success; non-zero with reason_out populated -> caller falls back to CPU. */
static int kd_vdec_mdla_try(
    const char *dir, const float *z, int H, int W, int qw, uint32_t *px, float *mean, int ph, int pw,
    char *reason_out, size_t reason_sz
) {
    const double t_total0 = now_ms();
    const int opt_level = kd_vdec_read_knob(dir, "KD_VAE_OPT", 3);
    const int opt_clamped = (opt_level < 0) ? 0 : (opt_level > 3 ? 3 : opt_level);
    const int diag = kd_vdec_read_knob(dir, "KD_VAE_DIAG", 0);
    const int force_fail = kd_vdec_read_knob(dir, "KD_VAE_FAIL", 0);
    const int verify_on = kd_vdec_read_knob(dir, "KD_VAE_VERIFY", 1);

    char wp[640], pp[640];
    const int enc = qw == 2;
    snprintf(wp, sizeof(wp), "%s/%s.w", dir, enc ? "fvenc" : "vdec");
    snprintf(pp, sizeof(pp), "%s/%s.prm", dir, enc ? "fvenc" : "vdec");
    struct stat sw, sp;
    if (stat(wp, &sw) != 0 || stat(pp, &sp) != 0 || sw.st_size <= 0 || sp.st_size <= 0) {
        snprintf(reason_out, reason_sz, "missing_weights");
        return -2;
    }
    const size_t wsz = (size_t)sw.st_size, psz = (size_t)sp.st_size;
    const uint64_t whash = vd_weight_hash(wp, wsz, pp, psz);

    pthread_mutex_lock(&g_vdec_mtx);
    g_vd_enc = enc;

    /* Ensure NeuronAdapter is loaded */
    if (!g_vd.api_ready) {
        if (neuron_api_load(&g_vd.api) != 0 || !g_vd.api.mdla) {
            snprintf(reason_out, reason_sz, "no_mdla");
            vd_mark_disabled_locked(reason_out);
            pthread_mutex_unlock(&g_vdec_mtx);
            return -1;
        }
        g_vd.createAHWB = (CreateFromAHWB_t)dlsym(g_vd.api.lib, "NeuronMemory_createFromAHardwareBuffer");
        if (!g_vd.createAHWB || !g_vd.api.Execution_setInputFromMemory || !g_vd.api.Execution_setOutputFromMemory) {
            snprintf(reason_out, reason_sz, "no_ahwb_api");
            vd_mark_disabled_locked(reason_out);
            pthread_mutex_unlock(&g_vdec_mtx);
            return -1;
        }
        g_vd.l1_kb = kd_query_l1_kb(&g_vd.api, dir);
        if (!kd_probe_fp16_mdla(&g_vd.api, g_vd.l1_kb)) {
            snprintf(reason_out, reason_sz, "fp16_unsupported");
            vd_mark_disabled_locked(reason_out);
            pthread_mutex_unlock(&g_vdec_mtx);
            return -11;
        }
        g_vd.api_ready = 1;
    }

    {
        const int gf = qw != 1 && kd_vdec_read_knob(dir, "KD_VAE_GN", 1) != 0;
        if (gf != g_vd_gn_flat && g_vd.qw != 1) vd_state_free_locked();   /* the graphs kept were the other form's */
        g_vd_gn_flat = gf;
    }
    kd_forget_old(dir, "kd_vdec_", KD_VDEC_CACHE_END);
    char badpath[740], trypath[748];
    vd_format_bad_path(badpath, sizeof(badpath), dir, qw, &g_vd.api, g_vd.l1_kb, opt_clamped, H, W, whash);
    snprintf(trypath, sizeof(trypath), "%s.try", badpath);   /* there only while the graphs are compiled */
    if (verify_on != 0) {
        struct stat sb;
        if (stat(badpath, &sb) == 0) {
            snprintf(reason_out, reason_sz, "prev_verify_bad");
            vd_mark_disabled_locked(reason_out);
            pthread_mutex_unlock(&g_vdec_mtx);
            return -12;
        }
    }

    /* Prepare 3 stage graphs + 4 AHWBs if not already resident for (dir, H, W, qw, opt, whash) */
    double compile_ms = 0.0;
    int hits = 3;
    if (!g_vd.loaded || strcmp(g_vd.dir, dir) != 0 || g_vd.H != H || g_vd.W != W ||
        g_vd.qw != qw || g_vd.opt_level != opt_clamped || g_vd.whash != whash) {
        const double tc0 = now_ms();
        vd_state_free_locked();
        const uint8_t *wbuf = NULL;
        const float *pbuf = NULL;
        hits = 0;
        int err = 0;
        /* two compiles that never came to an end: the CPU from now on */
        struct stat st_try;
        const int tries = stat(trypath, &st_try) == 0 ? (int)st_try.st_size : 0;
        if (tries >= 2) {
            snprintf(reason_out, reason_sz, "compile_died");
            vd_mark_disabled_locked(reason_out);
            pthread_mutex_unlock(&g_vdec_mtx);
            return -13;
        }
        kd_write_file_atomic(trypath, "xx", (size_t)tries + 1);
        for (int s = 0; s < 3 && !err; s++) {
            int hit = 0;
            err = vd_prepare_stage_locked(dir, &wbuf, wsz, &pbuf, psz, wp, pp,
                                          H, W, qw, opt_clamped, whash, s, force_fail, verify_on != 0,
                                          &hit, reason_out, reason_sz);
            if (!err) hits += hit;
        }
        free((void *)wbuf);
        free((void *)pbuf);
        unlink(trypath);
        if (err) {
            vd_mark_disabled_locked(reason_out);
            pthread_mutex_unlock(&g_vdec_mtx);
            return err;
        }
        g_vd.need_verify = (verify_on != 0 && hits < 3) ? 1 : 0;

        const size_t hw = (size_t)H * (size_t)W;
        const size_t b_in  = hw * (enc ? 64u : 1u) * 32u * 2u;
        const size_t b_mid = hw * (enc ? 16u * 128u : 384u) * 2u;
        const size_t b_up1 = hw * (enc ? 512u : 16u * 192u) * 2u;
        const size_t b_out = hw * (enc ? 32u : 64u * 3u) * 2u;
        if (ahwb_alloc(&g_vd.api, g_vd.createAHWB, &g_vd.in_mem,  b_in)  != 0 ||
            ahwb_alloc(&g_vd.api, g_vd.createAHWB, &g_vd.mid_mem, b_mid) != 0 ||
            ahwb_alloc(&g_vd.api, g_vd.createAHWB, &g_vd.up1_mem, b_up1) != 0 ||
            ahwb_alloc(&g_vd.api, g_vd.createAHWB, &g_vd.out_mem, b_out) != 0 ||
            (enc && vd_masks_alloc(H, W) != 0)) {
            snprintf(reason_out, reason_sz, "ahwb_alloc_fail");
            vd_mark_disabled_locked(reason_out);
            pthread_mutex_unlock(&g_vdec_mtx);
            return -3;
        }
        snprintf(g_vd.dir, sizeof(g_vd.dir), "%s", dir);
        g_vd.H = H; g_vd.W = W; g_vd.qw = qw; g_vd.opt_level = opt_clamped; g_vd.whash = whash;
        g_vd.loaded = 1;
        compile_ms = now_ms() - tc0;
    }

    /* Pack CHW latent z [cin, H, W] -> NHWC fp16 in_mem [1, H, W, 32] */
    const double tio0 = now_ms();
    void *in_ptr = NULL;
    if (AHardwareBuffer_lock(g_vd.in_mem.buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &in_ptr) != 0 || !in_ptr) {
        snprintf(reason_out, reason_sz, "ahwb_lock_in");
        vd_mark_disabled_locked(reason_out);
        pthread_mutex_unlock(&g_vdec_mtx);
        return -4;
    }
    uint16_t *in_h = (uint16_t *)in_ptr;
    const int cin = enc ? 3 : qw ? 16 : 32;
    const int IH = enc ? 8 * ph : H, IW = enc ? 8 * pw : W, OW = enc ? 8 * W : W;   /* the picture; the canvas's row */
    if (enc && vd_masks_set(H, W, ph, pw) != 0) {
        AHardwareBuffer_unlock(g_vd.in_mem.buf, NULL);
        snprintf(reason_out, reason_sz, "ahwb_lock_mask");
        vd_mark_disabled_locked(reason_out);
        pthread_mutex_unlock(&g_vdec_mtx);
        return -4;
    }
    memset(in_h, 0, g_vd.in_mem.bytes);
    for (int r = 0; r < IH; r++) {
        for (int c = 0; c < IW; c++) {
            uint16_t *dst = in_h + ((size_t)r * (size_t)OW + (size_t)c) * 32u;
            const size_t pix = (size_t)r * (size_t)IW + (size_t)c;
            for (int ch = 0; ch < cin; ch++) {
                dst[ch] = f2h(z[(size_t)ch * (size_t)IH * (size_t)IW + pix]);
            }
        }
    }
    AHardwareBuffer_unlock(g_vd.in_mem.buf, NULL);
    double io_ms = now_ms() - tio0;

    const AhwbMem *const enc_in[3][4] = { { &g_vd.msk[0], &g_vd.msk[4], NULL }, { &g_vd.msk[1], &g_vd.msk[2], &g_vd.msk[4], NULL }, { &g_vd.msk[3], &g_vd.msk[4], &g_vd.msk[5], NULL } };
    /* Run 3 MDLA stages: g0 -> g1 -> g2 */
    double tg0 = now_ms();
    int r0 = (force_fail == 3) ? -103 : vd_run_stage(&g_vd.api, g_vd.cmp[0], &g_vd.in_mem, enc ? enc_in[0] : NULL, &g_vd.mid_mem);
    double g0_ms = now_ms() - tg0;
    if (r0 != 0) {
        snprintf(reason_out, reason_sz, "exec_fail(g0 rc=%d)", r0);
        vd_mark_disabled_locked(reason_out);
        pthread_mutex_unlock(&g_vdec_mtx);
        return r0;
    }
    if (diag) vd_diag_buf("g0_mid", &g_vd.mid_mem, g_vd.mid_mem.bytes / 2, NULL);

    double tg1 = now_ms();
    int r1 = vd_run_stage(&g_vd.api, g_vd.cmp[1], &g_vd.mid_mem, enc ? enc_in[1] : NULL, &g_vd.up1_mem);
    double g1_ms = now_ms() - tg1;
    if (r1 != 0) {
        snprintf(reason_out, reason_sz, "exec_fail(g1 rc=%d)", r1);
        vd_mark_disabled_locked(reason_out);
        pthread_mutex_unlock(&g_vdec_mtx);
        return r1;
    }
    if (diag) vd_diag_buf("g1_up1", &g_vd.up1_mem, g_vd.up1_mem.bytes / 2, NULL);

    double tg2 = now_ms();
    int r2 = vd_run_stage(&g_vd.api, g_vd.cmp[2], &g_vd.up1_mem, enc ? enc_in[2] : NULL, &g_vd.out_mem);
    double g2_ms = now_ms() - tg2;
    if (r2 != 0) {
        snprintf(reason_out, reason_sz, "exec_fail(g2 rc=%d)", r2);
        vd_mark_disabled_locked(reason_out);
        pthread_mutex_unlock(&g_vdec_mtx);
        return r2;
    }

    /* Unpack FP16 [8H, 8W, 3] -> ARGB8888 with mandatory NaN/Inf check */
    const double tio1 = now_ms();
    void *out_ptr = NULL;
    if (AHardwareBuffer_lock(g_vd.out_mem.buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL, &out_ptr) != 0 || !out_ptr) {
        snprintf(reason_out, reason_sz, "ahwb_lock_out");
        vd_mark_disabled_locked(reason_out);
        pthread_mutex_unlock(&g_vdec_mtx);
        return -4;
    }
    const uint16_t *out_h = (const uint16_t *)out_ptr;
    const int PH = 8 * H, PW = 8 * W;
    const size_t npix = (size_t)PH * (size_t)PW;
    int bad = (force_fail == 4) ? 1 : 0;
    float out_max = 0.0f;
    const size_t nlat = (size_t)ph * (size_t)pw;
    for (size_t i = 0; enc && i < nlat && !bad; i++) {
        for (size_t c = 0; c < 32u; c++) {
            const float a = h2f(out_h[((i / (size_t)pw) * (size_t)W + i % (size_t)pw) * 32u + c]);
            if (!isfinite(a)) { bad++; break; }
            if (fabsf(a) > out_max) out_max = fabsf(a);
            mean[c * nlat + i] = a;
        }
    }
    for (size_t i = 0; !enc && i < npix && !bad; i++) {
        uint32_t v = 0xFFu;
        for (int c = 0; c < 3; c++) {
            float a = h2f(out_h[i * 3u + (size_t)c]);
            if (!isfinite(a)) { bad++; break; }
            float av = fabsf(a);
            if (av > out_max) out_max = av;
            if (a < -1.0f) a = -1.0f; else if (a > 1.0f) a = 1.0f;
            v = (v << 8) | (uint32_t)((a + 1.0f) * 127.5f + 0.5f);
        }
        px[i] = v;
    }
    AHardwareBuffer_unlock(g_vd.out_mem.buf, NULL);
    io_ms += now_ms() - tio1;

    if (bad > 0) {
        snprintf(reason_out, reason_sz, "nan_output(%d)", bad);
        vd_mark_disabled_locked(reason_out);
        pthread_mutex_unlock(&g_vdec_mtx);
        return -6;
    }

    /* One-time CPU cross-check on first freshly-compiled tile (catches silent finite-value corruption):
     * - Pass: flush deferred .bin caches to disk (subsequent cache-hit runs pay 0 verify overhead).
     * - Fail (global MAE > 3/255, row/col bias > 6/255, or 64x64 patch max MAE > 12/255):
     *   reuse CPU tile-0 output directly in px, write versioned .bad marker, disable MDLA, return 0. */
    if (g_vd.need_verify && enc && nlat <= 48u * 48u) {      /* a larger picture is left to the piece kd_venc_dispatch sends after it */
        float *ref = (float *)malloc(nlat * 32u * sizeof(float));
        const double tv0 = now_ms();
        const int cr = ref ? kd_venc_cpu(dir, z, 8 * ph, 8 * pw, ref) : -3;
        if (cr == 0) {
            const double e = vd_rel_err(mean, ref, nlat * 32u);
            const int vfail = force_fail == 5 || !(e < 0.03);
            LOGI("vae verify %s: flux2 enc %dx%d rel=%.4f (cpu=%.2fs)", vfail ? "FAIL" : "PASS", 8 * pw, 8 * ph, e, (now_ms() - tv0) / 1e3);
            if (vfail) {
                memcpy(mean, ref, nlat * 32u * sizeof(float));
                free(ref);
                char bmsg[96];
                const int bml = snprintf(bmsg, sizeof(bmsg), "verify_fail rel=%.4f tag=%s\n", e, g_vd.api.mdla_tag);
                if (bml > 0) kd_write_file_atomic(badpath, bmsg, (size_t)bml);
                snprintf(reason_out, reason_sz, "verify_fail(rel=%.3f)", e);
                vd_mark_disabled_locked(reason_out);
                pthread_mutex_unlock(&g_vdec_mtx);
                return 0;
            }
            for (int s = 0; s < 3; s++) {
                if (g_vd.pending_cbuf[s] && g_vd.pending_csz[s] > 0 && g_vd.pending_cpath[s][0])
                    kd_write_file_atomic(g_vd.pending_cpath[s], g_vd.pending_cbuf[s], g_vd.pending_csz[s]);
            }
        } else {
            LOGE("vae verify skipped: cpu reference failed rc=%d", cr);
        }
        free(ref);
        vd_pending_free_locked();
    }
    if (g_vd.need_verify && !enc) {
        uint32_t *cpu_px = (uint32_t *)malloc(npix * sizeof(uint32_t));
        if (cpu_px) {
            const double tv0 = now_ms();
            int cr = kd_vdec_impl(dir, z, H, W, qw, cpu_px);
            const double cpu_ms = now_ms() - tv0;
            if (cr == 0) {
                double mae = 0.0, rc_bias = 0.0, p64 = 0.0;
                vd_compare_tiles_argb(px, cpu_px, PH, PW, &mae, &rc_bias, &p64);
                int vfail = (force_fail == 5) || (mae > 3.0) || (rc_bias > 6.0) || (p64 > 12.0);
                if (vfail) {
                    memcpy(px, cpu_px, npix * sizeof(uint32_t));
                    free(cpu_px);
                    /* Remove any partially cached .bin stages for this key so they are not reused */
                    for (int s = 0; s < 3; s++) {
                        char cp[720];
                        vd_format_cache_path(cp, sizeof(cp), dir, qw, s, g_vd.api.mdla_tag, g_vd.l1_kb, opt_clamped, H, W, whash);
                        unlink(cp);
                    }
                    char bmsg[256];
                    int bml = snprintf(bmsg, sizeof(bmsg),
                                       "verify_fail mae=%.2f patch64=%.2f rc_bias=%.2f tag=%s nv=%u.%u.%u l1=%u\n",
                                       mae, p64, rc_bias, g_vd.api.mdla_tag,
                                       (unsigned)g_vd.api.version.major, (unsigned)g_vd.api.version.minor,
                                       (unsigned)g_vd.api.version.patch, g_vd.l1_kb);
                    if (bml > 0) kd_write_file_atomic(badpath, bmsg, (size_t)bml);
                    snprintf(reason_out, reason_sz, "verify_fail(mae=%.1f,p64=%.1f,rc=%.1f)", mae, p64, rc_bias);
                    LOGE("vae verify FAIL: %s %dx%d mae=%.2f/255 patch64=%.2f/255 rc_bias=%.2f/255 (cpu=%.2fs) -> reused CPU tile0 & disabled MDLA",
                         qw == 2 ? "flux2 enc" : qw ? "qwen" : "flux2", PW, PH, mae, p64, rc_bias, cpu_ms / 1e3);
                    vd_mark_disabled_locked(reason_out);
                    pthread_mutex_unlock(&g_vdec_mtx);
                    return 0;
                }
                LOGI("vae verify PASS: %s %dx%d mae=%.2f/255 patch64=%.2f/255 rc_bias=%.2f/255 (cpu=%.2fs)",
                     qw == 2 ? "flux2 enc" : qw ? "qwen" : "flux2", PW, PH, mae, p64, rc_bias, cpu_ms / 1e3);
                for (int s = 0; s < 3; s++) {
                    if (g_vd.pending_cbuf[s] && g_vd.pending_csz[s] > 0 && g_vd.pending_cpath[s][0]) {
                        int wr = kd_write_file_atomic(g_vd.pending_cpath[s], g_vd.pending_cbuf[s], g_vd.pending_csz[s]);
                        if (wr != 0) LOGI("vae g%d cache write failed rc=%d (%s)", s, wr, g_vd.pending_cpath[s]);
                    }
                }
                vd_pending_free_locked();
            } else {
                LOGE("vae verify skipped: cpu reference failed rc=%d", cr);
                vd_pending_free_locked();
            }
            free(cpu_px);
        } else {
            LOGE("vae verify skipped: cpu_px alloc failed");
            vd_pending_free_locked();
        }
    }

    const double cache_mb = (double)(g_vd.cache_bytes[0] + g_vd.cache_bytes[1] + g_vd.cache_bytes[2]) / (1024.0 * 1024.0);
    const double ahwb_mb = (double)(g_vd.in_mem.bytes + g_vd.mid_mem.bytes + g_vd.up1_mem.bytes + g_vd.out_mem.bytes) / (1024.0 * 1024.0);
    if (diag) LOGI("DIAG vae g2_out: max=%.3f nan=0", out_max);
    LOGI("vae mdla: %s %dx%d tile=%.2fs (g0=%.0fms g1=%.0fms g2=%.0fms io=%.0fms) compile=%.2fs (hit=%d/3 cache=%.1fMB) ahwb=%.1fMB | avail=%lldMB rss=%lldMB",
         qw == 2 ? "flux2 enc" : qw ? "qwen" : "flux2", PW, PH, (now_ms() - t_total0) / 1e3, g0_ms, g1_ms, g2_ms, io_ms,
         compile_ms / 1e3, hits, cache_mb, ahwb_mb, read_mem_avail_mb(), read_rss_mb());

    pthread_mutex_unlock(&g_vdec_mtx);
    return 0;
}

/* ---------------- Unified Entrypoint (MDLA when enabled, else automatic CPU fallback) ---------------- */
static int kd_vdec_dispatch(const char *dir, const float *z, int H, int W, int qw, uint32_t *px) {
    const int PW = 8 * W, PH = 8 * H;
    char reason[160] = "switch_off";

    /* Default OFF (0) until on-device numerical check completes; enable with KD_VAE_MDLA=1 */
    const int use_mdla = kd_vdec_read_knob(dir, "KD_VAE_MDLA", 0);
    if (use_mdla != 0) {
        if (atomic_load(&g_vdec_mdla_disabled[0])) {
            pthread_mutex_lock(&g_vdec_mtx);
            snprintf(reason, sizeof(reason), "prev_fail:%s", g_vdec_disable_reason[0]);
            pthread_mutex_unlock(&g_vdec_mtx);
        } else {
            int mr = kd_vdec_mdla_try(dir, z, H, W, qw, px, NULL, 0, 0, reason, sizeof(reason));
            if (mr == 0) return 0;
            /* Fall through to CPU kd_vdec_impl for this tile (device is already marked sticky-disabled) */
        }
    }

    const double t0 = now_ms();
    int r = kd_vdec_impl(dir, z, H, W, qw, px);
    LOGI("vae cpu: %s %dx%d tile=%.2fs (reason=%s rc=%d)",
         qw == 2 ? "flux2 enc" : qw ? "qwen" : "flux2", PW, PH, (now_ms() - t0) / 1e3, reason, r);
    return r;
}

/* freshly made graphs that a large picture went through are compared with the CPU on a piece of it. 0: they agree, or were compared before */
static int vd_enc_piece(const char *dir, const float *rgb, int H, int W, int ch, int cw) {
    pthread_mutex_lock(&g_vdec_mtx);
    const int due = g_vd.loaded && g_vd.qw == 2 && g_vd.need_verify;
    pthread_mutex_unlock(&g_vdec_mtx);
    if (!due) return 0;
    const int h = H < 256 ? H : 256, w = W < 256 ? W : 256, y0 = (H - h) / 2, x0 = (W - w) / 2;
    float *x = (float *)malloc((size_t)3 * (size_t)h * (size_t)w * 4), *m = (float *)malloc((size_t)32 * (size_t)(h / 8) * (size_t)(w / 8) * 4);
    char reason[160];
    int r = -3;
    if (x && m) {
        for (int c = 0; c < 3; c++) for (int y = 0; y < h; y++)
            memcpy(x + ((size_t)c * h + y) * w, rgb + ((size_t)c * H + y0 + y) * W + x0, (size_t)w * 4);
        r = kd_vdec_mdla_try(dir, x, ch, cw, 2, NULL, m, h / 8, w / 8, reason, sizeof(reason));
        if (!r && atomic_load(&g_vdec_mdla_disabled[1])) r = -12;
    }
    free(x); free(m);
    return r;
}

/* rgb [3, H, W] in -1..1 (multiples of 16) -> the latent's mean [32, H/8, W/8]: on the NPU, else on the CPU. 0 when done, 1 when the CPU did it */
enum { KD_VENC_SIDE = 1024, KD_VENC_LONG = 1344 };      /* the canvases: for references, and for a start picture with a longer side */
static int kd_venc_dispatch(const char *dir, const float *rgb, int H, int W, float *mean) {
    char reason[160] = "switch_off";
    if (H < 16 || W < 16 || H % 16 || W % 16) return -1;
    if (kd_vdec_read_knob(dir, "KD_VAE_MDLA", 0) && kd_vdec_read_knob(dir, "KD_VENC_MDLA", 1)) {
        if (atomic_load(&g_vdec_mdla_disabled[1])) snprintf(reason, sizeof(reason), "prev_fail");
        else {
            /* the smaller canvas it fits, else the picture's own size */
            const int side = H > W ? H : W, cv = side <= KD_VENC_SIDE ? KD_VENC_SIDE : side <= KD_VENC_LONG ? KD_VENC_LONG : 0;
            const int ch = (cv ? cv : H) / 8, cw = (cv ? cv : W) / 8;
            if (kd_vdec_mdla_try(dir, rgb, ch, cw, 2, NULL, mean, H / 8, W / 8, reason, sizeof(reason)) == 0 && vd_enc_piece(dir, rgb, H, W, ch, cw) == 0) return 0;
        }
    }
    const int r = kd_venc_cpu(dir, rgb, H, W, mean);
    LOGI("venc cpu: %dx%d (reason=%s rc=%d)", W, H, reason, r);
    return r ? r : 1;
}

#if !defined(KD_HOST_TEST) && !defined(KD_VDEC_MDLA_HOST_TEST)
JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nVenc(
    JNIEnv *env, jclass cls, jstring jdir, jfloatArray jrgb, jint H, jint W, jfloatArray jmean
) {
    (void)cls;
    if (H < 16 || W < 16 || H > 4096 || W > 4096 || (*env)->GetArrayLength(env, jrgb) < 3 * H * W ||
        (*env)->GetArrayLength(env, jmean) < 32 * (H / 8) * (W / 8)) return -1;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    jfloat *x = (*env)->GetFloatArrayElements(env, jrgb, NULL);
    jfloat *m = (*env)->GetFloatArrayElements(env, jmean, NULL);
    const int r = dir && x && m ? kd_venc_dispatch(dir, x, H, W, m) : -3;
    if (m) (*env)->ReleaseFloatArrayElements(env, jmean, m, r >= 0 ? 0 : JNI_ABORT);
    if (x) (*env)->ReleaseFloatArrayElements(env, jrgb, x, JNI_ABORT);
    if (dir) (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return r;
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nVdec(
    JNIEnv *env, jclass cls, jstring jdir, jfloatArray jz, jint H, jint W, jint qw, jintArray jpx
) {
    (void)cls;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    jfloat *z = (*env)->GetFloatArrayElements(env, jz, NULL);
    jint *px = (*env)->GetIntArrayElements(env, jpx, NULL);
    int r = kd_vdec_dispatch(dir, z, H, W, qw, (uint32_t *)px);
    (*env)->ReleaseFloatArrayElements(env, jz, z, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, jpx, px, r == 0 ? 0 : JNI_ABORT);
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return r;
}

JNIEXPORT void JNICALL Java_dev_kroma_open_DEngine_nVdecDrop(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    kd_vdec_mdla_drop();
}
#endif /* !KD_HOST_TEST && !KD_VDEC_MDLA_HOST_TEST */

#endif /* KD_VDEC_MDLA_INC */
