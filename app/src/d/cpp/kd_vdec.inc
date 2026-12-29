/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_vdec.inc (included by kd_engine.c) -- 8-thread ARM NEON CPU VAE decoder for Metheus-D.
 * Runs converted VAE decoders directly from <dir>/vdec.w + vdec.prm (block-tiled fp16 weights).
 * Supports both qw=1 (Wan2.1 / Qwen-Image 16-channel VAE, Anima) and qw=0 (32-channel VAE).
 */
#ifndef KD_VDEC_INC
#define KD_VDEC_INC

enum { KD_VD_NT = 8 };

typedef struct {
    const uint8_t *w;   /* current pointer into vdec.w (fp16 HMX layout) */
    const float *p;     /* current pointer into vdec.prm (fp32) */
    float *a, *b, *c;   /* ping-pong HWC fp32 activation buffers */
    int h, w_px, qw;
} KdVdec;

static inline int kd_vd_cp(int co) { return (co + 63) & ~63; }

/* 4x4 tiled NEON matmul: out[np, co_stride] (+)= inp[np, K] @ W[co_out, K]^T + bias[co_out] */
static void kd_vd_gemm_tile(
    const float *inp, const float *W, const float *bias, float *out,
    int np, int K, int co_out, int co_stride, int add
) {
    int p = 0;
#if defined(__aarch64__)
    for (; p + 4 <= np; p += 4) {
        const float *x0 = inp + (size_t)(p + 0) * K;
        const float *x1 = inp + (size_t)(p + 1) * K;
        const float *x2 = inp + (size_t)(p + 2) * K;
        const float *x3 = inp + (size_t)(p + 3) * K;
        float *y0 = out + (size_t)(p + 0) * co_stride;
        float *y1 = out + (size_t)(p + 1) * co_stride;
        float *y2 = out + (size_t)(p + 2) * co_stride;
        float *y3 = out + (size_t)(p + 3) * co_stride;
        int r = 0;
        for (; r + 4 <= co_out; r += 4) {
            const float *w0 = W + (size_t)(r + 0) * K;
            const float *w1 = W + (size_t)(r + 1) * K;
            const float *w2 = W + (size_t)(r + 2) * K;
            const float *w3 = W + (size_t)(r + 3) * K;
            float32x4_t c00 = vdupq_n_f32(0.f), c01 = vdupq_n_f32(0.f), c02 = vdupq_n_f32(0.f), c03 = vdupq_n_f32(0.f);
            float32x4_t c10 = vdupq_n_f32(0.f), c11 = vdupq_n_f32(0.f), c12 = vdupq_n_f32(0.f), c13 = vdupq_n_f32(0.f);
            float32x4_t c20 = vdupq_n_f32(0.f), c21 = vdupq_n_f32(0.f), c22 = vdupq_n_f32(0.f), c23 = vdupq_n_f32(0.f);
            float32x4_t c30 = vdupq_n_f32(0.f), c31 = vdupq_n_f32(0.f), c32 = vdupq_n_f32(0.f), c33 = vdupq_n_f32(0.f);
            for (int k = 0; k < K; k += 4) {
                float32x4_t vx0 = vld1q_f32(x0 + k), vx1 = vld1q_f32(x1 + k);
                float32x4_t vx2 = vld1q_f32(x2 + k), vx3 = vld1q_f32(x3 + k);
                float32x4_t vw0 = vld1q_f32(w0 + k), vw1 = vld1q_f32(w1 + k);
                float32x4_t vw2 = vld1q_f32(w2 + k), vw3 = vld1q_f32(w3 + k);
                c00 = vfmaq_f32(c00, vx0, vw0); c01 = vfmaq_f32(c01, vx0, vw1); c02 = vfmaq_f32(c02, vx0, vw2); c03 = vfmaq_f32(c03, vx0, vw3);
                c10 = vfmaq_f32(c10, vx1, vw0); c11 = vfmaq_f32(c11, vx1, vw1); c12 = vfmaq_f32(c12, vx1, vw2); c13 = vfmaq_f32(c13, vx1, vw3);
                c20 = vfmaq_f32(c20, vx2, vw0); c21 = vfmaq_f32(c21, vx2, vw1); c22 = vfmaq_f32(c22, vx2, vw2); c23 = vfmaq_f32(c23, vx2, vw3);
                c30 = vfmaq_f32(c30, vx3, vw0); c31 = vfmaq_f32(c31, vx3, vw1); c32 = vfmaq_f32(c32, vx3, vw2); c33 = vfmaq_f32(c33, vx3, vw3);
            }
            float b0 = bias[r + 0], b1 = bias[r + 1], b2 = bias[r + 2], b3 = bias[r + 3];
            float s00 = vaddvq_f32(c00) + b0, s01 = vaddvq_f32(c01) + b1, s02 = vaddvq_f32(c02) + b2, s03 = vaddvq_f32(c03) + b3;
            float s10 = vaddvq_f32(c10) + b0, s11 = vaddvq_f32(c11) + b1, s12 = vaddvq_f32(c12) + b2, s13 = vaddvq_f32(c13) + b3;
            float s20 = vaddvq_f32(c20) + b0, s21 = vaddvq_f32(c21) + b1, s22 = vaddvq_f32(c22) + b2, s23 = vaddvq_f32(c23) + b3;
            float s30 = vaddvq_f32(c30) + b0, s31 = vaddvq_f32(c31) + b1, s32 = vaddvq_f32(c32) + b2, s33 = vaddvq_f32(c33) + b3;
            if (add) {
                y0[r + 0] += s00; y0[r + 1] += s01; y0[r + 2] += s02; y0[r + 3] += s03;
                y1[r + 0] += s10; y1[r + 1] += s11; y1[r + 2] += s12; y1[r + 3] += s13;
                y2[r + 0] += s20; y2[r + 1] += s21; y2[r + 2] += s22; y2[r + 3] += s23;
                y3[r + 0] += s30; y3[r + 1] += s31; y3[r + 2] += s32; y3[r + 3] += s33;
            } else {
                y0[r + 0] = s00; y0[r + 1] = s01; y0[r + 2] = s02; y0[r + 3] = s03;
                y1[r + 0] = s10; y1[r + 1] = s11; y1[r + 2] = s12; y1[r + 3] = s13;
                y2[r + 0] = s20; y2[r + 1] = s21; y2[r + 2] = s22; y2[r + 3] = s23;
                y3[r + 0] = s30; y3[r + 1] = s31; y3[r + 2] = s32; y3[r + 3] = s33;
            }
        }
        for (; r < co_out; r++) {
            const float *wr = W + (size_t)r * K;
            float b = bias[r];
            float s0 = kd_dot_f32(x0, wr, K) + b;
            float s1 = kd_dot_f32(x1, wr, K) + b;
            float s2 = kd_dot_f32(x2, wr, K) + b;
            float s3 = kd_dot_f32(x3, wr, K) + b;
            if (add) { y0[r] += s0; y1[r] += s1; y2[r] += s2; y3[r] += s3; }
            else     { y0[r] = s0;  y1[r] = s1;  y2[r] = s2;  y3[r] = s3;  }
        }
    }
#endif
    for (; p < np; p++) {
        const float *xp = inp + (size_t)p * K;
        float *yp = out + (size_t)p * co_stride;
        for (int r = 0; r < co_out; r++) {
            float s = kd_dot_f32(xp, W + (size_t)r * K, K) + bias[r];
            if (add) yp[r] += s; else yp[r] = s;
        }
    }
}

typedef struct {
    const float *in, *W, *bias;
    float *out;
    int sh, sw, oh, ow, ci, co_out, co_stride, kz, up2, add, r0, r1;   /* up2: 1 the input doubled first, 2 every second pixel (the odd ones) kept */
} KdVdConvJob;

static void *kd_vd_conv_worker(void *a_) {
    const KdVdConvJob *j = (const KdVdConvJob *)a_;
    const int ci = j->ci, K = j->kz == 3 ? 9 * ci : ci;
    const int lh = j->up2 == 2 ? j->sh : j->oh, lw = j->up2 == 2 ? j->sw : j->ow;
    enum { BS = 16 };
    float *im2col = j->kz == 3 ? malloc((size_t)BS * K * 4) : NULL;
    for (int r = j->r0; r < j->r1; r++) {
        if (j->kz == 1) {
            const float *src = j->in + (size_t)r * j->ow * ci;
            float *dst = j->out + (size_t)r * j->ow * j->co_stride;
            kd_vd_gemm_tile(src, j->W, j->bias, dst, j->ow, K, j->co_out, j->co_stride, j->add);
            continue;
        }
        for (int c0 = 0; c0 < j->ow; c0 += BS) {
            int np = j->ow - c0 < BS ? j->ow - c0 : BS;
            for (int p = 0; p < np; p++) {
                int c = c0 + p;
                float *dst_row = im2col + (size_t)p * K;
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = (j->up2 == 2 ? 2 * r + 1 : r) + dy;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = (j->up2 == 2 ? 2 * c + 1 : c) + dx;
                        float *seg = dst_row + (size_t)(3 * (dy + 1) + (dx + 1)) * ci;
                        if (ny < 0 || ny >= lh || nx < 0 || nx >= lw) {
                            memset(seg, 0, (size_t)ci * 4);
                        } else {
                            int sy = j->up2 == 1 ? (ny >> 1) : ny;
                            int sx = j->up2 == 1 ? (nx >> 1) : nx;
                            memcpy(seg, j->in + ((size_t)sy * j->sw + sx) * ci, (size_t)ci * 4);
                        }
                    }
                }
            }
            float *dst = j->out + ((size_t)r * j->ow + c0) * j->co_stride;
            kd_vd_gemm_tile(im2col, j->W, j->bias, dst, np, K, j->co_out, j->co_stride, j->add);
        }
    }
    free(im2col);
    return NULL;
}

static void kd_vd_conv_ex(KdVdec *d, const float *in, float *out, int ci, int co, int kz, int up2, int add, int co_out) {
    const int K = kz == 3 ? 9 * ci : ci;
    const int cp = kd_vd_cp(co);
    const uint8_t *w_raw = d->w;
    const float *bias = d->p;
    d->w += (size_t)K * cp * 2;
    d->p += co;

    const int ng_need = (co_out + 63) / 64;
    float *W = malloc((size_t)ng_need * 64 * K * 4);
    if (!W) return;
    for (int g = 0; g < ng_need; g++) {
        kd_unpack_group_f32(w_raw, W + (size_t)g * 64 * K, cp, K, g, 0);
    }

    const int sh = d->h, sw = d->w_px;
    const int oh = up2 == 1 ? 2 * sh : up2 == 2 ? sh / 2 : sh, ow = up2 == 1 ? 2 * sw : up2 == 2 ? sw / 2 : sw;
    const int co_stride = co_out;

    pthread_t th[KD_VD_NT];
    KdVdConvJob jb[KD_VD_NT];
    int st[KD_VD_NT];
    for (int t = 0; t < KD_VD_NT; t++) {
        jb[t] = (KdVdConvJob){ in, W, bias, out, sh, sw, oh, ow, ci, co_out, co_stride, kz, up2, add, oh * t / KD_VD_NT, oh * (t + 1) / KD_VD_NT };
        st[t] = t && jb[t].r0 < jb[t].r1 && !pthread_create(&th[t], NULL, kd_vd_conv_worker, &jb[t]);
        if (t && !st[t] && jb[t].r0 < jb[t].r1) kd_vd_conv_worker(&jb[t]);
    }
    if (jb[0].r0 < jb[0].r1) kd_vd_conv_worker(&jb[0]);
    for (int t = 1; t < KD_VD_NT; t++) if (st[t]) pthread_join(th[t], NULL);
    free(W);
}

static inline void kd_vd_conv(KdVdec *d, const float *in, float *out, int ci, int co, int kz, int add) {
    kd_vd_conv_ex(d, in, out, ci, co, kz, 0, add, co);
}

/* Pixel-wise RMSNorm (qw=1) or 32-group GroupNorm (qw=0) + optional SiLU */
typedef struct {
    const float *x, *gam, *bet, *mean, *rstd;
    float *y;
    int c, gs, silu, qw, p0, p1;
    double sum[32], sq[32];
} KdVdNormJob;

static void *kd_vd_rms_worker(void *a_) {
    const KdVdNormJob *j = (const KdVdNormJob *)a_;
    const int c = j->c;
    for (int p = j->p0; p < j->p1; p++) {
        const float *xi = j->x + (size_t)p * c;
        float *yo = j->y + (size_t)p * c;
        double s2 = 0.0;
        for (int k = 0; k < c; k++) s2 += (double)xi[k] * xi[k];
        float rs = 1.0f / sqrtf((float)(s2 / c) + 1e-12f);
        if (j->silu) {
            for (int k = 0; k < c; k++) {
                float v = xi[k] * rs * j->gam[k];
                yo[k] = v / (1.0f + expf(-v));
            }
        } else {
            for (int k = 0; k < c; k++) yo[k] = xi[k] * rs * j->gam[k];
        }
    }
    return NULL;
}

static void *kd_vd_gn_stats_worker(void *a_) {
    KdVdNormJob *j = (KdVdNormJob *)a_;
    const int c = j->c, gs = j->gs;
    double s[32] = {0}, q[32] = {0};
    for (int p = j->p0; p < j->p1; p++) {
        const float *xi = j->x + (size_t)p * c;
        for (int g = 0; g < 32; g++) {
            const float *xg = xi + g * gs;
            double sg = 0.0, qg = 0.0;
            for (int k = 0; k < gs; k++) { double v = xg[k]; sg += v; qg += v * v; }
            s[g] += sg; q[g] += qg;
        }
    }
    for (int g = 0; g < 32; g++) { j->sum[g] = s[g]; j->sq[g] = q[g]; }
    return NULL;
}

static void *kd_vd_gn_apply_worker(void *a_) {
    const KdVdNormJob *j = (const KdVdNormJob *)a_;
    const int c = j->c, gs = j->gs;
    for (int p = j->p0; p < j->p1; p++) {
        const float *xi = j->x + (size_t)p * c;
        float *yo = j->y + (size_t)p * c;
        for (int g = 0; g < 32; g++) {
            const float m = j->mean[g], rs = j->rstd[g];
            for (int k = 0; k < gs; k++) {
                int idx = g * gs + k;
                float v = (xi[idx] - m) * rs * j->gam[idx] + j->bet[idx];
                yo[idx] = j->silu ? (v / (1.0f + expf(-v))) : v;
            }
        }
    }
    return NULL;
}

static void kd_vd_norm(KdVdec *d, const float *x, float *y, int c, float eps, int silu) {
    const int M = d->h * d->w_px;
    if (d->qw) {
        const float *gam = d->p;
        d->p += c;
        pthread_t th[KD_VD_NT]; KdVdNormJob jb[KD_VD_NT]; int st[KD_VD_NT];
        for (int t = 0; t < KD_VD_NT; t++) {
            memset(&jb[t], 0, sizeof(jb[t]));
            jb[t].x = x; jb[t].y = y; jb[t].gam = gam; jb[t].c = c; jb[t].silu = silu; jb[t].qw = 1;
            jb[t].p0 = M * t / KD_VD_NT; jb[t].p1 = M * (t + 1) / KD_VD_NT;
            st[t] = t && jb[t].p0 < jb[t].p1 && !pthread_create(&th[t], NULL, kd_vd_rms_worker, &jb[t]);
            if (t && !st[t] && jb[t].p0 < jb[t].p1) kd_vd_rms_worker(&jb[t]);
        }
        if (jb[0].p0 < jb[0].p1) kd_vd_rms_worker(&jb[0]);
        for (int t = 1; t < KD_VD_NT; t++) if (st[t]) pthread_join(th[t], NULL);
        return;
    }
    const float *gam = d->p, *bet = d->p + c;
    d->p += 2 * c;
    const int gs = c / 32;
    pthread_t th[KD_VD_NT]; KdVdNormJob jb[KD_VD_NT]; int st[KD_VD_NT];
    for (int t = 0; t < KD_VD_NT; t++) {
        memset(&jb[t], 0, sizeof(jb[t]));
        jb[t].x = x; jb[t].c = c; jb[t].gs = gs;
        jb[t].p0 = M * t / KD_VD_NT; jb[t].p1 = M * (t + 1) / KD_VD_NT;
        st[t] = t && jb[t].p0 < jb[t].p1 && !pthread_create(&th[t], NULL, kd_vd_gn_stats_worker, &jb[t]);
        if (t && !st[t] && jb[t].p0 < jb[t].p1) kd_vd_gn_stats_worker(&jb[t]);
    }
    if (jb[0].p0 < jb[0].p1) kd_vd_gn_stats_worker(&jb[0]);
    for (int t = 1; t < KD_VD_NT; t++) if (st[t]) pthread_join(th[t], NULL);
    float mean[32], rstd[32];
    const double n = (double)M * gs;
    for (int g = 0; g < 32; g++) {
        double s = 0.0, q = 0.0;
        for (int t = 0; t < KD_VD_NT; t++) { s += jb[t].sum[g]; q += jb[t].sq[g]; }
        double mm = s / n, va = q / n - mm * mm;
        mean[g] = (float)mm;
        rstd[g] = (float)(1.0 / sqrt((va > 0.0 ? va : 0.0) + (double)eps));
    }
    for (int t = 0; t < KD_VD_NT; t++) {
        jb[t].y = y; jb[t].gam = gam; jb[t].bet = bet; jb[t].mean = mean; jb[t].rstd = rstd; jb[t].silu = silu;
        st[t] = t && jb[t].p0 < jb[t].p1 && !pthread_create(&th[t], NULL, kd_vd_gn_apply_worker, &jb[t]);
        if (t && !st[t] && jb[t].p0 < jb[t].p1) kd_vd_gn_apply_worker(&jb[t]);
    }
    if (jb[0].p0 < jb[0].p1) kd_vd_gn_apply_worker(&jb[0]);
    for (int t = 1; t < KD_VD_NT; t++) if (st[t]) pthread_join(th[t], NULL);
}

static void kd_vd_res(KdVdec *d, int ci, int co) {
    kd_vd_norm(d, d->a, d->b, ci, 1e-6f, 1);
    kd_vd_conv(d, d->b, d->c, ci, co, 3, 0);
    kd_vd_norm(d, d->c, d->b, co, 1e-6f, 1);
    if (ci == co) {
        kd_vd_conv(d, d->b, d->a, co, co, 3, 1);
    } else {
        kd_vd_conv(d, d->b, d->c, co, co, 3, 0);
        kd_vd_conv(d, d->a, d->c, ci, co, 1, 1);
        float *t = d->a; d->a = d->c; d->c = t;
    }
}

typedef struct { const float *q, *k, *v; float *o; int M, ch, t0, t1; } KdVdAttnJob;
static void *kd_vd_attn_worker(void *a_) {
    const KdVdAttnJob *j = (const KdVdAttnJob *)a_;
    const int M = j->M, ch = j->ch;
    const float sc = 1.0f / sqrtf((float)ch);
    float *pr = malloc((size_t)M * 4);
    if (!pr) return NULL;
    for (int t = j->t0; t < j->t1; t++) {
        const float *qt = j->q + (size_t)t * ch;
        float mx = -1e30f;
        for (int s = 0; s < M; s++) {
            float d = kd_dot_f32(qt, j->k + (size_t)s * ch, ch) * sc;
            pr[s] = d;
            if (d > mx) mx = d;
        }
        float z = 0.0f;
        for (int s = 0; s < M; s++) { float e = expf(pr[s] - mx); pr[s] = e; z += e; }
        float iz = 1.0f / z;
        float *ot = j->o + (size_t)t * ch;
        memset(ot, 0, (size_t)ch * 4);
        for (int s = 0; s < M; s++) {
            float w = pr[s] * iz;
            if (w > 1e-7f) kd_axpy_f32(ot, j->v + (size_t)s * ch, w, ch);
        }
    }
    free(pr);
    return NULL;
}

static void kd_vd_attn(KdVdec *d, int ch) {
    const int M = d->h * d->w_px;
    kd_vd_norm(d, d->a, d->b, ch, 1e-6f, 0);
    float *q = malloc((size_t)M * ch * 4);
    float *k = malloc((size_t)M * ch * 4);
    float *v = malloc((size_t)M * ch * 4);
    float *o = malloc((size_t)M * ch * 4);
    if (!q || !k || !v || !o) { free(q); free(k); free(v); free(o); return; }
    kd_vd_conv(d, d->b, q, ch, ch, 1, 0);
    kd_vd_conv(d, d->b, k, ch, ch, 1, 0);
    kd_vd_conv(d, d->b, v, ch, ch, 1, 0);

    pthread_t th[KD_VD_NT]; KdVdAttnJob jb[KD_VD_NT]; int st[KD_VD_NT];
    for (int t = 0; t < KD_VD_NT; t++) {
        jb[t] = (KdVdAttnJob){ q, k, v, o, M, ch, M * t / KD_VD_NT, M * (t + 1) / KD_VD_NT };
        st[t] = t && jb[t].t0 < jb[t].t1 && !pthread_create(&th[t], NULL, kd_vd_attn_worker, &jb[t]);
        if (t && !st[t] && jb[t].t0 < jb[t].t1) kd_vd_attn_worker(&jb[t]);
    }
    if (jb[0].t0 < jb[0].t1) kd_vd_attn_worker(&jb[0]);
    for (int t = 1; t < KD_VD_NT; t++) if (st[t]) pthread_join(th[t], NULL);

    kd_vd_conv(d, o, d->a, ch, ch, 1, 1);
    free(q); free(k); free(v); free(o);
}

static void kd_vd_up(KdVdec *d, int ci, int co) {
    kd_vd_conv_ex(d, d->a, d->c, ci, co, 3, 1, 0, co);
    d->h *= 2;
    d->w_px *= 2;
    float *t = d->a; d->a = d->c; d->c = t;
}

static int kd_vdec_impl(const char *dir, const float *z, int H, int W, int qw, uint32_t *px) {
    double t0 = now_ms();
    char wp[640], pp[640];
    snprintf(wp, sizeof(wp), "%s/vdec.w", dir);
    snprintf(pp, sizeof(pp), "%s/vdec.prm", dir);
    struct stat sw, sp;
    if (stat(wp, &sw) != 0 || stat(pp, &sp) != 0 || sw.st_size <= 0 || sp.st_size <= 0) {
        LOGE("vdec missing files in %s", dir);
        return -2;
    }
    uint8_t *wbuf = malloc((size_t)sw.st_size);
    float *pbuf = malloc((size_t)sp.st_size);
    if (!wbuf || !pbuf || read_exact(wp, wbuf, (size_t)sw.st_size) != 0 || read_exact(pp, pbuf, (size_t)sp.st_size) != 0) {
        free(wbuf); free(pbuf);
        LOGE("vdec read failed in %s", dir);
        return -2;
    }

    /* Max activation buffer: qw=1 peaks at 8H*8W*96 = 6144*H*W; qw=0 peaks at 8H*8W*192 = 12288*H*W */
    const size_t max_el = (size_t)H * W * (qw ? 6144 : 12288);
    float *ba = malloc(max_el * 4);
    float *bb = malloc(max_el * 4);
    float *bc = malloc(max_el * 4);
    if (!ba || !bb || !bc) {
        free(ba); free(bb); free(bc); free(wbuf); free(pbuf);
        LOGE("vdec OOM (%zu MB x 3)", (max_el * 4) >> 20);
        return -3;
    }

    /* Pack CHW latent z [cin, H, W] -> HWC a [H, W, 32] */
    const int cin = qw ? 16 : 32;
    memset(ba, 0, (size_t)H * W * 32 * 4);
    for (int ch = 0; ch < cin; ch++) {
        for (int r = 0; r < H; r++) {
            for (int c = 0; c < W; c++) {
                ba[((size_t)r * W + c) * 32 + ch] = z[((size_t)ch * H + r) * W + c];
            }
        }
    }

    KdVdec d = { wbuf, pbuf, ba, bb, bc, H, W, qw };
    if (qw) {
        kd_vd_conv(&d, d.a, d.c, 32, 32, 1, 0);   { float *t = d.a; d.a = d.c; d.c = t; }
        kd_vd_conv(&d, d.a, d.c, 32, 384, 3, 0);  { float *t = d.a; d.a = d.c; d.c = t; }
        kd_vd_res(&d, 384, 384);
        kd_vd_attn(&d, 384);
        kd_vd_res(&d, 384, 384);
        kd_vd_res(&d, 384, 384);
        kd_vd_res(&d, 384, 384);
        kd_vd_res(&d, 384, 384);
        kd_vd_up(&d, 384, 192);
        kd_vd_res(&d, 192, 384);
        kd_vd_res(&d, 384, 384);
        kd_vd_res(&d, 384, 384);
        kd_vd_up(&d, 384, 192);
        kd_vd_res(&d, 192, 192);
        kd_vd_res(&d, 192, 192);
        kd_vd_res(&d, 192, 192);
        kd_vd_up(&d, 192, 96);
        kd_vd_res(&d, 96, 96);
        kd_vd_res(&d, 96, 96);
        kd_vd_res(&d, 96, 96);
        kd_vd_norm(&d, d.a, d.b, 96, 1e-12f, 1);  { float *t = d.a; d.a = d.b; d.b = t; }
        kd_vd_conv_ex(&d, d.a, d.c, 96, 64, 3, 0, 0, 3); { float *t = d.a; d.a = d.c; d.c = t; }
    } else {
        kd_vd_conv(&d, d.a, d.c, 32, 32, 1, 0);   { float *t = d.a; d.a = d.c; d.c = t; }
        kd_vd_conv(&d, d.a, d.c, 32, 384, 3, 0);  { float *t = d.a; d.a = d.c; d.c = t; }
        kd_vd_res(&d, 384, 384);
        kd_vd_attn(&d, 384);
        kd_vd_res(&d, 384, 384);
        static const int CO[4] = { 384, 384, 192, 96 };
        int ci = 384;
        for (int i = 0; i < 4; i++) {
            kd_vd_res(&d, ci, CO[i]);
            kd_vd_res(&d, CO[i], CO[i]);
            kd_vd_res(&d, CO[i], CO[i]);
            ci = CO[i];
            if (i < 3) kd_vd_up(&d, ci, ci);
        }
        kd_vd_norm(&d, d.a, d.b, 96, 1e-6f, 1);   { float *t = d.a; d.a = d.b; d.b = t; }
        kd_vd_conv_ex(&d, d.a, d.c, 96, 64, 3, 0, 0, 3); { float *t = d.a; d.a = d.c; d.c = t; }
    }

    const int PH = 8 * H, PW = 8 * W;
    const size_t npix = (size_t)PH * PW;
    for (size_t i = 0; i < npix; i++) {
        const float *rgb = d.a + i * 3;
        uint32_t v = 0xFFu;
        for (int c = 0; c < 3; c++) {
            float a = rgb[c];
            if (a < -1.0f) a = -1.0f; else if (a > 1.0f) a = 1.0f;
            v = (v << 8) | (uint32_t)((a + 1.0f) * 127.5f + 0.5f);
        }
        px[i] = v;
    }

    LOGI("vdec CPU OK: %dx%d (qw=%d) in %.2fs", PW, PH, qw, (now_ms() - t0) / 1e3);
    free(ba); free(bb); free(bc); free(wbuf); free(pbuf);
    return 0;
}

#if !defined(KD_HOST_TEST) && !defined(KD_VDEC_HAS_MDLA)
JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nVdec(
    JNIEnv *env, jclass cls, jstring jdir, jfloatArray jz, jint H, jint W, jint qw, jintArray jpx
) {
    (void)cls;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    jfloat *z = (*env)->GetFloatArrayElements(env, jz, NULL);
    jint *px = (*env)->GetIntArrayElements(env, jpx, NULL);
    int r = kd_vdec_impl(dir, z, H, W, qw, (uint32_t *)px);
    (*env)->ReleaseFloatArrayElements(env, jz, z, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, jpx, px, r == 0 ? 0 : JNI_ABORT);
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return r;
}
#endif /* !KD_HOST_TEST && !KD_VDEC_HAS_MDLA */

#endif /* KD_VDEC_INC */
