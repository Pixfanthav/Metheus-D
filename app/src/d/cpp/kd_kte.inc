/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_kte.inc (included by kd_engine.c) -- 8-thread ARM NEON CPU text encoder (kte) for Metheus-D.
 * Runs converted Qwen3 / Qwen3-VL text layers directly from <dir>/kte_l<i>.w + kte_l<i>.f32
 * + kte_norm.f32 + kte.txt + embed.f16 (supports fp16 / q8 / q4 / i8 via kd_wfmt.h).
 */
#ifndef KD_KTE_INC
#define KD_KTE_INC

enum { KD_KTDM = 4096, KD_KTHD = 128, KD_KTNM = 12, KD_KT_NT = 8 };

typedef struct {
    int fmt;
    char dir[512];
    size_t wl;
    uint8_t *wb[2];
    int D, F, L, H, KV, nt, taps[KD_KTNM];
    double theta;
} KdKte;

static size_t kd_kte_wbytes(const KdKte *e) {
    const size_t in = (size_t)(e->H + 2 * e->KV) * KD_KTHD;
    return kd_wbytes((size_t)e->D * in, e->fmt)
         + kd_wbytes((size_t)e->H * KD_KTHD * e->D, e->fmt)
         + 3 * kd_wbytes((size_t)e->D * e->F, e->fmt);
}

static inline const uint8_t *kd_wph(const uint8_t *base, size_t n, int fmt) {
    return base + kd_wbytes(n, fmt);
}

typedef struct {
    const char *dir;
    int idx;
    uint8_t *buf;
    size_t bytes;
    int err;
} KdKteReadJob;

static void *kd_kte_read_fn(void *a_) {
    KdKteReadJob *r = (KdKteReadJob *)a_;
    char p[640];
    snprintf(p, sizeof(p), "%s/kte_l%d.w", r->dir, r->idx);
    const KdPart whole = { 0, r->bytes, 0, 1, { r->buf } };
    r->err = kd_read_parts(p, &whole, 1);
    return NULL;
}

static inline float kd_dot_f32(const float *a, const float *b, int K) {
    int k = 0;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
    float32x4_t s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
    for (; k + 16 <= K; k += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k),      vld1q_f32(b + k));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4),  vld1q_f32(b + k + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + k + 8),  vld1q_f32(b + k + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + k + 12), vld1q_f32(b + k + 12));
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; k + 4 <= K; k += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
    float s = vaddvq_f32(s0);
#else
    float s = 0.f;
#endif
    for (; k < K; k++) s += a[k] * b[k];
    return s;
}

static inline void kd_axpy_f32(float *acc, const float *v, float w, int K) {
    int k = 0;
#if defined(__aarch64__)
    float32x4_t vw = vdupq_n_f32(w);
    for (; k + 16 <= K; k += 16) {
        vst1q_f32(acc + k,      vfmaq_f32(vld1q_f32(acc + k),      vld1q_f32(v + k),      vw));
        vst1q_f32(acc + k + 4,  vfmaq_f32(vld1q_f32(acc + k + 4),  vld1q_f32(v + k + 4),  vw));
        vst1q_f32(acc + k + 8,  vfmaq_f32(vld1q_f32(acc + k + 8),  vld1q_f32(v + k + 8),  vw));
        vst1q_f32(acc + k + 12, vfmaq_f32(vld1q_f32(acc + k + 12), vld1q_f32(v + k + 12), vw));
    }
    for (; k + 4 <= K; k += 4) vst1q_f32(acc + k, vfmaq_f32(vld1q_f32(acc + k), vld1q_f32(v + k), vw));
#endif
    for (; k < K; k++) acc[k] += v[k] * w;
}

/* 4x4 tiled matmul: y[T, N] (+)= x[T, K] @ w64[64, K]^T starting at output col n0 = g * 64 */
static void kd_gemm_block64(const float *x, const float *w64, float *y, int T, int K, int N, int n0, int add) {
    int t = 0;
#if defined(__aarch64__)
    for (; t + 4 <= T; t += 4) {
        const float *x0 = x + (size_t)(t + 0) * K;
        const float *x1 = x + (size_t)(t + 1) * K;
        const float *x2 = x + (size_t)(t + 2) * K;
        const float *x3 = x + (size_t)(t + 3) * K;
        float *y0 = y + (size_t)(t + 0) * N + n0;
        float *y1 = y + (size_t)(t + 1) * N + n0;
        float *y2 = y + (size_t)(t + 2) * N + n0;
        float *y3 = y + (size_t)(t + 3) * N + n0;
        for (int r = 0; r < 64; r += 4) {
            const float *w0 = w64 + (size_t)(r + 0) * K;
            const float *w1 = w64 + (size_t)(r + 1) * K;
            const float *w2 = w64 + (size_t)(r + 2) * K;
            const float *w3 = w64 + (size_t)(r + 3) * K;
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
            float s00 = vaddvq_f32(c00), s01 = vaddvq_f32(c01), s02 = vaddvq_f32(c02), s03 = vaddvq_f32(c03);
            float s10 = vaddvq_f32(c10), s11 = vaddvq_f32(c11), s12 = vaddvq_f32(c12), s13 = vaddvq_f32(c13);
            float s20 = vaddvq_f32(c20), s21 = vaddvq_f32(c21), s22 = vaddvq_f32(c22), s23 = vaddvq_f32(c23);
            float s30 = vaddvq_f32(c30), s31 = vaddvq_f32(c31), s32 = vaddvq_f32(c32), s33 = vaddvq_f32(c33);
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
    }
#endif
    for (; t < T; t++) {
        const float *xt = x + (size_t)t * K;
        float *yt = y + (size_t)t * N + n0;
        for (int r = 0; r < 64; r++) {
            float s = kd_dot_f32(xt, w64 + (size_t)r * K, K);
            if (add) yt[r] += s; else yt[r] = s;
        }
    }
}

#if defined(__aarch64__)
/* fp16 or q8 weights of 16 rows (panel j of a [N, K] matrix), columns k0 .. k0 + kc, as fp32 [kc, 16]; k0 and kc whole tiles of 32 */
static void kd_kte_pack(const uint8_t *raw, float *o, int N, int K, int j, int k0, int kc, int fmt) {
    const int kb = K / 32, c0 = (j & 1) * 16;
    for (int kt = k0 / 32; kt < (k0 + kc) / 32; kt++) {
        const size_t b = (size_t)(j / 2) * kb + kt;
        if (fmt == 0) {
            const uint16_t *s = (const uint16_t *)raw + b * 1024 + 2 * c0;
            for (int p = 0; p < 16; p++, o += 32) {
                const uint16x8x2_t a = vld2q_u16(s + p * 64), e = vld2q_u16(s + p * 64 + 16);
                for (int m = 0; m < 2; m++) {
                    const float16x8_t l = vreinterpretq_f16_u16(a.val[m]), h = vreinterpretq_f16_u16(e.val[m]);
                    vst1q_f32(o + m * 16, vcvt_f32_f16(vget_low_f16(l))); vst1q_f32(o + m * 16 + 4, vcvt_high_f32_f16(l));
                    vst1q_f32(o + m * 16 + 8, vcvt_f32_f16(vget_low_f16(h))); vst1q_f32(o + m * 16 + 12, vcvt_high_f32_f16(h));
                }
            }
        } else {
            const int8_t *s = (const int8_t *)raw + b * 1024 + 2 * c0;
            const float16x8_t s0 = vreinterpretq_f16_u16(vld1q_u16((const uint16_t *)(raw + (size_t)N * K) + b * 32 + c0)), s1 = vreinterpretq_f16_u16(vld1q_u16((const uint16_t *)(raw + (size_t)N * K) + b * 32 + c0 + 8));
            const float32x4_t sc[4] = {vcvt_f32_f16(vget_low_f16(s0)), vcvt_high_f32_f16(s0), vcvt_f32_f16(vget_low_f16(s1)), vcvt_high_f32_f16(s1)};
            for (int p = 0; p < 16; p++, o += 32) {
                const int8x16x2_t a = vld2q_s8(s + p * 64);
                for (int m = 0; m < 2; m++) {
                    const int16x8_t l = vmovl_s8(vget_low_s8(a.val[m])), h = vmovl_high_s8(a.val[m]);
                    vst1q_f32(o + m * 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))), sc[0])); vst1q_f32(o + m * 16 + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(l)), sc[1]));
                    vst1q_f32(o + m * 16 + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))), sc[2])); vst1q_f32(o + m * 16 + 12, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(h)), sc[3]));
                }
            }
        }
    }
}
/* y [M rows, 16] (+)= x [M, kc] w [kc, 16]; M up to 5 (20 sums, 5 rows and 4 weights fill the registers), constant where it is called */
static inline __attribute__((always_inline)) void kd_kte_mul(const float *x, int K, const float *w, int kc, float *y, int N, int add, const int M) {
    float32x4_t c[5][4];
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) c[m][i] = add ? vld1q_f32(y + (size_t)m * N + i * 4) : vdupq_n_f32(0.f);
    for (int k = 0; k < kc; k += 4, w += 64) {
        float32x4_t v[5];
        for (int m = 0; m < M; m++) v[m] = vld1q_f32(x + (size_t)m * K + k);
#define KD_LANE(l) { const float32x4_t a0 = vld1q_f32(w + 16 * l), a1 = vld1q_f32(w + 16 * l + 4), a2 = vld1q_f32(w + 16 * l + 8), a3 = vld1q_f32(w + 16 * l + 12); \
        for (int m = 0; m < M; m++) { c[m][0] = vfmaq_laneq_f32(c[m][0], a0, v[m], l); c[m][1] = vfmaq_laneq_f32(c[m][1], a1, v[m], l); \
            c[m][2] = vfmaq_laneq_f32(c[m][2], a2, v[m], l); c[m][3] = vfmaq_laneq_f32(c[m][3], a3, v[m], l); } }
        KD_LANE(0) KD_LANE(1) KD_LANE(2) KD_LANE(3)
#undef KD_LANE
    }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_f32(y + (size_t)m * N + i * 4, c[m][i]);
}
#endif

typedef struct {
    const float *x;
    const uint8_t *w_raw;
    float *y;
    float *wbuf;
    int T, K, N, fmt, add;
    atomic_int *next;      /* the next 16 rows (64 for the other formats) for whichever thread is free */
} KdKteGemmJob;

static void *kd_kte_gemm_worker(void *a_) {
    const KdKteGemmJob *j = (const KdKteGemmJob *)a_;
#if defined(__aarch64__)
    enum { KC = 512, M = 5 };
    if (j->fmt < 2 && j->K % 32 == 0) {
        for (int q; (q = atomic_fetch_add(j->next, 1)) < j->N / 16;) for (int k0 = 0; k0 < j->K; k0 += KC) {
            const int kc = j->K - k0 < KC ? j->K - k0 : KC, add = j->add || k0;
            kd_kte_pack(j->w_raw, j->wbuf, j->N, j->K, q, k0, kc, j->fmt);
            int r = 0;
            for (; r + M <= j->T; r += M) kd_kte_mul(j->x + (size_t)r * j->K + k0, j->K, j->wbuf, kc, j->y + (size_t)r * j->N + q * 16, j->N, add, M);
            const float *x = j->x + (size_t)r * j->K + k0;
            float *y = j->y + (size_t)r * j->N + q * 16;
            switch (j->T - r) {
                case 4: kd_kte_mul(x, j->K, j->wbuf, kc, y, j->N, add, 4); break;
                case 3: kd_kte_mul(x, j->K, j->wbuf, kc, y, j->N, add, 3); break;
                case 2: kd_kte_mul(x, j->K, j->wbuf, kc, y, j->N, add, 2); break;
                case 1: kd_kte_mul(x, j->K, j->wbuf, kc, y, j->N, add, 1); break;
            }
        }
        return NULL;
    }
#endif
    for (int g; (g = atomic_fetch_add(j->next, 1)) < j->N / 64;) {
        kd_unpack_group_f32(j->w_raw, j->wbuf, j->N, j->K, g, j->fmt);
        kd_gemm_block64(j->x, j->wbuf, j->y, j->T, j->K, j->N, g * 64, j->add);
    }
    return NULL;
}

static void kd_kte_gemm_mt(const float *x, const uint8_t *w_raw, float *y, float *wscratch, int T, int K, int N, int fmt, int add) {
    pthread_t th[KD_KT_NT];
    KdKteGemmJob jb[KD_KT_NT];
    int st[KD_KT_NT];
    atomic_int next = 0;
    for (int p = 0; p < KD_KT_NT; p++) {
        jb[p] = (KdKteGemmJob){ x, w_raw, y, wscratch + (size_t)p * 64 * K, T, K, N, fmt, add, &next };
        st[p] = p && !pthread_create(&th[p], NULL, kd_kte_gemm_worker, &jb[p]);
    }
    kd_kte_gemm_worker(&jb[0]);
    for (int p = 1; p < KD_KT_NT; p++) if (st[p]) pthread_join(th[p], NULL);
}

static void kd_rms(const float *x, float *o, int n, const float *w) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)x[i] * x[i];
    const float k = 1.0f / sqrtf((float)(s / n) + 1e-6f);
    for (int i = 0; i < n; i++) o[i] = x[i] * k * (w ? w[i] : 1.0f);
}

typedef struct { const float *x, *w; float *o; int D, t0, t1; } KdKteRmsJob;
static void *kd_kte_rms_worker(void *a_) {
    const KdKteRmsJob *j = (const KdKteRmsJob *)a_;
    for (int t = j->t0; t < j->t1; t++)
        kd_rms(j->x + (size_t)t * j->D, j->o + (size_t)t * j->D, j->D, j->w);
    return NULL;
}
static void kd_kte_rms_mt(const float *x, float *o, int T, int D, const float *w) {
    if (T < 16) {
        for (int t = 0; t < T; t++) kd_rms(x + (size_t)t * D, o + (size_t)t * D, D, w);
        return;
    }
    pthread_t th[KD_KT_NT]; KdKteRmsJob jb[KD_KT_NT]; int st[KD_KT_NT];
    for (int p = 0; p < KD_KT_NT; p++) {
        jb[p] = (KdKteRmsJob){ x, w, o, D, T * p / KD_KT_NT, T * (p + 1) / KD_KT_NT };
        st[p] = p && jb[p].t0 < jb[p].t1 && !pthread_create(&th[p], NULL, kd_kte_rms_worker, &jb[p]);
        if (p && !st[p] && jb[p].t0 < jb[p].t1) kd_kte_rms_worker(&jb[p]);
    }
    if (jb[0].t0 < jb[0].t1) kd_kte_rms_worker(&jb[0]);
    for (int p = 1; p < KD_KT_NT; p++) if (st[p]) pthread_join(th[p], NULL);
}

typedef struct {
    const float *y, *qn, *kn, *rcos, *rsin;
    float *qh, *kh, *vh;
    int T, H, KV, IN, t0, t1;
} KdKtePrepJob;

static void *kd_kte_prep_worker(void *a_) {
    const KdKtePrepJob *a = (const KdKtePrepJob *)a_;
    const int T = a->T, H = a->H, KV = a->KV, IN = a->IN;
    for (int t = a->t0; t < a->t1; t++) {
        const float *yr = a->y + (size_t)t * IN;
        const float *cs = a->rcos + (size_t)t * (KD_KTHD / 2);
        const float *sn = a->rsin + (size_t)t * (KD_KTHD / 2);
        for (int hh = 0; hh < H; hh++) {
            float *qd = a->qh + ((size_t)hh * T + t) * KD_KTHD;
            kd_rms(yr + hh * KD_KTHD, qd, KD_KTHD, a->qn);
            for (int j = 0; j < KD_KTHD / 2; j++) {
                const float x1 = qd[j], x2 = qd[j + KD_KTHD / 2];
                qd[j] = x1 * cs[j] - x2 * sn[j];
                qd[j + KD_KTHD / 2] = x2 * cs[j] + x1 * sn[j];
            }
        }
        for (int hk = 0; hk < KV; hk++) {
            float *kd = a->kh + ((size_t)hk * T + t) * KD_KTHD;
            float *vd = a->vh + ((size_t)hk * T + t) * KD_KTHD;
            kd_rms(yr + (H + hk) * KD_KTHD, kd, KD_KTHD, a->kn);
            memcpy(vd, yr + (H + KV + hk) * KD_KTHD, KD_KTHD * 4);
            for (int j = 0; j < KD_KTHD / 2; j++) {
                const float x1 = kd[j], x2 = kd[j + KD_KTHD / 2];
                kd[j] = x1 * cs[j] - x2 * sn[j];
                kd[j + KD_KTHD / 2] = x2 * cs[j] + x1 * sn[j];
            }
        }
    }
    return NULL;
}

typedef struct {
    const float *qh, *kh, *vh;
    float *mix;
    int T, H, KV, h0, h1;
} KdKteAttnJob;

static void *kd_kte_attn_worker(void *a_) {
    const KdKteAttnJob *a = (const KdKteAttnJob *)a_;
    const int T = a->T, H = a->H, gqa = H / a->KV;
    const float sc = 1.0f / sqrtf((float)KD_KTHD);
    float *p = malloc((size_t)T * 4);
    if (!p) return NULL;
    for (int hh = a->h0; hh < a->h1; hh++) {
        const int hk = hh / gqa;
        const float *qbase = a->qh + (size_t)hh * T * KD_KTHD;
        const float *kbase = a->kh + (size_t)hk * T * KD_KTHD;
        const float *vbase = a->vh + (size_t)hk * T * KD_KTHD;
        for (int t = 0; t < T; t++) {
            const float *qh = qbase + (size_t)t * KD_KTHD;
            float mx = -1e30f, z = 0.0f;
            for (int s = 0; s <= t; s++) {
                const float d = kd_dot_f32(qh, kbase + (size_t)s * KD_KTHD, KD_KTHD) * sc;
                p[s] = d;
                if (d > mx) mx = d;
            }
            for (int s = 0; s <= t; s++) {
                const float e = expf(p[s] - mx);
                p[s] = e;
                z += e;
            }
            const float iz = 1.0f / z;
            for (int s = 0; s <= t; s++) p[s] *= iz;
            float acc[KD_KTHD];
            memset(acc, 0, sizeof(acc));
            for (int s = 0; s <= t; s++) kd_axpy_f32(acc, vbase + (size_t)s * KD_KTHD, p[s], KD_KTHD);
            memcpy(a->mix + (size_t)t * H * KD_KTHD + hh * KD_KTHD, acc, KD_KTHD * 4);
        }
    }
    free(p);
    return NULL;
}

typedef struct { float *fg; const float *fu; int F, t0, t1; } KdKteSwiJob;
static void *kd_kte_swi_worker(void *a_) {
    const KdKteSwiJob *j = (const KdKteSwiJob *)a_;
    for (int t = j->t0; t < j->t1; t++) {
        float *g = j->fg + (size_t)t * j->F;
        const float *u = j->fu + (size_t)t * j->F;
        for (int c = 0; c < j->F; c++) g[c] = (g[c] / (1.0f + expf(-g[c]))) * u[c];
    }
    return NULL;
}

static KdKte *kd_kte_open_impl(const char *dir) {
    KdKte *e = calloc(1, sizeof(KdKte));
    if (!e) return NULL;
    snprintf(e->dir, sizeof(e->dir), "%s", dir);
    e->fmt = kd_fmt_of(dir);
    e->D = 2560; e->F = 9728; e->L = 35; e->H = 32; e->KV = 8; e->theta = 5000000.0;
    e->nt = 12;
    for (int i = 0; i < 12; i++) e->taps[i] = 2 + 3 * i;
    {
        char cp[640];
        snprintf(cp, sizeof(cp), "%s/kte.txt", dir);
        FILE *cf = fopen(cp, "r");
        if (cf) {
            if (fscanf(cf, "%d %d %d %d %d %lf %d", &e->D, &e->F, &e->L, &e->H, &e->KV, &e->theta, &e->nt) == 7
                && e->nt >= 0 && e->nt <= KD_KTNM) {
                for (int i = 0; i < e->nt; i++) {
                    if (fscanf(cf, "%d", &e->taps[i]) != 1) { e->nt = 0; break; }
                }
            }
            fclose(cf);
        }
    }
    if (e->D <= 0 || e->D > KD_KTDM || e->F <= 0 || e->L <= 0 || e->H <= 0 || e->KV <= 0
        || e->nt <= 0 || e->nt > KD_KTNM || (e->D % 64) != 0 || (e->F % 64) != 0) {
        free(e);
        return NULL;
    }
    e->wl = kd_kte_wbytes(e);
    e->wb[0] = malloc(e->wl);
    e->wb[1] = malloc(e->wl);
    if (!e->wb[0] || !e->wb[1]) {
        free(e->wb[0]); free(e->wb[1]); free(e);
        return NULL;
    }
    LOGI("kte open OK: D=%d F=%d L=%d H=%d KV=%d nt=%d fmt=%d (%.1f MB/layer)",
         e->D, e->F, e->L, e->H, e->KV, e->nt, e->fmt, e->wl / (1024.0 * 1024.0));
    return e;
}

static void kd_kte_close_impl(KdKte *e) {
    if (!e) return;
    free(e->wb[0]);
    free(e->wb[1]);
    free(e);
}

static int kd_kte_encode_impl(KdKte *e, const char *emb, const int *ids, int T, float *taps) {
    double t_start = now_ms();
    const int D = e->D, F = e->F, L = e->L, H = e->H, KV = e->KV;
    const int IN = (H + 2 * KV) * KD_KTHD;
    const int maxK = F > (H * KD_KTHD) ? (F > D ? F : D) : ((H * KD_KTHD) > D ? (H * KD_KTHD) : D);
    int err = 0, nt = 0;

    float *x = calloc((size_t)T * D, 4);
    float *t0 = malloc((size_t)T * (H * KD_KTHD > D ? H * KD_KTHD : D) * 4);
    float *y = malloc((size_t)T * IN * 4);
    float *fg = malloc((size_t)T * F * 4);
    float *fu = malloc((size_t)T * F * 4);
    float *rcos = malloc((size_t)T * (KD_KTHD / 2) * 4);
    float *rsin = malloc((size_t)T * (KD_KTHD / 2) * 4);
    float *qh = malloc((size_t)H * T * KD_KTHD * 4);
    float *kh = malloc((size_t)KV * T * KD_KTHD * 4);
    float *vh = malloc((size_t)KV * T * KD_KTHD * 4);
    float *wscratch = malloc((size_t)KD_KT_NT * 64 * maxK * 4);
    float prm[2 * KD_KTDM + 2 * KD_KTHD];

    if (!x || !t0 || !y || !fg || !fu || !rcos || !rsin || !qh || !kh || !vh || !wscratch) {
        err = -3;
        goto done;
    }

    {
        FILE *f = fopen(emb, "rb");
        if (!f) { LOGE("kte embed open failed: %s", emb); err = -1; goto done; }
        uint16_t row[KD_KTDM];
        for (int t = 0; t < T; t++) {
            if (ids[t] < 0 || fseeko(f, (off_t)ids[t] * D * 2, SEEK_SET) != 0 || fread(row, 2, (size_t)D, f) != (size_t)D) {
                fclose(f);
                err = -1;
                goto done;
            }
            for (int c = 0; c < D; c++) x[(size_t)t * D + c] = kd_h2f(row[c]);
        }
        fclose(f);
    }

    {
        KdKteReadJob r0 = { e->dir, 0, e->wb[0], e->wl, 0 };
        kd_kte_read_fn(&r0);
        if (r0.err) { LOGE("kte read layer 0 failed"); err = -2; goto done; }
    }

    {
        double inv[KD_KTHD / 2];
        for (int j = 0; j < KD_KTHD / 2; j++) inv[j] = 1.0 / pow(e->theta, (double)(2 * j) / KD_KTHD);
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < KD_KTHD / 2; j++) {
                const double ang = (double)t * inv[j];
                rcos[(size_t)t * (KD_KTHD / 2) + j] = (float)cos(ang);
                rsin[(size_t)t * (KD_KTHD / 2) + j] = (float)sin(ang);
            }
        }
    }

    for (int i = 0; i < L && !err; i++) {
        if (atomic_load(&g_abort)) { err = -99; break; }
        if (nt < e->nt && e->taps[nt] == i) {
            memcpy(taps + (size_t)nt++ * T * D, x, (size_t)T * D * 4);
        }
        const uint8_t *w = e->wb[i & 1];
        pthread_t th_rd;
        KdKteReadJob nx = { e->dir, i + 1, e->wb[(i + 1) & 1], e->wl, 0 };
        int rd_on = (i + 1 < L);
        if (rd_on) pthread_create(&th_rd, NULL, kd_kte_read_fn, &nx);

        {
            char fp[640];
            snprintf(fp, sizeof(fp), "%s/kte_l%d.f32", e->dir, i);
            if (read_exact(fp, prm, (size_t)(2 * D + 2 * KD_KTHD) * 4) != 0) {
                err = -1;
                goto join_layer;
            }
        }
        const float *wn1 = prm, *wn2 = prm + D, *qn = prm + 2 * D, *kn = qn + KD_KTHD;
        const uint8_t *w_in  = w;
        const uint8_t *w_out = kd_wph(w_in,  (size_t)D * IN, e->fmt);
        const uint8_t *w_g   = kd_wph(w_out, (size_t)H * KD_KTHD * D, e->fmt);
        const uint8_t *w_u   = kd_wph(w_g,   (size_t)D * F, e->fmt);
        const uint8_t *w_d   = kd_wph(w_u,   (size_t)D * F, e->fmt);

        /* 1. Self-Attention */
        kd_kte_rms_mt(x, t0, T, D, wn1);
        kd_kte_gemm_mt(t0, w_in, y, wscratch, T, D, IN, e->fmt, 0);

        {
            pthread_t ts[KD_KT_NT]; KdKtePrepJob qp[KD_KT_NT]; int nt2 = 0;
            for (int p = 0; p < KD_KT_NT; p++) {
                int a0 = T * p / KD_KT_NT, a1 = T * (p + 1) / KD_KT_NT;
                if (a0 >= a1) continue;
                qp[nt2] = (KdKtePrepJob){ y, qn, kn, rcos, rsin, qh, kh, vh, T, H, KV, IN, a0, a1 };
                pthread_create(&ts[nt2], NULL, kd_kte_prep_worker, &qp[nt2]);
                nt2++;
            }
            for (int p = 0; p < nt2; p++) pthread_join(ts[p], NULL);
        }
        {
            pthread_t ts[KD_KT_NT]; KdKteAttnJob aa[KD_KT_NT]; int nt2 = 0;
            for (int p = 0; p < KD_KT_NT; p++) {
                int h0 = H * p / KD_KT_NT, h1 = H * (p + 1) / KD_KT_NT;
                if (h0 >= h1) continue;
                aa[nt2] = (KdKteAttnJob){ qh, kh, vh, t0, T, H, KV, h0, h1 };
                pthread_create(&ts[nt2], NULL, kd_kte_attn_worker, &aa[nt2]);
                nt2++;
            }
            for (int p = 0; p < nt2; p++) pthread_join(ts[p], NULL);
        }
        kd_kte_gemm_mt(t0, w_out, x, wscratch, T, H * KD_KTHD, D, e->fmt, 1);

        /* 2. SwiGLU MLP */
        kd_kte_rms_mt(x, t0, T, D, wn2);
        kd_kte_gemm_mt(t0, w_g, fg, wscratch, T, D, F, e->fmt, 0);
        kd_kte_gemm_mt(t0, w_u, fu, wscratch, T, D, F, e->fmt, 0);
        {
            pthread_t ts[KD_KT_NT]; KdKteSwiJob sw[KD_KT_NT]; int nt2 = 0;
            for (int p = 0; p < KD_KT_NT; p++) {
                int a0 = T * p / KD_KT_NT, a1 = T * (p + 1) / KD_KT_NT;
                if (a0 >= a1) continue;
                sw[nt2] = (KdKteSwiJob){ fg, fu, F, a0, a1 };
                pthread_create(&ts[nt2], NULL, kd_kte_swi_worker, &sw[nt2]);
                nt2++;
            }
            for (int p = 0; p < nt2; p++) pthread_join(ts[p], NULL);
        }
        kd_kte_gemm_mt(fg, w_d, x, wscratch, T, F, D, e->fmt, 1);

    join_layer:
        if (rd_on) {
            pthread_join(th_rd, NULL);
            if (!err && nx.err) err = -2;
        }
    }

    if (!err && nt == e->nt - 1) {
        char np[640];
        snprintf(np, sizeof(np), "%s/kte_norm.f32", e->dir);
        float wnorm[KD_KTDM];
        if (read_exact(np, wnorm, (size_t)D * 4) == 0) {
            kd_kte_rms_mt(x, x, T, D, wnorm);
        }
        memcpy(taps + (size_t)nt++ * T * D, x, (size_t)T * D * 4);
    }

    if (!err) LOGI("kte CPU encode OK: T=%d L=%d D=%d in %.2fs", T, L, D, (now_ms() - t_start) / 1e3);
    else LOGE("kte CPU encode failed err=%d", err);

done:
    free(wscratch); free(vh); free(kh); free(qh); free(rsin); free(rcos);
    free(fu); free(fg); free(y); free(t0); free(x);
    return err;
}

#ifndef KD_HOST_TEST
JNIEXPORT jlong JNICALL Java_dev_kroma_open_DEngine_nKteOpen(JNIEnv *env, jclass cls, jstring jdir) {
    (void)cls;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    KdKte *e = kd_kte_open_impl(dir);
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return (jlong)(intptr_t)e;
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nKteEncode(
    JNIEnv *env, jclass cls, jlong jh, jstring jemb, jintArray jids, jfloatArray jout
) {
    (void)cls;
    KdKte *e = (KdKte *)(intptr_t)jh;
    if (!e) return -1;
    const int T = (*env)->GetArrayLength(env, jids);
    if (T <= 0 || (*env)->GetArrayLength(env, jout) < e->nt * T * e->D) return -4;
    int *ids = malloc((size_t)T * 4);
    float *out = malloc((size_t)e->nt * T * e->D * 4);
    if (!ids || !out) { free(ids); free(out); return -3; }
    (*env)->GetIntArrayRegion(env, jids, 0, T, ids);
    const char *emb = (*env)->GetStringUTFChars(env, jemb, NULL);
    int err = kd_kte_encode_impl(e, emb, ids, T, out);
    (*env)->ReleaseStringUTFChars(env, jemb, emb);
    if (!err) (*env)->SetFloatArrayRegion(env, jout, 0, e->nt * T * e->D, out);
    free(ids);
    free(out);
    return err;
}

JNIEXPORT void JNICALL Java_dev_kroma_open_DEngine_nKteClose(JNIEnv *env, jclass cls, jlong jh) {
    (void)env; (void)cls;
    kd_kte_close_impl((KdKte *)(intptr_t)jh);
}
#endif /* KD_HOST_TEST */

#endif /* KD_KTE_INC */
