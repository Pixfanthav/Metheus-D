/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_dlora.inc (included by kd_engine.c after kd_lbake.inc)
 * On-the-fly LoRA / LoHa / LoKr / DoRA engine for Metheus-D (Anima + FLUX.2 Klein).
 *
 * Design:
 *   - Loaded once via DEngine.nLora(h, set) (Anima) or DEngine.nK2Lora(h, set) (Klein):
 *     * Parses LoraSet via kd_read_set (reusing kd_lbake.inc validation & error codes -1..-8).
 *     * Stores A [R, K] and B [N, R] in FP16 (~91.5 MB Anima / ~118 MB Klein @ R=32) with per-rank FP32 strength.
 *     * Pre-permutes Klein Q/K rows of B & DoRA-axis0 mag at load time -> zero runtime permute overhead.
 *     * Merges plain LoRA/LoHa patches (no DoRA/LoKr) on the same Linear into one fast-path GEMM-add.
 *     * Precomputes DoRA scales ONCE at open time (including Klein single-block joint [o|d] 4D DoRA).
 *     * Applies Anima `final` LoRA once at open time into DEng->wfin.
 *   - Per-block application during weight loading (supports FP16, Q8, Q4, AND i8 fmt=0..3):
 *     * For W8A16 path, applied BEFORE per-row Q8 quantization so int8 weights & scales reflect LoRA.
 *     * Uses 4x16 register-blocked ARM64 NEON FP32-accumulate micro-kernel (4 threads default, KD_LORA_THREADS 1..8),
 *       supporting full matrices and K-split column slices (Klein `d` chunks 0..2).
 */
#ifndef KD_DLORA_INC
#define KD_DLORA_INC

static inline int kd_head_src(int n) {
    const int h = n / 128, d = n % 128;
    return h * 128 + (d < 64 ? 2 * d : 2 * (d - 64) + 1);
}

typedef struct {
    uint16_t *a_h;   /* [R, full_K] fp16 */
    uint16_t *b_h;   /* [N, R] fp16 (pre-permuted along rows when headperm == 1) */
    int R;
    int full_K;
    int N;
    int headperm;    /* 1 for Klein Q/K weights */
    int lib_idx;     /* index in LoraSet (0..nl-1) for exact joint [o|d] DoRA pairing */
    float *w1, *w2;  /* LoKr [fo, fi] x [o2, i2] */
    int fo, fi, o2, i2;
    float *dora_mag; /* temporary raw mag during open-time precompute (freed once dora_sc is ready) */
    int dora_mag_len;
    float *dora_sc;  /* precomputed: axis=0 [N] (pre-permuted if headperm), axis=1 [full_K] */
    int has_dora;
    int maxis;
    float st;
} KdRunPatch;

typedef struct {
    KdRunPatch *items;
    int count;
    int cap;
    int full_K;
    int N;
    int rank_sum;
    int has_dora;
    int has_lokr;
    /* Fast path when count >= 1 && !has_dora && !has_lokr */
    uint16_t *fast_a; /* [fast_R, full_K] fp16 */
    uint16_t *fast_b; /* [N, fast_R] fp16 */
    float *fast_st;   /* [fast_R] fp32 */
    int fast_R;
} KdRunMat;

struct KdAnimaLora {
    int nb;
    int n_threads;
    int used_mats;    /* block + final Linears modified */
    int total_rank;   /* sum of R across all loaded block + final patches */
    int n_lokr;
    int n_dora;
    uint8_t *blk_any; /* [nb] */
    KdRunMat *mats;   /* [nb * 10] */
};

struct KdKleinLora {
    int nb, nd, D, n_streams;
    int n_threads;
    int used_mats;
    int total_rank;
    int n_lokr;
    int n_dora;
    uint8_t *stream_any; /* [n_streams] */
    KdRunMat *mats;      /* [n_streams * 7] (q, k, v, o, g, u, d) */
};

static const char *const KD_ANIMA_LKEY[10] = {
    "sa_q", "sa_k", "sa_v", "sa_o", "ca_q", "ca_k", "ca_v", "ca_o", "mlp1", "mlp2"
};
static const int KD_ANIMA_LIN[10]  = { 2048, 2048, 2048, 2048, 2048, 1024, 1024, 2048, 2048, 8192 };
static const int KD_ANIMA_LOUT[10] = { 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 8192, 2048 };

static void kd_run_patch_free(KdRunPatch *p) {
    if (!p) return;
    free(p->a_h); free(p->b_h);
    free(p->w1);  free(p->w2);
    free(p->dora_mag); free(p->dora_sc);
    memset(p, 0, sizeof(*p));
}

static void kd_run_mat_free(KdRunMat *m) {
    if (!m) return;
    for (int i = 0; i < m->count; i++) kd_run_patch_free(&m->items[i]);
    free(m->items);
    free(m->fast_a); free(m->fast_b); free(m->fast_st);
    memset(m, 0, sizeof(*m));
}

static void kd_anima_lora_free(KdAnimaLora *l) {
    if (!l) return;
    if (l->mats) {
        for (int i = 0; i < l->nb * 10; i++) kd_run_mat_free(&l->mats[i]);
        free(l->mats);
    }
    free(l->blk_any);
    free(l);
}

static void kd_klein_lora_free(KdKleinLora *l) {
    if (!l) return;
    if (l->mats) {
        for (int i = 0; i < l->n_streams * 7; i++) kd_run_mat_free(&l->mats[i]);
        free(l->mats);
    }
    free(l->stream_any);
    free(l);
}

/* Load one adapter from dir/prefix.* into KdRunPatch (FP16 A/B, FP32 LoKr/DoRA).
 * headperm=1 pre-permutes B rows & DoRA axis-0 mag according to kd_head_src(n).
 * Returns: 1 = loaded, 0 = absent, < 0 = error (-3 OOM, -6 bad DoRA, -7 bad LoRA/LoKr). */
static int kd_run_patch_load_ex(const char *dir, const char *prefix, int K, int N, float st,
                                int headperm, int allow_dora_len, KdRunPatch *p) {
    memset(p, 0, sizeof(*p));
    p->full_K = K; p->N = N; p->st = st; p->headperm = headperm;
    char n1[400], n2[400];
    size_t ba = 0, bb = 0;
    int ex_a = 0, ex_b = 0;
    snprintf(n1, sizeof(n1), "%s.A.f16", prefix);
    snprintf(n2, sizeof(n2), "%s.B.f16", prefix);
    uint16_t *a = (uint16_t *)kd_readraw(dir, n1, &ba, &ex_a);
    uint16_t *b = (uint16_t *)kd_readraw(dir, n2, &bb, &ex_b);
    if (ex_a || ex_b) {
        if (!a || !b || ba == 0 || (ba % ((size_t)K * 2)) != 0 || bb != (size_t)N * (ba / ((size_t)K * 2)) * 2) {
            LOGE("dlora bad A/B shape %s/%s (ba=%zu bb=%zu K=%d N=%d)", dir, prefix, ba, bb, K, N);
            free(a); free(b);
            return -7;
        }
        p->R = (int)(ba / ((size_t)K * 2));
        p->a_h = a;
        if (headperm) {
            uint16_t *bp = (uint16_t *)malloc(bb);
            if (!bp) { free(a); free(b); p->a_h = NULL; return -3; }
            for (int n = 0; n < N; n++) {
                const int src = kd_head_src(n);
                memcpy(bp + (size_t)n * p->R, b + (size_t)src * p->R, (size_t)p->R * 2);
            }
            free(b);
            p->b_h = bp;
        } else {
            p->b_h = b;
        }
    } else {
        free(a); free(b);
    }

    size_t bl = 0;
    int ex_l = 0;
    snprintf(n1, sizeof(n1), "%s.lokr.f32", prefix);
    int32_t *l = (int32_t *)kd_readraw(dir, n1, &bl, &ex_l);
    if (ex_l) {
        if (!l || bl < 16) {
            LOGE("dlora bad lokr header %s/%s (bl=%zu)", dir, prefix, bl);
            free(l); kd_run_patch_free(p); return -7;
        }
        const int fo = l[0], fi = l[1], o2 = l[2], i2 = l[3];
        if (fo <= 0 || fi <= 0 || o2 <= 0 || i2 <= 0 ||
            fo * o2 != N || fi * i2 != K || bl != 16 + ((size_t)fo * fi + (size_t)o2 * i2) * 4) {
            LOGE("dlora bad lokr shape %s/%s (fo=%d fi=%d o2=%d i2=%d K=%d N=%d bl=%zu)",
                 dir, prefix, fo, fi, o2, i2, K, N, bl);
            free(l); kd_run_patch_free(p); return -7;
        }
        p->fo = fo; p->fi = fi; p->o2 = o2; p->i2 = i2;
        p->w1 = (float *)malloc((size_t)fo * fi * 4);
        p->w2 = (float *)malloc((size_t)o2 * i2 * 4);
        if (!p->w1 || !p->w2) { free(l); kd_run_patch_free(p); return -3; }
        memcpy(p->w1, l + 4, (size_t)fo * fi * 4);
        memcpy(p->w2, l + 4 + (size_t)fo * fi, (size_t)o2 * i2 * 4);
    }
    free(l);

    size_t bd = 0;
    int ex_d = 0;
    snprintf(n1, sizeof(n1), "%s.dora.f32", prefix);
    int32_t *d = (int32_t *)kd_readraw(dir, n1, &bd, &ex_d);
    if (ex_d) {
        if (!d || bd < 8 || (!p->R && !p->w1)) {
            LOGE("dlora orphan/bad dora %s/%s (bd=%zu R=%d w1=%d)", dir, prefix, bd, p->R, p->w1 != NULL);
            free(d); kd_run_patch_free(p); return -6;
        }
        const int ax = d[0], n = d[1];
        const int ok_ax0 = (ax == 0 && n == N);
        const int ok_ax1 = (ax == 1 && (n == K || (allow_dora_len > 0 && n == allow_dora_len)));
        if ((!ok_ax0 && !ok_ax1) || bd != 8 + (size_t)n * 4) {
            LOGE("dlora bad dora shape %s/%s (ax=%d n=%d K=%d N=%d bd=%zu)", dir, prefix, ax, n, K, N, bd);
            free(d); kd_run_patch_free(p); return -6;
        }
        p->has_dora = 1;
        p->maxis = ax;
        p->dora_mag_len = n;
        p->dora_mag = (float *)malloc((size_t)n * 4);
        if (!p->dora_mag) { free(d); kd_run_patch_free(p); return -3; }
        const float *raw_mag = (const float *)(d + 2);
        if (headperm && ax == 0) {
            for (int r = 0; r < N; r++) p->dora_mag[r] = raw_mag[kd_head_src(r)];
        } else {
            memcpy(p->dora_mag, raw_mag, (size_t)n * 4);
        }
    }
    free(d);
    return (p->R || p->w1) ? 1 : 0;
}

static int kd_run_mat_push(KdRunMat *m, const KdRunPatch *p) {
    if (m->count == 0) { m->full_K = p->full_K; m->N = p->N; }
    if (m->count >= m->cap) {
        int ncap = m->cap ? m->cap * 2 : 4;
        KdRunPatch *np = (KdRunPatch *)realloc(m->items, (size_t)ncap * sizeof(KdRunPatch));
        if (!np) return -3;
        m->items = np;
        m->cap = ncap;
    }
    m->items[m->count++] = *p;
    m->rank_sum += p->R;
    if (p->has_dora) m->has_dora = 1;
    if (p->w1) m->has_lokr = 1;
    return 0;
}

/* Merge plain LoRA/LoHa patches (no DoRA/LoKr) into one contiguous (fast_a, fast_b, fast_st) */
static int kd_run_mat_finalize_fast(KdRunMat *m, int N, int K) {
    if (m->count == 0 || m->has_dora || m->has_lokr) return 0;
    int rtot = 0;
    for (int i = 0; i < m->count; i++) {
        if (m->items[i].st != 0.0f) rtot += m->items[i].R;
    }
    if (rtot == 0) {
        for (int i = 0; i < m->count; i++) {
            free(m->items[i].a_h); m->items[i].a_h = NULL;
            free(m->items[i].b_h); m->items[i].b_h = NULL;
        }
        return 0;
    }
    if (m->count == 1 && m->items[0].st != 0.0f) {
        KdRunPatch *p = &m->items[0];
        m->fast_st = (float *)malloc((size_t)p->R * sizeof(float));
        if (!m->fast_st) return -3;
        for (int r = 0; r < p->R; r++) m->fast_st[r] = p->st;
        m->fast_a = p->a_h; p->a_h = NULL;
        m->fast_b = p->b_h; p->b_h = NULL;
        m->fast_R = p->R;
        return 0;
    }
    uint16_t *fa = (uint16_t *)malloc((size_t)rtot * (size_t)K * 2);
    uint16_t *fb = (uint16_t *)malloc((size_t)N * (size_t)rtot * 2);
    float *fs = (float *)malloc((size_t)rtot * sizeof(float));
    if (!fa || !fb || !fs) { free(fa); free(fb); free(fs); return -3; }
    int roff = 0;
    for (int i = 0; i < m->count; i++) {
        KdRunPatch *p = &m->items[i];
        if (p->st == 0.0f || p->R <= 0) {
            free(p->a_h); p->a_h = NULL;
            free(p->b_h); p->b_h = NULL;
            continue;
        }
        memcpy(fa + (size_t)roff * K, p->a_h, (size_t)p->R * (size_t)K * 2);
        for (int n = 0; n < N; n++) {
            memcpy(fb + (size_t)n * rtot + roff, p->b_h + (size_t)n * p->R, (size_t)p->R * 2);
        }
        for (int r = 0; r < p->R; r++) fs[roff + r] = p->st;
        roff += p->R;
        free(p->a_h); p->a_h = NULL;
        free(p->b_h); p->b_h = NULL;
    }
    m->fast_a = fa;
    m->fast_b = fb;
    m->fast_st = fs;
    m->fast_R = rtot;
    return 0;
}

/* ---------------- Fast Path Micro-Kernel (supports column slice [k_off .. k_off+k_len)) ---------------- */
typedef struct {
    uint16_t *W;      /* [N, k_len] row-major fp16 */
    const uint16_t *A;/* [R, full_K] fp16 */
    const uint16_t *B;/* [N, R] fp16 */
    const float *st;  /* [R] fp32 */
    int N, full_K, k_off, k_len, R, n0, n1;
} KdLoraFastJob;

static void *kd_lora_fast_worker(void *v) {
    const KdLoraFastJob *j = (const KdLoraFastJob *)v;
    uint16_t *W = j->W;
    const uint16_t *A = j->A;
    const uint16_t *B = j->B;
    const float *st = j->st;
    const int full_K = j->full_K, k_off = j->k_off, K = j->k_len, R = j->R;
    enum { KB = 256 };

#if defined(__aarch64__)
    int n = j->n0;
    for (; n + 3 < j->n1; n += 4) {
        const uint16_t *b0p = B + (size_t)(n + 0) * R;
        const uint16_t *b1p = B + (size_t)(n + 1) * R;
        const uint16_t *b2p = B + (size_t)(n + 2) * R;
        const uint16_t *b3p = B + (size_t)(n + 3) * R;
        uint16_t *w0 = W + (size_t)(n + 0) * K;
        uint16_t *w1 = W + (size_t)(n + 1) * K;
        uint16_t *w2 = W + (size_t)(n + 2) * K;
        uint16_t *w3 = W + (size_t)(n + 3) * K;

        for (int k0 = 0; k0 < K; k0 += KB) {
            const int k1 = (k0 + KB < K) ? (k0 + KB) : K;
            int k = k0;
            for (; k + 15 < k1; k += 16) {
                float32x4_t c00 = vdupq_n_f32(0.f), c01 = vdupq_n_f32(0.f), c02 = vdupq_n_f32(0.f), c03 = vdupq_n_f32(0.f);
                float32x4_t c10 = vdupq_n_f32(0.f), c11 = vdupq_n_f32(0.f), c12 = vdupq_n_f32(0.f), c13 = vdupq_n_f32(0.f);
                float32x4_t c20 = vdupq_n_f32(0.f), c21 = vdupq_n_f32(0.f), c22 = vdupq_n_f32(0.f), c23 = vdupq_n_f32(0.f);
                float32x4_t c30 = vdupq_n_f32(0.f), c31 = vdupq_n_f32(0.f), c32 = vdupq_n_f32(0.f), c33 = vdupq_n_f32(0.f);

                for (int r = 0; r < R; r++) {
                    const float sr = st[r];
                    const float bv0 = h2f(b0p[r]) * sr;
                    const float bv1 = h2f(b1p[r]) * sr;
                    const float bv2 = h2f(b2p[r]) * sr;
                    const float bv3 = h2f(b3p[r]) * sr;
                    if (bv0 == 0.f && bv1 == 0.f && bv2 == 0.f && bv3 == 0.f) continue;

                    const __fp16 *ap = (const __fp16 *)(A + (size_t)r * full_K + k_off + k);
                    const float32x4_t a0 = vcvt_f32_f16(vld1_f16(ap + 0));
                    const float32x4_t a1 = vcvt_f32_f16(vld1_f16(ap + 4));
                    const float32x4_t a2 = vcvt_f32_f16(vld1_f16(ap + 8));
                    const float32x4_t a3 = vcvt_f32_f16(vld1_f16(ap + 12));

                    c00 = vfmaq_n_f32(c00, a0, bv0); c01 = vfmaq_n_f32(c01, a1, bv0);
                    c02 = vfmaq_n_f32(c02, a2, bv0); c03 = vfmaq_n_f32(c03, a3, bv0);
                    c10 = vfmaq_n_f32(c10, a0, bv1); c11 = vfmaq_n_f32(c11, a1, bv1);
                    c12 = vfmaq_n_f32(c12, a2, bv1); c13 = vfmaq_n_f32(c13, a3, bv1);
                    c20 = vfmaq_n_f32(c20, a0, bv2); c21 = vfmaq_n_f32(c21, a1, bv2);
                    c22 = vfmaq_n_f32(c22, a2, bv2); c23 = vfmaq_n_f32(c23, a3, bv2);
                    c30 = vfmaq_n_f32(c30, a0, bv3); c31 = vfmaq_n_f32(c31, a1, bv3);
                    c32 = vfmaq_n_f32(c32, a2, bv3); c33 = vfmaq_n_f32(c33, a3, bv3);
                }

                __fp16 *p0 = (__fp16 *)(w0 + k);
                vst1_f16(p0 + 0,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p0 + 0)),  c00)));
                vst1_f16(p0 + 4,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p0 + 4)),  c01)));
                vst1_f16(p0 + 8,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p0 + 8)),  c02)));
                vst1_f16(p0 + 12, vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p0 + 12)), c03)));

                __fp16 *p1 = (__fp16 *)(w1 + k);
                vst1_f16(p1 + 0,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p1 + 0)),  c10)));
                vst1_f16(p1 + 4,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p1 + 4)),  c11)));
                vst1_f16(p1 + 8,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p1 + 8)),  c12)));
                vst1_f16(p1 + 12, vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p1 + 12)), c13)));

                __fp16 *p2 = (__fp16 *)(w2 + k);
                vst1_f16(p2 + 0,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p2 + 0)),  c20)));
                vst1_f16(p2 + 4,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p2 + 4)),  c21)));
                vst1_f16(p2 + 8,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p2 + 8)),  c22)));
                vst1_f16(p2 + 12, vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p2 + 12)), c23)));

                __fp16 *p3 = (__fp16 *)(w3 + k);
                vst1_f16(p3 + 0,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p3 + 0)),  c30)));
                vst1_f16(p3 + 4,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p3 + 4)),  c31)));
                vst1_f16(p3 + 8,  vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p3 + 8)),  c32)));
                vst1_f16(p3 + 12, vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(vld1_f16(p3 + 12)), c33)));
            }
            for (; k < k1; k++) {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                for (int r = 0; r < R; r++) {
                    const float av = h2f(A[(size_t)r * full_K + k_off + k]) * st[r];
                    s0 += h2f(b0p[r]) * av; s1 += h2f(b1p[r]) * av;
                    s2 += h2f(b2p[r]) * av; s3 += h2f(b3p[r]) * av;
                }
                w0[k] = f2h(h2f(w0[k]) + s0); w1[k] = f2h(h2f(w1[k]) + s1);
                w2[k] = f2h(h2f(w2[k]) + s2); w3[k] = f2h(h2f(w3[k]) + s3);
            }
        }
    }
    for (; n < j->n1; n++) {
        const uint16_t *bp = B + (size_t)n * R;
        uint16_t *wn = W + (size_t)n * K;
        for (int k = 0; k < K; k++) {
            float acc = 0.f;
            for (int r = 0; r < R; r++) acc += (h2f(bp[r]) * st[r]) * h2f(A[(size_t)r * full_K + k_off + k]);
            if (acc != 0.f) wn[k] = f2h(h2f(wn[k]) + acc);
        }
    }
#else
    float row[KB];
    for (int n = j->n0; n < j->n1; n++) {
        const uint16_t *bp = B + (size_t)n * R;
        uint16_t *wn = W + (size_t)n * K;
        for (int k0 = 0; k0 < K; k0 += KB) {
            const int kl = (k0 + KB < K) ? KB : (K - k0);
            memset(row, 0, (size_t)kl * sizeof(float));
            for (int r = 0; r < R; r++) {
                const float bv = h2f(bp[r]) * st[r];
                if (bv == 0.f) continue;
                const uint16_t *ap = A + (size_t)r * full_K + k_off + k0;
                for (int kk = 0; kk < kl; kk++) row[kk] += bv * h2f(ap[kk]);
            }
            for (int kk = 0; kk < kl; kk++) {
                if (row[kk] != 0.f) wn[k0 + kk] = f2h(h2f(wn[k0 + kk]) + row[kk]);
            }
        }
    }
#endif
    return NULL;
}

/* ---------------- General Path (LoKr / DoRA / Multi-patch with DoRA, supports sub-K) ---------------- */
static void kd_run_patch_row_subk(const KdRunPatch *p, int n, int k_off, int k_len, float *row) {
    memset(row, 0, (size_t)k_len * sizeof(float));
    if (p->R > 0 && p->a_h && p->b_h) {
        const uint16_t *bp = p->b_h + (size_t)n * p->R;
        for (int r = 0; r < p->R; r++) {
            const float bv = h2f(bp[r]);
            if (bv == 0.f) continue;
            const uint16_t *ar = p->a_h + (size_t)r * p->full_K + k_off;
#if defined(__aarch64__)
            int k = 0;
            for (; k + 7 < k_len; k += 8) {
                const __fp16 *ap = (const __fp16 *)(ar + k);
                float32x4_t a0 = vcvt_f32_f16(vld1_f16(ap + 0));
                float32x4_t a1 = vcvt_f32_f16(vld1_f16(ap + 4));
                vst1q_f32(row + k + 0, vfmaq_n_f32(vld1q_f32(row + k + 0), a0, bv));
                vst1q_f32(row + k + 4, vfmaq_n_f32(vld1q_f32(row + k + 4), a1, bv));
            }
            for (; k < k_len; k++) row[k] += bv * h2f(ar[k]);
#else
            for (int k = 0; k < k_len; k++) row[k] += bv * h2f(ar[k]);
#endif
        }
    }
    if (p->w1) {
        const int src = p->headperm ? kd_head_src(n) : n;
        const int ra = src / p->o2, rb = src % p->o2;
        const float *w1r = p->w1 + (size_t)ra * p->fi;
        const float *w2r = p->w2 + (size_t)rb * p->i2;
        if (k_off == 0 && k_len == p->full_K) {
            for (int c = 0; c < p->fi; c++) {
                const float f = w1r[c];
                if (f == 0.f) continue;
                float *o = row + (size_t)c * p->i2;
                for (int dd = 0; dd < p->i2; dd++) o[dd] += f * w2r[dd];
            }
        } else {
            for (int j = 0; j < k_len; j++) {
                const int gk = k_off + j;
                row[j] += w1r[gk / p->i2] * w2r[gk % p->i2];
            }
        }
    }
}

typedef struct {
    const KdRunPatch *p;
    uint16_t *W;
    int N, k_off, k_len, n0, n1;
} KdLoraGenJob;

static void *kd_lora_gen_worker(void *v) {
    const KdLoraGenJob *j = (const KdLoraGenJob *)v;
    const KdRunPatch *p = j->p;
    const int K = j->k_len, k_off = j->k_off;
    const float st = p->st;
    if (st == 0.f) return NULL;
    float *row = (float *)malloc((size_t)K * sizeof(float));
    if (!row) return NULL;

    for (int n = j->n0; n < j->n1; n++) {
        kd_run_patch_row_subk(p, n, k_off, K, row);
        uint16_t *wn = j->W + (size_t)n * K;
        if (!p->has_dora) {
#if defined(__aarch64__)
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __fp16 *wp = (__fp16 *)(wn + k);
                float32x4_t w0 = vcvt_f32_f16(vld1_f16(wp + 0));
                float32x4_t w1 = vcvt_f32_f16(vld1_f16(wp + 4));
                w0 = vfmaq_n_f32(w0, vld1q_f32(row + k + 0), st);
                w1 = vfmaq_n_f32(w1, vld1q_f32(row + k + 4), st);
                vst1_f16(wp + 0, vcvt_f16_f32(w0));
                vst1_f16(wp + 4, vcvt_f16_f32(w1));
            }
            for (; k < K; k++) if (row[k] != 0.f) wn[k] = f2h(h2f(wn[k]) + st * row[k]);
#else
            for (int k = 0; k < K; k++) if (row[k] != 0.f) wn[k] = f2h(h2f(wn[k]) + st * row[k]);
#endif
        } else if (p->maxis == 0) {
            const float sc = p->dora_sc[n];
#if defined(__aarch64__)
            const float32x4_t vsc = vdupq_n_f32(sc);
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __fp16 *wp = (__fp16 *)(wn + k);
                float32x4_t w0 = vcvt_f32_f16(vld1_f16(wp + 0));
                float32x4_t w1 = vcvt_f32_f16(vld1_f16(wp + 4));
                float32x4_t d0 = vsubq_f32(vmulq_f32(vaddq_f32(w0, vld1q_f32(row + k + 0)), vsc), w0);
                float32x4_t d1 = vsubq_f32(vmulq_f32(vaddq_f32(w1, vld1q_f32(row + k + 4)), vsc), w1);
                vst1_f16(wp + 0, vcvt_f16_f32(vfmaq_n_f32(w0, d0, st)));
                vst1_f16(wp + 4, vcvt_f16_f32(vfmaq_n_f32(w1, d1, st)));
            }
            for (; k < K; k++) {
                const float wv = h2f(wn[k]);
                wn[k] = f2h(wv + st * ((wv + row[k]) * sc - wv));
            }
#else
            for (int k = 0; k < K; k++) {
                const float wv = h2f(wn[k]);
                wn[k] = f2h(wv + st * ((wv + row[k]) * sc - wv));
            }
#endif
        } else {
            const float *sc = p->dora_sc + k_off;
#if defined(__aarch64__)
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __fp16 *wp = (__fp16 *)(wn + k);
                float32x4_t w0 = vcvt_f32_f16(vld1_f16(wp + 0));
                float32x4_t w1 = vcvt_f32_f16(vld1_f16(wp + 4));
                float32x4_t d0 = vsubq_f32(vmulq_f32(vaddq_f32(w0, vld1q_f32(row + k + 0)), vld1q_f32(sc + k + 0)), w0);
                float32x4_t d1 = vsubq_f32(vmulq_f32(vaddq_f32(w1, vld1q_f32(row + k + 4)), vld1q_f32(sc + k + 4)), w1);
                vst1_f16(wp + 0, vcvt_f16_f32(vfmaq_n_f32(w0, d0, st)));
                vst1_f16(wp + 4, vcvt_f16_f32(vfmaq_n_f32(w1, d1, st)));
            }
            for (; k < K; k++) {
                const float wv = h2f(wn[k]);
                wn[k] = f2h(wv + st * ((wv + row[k]) * sc[k] - wv));
            }
#else
            for (int k = 0; k < K; k++) {
                const float wv = h2f(wn[k]);
                wn[k] = f2h(wv + st * ((wv + row[k]) * sc[k] - wv));
            }
#endif
        }
    }
    free(row);
    return NULL;
}

static void kd_run_patch_apply_subk_mt(const KdRunPatch *p, uint16_t *W, int N, int k_off, int k_len, int nt) {
    if (p->st == 0.f) return;
    if (nt < 1) nt = 1;
    if (nt > 8) nt = 8;
    if (nt == 1 || N < 64) {
        KdLoraGenJob jb = { p, W, N, k_off, k_len, 0, N };
        kd_lora_gen_worker(&jb);
        return;
    }
    pthread_t th[8];
    KdLoraGenJob jb[8];
    int st[8];
    for (int t = 0; t < nt; t++) {
        jb[t] = (KdLoraGenJob){ p, W, N, k_off, k_len, N * t / nt, N * (t + 1) / nt };
        st[t] = t && !pthread_create(&th[t], NULL, kd_lora_gen_worker, &jb[t]);
        if (t && !st[t]) kd_lora_gen_worker(&jb[t]);
    }
    kd_lora_gen_worker(&jb[0]);
    for (int t = 1; t < nt; t++) if (st[t]) pthread_join(th[t], NULL);
}

static void kd_run_mat_apply_subk_mt(const KdRunMat *m, uint16_t *W, int N, int k_off, int k_len, int nt) {
    if (!m || m->count == 0) return;
    if (nt < 1) nt = 1;
    if (nt > 8) nt = 8;
    if (!m->has_dora && !m->has_lokr) {
        if (m->fast_R <= 0) return;
        if (nt == 1 || N < 64) {
            KdLoraFastJob jb = { W, m->fast_a, m->fast_b, m->fast_st, N, m->full_K, k_off, k_len, m->fast_R, 0, N };
            kd_lora_fast_worker(&jb);
            return;
        }
        pthread_t th[8];
        KdLoraFastJob jb[8];
        int st[8];
        for (int t = 0; t < nt; t++) {
            jb[t] = (KdLoraFastJob){ W, m->fast_a, m->fast_b, m->fast_st, N, m->full_K, k_off, k_len, m->fast_R, N * t / nt, N * (t + 1) / nt };
            st[t] = t && !pthread_create(&th[t], NULL, kd_lora_fast_worker, &jb[t]);
            if (t && !st[t]) kd_lora_fast_worker(&jb[t]);
        }
        kd_lora_fast_worker(&jb[0]);
        for (int t = 1; t < nt; t++) if (st[t]) pthread_join(th[t], NULL);
        return;
    }
    for (int i = 0; i < m->count; i++) {
        kd_run_patch_apply_subk_mt(&m->items[i], W, N, k_off, k_len, nt);
    }
}

/* ---------------- Open-Time DoRA Norm Precomputation (1x at load, 0x per step) ---------------- */
typedef struct {
    const KdRunPatch *p;
    const uint16_t *W;
    int N, K, n0, n1;
    float *row_sc;
    double *col;
} KdDoraNormJob;

static void *kd_dora_norm_worker(void *v) {
    const KdDoraNormJob *j = (const KdDoraNormJob *)v;
    const KdRunPatch *p = j->p;
    const int K = j->K;
    if (p->maxis == 0) {
        for (int n = j->n0; n < j->n1; n++) {
            const uint16_t *wn = j->W + (size_t)n * K;
            double s = 0.0;
            for (int k = 0; k < K; k++) { double wv = (double)h2f(wn[k]); s += wv * wv; }
            j->row_sc[n] = p->dora_mag[n] / (float)(sqrt(s) + 1.1920929e-7);
        }
    } else {
        float *row = (float *)malloc((size_t)K * sizeof(float));
        if (!row) return NULL;
        for (int n = j->n0; n < j->n1; n++) {
            kd_run_patch_row_subk(p, n, 0, K, row);
            const uint16_t *wn = j->W + (size_t)n * K;
            for (int k = 0; k < K; k++) {
                const double c = (double)h2f(wn[k]) + (double)row[k];
                j->col[k] += c * c;
            }
        }
        free(row);
    }
    return NULL;
}

static int kd_dora_precompute_patch(KdRunPatch *p, const uint16_t *W, int N, int K, int nt) {
    if (!p->has_dora) return 0;
    if (nt < 1) nt = 1;
    if (nt > 8) nt = 8;
    const int nlen = (p->maxis == 0) ? N : K;
    p->dora_sc = (float *)malloc((size_t)nlen * sizeof(float));
    if (!p->dora_sc) return -3;

    double *col = NULL;
    if (p->maxis == 1) {
        col = (double *)calloc((size_t)nt * (size_t)K, sizeof(double));
        if (!col) { free(p->dora_sc); p->dora_sc = NULL; return -3; }
    }
    if (nt == 1 || N < 64) {
        KdDoraNormJob jb = { p, W, N, K, 0, N, p->dora_sc, col };
        kd_dora_norm_worker(&jb);
    } else {
        pthread_t th[8];
        KdDoraNormJob jb[8];
        int st[8];
        for (int t = 0; t < nt; t++) {
            jb[t] = (KdDoraNormJob){ p, W, N, K, N * t / nt, N * (t + 1) / nt, p->dora_sc, col ? (col + (size_t)t * K) : NULL };
            st[t] = t && !pthread_create(&th[t], NULL, kd_dora_norm_worker, &jb[t]);
            if (t && !st[t]) kd_dora_norm_worker(&jb[t]);
        }
        kd_dora_norm_worker(&jb[0]);
        for (int t = 1; t < nt; t++) if (st[t]) pthread_join(th[t], NULL);
    }
    if (p->maxis == 1) {
        const int nsum = (nt == 1 || N < 64) ? 1 : nt;
        for (int k = 0; k < K; k++) {
            double s = 0.0;
            for (int t = 0; t < nsum; t++) s += col[(size_t)t * K + k];
            p->dora_sc[k] = p->dora_mag[k] / (float)(sqrt(s) + 1.1920929e-7);
        }
        free(col);
    }
    free(p->dora_mag);
    p->dora_mag = NULL;
    return 0;
}

static int kd_dora_precompute_mat(KdRunMat *m, uint16_t *W, int N, int K, int nt) {
    if (!m->has_dora) return 0;
    int last_dora = -1;
    for (int i = 0; i < m->count; i++) if (m->items[i].has_dora) last_dora = i;
    for (int i = 0; i <= last_dora; i++) {
        KdRunPatch *p = &m->items[i];
        if (p->has_dora) {
            int r = kd_dora_precompute_patch(p, W, N, K, nt);
            if (r < 0) return r;
        }
        if (i < last_dora) kd_run_patch_apply_subk_mt(p, W, N, 0, K, nt);
    }
    return 0;
}

/* Joint [W_o (D, D) | W_d (D, 3D)] DoRA precomputation for Klein single-block to_out / linear2.
 * Walks original LoraSet order (lib_idx 0..nl-1) so asymmetric LoRAs (touching only o or only d) pair accurately. */
static int kd_dora_precompute_joint_od(KdRunMat *mo, KdRunMat *md, uint16_t *Wo, uint16_t *Wd, int D, int nl, int nt) {
    if (!mo->has_dora && !md->has_dora) return 0;
    const int Ko = D, Kd = 3 * D;
    int last_li = -1;
    for (int i = 0; i < mo->count; i++) if (mo->items[i].has_dora && mo->items[i].lib_idx > last_li) last_li = mo->items[i].lib_idx;
    for (int i = 0; i < md->count; i++) if (md->items[i].has_dora && md->items[i].lib_idx > last_li) last_li = md->items[i].lib_idx;

    int io = 0, id = 0;
    for (int li = 0; li <= last_li && li < nl; li++) {
        KdRunPatch *po = (io < mo->count && mo->items[io].lib_idx == li) ? &mo->items[io++] : NULL;
        KdRunPatch *pd = (id < md->count && md->items[id].lib_idx == li) ? &md->items[id++] : NULL;
        if (!po && !pd) continue;
        const int dora_here = (po && po->has_dora) || (pd && pd->has_dora);
        if (dora_here) {
            const int ax = (po && po->has_dora) ? po->maxis : pd->maxis;
            if (ax == 0) {
                const float *mag = (po && po->has_dora) ? po->dora_mag : pd->dora_mag;
                float *sc = (float *)malloc((size_t)D * sizeof(float));
                if (!sc) return -3;
                for (int n = 0; n < D; n++) {
                    const uint16_t *ro = Wo + (size_t)n * Ko;
                    const uint16_t *rd = Wd + (size_t)n * Kd;
                    double s = 0.0;
                    for (int k = 0; k < Ko; k++) { double v = h2f(ro[k]); s += v * v; }
                    for (int k = 0; k < Kd; k++) { double v = h2f(rd[k]); s += v * v; }
                    sc[n] = mag[n] / (float)(sqrt(s) + 1.1920929e-7);
                }
                if (po && po->has_dora) {
                    po->dora_sc = (float *)malloc((size_t)D * sizeof(float));
                    if (!po->dora_sc) { free(sc); return -3; }
                    memcpy(po->dora_sc, sc, (size_t)D * sizeof(float));
                    free(po->dora_mag); po->dora_mag = NULL;
                }
                if (pd && pd->has_dora) {
                    pd->dora_sc = (float *)malloc((size_t)D * sizeof(float));
                    if (!pd->dora_sc) { free(sc); return -3; }
                    memcpy(pd->dora_sc, sc, (size_t)D * sizeof(float));
                    free(pd->dora_mag); pd->dora_mag = NULL;
                }
                free(sc);
            } else {
                if (po && po->has_dora) {
                    int r = kd_dora_precompute_patch(po, Wo, D, Ko, nt);
                    if (r < 0) return r;
                }
                if (pd && pd->has_dora) {
                    if (pd->dora_mag_len == Ko + Kd) {
                        memmove(pd->dora_mag, pd->dora_mag + Ko, (size_t)Kd * sizeof(float));
                        pd->dora_mag_len = Kd;
                    }
                    int r = kd_dora_precompute_patch(pd, Wd, D, Kd, nt);
                    if (r < 0) return r;
                }
            }
        }
        if (li < last_li) {
            if (po) kd_run_patch_apply_subk_mt(po, Wo, D, 0, Ko, nt);
            if (pd) kd_run_patch_apply_subk_mt(pd, Wd, D, 0, Kd, nt);
        }
    }
    return 0;
}

/* ---------------- 1. Metheus-D Anima Public Entrypoints ---------------- */
static int kd_anima_lora_has_blk(const KdAnimaLora *l, int blk) {
    return (l && blk >= 0 && blk < l->nb && l->blk_any[blk]) ? 1 : 0;
}

static void kd_anima_lora_apply_mat(const KdAnimaLora *l, int blk, int mat_idx, uint16_t *W, int N, int K) {
    if (!l || blk < 0 || blk >= l->nb || !l->blk_any[blk]) return;
    const KdRunMat *m = &l->mats[blk * 10 + mat_idx];
    if (m->count == 0) return;
    kd_run_mat_apply_subk_mt(m, W, N, 0, K, l->n_threads);
}

static void kd_anima_lora_log_step(const KdAnimaLora *l, double step_lora_ms, int step_lora_blks, int w_slots) {
    if (!l) return;
    double avg_blk = step_lora_blks > 0 ? (step_lora_ms / step_lora_blks) : 0.0;
    LOGI("anima lora: %.1f ms (%d blks, %.1f ms/blk, total_rank=%d, mats=%d, lokr=%d, dora=%d, w_slots=%d)",
         step_lora_ms, step_lora_blks, avg_blk,
         l->total_rank, l->used_mats, l->n_lokr, l->n_dora, w_slots);
}

static int deng_set_lora_impl(DEng *e, const char *set_path) {
    if (!e) return -4;

    if (e->lora) { kd_anima_lora_free(e->lora); e->lora = NULL; }
    if (e->wfin && e->wfin_base) memcpy(e->wfin, e->wfin_base, (size_t)64 * 2048 * sizeof(float));
    e->loaded_blk[0] = -1;
    e->loaded_blk[1] = -1;

    if (!set_path || !set_path[0]) return 0;
    if (e->fmt < 0 || e->fmt > 3) {
        LOGE("dlora anima: unsupported base format=%d", e->fmt);
        return -5;
    }

    KdSetLib libs[16];
    const int nl = kd_read_set(set_path, libs, 16);
    if (nl < 0) return nl;

    double t0 = now_ms();
    KdAnimaLora *lora = (KdAnimaLora *)calloc(1, sizeof(*lora));
    if (!lora) return -3;
    lora->nb = e->nb;
    int nt = kd_read_knob(e->dir, "KD_LORA_THREADS", 4);
    if (nt < 1) nt = 1; else if (nt > 8) nt = 8;
    lora->n_threads = nt;
    lora->blk_any = (uint8_t *)calloc((size_t)e->nb, 1);
    lora->mats = (KdRunMat *)calloc((size_t)e->nb * 10, sizeof(KdRunMat));
    if (!lora->blk_any || !lora->mats) { kd_anima_lora_free(lora); return -3; }

    int err = 0;
    char pre[160];

    for (int blk = 0; blk < e->nb && !err; blk++) {
        for (int m = 0; m < 10 && !err; m++) {
            KdRunMat *rm = &lora->mats[blk * 10 + m];
            snprintf(pre, sizeof(pre), "b%d_%s", blk, KD_ANIMA_LKEY[m]);
            for (int li = 0; li < nl && !err; li++) {
                KdRunPatch p;
                int lr = kd_run_patch_load_ex(libs[li].dir, pre, KD_ANIMA_LIN[m], KD_ANIMA_LOUT[m], libs[li].st, 0, 0, &p);
                if (lr < 0) { kd_run_patch_free(&p); err = lr; break; }
                if (lr > 0) {
                    int pr = kd_run_mat_push(rm, &p);
                    if (pr < 0) { kd_run_patch_free(&p); err = pr; break; }
                    lora->total_rank += p.R;
                    if (p.w1) lora->n_lokr++;
                    if (p.has_dora) lora->n_dora++;
                }
            }
            if (!err && rm->count > 0) {
                lora->blk_any[blk] = 1;
                lora->used_mats++;
                err = kd_run_mat_finalize_fast(rm, KD_ANIMA_LOUT[m], KD_ANIMA_LIN[m]);
            }
        }
    }

    KdRunMat fin_mat;
    memset(&fin_mat, 0, sizeof(fin_mat));
    for (int li = 0; li < nl && !err; li++) {
        KdRunPatch p;
        int lr = kd_run_patch_load_ex(libs[li].dir, "final", 2048, 64, libs[li].st, 0, 0, &p);
        if (lr < 0) { kd_run_patch_free(&p); err = lr; break; }
        if (lr > 0) {
            int pr = kd_run_mat_push(&fin_mat, &p);
            if (pr < 0) { kd_run_patch_free(&p); err = pr; break; }
            lora->total_rank += p.R;
            if (p.w1) lora->n_lokr++;
            if (p.has_dora) lora->n_dora++;
        }
    }
    if (!err && fin_mat.count > 0) {
        lora->used_mats++;
        err = kd_run_mat_finalize_fast(&fin_mat, 64, 2048);
    }

    int dora_blks = 0;
    const char *wbase = e->wdir[0] ? e->wdir : e->dir;
    for (int blk = 0; blk < e->nb && !err; blk++) {
        if (!lora->blk_any[blk]) continue;
        int blk_dora = 0;
        for (int m = 0; m < 10; m++) if (lora->mats[blk * 10 + m].has_dora) { blk_dora = 1; break; }
        if (!blk_dora) continue;

        char wpath[640];
        snprintf(wpath, sizeof(wpath), "%s/weights_b%d.f16", wbase, blk);
        if (read_exact(wpath, e->raw_wbuf, e->raw_wbytes) != 0) {
            LOGE("dlora anima dora-precompute read failed: %s", wpath);
            err = -1; break;
        }
        const uint8_t *p = e->raw_wbuf;
        for (int m = 0; m < 10 && !err; m++) {
            const int K = KD_ANIMA_LIN[m], N = KD_ANIMA_LOUT[m];
            KdRunMat *rm = &lora->mats[blk * 10 + m];
            if (rm->has_dora) {
                kd_unpack_mat_f16_mt(p, e->mlp_tmp, N, K, e->fmt);
                err = kd_dora_precompute_mat(rm, e->mlp_tmp, N, K, lora->n_threads);
            }
            p += kd_wbytes((size_t)N * K, e->fmt);
        }
        dora_blks++;
    }

    if (!err && fin_mat.count > 0 && e->wfin && e->wfin_base) {
        uint16_t *fw = (uint16_t *)malloc((size_t)64 * 2048 * 2);
        if (!fw) {
            err = -3;
        } else {
            for (size_t i = 0; i < (size_t)64 * 2048; i++) fw[i] = f2h(e->wfin_base[i]);
            if (fin_mat.has_dora) {
                uint16_t *fw_tmp = (uint16_t *)malloc((size_t)64 * 2048 * 2);
                if (!fw_tmp) err = -3;
                else {
                    memcpy(fw_tmp, fw, (size_t)64 * 2048 * 2);
                    err = kd_dora_precompute_mat(&fin_mat, fw_tmp, 64, 2048, 1);
                    free(fw_tmp);
                }
            }
            if (!err) {
                kd_run_mat_apply_subk_mt(&fin_mat, fw, 64, 0, 2048, 1);
                for (size_t i = 0; i < (size_t)64 * 2048; i++) e->wfin[i] = h2f(fw[i]);
            }
            free(fw);
        }
    }
    kd_run_mat_free(&fin_mat);

    if (err) {
        kd_anima_lora_free(lora);
        if (e->wfin && e->wfin_base) memcpy(e->wfin, e->wfin_base, (size_t)64 * 2048 * sizeof(float));
        return err;
    }

    const int used = lora->used_mats;
    int any_blk = 0;
    for (int b = 0; b < e->nb; b++) if (lora->blk_any[b]) { any_blk = 1; break; }
    LOGI("anima lora loaded: %d Linears (total_rank=%d, lokr=%d, dora=%d/%d blks, th=%d) in %.1f ms",
         used, lora->total_rank, lora->n_lokr, lora->n_dora, dora_blks, lora->n_threads, now_ms() - t0);
    if (any_blk) e->lora = lora;
    else kd_anima_lora_free(lora);
    return used;
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nLora(
    JNIEnv *env, jclass cls, jlong jh, jstring jset
) {
    (void)cls;
    DEng *e = (DEng *)(intptr_t)jh;
    if (!e) return -4;
    if (!jset) return deng_set_lora_impl(e, NULL);
    const char *set = (*env)->GetStringUTFChars(env, jset, NULL);
    int r = deng_set_lora_impl(e, set);
    (*env)->ReleaseStringUTFChars(env, jset, set);
    return r;
}

/* ---------------- 2. Metheus-D FLUX.2 Klein Public Entrypoints ---------------- */
static int kd_klein_lora_has_stream(const KdKleinLora *l, int sid) {
    return (l && sid >= 0 && sid < l->n_streams && l->stream_any[sid]) ? 1 : 0;
}

static void kd_klein_lora_apply_mat(const KdKleinLora *l, int sid, int mat_idx,
                                    uint16_t *W, int N, int k_off, int k_len) {
    if (!l || sid < 0 || sid >= l->n_streams || !l->stream_any[sid]) return;
    const KdRunMat *m = &l->mats[sid * 7 + mat_idx];
    if (m->count == 0) return;
    kd_run_mat_apply_subk_mt(m, W, N, k_off, k_len, l->n_threads);
}

static void kd_klein_lora_log_step(const KdKleinLora *l, double dbl_ms, double sng_ms, int streams, int prefetch) {
    if (!l) return;
    LOGI("klein lora: %.1f ms (dbl %.1f ms + sng %.1f ms, %d streams, total_rank=%d, mats=%d, lokr=%d, dora=%d, prefetch=%d)",
         dbl_ms + sng_ms, dbl_ms, sng_ms, streams,
         l->total_rank, l->used_mats, l->n_lokr, l->n_dora, prefetch);
}

/* Helper to read stream s (0 or 1 for double, 0 for single) for DoRA precomputation */
static int kd_klein_dora_precompute_stream(KdKlein *e, KdKleinLora *lora, FILE *f, int sid, int is_single, int nl) {
    const int D = e->D, fmt = e->fmt, nt = lora->n_threads;
    const size_t b_dd = kd_wbytes((size_t)D * D, fmt);
    const size_t b_3dd = kd_wbytes((size_t)3 * D * D, fmt);
    KdRunMat *sm = &lora->mats[sid * 7];
    const int joint_od = is_single && (sm[3].has_dora || sm[6].has_dora);
    uint16_t *wo_buf = NULL, *wd_buf = NULL;
    int err = 0;

    if (joint_od) {
        wo_buf = (uint16_t *)malloc((size_t)D * D * 2);
        wd_buf = (uint16_t *)malloc((size_t)D * (size_t)(3 * D) * 2);
        if (!wo_buf || !wd_buf) { free(wo_buf); free(wd_buf); return -3; }
    } else if (sm[6].has_dora) {
        wd_buf = (uint16_t *)malloc((size_t)D * (size_t)(3 * D) * 2);
        if (!wd_buf) return -3;
    }

    /* 0..3: q, k, v, o [D, D] */
    for (int m = 0; m < 4 && !err; m++) {
        if (fread(e->raw_mat, 1, b_dd, f) != b_dd) { err = -1; break; }
        if (m == 3 && joint_od) {
            kd_unpack_mat_f16_mt(e->raw_mat, wo_buf, D, D, fmt);
        } else if (sm[m].has_dora) {
            kd_unpack_mat_f16_mt(e->raw_mat, e->unp_tmp, D, D, fmt);
            err = kd_dora_precompute_mat(&sm[m], e->unp_tmp, D, D, nt);
        }
    }
    /* 4..5: g, u [3D, D] */
    for (int m = 4; m <= 5 && !err; m++) {
        if (fread(e->raw_mat, 1, b_3dd, f) != b_3dd) { err = -1; break; }
        if (sm[m].has_dora) {
            kd_unpack_mat_f16_mt(e->raw_mat, e->unp_tmp, 3 * D, D, fmt);
            err = kd_dora_precompute_mat(&sm[m], e->unp_tmp, 3 * D, D, nt);
        }
    }
    /* 6: d chunks 0..2 ([D, D] each -> stitch into [D, 3D] row-major if needed) */
    for (int c = 0; c < 3 && !err; c++) {
        if (fread(e->raw_mat, 1, b_dd, f) != b_dd) { err = -1; break; }
        if (wd_buf) {
            kd_unpack_mat_f16_mt(e->raw_mat, e->unp_tmp, D, D, fmt);
            for (int r = 0; r < D; r++) {
                memcpy(wd_buf + (size_t)r * (3 * D) + (size_t)c * D, e->unp_tmp + (size_t)r * D, (size_t)D * 2);
            }
        }
    }
    if (!err) {
        if (joint_od) err = kd_dora_precompute_joint_od(&sm[3], &sm[6], wo_buf, wd_buf, D, nl, nt);
        else if (sm[6].has_dora) err = kd_dora_precompute_mat(&sm[6], wd_buf, D, 3 * D, nt);
    }
    free(wo_buf);
    free(wd_buf);
    return err;
}

static int kd_klein_set_lora_impl(KdKlein *e, const char *set_path) {
    if (!e) return -4;

    if (e->lora) { kd_klein_lora_free(e->lora); e->lora = NULL; }
    e->loaded_blk[0] = -1;
    e->loaded_blk[1] = -1;

    if (!set_path || !set_path[0]) return 0;
    if (e->fmt < 0 || e->fmt > 3) {
        LOGE("dlora klein: unsupported base format=%d", e->fmt);
        return -5;
    }

    KdSetLib libs[16];
    const int nl = kd_read_set(set_path, libs, 16);
    if (nl < 0) return nl;

    const int D = e->D, F = 3 * D, nb = e->nb, nd = e->nd;
    const int n_streams = nd + nb; /* double: 2*nd, single: nb-nd */
    static const char *const KKEY[7] = { "q", "k", "v", "o", "g", "u", "d" };
    const int K_IN[7]  = { D, D, D, D, D, D, F };
    const int K_OUT[7] = { D, D, D, D, F, F, D };

    double t0 = now_ms();
    KdKleinLora *lora = (KdKleinLora *)calloc(1, sizeof(*lora));
    if (!lora) return -3;
    lora->nb = nb; lora->nd = nd; lora->D = D; lora->n_streams = n_streams;
    int nt = kd_read_knob(e->dir, "KD_LORA_THREADS", 4);
    if (nt < 1) nt = 1; else if (nt > 8) nt = 8;
    lora->n_threads = nt;
    lora->stream_any = (uint8_t *)calloc((size_t)n_streams, 1);
    lora->mats = (KdRunMat *)calloc((size_t)n_streams * 7, sizeof(KdRunMat));
    if (!lora->stream_any || !lora->mats) { kd_klein_lora_free(lora); return -3; }

    int err = 0;
    char pre[160];

    /* 1. Load & validate all Double (2*nd streams) and Single (nb-nd streams) Linears */
    for (int blk = 0; blk < nb && !err; blk++) {
        const int is_sng = (blk >= nd);
        const int n_st = is_sng ? 1 : 2;
        for (int s = 0; s < n_st && !err; s++) {
            const int sid = is_sng ? (2 * nd + (blk - nd)) : (blk * 2 + s);
            for (int m = 0; m < 7 && !err; m++) {
                KdRunMat *rm = &lora->mats[sid * 7 + m];
                if (is_sng) snprintf(pre, sizeof(pre), "kb.s%d.%s", blk - nd, KKEY[m]);
                else        snprintf(pre, sizeof(pre), "kb.d%d.%d.%s", blk, s, KKEY[m]);
                const int hp = (m == 0 || m == 1) ? 1 : 0;
                const int allow_dora = (is_sng && (m == 3 || m == 6)) ? (D + F) : 0;
                for (int li = 0; li < nl && !err; li++) {
                    KdRunPatch p;
                    int lr = kd_run_patch_load_ex(libs[li].dir, pre, K_IN[m], K_OUT[m], libs[li].st, hp, allow_dora, &p);
                    if (lr < 0) { kd_run_patch_free(&p); err = lr; break; }
                    if (lr > 0) {
                        p.lib_idx = li;
                        int pr = kd_run_mat_push(rm, &p);
                        if (pr < 0) { kd_run_patch_free(&p); err = pr; break; }
                        lora->total_rank += p.R;
                        if (p.w1) lora->n_lokr++;
                        if (p.has_dora) lora->n_dora++;
                    }
                }
                if (!err && rm->count > 0) {
                    lora->stream_any[sid] = 1;
                    lora->used_mats++;
                    err = kd_run_mat_finalize_fast(rm, K_OUT[m], K_IN[m]);
                }
            }
        }
    }

    /* 2. Precompute DoRA norms ONCE for any block containing DoRA */
    int dora_blks = 0;
    const char *wbase = e->wdir[0] ? e->wdir : e->dir;
    const size_t stream_bytes = kd_wbytes((size_t)D * D, e->fmt) * 7 + kd_wbytes((size_t)3 * D * D, e->fmt) * 2;
    for (int blk = 0; blk < nb && !err; blk++) {
        const int is_sng = (blk >= nd);
        const int n_st = is_sng ? 1 : 2;
        int blk_dora = 0;
        for (int s = 0; s < n_st; s++) {
            const int sid = is_sng ? (2 * nd + (blk - nd)) : (blk * 2 + s);
            for (int m = 0; m < 7; m++) if (lora->mats[sid * 7 + m].has_dora) blk_dora = 1;
        }
        if (!blk_dora) continue;

        char wpath[640];
        snprintf(wpath, sizeof(wpath), "%s/weights_b%d.f16", wbase, blk);
        FILE *f = fopen(wpath, "rb");
        if (!f) { LOGE("dlora klein dora-precompute open failed: %s", wpath); err = -1; break; }
        for (int s = 0; s < n_st && !err; s++) {
            const int sid = is_sng ? (2 * nd + (blk - nd)) : (blk * 2 + s);
            int s_dora = 0;
            for (int m = 0; m < 7; m++) if (lora->mats[sid * 7 + m].has_dora) s_dora = 1;
            if (!s_dora) {
                if (fseeko(f, (off_t)stream_bytes, SEEK_CUR) != 0) err = -1;
            } else {
                err = kd_klein_dora_precompute_stream(e, lora, f, sid, is_sng, nl);
            }
        }
        fclose(f);
        dora_blks++;
    }

    if (err) {
        kd_klein_lora_free(lora);
        return err;
    }

    const int used = lora->used_mats;
    int any_st = 0;
    for (int s = 0; s < n_streams; s++) if (lora->stream_any[s]) { any_st = 1; break; }
    LOGI("klein lora loaded: %d Linears (total_rank=%d, lokr=%d, dora=%d/%d blks, th=%d) in %.1f ms",
         used, lora->total_rank, lora->n_lokr, lora->n_dora, dora_blks, lora->n_threads, now_ms() - t0);
    if (any_st) e->lora = lora;
    else kd_klein_lora_free(lora);
    return used;
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nK2Lora(
    JNIEnv *env, jclass cls, jlong jh, jstring jset
) {
    (void)cls;
    KdKlein *e = (KdKlein *)(intptr_t)jh;
    if (!e) return -4;
    if (!jset) return kd_klein_set_lora_impl(e, NULL);
    const char *set = (*env)->GetStringUTFChars(env, jset, NULL);
    int r = kd_klein_set_lora_impl(e, set);
    (*env)->ReleaseStringUTFChars(env, jset, set);
    return r;
}

#endif /* KD_DLORA_INC */
