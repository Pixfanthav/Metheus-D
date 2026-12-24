/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_klein.inc (included by kd_engine.c) -- FLUX.2 Klein 4B MDLA engine + MossAux + DirectBuffer for Metheus-D.
 *
 * Opens the device's own libneuronusdk_adapter*.mtk.so at run time with standard Android NDK
 * <android/NeuralNetworksTypes.h> enums (no MediaTek headers or binaries are used).
 * Key optimizations verified on Dimensity 9300+..9500 (MDLA 5.1..6.1, L1 = 7168 KB):
 *   - K-split=2 (1536 + 1536) on all [D=3072, D=3072] linears: avoids MDLA K>2048 cliff (127 ms -> 33.9 ms = 3.75x!).
 *     Stored as two contiguous [D, D/2] halves inside each 18.87 MB AHWB and bound at offset 0 / half_b.
 *   - SwiGLU MLP (F=9216) split x3 into [3072, 3072] chunks matching kconv's put_down layout.
 *   - L1-resident per-head SA (nh=24, nq=4/5/6 keeping score tile <= 7.0 MB) + additive key-padding mask (0 ms overhead).
 *   - FP16 overflow-free LayerNorm & Q/K RMSNorm via ANEURALNETWORKS_L2_NORMALIZATION (0.05% relL2 vs FP32).
 *   - Dual-use 2x13 AHWB weight pool (490 MB DMA): slot 0=txt, slot 1=img for 5 double blocks; ping-pong prefetch for 20 single blocks.
 *   - Lean 1-matrix-at-a-time streaming weight unpack (supports fp16 / q8 / q4 / i8 via kd_wfmt.h; only 113 MB CPU scratch).
 */
#ifndef KD_KLEIN_INC
#define KD_KLEIN_INC

#include <sys/mman.h>

/* ---------------- 1. Direct Native Buffers (DEngine.nDirect / nFreeDirect) ---------------- */
JNIEXPORT jobject JNICALL Java_dev_kroma_open_DEngine_nDirect(JNIEnv *env, jclass cls, jlong bytes) {
    (void)cls;
    if (bytes <= 0) return NULL;
    void *p = calloc(1, (size_t)bytes);
    if (!p) return NULL;
    return (*env)->NewDirectByteBuffer(env, p, bytes);
}

JNIEXPORT void JNICALL Java_dev_kroma_open_DEngine_nFreeDirect(JNIEnv *env, jclass cls, jobject buf) {
    (void)cls;
    if (!buf) return;
    void *p = (*env)->GetDirectBufferAddress(env, buf);
    free(p);
}

/* ---------------- 2. MossAux CPU NEON FP16->FP32 Linear (DEngine.nMossAux / nMossLinear) ---------------- */
typedef struct { void *map; size_t len; } KdMossAux;
typedef struct { const __fp16 *w, *b; const float *x; float *out; int M, K, N, n0, n1; } KdMlinJob;

static void *kd_mlin_worker(void *a_) {
    const KdMlinJob *a = (const KdMlinJob *)a_;
    const int K = a->K, M = a->M, N = a->N;
    int n = a->n0;
#if defined(__aarch64__)
    for (; n + 4 <= a->n1; n += 4) {
        const __fp16 *w0 = a->w + (size_t)n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            const float *x0 = a->x + (size_t)m * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
            float32x4_t c[4][4];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) c[i][j] = vdupq_n_f32(0.f);
            for (int k = 0; k < K; k += 4) {
                const float32x4_t W0 = vcvt_f32_f16(vld1_f16(w0 + k));
                const float32x4_t W1 = vcvt_f32_f16(vld1_f16(w1 + k));
                const float32x4_t W2 = vcvt_f32_f16(vld1_f16(w2 + k));
                const float32x4_t W3 = vcvt_f32_f16(vld1_f16(w3 + k));
                const float32x4_t X[4] = { vld1q_f32(x0 + k), vld1q_f32(x1 + k), vld1q_f32(x2 + k), vld1q_f32(x3 + k) };
                for (int i = 0; i < 4; i++) {
                    c[i][0] = vfmaq_f32(c[i][0], X[i], W0);
                    c[i][1] = vfmaq_f32(c[i][1], X[i], W1);
                    c[i][2] = vfmaq_f32(c[i][2], X[i], W2);
                    c[i][3] = vfmaq_f32(c[i][3], X[i], W3);
                }
            }
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++)
                a->out[(size_t)(m + i) * N + n + j] = vaddvq_f32(c[i][j]) + (a->b ? (float)a->b[n + j] : 0.f);
        }
        for (; m < M; m++) {
            const float *xr = a->x + (size_t)m * K;
            for (int j = 0; j < 4; j++) {
                const __fp16 *wr = a->w + (size_t)(n + j) * K;
                float32x4_t c = vdupq_n_f32(0.f);
                for (int k = 0; k < K; k += 4) c = vfmaq_f32(c, vld1q_f32(xr + k), vcvt_f32_f16(vld1_f16(wr + k)));
                a->out[(size_t)m * N + n + j] = vaddvq_f32(c) + (a->b ? (float)a->b[n + j] : 0.f);
            }
        }
    }
#endif
    for (; n < a->n1; n++) {
        const __fp16 *wr = a->w + (size_t)n * K;
        const float bv = a->b ? (float)a->b[n] : 0.f;
        for (int m = 0; m < M; m++) {
            const float *xr = a->x + (size_t)m * K;
            float s = 0.f;
            for (int k = 0; k < K; k++) s += xr[k] * (float)wr[k];
            a->out[(size_t)m * N + n] = s + bv;
        }
    }
    return NULL;
}

JNIEXPORT jlong JNICALL Java_dev_kroma_open_DEngine_nMossAux(JNIEnv *env, jclass cls, jstring jpath) {
    (void)cls;
    const char *p = (*env)->GetStringUTFChars(env, jpath, NULL);
    int fd = open(p, O_RDONLY);
    (*env)->ReleaseStringUTFChars(env, jpath, p);
    if (fd < 0) return 0;
    off_t len = lseek(fd, 0, SEEK_END);
    if (len <= 0) { close(fd); return 0; }
    void *m = mmap(NULL, (size_t)len, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return 0;
    KdMossAux *a = malloc(sizeof(*a));
    if (!a) { munmap(m, (size_t)len); return 0; }
    a->map = m; a->len = (size_t)len;
    return (jlong)(intptr_t)a;
}

JNIEXPORT void JNICALL Java_dev_kroma_open_DEngine_nMossAuxClose(JNIEnv *env, jclass cls, jlong jh) {
    (void)env; (void)cls;
    KdMossAux *a = (KdMossAux *)(intptr_t)jh;
    if (!a) return;
    if (a->map) munmap(a->map, a->len);
    free(a);
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nMossLinear(
    JNIEnv *env, jclass cls, jlong jh, jlong woff, jlong boff, jint N, jint K, jfloatArray jx, jint M, jfloatArray jout
) {
    (void)cls;
    KdMossAux *a = (KdMossAux *)(intptr_t)jh;
    if (!a || K <= 0 || N <= 0 || M <= 0 || (K % 4) != 0) return -1;
    if ((size_t)woff + (size_t)N * K * 2 > a->len || (boff >= 0 && (size_t)boff + (size_t)N * 2 > a->len)) return -2;
    if ((*env)->GetArrayLength(env, jx) < M * K || (*env)->GetArrayLength(env, jout) < M * N) return -3;
    float *x = (*env)->GetFloatArrayElements(env, jx, NULL);
    float *o = (*env)->GetFloatArrayElements(env, jout, NULL);
    enum { NT = 8 };
    pthread_t th[NT]; KdMlinJob jb[NT];
    const __fp16 *w = (const __fp16 *)((const uint8_t *)a->map + woff);
    const __fp16 *b = boff >= 0 ? (const __fp16 *)((const uint8_t *)a->map + boff) : NULL;
    const int per = ((N + NT - 1) / NT + 3) & ~3;
    int nt = 0;
    for (int t = 0; t < NT; t++) {
        int n0 = t * per, n1 = n0 + per < N ? n0 + per : N;
        if (n0 >= n1) break;
        jb[nt] = (KdMlinJob){ w, b, x, o, M, K, N, n0, n1 };
        pthread_create(&th[nt], NULL, kd_mlin_worker, &jb[nt]);
        nt++;
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    (*env)->ReleaseFloatArrayElements(env, jout, o, 0);
    (*env)->ReleaseFloatArrayElements(env, jx, x, JNI_ABORT);
    return 0;
}

/* ---------------- 3. FLUX.2 Klein 4B MDLA Engine (K-split=1|2|4 + L1-SA + L2_NORM + opt W8A16) ---------------- */
static int kd_klein_pick_ksplit(uint32_t l1_kb) {
    /* 7168 KB (9300+..9500) & 4096 KB keep ksplit=2 (Wk=1536); <= 2048 KB uses ksplit=4 (Wk=768) to halve L1 pressure. */
    if (l1_kb > 0 && l1_kb <= 2048) return 4;
    return 2;
}

static uint32_t kd_op_lin(MBuilder *b, const uint32_t xp[4], const uint32_t wp[4], uint32_t wsc,
                          uint32_t M, uint32_t D, int ksplit, int w8a16, uint32_t act, uint32_t f0, uint32_t t1) {
    if (w8a16) {
        uint32_t y = op_bmm2_w8a16_raw(b, xp[0], wp[0], M, D, f0, t1);
        for (int p = 1; p < ksplit; p++) {
            y = op_bin2(b, ANEURALNETWORKS_ADD, y, op_bmm2_w8a16_raw(b, xp[p], wp[p], M, D, f0, t1), M, D, act);
        }
        return op_bin2(b, ANEURALNETWORKS_MUL, y, wsc, M, D, act);
    }
    uint32_t y = op_bmm2(b, xp[0], wp[0], M, D, f0, t1);
    for (int p = 1; p < ksplit; p++) {
        uint32_t yp = op_bmm2(b, xp[p], wp[p], M, D, f0, t1);
        y = op_bin2(b, ANEURALNETWORKS_ADD, y, yp, M, D, act);
    }
    return y;
}

static void kd_prep_in_lin(MBuilder *b, uint32_t x, uint32_t M, uint32_t D, int ksplit, int w8a16,
                           uint32_t i1, uint32_t ks_c, uint32_t xp[4]) {
    for (int p = 0; p < 4; p++) xp[p] = 0;
    if (ksplit > 1) {
        uint32_t wk = D / (uint32_t)ksplit;
        uint32_t a[4];
        for (int p = 0; p < ksplit; p++) a[p] = mb_f16_2d(b, M, wk);
        uint32_t ii[3] = {x, i1, ks_c};
        mb_op(b, ANEURALNETWORKS_SPLIT, 3, ii, (uint32_t)ksplit, a);
        for (int p = 0; p < ksplit; p++) xp[p] = w8a16 ? op_quant16(b, a[p], M, wk) : a[p];
    } else {
        xp[0] = w8a16 ? op_quant16(b, x, M, D) : x;
    }
}

static uint32_t kd_build_swiglu3(
    MBuilder *b, const uint32_t hp[4],
    const uint32_t wg[3][4], const uint32_t wu[3][4], const uint32_t wd[3][4],
    const uint32_t sg[3], const uint32_t su[3], const uint32_t sd[3],
    uint32_t M, uint32_t D, int ksplit, int w8a16, uint32_t act, uint32_t f0, uint32_t t1, uint32_t i1, uint32_t ks_c
) {
    uint32_t acc = 0;
    for (int c = 0; c < 3; c++) {
        uint32_t g = kd_op_lin(b, hp, wg[c], sg[c], M, D, ksplit, w8a16, act, f0, t1);
        uint32_t u = kd_op_lin(b, hp, wu[c], su[c], M, D, ksplit, w8a16, act, f0, t1);
        uint32_t sgv = mb_f16_2d(b, M, D);
        { uint32_t ii[1] = {g}, oo[1] = {sgv}; mb_op(b, ANEURALNETWORKS_LOGISTIC, 1, ii, 1, oo); }
        uint32_t gu = op_bin2(b, ANEURALNETWORKS_MUL, op_bin2(b, ANEURALNETWORKS_MUL, g, sgv, M, D, act), u, M, D, act);
        uint32_t gup[4]; kd_prep_in_lin(b, gu, M, D, ksplit, w8a16, i1, ks_c, gup);
        uint32_t oc = kd_op_lin(b, gup, wd[c], sd[c], M, D, ksplit, w8a16, act, f0, t1);
        acc = (c == 0) ? oc : op_bin2(b, ANEURALNETWORKS_ADD, acc, oc, M, D, act);
    }
    return acc;
}

static int kd_klein_pick_nq_qk(uint32_t TQ, uint32_t TK, uint32_t l1_kb) {
    const double l1_bytes = (double)(l1_kb > 0 ? l1_kb : 2048) * 1024.0 * 0.98;
    if ((double)TQ * (double)TK * 2.0 <= l1_bytes) return 1;
    for (int nq = 2; nq <= 32; nq++) {
        if ((TQ % (uint32_t)nq) == 0 && (double)(TQ / (uint32_t)nq) * (double)TK * 2.0 <= l1_bytes) return nq;
    }
    for (int nq = 4; nq <= 32; nq++) if ((TQ % (uint32_t)nq) == 0) return nq;
    return 1;
}

/* L1-tiled per-head Attention from pre-split per-head K/V [1, TK, DH] supporting up to H=32 heads.
 * Uses strictly uniform SPLIT/CONCAT ops (zero SLICE, zero asymmetric CONCAT) for MDLA 5.1..6.1 compatibility. */
static uint32_t kd_klein_attn_from_kv(
    MBuilder *b, uint32_t q, const uint32_t *kh, const uint32_t *vh, uint32_t mask_id,
    uint32_t H, uint32_t TQ, uint32_t TK, uint32_t DH, int nq,
    uint32_t act, uint32_t f0, uint32_t t1, uint32_t beta1, uint32_t ax_neg1,
    uint32_t perm_102, uint32_t sh_2d, uint32_t i0, uint32_t i1
) {
    uint32_t nh_c = mb_i32(b, (int32_t)H);
    uint32_t qh[32], oh[33];
    for (uint32_t h = 0; h < H; h++) qh[h] = mb_f16_3d(b, 1, TQ, DH);
    { uint32_t ii[3] = {q, i0, nh_c}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ii, H, qh); }

    uint32_t nq_c = (nq > 1) ? mb_i32(b, nq) : 0;
    for (uint32_t h = 0; h < H; h++) {
        if (nq <= 1) {
            uint32_t sc = op_bmm3(b, qh[h], kh[h], 1, TQ, TK, f0, t1);
            if (mask_id != 0xFFFFFFFFu) sc = op_bin3(b, ANEURALNETWORKS_ADD, sc, mask_id, 1, TQ, TK, act);
            uint32_t pr = mb_f16_3d(b, 1, TQ, TK);
            { uint32_t ii[3] = {sc, beta1, ax_neg1}, oo[1] = {pr}; mb_op(b, ANEURALNETWORKS_SOFTMAX, 3, ii, 1, oo); }
            oh[h] = op_bmm3(b, pr, vh[h], 1, TQ, DH, f0, f0);
        } else {
            uint32_t ql = TQ / (uint32_t)nq;
            uint32_t qp[32], op[33];
            for (int c = 0; c < nq; c++) qp[c] = mb_f16_3d(b, 1, ql, DH);
            { uint32_t ii[3] = {qh[h], i1, nq_c}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ii, (uint32_t)nq, qp); }
            for (int c = 0; c < nq; c++) {
                uint32_t sc = op_bmm3(b, qp[c], kh[h], 1, ql, TK, f0, t1);
                if (mask_id != 0xFFFFFFFFu) sc = op_bin3(b, ANEURALNETWORKS_ADD, sc, mask_id, 1, ql, TK, act);
                uint32_t pr = mb_f16_3d(b, 1, ql, TK);
                { uint32_t ii[3] = {sc, beta1, ax_neg1}, oo[1] = {pr}; mb_op(b, ANEURALNETWORKS_SOFTMAX, 3, ii, 1, oo); }
                op[c] = op_bmm3(b, pr, vh[h], 1, ql, DH, f0, f0);
            }
            op[nq] = i1;
            oh[h] = mb_f16_3d(b, 1, TQ, DH);
            { uint32_t oo[1] = {oh[h]}; mb_op(b, ANEURALNETWORKS_CONCATENATION, (uint32_t)nq + 1, op, 1, oo); }
        }
    }
    oh[H] = i0;
    uint32_t attn_h = mb_f16_3d(b, H, TQ, DH);
    { uint32_t oo[1] = {attn_h}; mb_op(b, ANEURALNETWORKS_CONCATENATION, H + 1, oh, 1, oo); }
    uint32_t attn_t = mb_f16_3d(b, TQ, H, DH);
    { uint32_t ii[2] = {attn_h, perm_102}, oo[1] = {attn_t}; mb_op(b, ANEURALNETWORKS_TRANSPOSE, 2, ii, 1, oo); }
    uint32_t attn_2d = mb_f16_2d(b, TQ, H * DH);
    { uint32_t ii[2] = {attn_t, sh_2d}, oo[1] = {attn_2d}; mb_op(b, ANEURALNETWORKS_RESHAPE, 2, ii, 1, oo); }
    return attn_2d;
}

static uint32_t kd_klein_attn(
    MBuilder *b, uint32_t q, uint32_t k, uint32_t v, uint32_t mask_id,
    uint32_t H, uint32_t L, uint32_t DH, int nq,
    uint32_t act, uint32_t f0, uint32_t t1, uint32_t beta1, uint32_t ax_neg1,
    uint32_t perm_102, uint32_t sh_2d, uint32_t i0, uint32_t i1
) {
    uint32_t nh_c = mb_i32(b, (int32_t)H);
    uint32_t kh[32], vh[32];
    for (uint32_t h = 0; h < H; h++) {
        kh[h] = mb_f16_3d(b, 1, L, DH);
        vh[h] = mb_f16_3d(b, 1, L, DH);
    }
    { uint32_t ii[3] = {k, i0, nh_c}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ii, H, kh); }
    { uint32_t ii[3] = {v, i0, nh_c}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ii, H, vh); }
    return kd_klein_attn_from_kv(b, q, kh, vh, mask_id, H, L, L, DH, nq, act, f0, t1, beta1, ax_neg1, perm_102, sh_2d, i0, i1);
}

/* Build Klein Single Block (parallel SA + SwiGLU, ksplit=1|2|4, optional w8a16) */
static int build_klein_single_model(NeuronAPI *api, uint32_t L, uint32_t D, uint32_t l1_kb, int ksplit, int w8a16,
                                    NeuronModel **out_mdl, int *out_n_ops, int32_t **out_op_codes) {
    const uint32_t DH = 128, H = D / DH, Wk = D / (uint32_t)ksplit;
    const int nq = kd_klein_pick_nq_qk(L, L, l1_kb);
    MBuilder b; mb_init(&b, api);
    uint32_t ins[96]; int ni = 0;
    uint32_t t_x    = mb_f16_2d(&b, L, D);      ins[ni++] = t_x;
    uint32_t t_cos  = mb_f16_3d(&b, 1, L, 64);  ins[ni++] = t_cos;
    uint32_t t_sin  = mb_f16_3d(&b, 1, L, 64);  ins[ni++] = t_sin;
    uint32_t t_mask = mb_f16_3d(&b, 1, 1, L);   ins[ni++] = t_mask;
    uint32_t t_sc   = mb_f16_2d(&b, 1, D);      ins[ni++] = t_sc;
    uint32_t t_sh   = mb_f16_2d(&b, 1, D);      ins[ni++] = t_sh;
    uint32_t t_gt   = mb_f16_2d(&b, 1, D);      ins[ni++] = t_gt;
    uint32_t t_qn   = mb_f16_3d(&b, 1, 1, DH);  ins[ni++] = t_qn;
    uint32_t t_kn   = mb_f16_3d(&b, 1, 1, DH);  ins[ni++] = t_kn;
    uint32_t tw_q[4] = {0}, tw_k[4] = {0}, tw_v[4] = {0}, tw_o[4] = {0};
    uint32_t tw_g[3][4] = {{0}}, tw_u[3][4] = {{0}}, tw_d[3][4] = {{0}};
    uint32_t ts_w[13] = {0};
    for (int p = 0; p < ksplit; p++) { tw_q[p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_q[p]; }
    for (int p = 0; p < ksplit; p++) { tw_k[p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_k[p]; }
    for (int p = 0; p < ksplit; p++) { tw_v[p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_v[p]; }
    for (int p = 0; p < ksplit; p++) { tw_o[p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_o[p]; }
    for (int c = 0; c < 3; c++) for (int p = 0; p < ksplit; p++) { tw_g[c][p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_g[c][p]; }
    for (int c = 0; c < 3; c++) for (int p = 0; p < ksplit; p++) { tw_u[c][p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_u[c][p]; }
    for (int c = 0; c < 3; c++) for (int p = 0; p < ksplit; p++) { tw_d[c][p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_d[c][p]; }
    if (w8a16) {
        for (int k = 0; k < 13; k++) { ts_w[k] = mb_f16_2d(&b, 1, D); ins[ni++] = ts_w[k]; }
    }
    uint32_t t_lns = mb_f16_2d(&b, 1, 1); ins[ni++] = t_lns;

    uint32_t act = mb_i32(&b, ANEURALNETWORKS_FUSED_NONE), f0 = mb_bool(&b, 0), t1 = mb_bool(&b, 1);
    uint32_t beta1 = mb_f16_scalar(&b, 1.0f), ax_neg1 = mb_i32(&b, -1);
    uint32_t i0 = mb_i32(&b, 0), i1 = mb_i32(&b, 1), i2 = mb_i32(&b, 2);
    uint32_t ks_c = (ksplit == 2) ? i2 : (ksplit > 1 ? mb_i32(&b, ksplit) : 0);
    int32_t ax1v[1] = {1}, p102v[3] = {1, 0, 2};
    int32_t slhd[3] = {(int32_t)L, (int32_t)H, (int32_t)DH}, sld[2] = {(int32_t)L, (int32_t)D};
    uint32_t ax1 = mb_i32_1d(&b, ax1v, 1), p102 = mb_i32_1d(&b, p102v, 3);
    uint32_t sh_lhd = mb_i32_1d(&b, slhd, 3), sh_ld = mb_i32_1d(&b, sld, 2);
    uint32_t c_sqrtd = mb_const_f16_s(&b, sqrtf((float)D), 2);
    uint32_t c_rmss  = mb_const_f16_s(&b, 0.0625f, 3);

    uint32_t h = build_ln_mod(&b, t_x, t_sh, t_sc, t_lns, L, D, act, ax1, i1, ax_neg1, c_sqrtd);
    uint32_t hp[4]; kd_prep_in_lin(&b, h, L, D, ksplit, w8a16, i1, ks_c, hp);
    uint32_t q2 = kd_op_lin(&b, hp, tw_q, ts_w[0], L, D, ksplit, w8a16, act, f0, t1);
    uint32_t k2 = kd_op_lin(&b, hp, tw_k, ts_w[1], L, D, ksplit, w8a16, act, f0, t1);
    uint32_t v2 = kd_op_lin(&b, hp, tw_v, ts_w[2], L, D, ksplit, w8a16, act, f0, t1);
    uint32_t qr = mb_f16_3d(&b, L, H, DH), kr = mb_f16_3d(&b, L, H, DH), vr = mb_f16_3d(&b, L, H, DH);
    { uint32_t ii[2] = {q2, sh_lhd}, oo[1] = {qr}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, ii, 1, oo); }
    { uint32_t ii[2] = {k2, sh_lhd}, oo[1] = {kr}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, ii, 1, oo); }
    { uint32_t ii[2] = {v2, sh_lhd}, oo[1] = {vr}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, ii, 1, oo); }
    uint32_t qh = mb_f16_3d(&b, H, L, DH), kh = mb_f16_3d(&b, H, L, DH), vh = mb_f16_3d(&b, H, L, DH);
    { uint32_t ii[2] = {qr, p102}, oo[1] = {qh}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, ii, 1, oo); }
    { uint32_t ii[2] = {kr, p102}, oo[1] = {kh}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, ii, 1, oo); }
    { uint32_t ii[2] = {vr, p102}, oo[1] = {vh}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, ii, 1, oo); }
    qh = build_rope3(&b, build_rms3(&b, qh, t_qn, H, L, DH, act, ax_neg1, c_rmss), t_cos, t_sin, H, L, act, i2);
    kh = build_rope3(&b, build_rms3(&b, kh, t_kn, H, L, DH, act, ax_neg1, c_rmss), t_cos, t_sin, H, L, act, i2);
    uint32_t ao = kd_klein_attn(&b, qh, kh, vh, t_mask, H, L, DH, nq, act, f0, t1, beta1, ax_neg1, p102, sh_ld, i0, i1);
    uint32_t aop[4]; kd_prep_in_lin(&b, ao, L, D, ksplit, w8a16, i1, ks_c, aop);
    uint32_t ap = kd_op_lin(&b, aop, tw_o, ts_w[3], L, D, ksplit, w8a16, act, f0, t1);
    uint32_t mp = kd_build_swiglu3(&b, hp, tw_g, tw_u, tw_d, &ts_w[4], &ts_w[7], &ts_w[10], L, D, ksplit, w8a16, act, f0, t1, i1, ks_c);
    uint32_t sum = op_bin2(&b, ANEURALNETWORKS_ADD, ap, mp, L, D, act);
    uint32_t xo = op_bin2(&b, ANEURALNETWORKS_ADD, t_x, op_bin2(&b, ANEURALNETWORKS_MUL, sum, t_gt, L, D, act), L, D, act);

    uint32_t mo[1] = {xo};
    api->Model_identifyInputsAndOutputs(b.mdl, (uint32_t)ni, ins, 1, mo);
    int r = b.err ? b.err : api->Model_finish(b.mdl);
    if (r) { api->Model_free(b.mdl); mb_free_meta(&b); return r; }
    *out_mdl = b.mdl;
    if (out_n_ops) *out_n_ops = b.n_ops;
    if (out_op_codes) { *out_op_codes = b.op_codes; b.op_codes = NULL; }
    mb_free_meta(&b);
    return 0;
}

/* Build Klein Double Block Stage 1 (single stream QKV + RMSNorm + RoPE; zero SLICE, zero asymmetric CONCAT) */
static int build_klein_d1_model(NeuronAPI *api, uint32_t M, uint32_t D, int ksplit, int w8a16,
                                NeuronModel **out_mdl, int *out_n_ops, int32_t **out_op_codes) {
    const uint32_t DH = 128, H = D / DH, Wk = D / (uint32_t)ksplit;
    MBuilder b; mb_init(&b, api);
    uint32_t ins[32]; int ni = 0;
    uint32_t t_x   = mb_f16_2d(&b, M, D);      ins[ni++] = t_x;
    uint32_t t_cos = mb_f16_3d(&b, 1, M, 64);  ins[ni++] = t_cos;
    uint32_t t_sin = mb_f16_3d(&b, 1, M, 64);  ins[ni++] = t_sin;
    uint32_t t_sc  = mb_f16_2d(&b, 1, D);      ins[ni++] = t_sc;
    uint32_t t_sh  = mb_f16_2d(&b, 1, D);      ins[ni++] = t_sh;
    uint32_t t_qn  = mb_f16_3d(&b, 1, 1, DH);  ins[ni++] = t_qn;
    uint32_t t_kn  = mb_f16_3d(&b, 1, 1, DH);  ins[ni++] = t_kn;
    uint32_t tw_q[4] = {0}, tw_k[4] = {0}, tw_v[4] = {0}, ts_w[3] = {0};
    for (int p = 0; p < ksplit; p++) { tw_q[p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_q[p]; }
    for (int p = 0; p < ksplit; p++) { tw_k[p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_k[p]; }
    for (int p = 0; p < ksplit; p++) { tw_v[p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_v[p]; }
    if (w8a16) {
        for (int k = 0; k < 3; k++) { ts_w[k] = mb_f16_2d(&b, 1, D); ins[ni++] = ts_w[k]; }
    }
    uint32_t t_lns = mb_f16_2d(&b, 1, 1); ins[ni++] = t_lns;

    uint32_t act = mb_i32(&b, ANEURALNETWORKS_FUSED_NONE), f0 = mb_bool(&b, 0), t1 = mb_bool(&b, 1);
    uint32_t ax_neg1 = mb_i32(&b, -1);
    uint32_t i1 = mb_i32(&b, 1), i2 = mb_i32(&b, 2);
    uint32_t ks_c = (ksplit == 2) ? i2 : (ksplit > 1 ? mb_i32(&b, ksplit) : 0);
    int32_t ax1v[1] = {1}, p102v[3] = {1, 0, 2}, smhd[3] = {(int32_t)M, (int32_t)H, (int32_t)DH};
    uint32_t ax1 = mb_i32_1d(&b, ax1v, 1), p102 = mb_i32_1d(&b, p102v, 3), sh_mhd = mb_i32_1d(&b, smhd, 3);
    uint32_t c_sqrtd = mb_const_f16_s(&b, sqrtf((float)D), 2);
    uint32_t c_rmss  = mb_const_f16_s(&b, 0.0625f, 3);

    uint32_t h = build_ln_mod(&b, t_x, t_sh, t_sc, t_lns, M, D, act, ax1, i1, ax_neg1, c_sqrtd);
    uint32_t hp[4]; kd_prep_in_lin(&b, h, M, D, ksplit, w8a16, i1, ks_c, hp);
    uint32_t q2 = kd_op_lin(&b, hp, tw_q, ts_w[0], M, D, ksplit, w8a16, act, f0, t1);
    uint32_t k2 = kd_op_lin(&b, hp, tw_k, ts_w[1], M, D, ksplit, w8a16, act, f0, t1);
    uint32_t v2 = kd_op_lin(&b, hp, tw_v, ts_w[2], M, D, ksplit, w8a16, act, f0, t1);
    uint32_t qr = mb_f16_3d(&b, M, H, DH), kr = mb_f16_3d(&b, M, H, DH), vr = mb_f16_3d(&b, M, H, DH);
    { uint32_t ii[2] = {q2, sh_mhd}, oo[1] = {qr}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, ii, 1, oo); }
    { uint32_t ii[2] = {k2, sh_mhd}, oo[1] = {kr}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, ii, 1, oo); }
    { uint32_t ii[2] = {v2, sh_mhd}, oo[1] = {vr}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, ii, 1, oo); }
    uint32_t qh = mb_f16_3d(&b, H, M, DH), kh = mb_f16_3d(&b, H, M, DH), vh = mb_f16_3d(&b, H, M, DH);
    { uint32_t ii[2] = {qr, p102}, oo[1] = {qh}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, ii, 1, oo); }
    { uint32_t ii[2] = {kr, p102}, oo[1] = {kh}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, ii, 1, oo); }
    { uint32_t ii[2] = {vr, p102}, oo[1] = {vh}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, ii, 1, oo); }
    qh = build_rope3(&b, build_rms3(&b, qh, t_qn, H, M, DH, act, ax_neg1, c_rmss), t_cos, t_sin, H, M, act, i2);
    kh = build_rope3(&b, build_rms3(&b, kh, t_kn, H, M, DH, act, ax_neg1, c_rmss), t_cos, t_sin, H, M, act, i2);

    uint32_t mo[3] = {qh, kh, vh};
    api->Model_identifyInputsAndOutputs(b.mdl, (uint32_t)ni, ins, 3, mo);
    int r = b.err ? b.err : api->Model_finish(b.mdl);
    if (r) { api->Model_free(b.mdl); mb_free_meta(&b); return r; }
    *out_mdl = b.mdl;
    if (out_n_ops) *out_n_ops = b.n_ops;
    if (out_op_codes) { *out_op_codes = b.op_codes; b.op_codes = NULL; }
    mb_free_meta(&b);
    return 0;
}

/* Build Klein Double Block Stage 2 (separate txt/img Joint-Attn + O-proj + SwiGLU; zero SLICE, zero asymmetric CONCAT) */
static int build_klein_d2_model(NeuronAPI *api, uint32_t MT, uint32_t MI, uint32_t D, uint32_t l1_kb, int ksplit, int w8a16,
                                NeuronModel **out_mdl, int *out_n_ops, int32_t **out_op_codes) {
    const uint32_t DH = 128, H = D / DH, L = MT + MI, Wk = D / (uint32_t)ksplit;
    const int nq_t = kd_klein_pick_nq_qk(MT, L, l1_kb);
    const int nq_i = kd_klein_pick_nq_qk(MI, L, l1_kb);
    MBuilder b; mb_init(&b, api);
    uint32_t ins[128]; int ni = 0;
    uint32_t t_xt   = mb_f16_2d(&b, MT, D);      ins[ni++] = t_xt;
    uint32_t t_xi   = mb_f16_2d(&b, MI, D);      ins[ni++] = t_xi;
    uint32_t t_qt   = mb_f16_3d(&b, H, MT, DH);  ins[ni++] = t_qt;
    uint32_t t_qi   = mb_f16_3d(&b, H, MI, DH);  ins[ni++] = t_qi;
    uint32_t t_kj   = mb_f16_3d(&b, H, L, DH);   ins[ni++] = t_kj;
    uint32_t t_vj   = mb_f16_3d(&b, H, L, DH);   ins[ni++] = t_vj;
    uint32_t t_mask = mb_f16_3d(&b, 1, 1, L);    ins[ni++] = t_mask;
    uint32_t t_gt0[2], t_sc1[2], t_sh1[2], t_gt1[2];
    for (int s = 0; s < 2; s++) {
        t_gt0[s] = mb_f16_2d(&b, 1, D); ins[ni++] = t_gt0[s];
        t_sc1[s] = mb_f16_2d(&b, 1, D); ins[ni++] = t_sc1[s];
        t_sh1[s] = mb_f16_2d(&b, 1, D); ins[ni++] = t_sh1[s];
        t_gt1[s] = mb_f16_2d(&b, 1, D); ins[ni++] = t_gt1[s];
    }
    uint32_t tw_o[2][4] = {{0}}, tw_g[2][3][4] = {{{0}}}, tw_u[2][3][4] = {{{0}}}, tw_d[2][3][4] = {{{0}}};
    uint32_t ts_w[2][13] = {{0}};
    for (int s = 0; s < 2; s++) {
        for (int p = 0; p < ksplit; p++) { tw_o[s][p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_o[s][p]; }
        for (int c = 0; c < 3; c++) for (int p = 0; p < ksplit; p++) { tw_g[s][c][p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_g[s][c][p]; }
        for (int c = 0; c < 3; c++) for (int p = 0; p < ksplit; p++) { tw_u[s][c][p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_u[s][c][p]; }
        for (int c = 0; c < 3; c++) for (int p = 0; p < ksplit; p++) { tw_d[s][c][p] = w8a16 ? mb_q8_2d(&b, D, Wk, 1.0f / 127.0f) : mb_f16_2d(&b, D, Wk); ins[ni++] = tw_d[s][c][p]; }
    }
    if (w8a16) {
        for (int s = 0; s < 2; s++) for (int k = 3; k < 13; k++) { ts_w[s][k] = mb_f16_2d(&b, 1, D); ins[ni++] = ts_w[s][k]; }
    }
    uint32_t t_lns = mb_f16_2d(&b, 1, 1); ins[ni++] = t_lns;

    uint32_t act = mb_i32(&b, ANEURALNETWORKS_FUSED_NONE), f0 = mb_bool(&b, 0), t1 = mb_bool(&b, 1);
    uint32_t beta1 = mb_f16_scalar(&b, 1.0f), ax_neg1 = mb_i32(&b, -1);
    uint32_t i0 = mb_i32(&b, 0), i1 = mb_i32(&b, 1), i2 = mb_i32(&b, 2), nh_c = mb_i32(&b, (int32_t)H);
    uint32_t ks_c = (ksplit == 2) ? i2 : (ksplit > 1 ? mb_i32(&b, ksplit) : 0);
    int32_t ax1v[1] = {1}, p102v[3] = {1, 0, 2};
    int32_t smtd[2] = {(int32_t)MT, (int32_t)D}, smid[2] = {(int32_t)MI, (int32_t)D};
    uint32_t ax1 = mb_i32_1d(&b, ax1v, 1), p102 = mb_i32_1d(&b, p102v, 3);
    uint32_t sh_mtd = mb_i32_1d(&b, smtd, 2), sh_mid = mb_i32_1d(&b, smid, 2);
    uint32_t c_sqrtd = mb_const_f16_s(&b, sqrtf((float)D), 2);

    uint32_t kh[32], vh[32];
    for (uint32_t h = 0; h < H; h++) {
        kh[h] = mb_f16_3d(&b, 1, L, DH);
        vh[h] = mb_f16_3d(&b, 1, L, DH);
    }
    { uint32_t ii[3] = {t_kj, i0, nh_c}; mb_op(&b, ANEURALNETWORKS_SPLIT, 3, ii, H, kh); }
    { uint32_t ii[3] = {t_vj, i0, nh_c}; mb_op(&b, ANEURALNETWORKS_SPLIT, 3, ii, H, vh); }

    uint32_t aos[2];
    aos[0] = kd_klein_attn_from_kv(&b, t_qt, kh, vh, t_mask, H, MT, L, DH, nq_t, act, f0, t1, beta1, ax_neg1, p102, sh_mtd, i0, i1);
    aos[1] = kd_klein_attn_from_kv(&b, t_qi, kh, vh, t_mask, H, MI, L, DH, nq_i, act, f0, t1, beta1, ax_neg1, p102, sh_mid, i0, i1);

    uint32_t xin[2] = {t_xt, t_xi}, Ms[2] = {MT, MI}, xout[2];
    for (int s = 0; s < 2; s++) {
        uint32_t aop[4]; kd_prep_in_lin(&b, aos[s], Ms[s], D, ksplit, w8a16, i1, ks_c, aop);
        uint32_t ap = kd_op_lin(&b, aop, tw_o[s], ts_w[s][3], Ms[s], D, ksplit, w8a16, act, f0, t1);
        uint32_t x1 = op_bin2(&b, ANEURALNETWORKS_ADD, xin[s], op_bin2(&b, ANEURALNETWORKS_MUL, ap, t_gt0[s], Ms[s], D, act), Ms[s], D, act);
        uint32_t h1 = build_ln_mod(&b, x1, t_sh1[s], t_sc1[s], t_lns, Ms[s], D, act, ax1, i1, ax_neg1, c_sqrtd);
        uint32_t h1p[4]; kd_prep_in_lin(&b, h1, Ms[s], D, ksplit, w8a16, i1, ks_c, h1p);
        uint32_t mp = kd_build_swiglu3(&b, h1p, tw_g[s], tw_u[s], tw_d[s], &ts_w[s][4], &ts_w[s][7], &ts_w[s][10], Ms[s], D, ksplit, w8a16, act, f0, t1, i1, ks_c);
        xout[s] = op_bin2(&b, ANEURALNETWORKS_ADD, x1, op_bin2(&b, ANEURALNETWORKS_MUL, mp, t_gt1[s], Ms[s], D, act), Ms[s], D, act);
    }

    uint32_t mo[2] = {xout[0], xout[1]};
    api->Model_identifyInputsAndOutputs(b.mdl, (uint32_t)ni, ins, 2, mo);
    int r = b.err ? b.err : api->Model_finish(b.mdl);
    if (r) { api->Model_free(b.mdl); mb_free_meta(&b); return r; }
    *out_mdl = b.mdl;
    if (out_n_ops) *out_n_ops = b.n_ops;
    if (out_op_codes) { *out_op_codes = b.op_codes; b.op_codes = NULL; }
    mb_free_meta(&b);
    return 0;
}

typedef struct KdKleinLora KdKleinLora;
static void kd_klein_lora_free(KdKleinLora *l);
static int  kd_klein_lora_has_stream(const KdKleinLora *l, int sid);
static void kd_klein_lora_apply_mat(const KdKleinLora *l, int sid, int mat_idx,
                                    uint16_t *W, int N, int k_off, int k_len);
static void kd_klein_lora_log_step(const KdKleinLora *l, double dbl_ms, double sng_ms, int streams, int prefetch);

typedef struct {
    NeuronAPI api;
    CreateFromAHWB_t createAHWB;
    NeuronModel *mdl_d1t, *mdl_d1i, *mdl_d2, *mdl_s;
    NeuronCompilation *cmp_d1t, *cmp_d1i, *cmp_d2, *cmp_s;

    char dir[512];
    char wdir[512];
    int nb, nd, D, fmt, ksplit, use_w8a16, opt_level, diag, sanity, single_prefetch, step_count;
    int cur_MT, cur_MI, cur_L, alloc_MT, alloc_MI;
    uint32_t l1_kb;
    _Atomic int done;

    /* Pre-scaled Q/K RMS norms: [nb][4][128] fp16 (double uses 0..3, single uses 0..1) */
    uint16_t *norms_h;

    /* Dual-use 2x13 AHWB weight pool (490 MB fp16 or 245 MB w8a16): slot0=txt, slot1=img for double; ping-pong for single */
    AhwbMem wmem[2][13];
    uint16_t *wsc[2][13]; /* per-row fp16 absmax scales when use_w8a16 == 1 */
    int loaded_blk[2];
    uint8_t *raw_mat;   /* max 1 matrix [3*D, D] in fmt (~56.6 MB max) */
    uint16_t *unp_tmp;  /* max 1 matrix [3*D, D] fp16 (56.6 MB) */
    int8_t *q8_tmp;     /* 1 matrix [D, D] int8 scratch for W8A16 K-split=2 packing */

    /* Exact-sized activation & aux AHWBs (all bound at offset=0 with exact size == buffer bytes) */
    AhwbMem xt_mem[2], xi_mem[2], cost_mem, cosi_mem, sint_mem, sini_mem;
    AhwbMem qt_mem, kt_mem, vt_mem, qi_mem, ki_mem, vi_mem, kj_mem, vj_mem;
    AhwbMem xmem[2], cos_mem, sin_mem, mask_mem;
    uint64_t rope_hash;

    /* On-the-fly LoRA state (NULL when inactive -> byte-exact original path) */
    KdKleinLora *lora;
    double step_lora_dbl_ms, step_lora_sng_ms;
    int step_lora_streams;
} KdKlein;

static void kd_pack_kn_f16(const uint16_t *src, uint16_t *dst, int D, int ksplit) {
    const int Wk = D / ksplit;
    for (int p = 0; p < ksplit; p++) {
        uint16_t *dp = dst + (size_t)p * (size_t)D * (size_t)Wk;
        for (int r = 0; r < D; r++) {
            memcpy(dp + (size_t)r * Wk, src + (size_t)r * D + (size_t)p * Wk, (size_t)Wk * 2);
        }
    }
}

static void kd_pack_kn_i8(const int8_t *src, int8_t *dst, int D, int ksplit) {
    const int Wk = D / ksplit;
    for (int p = 0; p < ksplit; p++) {
        int8_t *dp = dst + (size_t)p * (size_t)D * (size_t)Wk;
        for (int r = 0; r < D; r++) {
            memcpy(dp + (size_t)r * Wk, src + (size_t)r * D + (size_t)p * Wk, (size_t)Wk);
        }
    }
}

static void kd_klein_store_mat(KdKlein *e, const uint16_t *src_f16, void *dst_w, uint16_t *dst_sc) {
    const int D = e->D;
    if (e->use_w8a16) {
        if (e->ksplit > 1) {
            kd_quant_mat_f16_to_q8(src_f16, e->q8_tmp, dst_sc, D, D);
            kd_pack_kn_i8(e->q8_tmp, (int8_t *)dst_w, D, e->ksplit);
        } else {
            kd_quant_mat_f16_to_q8(src_f16, (int8_t *)dst_w, dst_sc, D, D);
        }
    } else if (e->ksplit > 1) {
        kd_pack_kn_f16(src_f16, (uint16_t *)dst_w, D, e->ksplit);
    } else {
        memcpy(dst_w, src_f16, (size_t)D * D * 2);
    }
}

/* Read one Klein stream (9 stored matrices -> 13 AHWB buffers in `slot`) from open FILE* */
static int kd_klein_read_stream(KdKlein *e, FILE *f, int slot, int sid, int is_dbl) {
    const int D = e->D, fmt = e->fmt;
    void *dst[13] = {0};
    for (int i = 0; i < 13; i++) {
        if (AHardwareBuffer_lock(e->wmem[slot][i].buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &dst[i]) != 0 || !dst[i]) {
            for (int j = 0; j < i; j++) AHardwareBuffer_unlock(e->wmem[slot][j].buf, NULL);
            return -2;
        }
    }
    int err = 0;
    const size_t b_dd = kd_wbytes((size_t)D * D, fmt);
    const size_t b_3dd = kd_wbytes((size_t)3 * D * D, fmt);
    const KdKleinLora *lora = kd_klein_lora_has_stream(e->lora, sid) ? e->lora : NULL;
    double lora_ms = 0.0;
    #define KD_KL_LORA(mat_idx, wptr, nrows, koff, klen) do { \
        if (lora) { \
            double tl0_ = now_ms(); \
            kd_klein_lora_apply_mat(lora, sid, (mat_idx), (wptr), (nrows), (koff), (klen)); \
            lora_ms += now_ms() - tl0_; \
        } \
    } while (0)

    /* 0..3: wq, wk, wv, wo [D, D] */
    for (int m = 0; m < 4 && !err; m++) {
        if (fread(e->raw_mat, 1, b_dd, f) != b_dd) { err = -1; break; }
        kd_unpack_mat_f16_mt(e->raw_mat, e->unp_tmp, D, D, fmt);
        KD_KL_LORA(m, e->unp_tmp, D, 0, D);
        kd_klein_store_mat(e, e->unp_tmp, dst[m], e->wsc[slot][m]);
    }
    /* 4: w_gate [3*D, D] -> dst[4..6] */
    if (!err) {
        if (fread(e->raw_mat, 1, b_3dd, f) != b_3dd) err = -1;
        else {
            kd_unpack_mat_f16_mt(e->raw_mat, e->unp_tmp, 3 * D, D, fmt);
            KD_KL_LORA(4, e->unp_tmp, 3 * D, 0, D);
            for (int c = 0; c < 3; c++) kd_klein_store_mat(e, e->unp_tmp + (size_t)c * D * D, dst[4 + c], e->wsc[slot][4 + c]);
        }
    }
    /* 5: w_up [3*D, D] -> dst[7..9] */
    if (!err) {
        if (fread(e->raw_mat, 1, b_3dd, f) != b_3dd) err = -1;
        else {
            kd_unpack_mat_f16_mt(e->raw_mat, e->unp_tmp, 3 * D, D, fmt);
            KD_KL_LORA(5, e->unp_tmp, 3 * D, 0, D);
            for (int c = 0; c < 3; c++) kd_klein_store_mat(e, e->unp_tmp + (size_t)c * D * D, dst[7 + c], e->wsc[slot][7 + c]);
        }
    }
    /* 6..8: w_down0..2 [D, D] -> dst[10..12] (K-split 3 chunks of [D, 3*D]) */
    for (int c = 0; c < 3 && !err; c++) {
        if (fread(e->raw_mat, 1, b_dd, f) != b_dd) { err = -1; break; }
        kd_unpack_mat_f16_mt(e->raw_mat, e->unp_tmp, D, D, fmt);
        KD_KL_LORA(6, e->unp_tmp, D, c * D, D);
        kd_klein_store_mat(e, e->unp_tmp, dst[10 + c], e->wsc[slot][10 + c]);
    }
    #undef KD_KL_LORA
    if (!err && lora) {
        if (is_dbl) e->step_lora_dbl_ms += lora_ms;
        else        e->step_lora_sng_ms += lora_ms;
        e->step_lora_streams++;
    }
    for (int i = 0; i < 13; i++) AHardwareBuffer_unlock(e->wmem[slot][i].buf, NULL);
    return err;
}

static int kd_klein_load_double(KdKlein *e, int blk) {
    char path[640];
    snprintf(path, sizeof(path), "%s/weights_b%d.f16", e->wdir[0] ? e->wdir : e->dir, blk);
    FILE *f = fopen(path, "rb");
    if (!f) { LOGE("klein open failed: %s", path); return -1; }
    int err = kd_klein_read_stream(e, f, 0, blk * 2 + 0, 1);
    if (!err) err = kd_klein_read_stream(e, f, 1, blk * 2 + 1, 1);
    fclose(f);
    e->loaded_blk[0] = err ? -1 : -100 - blk;
    e->loaded_blk[1] = err ? -1 : -200 - blk;
    return err;
}

static int kd_klein_load_single(KdKlein *e, int blk, int slot) {
    if (e->loaded_blk[slot] == blk) return 0;
    char path[640];
    snprintf(path, sizeof(path), "%s/weights_b%d.f16", e->wdir[0] ? e->wdir : e->dir, blk);
    FILE *f = fopen(path, "rb");
    if (!f) { LOGE("klein open failed: %s", path); return -1; }
    int err = kd_klein_read_stream(e, f, slot, 2 * e->nd + (blk - e->nd), 0);
    fclose(f);
    e->loaded_blk[slot] = err ? -1 : blk;
    return err;
}

typedef struct { KdKlein *e; int blk, slot, err; } KdKleinPfArg;
static void *kd_klein_pf_fn(void *a_) {
    KdKleinPfArg *a = (KdKleinPfArg *)a_;
    a->err = kd_klein_load_single(a->e, a->blk, a->slot);
    return NULL;
}

enum { KD_KLEIN_G_D1T = 0, KD_KLEIN_G_D1I = 1, KD_KLEIN_G_D2 = 2, KD_KLEIN_G_S = 3 };

static void kd_klein_free_act(KdKlein *e) {
    for (int s = 0; s < 2; s++) {
        ahwb_free(&e->api, &e->xt_mem[s]);
        ahwb_free(&e->api, &e->xi_mem[s]);
        ahwb_free(&e->api, &e->xmem[s]);
    }
    ahwb_free(&e->api, &e->cost_mem); ahwb_free(&e->api, &e->cosi_mem);
    ahwb_free(&e->api, &e->sint_mem); ahwb_free(&e->api, &e->sini_mem);
    ahwb_free(&e->api, &e->qt_mem);   ahwb_free(&e->api, &e->kt_mem);   ahwb_free(&e->api, &e->vt_mem);
    ahwb_free(&e->api, &e->qi_mem);   ahwb_free(&e->api, &e->ki_mem);   ahwb_free(&e->api, &e->vi_mem);
    ahwb_free(&e->api, &e->kj_mem);   ahwb_free(&e->api, &e->vj_mem);
    ahwb_free(&e->api, &e->cos_mem);  ahwb_free(&e->api, &e->sin_mem);  ahwb_free(&e->api, &e->mask_mem);
    e->alloc_MT = 0; e->alloc_MI = 0; e->rope_hash = 0;
}

static int kd_klein_compile_or_restore(
    KdKlein *e, const char *cpath, int gkind, int MT, int MI,
    NeuronModel **out_mdl, NeuronCompilation **out_cmp
) {
    static const char *const gnames[4] = { "d1t", "d1i", "d2", "single" };
    const char *gn = gnames[gkind & 3];
    double t0 = now_ms();
    struct stat st;
    if (e->api.Model_restoreFromCompiledNetwork && stat(cpath, &st) == 0) {
        if (st.st_size <= 1024) {
            LOGI("klein %s removing tiny corrupt cache %s (%lld B)", gn, cpath, (long long)st.st_size);
            unlink(cpath);
        } else {
            void *cbuf = malloc((size_t)st.st_size);
            if (cbuf) {
                int rd_ok = (read_exact(cpath, cbuf, (size_t)st.st_size) == 0);
                int rr = rd_ok ? e->api.Model_restoreFromCompiledNetwork(out_mdl, out_cmp, cbuf, (size_t)st.st_size) : -1;
                if (rr == 0 && *out_mdl && *out_cmp) {
                    free(cbuf);
                    LOGI("klein %s restore %.1f ms (%.1f KB)", gn, now_ms() - t0, st.st_size / 1024.0);
                    return 0;
                }
                if (*out_cmp) { e->api.Compilation_free(*out_cmp); *out_cmp = NULL; }
                if (*out_mdl) { e->api.Model_free(*out_mdl); *out_mdl = NULL; }
                LOGI("klein %s cache restore failed (rd=%d rr=%d) -> unlinking %s", gn, rd_ok, rr, cpath);
                unlink(cpath);
                free(cbuf);
            }
        }
    }
    t0 = now_ms();
    int r = 0, n_ops = 0;
    int32_t *op_codes = NULL;
    if (gkind == KD_KLEIN_G_D1T)
        r = build_klein_d1_model(&e->api, (uint32_t)MT, (uint32_t)e->D, e->ksplit, e->use_w8a16, out_mdl, &n_ops, &op_codes);
    else if (gkind == KD_KLEIN_G_D1I)
        r = build_klein_d1_model(&e->api, (uint32_t)MI, (uint32_t)e->D, e->ksplit, e->use_w8a16, out_mdl, &n_ops, &op_codes);
    else if (gkind == KD_KLEIN_G_D2)
        r = build_klein_d2_model(&e->api, (uint32_t)MT, (uint32_t)MI, (uint32_t)e->D, e->l1_kb, e->ksplit, e->use_w8a16, out_mdl, &n_ops, &op_codes);
    else
        r = build_klein_single_model(&e->api, (uint32_t)(MT + MI), (uint32_t)e->D, e->l1_kb, e->ksplit, e->use_w8a16, out_mdl, &n_ops, &op_codes);
    if (!r) r = kd_check_model_supported(&e->api, *out_mdl, op_codes, n_ops, gn);
    free(op_codes);
    const NeuronDevice *d = e->api.mdla;
    if (!r) r = e->api.Compilation_createForDevices(*out_mdl, &d, 1, out_cmp);
    if (!r) e->api.Compilation_setPreference(*out_cmp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
    if (!r && e->api.Compilation_setPriority) e->api.Compilation_setPriority(*out_cmp, ANEURALNETWORKS_PRIORITY_HIGH);
    if (!r && e->api.Compilation_setL1MemorySizeKb) e->api.Compilation_setL1MemorySizeKb(*out_cmp, e->l1_kb);
    if (!r && e->api.Compilation_setOptimizationString && e->opt_level > 0) {
        char ostr[16]; snprintf(ostr, sizeof(ostr), "--opt %d", e->opt_level);
        e->api.Compilation_setOptimizationString(*out_cmp, ostr);
    }
    if (!r) r = e->api.Compilation_finish(*out_cmp);
    if (r) {
        LOGE("klein %s compile failed MT=%d MI=%d opt=%d rc=%d (%.0f ms)", gn, MT, MI, e->opt_level, r, now_ms() - t0);
        if (*out_cmp) { e->api.Compilation_free(*out_cmp); *out_cmp = NULL; }
        if (*out_mdl) { e->api.Model_free(*out_mdl); *out_mdl = NULL; }
        return r;
    }
    size_t csz = 0;
    if (e->api.Compilation_getCompiledNetworkSize && e->api.Compilation_storeCompiledNetwork &&
        e->api.Compilation_getCompiledNetworkSize(*out_cmp, &csz) == 0 && csz > 0) {
        void *cbuf = malloc(csz);
        if (cbuf && e->api.Compilation_storeCompiledNetwork(*out_cmp, cbuf, csz) == 0) {
            int wr = kd_write_file_atomic(cpath, cbuf, csz);
            if (wr != 0) LOGI("klein %s cache write failed rc=%d (%s)", gn, wr, cpath);
        }
        free(cbuf);
    }
    LOGI("klein %s compile MT=%d MI=%d opt=%d in %.2fs (cache %.1f KB)", gn, MT, MI, e->opt_level, (now_ms() - t0) / 1e3, csz / 1024.0);
    return 0;
}

static int kd_klein_ensure_graphs(KdKlein *e, int MT, int MI) {
    const int L = MT + MI;
    if (e->cmp_d1t && e->cmp_d1i && e->cmp_d2 && e->cmp_s &&
        e->cur_MT == MT && e->cur_MI == MI && e->alloc_MT == MT && e->alloc_MI == MI) return 0;

    if (e->cmp_d1t && e->cur_MT != MT) {
        e->api.Compilation_free(e->cmp_d1t); e->cmp_d1t = NULL;
        e->api.Model_free(e->mdl_d1t); e->mdl_d1t = NULL;
    }
    if (e->cmp_d1i && e->cur_MI != MI) {
        e->api.Compilation_free(e->cmp_d1i); e->cmp_d1i = NULL;
        e->api.Model_free(e->mdl_d1i); e->mdl_d1i = NULL;
    }
    if (e->cmp_d2 && (e->cur_MT != MT || e->cur_MI != MI)) {
        e->api.Compilation_free(e->cmp_d2); e->cmp_d2 = NULL;
        e->api.Model_free(e->mdl_d2); e->mdl_d2 = NULL;
    }
    if (e->cmp_s && e->cur_L != L) {
        e->api.Compilation_free(e->cmp_s); e->cmp_s = NULL;
        e->api.Model_free(e->mdl_s); e->mdl_s = NULL;
    }

    const char *pstr = e->use_w8a16 ? "w8a16" : "fp16";
    char cp[640];
    int r = 0;
    if (!e->cmp_d1t) {
        snprintf(cp, sizeof(cp), "%s/kd_klein_d1_%s_l1%u_k%d_o%d_%s_m%d_d%d_v3.bin",
                 e->dir, e->api.mdla_tag, e->l1_kb, e->ksplit, e->opt_level, pstr, MT, e->D);
        r = kd_klein_compile_or_restore(e, cp, KD_KLEIN_G_D1T, MT, MI, &e->mdl_d1t, &e->cmp_d1t);
        if (r) return r;
    }
    if (!e->cmp_d1i) {
        snprintf(cp, sizeof(cp), "%s/kd_klein_d1_%s_l1%u_k%d_o%d_%s_m%d_d%d_v3.bin",
                 e->dir, e->api.mdla_tag, e->l1_kb, e->ksplit, e->opt_level, pstr, MI, e->D);
        r = kd_klein_compile_or_restore(e, cp, KD_KLEIN_G_D1I, MT, MI, &e->mdl_d1i, &e->cmp_d1i);
        if (r) return r;
    }
    if (!e->cmp_d2) {
        snprintf(cp, sizeof(cp), "%s/kd_klein_d2_%s_l1%u_k%d_o%d_%s_t%d_i%d_d%d_v3.bin",
                 e->dir, e->api.mdla_tag, e->l1_kb, e->ksplit, e->opt_level, pstr, MT, MI, e->D);
        r = kd_klein_compile_or_restore(e, cp, KD_KLEIN_G_D2, MT, MI, &e->mdl_d2, &e->cmp_d2);
        if (r) return r;
    }
    if (!e->cmp_s) {
        snprintf(cp, sizeof(cp), "%s/kd_klein_s_%s_l1%u_k%d_o%d_%s_l%d_d%d_v3.bin",
                 e->dir, e->api.mdla_tag, e->l1_kb, e->ksplit, e->opt_level, pstr, L, e->D);
        r = kd_klein_compile_or_restore(e, cp, KD_KLEIN_G_S, MT, MI, &e->mdl_s, &e->cmp_s);
        if (r) return r;
    }

    if (e->alloc_MT != MT || e->alloc_MI != MI) {
        kd_klein_free_act(e);
        const size_t D = (size_t)e->D;
        if (ahwb_alloc(&e->api, e->createAHWB, &e->xt_mem[0], (size_t)MT * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->xt_mem[1], (size_t)MT * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->xi_mem[0], (size_t)MI * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->xi_mem[1], (size_t)MI * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->cost_mem,  (size_t)MT * 64 * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->sint_mem,  (size_t)MT * 64 * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->cosi_mem,  (size_t)MI * 64 * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->sini_mem,  (size_t)MI * 64 * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->qt_mem,    (size_t)MT * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->kt_mem,    (size_t)MT * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->vt_mem,    (size_t)MT * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->qi_mem,    (size_t)MI * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->ki_mem,    (size_t)MI * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->vi_mem,    (size_t)MI * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->kj_mem,    (size_t)L  * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->vj_mem,    (size_t)L  * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->xmem[0],   (size_t)L  * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->xmem[1],   (size_t)L  * D * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->cos_mem,   (size_t)L  * 64 * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->sin_mem,   (size_t)L  * 64 * 2) != 0 ||
            ahwb_alloc(&e->api, e->createAHWB, &e->mask_mem,  (size_t)L  * 2) != 0) {
            kd_klein_free_act(e);
            return -3;
        }
        e->alloc_MT = MT; e->alloc_MI = MI; e->rope_hash = 0;
    }
    e->cur_MT = MT; e->cur_MI = MI; e->cur_L = L;
    return 0;
}

static void kd_klein_free(KdKlein *e) {
    if (!e) return;
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 13; i++) { ahwb_free(&e->api, &e->wmem[s][i]); free(e->wsc[s][i]); }
    }
    kd_klein_free_act(e);
    if (e->cmp_d1t) e->api.Compilation_free(e->cmp_d1t);
    if (e->mdl_d1t) e->api.Model_free(e->mdl_d1t);
    if (e->cmp_d1i) e->api.Compilation_free(e->cmp_d1i);
    if (e->mdl_d1i) e->api.Model_free(e->mdl_d1i);
    if (e->cmp_d2)  e->api.Compilation_free(e->cmp_d2);
    if (e->mdl_d2)  e->api.Model_free(e->mdl_d2);
    if (e->cmp_s)   e->api.Compilation_free(e->cmp_s);
    if (e->mdl_s)   e->api.Model_free(e->mdl_s);
    kd_klein_lora_free(e->lora);
    free(e->norms_h); free(e->raw_mat); free(e->unp_tmp); free(e->q8_tmp);
    free(e);
}

static KdKlein *kd_klein_open_impl(const char *dir, const char *wdir, int nb, int max_L) {
    (void)max_L;
    kd_vdec_mdla_drop();
    KdKlein *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->loaded_blk[0] = -1; e->loaded_blk[1] = -1;
    snprintf(e->dir, sizeof(e->dir), "%s", dir);
    snprintf(e->wdir, sizeof(e->wdir), "%s", wdir ? wdir : "");

    /* Parse klein.txt: "klein <nd> <ns> <D>" */
    {
        char kp[640]; snprintf(kp, sizeof(kp), "%s/klein.txt", e->dir);
        FILE *kf = fopen(kp, "r");
        int nd = 5, ns = 20, D = 3072;
        if (!kf) { LOGE("klein.txt missing in %s", e->dir); free(e); return NULL; }
        if (fscanf(kf, "klein %d %d %d", &nd, &ns, &D) < 2) { fclose(kf); free(e); return NULL; }
        fclose(kf);
        e->nd = nd; e->D = D; e->nb = (nb > 0) ? nb : (nd + ns);
    }
    if (e->D <= 0 || (e->D % 256) != 0) { LOGE("klein invalid D=%d", e->D); free(e); return NULL; }

    if (neuron_api_load(&e->api) != 0 || !e->api.mdla) {
        LOGE("klein neuron_api_load failed"); free(e); return NULL;
    }
    e->createAHWB = (CreateFromAHWB_t)dlsym(e->api.lib, "NeuronMemory_createFromAHardwareBuffer");
    if (!e->createAHWB) { LOGE("klein missing createFromAHWB"); free(e); return NULL; }

    e->l1_kb = kd_query_l1_kb(&e->api, e->dir);
    if (!kd_probe_fp16_mdla(&e->api, e->l1_kb)) {
        LOGE("klein aborted: MDLA FP16 unsupported on %s", e->api.mdla_tag);
        free(e);
        return NULL;
    }

    /* Load params_b<i>.f32 and pre-scale K norms by sqrt(128) for L2_NORMALIZATION RMSNorm */
    e->norms_h = calloc((size_t)e->nb * 4 * 128, 2);
    if (!e->norms_h) { kd_klein_free(e); return NULL; }
    const float ksc = sqrtf(128.0f);
    for (int i = 0; i < e->nb; i++) {
        char pp[640]; snprintf(pp, sizeof(pp), "%s/params_b%d.f32", e->dir, i);
        float tmp[4 * 128];
        int nn = (i < e->nd) ? 4 : 2;
        if (read_exact(pp, tmp, (size_t)nn * 128 * 4) != 0) { LOGE("klein read failed: %s", pp); kd_klein_free(e); return NULL; }
        uint16_t *dst = e->norms_h + (size_t)i * 4 * 128;
        for (int k = 0; k < 128; k++) {
            dst[0 * 128 + k] = f2h(tmp[0 * 128 + k]);
            dst[1 * 128 + k] = f2h(tmp[1 * 128 + k] * ksc);
            if (nn == 4) {
                dst[2 * 128 + k] = f2h(tmp[2 * 128 + k]);
                dst[3 * 128 + k] = f2h(tmp[3 * 128 + k] * ksc);
            }
        }
    }

    e->fmt = kd_fmt_of(e->wdir[0] ? e->wdir : e->dir);
    {
        int def_ks = kd_klein_pick_ksplit(e->l1_kb);
        int ks_in = kd_read_knob(e->dir, "KD_KSPLIT", def_ks);
        e->ksplit = (ks_in == 1 || ks_in == 2 || ks_in == 4) ? ks_in : def_ks;
    }
    e->opt_level = kd_read_knob(e->dir, "KD_OPT", 3);
    if (e->opt_level < 0) e->opt_level = 0;
    if (e->opt_level > 3) e->opt_level = 3;
    e->diag = kd_read_knob(e->dir, "KD_DIAG", 0);
    e->sanity = kd_read_knob(e->dir, "KD_SANITY", 1);
    {
        long long avail_mb = read_mem_avail_mb();
        int def_pf = (avail_mb > 0 && avail_mb < 2600) ? 0 : 1;
        e->single_prefetch = kd_read_knob(e->dir, "KD_PREFETCH", def_pf) ? 1 : 0;
    }
    e->use_w8a16 = 0;
    if (e->fmt == 3 && kd_read_knob(e->dir, "KD_W8A16", 0) != 0) {
        e->use_w8a16 = kd_probe_w8a16_bmm(&e->api, e->l1_kb);
    }
    const size_t mat_b = (size_t)e->D * e->D * (e->use_w8a16 ? 1u : 2u);
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 13; i++) {
            if (ahwb_alloc(&e->api, e->createAHWB, &e->wmem[s][i], mat_b) != 0) {
                LOGE("klein wmem[%d][%d] alloc failed", s, i); kd_klein_free(e); return NULL;
            }
            if (e->use_w8a16) {
                e->wsc[s][i] = calloc((size_t)e->D, 2);
                if (!e->wsc[s][i]) { kd_klein_free(e); return NULL; }
            }
        }
    }
    e->raw_mat = malloc(kd_wbytes((size_t)3 * e->D * e->D, e->fmt));
    e->unp_tmp = malloc((size_t)3 * e->D * e->D * 2);
    if (e->use_w8a16) e->q8_tmp = malloc((size_t)e->D * e->D);
    if (!e->raw_mat || !e->unp_tmp || (e->use_w8a16 && !e->q8_tmp)) { kd_klein_free(e); return NULL; }

    LOGI("klein open OK: %d blocks (nd=%d ns=%d) D=%d fmt=%s path=%s ksplit=%d opt=%d diag=%d sanity=%d prefetch=%d %s L1=%u KB | avail=%lld MB rss=%lld MB",
         e->nb, e->nd, e->nb - e->nd, e->D, e->fmt == 1 ? "q8" : e->fmt == 2 ? "q4" : e->fmt == 3 ? "i8" : "fp16",
         e->use_w8a16 ? "w8a16" : "fp16", e->ksplit, e->opt_level, e->diag, e->sanity, e->single_prefetch, e->api.mdla_tag,
         e->l1_kb, read_mem_avail_mb(), read_rss_mb());
    return e;
}

static void kd_klein_diag_quads(const char *tag, int blk, AhwbMem *m, int row_off, int rows, int cols) {
    void *p = NULL;
    if (AHardwareBuffer_lock(m->buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL, &p) != 0 || !p) return;
    const uint16_t *x = (const uint16_t *)p + (size_t)row_off * cols;
    double rms[4] = {0}, mx[4] = {0};
    int nan_c[4] = {0};
    int qsz = rows / 4;
    if (qsz < 1) qsz = 1;
    for (int q = 0; q < 4; q++) {
        int r0 = q * qsz, r1 = (q == 3) ? rows : (q + 1) * qsz;
        double s2 = 0.0;
        size_t cnt = 0;
        for (int r = r0; r < r1; r++) {
            const uint16_t *row = x + (size_t)r * cols;
            for (int c = 0; c < cols; c++) {
                float v = h2f(row[c]);
                if (!isfinite(v)) { nan_c[q]++; continue; }
                double av = fabs((double)v);
                if (av > mx[q]) mx[q] = av;
                s2 += (double)v * (double)v;
                cnt++;
            }
        }
        rms[q] = cnt ? sqrt(s2 / (double)cnt) : 0.0;
    }
    AHardwareBuffer_unlock(m->buf, NULL);
    LOGI("DIAG %s b%d: Q0(rms=%.4f max=%.3f nan=%d) Q1(rms=%.4f max=%.3f nan=%d) Q2(rms=%.4f max=%.3f nan=%d) Q3(rms=%.4f max=%.3f nan=%d)",
         tag, blk, rms[0], mx[0], nan_c[0], rms[1], mx[1], nan_c[1], rms[2], mx[2], nan_c[2], rms[3], mx[3], nan_c[3]);
}

static int kd_klein_run_d1(
    KdKlein *e, NeuronCompilation *cmp, int s, int M,
    AhwbMem *xm, AhwbMem *cm, AhwbMem *sm,
    AhwbMem *qm, AhwbMem *km, AhwbMem *vm,
    const uint16_t *sc, const uint16_t *sh, const uint16_t *qn, const uint16_t *kn,
    uint16_t lns_h, double *mdla_ms
) {
    const int D = e->D;
    const size_t x_b = (size_t)M * D * 2;
    const size_t r_b = (size_t)M * 64 * 2;
    const size_t full_b = (size_t)D * D * (e->use_w8a16 ? 1u : 2u);
    const size_t part_b = full_b / (size_t)e->ksplit;
    NeuronExecution *exe = NULL;
    int err = e->api.Execution_create(cmp, &exe);
    if (!err && e->api.Execution_setBoostHint) e->api.Execution_setBoostHint(exe, 100);
    if (!err && e->api.Execution_setPreference) e->api.Execution_setPreference(exe, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
    int idx = 0;
    if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, xm->mem, 0, x_b);
    if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, cm->mem, 0, r_b);
    if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, sm->mem, 0, r_b);
    if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, sc, (size_t)D * 2);
    if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, sh, (size_t)D * 2);
    if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, qn, 128 * 2);
    if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, kn, 128 * 2);
    for (int k = 0; k < 3 && !err; k++) {
        for (int p = 0; p < e->ksplit && !err; p++) {
            err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->wmem[s][k].mem, (size_t)p * part_b, part_b);
        }
    }
    if (e->use_w8a16) {
        for (int k = 0; k < 3 && !err; k++) err = e->api.Execution_setInput(exe, idx++, NULL, e->wsc[s][k], (size_t)D * 2);
    }
    if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, &lns_h, 2);
    if (!err) err = e->api.Execution_setOutputFromMemory(exe, 0, NULL, qm->mem, 0, x_b);
    if (!err) err = e->api.Execution_setOutputFromMemory(exe, 1, NULL, km->mem, 0, x_b);
    if (!err) err = e->api.Execution_setOutputFromMemory(exe, 2, NULL, vm->mem, 0, x_b);
    double tm0 = now_ms();
    if (!err) err = e->api.Execution_compute(exe);
    *mdla_ms += now_ms() - tm0;
    if (exe) e->api.Execution_free(exe);
    return err;
}

/* Join per-head [H, MT, 128] + [H, MI, 128] -> [H, L, 128] on CPU (avoids asymmetric axis=1 CONCAT on MDLA) */
static int kd_klein_join_kv(AhwbMem *mt_m, AhwbMem *mi_m, AhwbMem *mj_m, int H, int MT, int MI) {
    void *pt = NULL, *pi = NULL, *pj = NULL;
    if (AHardwareBuffer_lock(mt_m->buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL, &pt) != 0 || !pt) return -3;
    if (AHardwareBuffer_lock(mi_m->buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL, &pi) != 0 || !pi) {
        AHardwareBuffer_unlock(mt_m->buf, NULL); return -3;
    }
    if (AHardwareBuffer_lock(mj_m->buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &pj) != 0 || !pj) {
        AHardwareBuffer_unlock(mi_m->buf, NULL); AHardwareBuffer_unlock(mt_m->buf, NULL); return -3;
    }
    const size_t tb = (size_t)MT * 128 * 2, ib = (size_t)MI * 128 * 2, jb = tb + ib;
    const uint8_t *st = (const uint8_t *)pt, *si = (const uint8_t *)pi;
    uint8_t *dj = (uint8_t *)pj;
    for (int h = 0; h < H; h++) {
        memcpy(dj + (size_t)h * jb,      st + (size_t)h * tb, tb);
        memcpy(dj + (size_t)h * jb + tb, si + (size_t)h * ib, ib);
    }
    AHardwareBuffer_unlock(mj_m->buf, NULL);
    AHardwareBuffer_unlock(mi_m->buf, NULL);
    AHardwareBuffer_unlock(mt_m->buf, NULL);
    return 0;
}

static int kd_klein_step_impl(
    KdKlein *e, float *seq, const float *tv, const float *cs, const float *sn,
    int ka, int kb, int ka2, int kb2
) {
    const int D = e->D, H = D / 128, nb = e->nb, nd = e->nd;
    const int Se = ka, T_in = kb, N_valid = ka2 - kb;
    (void)kb2;
    if (Se <= 0 || Se > T_in || N_valid <= 0) return -1;

    double ts0 = now_ms();
    atomic_store(&e->done, 0);
    e->step_lora_dbl_ms = 0.0;
    e->step_lora_sng_ms = 0.0;
    e->step_lora_streams = 0;

    /* Compact text bucket MT in {64, 128, 256, 512, ...} and pad MI minimally so both MI and L=MT+MI fit L1 nq */
    int MT = 64;
    if (Se > 512) MT = (Se + 63) & ~63;
    else if (Se > 256) MT = 512;
    else if (Se > 128) MT = 256;
    else if (Se > 64)  MT = 128;

    int MI = (N_valid + 3) & ~3;
    if (MT + MI >= 1536) {
        const double l1_b = (double)e->l1_kb * 1024.0 * 0.98;
        for (int add = 0; add <= 128; add += 4) {
            int MIc = MI + add, Lc = MT + MIc;
            int nqs = kd_klein_pick_nq_qk((uint32_t)Lc, (uint32_t)Lc, e->l1_kb);
            int nqi = kd_klein_pick_nq_qk((uint32_t)MIc, (uint32_t)Lc, e->l1_kb);
            if ((double)(Lc / nqs) * Lc * 2.0 <= l1_b && (double)(MIc / nqi) * Lc * 2.0 <= l1_b) {
                MI = MIc; break;
            }
        }
    }
    const int L = MT + MI;

    int err = kd_klein_ensure_graphs(e, MT, MI);
    if (err && e->use_w8a16) {
        LOGE("klein W8A16 graph compile failed -> falling back to FP16");
        e->use_w8a16 = 0;
        if (e->cmp_d1t) { e->api.Compilation_free(e->cmp_d1t); e->cmp_d1t = NULL; }
        if (e->mdl_d1t) { e->api.Model_free(e->mdl_d1t); e->mdl_d1t = NULL; }
        if (e->cmp_d1i) { e->api.Compilation_free(e->cmp_d1i); e->cmp_d1i = NULL; }
        if (e->mdl_d1i) { e->api.Model_free(e->mdl_d1i); e->mdl_d1i = NULL; }
        if (e->cmp_d2)  { e->api.Compilation_free(e->cmp_d2);  e->cmp_d2  = NULL; }
        if (e->mdl_d2)  { e->api.Model_free(e->mdl_d2);  e->mdl_d2  = NULL; }
        if (e->cmp_s)   { e->api.Compilation_free(e->cmp_s);   e->cmp_s   = NULL; }
        if (e->mdl_s)   { e->api.Model_free(e->mdl_s);   e->mdl_s   = NULL; }
        const size_t mat_b = (size_t)e->D * e->D * 2;
        for (int s = 0; s < 2; s++) {
            for (int i = 0; i < 13; i++) {
                ahwb_free(&e->api, &e->wmem[s][i]);
                if (ahwb_alloc(&e->api, e->createAHWB, &e->wmem[s][i], mat_b) != 0) return -3;
            }
            e->loaded_blk[s] = -1;
        }
        err = kd_klein_ensure_graphs(e, MT, MI);
    }
    if (err) return err;

    /* Pack compact xt_mem[0] and xi_mem[0] (scaled by rsi = 1/16) */
    const float rsi = 1.0f / 16.0f;
    {
        void *pt = NULL, *pi = NULL;
        if (AHardwareBuffer_lock(e->xt_mem[0].buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &pt) != 0 || !pt) return -3;
        if (AHardwareBuffer_lock(e->xi_mem[0].buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &pi) != 0 || !pi) {
            AHardwareBuffer_unlock(e->xt_mem[0].buf, NULL); return -3;
        }
        uint16_t *dt = (uint16_t *)pt, *di = (uint16_t *)pi;
        memset(dt, 0, (size_t)MT * D * 2);
        memset(di, 0, (size_t)MI * D * 2);
        for (int t = 0; t < Se; t++) {
            const float *sr = seq + (size_t)t * D;
            uint16_t *dr = dt + (size_t)t * D;
            for (int d = 0; d < D; d++) dr[d] = f2h(sr[d] * rsi);
        }
        for (int t = 0; t < N_valid; t++) {
            const float *sr = seq + (size_t)(T_in + t) * D;
            uint16_t *dr = di + (size_t)t * D;
            for (int d = 0; d < D; d++) dr[d] = f2h(sr[d] * rsi);
        }
        AHardwareBuffer_unlock(e->xi_mem[0].buf, NULL);
        AHardwareBuffer_unlock(e->xt_mem[0].buf, NULL);
    }

    /* Pack RoPE tables (split for Double d1t/d1i + joined for Single) */
    uint64_t rh = hash_f32(cs, (size_t)Se * 64) ^ (hash_f32(cs + (size_t)T_in * 64, (size_t)N_valid * 64) * 1099511628211ULL) ^ ((uint64_t)L << 32) ^ (uint64_t)MT;
    if (rh != e->rope_hash) {
        void *pc = NULL, *ps = NULL, *pct = NULL, *pst = NULL, *pci = NULL, *psi = NULL;
        if (AHardwareBuffer_lock(e->cos_mem.buf,  AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &pc)  == 0 && pc  &&
            AHardwareBuffer_lock(e->sin_mem.buf,  AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &ps)  == 0 && ps  &&
            AHardwareBuffer_lock(e->cost_mem.buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &pct) == 0 && pct &&
            AHardwareBuffer_lock(e->sint_mem.buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &pst) == 0 && pst &&
            AHardwareBuffer_lock(e->cosi_mem.buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &pci) == 0 && pci &&
            AHardwareBuffer_lock(e->sini_mem.buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &psi) == 0 && psi) {
            uint16_t *dc = (uint16_t *)pc, *ds = (uint16_t *)ps;
            uint16_t one_h = f2h(1.0f), zero_h = f2h(0.0f);
            for (size_t i = 0; i < (size_t)L * 64; i++) { dc[i] = one_h; ds[i] = zero_h; }
            for (int t = 0; t < Se; t++)
                for (int d = 0; d < 64; d++) { dc[(size_t)t * 64 + d] = f2h(cs[(size_t)t * 64 + d]); ds[(size_t)t * 64 + d] = f2h(sn[(size_t)t * 64 + d]); }
            for (int t = 0; t < N_valid; t++)
                for (int d = 0; d < 64; d++) { dc[(size_t)(MT + t) * 64 + d] = f2h(cs[(size_t)(T_in + t) * 64 + d]); ds[(size_t)(MT + t) * 64 + d] = f2h(sn[(size_t)(T_in + t) * 64 + d]); }
            memcpy(pct, dc, (size_t)MT * 64 * 2);
            memcpy(pst, ds, (size_t)MT * 64 * 2);
            memcpy(pci, dc + (size_t)MT * 64, (size_t)MI * 64 * 2);
            memcpy(psi, ds + (size_t)MT * 64, (size_t)MI * 64 * 2);
            e->rope_hash = rh;
        }
        if (psi) AHardwareBuffer_unlock(e->sini_mem.buf, NULL);
        if (pci) AHardwareBuffer_unlock(e->cosi_mem.buf, NULL);
        if (pst) AHardwareBuffer_unlock(e->sint_mem.buf, NULL);
        if (pct) AHardwareBuffer_unlock(e->cost_mem.buf, NULL);
        if (ps)  AHardwareBuffer_unlock(e->sin_mem.buf, NULL);
        if (pc)  AHardwareBuffer_unlock(e->cos_mem.buf, NULL);
    }
    {
        void *pm = NULL;
        if (AHardwareBuffer_lock(e->mask_mem.buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &pm) == 0 && pm) {
            uint16_t *dm = (uint16_t *)pm;
            uint16_t z_h = f2h(0.0f), n_h = f2h(-10000.0f);
            for (int t = 0; t < L; t++) {
                int valid = (t < Se) || (t >= MT && t < MT + N_valid);
                dm[t] = valid ? z_h : n_h;
            }
            AHardwareBuffer_unlock(e->mask_mem.buf, NULL);
        }
    }

    /* Prepare step-constant fp16 modulations from tv (15 x D) */
    uint16_t d_sc[2][2][4096], d_sh[2][2][4096], d_gt[2][2][4096];
    uint16_t s_sc[4096], s_sh[4096], s_gt[4096];
    for (int s = 0; s < 2; s++) {
        for (int m = 0; m < 2; m++) {
            const float *mod = tv + (size_t)(s * 6 + m * 3) * D;
            for (int d = 0; d < D; d++) {
                d_sc[s][m][d] = f2h(1.0f + mod[d]);
                d_sh[s][m][d] = f2h(mod[D + d]);
                d_gt[s][m][d] = f2h(mod[2 * D + d] * rsi);
            }
        }
    }
    {
        const float *mod = tv + (size_t)12 * D;
        for (int d = 0; d < D; d++) {
            s_sc[d] = f2h(1.0f + mod[d]);
            s_sh[d] = f2h(mod[D + d]);
            s_gt[d] = f2h(mod[2 * D + d] * rsi);
        }
    }

    const size_t xt_bytes = (size_t)MT * D * 2;
    const size_t xi_bytes = (size_t)MI * D * 2;
    const size_t x_bytes  = (size_t)L  * D * 2;
    const size_t rope_bytes = (size_t)L * 64 * 2;
    const size_t mask_bytes = (size_t)L * 2;
    const size_t full_b = (size_t)D * D * (e->use_w8a16 ? 1u : 2u);
    const size_t part_b = full_b / (size_t)e->ksplit;
    double mdla_ms = 0.0, io_ms = 0.0;

    /* 1. Double Blocks (0 .. nd-1): 2-stage zero-SLICE / zero-asymmetric-CONCAT execution */
    for (int i = 0; i < nd && !err; i++) {
        if (atomic_load(&g_abort)) { err = -99; break; }
        double tio0 = now_ms();
        err = kd_klein_load_double(e, i);
        io_ms += now_ms() - tio0;
        if (err) break;

        int cur_x = i & 1, nxt_x = (i + 1) & 1;
        const uint16_t *nrm = e->norms_h + (size_t)i * 4 * 128;
        uint16_t lns_h = f2h((i < 2) ? 1.0f : 0.0625f);

        err = kd_klein_run_d1(e, e->cmp_d1t, 0, MT, &e->xt_mem[cur_x], &e->cost_mem, &e->sint_mem,
                              &e->qt_mem, &e->kt_mem, &e->vt_mem,
                              d_sc[0][0], d_sh[0][0], nrm + 0 * 128, nrm + 1 * 128, lns_h, &mdla_ms);
        if (!err) {
            err = kd_klein_run_d1(e, e->cmp_d1i, 1, MI, &e->xi_mem[cur_x], &e->cosi_mem, &e->sini_mem,
                                  &e->qi_mem, &e->ki_mem, &e->vi_mem,
                                  d_sc[1][0], d_sh[1][0], nrm + 2 * 128, nrm + 3 * 128, lns_h, &mdla_ms);
        }
        if (!err && e->diag) {
            kd_klein_diag_quads("d1i_q", i, &e->qi_mem, 0, MI, 128);
            kd_klein_diag_quads("d1i_v", i, &e->vi_mem, 0, MI, 128);
        }
        if (!err) {
            double tj0 = now_ms();
            err = kd_klein_join_kv(&e->kt_mem, &e->ki_mem, &e->kj_mem, H, MT, MI);
            if (!err) err = kd_klein_join_kv(&e->vt_mem, &e->vi_mem, &e->vj_mem, H, MT, MI);
            io_ms += now_ms() - tj0;
        }
        if (!err) {
            NeuronExecution *exe = NULL;
            err = e->api.Execution_create(e->cmp_d2, &exe);
            if (!err && e->api.Execution_setBoostHint) e->api.Execution_setBoostHint(exe, 100);
            if (!err && e->api.Execution_setPreference) e->api.Execution_setPreference(exe, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
            int idx = 0;
            if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->xt_mem[cur_x].mem, 0, xt_bytes);
            if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->xi_mem[cur_x].mem, 0, xi_bytes);
            if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->qt_mem.mem, 0, xt_bytes);
            if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->qi_mem.mem, 0, xi_bytes);
            if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->kj_mem.mem, 0, x_bytes);
            if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->vj_mem.mem, 0, x_bytes);
            if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->mask_mem.mem, 0, mask_bytes);
            for (int s = 0; s < 2 && !err; s++) {
                err = e->api.Execution_setInput(exe, idx++, NULL, d_gt[s][0], (size_t)D * 2);
                if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, d_sc[s][1], (size_t)D * 2);
                if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, d_sh[s][1], (size_t)D * 2);
                if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, d_gt[s][1], (size_t)D * 2);
            }
            for (int s = 0; s < 2 && !err; s++) for (int k = 3; k < 13 && !err; k++) {
                for (int p = 0; p < e->ksplit && !err; p++) {
                    err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->wmem[s][k].mem, (size_t)p * part_b, part_b);
                }
            }
            if (e->use_w8a16) {
                for (int s = 0; s < 2 && !err; s++) for (int k = 3; k < 13 && !err; k++) {
                    err = e->api.Execution_setInput(exe, idx++, NULL, e->wsc[s][k], (size_t)D * 2);
                }
            }
            if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, &lns_h, 2);
            if (!err) err = e->api.Execution_setOutputFromMemory(exe, 0, NULL, e->xt_mem[nxt_x].mem, 0, xt_bytes);
            if (!err) err = e->api.Execution_setOutputFromMemory(exe, 1, NULL, e->xi_mem[nxt_x].mem, 0, xi_bytes);
            double tm0 = now_ms();
            if (!err) err = e->api.Execution_compute(exe);
            mdla_ms += now_ms() - tm0;
            if (exe) e->api.Execution_free(exe);
        }
        if (!err && e->diag) kd_klein_diag_quads("d2_xi", i, &e->xi_mem[nxt_x], 0, MI, D);
        if (!err && e->sanity && i == 0) err = kd_check_first_block_f16("klein_d2_xi", i, &e->xi_mem[nxt_x], 0, MI, D, e->step_count == 0);
        if (!err) atomic_store(&e->done, i + 1);
        else LOGE("klein double block %d failed rc=%d", i, err);
    }

    /* Join final Double block streams xt_mem[nd&1] + xi_mem[nd&1] -> xmem[nd&1] for Single blocks */
    if (!err) {
        double tj0 = now_ms();
        void *pt = NULL, *pi = NULL, *px = NULL;
        int dslot = nd & 1;
        if (AHardwareBuffer_lock(e->xt_mem[dslot].buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL, &pt) != 0 || !pt) err = -3;
        if (!err && (AHardwareBuffer_lock(e->xi_mem[dslot].buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL, &pi) != 0 || !pi)) err = -3;
        if (!err && (AHardwareBuffer_lock(e->xmem[dslot].buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &px) != 0 || !px)) err = -3;
        if (!err) {
            memcpy(px, pt, xt_bytes);
            memcpy((uint8_t *)px + xt_bytes, pi, xi_bytes);
        }
        if (px) AHardwareBuffer_unlock(e->xmem[dslot].buf, NULL);
        if (pi) AHardwareBuffer_unlock(e->xi_mem[dslot].buf, NULL);
        if (pt) AHardwareBuffer_unlock(e->xt_mem[dslot].buf, NULL);
        io_ms += now_ms() - tj0;
    }

    /* 2. Single Blocks (nd .. nb-1): double-buffered ping-pong weight prefetch (or 1-slot sync streaming on tight RAM) */
    if (!err && nd < nb && e->single_prefetch) {
        double tio0 = now_ms();
        err = kd_klein_load_single(e, nd, nd & 1);
        io_ms += now_ms() - tio0;
    }
    for (int i = nd; i < nb && !err; i++) {
        if (atomic_load(&g_abort)) { err = -99; break; }
        int cur_slot = e->single_prefetch ? (i & 1) : 0;
        int nxt_slot = (i + 1) & 1;
        if (!e->single_prefetch) {
            double tio0 = now_ms();
            err = kd_klein_load_single(e, i, cur_slot);
            io_ms += now_ms() - tio0;
            if (err) break;
        }
        int do_pf = e->single_prefetch && (i + 1 < nb);
        KdKleinPfArg pfa = { e, i + 1, nxt_slot, 0 };
        pthread_t pth;
        if (do_pf) pthread_create(&pth, NULL, kd_klein_pf_fn, &pfa);

        int cur_x = i & 1, nxt_x = (i + 1) & 1;
        const uint16_t *nrm = e->norms_h + (size_t)i * 4 * 128;
        uint16_t lns_h = f2h(0.0625f);

        NeuronExecution *exe = NULL;
        err = e->api.Execution_create(e->cmp_s, &exe);
        if (!err && e->api.Execution_setBoostHint) e->api.Execution_setBoostHint(exe, 100);
        if (!err && e->api.Execution_setPreference) e->api.Execution_setPreference(exe, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
        int idx = 0;
        if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->xmem[cur_x].mem, 0, x_bytes);
        if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->cos_mem.mem, 0, rope_bytes);
        if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->sin_mem.mem, 0, rope_bytes);
        if (!err) err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->mask_mem.mem, 0, mask_bytes);
        if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, s_sc, (size_t)D * 2);
        if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, s_sh, (size_t)D * 2);
        if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, s_gt, (size_t)D * 2);
        if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, nrm + 0 * 128, 128 * 2);
        if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, nrm + 1 * 128, 128 * 2);
        for (int k = 0; k < 13 && !err; k++) {
            for (int p = 0; p < e->ksplit && !err; p++) {
                err = e->api.Execution_setInputFromMemory(exe, idx++, NULL, e->wmem[cur_slot][k].mem, (size_t)p * part_b, part_b);
            }
        }
        if (e->use_w8a16) {
            for (int k = 0; k < 13 && !err; k++) {
                err = e->api.Execution_setInput(exe, idx++, NULL, e->wsc[cur_slot][k], (size_t)D * 2);
            }
        }
        if (!err) err = e->api.Execution_setInput(exe, idx++, NULL, &lns_h, 2);
        if (!err) err = e->api.Execution_setOutputFromMemory(exe, 0, NULL, e->xmem[nxt_x].mem, 0, x_bytes);

        double tm0 = now_ms();
        if (!err) err = e->api.Execution_compute(exe);
        mdla_ms += now_ms() - tm0;
        if (exe) e->api.Execution_free(exe);

        double tw0 = now_ms();
        if (do_pf) { pthread_join(pth, NULL); if (!err && pfa.err) err = -2; }
        io_ms += now_ms() - tw0;

        if (!err && e->diag && (i == nd || i == nb - 1)) kd_klein_diag_quads("s_xi", i, &e->xmem[nxt_x], MT, MI, D);
        if (!err && e->sanity && i == nd) err = kd_check_first_block_f16("klein_s_xi", i, &e->xmem[nxt_x], MT, MI, D, e->step_count == 0);
        if (!err) atomic_store(&e->done, i + 1);
        else LOGE("klein single block %d failed rc=%d", i, err);
    }

    if (err) return err;

    /* Copy output xmem[nb & 1] back into seq scaled by 16.0f */
    void *po = NULL;
    if (AHardwareBuffer_lock(e->xmem[nb & 1].buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL, &po) != 0 || !po) return -4;
    {
        const uint16_t *sx = (const uint16_t *)po;
        const float rso = 16.0f;
        for (int t = 0; t < Se; t++) {
            const uint16_t *sr = sx + (size_t)t * D;
            float *dr = seq + (size_t)t * D;
            for (int d = 0; d < D; d++) { float v = h2f(sr[d]) * rso; dr[d] = isfinite(v) ? v : 0.f; }
        }
        for (int t = 0; t < N_valid; t++) {
            const uint16_t *sr = sx + (size_t)(MT + t) * D;
            float *dr = seq + (size_t)(T_in + t) * D;
            for (int d = 0; d < D; d++) { float v = h2f(sr[d]) * rso; dr[d] = isfinite(v) ? v : 0.f; }
        }
    }
    AHardwareBuffer_unlock(e->xmem[nb & 1].buf, NULL);

    e->step_count++;
    LOGI("klein step (MT=%d MI=%d L=%d): total %.2fs (mdla %.2fs = %.1f ms/blk, io %.2fs) | avail=%lld MB rss=%lld MB",
         MT, MI, L, (now_ms() - ts0) / 1e3, mdla_ms / 1e3, mdla_ms / nb, io_ms / 1e3,
         read_mem_avail_mb(), read_rss_mb());
    if (e->lora) kd_klein_lora_log_step(e->lora, e->step_lora_dbl_ms, e->step_lora_sng_ms, e->step_lora_streams, e->single_prefetch);
    return 0;
}

/* ---------------- 4. JNI Exports for DEngine Klein ---------------- */
JNIEXPORT jlong JNICALL Java_dev_kroma_open_DEngine_nK2Open(
    JNIEnv *env, jclass cls, jstring jdir, jstring jwdir, jint nb, jint tokens
) {
    (void)cls;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    const char *wd  = (*env)->GetStringUTFChars(env, jwdir, NULL);
    KdKlein *e = kd_klein_open_impl(dir, wd, nb, tokens);
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    (*env)->ReleaseStringUTFChars(env, jwdir, wd);
    return (jlong)(intptr_t)e;
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nK2Step(
    JNIEnv *env, jclass cls, jlong jh, jobject jseq, jobject jtv, jobject jcos, jobject jsin,
    jint ka, jint kb, jint ka2, jint kb2
) {
    (void)cls;
    KdKlein *e = (KdKlein *)(intptr_t)jh;
    if (!e) return -1;
    float *seq = (float *)(*env)->GetDirectBufferAddress(env, jseq);
    const float *tv = (const float *)(*env)->GetDirectBufferAddress(env, jtv);
    const float *cs = (const float *)(*env)->GetDirectBufferAddress(env, jcos);
    const float *sn = (const float *)(*env)->GetDirectBufferAddress(env, jsin);
    if (!seq || !tv || !cs || !sn) return -4;
    return kd_klein_step_impl(e, seq, tv, cs, sn, ka, kb, ka2, kb2);
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nK2Progress(JNIEnv *env, jclass cls, jlong jh) {
    (void)env; (void)cls;
    KdKlein *e = (KdKlein *)(intptr_t)jh;
    return e ? atomic_load(&e->done) : 0;
}

JNIEXPORT void JNICALL Java_dev_kroma_open_DEngine_nK2Close(JNIEnv *env, jclass cls, jlong jh) {
    (void)env; (void)cls;
    kd_klein_free((KdKlein *)(intptr_t)jh);
}

#endif /* KD_KLEIN_INC */
