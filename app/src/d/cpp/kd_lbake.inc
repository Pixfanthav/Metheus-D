/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_lbake.inc (included by kd_engine.c) -- Standalone LoRA / LoHa / LoKr / DoRA baker for Metheus-D.
 *
 * Zero libcdsprpc dependency; compiled directly into libkdengine.so.
 * Supports:
 *   - Anima blocks (10 HMX matrices/block + final.f16) — byte-for-byte identical to kengine's lbake.inc
 *     for FP16, Q8, and Q4 base weights (returns -5 on unsupported i8 format).
 *   - FLUX.2 Klein blocks (double: 2 streams x 9 HMX matrices, single: 1 stream x 9 HMX matrices,
 *     with Q/K head permutation, 3-chunk K-split down, and exact joint single-block o|d DoRA).
 *   - Multiple LoRAs in LoraSet order, positive/negative strengths, hardlink/symlink for untouched blocks.
 *   - Strict error reporting (never silently ignores unsupported formats/adapters or shape mismatches):
 *       >= 0 : success (number of block/final Linears modified)
 *       -1   : base weight file or klein.txt missing/read error
 *       -2   : output file write/close/rename error
 *       -3   : out of memory
 *       -4   : set file or LoRA directory missing/unreadable
 *       -5   : unsupported base weight format (i8 / format=3)
 *       -6   : invalid or unsupported DoRA file (.dora.f32)
 *       -7   : invalid or shape-mismatched LoRA (.A/.B.f16) or LoKr (.lokr.f32) file
 *       -8   : unsupported adapter file present in LoRA folder (.hada.*, .diff.*, .oft.*, .boft.*)
 */
#ifndef KD_LBAKE_INC
#define KD_LBAKE_INC

#include <dirent.h>

static _Atomic int g_kd_bake_done = 0;

/* ---------------- HMX Q8 / Q4 Dequant & Quant (exact parity with kengine.c) ---------------- */
static void kd_deq_mat(const uint8_t *src, __fp16 *dst, size_t n, int fmt) {
    const __fp16 *sc = (const __fp16 *)(src + (fmt == 1 ? n : n / 2));
    for (size_t b = 0; b < n / 1024; b++) {
        for (int e = 0; e < 1024; e++) {
            int q;
            if (fmt == 1) q = (int8_t)src[b * 1024 + e];
            else {
                const int k = e / 256, i = e % 256;
                const uint8_t v = src[b * 512 + k * 128 + (i & 127)];
                q = (i < 128 ? v & 15 : v >> 4) - 8;
            }
            dst[b * 1024 + e] = (__fp16)((float)sc[b * 32 + (e & 63) / 2] * (float)q);
        }
    }
}

static void kd_quant_mat(const __fp16 *src, uint8_t *dst, size_t n, int fmt) {
    __fp16 *sc = (__fp16 *)(dst + (fmt == 1 ? n : n / 2));
    int8_t q[1024];
    for (size_t b = 0; b < n / 1024; b++) {
        const __fp16 *blk = src + b * 1024;
        for (int c = 0; c < 32; c++) {
            float amax = 0.f, mx = 0.f;
            for (int r = 0; r < 32; r++) {
                float v = (float)blk[32 * (r & ~1) + 2 * c + (r & 1)];
                if (fabsf(v) > amax) { amax = fabsf(v); mx = v; }
            }
            __fp16 dh = (__fp16)(fmt == 1 ? amax / 127.f : mx / -8.f);
            float id = (float)dh != 0.f ? 1.f / (float)dh : 0.f;
            sc[b * 32 + c] = dh;
            for (int r = 0; r < 32; r++) {
                const int e = 32 * (r & ~1) + 2 * c + (r & 1);
                float v = (float)blk[e] * id;
                if (fmt == 1) q[e] = (int8_t)(v > 127.f ? 127 : v < -127.f ? -127 : lrintf(v));
                else {
                    int u = (int)(v + 8.5f);
                    q[e] = (int8_t)((u > 15 ? 15 : u < 0 ? 0 : u) - 8);
                }
            }
        }
        if (fmt == 1) memcpy(dst + b * 1024, q, 1024);
        else {
            for (int k = 0; k < 4; k++)
                for (int i = 0; i < 128; i++)
                    dst[b * 512 + k * 128 + i] = (uint8_t)((q[k * 256 + i] + 8) | ((q[k * 256 + 128 + i] + 8) << 4));
        }
    }
}

static int kd_read_block16(const char *dir, const char *name, __fp16 *w, const size_t *mats, int nm, int fmt) {
    char p[640];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    size_t n = 0;
    for (int m = 0; m < nm; m++) n += mats[m];
    if (!fmt) return read_exact(p, w, n * 2);
    size_t raw_b = 0;
    for (int m = 0; m < nm; m++) raw_b += kd_wbytes(mats[m], fmt);
    uint8_t *raw = (uint8_t *)malloc(raw_b);
    if (!raw) return -3;
    int err = read_exact(p, raw, raw_b);
    if (!err) {
        size_t vo = 0, bo = 0;
        for (int m = 0; m < nm; m++) {
            kd_deq_mat(raw + bo, w + vo, mats[m], fmt);
            vo += mats[m];
            bo += kd_wbytes(mats[m], fmt);
        }
    }
    free(raw);
    return err;
}

static int kd_write_block16(const char *dir, const char *name, const __fp16 *w, const size_t *mats, int nm, int fmt) {
    size_t n = 0;
    for (int m = 0; m < nm; m++) n += mats[m];
    char q[640];
    snprintf(q, sizeof(q), "%s/%s", dir, name);
    if (!fmt) {
        return kd_write_file_atomic(q, w, n * 2) == 0 ? 0 : -2;
    }
    size_t raw_b = 0;
    for (int m = 0; m < nm; m++) raw_b += kd_wbytes(mats[m], fmt);
    uint8_t *raw = (uint8_t *)malloc(raw_b);
    if (!raw) return -3;
    size_t vo = 0, bo = 0;
    for (int m = 0; m < nm; m++) {
        kd_quant_mat(w + vo, raw + bo, mats[m], fmt);
        vo += mats[m];
        bo += kd_wbytes(mats[m], fmt);
    }
    int r = kd_write_file_atomic(q, raw, bo);
    free(raw);
    return r == 0 ? 0 : -2;
}

/* ---------------- Patch & Matrix Primitives (exact parity with lbake.inc) ---------------- */
typedef struct {
    float *a, *b;
    int R;
    float *w1, *w2;
    int fo, fi, o2, i2;
    float *mag;
    int maxis;
    float st;
} KdPatch;

typedef struct {
    __fp16 *w;
    int K, N, heads, ksplit;
} KdMat;

static inline size_t kd_mat_at(const KdMat *m, int n, int k) {
    const int Kq = m->K / m->ksplit, q = k / Kq, kk = k % Kq;
    return (size_t)q * (size_t)m->N * (size_t)Kq
         + (size_t)((n >> 6) * 2 + ((n >> 5) & 1)) * (size_t)(Kq / 32) * 1024
         + (size_t)(kk >> 5) * 1024 + 32 * ((kk & 31) & ~1) + 2 * (n & 31) + (kk & 1);
}

static inline int kd_mat_src(const KdMat *m, int n) {
    if (!m->heads) return n;
    int h = n / 128, d = n % 128;
    return h * 128 + (d < 64 ? 2 * d : 2 * (d - 64) + 1);
}

static void *kd_readraw(const char *dir, const char *name, size_t *bytes, int *exists) {
    char p[768];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { if (exists) *exists = 0; return NULL; }
    if (exists) *exists = 1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    void *b = malloc(n > 0 ? (size_t)n : 1);
    if (!b || (n > 0 && fread(b, 1, (size_t)n, f) != (size_t)n)) {
        free(b);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *bytes = (size_t)n;
    return b;
}

static void kd_patch_free(KdPatch *p) {
    free(p->a); free(p->b); free(p->w1); free(p->w2); free(p->mag);
    memset(p, 0, sizeof(*p));
}

/* Load one folder's adapter for Linear [N out x K in].
 * Returns: 1 = loaded, 0 = not present, < 0 = error (-3 OOM, -6 bad DoRA, -7 bad LoRA/LoKr shape).
 * If allow_dora_len > 0, also accepts axis==1 DoRA of length allow_dora_len (for Klein single-block joint o|d). */
static int kd_patch_load_ex(const char *dir, const char *prefix, int K, int N, float st, int allow_dora_len, KdPatch *p) {
    memset(p, 0, sizeof(*p));
    p->st = st;
    char n1[400], n2[400];
    size_t ba = 0, bb = 0;
    int ex_a = 0, ex_b = 0;
    snprintf(n1, sizeof(n1), "%s.A.f16", prefix);
    snprintf(n2, sizeof(n2), "%s.B.f16", prefix);
    __fp16 *a = (__fp16 *)kd_readraw(dir, n1, &ba, &ex_a);
    __fp16 *b = (__fp16 *)kd_readraw(dir, n2, &bb, &ex_b);
    if (ex_a || ex_b) {
        if (!a || !b || ba == 0 || (ba % ((size_t)K * 2)) != 0 || bb != (size_t)N * (ba / ((size_t)K * 2)) * 2) {
            LOGE("lbake bad A/B shape %s/%s (ba=%zu bb=%zu K=%d N=%d)", dir, prefix, ba, bb, K, N);
            free(a); free(b);
            return -7;
        }
        p->R = (int)(ba / ((size_t)K * 2));
        p->a = (float *)malloc(ba * 2);
        p->b = (float *)malloc(bb * 2);
        if (!p->a || !p->b) { free(a); free(b); kd_patch_free(p); return -3; }
        for (size_t i = 0; i < ba / 2; i++) p->a[i] = (float)a[i];
        for (size_t i = 0; i < bb / 2; i++) p->b[i] = (float)b[i];
    }
    free(a); free(b);

    size_t bl = 0;
    int ex_l = 0;
    snprintf(n1, sizeof(n1), "%s.lokr.f32", prefix);
    int32_t *l = (int32_t *)kd_readraw(dir, n1, &bl, &ex_l);
    if (ex_l) {
        if (!l || bl < 16) {
            LOGE("lbake bad lokr header %s/%s (bl=%zu)", dir, prefix, bl);
            free(l); kd_patch_free(p); return -7;
        }
        const int fo = l[0], fi = l[1], o2 = l[2], i2 = l[3];
        if (fo <= 0 || fi <= 0 || o2 <= 0 || i2 <= 0 ||
            fo * o2 != N || fi * i2 != K || bl != 16 + ((size_t)fo * fi + (size_t)o2 * i2) * 4) {
            LOGE("lbake bad lokr shape %s/%s (fo=%d fi=%d o2=%d i2=%d K=%d N=%d bl=%zu)",
                 dir, prefix, fo, fi, o2, i2, K, N, bl);
            free(l); kd_patch_free(p); return -7;
        }
        p->fo = fo; p->fi = fi; p->o2 = o2; p->i2 = i2;
        p->w1 = (float *)malloc((size_t)fo * fi * 4);
        p->w2 = (float *)malloc((size_t)o2 * i2 * 4);
        if (!p->w1 || !p->w2) { free(l); kd_patch_free(p); return -3; }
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
            LOGE("lbake orphan/bad dora %s/%s (bd=%zu R=%d w1=%d)", dir, prefix, bd, p->R, p->w1 != NULL);
            free(d); kd_patch_free(p); return -6;
        }
        const int ax = d[0], n = d[1];
        const int ok_ax0 = (ax == 0 && n == N);
        const int ok_ax1 = (ax == 1 && (n == K || (allow_dora_len > 0 && n == allow_dora_len)));
        if ((!ok_ax0 && !ok_ax1) || bd != 8 + (size_t)n * 4) {
            LOGE("lbake bad dora shape %s/%s (ax=%d n=%d K=%d N=%d bd=%zu)", dir, prefix, ax, n, K, N, bd);
            free(d); kd_patch_free(p); return -6;
        }
        p->maxis = ax;
        p->mag = (float *)malloc((size_t)n * 4);
        if (!p->mag) { free(d); kd_patch_free(p); return -3; }
        memcpy(p->mag, d + 2, (size_t)n * 4);
    }
    free(d);
    return (p->R || p->w1) ? 1 : 0;
}

static void kd_patch_row(const KdPatch *p, int src, int K, float *row) {
    memset(row, 0, (size_t)K * 4);
    for (int r = 0; r < p->R; r++) {
        const float bv = p->b[(size_t)src * p->R + r];
        if (bv == 0.f) continue;
        const float *ar = p->a + (size_t)r * K;
        for (int k = 0; k < K; k++) row[k] += bv * ar[k];
    }
    if (p->w1) {
        const int ra = src / p->o2, rb = src % p->o2;
        const float *w2r = p->w2 + (size_t)rb * p->i2;
        for (int c = 0; c < p->fi; c++) {
            const float f = p->w1[(size_t)ra * p->fi + c];
            if (f == 0.f) continue;
            float *o = row + (size_t)c * p->i2;
            for (int dd = 0; dd < p->i2; dd++) o[dd] += f * w2r[dd];
        }
    }
}

#define KD_BAKE_TH 6

typedef struct {
    const KdPatch *p;
    const KdMat *m;
    int n0, n1, pass;
    double *col;
    const float *cn;
} KdPJob;

static void *kd_patch_part(void *v) {
    KdPJob *j = (KdPJob *)v;
    const KdPatch *p = j->p;
    const KdMat *m = j->m;
    const int K = m->K;
    float *row = (float *)malloc((size_t)K * 4);
    float *wr = (float *)malloc((size_t)K * 4);
    if (!row || !wr) { free(row); free(wr); return NULL; }
    for (int n = j->n0; n < j->n1; n++) {
        const int src = kd_mat_src(m, n);
        kd_patch_row(p, src, K, row);
        for (int k = 0; k < K; k++) wr[k] = (float)m->w[kd_mat_at(m, n, k)];
        if (j->pass == 0) {
            for (int k = 0; k < K; k++) {
                const double c = (double)wr[k] + row[k];
                j->col[k] += c * c;
            }
            continue;
        }
        if (!p->mag) {
            for (int k = 0; k < K; k++) {
                if (row[k] != 0.f) m->w[kd_mat_at(m, n, k)] = (__fp16)(wr[k] + p->st * row[k]);
            }
            continue;
        }
        if (p->maxis == 0) {
            double s = 0.0;
            for (int k = 0; k < K; k++) s += (double)wr[k] * wr[k];
            const float sc = p->mag[src] / (float)(sqrt(s) + 1.1920929e-7);
            for (int k = 0; k < K; k++) {
                m->w[kd_mat_at(m, n, k)] = (__fp16)(wr[k] + p->st * ((wr[k] + row[k]) * sc - wr[k]));
            }
        } else {
            for (int k = 0; k < K; k++) {
                m->w[kd_mat_at(m, n, k)] = (__fp16)(wr[k] + p->st * ((wr[k] + row[k]) * p->mag[k] / j->cn[k] - wr[k]));
            }
        }
    }
    free(row); free(wr);
    return NULL;
}

static int kd_patch_apply(const KdPatch *p, const KdMat *m) {
    pthread_t th[KD_BAKE_TH];
    KdPJob jb[KD_BAKE_TH];
    float *cn = NULL;
    double *col = NULL;
    if (p->mag && p->maxis == 1) {
        col = (double *)calloc((size_t)KD_BAKE_TH * (size_t)m->K, sizeof(double));
        cn = (float *)malloc((size_t)m->K * 4);
        if (!col || !cn) { free(col); free(cn); return -3; }
        for (int t = 0; t < KD_BAKE_TH; t++) {
            jb[t] = (KdPJob){ p, m, m->N * t / KD_BAKE_TH, m->N * (t + 1) / KD_BAKE_TH, 0, col + (size_t)t * m->K, NULL };
            pthread_create(&th[t], NULL, kd_patch_part, &jb[t]);
        }
        for (int t = 0; t < KD_BAKE_TH; t++) pthread_join(th[t], NULL);
        for (int k = 0; k < m->K; k++) {
            double s = 0.0;
            for (int t = 0; t < KD_BAKE_TH; t++) s += col[(size_t)t * m->K + k];
            cn[k] = (float)(sqrt(s) + 1.1920929e-7);
        }
    }
    for (int t = 0; t < KD_BAKE_TH; t++) {
        jb[t] = (KdPJob){ p, m, m->N * t / KD_BAKE_TH, m->N * (t + 1) / KD_BAKE_TH, 1, NULL, cn };
        pthread_create(&th[t], NULL, kd_patch_part, &jb[t]);
    }
    for (int t = 0; t < KD_BAKE_TH; t++) pthread_join(th[t], NULL);
    free(col); free(cn);
    return 0;
}

/* Exact joint DoRA baking for Klein single-block to_out / linear2 = [W_o (D,D) | W_d (D,3D)].
 * Computes true 4D-wide row norms (axis=0) or per-column norms (axis=1) across both halves. */
typedef struct {
    const KdPatch *po, *pd;
    const KdMat *mo, *md;
    const float *mag;
    int maxis;
    float st;
    int n0, n1, pass;
    double *col;
    const float *cn;
} KdJointODJob;

static void *kd_joint_od_part(void *v) {
    KdJointODJob *j = (KdJointODJob *)v;
    const int Ko = j->mo->K, Kd = j->md->K, Ktot = Ko + Kd;
    float *ro = (float *)malloc((size_t)Ko * 4), *wo = (float *)malloc((size_t)Ko * 4);
    float *rd = (float *)malloc((size_t)Kd * 4), *wd = (float *)malloc((size_t)Kd * 4);
    if (!ro || !wo || !rd || !wd) { free(ro); free(wo); free(rd); free(wd); return NULL; }
    for (int n = j->n0; n < j->n1; n++) {
        if (j->po->R || j->po->w1) kd_patch_row(j->po, n, Ko, ro); else memset(ro, 0, (size_t)Ko * 4);
        if (j->pd->R || j->pd->w1) kd_patch_row(j->pd, n, Kd, rd); else memset(rd, 0, (size_t)Kd * 4);
        for (int k = 0; k < Ko; k++) wo[k] = (float)j->mo->w[kd_mat_at(j->mo, n, k)];
        for (int k = 0; k < Kd; k++) wd[k] = (float)j->md->w[kd_mat_at(j->md, n, k)];
        if (j->pass == 0) {
            for (int k = 0; k < Ko; k++) { double c = (double)wo[k] + ro[k]; j->col[k] += c * c; }
            for (int k = 0; k < Kd; k++) { double c = (double)wd[k] + rd[k]; j->col[Ko + k] += c * c; }
            continue;
        }
        if (j->maxis == 0) {
            double s = 0.0;
            for (int k = 0; k < Ko; k++) s += (double)wo[k] * wo[k];
            for (int k = 0; k < Kd; k++) s += (double)wd[k] * wd[k];
            const float sc = j->mag[n] / (float)(sqrt(s) + 1.1920929e-7);
            for (int k = 0; k < Ko; k++) j->mo->w[kd_mat_at(j->mo, n, k)] = (__fp16)(wo[k] + j->st * ((wo[k] + ro[k]) * sc - wo[k]));
            for (int k = 0; k < Kd; k++) j->md->w[kd_mat_at(j->md, n, k)] = (__fp16)(wd[k] + j->st * ((wd[k] + rd[k]) * sc - wd[k]));
        } else {
            for (int k = 0; k < Ko; k++) j->mo->w[kd_mat_at(j->mo, n, k)] = (__fp16)(wo[k] + j->st * ((wo[k] + ro[k]) * j->mag[k] / j->cn[k] - wo[k]));
            for (int k = 0; k < Kd; k++) j->md->w[kd_mat_at(j->md, n, k)] = (__fp16)(wd[k] + j->st * ((wd[k] + rd[k]) * j->mag[Ko + k] / j->cn[Ko + k] - wd[k]));
        }
    }
    (void)Ktot;
    free(ro); free(wo); free(rd); free(wd);
    return NULL;
}

static int kd_joint_od_apply(const KdPatch *po, const KdPatch *pd, const KdMat *mo, const KdMat *md) {
    const float *mag = po->mag ? po->mag : pd->mag;
    const int maxis = po->mag ? po->maxis : pd->maxis;
    const float st = po->st;
    const int Ktot = mo->K + md->K;
    pthread_t th[KD_BAKE_TH];
    KdJointODJob jb[KD_BAKE_TH];
    double *col = NULL;
    float *cn = NULL;
    if (maxis == 1) {
        col = (double *)calloc((size_t)KD_BAKE_TH * (size_t)Ktot, sizeof(double));
        cn = (float *)malloc((size_t)Ktot * 4);
        if (!col || !cn) { free(col); free(cn); return -3; }
        for (int t = 0; t < KD_BAKE_TH; t++) {
            jb[t] = (KdJointODJob){ po, pd, mo, md, mag, maxis, st, mo->N * t / KD_BAKE_TH, mo->N * (t + 1) / KD_BAKE_TH, 0, col + (size_t)t * Ktot, NULL };
            pthread_create(&th[t], NULL, kd_joint_od_part, &jb[t]);
        }
        for (int t = 0; t < KD_BAKE_TH; t++) pthread_join(th[t], NULL);
        for (int k = 0; k < Ktot; k++) {
            double s = 0.0;
            for (int t = 0; t < KD_BAKE_TH; t++) s += col[(size_t)t * Ktot + k];
            cn[k] = (float)(sqrt(s) + 1.1920929e-7);
        }
    }
    for (int t = 0; t < KD_BAKE_TH; t++) {
        jb[t] = (KdJointODJob){ po, pd, mo, md, mag, maxis, st, mo->N * t / KD_BAKE_TH, mo->N * (t + 1) / KD_BAKE_TH, 1, NULL, cn };
        pthread_create(&th[t], NULL, kd_joint_od_part, &jb[t]);
    }
    for (int t = 0; t < KD_BAKE_TH; t++) pthread_join(th[t], NULL);
    free(col); free(cn);
    return 0;
}

/* ---------------- LoraSet Parsing & Strict Validation ---------------- */
typedef struct { char dir[512]; float st; } KdSetLib;

static int kd_ends_with(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

/* Verify that a LoRA folder is readable and contains no unsupported adapter types (never silently ignore!). */
static int kd_validate_lora_dir(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) { LOGE("lbake cannot open LoRA dir: %s", dir); return -4; }
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const char *nm = de->d_name;
        if (nm[0] == '.') continue;
        if (kd_ends_with(nm, ".hada.f16") || kd_ends_with(nm, ".hada.f32") ||
            kd_ends_with(nm, ".diff.f16") || kd_ends_with(nm, ".diff.f32") ||
            kd_ends_with(nm, ".oft.f32")  || kd_ends_with(nm, ".boft.f32")) {
            LOGE("lbake unsupported adapter file in %s: %s", dir, nm);
            closedir(dp);
            return -8;
        }
    }
    closedir(dp);
    return 0;
}

static int kd_read_set(const char *set, KdSetLib *libs, int max) {
    FILE *f = fopen(set, "r");
    if (!f) return -4;
    char line[700];
    int n = 0;
    while (n < max && fgets(line, sizeof(line), f)) {
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = 0;
        if (!line[0]) continue;
        snprintf(libs[n].dir, sizeof(libs[n].dir), "%s", line);
        libs[n].st = (float)atof(tab + 1);
        int vr = kd_validate_lora_dir(libs[n].dir);
        if (vr < 0) { fclose(f); return vr; }
        n++;
    }
    fclose(f);
    return n;
}

static int kd_set_has(const KdSetLib *libs, int nl, const char *prefix) {
    static const char *const ext[4] = { "A.f16", "B.f16", "lokr.f32", "dora.f32" };
    for (int l = 0; l < nl; l++) {
        for (int e = 0; e < 4; e++) {
            char p[768];
            snprintf(p, sizeof(p), "%s/%s.%s", libs[l].dir, prefix, ext[e]);
            if (access(p, R_OK) == 0) return 1;
        }
    }
    return 0;
}

static int kd_bake_mat(const KdSetLib *libs, int nl, const char *prefix, const KdMat *m) {
    int used = 0;
    for (int l = 0; l < nl; l++) {
        KdPatch p;
        int lr = kd_patch_load_ex(libs[l].dir, prefix, m->K, m->N, libs[l].st, 0, &p);
        if (lr < 0) { kd_patch_free(&p); return lr; }
        if (lr > 0) {
            int ar = kd_patch_apply(&p, m);
            kd_patch_free(&p);
            if (ar < 0) return ar;
            used++;
        } else {
            kd_patch_free(&p);
        }
    }
    return used;
}

static int kd_link_or_copy_hint(const char *base, const char *out, const char *name) {
    char s[640], d[640];
    snprintf(s, sizeof(s), "%s/%s", base, name);
    snprintf(d, sizeof(d), "%s/%s", out, name);
    unlink(d);
    return (link(s, d) == 0 || symlink(s, d) == 0) ? 1 : 0;
}

static int kd_write_format_txt(const char *out, int fmt) {
    if (!fmt) return 0;
    char p[640];
    snprintf(p, sizeof(p), "%s/format.txt", out);
    const char *txt = (fmt == 1) ? "q8\n" : "q4\n";
    return kd_write_file_atomic(p, txt, strlen(txt)) == 0 ? 0 : -2;
}

/* ---------------- 1. Anima Block Baker (exact parity with lbake.inc) ---------------- */
static int kd_anima_bake_set(const char *base, const char *set, const char *out, int nb) {
    enum { AD = 2048, ACD = 1024, AF = 8192 };
    static const char *const LKEY[10] = { "sa_q", "sa_k", "sa_v", "sa_o", "ca_q", "ca_k", "ca_v", "ca_o", "mlp1", "mlp2" };
    static const int LIN[10]  = { AD, AD, AD, AD, AD, ACD, ACD, AD, AD, AF };
    static const int LOUT[10] = { AD, AD, AD, AD, AD, AD,  AD,  AD, AF, AD };

    KdSetLib libs[16];
    const int nl = kd_read_set(set, libs, 16);
    if (nl < 0) return nl;

    const int fmt = kd_fmt_of(base);
    if (fmt == 3) {
        LOGE("lbake anima: i8 base weights (format=3) are not supported for baking");
        return -5;
    }

    size_t msz[10], nW = 0;
    for (int m = 0; m < 10; m++) { msz[m] = (size_t)LIN[m] * (size_t)LOUT[m]; nW += msz[m]; }
    __fp16 *w = (__fp16 *)malloc(nW * 2);
    if (!w) return -3;

    int err = kd_write_format_txt(out, fmt);
    int used = 0;
    atomic_store(&g_kd_bake_done, 0);

    for (int i = 0; i < nb && !err; i++) {
        char n[96], pre[160];
        snprintf(n, sizeof(n), "weights_b%d.f16", i);
        int any = 0;
        for (int m = 0; m < 10 && !any; m++) {
            snprintf(pre, sizeof(pre), "b%d_%s", i, LKEY[m]);
            any = kd_set_has(libs, nl, pre);
        }
        if (!any) {
            if (kd_link_or_copy_hint(base, out, n)) {
                atomic_store(&g_kd_bake_done, i + 1);
                continue;
            }
        }
        if (kd_read_block16(base, n, w, msz, 10, fmt) != 0) { err = -1; break; }
        size_t off = 0;
        for (int m = 0; m < 10 && !err; m++) {
            KdMat mt = { w + off, LIN[m], LOUT[m], 0, 1 };
            snprintf(pre, sizeof(pre), "b%d_%s", i, LKEY[m]);
            int br = kd_bake_mat(libs, nl, pre, &mt);
            if (br < 0) { err = br; break; }
            if (br > 0) used++;
            off += msz[m];
        }
        if (!err && kd_write_block16(out, n, w, msz, 10, fmt) != 0) err = -2;
        atomic_store(&g_kd_bake_done, i + 1);
    }
    free(w);

    /* Anima's output layer (final.f16, W^T [D x 64] in HMX FP16 layout) when a LoRA changes final_layer.linear */
    if (!err && kd_set_has(libs, nl, "final")) {
        const size_t fsz = (size_t)AD * 64;
        __fp16 *fw = (__fp16 *)malloc(fsz * 2);
        if (!fw) return -3;
        char fp[640];
        snprintf(fp, sizeof(fp), "%s/final.f16", base);
        if (read_exact(fp, fw, fsz * 2) != 0) {
            err = -1;
        } else {
            KdMat mt = { fw, AD, 64, 0, 1 };
            int br = kd_bake_mat(libs, nl, "final", &mt);
            if (br < 0) err = br;
            else {
                if (br > 0) used++;
                char op[640];
                snprintf(op, sizeof(op), "%s/final.f16", out);
                if (kd_write_file_atomic(op, fw, fsz * 2) != 0) err = -2;
            }
        }
        free(fw);
    }

    if (!err) LOGI("lbake anima: %d LoRAs, %d Linears baked across %d blocks (fmt=%d)", nl, used, nb, fmt);
    return err ? err : used;
}

/* ---------------- 2. FLUX.2 Klein Block Baker (Double + Single, Q/K headperm, 3-split down, joint o|d DoRA) ---------------- */
static int kd_klein_bake_set(const char *base, const char *set, const char *out, int nb_in) {
    int nd = 5, ns = 20, kD = 3072;
    {
        char kp[640];
        snprintf(kp, sizeof(kp), "%s/klein.txt", base);
        FILE *kf = fopen(kp, "r");
        if (!kf) return -1;
        int got = fscanf(kf, "klein %d %d %d", &nd, &ns, &kD);
        fclose(kf);
        if (got < 2 || nd < 0 || ns < 0 || kD <= 0 || (kD % 256) != 0) return -1;
    }
    const int nb = (nb_in > 0) ? nb_in : (nd + ns);

    KdSetLib libs[16];
    const int nl = kd_read_set(set, libs, 16);
    if (nl < 0) return nl;

    const int fmt = kd_fmt_of(base);
    if (fmt == 3) {
        LOGE("lbake klein: i8 base weights (format=3) are not supported for baking");
        return -5;
    }

    static const char mn[7] = { 'q', 'k', 'v', 'o', 'g', 'u', 'd' };
    const int K7[7] = { kD, kD, kD, kD, kD, kD, 3 * kD };
    const int N7[7] = { kD, kD, kD, kD, 3 * kD, 3 * kD, kD };
    const int H7[7] = { kD / 128, kD / 128, 0, 0, 0, 0, 0 };
    const int KS7[7] = { 1, 1, 1, 1, 1, 1, 3 };

    /* Stored HMX matrix sizes per stream (9 matrices: q, k, v, o [D,D]; g, u [3D,D]; d0, d1, d2 [D,D]) */
    size_t smsz[9];
    size_t stream_vals = 0;
    for (int m = 0; m < 4; m++) smsz[m] = (size_t)kD * (size_t)kD;
    smsz[4] = (size_t)3 * (size_t)kD * (size_t)kD;
    smsz[5] = (size_t)3 * (size_t)kD * (size_t)kD;
    for (int q = 0; q < 3; q++) smsz[6 + q] = (size_t)kD * (size_t)kD;
    for (int m = 0; m < 9; m++) stream_vals += smsz[m];

    size_t dmsz[18];
    for (int s = 0; s < 2; s++) for (int m = 0; m < 9; m++) dmsz[s * 9 + m] = smsz[m];

    __fp16 *w = (__fp16 *)malloc(stream_vals * 2 * 2); /* holds up to 2 streams (double block) */
    if (!w) return -3;

    int err = kd_write_format_txt(out, fmt);
    int used = 0;
    atomic_store(&g_kd_bake_done, 0);

    for (int i = 0; i < nb && !err; i++) {
        char n[96], pre[160];
        snprintf(n, sizeof(n), "weights_b%d.f16", i);
        const int is_dbl = (i < nd);
        const int nstr = is_dbl ? 2 : 1;
        const int nmat = nstr * 9;
        const size_t *msz = is_dbl ? dmsz : smsz;

        int any = 0;
        for (int s = 0; s < nstr && !any; s++) {
            for (int m = 0; m < 7 && !any; m++) {
                if (is_dbl) snprintf(pre, sizeof(pre), "kb.d%d.%d.%c", i, s, mn[m]);
                else snprintf(pre, sizeof(pre), "kb.s%d.%c", i - nd, mn[m]);
                any = kd_set_has(libs, nl, pre);
            }
        }
        if (!any) {
            if (kd_link_or_copy_hint(base, out, n)) {
                atomic_store(&g_kd_bake_done, i + 1);
                continue;
            }
        }

        if (kd_read_block16(base, n, w, msz, nmat, fmt) != 0) { err = -1; break; }

        if (is_dbl) {
            for (int s = 0; s < 2 && !err; s++) {
                size_t off = (size_t)s * stream_vals;
                for (int m = 0; m < 7 && !err; m++) {
                    KdMat mt = { w + off, K7[m], N7[m], H7[m], KS7[m] };
                    snprintf(pre, sizeof(pre), "kb.d%d.%d.%c", i, s, mn[m]);
                    int br = kd_bake_mat(libs, nl, pre, &mt);
                    if (br < 0) { err = br; break; }
                    if (br > 0) used++;
                    off += (size_t)K7[m] * (size_t)N7[m];
                }
            }
        } else {
            const int si = i - nd;
            /* Check whether any LoRA uses DoRA on single-block fused to_out/linear2 ([o | d]) */
            int has_od_dora = 0;
            for (int l = 0; l < nl && !has_od_dora; l++) {
                char dp[768];
                snprintf(dp, sizeof(dp), "%s/kb.s%d.o.dora.f32", libs[l].dir, si);
                if (access(dp, R_OK) == 0) has_od_dora = 1;
                snprintf(dp, sizeof(dp), "%s/kb.s%d.d.dora.f32", libs[l].dir, si);
                if (access(dp, R_OK) == 0) has_od_dora = 1;
            }

            /* Matrix offsets inside single-block buffer w:
             * 0:q (0), 1:k (D*D), 2:v (2*D*D), 3:o (3*D*D), 4:g (4*D*D), 5:u (7*D*D), 6:d (10*D*D) */
            const size_t dd = (size_t)kD * (size_t)kD;
            const size_t offs[7] = { 0, dd, 2 * dd, 3 * dd, 4 * dd, 7 * dd, 10 * dd };

            for (int m = 0; m < 7 && !err; m++) {
                if (has_od_dora && (m == 3 || m == 6)) continue;
                KdMat mt = { w + offs[m], K7[m], N7[m], H7[m], KS7[m] };
                snprintf(pre, sizeof(pre), "kb.s%d.%c", si, mn[m]);
                int br = kd_bake_mat(libs, nl, pre, &mt);
                if (br < 0) { err = br; break; }
                if (br > 0) used++;
            }

            if (!err && has_od_dora) {
                KdMat mo = { w + offs[3], kD, kD, 0, 1 };
                KdMat md = { w + offs[6], 3 * kD, kD, 0, 3 };
                int o_used = 0, d_used = 0;
                char po_name[160], pd_name[160];
                snprintf(po_name, sizeof(po_name), "kb.s%d.o", si);
                snprintf(pd_name, sizeof(pd_name), "kb.s%d.d", si);
                for (int l = 0; l < nl && !err; l++) {
                    KdPatch po, pd;
                    int lo = kd_patch_load_ex(libs[l].dir, po_name, kD, kD, libs[l].st, 4 * kD, &po);
                    if (lo < 0) { kd_patch_free(&po); err = lo; break; }
                    int ld = kd_patch_load_ex(libs[l].dir, pd_name, 3 * kD, kD, libs[l].st, 4 * kD, &pd);
                    if (ld < 0) { kd_patch_free(&po); kd_patch_free(&pd); err = ld; break; }
                    if (lo > 0 || ld > 0) {
                        if (po.mag || pd.mag) {
                            err = kd_joint_od_apply(&po, &pd, &mo, &md);
                            if (lo > 0) o_used = 1;
                            if (ld > 0) d_used = 1;
                        } else {
                            if (lo > 0) { err = kd_patch_apply(&po, &mo); o_used = 1; }
                            if (!err && ld > 0) { err = kd_patch_apply(&pd, &md); d_used = 1; }
                        }
                    }
                    kd_patch_free(&po);
                    kd_patch_free(&pd);
                }
                if (!err) used += o_used + d_used;
            }
        }

        if (!err && kd_write_block16(out, n, w, msz, nmat, fmt) != 0) err = -2;
        atomic_store(&g_kd_bake_done, i + 1);
    }

    free(w);
    if (!err) LOGI("lbake klein: %d LoRAs, %d Linears baked across %d blocks (nd=%d ns=%d D=%d fmt=%d)", nl, used, nb, nd, ns, kD, fmt);
    return err ? err : used;
}

/* Unified dispatcher: auto-detects Klein (klein.txt) vs Anima */
static int kd_bake_set_impl(const char *base, const char *set, const char *out, int nb) {
    char kp[640];
    snprintf(kp, sizeof(kp), "%s/klein.txt", base);
    if (access(kp, R_OK) == 0) return kd_klein_bake_set(base, set, out, nb);
    return kd_anima_bake_set(base, set, out, nb);
}

/* ---------------- 3. JNI Exports for DEngine ---------------- */
JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nBakeSet(
    JNIEnv *env, jclass cls, jstring jbase, jstring jset, jstring jout, jint nb
) {
    (void)cls;
    const char *base = (*env)->GetStringUTFChars(env, jbase, NULL);
    const char *set  = (*env)->GetStringUTFChars(env, jset, NULL);
    const char *out  = (*env)->GetStringUTFChars(env, jout, NULL);
    int r = kd_bake_set_impl(base, set, out, nb);
    (*env)->ReleaseStringUTFChars(env, jbase, base);
    (*env)->ReleaseStringUTFChars(env, jset, set);
    (*env)->ReleaseStringUTFChars(env, jout, out);
    return r;
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nBakeProgress(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    return atomic_load(&g_kd_bake_done);
}

#endif /* KD_LBAKE_INC */
