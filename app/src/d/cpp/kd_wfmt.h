/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_wfmt.h -- Weight format helpers (fp16 / q8 / q4 / i8) for Metheus-D.
 * Unpacks block-tiled weight files into standard row-major [N, K] fp16 or fp32.
 */
#ifndef KD_WFMT_H
#define KD_WFMT_H

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t kd_f2h(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
static inline float kd_h2f(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static int kd_fmt_of(const char *dir) {
    char p[640], b[8] = {0};
    snprintf(p, sizeof(p), "%s/format.txt", dir);
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    size_t n = fread(b, 1, 7, f);
    fclose(f);
    (void)n;
    if (strncmp(b, "q8", 2) == 0) return 1;
    if (strncmp(b, "q4", 2) == 0) return 2;
    if (strncmp(b, "i8", 2) == 0) return 3;
    return 0;
}

static inline size_t kd_wbytes(size_t n, int fmt) {
    if (fmt == 1 || fmt == 3) return n + n / 16;
    if (fmt == 2) return n / 2 + n / 16;
    return n * 2;
}

/* Rudin-Shapiro signs for i8 FWHT-32 inverse transform */
static const float KD_I8_RS32[32] = {
     1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
     1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,
     1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
    -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,
};

/* One group of 64 rows of an fp16 matrix [N, K], K / 32 tiles a 32 rows, into row-major fp16 [64, K]: a tile holds 16 lines of 32 pairs, pair c of line p being
 * values 2 p and 2 p + 1 of row c */
static void kd_untile_group(const uint8_t *raw, uint16_t *dst, int K) {
    const int kb = K / 32;
    for (int h = 0; h < 2; h++) for (int kt = 0; kt < kb; kt++) {
        const uint32_t *s = (const uint32_t *)raw + (size_t)(h * kb + kt) * 512;
        uint16_t *d = dst + (size_t)h * 32 * K + kt * 32;
        for (int c = 0; c < 32; c += 4) for (int p = 0; p < 16; p += 4) {
            const uint32x4_t a = vld1q_u32(s + p * 32 + c), b = vld1q_u32(s + (p + 1) * 32 + c), e = vld1q_u32(s + (p + 2) * 32 + c), f = vld1q_u32(s + (p + 3) * 32 + c);
            const uint32x4_t ab0 = vtrn1q_u32(a, b), ab1 = vtrn2q_u32(a, b), ef0 = vtrn1q_u32(e, f), ef1 = vtrn2q_u32(e, f);
            uint16_t *o = d + (size_t)c * K + p * 2;
            vst1q_u16(o, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(ab0), vreinterpretq_u64_u32(ef0))));
            vst1q_u16(o + K, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(ab1), vreinterpretq_u64_u32(ef1))));
            vst1q_u16(o + 2 * (size_t)K, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(ab0), vreinterpretq_u64_u32(ef0))));
            vst1q_u16(o + 3 * (size_t)K, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(ab1), vreinterpretq_u64_u32(ef1))));
        }
    }
}

/* Unpack 64-row group g (rows [g*64 .. g*64+63]) of a [N, K] matrix into row-major fp16 [64, K]. */
static void kd_unpack_group_f16(const uint8_t *raw, uint16_t *dst64, int N, int K, int g, int fmt) {
    const int kb = K / 32;
    const size_t total = (size_t)N * K;
    if (fmt == 0) {
        kd_untile_group(raw + (size_t)g * kb * 4096, dst64, K);
    } else if (fmt == 1) {
        const int8_t *qsrc = (const int8_t *)raw;
        const uint16_t *scales = (const uint16_t *)(raw + total);
        for (int h = 0; h < 2; h++) {
            const size_t b0 = (size_t)(g * 2 + h) * kb;
            for (int kt = 0; kt < kb; kt++) {
                const size_t b = b0 + (size_t)kt;
                const int8_t *blk = qsrc + b * 1024;
                const uint16_t *sc = scales + b * 32;
                for (int c = 0; c < 32; c++) {
                    const float s = kd_h2f(sc[c]);
                    uint16_t *r = dst64 + (size_t)(h * 32 + c) * K + kt * 32;
                    const int8_t *bc = blk + 2 * c;
                    for (int kk = 0; kk < 32; kk += 2) {
                        r[kk]     = kd_f2h((float)bc[32 * kk] * s);
                        r[kk + 1] = kd_f2h((float)bc[32 * kk + 1] * s);
                    }
                }
            }
        }
    } else if (fmt == 2) {
        const uint16_t *scales = (const uint16_t *)(raw + total / 2);
        for (int h = 0; h < 2; h++) {
            const size_t b0 = (size_t)(g * 2 + h) * kb;
            for (int kt = 0; kt < kb; kt++) {
                const size_t b = b0 + (size_t)kt;
                const uint8_t *blk = raw + b * 512;
                const uint16_t *sc = scales + b * 32;
                for (int c = 0; c < 32; c++) {
                    const float s = kd_h2f(sc[c]);
                    uint16_t *r = dst64 + (size_t)(h * 32 + c) * K + kt * 32;
                    for (int kk = 0; kk < 32; kk++) {
                        const int e = 32 * (kk & ~1) + 2 * c + (kk & 1);
                        const int k4 = e >> 8, i4 = e & 255;
                        const uint8_t v = blk[k4 * 128 + (i4 & 127)];
                        const int q = (i4 < 128 ? (v & 15) : (v >> 4)) - 8;
                        r[kk] = kd_f2h((float)q * s);
                    }
                }
            }
        }
    } else if (fmt == 3) {
        const uint32_t *meta = (const uint32_t *)(raw + total);
        const float *cs_raw = (const float *)(meta + (size_t)g * kb * 32);
        for (int h = 0; h < 2; h++) {
            for (int kt = 0; kt < kb; kt++) {
                const int8_t *blk_s8 = (const int8_t *)(raw + ((size_t)(g * kb + kt) * 2 + h) * 1024);
                for (int c = 0; c < 32; c++) {
                    const float d = cs_raw[h * 32 + c];
                    float v[32];
                    for (int kk = 0; kk < 32; kk++)
                        v[kk] = (float)blk_s8[128 * (kk >> 2) + 4 * c + (kk & 3)] * d;
                    for (int len = 1; len < 32; len <<= 1) {
                        for (int i = 0; i < 32; i += len * 2) {
                            for (int j = 0; j < len; j++) {
                                float a = v[i + j], b = v[i + j + len];
                                v[i + j] = a + b;
                                v[i + j + len] = a - b;
                            }
                        }
                    }
                    uint16_t *r = dst64 + (size_t)(h * 32 + c) * K + kt * 32;
                    for (int kk = 0; kk < 32; kk++)
                        r[kk] = kd_f2h(v[kk] * 0.25f * KD_I8_RS32[kk]);
                }
            }
        }
    }
}

/* Unpack 64-row group g (rows [g*64 .. g*64+63]) of a [N, K] matrix into row-major fp32 [64, K]. */
static void kd_unpack_group_f32(const uint8_t *raw, float *dst64, int N, int K, int g, int fmt) {
    const int kb = K / 32;
    const size_t total = (size_t)N * K;
    if (fmt == 0) {
        const uint16_t *src = (const uint16_t *)raw;
        for (int h = 0; h < 2; h++) {
            const uint16_t *base = src + (size_t)(g * 2 + h) * kb * 1024;
            for (int c = 0; c < 32; c++) {
                float *row = dst64 + (size_t)(h * 32 + c) * K;
                const uint16_t *sc = base + 2 * c;
                for (int kt = 0; kt < kb; kt++) {
                    const uint16_t *blk = sc + (size_t)kt * 1024;
                    float *r = row + kt * 32;
                    for (int kk = 0; kk < 32; kk += 2) {
                        r[kk]     = kd_h2f(blk[32 * kk]);
                        r[kk + 1] = kd_h2f(blk[32 * kk + 1]);
                    }
                }
            }
        }
    } else if (fmt == 1) {
        const int8_t *qsrc = (const int8_t *)raw;
        const uint16_t *scales = (const uint16_t *)(raw + total);
        for (int h = 0; h < 2; h++) {
            const size_t b0 = (size_t)(g * 2 + h) * kb;
            for (int kt = 0; kt < kb; kt++) {
                const size_t b = b0 + (size_t)kt;
                const int8_t *blk = qsrc + b * 1024;
                const uint16_t *sc = scales + b * 32;
                for (int c = 0; c < 32; c++) {
                    const float s = kd_h2f(sc[c]);
                    float *r = dst64 + (size_t)(h * 32 + c) * K + kt * 32;
                    const int8_t *bc = blk + 2 * c;
                    for (int kk = 0; kk < 32; kk += 2) {
                        r[kk]     = (float)bc[32 * kk] * s;
                        r[kk + 1] = (float)bc[32 * kk + 1] * s;
                    }
                }
            }
        }
    } else if (fmt == 2) {
        const uint16_t *scales = (const uint16_t *)(raw + total / 2);
        for (int h = 0; h < 2; h++) {
            const size_t b0 = (size_t)(g * 2 + h) * kb;
            for (int kt = 0; kt < kb; kt++) {
                const size_t b = b0 + (size_t)kt;
                const uint8_t *blk = raw + b * 512;
                const uint16_t *sc = scales + b * 32;
                for (int c = 0; c < 32; c++) {
                    const float s = kd_h2f(sc[c]);
                    float *r = dst64 + (size_t)(h * 32 + c) * K + kt * 32;
                    for (int kk = 0; kk < 32; kk++) {
                        const int e = 32 * (kk & ~1) + 2 * c + (kk & 1);
                        const int k4 = e >> 8, i4 = e & 255;
                        const uint8_t v = blk[k4 * 128 + (i4 & 127)];
                        const int q = (i4 < 128 ? (v & 15) : (v >> 4)) - 8;
                        r[kk] = (float)q * s;
                    }
                }
            }
        }
    } else if (fmt == 3) {
        const uint32_t *meta = (const uint32_t *)(raw + total);
        const float *cs_raw = (const float *)(meta + (size_t)g * kb * 32);
        for (int h = 0; h < 2; h++) {
            for (int kt = 0; kt < kb; kt++) {
                const int8_t *blk_s8 = (const int8_t *)(raw + ((size_t)(g * kb + kt) * 2 + h) * 1024);
                for (int c = 0; c < 32; c++) {
                    const float d = cs_raw[h * 32 + c];
                    float v[32];
                    for (int kk = 0; kk < 32; kk++)
                        v[kk] = (float)blk_s8[128 * (kk >> 2) + 4 * c + (kk & 3)] * d;
                    for (int len = 1; len < 32; len <<= 1) {
                        for (int i = 0; i < 32; i += len * 2) {
                            for (int j = 0; j < len; j++) {
                                float a = v[i + j], b = v[i + j + len];
                                v[i + j] = a + b;
                                v[i + j + len] = a - b;
                            }
                        }
                    }
                    float *r = dst64 + (size_t)(h * 32 + c) * K + kt * 32;
                    for (int kk = 0; kk < 32; kk++)
                        r[kk] = v[kk] * 0.25f * KD_I8_RS32[kk];
                }
            }
        }
    }
}

typedef struct {
    const uint8_t *raw;
    uint16_t *dst;
    int N, K, fmt, g0, g1;
} KdUnpackJob;

static void *kd_unpack_worker(void *a_) {
    const KdUnpackJob *j = (const KdUnpackJob *)a_;
    for (int g = j->g0; g < j->g1; g++) {
        kd_unpack_group_f16(j->raw, j->dst + (size_t)g * 64 * j->K, j->N, j->K, g, j->fmt);
    }
    return NULL;
}

static void kd_unpack_mat_f16_mt(const uint8_t *raw, uint16_t *dst, int N, int K, int fmt) {
    const int ng = N / 64;
    if (ng < 4) {
        for (int g = 0; g < ng; g++) kd_unpack_group_f16(raw, dst + (size_t)g * 64 * K, N, K, g, fmt);
        return;
    }
    enum { NT = 4 };
    pthread_t th[NT];
    KdUnpackJob jb[NT];
    int st[NT];
    for (int t = 0; t < NT; t++) {
        jb[t] = (KdUnpackJob){ raw, dst, N, K, fmt, ng * t / NT, ng * (t + 1) / NT };
        st[t] = t && !pthread_create(&th[t], NULL, kd_unpack_worker, &jb[t]);
        if (t && !st[t]) kd_unpack_worker(&jb[t]);
    }
    kd_unpack_worker(&jb[0]);
    for (int t = 1; t < NT; t++) if (st[t]) pthread_join(th[t], NULL);
}

#endif /* KD_WFMT_H */
