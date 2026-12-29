/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_engine.c -- Metheus-D Anima DiT engine on MediaTek APU (MDLA).
 *
 * Design (v4):
 *   - Opens the device's own libneuronusdk_adapter*.mtk.so at run time using standard Android NDK
 *     <android/NeuralNetworksTypes.h> enums and NNAPI-shaped C declarations (following Google LiteRT
 *     litert/vendors/mediatek/neuron_adapter_api.cc, Apache-2.0). No MediaTek headers or binaries are used.
 *   - 1 compiled FP16 MDLA graph (dynamic weights, L1-SRAM tiled: MLP F=4, SA nh=16/nq=4, CA nh=16/nq=1)
 *     serves ALL 28 blocks (~528 ms/blk = 14.9 s/step at T=4096, ~456 ms/blk = 12.8 s/step at T=3072 on 9300+).
 *   - FP16 overflow-free LayerNorm & Q/K RMSNorm via ANEURALNETWORKS_L2_NORMALIZATION (0.11% relL2 vs FP32 across 28 blocks).
 *   - Automatic exact T=kvalid NO-MASK graph caching (<dir>/kd_anima_t<T>_c<C>[_m]_v4.bin, ~470 KB, restored in ~150 ms).
 *   - Double-buffered AHardwareBuffer zero-copy weights (2 x 13 buffers <= 24 MB each = 240 MB total DMA):
 *     background pthread reads & unpacks weights_b<i+1>.f16 into slot (i+1)&1 while MDLA computes block i.
 *   - Ping-pong AHardwareBuffer activation stream x[0]/x[1] (16 MB each): zero CPU copy between blocks.
 *   - CPU 4-thread embed ([T,68] @ W_emb^T) and final (FP32 LayerNorm + [T,2048] @ W_fin^T).
 */
#include "kd_neuron.h"
#include "kd_wfmt.h"
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <errno.h>
#include <dirent.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <jni.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "KromaD", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "KromaD", __VA_ARGS__)

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static inline uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static inline float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }

static long long read_mem_avail_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[128];
    long long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %lld", &kb) == 1) break;
    }
    fclose(f);
    return kb >= 0 ? kb / 1024 : -1;
}

static long long read_rss_mb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[128];
    long long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmRSS: %lld", &kb) == 1) break;
    }
    fclose(f);
    return kb >= 0 ? kb / 1024 : -1;
}

static uint64_t hash_f32(const float *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const uint32_t *u = (const uint32_t *)p;
    size_t step = n > 65536 ? n / 16384 : 1;
    for (size_t i = 0; i < n; i += step) {
        h ^= (uint64_t)u[i];
        h *= 1099511628211ULL;
    }
    return h ^ (uint64_t)n;
}

/* Invert kconv.c HMX layout -> standard row-major [N, K] fp16 */
static void unpack_hmx_fp16(const uint16_t *src, uint16_t *dst, int N, int K) {
    const int ng = N / 64, kb = K / 32;
    for (int g = 0; g < ng; g++) {
        for (int h = 0; h < 2; h++) {
            const uint16_t *base = src + (size_t)(g * 2 + h) * kb * 1024;
            for (int c = 0; c < 32; c++) {
                uint16_t *row = dst + (size_t)(g * 64 + h * 32 + c) * K;
                const uint16_t *sc = base + 2 * c;
                for (int k = 0; k < K; k++) {
                    row[k] = sc[(size_t)(k >> 5) * 1024 + 32 * ((k & 31) & ~1) + (k & 1)];
                }
            }
        }
    }
}

/* ---------------- AHardwareBuffer + NeuronMemory helper ---------------- */
typedef int (*CreateFromAHWB_t)(const AHardwareBuffer *, NeuronMemory **);

typedef struct {
    AHardwareBuffer *buf;
    NeuronMemory *mem;
    size_t bytes;
    void *map; int fd;      /* from the DMA heap instead of buf: where it is mapped, and its file */
    int cpu;                /* the CPU had it since the last run */
} AhwbMem;

#define KD_HEAP "/dev/dma_heap/mtk_mm-coherent"
static int g_heap = 0;      /* 1: the engine's buffers come from KD_HEAP */
static int kd_heap_alloc(NeuronAPI *api, AhwbMem *m, size_t bytes) {
    struct { uint64_t len; uint32_t fd, fd_flags; uint64_t heap_flags; } a = { (bytes + 4095) & ~4095ULL, 0, O_RDWR | O_CLOEXEC, 0 };
    if (!api->Memory_createFromFd) return -1;
    const int h = open(KD_HEAP, O_RDONLY | O_CLOEXEC);
    if (h < 0) return -1;
    const int r = ioctl(h, _IOWR('H', 0, a), &a);
    close(h);
    if (r < 0) return -1;
    void *map = mmap(NULL, a.len, PROT_READ | PROT_WRITE, MAP_SHARED, (int)a.fd, 0);
    if (map == MAP_FAILED) { close((int)a.fd); return -1; }
    if (api->Memory_createFromFd(a.len, PROT_READ | PROT_WRITE, (int)a.fd, 0, &m->mem) || !m->mem) { m->mem = NULL; munmap(map, a.len); close((int)a.fd); return -1; }
    m->map = map; m->fd = (int)a.fd;
    return 0;
}
static int ahwb_alloc(NeuronAPI *api, CreateFromAHWB_t createAHWB, AhwbMem *m, size_t bytes) {
    memset(m, 0, sizeof(*m));
    m->bytes = bytes;
    if (g_heap && kd_heap_alloc(api, m, bytes) == 0) return 0;
    if (!createAHWB) return -1;
    AHardwareBuffer_Desc desc = {0};
    desc.width = (uint32_t)bytes;
    desc.height = 1;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
    desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
    int r = AHardwareBuffer_allocate(&desc, &m->buf);
    if (r != 0 || !m->buf) return r ? r : -2;
    r = createAHWB(m->buf, &m->mem);
    if (r != 0 || !m->mem) { AHardwareBuffer_release(m->buf); m->buf = NULL; return r ? r : -3; }
    return 0;
}

static void ahwb_free(NeuronAPI *api, AhwbMem *m) {
    if (m->mem) api->Memory_free(m->mem);
    if (m->buf) AHardwareBuffer_release(m->buf);
    if (m->map) { munmap(m->map, (m->bytes + 4095) & ~4095ULL); close(m->fd); }
    memset(m, 0, sizeof(*m));
}

/* The buffer for the CPU, for usage */
static int kd_lock(AhwbMem *m, uint64_t usage, void **p) {
    m->cpu = 1;
    if (m->map) { *p = m->map; return 0; }
    return AHardwareBuffer_lock(m->buf, usage, -1, NULL, p);
}
static void kd_unlock(AhwbMem *m) { if (!m->map) AHardwareBuffer_unlock(m->buf, NULL); }

/* ---------------- Neuron Model Builder ---------------- */
typedef struct {
    NeuronAPI *api;
    NeuronModel *mdl;
    uint32_t next_id;
    int err;
    int n_ops;
    int cap_ops;
    int32_t *op_codes;
} MBuilder;

static void mb_init(MBuilder *b, NeuronAPI *api) {
    memset(b, 0, sizeof(*b));
    b->api = api;
    b->err = api->Model_create(&b->mdl);
}
static void mb_free_meta(MBuilder *b) {
    free(b->op_codes);
    b->op_codes = NULL;
    b->n_ops = 0;
    b->cap_ops = 0;
}
static const char *kd_nnapi_op_name(int32_t op) {
    switch (op) {
        case ANEURALNETWORKS_ADD: return "ADD";
        case ANEURALNETWORKS_SUB: return "SUB";
        case ANEURALNETWORKS_MUL: return "MUL";
        case ANEURALNETWORKS_CONV_2D: return "CONV_2D";
        case ANEURALNETWORKS_L2_NORMALIZATION: return "L2_NORMALIZATION";
        case ANEURALNETWORKS_LOGISTIC: return "LOGISTIC";
        case ANEURALNETWORKS_RESHAPE: return "RESHAPE";
        case ANEURALNETWORKS_SOFTMAX: return "SOFTMAX";
        case ANEURALNETWORKS_TANH: return "TANH";
        case ANEURALNETWORKS_MEAN: return "MEAN";
        case ANEURALNETWORKS_TRANSPOSE: return "TRANSPOSE";
        case ANEURALNETWORKS_CONCATENATION: return "CONCATENATION";
        case ANEURALNETWORKS_RSQRT: return "RSQRT";
        case ANEURALNETWORKS_SPLIT: return "SPLIT";
        case ANEURALNETWORKS_QUANTIZE: return "QUANTIZE";
        case ANEURALNETWORKS_DEQUANTIZE: return "DEQUANTIZE";
        case ANEURALNETWORKS_RESIZE_NEAREST_NEIGHBOR: return "RESIZE_NEAREST_NEIGHBOR";
        case ANEURALNETWORKS_BATCH_MATMUL: return "BATCH_MATMUL";
        default: return "OP_OTHER";
    }
}
static uint32_t mb_t(MBuilder *b, int32_t type, uint32_t nd, const uint32_t *dims) {
    if (b->err) return 0;
    NeuronOperandType t = { type, nd, dims, 0.f, 0 };
    b->err = b->api->Model_addOperand(b->mdl, &t);
    return b->next_id++;
}
static uint32_t mb_tq(MBuilder *b, int32_t type, uint32_t nd, const uint32_t *dims, float scale, int32_t zp) {
    if (b->err) return 0;
    NeuronOperandType t = { type, nd, dims, scale, zp };
    b->err = b->api->Model_addOperand(b->mdl, &t);
    return b->next_id++;
}
static uint32_t mb_f16_2d(MBuilder *b, uint32_t d0, uint32_t d1) { uint32_t d[2] = {d0, d1}; return mb_t(b, ANEURALNETWORKS_TENSOR_FLOAT16, 2, d); }
static uint32_t mb_f16_3d(MBuilder *b, uint32_t d0, uint32_t d1, uint32_t d2) { uint32_t d[3] = {d0, d1, d2}; return mb_t(b, ANEURALNETWORKS_TENSOR_FLOAT16, 3, d); }
static uint32_t mb_q8_2d(MBuilder *b, uint32_t d0, uint32_t d1, float sc) { uint32_t d[2] = {d0, d1}; return mb_tq(b, ANEURALNETWORKS_TENSOR_QUANT8_SYMM, 2, d, sc, 0); }
static uint32_t mb_q16_2d(MBuilder *b, uint32_t d0, uint32_t d1, float sc) { uint32_t d[2] = {d0, d1}; return mb_tq(b, ANEURALNETWORKS_TENSOR_QUANT16_SYMM, 2, d, sc, 0); }
static uint32_t mb_const_f16_s(MBuilder *b, float val, uint32_t nd) {
    uint32_t d[4] = {1, 1, 1, 1};
    uint32_t id = mb_t(b, ANEURALNETWORKS_TENSOR_FLOAT16, nd, d);
    uint16_t h = f2h(val);
    if (!b->err) b->err = b->api->Model_setOperandValue(b->mdl, (int32_t)id, &h, 2);
    return id;
}
static uint32_t mb_i32(MBuilder *b, int32_t v) {
    if (b->err) return 0;
    NeuronOperandType t = { ANEURALNETWORKS_INT32, 0, NULL, 0.f, 0 };
    uint32_t id = b->next_id++;
    b->err = b->api->Model_addOperand(b->mdl, &t);
    if (!b->err) b->err = b->api->Model_setOperandValue(b->mdl, (int32_t)id, &v, 4);
    return id;
}
static uint32_t mb_bool(MBuilder *b, uint8_t v) {
    if (b->err) return 0;
    NeuronOperandType t = { ANEURALNETWORKS_BOOL, 0, NULL, 0.f, 0 };
    uint32_t id = b->next_id++;
    b->err = b->api->Model_addOperand(b->mdl, &t);
    if (!b->err) b->err = b->api->Model_setOperandValue(b->mdl, (int32_t)id, &v, 1);
    return id;
}
static uint32_t mb_f16_scalar(MBuilder *b, float f) {
    if (b->err) return 0;
    NeuronOperandType t = { ANEURALNETWORKS_FLOAT16, 0, NULL, 0.f, 0 };
    uint32_t id = b->next_id++;
    uint16_t h = f2h(f);
    b->err = b->api->Model_addOperand(b->mdl, &t);
    if (!b->err) b->err = b->api->Model_setOperandValue(b->mdl, (int32_t)id, &h, 2);
    return id;
}
static uint32_t mb_i32_1d(MBuilder *b, const int32_t *vals, uint32_t n) {
    if (b->err) return 0;
    NeuronOperandType t = { ANEURALNETWORKS_TENSOR_INT32, 1, &n, 0.f, 0 };
    uint32_t id = b->next_id++;
    b->err = b->api->Model_addOperand(b->mdl, &t);
    if (!b->err) b->err = b->api->Model_setOperandValue(b->mdl, (int32_t)id, vals, (size_t)n * 4);
    return id;
}
static void mb_op(MBuilder *b, int32_t op, uint32_t ni, const uint32_t *ins, uint32_t no, const uint32_t *outs) {
    if (b->err) return;
    b->err = b->api->Model_addOperation(b->mdl, op, ni, ins, no, outs);
    if (!b->err) {
        if (b->n_ops >= b->cap_ops) {
            int ncap = b->cap_ops ? b->cap_ops * 2 : 128;
            int32_t *np = (int32_t *)realloc(b->op_codes, (size_t)ncap * sizeof(int32_t));
            if (np) { b->op_codes = np; b->cap_ops = ncap; }
        }
        if (b->n_ops < b->cap_ops) b->op_codes[b->n_ops] = op;
        b->n_ops++;
    }
}

static uint32_t op_bin2(MBuilder *b, int32_t op, uint32_t a, uint32_t c, uint32_t d0, uint32_t d1, uint32_t act) {
    uint32_t y = mb_f16_2d(b, d0, d1);
    uint32_t ins[3] = {a, c, act}, outs[1] = {y};
    mb_op(b, op, 3, ins, 1, outs);
    return y;
}
static uint32_t op_bin3(MBuilder *b, int32_t op, uint32_t a, uint32_t c, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t act) {
    uint32_t y = mb_f16_3d(b, d0, d1, d2);
    uint32_t ins[3] = {a, c, act}, outs[1] = {y};
    mb_op(b, op, 3, ins, 1, outs);
    return y;
}
static uint32_t op_bmm2(MBuilder *b, uint32_t x, uint32_t w, uint32_t M, uint32_t N, uint32_t f0, uint32_t t1) {
    uint32_t y = mb_f16_2d(b, M, N);
    uint32_t ins[4] = {x, w, f0, t1}, outs[1] = {y};
    mb_op(b, ANEURALNETWORKS_BATCH_MATMUL, 4, ins, 1, outs);
    return y;
}
static uint32_t op_quant16(MBuilder *b, uint32_t x_f16, uint32_t M, uint32_t K) {
    uint32_t q = mb_q16_2d(b, M, K, 128.0f / 32767.0f);
    uint32_t ins[1] = {x_f16}, outs[1] = {q};
    mb_op(b, ANEURALNETWORKS_QUANTIZE, 1, ins, 1, outs);
    return q;
}
static uint32_t op_bmm2_w8a16_raw(MBuilder *b, uint32_t x_q16, uint32_t w_q8, uint32_t M, uint32_t N, uint32_t f0, uint32_t t1) {
    uint32_t yq = mb_q16_2d(b, M, N, 1024.0f / 32767.0f);
    { uint32_t ins[4] = {x_q16, w_q8, f0, t1}, outs[1] = {yq}; mb_op(b, ANEURALNETWORKS_BATCH_MATMUL, 4, ins, 1, outs); }
    uint32_t yf = mb_f16_2d(b, M, N);
    { uint32_t ins[1] = {yq}, outs[1] = {yf}; mb_op(b, ANEURALNETWORKS_DEQUANTIZE, 1, ins, 1, outs); }
    return yf;
}
static uint32_t op_bmm2_w8a16(MBuilder *b, uint32_t x_q16, uint32_t w_q8, uint32_t w_sc, uint32_t M, uint32_t N, uint32_t act, uint32_t f0, uint32_t t1) {
    uint32_t yf = op_bmm2_w8a16_raw(b, x_q16, w_q8, M, N, f0, t1);
    return op_bin2(b, ANEURALNETWORKS_MUL, yf, w_sc, M, N, act);
}
static uint32_t op_bmm3(MBuilder *b, uint32_t x, uint32_t w, uint32_t B, uint32_t M, uint32_t N, uint32_t ax, uint32_t ay) {
    uint32_t y = mb_f16_3d(b, B, M, N);
    uint32_t ins[4] = {x, w, ax, ay}, outs[1] = {y};
    mb_op(b, ANEURALNETWORKS_BATCH_MATMUL, 4, ins, 1, outs);
    return y;
}

/* Read an integer knob from getenv(key) or <dir>/kd_env.txt ("KEY=VALUE" lines) */
static int kd_read_knob(const char *dir, const char *key, int def_val) {
    const char *ev = getenv(key);
    if (ev && ev[0]) return atoi(ev);
    if (dir && dir[0]) {
        char p[640], line[256];
        snprintf(p, sizeof(p), "%s/kd_env.txt", dir);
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
    }
    return def_val;
}

/* Query MDLA L1 SRAM size in KB with conservative 2048 KB fallback for unknown chips (existing 9300+..9500 report 7168 KB). */
static uint32_t kd_query_l1_kb(NeuronAPI *api, const char *dir) {
    int ov = kd_read_knob(dir, "KD_L1_KB", 0);
    if (ov >= 512 && ov <= 65536) {
        LOGI("L1 override via KD_L1_KB=%d KB", ov);
        return (uint32_t)ov;
    }
    uint32_t l1 = 0;
    if (api && api->getL1MemorySizeKb) api->getL1MemorySizeKb(&l1);
    if (l1 == 0) {
        l1 = 2048;
        LOGI("L1 query unavailable on %s -> conservative fallback %u KB", api ? api->mdla_tag : "?", l1);
    }
    return l1;
}

/* Ask MDLA device whether every operation in `mdl` is supported before compilation; logs exact unsupported op names. */
static int kd_check_model_supported(
    NeuronAPI *api, NeuronModel *mdl, const int32_t *op_codes, int n_ops, const char *graph_name
) {
    if (!api || !api->mdla || !mdl || n_ops <= 0 || !api->Model_getSupportedOperationsForDevices) return 0;
    bool *sup = (bool *)calloc((size_t)n_ops, sizeof(bool));
    if (!sup) return -12;
    const NeuronDevice *d = api->mdla;
    int r = api->Model_getSupportedOperationsForDevices(mdl, &d, 1, sup);
    if (r != 0) {
        LOGE("MDLA %s getSupportedOps failed on %s rc=%d (n_ops=%d)", graph_name, api->mdla_tag, r, n_ops);
        free(sup);
        return r;
    }
    int n_unsup = 0;
    char detail[384] = "";
    size_t off = 0;
    for (int i = 0; i < n_ops; i++) {
        if (!sup[i]) {
            n_unsup++;
            if (off + 36 < sizeof(detail)) {
                int32_t code = op_codes ? op_codes[i] : -1;
                off += (size_t)snprintf(detail + off, sizeof(detail) - off, "%s#%d:%s(%d)",
                                        n_unsup > 1 ? "," : "", i, kd_nnapi_op_name(code), code);
            }
        }
    }
    free(sup);
    if (n_unsup > 0) {
        LOGE("MDLA %s unsupported ops on %s: %d/%d [%s]", graph_name, api->mdla_tag, n_unsup, n_ops, detail);
        return -11;
    }
    return 0;
}

/* Verify that MDLA actually supports FP16 BATCH_MATMUL + ADD on-device (prevents silent CPU execution on non-FP16 chips). */
static int kd_probe_fp16_mdla(NeuronAPI *api, uint32_t l1_kb) {
    MBuilder b; mb_init(&b, api);
    uint32_t tx = mb_f16_2d(&b, 16, 64);
    uint32_t tw = mb_f16_2d(&b, 64, 64);
    uint32_t tb = mb_f16_2d(&b, 1, 64);
    uint32_t f0 = mb_bool(&b, 0), t1 = mb_bool(&b, 1), act = mb_i32(&b, ANEURALNETWORKS_FUSED_NONE);
    uint32_t ym = op_bmm2(&b, tx, tw, 16, 64, f0, t1);
    uint32_t yo = op_bin2(&b, ANEURALNETWORKS_ADD, ym, tb, 16, 64, act);
    uint32_t ins[3] = {tx, tw, tb}, outs[1] = {yo};
    api->Model_identifyInputsAndOutputs(b.mdl, 3, ins, 1, outs);
    int r = b.err ? b.err : api->Model_finish(b.mdl);
    if (r) {
        LOGE("MDLA FP16 probe: model finish rc=%d on %s", r, api->mdla_tag);
        if (b.mdl) api->Model_free(b.mdl);
        mb_free_meta(&b);
        return 0;
    }
    r = kd_check_model_supported(api, b.mdl, b.op_codes, b.n_ops, "fp16_probe");
    mb_free_meta(&b);
    if (r != 0) {
        LOGE("MDLA FP16 NOT supported on %s (ops rejected) -- aborting without CPU fallback", api->mdla_tag);
        api->Model_free(b.mdl);
        return 0;
    }
    const NeuronDevice *d = api->mdla;
    NeuronCompilation *cmp = NULL;
    r = api->Compilation_createForDevices(b.mdl, &d, 1, &cmp);
    if (!r && api->Compilation_setL1MemorySizeKb) api->Compilation_setL1MemorySizeKb(cmp, l1_kb);
    if (!r) r = api->Compilation_finish(cmp);
    if (cmp) api->Compilation_free(cmp);
    api->Model_free(b.mdl);
    if (r) {
        LOGE("MDLA FP16 NOT supported on %s (compile rc=%d, L1=%u KB) -- aborting", api->mdla_tag, r, l1_kb);
        return 0;
    }
    return 1;
}

/* First-block output sanity guard across 4 spatial quadrants (Q0..Q3):
 * Always aborts on NaN/Inf, dead zero, or FP16 overflow (> 60000).
 * Quadrant discontinuity check (rms_ratio / hf_ratio) runs ONLY when check_quads != 0 (step 0 after engine open,
 * where input is nearly pure noise; later steps on fine-tunes can legitimately have high top/bottom contrast). */
static int kd_check_first_block_f16(const char *tag, int blk, AhwbMem *m, int row_off, int rows, int cols, int check_quads) {
    void *p = NULL;
    if (kd_lock(m, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, &p) != 0 || !p) return 0;
    const uint16_t *x = (const uint16_t *)p + (size_t)row_off * (size_t)cols;
    double rms[4] = {0}, mx[4] = {0}, hf[4] = {0};
    int nan_c[4] = {0};
    int qsz = rows / 4;
    if (qsz < 1) qsz = 1;
    int total_nan = 0;
    double max_rms = 0.0, min_rms = 1e30, max_abs = 0.0, max_hf = 0.0, min_hf = 1e30;
    for (int q = 0; q < 4; q++) {
        int r0 = q * qsz, r1 = (q == 3) ? rows : (q + 1) * qsz;
        double s2 = 0.0, dh = 0.0;
        size_t cnt = 0, hcnt = 0;
        for (int r = r0; r < r1; r++) {
            const uint16_t *row = x + (size_t)r * (size_t)cols;
            const uint16_t *prev = (r > r0) ? (x + (size_t)(r - 1) * (size_t)cols) : NULL;
            for (int c = 0; c < cols; c++) {
                float v = h2f(row[c]);
                if (!isfinite(v)) { nan_c[q]++; total_nan++; continue; }
                double av = fabs((double)v);
                if (av > mx[q]) mx[q] = av;
                s2 += (double)v * (double)v;
                cnt++;
                if (prev && (c & 7) == 0) {
                    float pv = h2f(prev[c]);
                    if (isfinite(pv)) { dh += fabs((double)v - (double)pv); hcnt++; }
                }
            }
        }
        rms[q] = cnt ? sqrt(s2 / (double)cnt) : 0.0;
        hf[q]  = hcnt ? (dh / (double)hcnt) : 0.0;
        if (rms[q] > max_rms) max_rms = rms[q];
        if (rms[q] < min_rms) min_rms = rms[q];
        if (mx[q] > max_abs) max_abs = mx[q];
        if (hf[q] > max_hf) max_hf = hf[q];
        if (hf[q] < min_hf) min_hf = hf[q];
    }
    kd_unlock(m);

    if (total_nan > 0 || max_rms < 1e-5 || max_abs > 60000.0) {
        LOGE("SANITY FAIL %s b%d: nan=%d max_rms=%.5f max_abs=%.1f | Q0(%.3f/%.1f) Q1(%.3f/%.1f) Q2(%.3f/%.1f) Q3(%.3f/%.1f)",
             tag, blk, total_nan, max_rms, max_abs,
             rms[0], mx[0], rms[1], mx[1], rms[2], mx[2], rms[3], mx[3]);
        return -7;
    }
    if (check_quads && rows >= 64) {
        double rms_ratio = max_rms / (min_rms > 1e-4 ? min_rms : 1e-4);
        double hf_ratio  = max_hf  / (min_hf  > 1e-4 ? min_hf  : 1e-4);
        if (rms_ratio > 25.0 || hf_ratio > 15.0) {
            LOGE("SANITY FAIL %s b%d: quadrant anomaly rms_ratio=%.1f hf_ratio=%.1f | rms=[%.3f,%.3f,%.3f,%.3f] hf=[%.3f,%.3f,%.3f,%.3f]",
                 tag, blk, rms_ratio, hf_ratio,
                 rms[0], rms[1], rms[2], rms[3], hf[0], hf[1], hf[2], hf[3]);
            return -7;
        }
        if (rms_ratio > 6.0 || hf_ratio > 6.0) {
            LOGI("SANITY WARN %s b%d: rms_ratio=%.1f hf_ratio=%.1f | rms=[%.3f,%.3f,%.3f,%.3f] hf=[%.3f,%.3f,%.3f,%.3f]",
                 tag, blk, rms_ratio, hf_ratio,
                 rms[0], rms[1], rms[2], rms[3], hf[0], hf[1], hf[2], hf[3]);
        }
    }
    return 0;
}

/* Probe whether on-device MDLA supports dynamic W8A16 BATCH_MATMUL (QUANT16_SYMM x QUANT8_SYMM -> QUANT16_SYMM).
 * Guarded by getSupportedOperationsForDevices + tiny 64x64 compile; returns 1 if safe, 0 -> automatic FP16 fallback. */
static int kd_probe_w8a16_bmm(NeuronAPI *api, uint32_t l1_kb) {
    MBuilder b; mb_init(&b, api);
    uint32_t tx = mb_f16_2d(&b, 16, 64);
    uint32_t tw = mb_q8_2d(&b, 64, 64, 1.0f / 127.0f);
    uint32_t f0 = mb_bool(&b, 0), t1 = mb_bool(&b, 1);
    uint32_t xq = op_quant16(&b, tx, 16, 64);
    uint32_t yf = op_bmm2_w8a16_raw(&b, xq, tw, 16, 64, f0, t1);
    uint32_t ins[2] = {tx, tw}, outs[1] = {yf};
    api->Model_identifyInputsAndOutputs(b.mdl, 2, ins, 1, outs);
    int r = b.err ? b.err : api->Model_finish(b.mdl);
    mb_free_meta(&b);
    if (r) { if (b.mdl) api->Model_free(b.mdl); LOGI("W8A16 probe: model finish rc=%d -> FP16 fallback", r); return 0; }
    const NeuronDevice *d = api->mdla;
    if (api->Model_getSupportedOperationsForDevices) {
        bool sup[8] = {0};
        r = api->Model_getSupportedOperationsForDevices(b.mdl, &d, 1, sup);
        if (r != 0 || !sup[0] || !sup[1] || !sup[2]) {
            LOGI("W8A16 probe: getSupportedOps rc=%d sup=[%d,%d,%d] -> FP16 fallback", r, (int)sup[0], (int)sup[1], (int)sup[2]);
            api->Model_free(b.mdl);
            return 0;
        }
    }
    NeuronCompilation *cmp = NULL;
    r = api->Compilation_createForDevices(b.mdl, &d, 1, &cmp);
    if (!r && api->Compilation_setL1MemorySizeKb) api->Compilation_setL1MemorySizeKb(cmp, l1_kb);
    if (!r) r = api->Compilation_finish(cmp);
    if (cmp) api->Compilation_free(cmp);
    api->Model_free(b.mdl);
    if (r) { LOGI("W8A16 probe: compile rc=%d -> FP16 fallback", r); return 0; }
    LOGI("W8A16 probe: SUPPORTED on %s (L1=%u KB)", api->mdla_tag, l1_kb);
    return 1;
}

/* Quantize unpacked row-major [N, K] fp16 weight into symmetric per-row int8 q[N, K] + fp16 row absmax sc[N] */
static void kd_quant_mat_f16_to_q8(const uint16_t *src, int8_t *q_dst, uint16_t *sc_dst, int N, int K) {
    for (int r = 0; r < N; r++) {
        const uint16_t *sr = src + (size_t)r * K;
        int8_t *qr = q_dst + (size_t)r * K;
        float mx = 0.0f;
        for (int k = 0; k < K; k++) { float a = fabsf(h2f(sr[k])); if (a > mx) mx = a; }
        if (mx < 1e-8f) mx = 1e-8f;
        sc_dst[r] = f2h(mx);
        const float inv = 127.0f / mx;
        for (int k = 0; k < K; k++) {
            int iv = (int)lrintf(h2f(sr[k]) * inv);
            if (iv < -127) iv = -127; else if (iv > 127) iv = 127;
            qr[k] = (int8_t)iv;
        }
    }
}

static int kd_anima_pick_nq(uint32_t T, uint32_t l1_kb) {
    if (T < 1024) return 1;
    const double l1_b = (double)(l1_kb > 0 ? l1_kb : 2048) * 1024.0 * 1.15;
    if ((double)T * (double)T * 2.0 <= l1_b) return 1;
    for (int nq = 2; nq <= 32; nq++) {
        if ((T % (uint32_t)nq) == 0 && (double)(T / (uint32_t)nq) * (double)T * 2.0 <= l1_b) return nq;
    }
    for (int nq = 32; nq >= 2; nq--) {
        if ((T % (uint32_t)nq) == 0) return nq;
    }
    return 1;
}

static int kd_anima_pick_ca_nq(uint32_t T, uint32_t C, uint32_t l1_kb) {
    const double l1_b = (double)(l1_kb > 0 ? l1_kb : 2048) * 1024.0 * 1.15;
    if ((double)T * (double)C * 2.0 <= l1_b) return 1;
    for (int nq = 2; nq <= 32; nq++) {
        if ((T % (uint32_t)nq) == 0 && (double)(T / (uint32_t)nq) * (double)C * 2.0 <= l1_b) return nq;
    }
    return (T >= 1024 && (T % 4) == 0) ? 4 : 1;
}

static int kd_anima_pick_mlp_chunks(uint32_t l1_kb) {
    /* 7168 / 4096 KB: F=4 (FC=2048, identical to existing 9300+..9500); < 4096 KB (e.g. 2048 KB): F=8 (FC=1024) */
    return (l1_kb > 0 && l1_kb < 4096) ? 8 : 4;
}

/* FP16-overflow-free LayerNorm(x)*sc1 + shf using MDLA L2_NORMALIZATION.
 * With per-block pre-scale lns (1.0 at b0..b1, 1/32 at b2..b27), stays within 0.02-0.07% relL2
 * across [5e-4 .. 65504] with zero dx^2 overflow even on b12..b20 sink tokens (|x| > 6000). */
static uint32_t build_ln_mod(
    MBuilder *b, uint32_t x, uint32_t shf, uint32_t sc1, uint32_t lns, uint32_t T, uint32_t D,
    uint32_t act_none, uint32_t ax1, uint32_t kd1, uint32_t ax_neg1, uint32_t c_sqrtd
) {
    uint32_t mean = mb_f16_2d(b, T, 1);
    { uint32_t ins[3] = {x, ax1, kd1}, outs[1] = {mean}; mb_op(b, ANEURALNETWORKS_MEAN, 3, ins, 1, outs); }
    uint32_t xc = op_bin2(b, ANEURALNETWORKS_SUB, x, mean, T, D, act_none);
    uint32_t dx = op_bin2(b, ANEURALNETWORKS_MUL, xc, lns, T, D, act_none);
    uint32_t xl2 = mb_f16_2d(b, T, D);
    { uint32_t ins[2] = {dx, ax_neg1}, outs[1] = {xl2}; mb_op(b, ANEURALNETWORKS_L2_NORMALIZATION, 2, ins, 1, outs); }
    uint32_t xn = op_bin2(b, ANEURALNETWORKS_MUL, xl2, c_sqrtd, T, D, act_none);
    uint32_t xs = op_bin2(b, ANEURALNETWORKS_MUL, xn, sc1, T, D, act_none);
    return op_bin2(b, ANEURALNETWORKS_ADD, xs, shf, T, D, act_none);
}

/* FP16-overflow-free Q/K RMSNorm via L2_NORMALIZATION (w pre-multiplied by sqrt(DH) for K, cancel for Q). */
static uint32_t build_rms3(
    MBuilder *b, uint32_t x, uint32_t w, uint32_t H, uint32_t L, uint32_t DH,
    uint32_t act_none, uint32_t ax_neg1, uint32_t c_rmss
) {
    uint32_t xs = op_bin3(b, ANEURALNETWORKS_MUL, x, c_rmss, H, L, DH, act_none);
    uint32_t xl2 = mb_f16_3d(b, H, L, DH);
    { uint32_t ins[2] = {xs, ax_neg1}, outs[1] = {xl2}; mb_op(b, ANEURALNETWORKS_L2_NORMALIZATION, 2, ins, 1, outs); }
    return op_bin3(b, ANEURALNETWORKS_MUL, xl2, w, H, L, DH, act_none);
}

static uint32_t build_rope3(
    MBuilder *b, uint32_t x, uint32_t cs, uint32_t sn, uint32_t H, uint32_t T,
    uint32_t act_none, uint32_t i2
) {
    uint32_t p0 = mb_f16_3d(b, H, T, 64), p1 = mb_f16_3d(b, H, T, 64);
    { uint32_t ins[3] = {x, i2, i2}, outs[2] = {p0, p1}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ins, 2, outs); }
    uint32_t ca = op_bin3(b, ANEURALNETWORKS_MUL, p0, cs, H, T, 64, act_none);
    uint32_t sb = op_bin3(b, ANEURALNETWORKS_MUL, p1, sn, H, T, 64, act_none);
    uint32_t y0 = op_bin3(b, ANEURALNETWORKS_SUB, ca, sb, H, T, 64, act_none);
    uint32_t sa = op_bin3(b, ANEURALNETWORKS_MUL, p0, sn, H, T, 64, act_none);
    uint32_t cb = op_bin3(b, ANEURALNETWORKS_MUL, p1, cs, H, T, 64, act_none);
    uint32_t y1 = op_bin3(b, ANEURALNETWORKS_ADD, sa, cb, H, T, 64, act_none);
    uint32_t y = mb_f16_3d(b, H, T, 128);
    { uint32_t ins[3] = {y0, y1, i2}, outs[1] = {y}; mb_op(b, ANEURALNETWORKS_CONCATENATION, 3, ins, 1, outs); }
    return y;
}

/* L1-SRAM tiled per-head Attention with optional additive mask [1, 1, TK] (mask_id == 0xFFFFFFFFu for no mask).
 * Splitting across H=16 heads (and n_qchunks=4 for large SA) keeps each [1, qc_len, TK] score tile inside MDLA's 7 MB L1. */
static uint32_t build_attn(
    MBuilder *b, uint32_t q, uint32_t k, uint32_t v, uint32_t mask_id,
    uint32_t H, uint32_t TQ, uint32_t TK, uint32_t DH, int n_qchunks,
    uint32_t act_none, uint32_t f0, uint32_t t1, uint32_t beta1, uint32_t ax_neg1,
    uint32_t perm_102, uint32_t sh_2d, uint32_t i0, uint32_t i1
) {
    uint32_t nh_c = mb_i32(b, (int32_t)H);
    uint32_t qh[16], kh[16], vh[16], oh[17];
    for (uint32_t h = 0; h < H; h++) {
        qh[h] = mb_f16_3d(b, 1, TQ, DH);
        kh[h] = mb_f16_3d(b, 1, TK, DH);
        vh[h] = mb_f16_3d(b, 1, TK, DH);
    }
    { uint32_t ins[3] = {q, i0, nh_c}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ins, H, qh); }
    { uint32_t ins[3] = {k, i0, nh_c}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ins, H, kh); }
    { uint32_t ins[3] = {v, i0, nh_c}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ins, H, vh); }

    uint32_t nq_c = (n_qchunks > 1) ? mb_i32(b, n_qchunks) : 0;
    for (uint32_t h = 0; h < H; h++) {
        if (n_qchunks <= 1) {
            uint32_t sc = op_bmm3(b, qh[h], kh[h], 1, TQ, TK, f0, t1);
            if (mask_id != 0xFFFFFFFFu) sc = op_bin3(b, ANEURALNETWORKS_ADD, sc, mask_id, 1, TQ, TK, act_none);
            uint32_t pr = mb_f16_3d(b, 1, TQ, TK);
            { uint32_t ins[3] = {sc, beta1, ax_neg1}, outs[1] = {pr}; mb_op(b, ANEURALNETWORKS_SOFTMAX, 3, ins, 1, outs); }
            oh[h] = op_bmm3(b, pr, vh[h], 1, TQ, DH, f0, f0);
        } else {
            uint32_t qc_len = TQ / (uint32_t)n_qchunks;
            uint32_t qp[32], op[33];
            for (int c = 0; c < n_qchunks; c++) qp[c] = mb_f16_3d(b, 1, qc_len, DH);
            { uint32_t ins[3] = {qh[h], i1, nq_c}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, ins, (uint32_t)n_qchunks, qp); }
            for (int c = 0; c < n_qchunks; c++) {
                uint32_t sc = op_bmm3(b, qp[c], kh[h], 1, qc_len, TK, f0, t1);
                if (mask_id != 0xFFFFFFFFu) sc = op_bin3(b, ANEURALNETWORKS_ADD, sc, mask_id, 1, qc_len, TK, act_none);
                uint32_t pr = mb_f16_3d(b, 1, qc_len, TK);
                { uint32_t ins[3] = {sc, beta1, ax_neg1}, outs[1] = {pr}; mb_op(b, ANEURALNETWORKS_SOFTMAX, 3, ins, 1, outs); }
                op[c] = op_bmm3(b, pr, vh[h], 1, qc_len, DH, f0, f0);
            }
            op[n_qchunks] = i1;
            oh[h] = mb_f16_3d(b, 1, TQ, DH);
            { uint32_t outs[1] = {oh[h]}; mb_op(b, ANEURALNETWORKS_CONCATENATION, (uint32_t)n_qchunks + 1, op, 1, outs); }
        }
    }
    oh[H] = i0;
    uint32_t attn_h = mb_f16_3d(b, H, TQ, DH);
    { uint32_t outs[1] = {attn_h}; mb_op(b, ANEURALNETWORKS_CONCATENATION, H + 1, oh, 1, outs); }
    uint32_t attn_t = mb_f16_3d(b, TQ, H, DH);
    { uint32_t ins[2] = {attn_h, perm_102}, outs[1] = {attn_t}; mb_op(b, ANEURALNETWORKS_TRANSPOSE, 2, ins, 1, outs); }
    uint32_t attn_2d = mb_f16_2d(b, TQ, H * DH);
    { uint32_t ins[2] = {attn_t, sh_2d}, outs[1] = {attn_2d}; mb_op(b, ANEURALNETWORKS_RESHAPE, 2, ins, 1, outs); }
    return attn_2d;
}

/* Build dynamic-weight L1-tiled 1-block Anima graph (mlp_f=4 -> 13 weights; mlp_f=8 -> 21 weights) */
static int build_anima_block_model(
    NeuronAPI *api, uint32_t T, uint32_t C, int use_mask, uint32_t l1_kb, int w8a16,
    NeuronModel **out_mdl, int *out_n_ops, int32_t **out_op_codes
) {
    const uint32_t D = 2048, CD = 1024, H = 16, DH = 128;
    const int mlp_f = kd_anima_pick_mlp_chunks(l1_kb);
    const uint32_t FC = 8192u / (uint32_t)mlp_f;
    const int n_w = 5 + 2 * mlp_f;
    const int sa_qchunks = kd_anima_pick_nq(T, l1_kb);
    const int ca_qchunks = kd_anima_pick_ca_nq(T, C, l1_kb);

    MBuilder b; mb_init(&b, api);
    uint32_t in_ids[96]; int n_in = 0;
    uint32_t t_x    = mb_f16_2d(&b, T, D);      in_ids[n_in++] = t_x;      /* 0 */
    uint32_t t_ctx  = mb_f16_2d(&b, C, CD);     in_ids[n_in++] = t_ctx;    /* 1 */
    uint32_t t_cos  = mb_f16_3d(&b, 1, T, 64);  in_ids[n_in++] = t_cos;    /* 2 */
    uint32_t t_sin  = mb_f16_3d(&b, 1, T, 64);  in_ids[n_in++] = t_sin;    /* 3 */
    uint32_t t_mask = 0xFFFFFFFFu;
    if (use_mask) { t_mask = mb_f16_3d(&b, 1, 1, T); in_ids[n_in++] = t_mask; }
    uint32_t t_sh[3], t_sc[3], t_gt[3];
    for (int m = 0; m < 3; m++) {
        t_sh[m] = mb_f16_2d(&b, 1, D); in_ids[n_in++] = t_sh[m];
        t_sc[m] = mb_f16_2d(&b, 1, D); in_ids[n_in++] = t_sc[m];
        t_gt[m] = mb_f16_2d(&b, 1, D); in_ids[n_in++] = t_gt[m];
    }
    uint32_t t_nrm[4];
    for (int m = 0; m < 4; m++) { t_nrm[m] = mb_f16_3d(&b, 1, 1, DH); in_ids[n_in++] = t_nrm[m]; }
    uint32_t wn[21], wk[21];
    wn[0] = 3 * D; wk[0] = D;
    wn[1] = D;     wk[1] = D;
    wn[2] = D;     wk[2] = D;
    wn[3] = 2 * D; wk[3] = CD;
    wn[4] = D;     wk[4] = D;
    for (int c = 0; c < mlp_f; c++) { wn[5 + c] = FC; wk[5 + c] = D; }
    for (int c = 0; c < mlp_f; c++) { wn[5 + mlp_f + c] = D; wk[5 + mlp_f + c] = FC; }
    uint32_t t_w[21], t_ws[21] = {0};
    for (int i = 0; i < n_w; i++) {
        t_w[i] = w8a16 ? mb_q8_2d(&b, wn[i], wk[i], 1.0f / 127.0f) : mb_f16_2d(&b, wn[i], wk[i]);
        in_ids[n_in++] = t_w[i];
    }
    if (w8a16) {
        for (int i = 0; i < n_w; i++) {
            t_ws[i] = mb_f16_2d(&b, 1, wn[i]);
            in_ids[n_in++] = t_ws[i];
        }
    }
    uint32_t t_lns[3];
    for (int m = 0; m < 3; m++) { t_lns[m] = mb_f16_2d(&b, 1, 1); in_ids[n_in++] = t_lns[m]; }

    uint32_t act_none = mb_i32(&b, ANEURALNETWORKS_FUSED_NONE);
    uint32_t f0 = mb_bool(&b, 0), t1 = mb_bool(&b, 1);
    uint32_t beta1 = mb_f16_scalar(&b, 1.0f), ax_neg1 = mb_i32(&b, -1);
    uint32_t i0 = mb_i32(&b, 0), i1 = mb_i32(&b, 1), i2 = mb_i32(&b, 2), i3 = mb_i32(&b, 3);
    int32_t ax1_v[1] = {1}, p102_v[3] = {1, 0, 2};
    int32_t sh_t_h_d[3] = {(int32_t)T, (int32_t)H, (int32_t)DH};
    int32_t sh_c_h_d[3] = {(int32_t)C, (int32_t)H, (int32_t)DH};
    int32_t sh_t_d[2]   = {(int32_t)T, (int32_t)D};
    uint32_t ax1 = mb_i32_1d(&b, ax1_v, 1);
    uint32_t perm_102 = mb_i32_1d(&b, p102_v, 3);
    uint32_t sh_thd = mb_i32_1d(&b, sh_t_h_d, 3), sh_chd = mb_i32_1d(&b, sh_c_h_d, 3), sh_td = mb_i32_1d(&b, sh_t_d, 2);
    uint32_t c_sqrtd = mb_const_f16_s(&b, sqrtf((float)D), 2);
    uint32_t c_rmss  = mb_const_f16_s(&b, 0.0625f, 3);
    uint32_t cg_a = mb_const_f16_s(&b, 0.188885f, 2);
    uint32_t cg_b = mb_const_f16_s(&b, 0.7978846f, 2);
    uint32_t cg_1 = mb_const_f16_s(&b, 1.0f, 2);
    uint32_t cg_h = mb_const_f16_s(&b, 0.5f, 2);

    /* 1. Self-Attention */
    uint32_t h0 = build_ln_mod(&b, t_x, t_sh[0], t_sc[0], t_lns[0], T, D, act_none, ax1, i1, ax_neg1, c_sqrtd);
    uint32_t qkv = w8a16 ? op_bmm2_w8a16(&b, op_quant16(&b, h0, T, D), t_w[0], t_ws[0], T, 3 * D, act_none, f0, t1)
                         : op_bmm2(&b, h0, t_w[0], T, 3 * D, f0, t1);
    uint32_t q_2d = mb_f16_2d(&b, T, D), k_2d = mb_f16_2d(&b, T, D), v_2d = mb_f16_2d(&b, T, D);
    { uint32_t ins[3] = {qkv, i1, i3}, outs[3] = {q_2d, k_2d, v_2d}; mb_op(&b, ANEURALNETWORKS_SPLIT, 3, ins, 3, outs); }
    uint32_t q_r = mb_f16_3d(&b, T, H, DH), k_r = mb_f16_3d(&b, T, H, DH), v_r = mb_f16_3d(&b, T, H, DH);
    { uint32_t i_[2] = {q_2d, sh_thd}, o_[1] = {q_r}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, i_, 1, o_); }
    { uint32_t i_[2] = {k_2d, sh_thd}, o_[1] = {k_r}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, i_, 1, o_); }
    { uint32_t i_[2] = {v_2d, sh_thd}, o_[1] = {v_r}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, i_, 1, o_); }
    uint32_t q_h = mb_f16_3d(&b, H, T, DH), k_h = mb_f16_3d(&b, H, T, DH), v_h = mb_f16_3d(&b, H, T, DH);
    { uint32_t i_[2] = {q_r, perm_102}, o_[1] = {q_h}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, i_, 1, o_); }
    { uint32_t i_[2] = {k_r, perm_102}, o_[1] = {k_h}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, i_, 1, o_); }
    { uint32_t i_[2] = {v_r, perm_102}, o_[1] = {v_h}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, i_, 1, o_); }
    q_h = build_rope3(&b, build_rms3(&b, q_h, t_nrm[0], H, T, DH, act_none, ax_neg1, c_rmss), t_cos, t_sin, H, T, act_none, i2);
    k_h = build_rope3(&b, build_rms3(&b, k_h, t_nrm[1], H, T, DH, act_none, ax_neg1, c_rmss), t_cos, t_sin, H, T, act_none, i2);
    uint32_t sa_o = build_attn(&b, q_h, k_h, v_h, t_mask, H, T, T, DH, sa_qchunks, act_none, f0, t1, beta1, ax_neg1, perm_102, sh_td, i0, i1);
    uint32_t sa_p = w8a16 ? op_bmm2_w8a16(&b, op_quant16(&b, sa_o, T, D), t_w[1], t_ws[1], T, D, act_none, f0, t1)
                          : op_bmm2(&b, sa_o, t_w[1], T, D, f0, t1);
    uint32_t x1 = op_bin2(&b, ANEURALNETWORKS_ADD, t_x, op_bin2(&b, ANEURALNETWORKS_MUL, sa_p, t_gt[0], T, D, act_none), T, D, act_none);

    /* 2. Cross-Attention */
    uint32_t h1 = build_ln_mod(&b, x1, t_sh[1], t_sc[1], t_lns[1], T, D, act_none, ax1, i1, ax_neg1, c_sqrtd);
    uint32_t cq_2d = w8a16 ? op_bmm2_w8a16(&b, op_quant16(&b, h1, T, D), t_w[2], t_ws[2], T, D, act_none, f0, t1)
                           : op_bmm2(&b, h1, t_w[2], T, D, f0, t1);
    uint32_t ckv = w8a16 ? op_bmm2_w8a16(&b, op_quant16(&b, t_ctx, C, CD), t_w[3], t_ws[3], C, 2 * D, act_none, f0, t1)
                         : op_bmm2(&b, t_ctx, t_w[3], C, 2 * D, f0, t1);
    uint32_t ck_2d = mb_f16_2d(&b, C, D), cv_2d = mb_f16_2d(&b, C, D);
    { uint32_t ins[3] = {ckv, i1, i2}, outs[2] = {ck_2d, cv_2d}; mb_op(&b, ANEURALNETWORKS_SPLIT, 3, ins, 2, outs); }
    uint32_t cq_r = mb_f16_3d(&b, T, H, DH), ck_r = mb_f16_3d(&b, C, H, DH), cv_r = mb_f16_3d(&b, C, H, DH);
    { uint32_t i_[2] = {cq_2d, sh_thd}, o_[1] = {cq_r}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, i_, 1, o_); }
    { uint32_t i_[2] = {ck_2d, sh_chd}, o_[1] = {ck_r}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, i_, 1, o_); }
    { uint32_t i_[2] = {cv_2d, sh_chd}, o_[1] = {cv_r}; mb_op(&b, ANEURALNETWORKS_RESHAPE, 2, i_, 1, o_); }
    uint32_t cq_h = mb_f16_3d(&b, H, T, DH), ck_h = mb_f16_3d(&b, H, C, DH), cv_h = mb_f16_3d(&b, H, C, DH);
    { uint32_t i_[2] = {cq_r, perm_102}, o_[1] = {cq_h}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, i_, 1, o_); }
    { uint32_t i_[2] = {ck_r, perm_102}, o_[1] = {ck_h}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, i_, 1, o_); }
    { uint32_t i_[2] = {cv_r, perm_102}, o_[1] = {cv_h}; mb_op(&b, ANEURALNETWORKS_TRANSPOSE, 2, i_, 1, o_); }
    cq_h = build_rms3(&b, cq_h, t_nrm[2], H, T, DH, act_none, ax_neg1, c_rmss);
    ck_h = build_rms3(&b, ck_h, t_nrm[3], H, C, DH, act_none, ax_neg1, c_rmss);
    uint32_t ca_o = build_attn(&b, cq_h, ck_h, cv_h, 0xFFFFFFFFu, H, T, C, DH, ca_qchunks, act_none, f0, t1, beta1, ax_neg1, perm_102, sh_td, i0, i1);
    uint32_t ca_p = w8a16 ? op_bmm2_w8a16(&b, op_quant16(&b, ca_o, T, D), t_w[4], t_ws[4], T, D, act_none, f0, t1)
                          : op_bmm2(&b, ca_o, t_w[4], T, D, f0, t1);
    uint32_t x2 = op_bin2(&b, ANEURALNETWORKS_ADD, x1, op_bin2(&b, ANEURALNETWORKS_MUL, ca_p, t_gt[1], T, D, act_none), T, D, act_none);

    /* 3. MLP (GELU tanh, F-chunked x4 or x8 based on L1) */
    uint32_t h2 = build_ln_mod(&b, x2, t_sh[2], t_sc[2], t_lns[2], T, D, act_none, ax1, i1, ax_neg1, c_sqrtd);
    uint32_t h2_q = w8a16 ? op_quant16(&b, h2, T, D) : 0;
    uint32_t m2_acc = 0;
    for (int c = 0; c < mlp_f; c++) {
        uint32_t u  = w8a16 ? op_bmm2_w8a16(&b, h2_q, t_w[5 + c], t_ws[5 + c], T, FC, act_none, f0, t1)
                            : op_bmm2(&b, h2, t_w[5 + c], T, FC, f0, t1);
        uint32_t au = op_bin2(&b, ANEURALNETWORKS_MUL, u, cg_a, T, FC, act_none);
        uint32_t z  = op_bin2(&b, ANEURALNETWORKS_MUL, u, op_bin2(&b, ANEURALNETWORKS_ADD, cg_b, op_bin2(&b, ANEURALNETWORKS_MUL, au, au, T, FC, act_none), T, FC, act_none), T, FC, act_none);
        uint32_t tz = mb_f16_2d(&b, T, FC);
        { uint32_t i_[1] = {z}, o_[1] = {tz}; mb_op(&b, ANEURALNETWORKS_TANH, 1, i_, 1, o_); }
        uint32_t g1 = op_bin2(&b, ANEURALNETWORKS_ADD, tz, cg_1, T, FC, act_none);
        uint32_t gu = op_bin2(&b, ANEURALNETWORKS_MUL, op_bin2(&b, ANEURALNETWORKS_MUL, u, cg_h, T, FC, act_none), g1, T, FC, act_none);
        uint32_t oc = w8a16 ? op_bmm2_w8a16(&b, op_quant16(&b, gu, T, FC), t_w[5 + mlp_f + c], t_ws[5 + mlp_f + c], T, D, act_none, f0, t1)
                            : op_bmm2(&b, gu, t_w[5 + mlp_f + c], T, D, f0, t1);
        m2_acc = (c == 0) ? oc : op_bin2(&b, ANEURALNETWORKS_ADD, m2_acc, oc, T, D, act_none);
    }
    uint32_t x_out = op_bin2(&b, ANEURALNETWORKS_ADD, x2, op_bin2(&b, ANEURALNETWORKS_MUL, m2_acc, t_gt[2], T, D, act_none), T, D, act_none);

    uint32_t mo[1] = {x_out};
    api->Model_identifyInputsAndOutputs(b.mdl, (uint32_t)n_in, in_ids, 1, mo);
    int r = b.err ? b.err : api->Model_finish(b.mdl);
    if (r) { api->Model_free(b.mdl); mb_free_meta(&b); return r; }
    *out_mdl = b.mdl;
    if (out_n_ops) *out_n_ops = b.n_ops;
    if (out_op_codes) { *out_op_codes = b.op_codes; b.op_codes = NULL; }
    mb_free_meta(&b);
    return 0;
}

/* The same block (the same inputs in the same order, fp16, no mask) with the picture's rows in P parts, for several cores at once: every part's norms, products and
 * feed-forward apart, the self-attention by head and by nq parts of the queries. GELU (tanh) as u sigmoid(u (2 b + 2 a^2 u^2)), the same function. T and T / nq whole, T % P == 0 */
typedef struct { MBuilder *b; uint32_t act, f0, t1, beta1, axn, i0, i1, i2, i3, ax1, p102, csq, crms, ga, gb; } KdRows;
static uint32_t kd_rows_shape(KdRows *k, uint32_t x, uint32_t shape, uint32_t a, uint32_t c, uint32_t d) {
    uint32_t y = mb_f16_3d(k->b, a, c, d), in[2] = {x, shape};
    mb_op(k->b, ANEURALNETWORKS_RESHAPE, 2, in, 1, &y);
    return y;
}
static uint32_t kd_rows_turn(KdRows *k, uint32_t x, uint32_t a, uint32_t c, uint32_t d) {
    uint32_t y = mb_f16_3d(k->b, a, c, d), in[2] = {x, k->p102};
    mb_op(k->b, ANEURALNETWORKS_TRANSPOSE, 2, in, 1, &y);
    return y;
}
/* x in P parts along axis (an operand); the parts' ids in out */
static void kd_rows_split(KdRows *k, uint32_t x, uint32_t axis, uint32_t count, int P, uint32_t *out) {
    if (P == 1) { out[0] = x; return; }
    uint32_t in[3] = {x, axis, count};
    mb_op(k->b, ANEURALNETWORKS_SPLIT, 3, in, (uint32_t)P, out);
}
/* P parts joined along axis (an operand): [.., a, c] or, H > 0, [H, a, c] */
static uint32_t kd_rows_join(KdRows *k, const uint32_t *part, int P, uint32_t axis, uint32_t H, uint32_t a, uint32_t c) {
    if (P == 1) return part[0];
    uint32_t i[65], y = H ? mb_f16_3d(k->b, H, a, c) : mb_f16_2d(k->b, a, c);
    for (int p = 0; p < P; p++) i[p] = part[p];
    i[P] = axis;
    mb_op(k->b, ANEURALNETWORKS_CONCATENATION, (uint32_t)P + 1, i, 1, &y);
    return y;
}
/* Attention over TK keys, softmax(s) v as (exp(s - max) (v | 1)) with the sum of the last columns divided out; v and the ones carry 1/64: the sum over the keys stays in fp16.
 * The keys in G parts, each part's product added up.
 * kd_rows_kv: [H, TK, DH] keys and values by part and head (part * H + head), the ones joined; kd_rows_attn: [H, TQ, DH] queries in nq parts by head -> [TQ, H DH] (flat: that
 * shape), mask [1, 1, TK] or KD_NONE added to the scores. shift: KD_NONE, or [H, TQ, 1] to take from the scores in the place of the largest; mx, sum: where not NULL, the
 * largest (over 64 x the sum of 1 / 64) and that sum as [H, TQ, 1] */
enum { KD_ROWS_MAX = 16384, KD_ONES = 16, KD_HEADS = 32, KD_KEYS = 2 };
#define KD_NONE 0xFFFFFFFFu
static void kd_rows_kv(KdRows *k, uint32_t kk, uint32_t v, uint32_t H, uint32_t TK, uint32_t DH, int G, uint32_t *kh, uint32_t *vo) {
    MBuilder *b = k->b;
    const uint32_t TG = TK / (uint32_t)G, ch = mb_i32(b, (int32_t)H), cg = mb_i32(b, G), od[3] = {1, TG, KD_ONES}, ones = mb_t(b, ANEURALNETWORKS_TENSOR_FLOAT16, 3, od);
    static uint16_t ones_v[KD_ROWS_MAX * KD_ONES];      /* read while the graph is compiled */
    if (TG > KD_ROWS_MAX || H > KD_HEADS || G > KD_KEYS || TK % (uint32_t)G) { b->err = -1; return; }
    for (size_t i = 0; i < (size_t)TG * KD_ONES; i++) ones_v[i] = 0x2400;      /* 1/64 */
    if (!b->err) b->err = b->api->Model_setOperandValue(b->mdl, (int32_t)ones, ones_v, (size_t)TG * KD_ONES * 2);
    uint32_t kg[KD_KEYS], vg[KD_KEYS];
    const uint32_t c64 = mb_const_f16_s(b, 1.0f / 64.0f, 3);
    for (int g = 0; g < G && G > 1; g++) { kg[g] = mb_f16_3d(b, H, TG, DH); vg[g] = mb_f16_3d(b, H, TG, DH); }
    kd_rows_split(k, kk, k->i1, cg, G, kg);
    kd_rows_split(k, v, k->i1, cg, G, vg);
    for (int g = 0; g < G; g++) {
        uint32_t vh[KD_HEADS], *kh1 = kh + (uint32_t)g * H, i[3] = {kg[g], k->i0, ch};
        const uint32_t vs = op_bin3(b, ANEURALNETWORKS_MUL, vg[g], c64, H, TG, DH, k->act);
        for (uint32_t h = 0; h < H; h++) { kh1[h] = mb_f16_3d(b, 1, TG, DH); vh[h] = mb_f16_3d(b, 1, TG, DH); }
        mb_op(b, ANEURALNETWORKS_SPLIT, 3, i, H, kh1);
        i[0] = vs;
        mb_op(b, ANEURALNETWORKS_SPLIT, 3, i, H, vh);
        for (uint32_t h = 0; h < H; h++) {
            const uint32_t j[3] = {vh[h], ones, k->i2}, y = mb_f16_3d(b, 1, TG, DH + KD_ONES);
            mb_op(b, ANEURALNETWORKS_CONCATENATION, 3, j, 1, &y);
            vo[(uint32_t)g * H + h] = y;
        }
    }
}
static uint32_t kd_rows_attn(KdRows *k, uint32_t q, const uint32_t *kh, const uint32_t *vo, uint32_t mask, uint32_t H, uint32_t TQ, uint32_t TK, uint32_t DH, int nq, int G, uint32_t flat, uint32_t shift, uint32_t *mx_out, uint32_t *sum_out) {
    MBuilder *b = k->b;
    const uint32_t W = DH + KD_ONES, QT = TQ / (uint32_t)nq, TG = TK / (uint32_t)G, ch = mb_i32(b, (int32_t)H), cq = mb_i32(b, nq);
    int32_t a2[1] = {2}; const uint32_t ax2 = mb_i32_1d(b, a2, 1);
    uint32_t qh[KD_HEADS], oh[KD_HEADS + 1], mg[KD_KEYS], sh[KD_HEADS], mh[KD_HEADS + 1];
    for (uint32_t h = 0; h < H; h++) sh[h] = shift == KD_NONE ? KD_NONE : mb_f16_3d(b, 1, TQ, 1);
    if (shift != KD_NONE) { uint32_t i[3] = {shift, k->i0, ch}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, i, H, sh); }
    if (mask != KD_NONE) { for (int g = 0; g < G && G > 1; g++) mg[g] = mb_f16_3d(b, 1, 1, TG); kd_rows_split(k, mask, k->i2, mb_i32(b, G), G, mg); }
    for (uint32_t h = 0; h < H; h++) qh[h] = mb_f16_3d(b, 1, TQ, DH);
    { uint32_t i[3] = {q, k->i0, ch}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, i, H, qh); }
    for (uint32_t h = 0; h < H; h++) {
        uint32_t qp[65], op[65], sp[65], mp[65];
        if (shift != KD_NONE) { for (int c = 0; c < nq && nq > 1; c++) sp[c] = mb_f16_3d(b, 1, QT, 1); kd_rows_split(k, sh[h], k->i1, cq, nq, sp); }
        if (nq > 1) { for (int c = 0; c < nq; c++) qp[c] = mb_f16_3d(b, 1, QT, DH); uint32_t i[3] = {qh[h], k->i1, cq}; mb_op(b, ANEURALNETWORKS_SPLIT, 3, i, (uint32_t)nq, qp); } else qp[0] = qh[h];
        for (int c = 0; c < nq; c++) {
            uint32_t s[KD_KEYS], m = 0, sum = 0;
            for (int g = 0; g < G; g++) {
                s[g] = op_bmm3(b, qp[c], kh[(uint32_t)g * H + h], 1, QT, TG, k->f0, k->t1);
                if (mask != KD_NONE) s[g] = op_bin3(b, ANEURALNETWORKS_ADD, s[g], mg[g], 1, QT, TG, k->act);
                if (shift != KD_NONE) { m = sp[c]; continue; }
                uint32_t mx = mb_f16_3d(b, 1, QT, 1), i[3] = {s[g], ax2, k->t1};
                mb_op(b, ANEURALNETWORKS_REDUCE_MAX, 3, i, 1, &mx);
                if (g) { uint32_t j[2] = {m, mx}; mx = mb_f16_3d(b, 1, QT, 1); mb_op(b, ANEURALNETWORKS_MAXIMUM, 2, j, 1, &mx); }
                m = mx;
            }
            for (int g = 0; g < G; g++) {
                const uint32_t d = op_bin3(b, ANEURALNETWORKS_SUB, s[g], m, 1, QT, TG, k->act), e = mb_f16_3d(b, 1, QT, TG);
                mb_op(b, ANEURALNETWORKS_EXP, 1, &d, 1, &e);
                const uint32_t y = op_bmm3(b, e, vo[(uint32_t)g * H + h], 1, QT, W, k->f0, k->f0);
                sum = g ? op_bin3(b, ANEURALNETWORKS_ADD, sum, y, 1, QT, W, k->act) : y;
            }
            op[c] = sum;
            mp[c] = m;
        }
        if (nq > 1) { op[nq] = k->i1; oh[h] = mb_f16_3d(b, 1, TQ, W); mb_op(b, ANEURALNETWORKS_CONCATENATION, (uint32_t)nq + 1, op, 1, &oh[h]); } else oh[h] = op[0];
        if (mx_out) mh[h] = kd_rows_join(k, mp, nq, k->i1, 1, TQ, 1);
    }
    if (mx_out) { mh[H] = k->i0; *mx_out = mb_f16_3d(b, H, TQ, 1); mb_op(b, ANEURALNETWORKS_CONCATENATION, H + 1, mh, 1, mx_out); }
    oh[H] = k->i0;
    uint32_t all = mb_f16_3d(b, H, TQ, W), num = mb_f16_3d(b, H, TQ, DH), den = mb_f16_3d(b, H, TQ, 1);
    mb_op(b, ANEURALNETWORKS_CONCATENATION, H + 1, oh, 1, &all);
    int32_t b0[3] = {0, 0, 0}, z0[3] = {(int32_t)H, (int32_t)TQ, (int32_t)DH}, b1[3] = {0, 0, (int32_t)DH}, z1[3] = {(int32_t)H, (int32_t)TQ, 1};
    { uint32_t i[3] = {all, mb_i32_1d(b, b0, 3), mb_i32_1d(b, z0, 3)}; mb_op(b, ANEURALNETWORKS_SLICE, 3, i, 1, &num); }
    { uint32_t i[3] = {all, mb_i32_1d(b, b1, 3), mb_i32_1d(b, z1, 3)}; mb_op(b, ANEURALNETWORKS_SLICE, 3, i, 1, &den); }
    if (sum_out) *sum_out = den;
    const uint32_t tn = kd_rows_turn(k, op_bin3(b, ANEURALNETWORKS_DIV, num, den, H, TQ, DH, k->act), TQ, H, DH);
    uint32_t r = mb_f16_2d(b, TQ, H * DH), i[2] = {tn, flat};
    mb_op(b, ANEURALNETWORKS_RESHAPE, 2, i, 1, &r);
    return r;
}
static void kd_rows_consts(KdRows *k, MBuilder *b, uint32_t D) {
    int32_t a1[1] = {1}, p1[3] = {1, 0, 2};
    k->b = b;
    k->act = mb_i32(b, ANEURALNETWORKS_FUSED_NONE); k->f0 = mb_bool(b, 0); k->t1 = mb_bool(b, 1); k->beta1 = mb_f16_scalar(b, 1.0f); k->axn = mb_i32(b, -1);
    k->i0 = mb_i32(b, 0); k->i1 = mb_i32(b, 1); k->i2 = mb_i32(b, 2); k->i3 = mb_i32(b, 3);
    k->ax1 = mb_i32_1d(b, a1, 1); k->p102 = mb_i32_1d(b, p1, 3);
    k->csq = mb_const_f16_s(b, sqrtf((float)D), 2); k->crms = mb_const_f16_s(b, 0.0625f, 3);
}
enum { KD_AN_NF = 4, KD_AN_MOST = 8 };
/* From the self-attention's rows sa on, by part: its output product, the attention over the text, the feed-forward -> y. The inputs as build_anima_rows_model names them */
static void anima_rows_rest(KdRows *k, uint32_t T, uint32_t C, uint32_t l1_kb, int P, const uint32_t *xp, const uint32_t *sa, uint32_t ctx, const uint32_t *sh, const uint32_t *sc, const uint32_t *gt, const uint32_t *nr, const uint32_t *w, const uint32_t *lns, uint32_t *y) {
    enum { D = 2048, H = 16, DH = 128, NF = KD_AN_NF, FC = 8192 / NF };
    MBuilder *b = k->b;
    const uint32_t TP = T / (uint32_t)P;
    const int cq_parts = kd_anima_pick_ca_nq(TP, C, l1_kb);
    int32_t s_part[3] = {(int32_t)TP, H, DH}, s_ctx[3] = {(int32_t)C, H, DH}, s_flat[2] = {(int32_t)TP, D};
    const uint32_t shp = mb_i32_1d(b, s_part, 3), shc = mb_i32_1d(b, s_ctx, 3), shf = mb_i32_1d(b, s_flat, 2);
    k->ga = mb_const_f16_s(b, 0.188885f * 1.41421356f, 2); k->gb = mb_const_f16_s(b, 2.0f * 0.7978846f, 2);
    /* the text's keys and values, once */
    uint32_t c2[2] = {mb_f16_2d(b, C, D), mb_f16_2d(b, C, D)}, ci[3] = {op_bmm2(b, ctx, w[3], C, 2 * D, k->f0, k->t1), k->i1, k->i2};
    mb_op(b, ANEURALNETWORKS_SPLIT, 3, ci, 2, c2);
    for (int m = 0; m < 2; m++) c2[m] = kd_rows_turn(k, kd_rows_shape(k, c2[m], shc, C, H, DH), H, C, DH);
    c2[0] = build_rms3(b, c2[0], nr[3], H, C, DH, k->act, k->axn, k->crms);
    /* every part's way through the block */
    for (int p = 0; p < P; p++) {
        const uint32_t so = op_bmm2(b, sa[p], w[1], TP, D, k->f0, k->t1);
        const uint32_t x1 = op_bin2(b, ANEURALNETWORKS_ADD, xp[p], op_bin2(b, ANEURALNETWORKS_MUL, so, gt[0], TP, D, k->act), TP, D, k->act);
        const uint32_t h1 = build_ln_mod(b, x1, sh[1], sc[1], lns[1], TP, D, k->act, k->ax1, k->i1, k->axn, k->csq);
        const uint32_t cq = build_rms3(b, kd_rows_turn(k, kd_rows_shape(k, op_bmm2(b, h1, w[2], TP, D, k->f0, k->t1), shp, TP, H, DH), H, TP, DH), nr[2], H, TP, DH, k->act, k->axn, k->crms);
        const uint32_t ca = build_attn(b, cq, c2[0], c2[1], 0xFFFFFFFFu, H, TP, C, DH, cq_parts, k->act, k->f0, k->t1, k->beta1, k->axn, k->p102, shf, k->i0, k->i1);
        const uint32_t x2 = op_bin2(b, ANEURALNETWORKS_ADD, x1, op_bin2(b, ANEURALNETWORKS_MUL, op_bmm2(b, ca, w[4], TP, D, k->f0, k->t1), gt[1], TP, D, k->act), TP, D, k->act);
        const uint32_t h2 = build_ln_mod(b, x2, sh[2], sc[2], lns[2], TP, D, k->act, k->ax1, k->i1, k->axn, k->csq);
        uint32_t sum = 0;
        for (int f = 0; f < NF; f++) {
            const uint32_t u = op_bmm2(b, h2, w[5 + f], TP, FC, k->f0, k->t1), au = op_bin2(b, ANEURALNETWORKS_MUL, u, k->ga, TP, FC, k->act);
            const uint32_t z = op_bin2(b, ANEURALNETWORKS_MUL, u, op_bin2(b, ANEURALNETWORKS_ADD, k->gb, op_bin2(b, ANEURALNETWORKS_MUL, au, au, TP, FC, k->act), TP, FC, k->act), TP, FC, k->act);
            const uint32_t s = mb_f16_2d(b, TP, FC);
            mb_op(b, ANEURALNETWORKS_LOGISTIC, 1, &z, 1, &s);
            const uint32_t d = op_bmm2(b, op_bin2(b, ANEURALNETWORKS_MUL, u, s, TP, FC, k->act), w[5 + NF + f], TP, D, k->f0, k->t1);
            sum = f ? op_bin2(b, ANEURALNETWORKS_ADD, sum, d, TP, D, k->act) : d;
        }
        y[p] = op_bin2(b, ANEURALNETWORKS_ADD, x2, op_bin2(b, ANEURALNETWORKS_MUL, sum, gt[2], TP, D, k->act), TP, D, k->act);
    }
}
/* The queries, keys and values of every part (its norm first), turned by their places -> [H, T, DH] each */
static void anima_rows_qkv(KdRows *k, uint32_t T, int P, const uint32_t *xp, uint32_t co, uint32_t si, uint32_t sh, uint32_t sc, uint32_t lns, const uint32_t *nr, uint32_t wq, uint32_t out[3]) {
    enum { D = 2048, H = 16, DH = 128 };
    MBuilder *b = k->b;
    const uint32_t TP = T / (uint32_t)P, cp = mb_i32(b, P);
    int32_t s_part[3] = {(int32_t)TP, H, DH};
    const uint32_t shp = mb_i32_1d(b, s_part, 3);
    uint32_t cop[KD_AN_MOST], sip[KD_AN_MOST], part[3][KD_AN_MOST];
    for (int p = 0; p < P && P > 1; p++) { cop[p] = mb_f16_3d(b, 1, TP, 64); sip[p] = mb_f16_3d(b, 1, TP, 64); }
    kd_rows_split(k, co, k->i1, cp, P, cop); kd_rows_split(k, si, k->i1, cp, P, sip);
    for (int p = 0; p < P; p++) {
        const uint32_t h = build_ln_mod(b, xp[p], sh, sc, lns, TP, D, k->act, k->ax1, k->i1, k->axn, k->csq), qkv = op_bmm2(b, h, wq, TP, 3 * D, k->f0, k->t1);
        uint32_t o[3] = {mb_f16_2d(b, TP, D), mb_f16_2d(b, TP, D), mb_f16_2d(b, TP, D)}, i[3] = {qkv, k->i1, k->i3};
        mb_op(b, ANEURALNETWORKS_SPLIT, 3, i, 3, o);
        for (int m = 0; m < 3; m++) {
            o[m] = kd_rows_turn(k, kd_rows_shape(k, o[m], shp, TP, H, DH), H, TP, DH);
            if (m < 2) o[m] = build_rope3(b, build_rms3(b, o[m], nr[m], H, TP, DH, k->act, k->axn, k->crms), cop[p], sip[p], H, TP, k->act, k->i2);
            part[m][p] = o[m];
        }
    }
    for (int m = 0; m < 3; m++) out[m] = kd_rows_join(k, part[m], P, k->i1, H, T, DH);
}
static int build_anima_rows_model(NeuronAPI *api, uint32_t T, uint32_t C, uint32_t l1_kb, int P, int own, NeuronModel **out_mdl, int *out_n_ops, int32_t **out_op_codes) {
    enum { D = 2048, CD = 1024, H = 16, DH = 128, NF = KD_AN_NF, FC = 8192 / NF };
    if (P < 1 || P > KD_AN_MOST || T % (uint32_t)P) return -1;
    const uint32_t TP = T / (uint32_t)P;
    const int nq = kd_anima_pick_nq(T, l1_kb);
    MBuilder b; mb_init(&b, api);
    KdRows k = { .b = &b };
    uint32_t in[64]; int n = 0;
    const uint32_t x = in[n++] = mb_f16_2d(&b, T, D), ctx = in[n++] = mb_f16_2d(&b, C, CD), co = in[n++] = mb_f16_3d(&b, 1, T, 64), si = in[n++] = mb_f16_3d(&b, 1, T, 64);
    uint32_t sh[3], sc[3], gt[3], nr[4], w[5 + 2 * NF], lns[3];
    for (int m = 0; m < 3; m++) { sh[m] = in[n++] = mb_f16_2d(&b, 1, D); sc[m] = in[n++] = mb_f16_2d(&b, 1, D); gt[m] = in[n++] = mb_f16_2d(&b, 1, D); }
    for (int m = 0; m < 4; m++) nr[m] = in[n++] = mb_f16_3d(&b, 1, 1, DH);
    const uint32_t wn[5] = {3 * D, D, D, 2 * D, D}, wk[5] = {D, D, D, CD, D};
    for (int i = 0; i < 5 + 2 * NF; i++) w[i] = in[n++] = i < 5 ? mb_f16_2d(&b, wn[i], wk[i]) : i < 5 + NF ? mb_f16_2d(&b, FC, D) : mb_f16_2d(&b, D, FC);
    for (int m = 0; m < 3; m++) lns[m] = in[n++] = mb_f16_2d(&b, 1, 1);

    kd_rows_consts(&k, &b, D);
    int32_t s_all[2] = {(int32_t)T, D};
    const uint32_t sha = mb_i32_1d(&b, s_all, 2), cp = mb_i32(&b, P);
    uint32_t xp[KD_AN_MOST], sa[KD_AN_MOST], y[KD_AN_MOST];
    for (int p = 0; p < P && P > 1; p++) { xp[p] = mb_f16_2d(&b, TP, D); sa[p] = mb_f16_2d(&b, TP, D); }
    kd_rows_split(&k, x, k.i0, cp, P, xp);
    uint32_t j[3];
    anima_rows_qkv(&k, T, P, xp, co, si, sh[0], sc[0], lns[0], nr, w[0], j);
    const uint32_t Q = j[0], K = j[1], V = j[2];
    uint32_t kh[KD_HEADS], vo[KD_HEADS];
    if (own) kd_rows_kv(&k, K, V, H, T, DH, 1, kh, vo);
    kd_rows_split(&k, own ? kd_rows_attn(&k, Q, kh, vo, KD_NONE, H, T, T, DH, nq, 1, sha, KD_NONE, NULL, NULL) : build_attn(&b, Q, K, V, 0xFFFFFFFFu, H, T, T, DH, nq, k.act, k.f0, k.t1, k.beta1, k.axn, k.p102, sha, k.i0, k.i1), k.i0, cp, P, sa);
    anima_rows_rest(&k, T, C, l1_kb, P, xp, sa, ctx, sh, sc, gt, nr, w, lns, y);
    const uint32_t out = kd_rows_join(&k, y, P, k.i0, 0, T, D);
    api->Model_identifyInputsAndOutputs(b.mdl, (uint32_t)n, in, 1, &out);
    const int r = b.err ? b.err : api->Model_finish(b.mdl);
    if (r) { api->Model_free(b.mdl); mb_free_meta(&b); return r; }
    *out_mdl = b.mdl;
    if (out_n_ops) *out_n_ops = b.n_ops;
    if (out_op_codes) { *out_op_codes = b.op_codes; b.op_codes = NULL; }
    mb_free_meta(&b);
    return 0;
}

/* 1: the NPU takes the graphs in parts and the hint for several cores; KD_ROWS and KD_CORES in kd_env.txt set them on another */
static int kd_parts_known(const NeuronAPI *api) { return !strcmp(api->mdla_tag, "mdla51"); }
static int kd_is55(const NeuronAPI *api) { return !strcmp(api->mdla_tag, "mdla55"); }
static int kd_is61(const NeuronAPI *api) { return !strcmp(api->mdla_tag, "mdla61"); }
/* Whether the buffers of the engine in dir come from the DMA heap */
static int kd_heap_there(NeuronAPI *api, const char *dir) {
    AhwbMem a;
    memset(&a, 0, sizeof(a)); a.bytes = 4096;
    if (!kd_read_knob(dir, "KD_HEAP", kd_is61(api)) || kd_heap_alloc(api, &a, a.bytes)) return 0;
    ahwb_free(api, &a);
    return 1;
}

/* The compiler's part of a graph, made once for a size and kept; g_making tells the app that it runs */
static _Atomic int g_making = 0;
static int kd_finish(NeuronAPI *api, NeuronCompilation *c) {
    atomic_fetch_add(&g_making, 1);
    const int r = api->Compilation_finish(c);
    atomic_fetch_sub(&g_making, 1);
    return r;
}

/* ---------------- Engine Instance ---------------- */
static _Atomic int g_abort = 0;
#include "kd_heads.inc"

typedef struct KdAnimaLora KdAnimaLora;
static void kd_anima_lora_free(KdAnimaLora *l);
static int  kd_anima_lora_has_blk(const KdAnimaLora *l, int blk);
static void kd_anima_lora_apply_mat(const KdAnimaLora *l, int blk, int mat_idx, uint16_t *W, int N, int K);
static void kd_anima_lora_log_step(const KdAnimaLora *l, double step_lora_ms, int step_lora_blks, int w_slots);

typedef struct {
    NeuronAPI api;
    CreateFromAHWB_t createAHWB;
    NeuronModel *mdl;
    NeuronCompilation *cmp;

    char dir[512];
    char wdir[512];
    int nb, T, C, fmt, use_w8a16, mlp_f, n_w, w_slots, sanity, step_count;
    int cur_T, cur_mask;
    /* the block in graphs of their own (split: the real rows they are ready for, cur_T with the padding; 0 the one graph): queries, keys and values; the attention; the rest */
    int split, no_split;
    int look, looked, once;      /* the rows whose small graphs are still to be compared with the one graph, 0 none; looked: not again; once: a first step was */
    NeuronModel *mdl_s[2];
    NeuronCompilation *cmp_s[2];
    KdHeads hd;
    uint32_t l1_kb;
    _Atomic int done;

    /* Unpacked embed [2048, 68] & final [64, 2048] in fp32 (tiny: 557 KB + 524 KB) */
    float *wemb;
    float *wfin;
    float *wfin_base;   /* clean copy of final [64, 2048] for on-the-fly LoRA reset/re-apply */
    /* Pre-scaled norms [nb][4][128] in fp16 (Q=w_q, K=w_k*sqrt(128) for L2_NORMALIZATION RMSNorm) */
    uint16_t *norms_h;

    /* On-the-fly LoRA state (NULL when no block LoRA is active -> byte-exact original path) */
    KdAnimaLora *lora;
    double step_lora_ms;
    uint16_t vec[9 * 2048 + 4 * 128 + 3];      /* the block's vectors: 3 x (shift, scale, gate), the four RMS norms, the LayerNorm scale */
    int step_lora_blks;

    /* AHWB weights (w_slots=1 streaming or 2 double-buffered; 13 matrices for F=4, 21 for F=8) */
    AhwbMem wmem[2][21];
    uint16_t *wsc[2][21]; /* per-row fp16 absmax scales when use_w8a16 == 1 */
    uint8_t *raw_wbuf;    /* scratch for file read (fp16/q8/q4/i8) */
    uint16_t *mlp_tmp;    /* 32 MB CPU scratch for unpacking before split/quant */
    size_t raw_wbytes;
    int loaded_blk[2];  /* which block index is currently resident in slot 0 / 1 (-1 = none) */

    /* Ping-pong AHWB activation buffers [2] (16 MB each) */
    AhwbMem xmem[2];
    /* Cached AHWB inputs for ctx, cos, sin, sa_mask */
    AhwbMem ctx_mem, cos_mem, sin_mem, mask_mem;
    uint64_t ctx_hash, rope_hash;
    int last_kvalid;

    double last_compile_ms;
    size_t cache_bytes;
    int cache_hit;
} DEng;

static int read_exact(const char *path, void *buf, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t got = fread(buf, 1, bytes, f);
    fclose(f);
    return got == bytes ? 0 : -2;
}

static int kd_write_file_atomic(const char *path, const void *buf, size_t len) {
    char ptmp[740];
    int n = snprintf(ptmp, sizeof(ptmp), "%s.part", path);
    if (n <= 0 || (size_t)n >= sizeof(ptmp)) return -1;
    FILE *f = fopen(ptmp, "wb");
    if (!f) return -2;
    int ok = (fwrite(buf, 1, len, f) == len);
    if (fclose(f) != 0) ok = 0;
    if (!ok) { unlink(ptmp); return -3; }
    if (rename(ptmp, path) != 0) { unlink(ptmp); return -4; }
    return 0;
}

/* A file read by several threads in pieces of up to 1 MB (whole groups of 64 rows). A part is bytes as they are (K 0), or an fp16 matrix [N, K] in the file's tiles made row by row, whole or cut into
 * parts columns, one buffer each */
typedef struct { size_t off, bytes; int K, parts; void *dst[8]; } KdPart;
typedef struct { int fd, direct, n; const KdPart *p; atomic_int next, err; } KdParts;
enum { KD_PIECE = 1 << 20, KD_READERS = 6 };
static size_t kd_piece(const KdPart *p) { const size_t group = (size_t)p->K * 128; return p->K && group <= KD_PIECE ? KD_PIECE / group * group : KD_PIECE; }
static void *kd_parts_fn(void *a_) {
    KdParts *a = (KdParts *)a_;
    uint8_t *raw = NULL, *rows;
    if (posix_memalign((void **)&raw, 4096, 2 * KD_PIECE)) { raw = NULL; atomic_store(&a->err, 1); }
    rows = raw + KD_PIECE;
    for (;;) {
        int j = atomic_fetch_add(&a->next, 1), k = 0;
        for (; k < a->n; k++) { const size_t z = kd_piece(&a->p[k]); const int c = (int)((a->p[k].bytes + z - 1) / z); if (j < c) break; j -= c; }
        if (k == a->n || atomic_load(&a->err)) break;
        const KdPart *p = &a->p[k];
        const size_t z = kd_piece(p), at = (size_t)j * z, len = p->bytes - at < z ? p->bytes - at : z;
        size_t got = 0;
        const size_t from = p->off + at;
        if (a->direct >= 0 && from % 4096 == 0) {      /* past the page cache */
            const ssize_t r = pread(a->direct, raw, (len + 4095) & ~(size_t)4095, (off_t)from);
            if (r > 0) got = (size_t)r < len ? (size_t)r & ~(size_t)4095 : len;
        }
        while (got < len) { const ssize_t r = pread(a->fd, raw + got, len - got, (off_t)(from + got)); if (r <= 0) break; got += (size_t)r; }
        if (got < len) { atomic_store(&a->err, 1); break; }
        if (!p->K) { memcpy((uint8_t *)p->dst[0] + at, raw, len); continue; }
        const size_t row = (size_t)p->K * 2, group = row * 64;
        for (size_t g = 0; g < len / group; g++) {
            const size_t r0 = (at / group + g) * 64;
            if (p->parts == 1) { kd_untile_group(raw + g * group, (uint16_t *)((uint8_t *)p->dst[0] + r0 * row), p->K); continue; }
            const size_t col = row / (size_t)p->parts;
            kd_untile_group(raw + g * group, (uint16_t *)rows, p->K);
            for (int c = 0; c < p->parts; c++) for (size_t r = 0; r < 64; r++) memcpy((uint8_t *)p->dst[c] + (r0 + r) * col, rows + r * row + (size_t)c * col, col);
        }
    }
    free(raw);
    return NULL;
}
/* A file opened for reads past the page cache, or -1: only when pages read that way are the ones the usual read gives, looked at in every file. A folder where they were not is not
 * asked again. fd: the same file opened as usual */
static int kd_open_direct(const char *p, int fd) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static uint64_t no[16];
    static int nno, said;
    const char *sl = strrchr(p, '/');
    uint64_t dh = 1469598103934665603ull;
    for (const char *c = p; sl && c < sl; c++) dh = (dh ^ (uint8_t)*c) * 1099511628211ull;
    pthread_mutex_lock(&mu);
    int known = 0;
    for (int i = 0; i < nno; i++) known |= no[i] == dh;
    pthread_mutex_unlock(&mu);
    struct stat st;
    if (known || fd < 0 || fstat(fd, &st) || st.st_size < 4096) return -1;
    const int fo = open(p, O_RDONLY | O_CLOEXEC | O_DIRECT);
    uint8_t *b = NULL;
    if (fo < 0) return -1;
    if (posix_memalign((void **)&b, 4096, 8192)) { close(fo); return -1; }
    const uint64_t pages = (uint64_t)st.st_size / 4096;
    int same = 0, bad = 0;
    for (int i = 0; i < 12 && same < 2 && !bad; i++) {
        const off_t at = (off_t)(pages * (uint64_t)(2 * i + 1) / 24 * 4096);
        if (pread(fd, b, 4096, at) != 4096) { bad = 1; break; }
        int z = 1;
        for (int j = 0; j < 4096 && z; j++) z = !b[j];
        if (z) continue;
        memset(b + 4096, 0, 4096);
        if (pread(fo, b + 4096, 4096, at) != 4096 || memcmp(b, b + 4096, 4096)) bad = 1; else same++;
    }
    free(b);
    pthread_mutex_lock(&mu);
    if (bad && nno < 16) no[nno++] = dh;
    const int say = !(said & (bad ? 1 : 2));
    said |= bad ? 1 : 2;
    pthread_mutex_unlock(&mu);
    if (say) kd_note(bad ? "files: read through the page cache, past it they come out wrong here" : "files: read past the page cache");
    if (!bad && same) return fo;
    close(fo);
    return -1;
}
static int kd_read_parts(const char *path, const KdPart *p, int n) {
    KdParts a = { .fd = open(path, O_RDONLY | O_CLOEXEC), .direct = -1, .n = n, .p = p };
    if (a.fd < 0) return -1;
    a.direct = kd_open_direct(path, a.fd);
    pthread_t th[KD_READERS]; int nt = 0;
    while (nt < KD_READERS - 1 && pthread_create(&th[nt], NULL, kd_parts_fn, &a) == 0) nt++;
    kd_parts_fn(&a);
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    close(a.fd);
    if (a.direct >= 0) close(a.direct);
    return atomic_load(&a.err) ? -2 : 0;
}

/* The graphs an older version kept in dir: files named prefix...bin that do not end in end */
static void kd_forget_old(const char *dir, const char *prefix, const char *end) {
    DIR *d = opendir(dir);
    if (!d) return;
    for (struct dirent *f; (f = readdir(d));) {
        const size_t n = strlen(f->d_name), m = strlen(end);
        char p[900];
        if (strncmp(f->d_name, prefix, strlen(prefix)) || n < m || strcmp(f->d_name + n - 4, ".bin") || !strcmp(f->d_name + n - m, end)) continue;
        snprintf(p, sizeof(p), "%s/%s", dir, f->d_name);
        unlink(p);
    }
    closedir(d);
}

/* Read weights_b<blk>.f16 (fp16/q8/q4/i8) and unpack directly into locked AHWB buffers of slot */
static int load_block_into_slot(DEng *e, int blk, int slot) {
    if (e->loaded_blk[slot] == blk) return 0;
    const int D = 2048, CD = 1024, F = 8192, fmt = e->fmt;
    const int nf = e->mlp_f, FC = F / nf, n_w = e->n_w;
    char path[640];
    snprintf(path, sizeof(path), "%s/weights_b%d.f16", e->wdir[0] ? e->wdir : e->dir, blk);
    const KdAnimaLora *lora = kd_anima_lora_has_blk(e->lora, blk) ? e->lora : NULL;
    const int straight = fmt == 0 && !lora && !e->use_w8a16;      /* read into the graph's matrices at once */
    const KdPart whole = { 0, e->raw_wbytes, 0, 1, { e->raw_wbuf } };
    if (!straight && kd_read_parts(path, &whole, 1) != 0) {
        LOGE("read failed: %s (expected %zu bytes, fmt=%d)", path, e->raw_wbytes, fmt);
        return -1;
    }

    void *dst[21] = {0};
    for (int i = 0; i < n_w; i++) {
        if (kd_lock(&e->wmem[slot][i], AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, &dst[i]) != 0 || !dst[i]) {
            for (int j = 0; j < i; j++) kd_unlock(&e->wmem[slot][j]);
            return -2;
        }
    }
    const uint8_t *p = e->raw_wbuf;
    double lora_ms = 0.0;
    #define KD_APPLY_LORA_MAT(mat_idx, wptr, nrows, ncols) do { \
        if (lora) { \
            double tl0_ = now_ms(); \
            kd_anima_lora_apply_mat(lora, blk, (mat_idx), (wptr), (nrows), (ncols)); \
            lora_ms += now_ms() - tl0_; \
        } \
    } while (0)

    if (straight) {
        const size_t dd = (size_t)D * D * 2, mlp = (size_t)F * D * 2;
        KdPart q[5 + 8 + 1] = {{ 0, 3 * dd, D, 1, { dst[0] } }, { 3 * dd, dd, D, 1, { dst[1] } }, { 4 * dd, dd, D, 1, { dst[2] } }, { 5 * dd, dd, CD, 1, { dst[3] } }, { 6 * dd, dd, D, 1, { dst[4] } }};
        int n = 5;
        for (int c = 0; c < nf; c++) q[n++] = (KdPart){ 7 * dd + (size_t)c * (mlp / nf), mlp / nf, D, 1, { dst[5 + c] } };
        q[n] = (KdPart){ 7 * dd + mlp, mlp, F, nf, { 0 } };
        for (int c = 0; c < nf; c++) q[n].dst[c] = dst[5 + nf + c];
        if (kd_read_parts(path, q, n + 1)) {
            for (int i = 0; i < n_w; i++) kd_unlock(&e->wmem[slot][i]);
            LOGE("read failed: %s", path);
            return -1;
        }
    } else if (e->use_w8a16) {
        int8_t *wqkv = (int8_t *)dst[0];
        int8_t *wckv = (int8_t *)dst[3];
        for (int q = 0; q < 3; q++) {
            kd_unpack_mat_f16_mt(p, e->mlp_tmp, D, D, fmt); p += kd_wbytes((size_t)D * D, fmt);
            KD_APPLY_LORA_MAT(q, e->mlp_tmp, D, D);
            kd_quant_mat_f16_to_q8(e->mlp_tmp, wqkv + (size_t)q * D * D, e->wsc[slot][0] + q * D, D, D);
        }
        kd_unpack_mat_f16_mt(p, e->mlp_tmp, D, D, fmt); p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(3, e->mlp_tmp, D, D);
        kd_quant_mat_f16_to_q8(e->mlp_tmp, (int8_t *)dst[1], e->wsc[slot][1], D, D);
        kd_unpack_mat_f16_mt(p, e->mlp_tmp, D, D, fmt); p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(4, e->mlp_tmp, D, D);
        kd_quant_mat_f16_to_q8(e->mlp_tmp, (int8_t *)dst[2], e->wsc[slot][2], D, D);
        for (int q = 0; q < 2; q++) {
            kd_unpack_mat_f16_mt(p, e->mlp_tmp, D, CD, fmt); p += kd_wbytes((size_t)D * CD, fmt);
            KD_APPLY_LORA_MAT(5 + q, e->mlp_tmp, D, CD);
            kd_quant_mat_f16_to_q8(e->mlp_tmp, wckv + (size_t)q * D * CD, e->wsc[slot][3] + q * D, D, CD);
        }
        kd_unpack_mat_f16_mt(p, e->mlp_tmp, D, D, fmt); p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(7, e->mlp_tmp, D, D);
        kd_quant_mat_f16_to_q8(e->mlp_tmp, (int8_t *)dst[4], e->wsc[slot][4], D, D);
        kd_unpack_mat_f16_mt(p, e->mlp_tmp, F, D, fmt); p += kd_wbytes((size_t)F * D, fmt);
        KD_APPLY_LORA_MAT(8, e->mlp_tmp, F, D);
        for (int c = 0; c < nf; c++)
            kd_quant_mat_f16_to_q8(e->mlp_tmp + (size_t)c * FC * D, (int8_t *)dst[5 + c], e->wsc[slot][5 + c], FC, D);
        kd_unpack_mat_f16_mt(p, e->mlp_tmp, D, F, fmt); p += kd_wbytes((size_t)D * F, fmt);
        KD_APPLY_LORA_MAT(9, e->mlp_tmp, D, F);
        for (int c = 0; c < nf; c++) {
            int8_t *dc = (int8_t *)dst[5 + nf + c];
            uint16_t *sc = e->wsc[slot][5 + nf + c];
            for (int r2 = 0; r2 < D; r2++) {
                const uint16_t *sr = e->mlp_tmp + (size_t)r2 * F + (size_t)c * FC;
                int8_t *qr = dc + (size_t)r2 * FC;
                float mx = 0.0f;
                for (int k = 0; k < FC; k++) { float a = fabsf(h2f(sr[k])); if (a > mx) mx = a; }
                if (mx < 1e-8f) mx = 1e-8f;
                sc[r2] = f2h(mx);
                const float inv = 127.0f / mx;
                for (int k = 0; k < FC; k++) {
                    int iv = (int)lrintf(h2f(sr[k]) * inv);
                    if (iv < -127) iv = -127; else if (iv > 127) iv = 127;
                    qr[k] = (int8_t)iv;
                }
            }
        }
    } else {
        uint16_t *wqkv = (uint16_t *)dst[0];
        uint16_t *wckv = (uint16_t *)dst[3];
        kd_unpack_mat_f16_mt(p, wqkv + 0 * (size_t)D * D, D, D, fmt);  p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(0, wqkv + 0 * (size_t)D * D, D, D);
        kd_unpack_mat_f16_mt(p, wqkv + 1 * (size_t)D * D, D, D, fmt);  p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(1, wqkv + 1 * (size_t)D * D, D, D);
        kd_unpack_mat_f16_mt(p, wqkv + 2 * (size_t)D * D, D, D, fmt);  p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(2, wqkv + 2 * (size_t)D * D, D, D);
        kd_unpack_mat_f16_mt(p, (uint16_t *)dst[1], D, D, fmt);        p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(3, (uint16_t *)dst[1], D, D);
        kd_unpack_mat_f16_mt(p, (uint16_t *)dst[2], D, D, fmt);        p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(4, (uint16_t *)dst[2], D, D);
        kd_unpack_mat_f16_mt(p, wckv + 0 * (size_t)D * CD, D, CD, fmt); p += kd_wbytes((size_t)D * CD, fmt);
        KD_APPLY_LORA_MAT(5, wckv + 0 * (size_t)D * CD, D, CD);
        kd_unpack_mat_f16_mt(p, wckv + 1 * (size_t)D * CD, D, CD, fmt); p += kd_wbytes((size_t)D * CD, fmt);
        KD_APPLY_LORA_MAT(6, wckv + 1 * (size_t)D * CD, D, CD);
        kd_unpack_mat_f16_mt(p, (uint16_t *)dst[4], D, D, fmt);        p += kd_wbytes((size_t)D * D, fmt);
        KD_APPLY_LORA_MAT(7, (uint16_t *)dst[4], D, D);
        /* MLP1 [8192, 2048] -> nf contiguous [FC, 2048] row chunks */
        kd_unpack_mat_f16_mt(p, e->mlp_tmp, F, D, fmt);                p += kd_wbytes((size_t)F * D, fmt);
        KD_APPLY_LORA_MAT(8, e->mlp_tmp, F, D);
        for (int c = 0; c < nf; c++) memcpy(dst[5 + c], e->mlp_tmp + (size_t)c * FC * D, (size_t)FC * D * 2);
        /* MLP2 [2048, 8192] -> nf [2048, FC] column slices */
        kd_unpack_mat_f16_mt(p, e->mlp_tmp, D, F, fmt);                p += kd_wbytes((size_t)D * F, fmt);
        KD_APPLY_LORA_MAT(9, e->mlp_tmp, D, F);
        for (int c = 0; c < nf; c++) {
            uint16_t *dc = (uint16_t *)dst[5 + nf + c];
            for (int r2 = 0; r2 < D; r2++) memcpy(dc + (size_t)r2 * FC, e->mlp_tmp + (size_t)r2 * F + (size_t)c * FC, (size_t)FC * 2);
        }
    }
    #undef KD_APPLY_LORA_MAT
    if (lora) { e->step_lora_ms += lora_ms; e->step_lora_blks++; }
    for (int i = 0; i < n_w; i++) kd_unlock(&e->wmem[slot][i]);
    e->loaded_blk[slot] = blk;
    return 0;
}

/* A run of the graph: rows from xmem[k] to the other one, the weights of w_slot, the vectors of e->vec. Every call of the NPU's runtime comes from the one thread */
static int deng_bind(DEng *e, int k, int w_slot, NeuronExecution **out) {
    enum { D = 2048, DH = 128 };
    const size_t T = (size_t)e->cur_T;
    const uint16_t *vec = e->vec;
    NeuronExecution *x = NULL;
    int n = 0, r = e->api.Execution_create(e->cmp, &x);
    if (r) return r;
    if (e->api.Execution_setBoostHint) e->api.Execution_setBoostHint(x, 100);
    if (e->api.Execution_setPreference) e->api.Execution_setPreference(x, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
    r = e->api.Execution_setInputFromMemory(x, n++, NULL, e->xmem[k].mem, 0, T * D * 2);
    if (!r) r = e->api.Execution_setInputFromMemory(x, n++, NULL, e->ctx_mem.mem, 0, e->ctx_mem.bytes);
    if (!r) r = e->api.Execution_setInputFromMemory(x, n++, NULL, e->cos_mem.mem, 0, T * 64 * 2);
    if (!r) r = e->api.Execution_setInputFromMemory(x, n++, NULL, e->sin_mem.mem, 0, T * 64 * 2);
    if (!r && e->cur_mask) r = e->api.Execution_setInputFromMemory(x, n++, NULL, e->mask_mem.mem, 0, T * 2);
    for (int m = 0; m < 9 && !r; m++) r = e->api.Execution_setInput(x, n++, NULL, vec + (size_t)m * D, D * 2);
    for (int m = 0; m < 4 && !r; m++) r = e->api.Execution_setInput(x, n++, NULL, vec + 9 * D + (size_t)m * DH, DH * 2);
    for (int w = 0; w < e->n_w && !r; w++) r = e->api.Execution_setInputFromMemory(x, n++, NULL, e->wmem[w_slot][w].mem, 0, e->wmem[w_slot][w].bytes);
    if (e->use_w8a16) {
        const int nf = e->mlp_f;
        for (int w = 0; w < e->n_w && !r; w++) {
            const size_t rows = w == 0 ? 3 * D : w == 3 ? 2 * D : w >= 5 && w < 5 + nf ? 8192 / nf : D;
            r = e->api.Execution_setInput(x, n++, NULL, e->wsc[w_slot][w], rows * 2);
        }
    }
    for (int m = 0; m < 3 && !r; m++) r = e->api.Execution_setInput(x, n++, NULL, vec + 9 * D + 4 * DH + m, 2);
    if (!r) r = e->api.Execution_setOutputFromMemory(x, 0, NULL, e->xmem[k ^ 1].mem, 0, T * D * 2);
    if (r) { e->api.Execution_free(x); return r; }
    *out = x;
    return 0;
}

typedef struct { DEng *e; int blk, slot, err; } PrefetchArg;
static void *prefetch_fn(void *a_) {
    PrefetchArg *a = (PrefetchArg *)a_;
    a->err = load_block_into_slot(a->e, a->blk, a->slot);
    return NULL;
}

static inline float kd_dot_f32(const float *a, const float *b, int K);
/* T rows given out 64 at a time to KD_ROW_THREADS threads */
enum { KD_ROW_THREADS = 8, KD_ROW_PIECE = 64 };
typedef struct KdRowJob { void (*fn)(const struct KdRowJob *, int t0, int t1); const void *in; void *out; const float *w, *v; int T, D; atomic_int next; } KdRowJob;
static void *kd_row_fn(void *a_) {
    KdRowJob *j = (KdRowJob *)a_;
    for (int t; (t = atomic_fetch_add(&j->next, KD_ROW_PIECE)) < j->T;) j->fn(j, t, t + KD_ROW_PIECE < j->T ? t + KD_ROW_PIECE : j->T);
    return NULL;
}
static void kd_row_go(KdRowJob *j) {
    pthread_t th[KD_ROW_THREADS]; int n = 0;
    atomic_store(&j->next, 0);
    while (n < KD_ROW_THREADS - 1 && pthread_create(&th[n], NULL, kd_row_fn, j) == 0) n++;
    kd_row_fn(j);
    for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
}
/* embed: x[t, d] = sum_{k=0..67} pat[t, k] * wemb[d, k] -> fp16 */
static void embed_rows(const KdRowJob *j, int t0, int t1) {
    for (int t = t0; t < t1; t++) {
        const float *pt = (const float *)j->in + (size_t)t * 68;
        uint16_t *ot = (uint16_t *)j->out + (size_t)t * j->D;
        for (int d = 0; d < j->D; d++) ot[d] = f2h(kd_dot_f32(pt, j->w + (size_t)d * 68, 68));
    }
}
/* final: res[t, n] = (LN(x[t]) * (1 + scale) + shift) @ wfin[n]^T; v: shift, scale */
static void final_rows(const KdRowJob *j, int t0, int t1) {
    const int D = j->D;
    const float *shf = j->v, *scl = j->v + D;
    const float eps = 1e-6f / 256.f;
    float tmp[2048];
    for (int t = t0; t < t1; t++) {
        const uint16_t *xt = (const uint16_t *)j->in + (size_t)t * D;
        float32x4_t s = vdupq_n_f32(0.f);
        for (int d = 0; d < D; d += 4) { const float32x4_t v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(xt + d))); vst1q_f32(tmp + d, v); s = vaddq_f32(s, v); }
        const float32x4_t mean = vdupq_n_f32(vaddvq_f32(s) / (float)D);
        for (int d = 0; d < D; d += 4) vst1q_f32(tmp + d, vsubq_f32(vld1q_f32(tmp + d), mean));
        const float rstd = 1.0f / sqrtf(kd_dot_f32(tmp, tmp, D) / (float)D + eps);
        for (int d = 0; d < D; d++) tmp[d] = tmp[d] * rstd * (1.0f + scl[d]) + shf[d];
        float *rt = (float *)j->out + (size_t)t * 64;
        for (int n = 0; n < 64; n++) rt[n] = kd_dot_f32(tmp, j->w + (size_t)n * D, D);
    }
}

static void deng_split_free(DEng *e);
static void deng_free(DEng *e) {
    if (!e) return;
    kd_exec_drop(); g_heap = 0;
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 21; i++) { ahwb_free(&e->api, &e->wmem[s][i]); free(e->wsc[s][i]); }
        ahwb_free(&e->api, &e->xmem[s]);
    }
    ahwb_free(&e->api, &e->ctx_mem);
    ahwb_free(&e->api, &e->cos_mem);
    ahwb_free(&e->api, &e->sin_mem);
    ahwb_free(&e->api, &e->mask_mem);
    if (e->cmp) e->api.Compilation_free(e->cmp);
    if (e->mdl) e->api.Model_free(e->mdl);
    deng_split_free(e);
    kd_anima_lora_free(e->lora);
    free(e->wemb); free(e->wfin); free(e->wfin_base); free(e->norms_h); free(e->raw_wbuf); free(e->mlp_tmp);
    free(e);
}

/* Restore compiled MDLA block graph for (want_T, want_mask) from disk cache OR compile once and save.
 * parts: the rows in that many parts (build_anima_rows_model), 0 the block as one */
static int deng_graph_of(DEng *e, int want_T, int want_mask, int parts) {
    if (e->cmp) { e->api.Compilation_free(e->cmp); e->cmp = NULL; }
    if (e->mdl) { e->api.Model_free(e->mdl); e->mdl = NULL; }
    e->cur_T = 0; e->cur_mask = 0; e->cache_hit = 0; e->cache_bytes = 0;

    char cpath[640];
    snprintf(cpath, sizeof(cpath), "%s/kd_anima_%s_l1%u_%s_t%d_c%d%s%s_p%d_v8.bin",
             e->dir, e->api.mdla_tag, e->l1_kb, e->use_w8a16 ? "w8a16" : "fp16",
             want_T, e->C, want_mask ? "_m" : "", (e->mlp_f == 8) ? "_f8" : "", parts);
    double t0 = now_ms();
    int restored = 0;
    struct stat st;
    if (e->api.Model_restoreFromCompiledNetwork && stat(cpath, &st) == 0) {
        if (st.st_size <= 1024) {
            LOGI("anima removing tiny corrupt cache %s (%lld B)", cpath, (long long)st.st_size);
            unlink(cpath);
        } else {
            void *cbuf = malloc((size_t)st.st_size);
            if (cbuf) {
                int rd_ok = (read_exact(cpath, cbuf, (size_t)st.st_size) == 0);
                int rr = rd_ok ? e->api.Model_restoreFromCompiledNetwork(&e->mdl, &e->cmp, cbuf, (size_t)st.st_size) : -1;
                if (rr == 0 && e->mdl && e->cmp) {
                    restored = 1;
                    e->cache_hit = 1;
                    e->cache_bytes = (size_t)st.st_size;
                    e->last_compile_ms = now_ms() - t0;
                } else {
                    if (e->cmp) { e->api.Compilation_free(e->cmp); e->cmp = NULL; }
                    if (e->mdl) { e->api.Model_free(e->mdl); e->mdl = NULL; }
                    LOGI("anima cache restore failed (rd=%d rr=%d) -> unlinking %s", rd_ok, rr, cpath);
                    unlink(cpath);
                }
                free(cbuf);
            }
        }
    }
    if (!restored) {
        t0 = now_ms();
        int n_ops = 0;
        int32_t *op_codes = NULL;
        int r = parts ? build_anima_rows_model(&e->api, (uint32_t)want_T, (uint32_t)e->C, e->l1_kb, parts, kd_read_knob(e->dir, "KD_SM", 1), &e->mdl, &n_ops, &op_codes)
                      : build_anima_block_model(&e->api, (uint32_t)want_T, (uint32_t)e->C, want_mask, e->l1_kb, e->use_w8a16, &e->mdl, &n_ops, &op_codes);
        if (!r) r = kd_check_model_supported(&e->api, e->mdl, op_codes, n_ops, "anima_blk");
        free(op_codes);
        const NeuronDevice *d = e->api.mdla;
        if (!r) r = e->api.Compilation_createForDevices(e->mdl, &d, 1, &e->cmp);
        if (!r) e->api.Compilation_setPreference(e->cmp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
        if (!r && e->api.Compilation_setPriority) e->api.Compilation_setPriority(e->cmp, ANEURALNETWORKS_PRIORITY_HIGH);
        if (!r && e->api.Compilation_setL1MemorySizeKb) e->api.Compilation_setL1MemorySizeKb(e->cmp, e->l1_kb);
        if (!r && e->api.Compilation_setOptimizationString) e->api.Compilation_setOptimizationString(e->cmp, "--opt 3");
        if (!r && e->api.Compilation_setOptimizationHint && kd_read_knob(e->dir, "KD_CORES", kd_parts_known(&e->api))) e->api.Compilation_setOptimizationHint(e->cmp, 1);
        if (!r) r = kd_finish(&e->api, e->cmp);
        e->last_compile_ms = now_ms() - t0;
        if (r) {
            LOGE("MDLA compile failed T=%d mask=%d parts=%d rc=%d (%.0f ms)", want_T, want_mask, parts, r, e->last_compile_ms);
            if (e->cmp) { e->api.Compilation_free(e->cmp); e->cmp = NULL; }
            if (e->mdl) { e->api.Model_free(e->mdl); e->mdl = NULL; }
            return r;
        }
        if (e->api.Compilation_getCompiledNetworkSize && e->api.Compilation_storeCompiledNetwork) {
            size_t csz = 0;
            if (e->api.Compilation_getCompiledNetworkSize(e->cmp, &csz) == 0 && csz > 0) {
                void *cbuf = malloc(csz);
                if (cbuf && e->api.Compilation_storeCompiledNetwork(e->cmp, cbuf, csz) == 0) {
                    int wr = kd_write_file_atomic(cpath, cbuf, csz);
                    if (wr != 0) LOGI("anima cache write failed rc=%d (%s)", wr, cpath);
                    e->cache_bytes = csz;
                }
                free(cbuf);
            }
        }
    }
    e->cur_T = want_T;
    e->cur_mask = want_mask;
    LOGI("graph T=%d mask=%d parts=%d | %s %.1f ms (cache %.1f KB)",
         want_T, want_mask, parts, e->cache_hit ? "cache-restore" : "compile", e->last_compile_ms, e->cache_bytes / 1024.0);
    return 0;
}
typedef struct { NeuronAPI *api; uint32_t T, C, l1_kb, heads; int P, rest; } KdAnimaArg;
/* rest 0: x, cos, sin, shift, scale, two norms, w_qkv, the LayerNorm scale -> queries, keys, values [heads, T, 128]. rest 1: x, the attention's rows [T, heads 128], the text,
 * gate, (shift, scale, gate) x 2, two norms, the twelve other matrices, two LayerNorm scales -> x */
static int deng_split_build(void *a_, NeuronModel **m, int *n_ops, int32_t **op_codes) {
    enum { D = 2048, CD = 1024, H = 16 };
    const KdAnimaArg *a = (const KdAnimaArg *)a_;
    const uint32_t T = a->T, TP = T / (uint32_t)a->P, groups = H / a->heads;
    if (T % (uint32_t)a->P || a->P > KD_AN_MOST) return -1;
    MBuilder b; mb_init(&b, a->api);
    KdRows k;
    memset(&k, 0, sizeof(k));
    uint32_t in[48], out[3 * KD_HD_GROUPS], ao[KD_HD_GROUPS], xp[KD_AN_MOST], sa[KD_AN_MOST], y[KD_AN_MOST], w[5 + 2 * KD_AN_NF], v[7], nr[4], lns[3];
    int n = 0, no = 0;
    const uint32_t x = in[n++] = mb_f16_2d(&b, T, D);
    uint32_t co = 0, si = 0, ctx = 0;
    if (!a->rest) {
        co = in[n++] = mb_f16_3d(&b, 1, T, 64); si = in[n++] = mb_f16_3d(&b, 1, T, 64);
        for (int i = 0; i < 2; i++) v[i] = in[n++] = mb_f16_2d(&b, 1, D);
        for (int i = 0; i < 2; i++) nr[i] = in[n++] = mb_f16_3d(&b, 1, 1, 128);
        w[0] = in[n++] = mb_f16_2d(&b, 3 * D, D);
        lns[0] = in[n++] = mb_f16_2d(&b, 1, 1);
    } else {
        for (uint32_t i = 0; i < groups; i++) ao[i] = in[n++] = mb_f16_2d(&b, T, a->heads * 128);
        ctx = in[n++] = mb_f16_2d(&b, a->C, CD);
        for (int i = 0; i < 7; i++) v[i] = in[n++] = mb_f16_2d(&b, 1, D);
        for (int i = 2; i < 4; i++) nr[i] = in[n++] = mb_f16_3d(&b, 1, 1, 128);
        w[1] = in[n++] = mb_f16_2d(&b, D, D); w[2] = in[n++] = mb_f16_2d(&b, D, D); w[3] = in[n++] = mb_f16_2d(&b, 2 * D, CD); w[4] = in[n++] = mb_f16_2d(&b, D, D);
        for (int i = 0; i < KD_AN_NF; i++) w[5 + i] = in[n++] = mb_f16_2d(&b, 8192 / KD_AN_NF, D);
        for (int i = 0; i < KD_AN_NF; i++) w[5 + KD_AN_NF + i] = in[n++] = mb_f16_2d(&b, D, 8192 / KD_AN_NF);
        for (int i = 1; i < 3; i++) lns[i] = in[n++] = mb_f16_2d(&b, 1, 1);
    }
    kd_rows_consts(&k, &b, D);
    const uint32_t cp = mb_i32(&b, a->P), cg = mb_i32(&b, (int32_t)groups);
    for (int p = 0; p < a->P && a->P > 1; p++) xp[p] = mb_f16_2d(&b, TP, D);
    kd_rows_split(&k, x, k.i0, cp, a->P, xp);
    if (!a->rest) {
        uint32_t j[3];
        anima_rows_qkv(&k, T, a->P, xp, co, si, v[0], v[1], lns[0], nr, w[0], j);
        no = 3 * (int)groups;
        for (int i = 0; i < no && groups > 1; i++) out[i] = mb_f16_3d(&b, a->heads, T, 128);
        for (int i = 0; i < 3; i++) kd_rows_split(&k, j[i], k.i0, cg, (int)groups, out + (uint32_t)i * groups);
    } else {
        const uint32_t sh[3] = {0, v[1], v[4]}, sc[3] = {0, v[2], v[5]}, gt[3] = {v[0], v[3], v[6]};
        for (int p = 0; p < a->P && a->P > 1; p++) sa[p] = mb_f16_2d(&b, TP, D);
        kd_rows_split(&k, kd_rows_join(&k, ao, (int)groups, k.i1, 0, T, D), k.i0, cp, a->P, sa);
        anima_rows_rest(&k, T, a->C, a->l1_kb, a->P, xp, sa, ctx, sh, sc, gt, nr, w, lns, y);
        out[no++] = kd_rows_join(&k, y, a->P, k.i0, 0, T, D);
    }
    a->api->Model_identifyInputsAndOutputs(b.mdl, (uint32_t)n, in, (uint32_t)no, out);
    const int r = b.err ? b.err : a->api->Model_finish(b.mdl);
    if (r) { a->api->Model_free(b.mdl); mb_free_meta(&b); return r; }
    *m = b.mdl; *n_ops = b.n_ops; *op_codes = b.op_codes; b.op_codes = NULL;
    mb_free_meta(&b);
    return 0;
}
static void deng_split_free(DEng *e) {
    kd_exec_drop();
    for (int i = 0; i < 2; i++) kd_graph_free(&e->api, &e->mdl_s[i], &e->cmp_s[i]);
    kd_heads_close(&e->hd);
    e->split = 0;
}
enum { KD_AN_PAD = 256 };      /* the most rows kd_heads_pad adds to a picture's */
/* What the comparison of the small graphs for T rows with the one graph said, kept beside them: 1 the same, 2 the same when no runs are kept, 0 not, -1 none yet */
static void deng_known_path(const DEng *e, int T, char *p, size_t n) { snprintf(p, n, "%s/kd_anima_%s_l1%u_like_t%d_v8.bin", e->dir, e->api.mdla_tag, e->l1_kb, T); }
static int deng_known(const DEng *e, int T) {
    char p[800], c = 0;
    deng_known_path(e, T, p, sizeof(p));
    return read_exact(p, &c, 1) || c < '0' || c > '2' ? -1 : c - '0';
}
/* The small graphs for valid rows, all or none */
static int deng_split_ensure(DEng *e, int valid) {
    if (e->split == valid && !e->no_split) return 0;
    if (e->no_split || e->use_w8a16 || e->mlp_f != KD_AN_NF || valid < 1024 || valid > e->T || !kd_read_knob(e->dir, "KD_SPLIT", kd_parts_known(&e->api) || kd_is55(&e->api) || kd_is61(&e->api))) return -1;
    const int base = (valid + 3) & ~3, add = kd_heads_pad(base, e->l1_kb), T = base + add;
    if (add < 0 || T > e->T + KD_AN_PAD) return -1;
    const int known = deng_known(e, T);
    if (known == 0) return -1;
    if (known == 2) { kd_exec_drop(); g_keep = 0; g_alone = 1; }
    if (e->split && e->hd.L == T) { e->split = valid; return 0; }
    deng_split_free(e);
    const double t0 = now_ms();
    int r = kd_heads_open(&e->hd, &e->api, e->createAHWB, e->dir, "kd_anima", "_v8.bin", e->l1_kb, T, 16, e->nb);
    e->hd.strict = 1;
    for (int i = 0; i < 2 && !r; i++) {
        KdAnimaArg a = { &e->api, (uint32_t)T, (uint32_t)e->C, e->l1_kb, (uint32_t)e->hd.heads, kd_read_knob(e->dir, i ? "KD_PR" : "KD_PQ", i && kd_is61(&e->api) ? 1 : T >= 2048 ? 4 : 2), i };
        char path[800];
        snprintf(path, sizeof(path), "%s/kd_anima_%s_l1%u_%s_t%d_c%d_a%d_v8.bin", e->dir, e->api.mdla_tag, e->l1_kb, i ? "o" : "q", T, e->C, e->hd.heads);
        r = kd_graph(&e->api, path, i ? "rest" : "qkv", e->l1_kb, 1, deng_split_build, &a, &e->mdl_s[i], &e->cmp_s[i]);
    }
    if (r) { deng_split_free(e); e->no_split = 1; kd_note("anima: %d rows go through one graph (%d)", valid, r); return r; }
    e->split = valid; e->cur_T = T; e->cur_mask = 0;
    e->look = known < 0 && !e->looked && kd_read_knob(e->dir, "KD_LOOK", !kd_parts_known(&e->api)) ? T : 0;
    e->last_compile_ms = now_ms() - t0; e->cache_hit = e->last_compile_ms < 2000.0;
    if (e->cmp) { e->api.Compilation_free(e->cmp); e->cmp = NULL; }
    if (e->mdl) { e->api.Model_free(e->mdl); e->mdl = NULL; }
    return 0;
}
/* A block through them: rows from xmem[k] to the other one, the weights of w_slot, the vectors of e->vec */
static int deng_split_run(DEng *e, int block, int k, int w_slot, double *ms) {
    enum { D = 2048 };
    const size_t T = (size_t)e->cur_T, x_b = T * D * 2, g_b = T * (size_t)e->hd.heads * 256;
    const uint16_t *v = e->vec, *nr = v + 9 * D, *ln = nr + 4 * 128;
    KdBind in[48], out[3 * KD_HD_GROUPS];
    int n = 0, no = 0;
    in[n++] = kd_mem(&e->xmem[k], x_b); in[n++] = kd_mem(&e->cos_mem, T * 128); in[n++] = kd_mem(&e->sin_mem, T * 128);
    in[n++] = kd_vals(v, D); in[n++] = kd_vals(v + D, D); in[n++] = kd_vals(nr, 128); in[n++] = kd_vals(nr + 128, 128);
    in[n++] = kd_mem(&e->wmem[w_slot][0], e->wmem[w_slot][0].bytes); in[n++] = kd_vals(ln, 1);
    for (int m = 0; m < 3; m++) for (int i = 0; i < e->hd.groups; i++) out[no++] = kd_mem(&e->hd.g[m][i], g_b);
    int r = kd_exec(&e->api, e->cmp_s[0], "anima qkv", in, n, out, no, ms);
    if (!r) r = kd_heads_run(&e->hd, block, ms);
    if (r) return r;
    n = 0;
    in[n++] = kd_mem(&e->xmem[k], x_b);
    for (int i = 0; i < e->hd.groups; i++) in[n++] = kd_mem(&e->hd.ao[i], g_b);
    in[n++] = kd_mem(&e->ctx_mem, e->ctx_mem.bytes);
    for (int i = 2; i < 9; i++) in[n++] = kd_vals(v + (size_t)i * D, D);
    in[n++] = kd_vals(nr + 256, 128); in[n++] = kd_vals(nr + 384, 128);
    for (int i = 1; i < e->n_w; i++) in[n++] = kd_mem(&e->wmem[w_slot][i], e->wmem[w_slot][i].bytes);
    in[n++] = kd_vals(ln + 1, 1); in[n++] = kd_vals(ln + 2, 1);
    out[0] = kd_mem(&e->xmem[k ^ 1], x_b);
    return kd_exec(&e->api, e->cmp_s[1], "anima rest", in, n, out, 1, ms);
}

/* valid: the picture's rows; want_T, want_mask: how the one graph would take them */
static int deng_ensure_graph(DEng *e, int valid, int want_T, int want_mask) {
    const int keep = !g_alone && kd_read_knob(e->dir, "KD_KEEP", (kd_is55(&e->api) || (kd_is61(&e->api) && g_heap)) && (g_keep || read_mem_avail_mb() > 4500));
    if (keep != g_keep) { kd_exec_drop(); g_keep = keep; }
    if (deng_split_ensure(e, valid) == 0) return 0;
    if (e->split) deng_split_free(e);
    if (e->cmp && e->cur_T == want_T && e->cur_mask == want_mask) return 0;
    int parts = kd_read_knob(e->dir, "KD_ROWS", kd_parts_known(&e->api) ? 4 : 0);
    if (want_mask || e->use_w8a16 || e->mlp_f != 4 || want_T < 1024) parts = 0;
    for (; parts >= 2; parts /= 2)
        if (want_T % parts == 0 && deng_graph_of(e, want_T, 0, parts) == 0) return 0;
    return deng_graph_of(e, want_T, want_mask, 0);
}

static void kd_vdec_mdla_drop(void);

static DEng *deng_open_impl(const char *dir, const char *wdir, int nb, int T, int C) {
    kd_vdec_mdla_drop();
    const int D = 2048, CD = 1024, F = 8192, DH = 128;
    DEng *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->nb = nb; e->T = T; e->C = C;
    e->loaded_blk[0] = -1; e->loaded_blk[1] = -1; e->last_kvalid = -1;
    snprintf(e->dir, sizeof(e->dir), "%s", dir);
    snprintf(e->wdir, sizeof(e->wdir), "%s", wdir ? wdir : "");
    kd_forget_old(e->dir, "kd_anima_", "_v8.bin");

    if (neuron_api_load(&e->api) != 0 || !e->api.mdla) {
        LOGE("neuron_api_load failed or no mtk-mdla");
        free(e); return NULL;
    }
    g_heap = kd_heap_there(&e->api, e->dir);
    e->createAHWB = (CreateFromAHWB_t)dlsym(e->api.lib, "NeuronMemory_createFromAHardwareBuffer");
    if (!e->createAHWB) { LOGE("missing NeuronMemory_createFromAHardwareBuffer"); free(e); return NULL; }

    /* Load embed.f16 ([2048, 512] HMX -> keep [2048, 68] fp32) & final.f16 ([64, 2048] HMX -> fp32) */
    {
        char p[640];
        uint16_t *hmx_emb = malloc((size_t)D * 512 * 2);
        uint16_t *row_emb = malloc((size_t)D * 512 * 2);
        snprintf(p, sizeof(p), "%s/embed.f16", e->dir);
        if (!hmx_emb || !row_emb || read_exact(p, hmx_emb, (size_t)D * 512 * 2) != 0) {
            LOGE("failed to read %s", p); free(hmx_emb); free(row_emb); deng_free(e); return NULL;
        }
        unpack_hmx_fp16(hmx_emb, row_emb, D, 512);
        e->wemb = malloc((size_t)D * 68 * 4);
        for (int d = 0; d < D; d++)
            for (int k = 0; k < 68; k++) e->wemb[(size_t)d * 68 + k] = h2f(row_emb[(size_t)d * 512 + k]);
        free(hmx_emb); free(row_emb);

        uint16_t *hmx_fin = malloc((size_t)64 * D * 2);
        uint16_t *row_fin = malloc((size_t)64 * D * 2);
        snprintf(p, sizeof(p), "%s/final.f16", e->wdir[0] ? e->wdir : e->dir);
        if (access(p, R_OK) != 0) snprintf(p, sizeof(p), "%s/final.f16", e->dir);
        if (!hmx_fin || !row_fin || read_exact(p, hmx_fin, (size_t)64 * D * 2) != 0) {
            LOGE("failed to read %s", p); free(hmx_fin); free(row_fin); deng_free(e); return NULL;
        }
        unpack_hmx_fp16(hmx_fin, row_fin, 64, D);
        e->wfin = malloc((size_t)64 * D * 4);
        e->wfin_base = malloc((size_t)64 * D * 4);
        if (!e->wfin || !e->wfin_base) { free(hmx_fin); free(row_fin); deng_free(e); return NULL; }
        for (size_t i = 0; i < (size_t)64 * D; i++) e->wfin[i] = e->wfin_base[i] = h2f(row_fin[i]);
        free(hmx_fin); free(row_fin);
    }

    /* Load norms_b<i>.f32 for L2_NORMALIZATION RMSNorm:
     * RMSNorm(x)*w = L2_NORM(x)*sqrt(DH)*w. For Q, (1/sqrt(DH))*sqrt(DH) cancels -> w_q; for K -> w_k*sqrt(DH). */
    e->norms_h = malloc((size_t)nb * 4 * DH * 2);
    float ntmp[4 * 128];
    const float kscale = sqrtf((float)DH);
    for (int i = 0; i < nb; i++) {
        char p[640]; snprintf(p, sizeof(p), "%s/norms_b%d.f32", e->dir, i);
        if (read_exact(p, ntmp, sizeof(ntmp)) != 0) { LOGE("failed to read %s", p); deng_free(e); return NULL; }
        uint16_t *dst = e->norms_h + (size_t)i * 4 * DH;
        for (int k = 0; k < DH; k++) {
            dst[0 * DH + k] = f2h(ntmp[0 * DH + k]);
            dst[1 * DH + k] = f2h(ntmp[1 * DH + k] * kscale);
            dst[2 * DH + k] = f2h(ntmp[2 * DH + k]);
            dst[3 * DH + k] = f2h(ntmp[3 * DH + k] * kscale);
        }
    }

    e->l1_kb = kd_query_l1_kb(&e->api, e->dir);
    e->mlp_f = kd_anima_pick_mlp_chunks(e->l1_kb);
    e->n_w = 5 + 2 * e->mlp_f;
    e->sanity = kd_read_knob(e->dir, "KD_SANITY", 1);

    /* Verify MDLA actually accepts FP16 before compiling/running (never silently fall back to CPU) */
    if (!kd_probe_fp16_mdla(&e->api, e->l1_kb)) {
        deng_free(e); return NULL;
    }

    /* Determine weight format & optional W8A16 path (OFF by default; opt-in via KD_W8A16=1) */
    e->fmt = kd_fmt_of(e->wdir[0] ? e->wdir : e->dir);
    e->use_w8a16 = 0;
    if (e->fmt == 3 && kd_read_knob(e->dir, "KD_W8A16", 0) != 0) {
        e->use_w8a16 = kd_probe_w8a16_bmm(&e->api, e->l1_kb);
    }

    if (deng_ensure_graph(e, T, T, 0) != 0) {
        if (e->use_w8a16) {
            LOGE("W8A16 graph compile failed -> falling back to FP16");
            e->use_w8a16 = 0;
            if (deng_ensure_graph(e, T, T, 0) != 0) { deng_free(e); return NULL; }
        } else {
            deng_free(e); return NULL;
        }
    }

    /* Choose 1-slot streaming (< 2200 MB free, e.g. 8 GB devices) vs 2-slot double-buffered prefetch (12 GB+) */
    const long long avail_mb = read_mem_avail_mb();
    int req_slots = kd_read_knob(e->dir, "KD_WEIGHT_SLOTS", 0);
    if (req_slots == 1 || req_slots == 2) e->w_slots = req_slots;
    else e->w_slots = (avail_mb > 0 && avail_mb < 2200) ? 1 : 2;

    const size_t welem = e->use_w8a16 ? 1u : 2u;
    const int nf = e->mlp_f, FC = F / nf, n_w = e->n_w;
    uint32_t wn_rows[21];
    size_t wsz[21];
    wn_rows[0] = 3 * D; wsz[0] = (size_t)3 * D * D * welem;
    wn_rows[1] = D;     wsz[1] = (size_t)D * D * welem;
    wn_rows[2] = D;     wsz[2] = (size_t)D * D * welem;
    wn_rows[3] = 2 * D; wsz[3] = (size_t)2 * D * CD * welem;
    wn_rows[4] = D;     wsz[4] = (size_t)D * D * welem;
    for (int c = 0; c < nf; c++) { wn_rows[5 + c] = (uint32_t)FC; wsz[5 + c] = (size_t)FC * D * welem; }
    for (int c = 0; c < nf; c++) { wn_rows[5 + nf + c] = D;       wsz[5 + nf + c] = (size_t)D * FC * welem; }

    for (int s = 0; s < e->w_slots; s++) {
        int slot_err = 0;
        for (int i = 0; i < n_w; i++) {
            if (ahwb_alloc(&e->api, e->createAHWB, &e->wmem[s][i], wsz[i]) != 0) { slot_err = 1; break; }
            if (e->use_w8a16) {
                e->wsc[s][i] = calloc(wn_rows[i], 2);
                if (!e->wsc[s][i]) { slot_err = 1; break; }
            }
        }
        if (slot_err) {
            for (int i = 0; i < n_w; i++) { ahwb_free(&e->api, &e->wmem[s][i]); free(e->wsc[s][i]); e->wsc[s][i] = NULL; }
            if (s == 1) {
                LOGI("AHWB slot 1 OOM (avail=%lld MB) -> falling back to 1-slot streaming", read_mem_avail_mb());
                e->w_slots = 1;
                break;
            }
            LOGE("AHWB wmem[0] alloc failed"); deng_free(e); return NULL;
        }
    }
    for (int s = 0; s < 2; s++) {
        if (ahwb_alloc(&e->api, e->createAHWB, &e->xmem[s], (size_t)(T + KD_AN_PAD) * D * 2) != 0) {
            LOGE("AHWB xmem[%d] alloc failed", s); deng_free(e); return NULL;
        }
    }
    if (ahwb_alloc(&e->api, e->createAHWB, &e->ctx_mem, (size_t)C * CD * 2) != 0 ||
        ahwb_alloc(&e->api, e->createAHWB, &e->cos_mem, (size_t)(T + KD_AN_PAD) * 64 * 2) != 0 ||
        ahwb_alloc(&e->api, e->createAHWB, &e->sin_mem, (size_t)(T + KD_AN_PAD) * 64 * 2) != 0 ||
        ahwb_alloc(&e->api, e->createAHWB, &e->mask_mem, (size_t)T * 2) != 0) {
        LOGE("AHWB aux alloc failed"); deng_free(e); return NULL;
    }

    const size_t total_elems = (size_t)D * D * 6 + (size_t)CD * D * 2 + (size_t)D * F * 2;
    e->raw_wbytes = kd_wbytes(total_elems, e->fmt);
    e->raw_wbuf = malloc(e->raw_wbytes);
    e->mlp_tmp = malloc((size_t)F * D * 2);
    if (!e->raw_wbuf || !e->mlp_tmp) { deng_free(e); return NULL; }

    LOGI("open OK: %d blocks, T=%d C=%d fmt=%s path=%s %s L1=%u KB mlp_f=%d sa_nq=%d ca_nq=%d w_slots=%d | %s %.1f ms (cache %.1f KB) | avail=%lld MB rss=%lld MB",
         nb, T, C, e->fmt == 1 ? "q8" : e->fmt == 2 ? "q4" : e->fmt == 3 ? "i8" : "fp16",
         e->use_w8a16 ? "w8a16" : "fp16", e->api.mdla_tag, e->l1_kb, e->mlp_f,
         kd_anima_pick_nq((uint32_t)T, e->l1_kb), kd_anima_pick_ca_nq((uint32_t)T, (uint32_t)C, e->l1_kb),
         e->w_slots, e->cache_hit ? "cache-restore" : "compile", e->last_compile_ms,
         e->cache_bytes / 1024.0, read_mem_avail_mb(), read_rss_mb());
    return e;
}

static int deng_step_impl(
    DEng *e, const float *pat, const float *ctx, const float *cs, const float *sn,
    int kvalid, const float *mods, const float *fmod, float *res
) {
    const int maxT = e->T, C = e->C, nb = e->nb, D = 2048, CD = 1024, DH = 128;
    double ts0 = now_ms();
    atomic_store(&e->done, 0);
    e->step_lora_ms = 0.0;
    e->step_lora_blks = 0;

    /* Automatically pick exact T=kvalid NO-MASK graph (eliminates +216 ms/blk broadcast mask overhead!) */
    int want_T = maxT, want_mask = 0;
    if (kvalid > 0 && kvalid <= maxT) {
        if ((kvalid % 4) == 0) { want_T = kvalid; want_mask = 0; }
        else {
            want_T = (kvalid + 3) & ~3;
            if (want_T > maxT) want_T = maxT;
            want_mask = (kvalid < want_T) ? 1 : 0;
        }
    }
    if (deng_ensure_graph(e, kvalid > 0 && kvalid <= maxT ? kvalid : maxT, want_T, want_mask) != 0) return -5;
    const int T = e->split ? e->split : e->cur_T, pad = e->cur_T - T;      /* the picture's rows, and the empty ones after them */

    /* Prefetch block 0 in background while doing embed + aux input updates */
    PrefetchArg pf0 = { e, 0, 0, 0 };
    pthread_t th0;
    int pf0_active = (e->loaded_blk[0] != 0);
    if (pf0_active) pthread_create(&th0, NULL, prefetch_fn, &pf0);

    /* Update ctx AHWB if changed */
    uint64_t ch = hash_f32(ctx, (size_t)C * CD);
    if (ch != e->ctx_hash) {
        void *p = NULL;
        if (kd_lock(&e->ctx_mem, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, &p) == 0 && p) {
            uint16_t *dst = (uint16_t *)p;
            for (size_t i = 0; i < (size_t)C * CD; i++) dst[i] = f2h(ctx[i]);
            kd_unlock(&e->ctx_mem);
            e->ctx_hash = ch;
        }
    }
    /* Update cos/sin AHWB if changed */
    uint64_t rh = hash_f32(cs, (size_t)T * 64) ^ (hash_f32(sn, (size_t)T * 64) * 1099511628211ULL) ^ (uint64_t)T;
    if (rh != e->rope_hash) {
        void *pc = NULL, *ps = NULL;
        if (kd_lock(&e->cos_mem, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, &pc) == 0 && pc) {
            uint16_t *dc = (uint16_t *)pc;
            for (size_t i = 0; i < (size_t)T * 64; i++) dc[i] = f2h(cs[i]);
            for (size_t i = (size_t)T * 64; i < (size_t)(T + pad) * 64; i++) dc[i] = 0x3C00;
            kd_unlock(&e->cos_mem);
        }
        if (kd_lock(&e->sin_mem, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, &ps) == 0 && ps) {
            uint16_t *ds = (uint16_t *)ps;
            for (size_t i = 0; i < (size_t)T * 64; i++) ds[i] = f2h(sn[i]);
            memset(ds + (size_t)T * 64, 0, (size_t)pad * 128);
            kd_unlock(&e->sin_mem);
        }
        e->rope_hash = rh;
    }
    /* Update SA key-padding mask AHWB only if masked graph is active */
    if (e->cur_mask && kvalid != e->last_kvalid) {
        void *pm = NULL;
        if (kd_lock(&e->mask_mem, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, &pm) == 0 && pm) {
            uint16_t *dm = (uint16_t *)pm;
            uint16_t zero_h = f2h(0.0f), neg_h = f2h(-10000.0f);
            for (int t = 0; t < T; t++) dm[t] = (t < kvalid) ? zero_h : neg_h;
            kd_unlock(&e->mask_mem);
            e->last_kvalid = kvalid;
        }
    }

    /* CPU embed -> xmem[0] */
    double te0 = now_ms();
    void *x0_ptr = NULL;
    if (kd_lock(&e->xmem[0], AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, &x0_ptr) != 0 || !x0_ptr) {
        if (pf0_active) pthread_join(th0, NULL);
        return -3;
    }
    KdRowJob ej = { .fn = embed_rows, .in = pat, .out = x0_ptr, .w = e->wemb, .T = T, .D = D };
    kd_row_go(&ej);
    if (e->split) {
        memset((uint16_t *)x0_ptr + (size_t)T * D, 0, (size_t)pad * D * 2);
        for (int t = 0; t < e->cur_T; t++) e->hd.valid[t] = t < T;
        kd_heads_step(&e->hd, ch ^ rh, hash_f32(mods, (size_t)9 * D) | 1);
        if (kd_heads_mask(&e->hd)) { kd_unlock(&e->xmem[0]); if (pf0_active) pthread_join(th0, NULL); return -3; }
    }
    kd_unlock(&e->xmem[0]);
    double embed_ms = now_ms() - te0;

    if (pf0_active) { pthread_join(th0, NULL); if (pf0.err) return -2; }

    /* Run all nb blocks on MDLA (double-buffered prefetch when w_slots==2, streaming when w_slots==1) */
    double mdla_ms = 0.0, wait_ms = 0.0;
    int err = 0;

    for (int i = 0; i < nb && !err; i++) {
        if (atomic_load(&g_abort)) { err = -99; break; }
        int x_in = i & 1, x_out = (i + 1) & 1;
        int w_slot = (e->w_slots > 1) ? (i & 1) : 0;
        int nxt_w_slot = (i + 1) & 1;

        if (e->w_slots == 1 && e->loaded_blk[0] != i) {
            double tw0 = now_ms();
            if (load_block_into_slot(e, i, 0) != 0) { err = -2; break; }
            wait_ms += now_ms() - tw0;
        }

        /* Start prefetching next block when 2 weight slots are active */
        int nxt_blk = (i + 1 < nb) ? (i + 1) : 0;
        int do_pf = (e->w_slots > 1) && (e->loaded_blk[nxt_w_slot] != nxt_blk) && (i + 1 < nb || (nb % 2 == 0));
        PrefetchArg pfn = { e, nxt_blk, nxt_w_slot, 0 };
        pthread_t thn;
        if (do_pf) pthread_create(&thn, NULL, prefetch_fn, &pfn);

        /* Block i's vectors (shift, 1 + scale, gate / 16; the four RMS norms; the LayerNorm scale) */
        uint16_t *vec = e->vec;
        const float *bm = mods + (size_t)i * 9 * D;
        for (int m = 0; m < 9; m++) {
            uint16_t *o = vec + (size_t)m * D;
            for (int d = 0; d < D; d++) o[d] = f2h(m % 3 == 1 ? 1.0f + bm[m * D + d] : m % 3 == 2 ? bm[m * D + d] / 16.0f : bm[m * D + d]);
        }
        memcpy(vec + 9 * D, e->norms_h + (size_t)i * 4 * DH, (size_t)4 * DH * 2);
        for (int m = 0; m < 3; m++) vec[9 * D + 4 * DH + m] = f2h((i < 2) ? 1.0f : 0.03125f);

        /* a run that failed is made once more: its rows are still there */
        if (e->split) err = deng_split_run(e, i, x_in, w_slot, &mdla_ms);
        else for (int tries = 0; tries < 2; tries++) {
            NeuronExecution *exe = NULL;
            err = deng_bind(e, x_in, w_slot, &exe);
            const double tm0 = now_ms();
            if (!err) err = e->api.Execution_compute(exe);
            mdla_ms += now_ms() - tm0;
            if (exe) e->api.Execution_free(exe);
            if (!err) break;
            LOGE("block %d failed rc=%d%s", i, err, tries ? "" : ", once more");
        }

        double tw0 = now_ms();
        if (do_pf) { pthread_join(thn, NULL); if (!err && pfn.err) err = -2; }
        wait_ms += now_ms() - tw0;

        if (!err && i == 0 && e->sanity) {
            err = kd_check_first_block_f16("anima", 0, &e->xmem[x_out], 0, T, D, e->step_count == 0);
        }
        if (!err) atomic_store(&e->done, i + 1);
        else LOGE("block %d failed rc=%d", i, err);
    }

    if (err) return err;

    /* CPU final -> res[T, 64] */
    double tf0 = now_ms();
    int fin_slot = nb & 1;
    void *xf_ptr = NULL;
    if (kd_lock(&e->xmem[fin_slot], AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, &xf_ptr) != 0 || !xf_ptr) return -4;
    KdRowJob fj = { .fn = final_rows, .in = xf_ptr, .out = res, .w = e->wfin, .v = fmod, .T = T, .D = D };
    kd_row_go(&fj);
    kd_unlock(&e->xmem[fin_slot]);
    if (T < maxT) memset(res + (size_t)T * 64, 0, (size_t)(maxT - T) * 64 * sizeof(float));
    double final_ms = now_ms() - tf0;

    e->step_count++;
    { static int was = -1;
      const int way = (e->split ? 1 : 0) | (g_keep ? 2 : 0) | (e->split && e->hd.fast ? 4 : 0) | (e->cur_T << 3);
      if (way != was || e->step_count < 3) kd_note("anima: %d rows by %s%s%s, %d fast and %d exact runs, %d rows by the CPU, %.0f ms a block", e->cur_T, e->split ? "small graphs" : "one graph",
          e->split && !e->hd.fast ? " (exact only)" : "", g_keep ? ", runs kept" : "", e->split ? e->hd.fast_runs : 0, e->split ? e->hd.exact_runs : 0, e->split ? e->hd.rows_fixed : 0, mdla_ms / nb);
      was = way; }
    LOGI("anima step (T=%d + %d mask=%d, %d exact runs, %d rows by the CPU): total %.2fs (mdla %.2fs = %.1f ms/blk, io_wait %.1f ms, embed %.1f ms, final %.1f ms) | avail=%lld MB rss=%lld MB",
         T, pad, e->cur_mask, e->hd.exact_runs, e->hd.rows_fixed, (now_ms() - ts0) / 1e3, mdla_ms / 1e3, mdla_ms / nb, wait_ms, embed_ms, final_ms,
         read_mem_avail_mb(), read_rss_mb());
    if (e->lora) kd_anima_lora_log_step(e->lora, e->step_lora_ms, e->step_lora_blks, e->w_slots);
    return 0;
}

/* How far a is from b, as a share of b's power */
static double deng_apart(const float *a, const float *b, size_t n) {
    double d = 0.0, z = 0.0;
    for (size_t i = 0; i < n; i++) { const double u = (double)a[i] - b[i]; d += u * u; z += (double)b[i] * b[i]; }
    return isfinite(d) && z > 0.0 ? d / z : 1e9;
}
/* A step; the first with small graphs new to this phone, and the first where the fast one of the heads ran, are also made by the one graph, whose result is given, and the small
 * ones serve only where the two agree: as they are, or else with no runs kept */
static int deng_step(
    DEng *e, const float *pat, const float *ctx, const float *cs, const float *sn,
    int kvalid, const float *mods, const float *fmod, float *res
) {
    int r = deng_step_impl(e, pat, ctx, cs, sn, kvalid, mods, fmod, res);
    if (r == KD_HD_WRONG && e->split) {      /* the one graph from here on */
        const char c = '0';
        char p[800];
        deng_known_path(e, e->hd.L, p, sizeof(p));
        kd_write_file_atomic(p, &c, 1);
        e->look = 0; e->looked = 1; e->no_split = 1;
        r = deng_step_impl(e, pat, ctx, cs, sn, kvalid, mods, fmod, res);
    }
    const int T = e->look, kept = g_keep;
    const size_t n = (size_t)e->split * 64;
    const double most = 0.05;
    const int fast = e->hd.fast_runs > 0 || !e->hd.fast;
    if (!T || !e->split || r == -99 || (!r && e->once && !fast)) return r;
    e->look = 0; e->once = 1;
    float *a = (float *)malloc((size_t)e->T * 64 * 4);
    if (!a) return r;
    if (!r) memcpy(a, res, n * 4);
    e->no_split = 1;
    const int r1 = deng_step_impl(e, pat, ctx, cs, sn, kvalid, mods, fmod, res);
    if (r1) {      /* nothing to compare with */
        e->looked = 1;
        if (!r) { memcpy(res, a, n * 4); e->no_split = 0; }
        free(a);
        return r1 == -99 ? r1 : r;
    }
    double d = r ? 1e9 : deng_apart(a, res, n), d2 = -1.0;
    char c = d <= most ? '1' : '0';
    if (c == '0' && (kept || g_keep)) {
        kd_exec_drop(); g_keep = 0; g_alone = 1; e->no_split = 0;
        const int r2 = deng_step_impl(e, pat, ctx, cs, sn, kvalid, mods, fmod, a);
        if (r2 == -99) { free(a); return r2; }
        r = r2;
        d2 = r2 || !e->split ? 1e9 : deng_apart(a, res, n);
        if (d2 <= most) c = '2';
    } else if (c == '1' && g_alone) c = '2';
    free(a);
    kd_note("anima: small graphs for %d rows against the one graph: %.2e apart, %.2e with no runs kept (%d): %s", T, d, d2, r, c == '1' ? "used" : c == '2' ? "used, no runs kept" : "not used");
    char p[800];
    deng_known_path(e, T, p, sizeof(p));
    e->looked = c == '0' || (fast && d <= most);
    if (e->looked && (!r || r == -7)) kd_write_file_atomic(p, &c, 1);
    e->no_split = c == '0';
    return 0;
}

/* ---------------- JNI Exports for DEngine ---------------- */
JNIEXPORT jstring JNICALL Java_dev_kroma_open_DEngine_nHwInfo(JNIEnv *env, jclass cls) {
    (void)cls;
    NeuronAPI api;
    char buf[256];
    if (neuron_api_load(&api) != 0) {
        snprintf(buf, sizeof(buf), "NeuronAdapter unavailable (%s)", dlerror() ? dlerror() : "not found");
    } else {
        uint32_t l1 = 0;
        if (api.getL1MemorySizeKb) api.getL1MemorySizeKb(&l1);
        const char *desc = NULL;
        if (api.mdla && api.Device_getDescription) api.Device_getDescription(api.mdla, &desc);
        snprintf(buf, sizeof(buf), "Neuron %u.%u.%u (%s) · %s (%s) · L1 %u KB",
                 api.version.major, api.version.minor, api.version.patch,
                 api.lib_name, api.mdla_name ? api.mdla_name : "no-mdla",
                 desc ? desc : "-", l1);
    }
    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT jlong JNICALL Java_dev_kroma_open_DEngine_nOpen(
    JNIEnv *env, jclass cls, jstring jdir, jstring jwdir, jint nb, jint tokens, jint ctx
) {
    (void)cls;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    const char *wdir = (*env)->GetStringUTFChars(env, jwdir, NULL);
    DEng *e = deng_open_impl(dir, wdir, nb, tokens, ctx);
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    (*env)->ReleaseStringUTFChars(env, jwdir, wdir);
    return (jlong)(intptr_t)e;
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nStep(
    JNIEnv *env, jclass cls, jlong jh, jfloatArray jpat, jfloatArray jctx,
    jfloatArray jcos, jfloatArray jsin, jint kvalid, jfloatArray jmods, jfloatArray jfmod, jfloatArray jres
) {
    (void)cls;
    DEng *e = (DEng *)(intptr_t)jh;
    if (!e) return -1;
    float *pat  = (*env)->GetFloatArrayElements(env, jpat, NULL);
    float *ctx  = (*env)->GetFloatArrayElements(env, jctx, NULL);
    float *cs   = (*env)->GetFloatArrayElements(env, jcos, NULL);
    float *sn   = (*env)->GetFloatArrayElements(env, jsin, NULL);
    float *mods = (*env)->GetFloatArrayElements(env, jmods, NULL);
    float *fmod = (*env)->GetFloatArrayElements(env, jfmod, NULL);
    float *res  = (*env)->GetFloatArrayElements(env, jres, NULL);

    int r = deng_step(e, pat, ctx, cs, sn, kvalid, mods, fmod, res);

    (*env)->ReleaseFloatArrayElements(env, jpat,  pat,  JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, jctx,  ctx,  JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, jcos,  cs,   JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, jsin,  sn,   JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, jmods, mods, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, jfmod, fmod, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, jres,  res,  r == 0 ? 0 : JNI_ABORT);
    return r;
}

JNIEXPORT jint JNICALL Java_dev_kroma_open_DEngine_nProgress(JNIEnv *env, jclass cls, jlong jh) {
    (void)env; (void)cls;
    DEng *e = (DEng *)(intptr_t)jh;
    return e ? atomic_load(&e->done) : 0;
}

JNIEXPORT void JNICALL Java_dev_kroma_open_DEngine_nClose(JNIEnv *env, jclass cls, jlong jh) {
    (void)env; (void)cls;
    deng_free((DEng *)(intptr_t)jh);
}

/* The lines since the last call */
JNIEXPORT jstring JNICALL Java_dev_kroma_open_DEngine_nNotes(JNIEnv *env, jclass cls) {
    (void)cls;
    char t[sizeof(g_notes)];
    pthread_mutex_lock(&g_notes_lock);
    memcpy(t, g_notes, sizeof(t)); g_notes[0] = 0;
    pthread_mutex_unlock(&g_notes_lock);
    return (*env)->NewStringUTF(env, t);
}
JNIEXPORT jboolean JNICALL Java_dev_kroma_open_DEngine_nMaking(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    return atomic_load(&g_making) != 0;
}

JNIEXPORT void JNICALL Java_dev_kroma_open_DEngine_nAbort(JNIEnv *env, jclass cls, jint v) {
    (void)env; (void)cls;
    atomic_store(&g_abort, v);
}

/* ---------------- DProbeActivity Benchmark Hook (dit28) ---------------- */
JNIEXPORT jstring JNICALL Java_dev_kroma_open_DProbeActivity_nRunProbe(
    JNIEnv *env, jclass cls, jstring jmode, jstring jdir
) {
    (void)cls;
    const char *mode = (*env)->GetStringUTFChars(env, jmode, NULL);
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    char out[8192]; int on = 0;
    #define P(...) do { on += snprintf(out + on, sizeof(out) - (size_t)on, __VA_ARGS__); } while (0)

    if (strcmp(mode, "dit28") == 0) {
        char ed[640], cfile[680];
        snprintf(ed, sizeof(ed), "%s/anima_bundle/engine", dir);
        snprintf(cfile, sizeof(cfile), "%s/kd_anima_t4096_c512_v4.bin", ed);
        unlink(cfile); /* Measure cold compile first! */

        P("=== Metheus-D Anima DiT Benchmark (28 blocks, T=4096, C=512) ===\n");
        P("Before open: MemAvailable=%lld MB, RSS=%lld MB\n", read_mem_avail_mb(), read_rss_mb());

        DEng *e1 = deng_open_impl(ed, "", 28, 4096, 512);
        if (!e1) { P("COLD OPEN FAILED\n"); goto done; }
        P("Cold open: compile=%.1f ms, cache=%zu B (%.2f KB), MemAvailable=%lld MB, RSS=%lld MB\n",
          e1->last_compile_ms, e1->cache_bytes, e1->cache_bytes / 1024.0, read_mem_avail_mb(), read_rss_mb());
        deng_free(e1);

        DEng *e2 = deng_open_impl(ed, "", 28, 4096, 512);
        if (!e2) { P("WARM OPEN FAILED\n"); goto done; }
        P("Warm open (cache restore): hit=%d, time=%.1f ms, cache=%zu B, MemAvailable=%lld MB, RSS=%lld MB\n",
          e2->cache_hit, e2->last_compile_ms, e2->cache_bytes, read_mem_avail_mb(), read_rss_mb());

        /* Run 2 full 28-block steps to measure warm steady-state step time & check NaN/RMS */
        float *pat = calloc((size_t)4096 * 68, 4);
        float *ctx = calloc((size_t)512 * 1024, 4);
        float *cos = calloc((size_t)4096 * 64, 4);
        float *sin = calloc((size_t)4096 * 64, 4);
        float *mods = calloc((size_t)28 * 9 * 2048, 4);
        float *fmod = calloc((size_t)2 * 2048, 4);
        float *res = calloc((size_t)4096 * 64, 4);
        srand(42);
        for (size_t i = 0; i < (size_t)4096 * 68; i++) pat[i] = ((rand() % 2001) - 1000) / 1000.f;
        for (size_t i = 0; i < (size_t)512 * 1024; i++) ctx[i] = ((rand() % 2001) - 1000) / 2000.f;
        for (size_t i = 0; i < (size_t)4096 * 64; i++) cos[i] = 1.0f;

        for (int s = 0; s < 2; s++) {
            double t0 = now_ms();
            int r = deng_step_impl(e2, pat, ctx, cos, sin, 4096, mods, fmod, res);
            double dt = now_ms() - t0;
            int nnan = 0; double sq = 0; float mx = 0;
            for (size_t i = 0; i < (size_t)4096 * 64; i++) {
                if (!isfinite(res[i])) nnan++;
                else { float a = fabsf(res[i]); if (a > mx) mx = a; sq += (double)res[i] * res[i]; }
            }
            P("Step %d (28 blocks): rc=%d | %.2f s (%.1f ms/blk) | rms=%.4f max=%.3f nan=%d | avail=%lld MB rss=%lld MB\n",
              s, r, dt / 1e3, dt / 28.0, sqrt(sq / (4096.0 * 64.0)), mx, nnan, read_mem_avail_mb(), read_rss_mb());
        }
        free(pat); free(ctx); free(cos); free(sin); free(mods); free(fmod); free(res);
        deng_free(e2);
    } else {
        P("unknown mode: %s\n", mode);
    }

done:
    (*env)->ReleaseStringUTFChars(env, jmode, mode);
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return (*env)->NewStringUTF(env, out);
}

#define KD_VDEC_HAS_MDLA 1
#include "kd_kte.inc"
#include "kd_vdec.inc"
#include "kd_venc.inc"
#include "kd_vdec_mdla.inc"
#include "kd_klein.inc"
#include "kd_lbake.inc"
#include "kd_dlora.inc"
