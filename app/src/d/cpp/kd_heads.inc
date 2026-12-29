/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_heads.inc (included by kd_engine.c) -- the self-attention in graphs of its own, some heads at a time, for the models whose blocks run in several graphs.
 *
 * Two graphs: the exact one finds the largest score of every row; the fast one takes from the scores a number given for every row (its log of the sum of exponentials a step
 * before, less KD_HD_ROOM). A row's sum says whether that number still served: 1 to 64000 and nothing was lost at either end of fp16. The rows where it is not are computed
 * on the CPU; when they are many, the exact graph runs. */
#ifndef KD_HEADS_INC
#define KD_HEADS_INC

static int read_exact(const char *path, void *buf, size_t bytes);
static int kd_write_file_atomic(const char *path, const void *buf, size_t len);
static uint64_t hash_f32(const float *p, size_t n);

/* ---------------- Lines for the app's log ---------------- */
static char g_notes[6000];
static pthread_mutex_t g_notes_lock = PTHREAD_MUTEX_INITIALIZER;
static void kd_note(const char *f, ...) {
    char t[400];
    va_list a; va_start(a, f); vsnprintf(t, sizeof(t), f, a); va_end(a);
    LOGI("%s", t);
    pthread_mutex_lock(&g_notes_lock);
    const size_t n = strlen(g_notes);
    if (n + strlen(t) + 2 < sizeof(g_notes)) snprintf(g_notes + n, sizeof(g_notes) - n, "%s\n", t);
    pthread_mutex_unlock(&g_notes_lock);
}

/* ---------------- One graph kept on the disk ---------------- */
typedef int (*KdBuildFn)(void *arg, NeuronModel **m, int *n_ops, int32_t **op_codes);
static void kd_exec_drop(void);
static void kd_graph_free(NeuronAPI *api, NeuronModel **m, NeuronCompilation **c) {
    if (*c) kd_exec_drop();
    if (*c) api->Compilation_free(*c);
    if (*m) api->Model_free(*m);
    *c = NULL; *m = NULL;
}
/* The files the graphs came from, for a copy of one */
enum { KD_FROM = 24 };
static struct { NeuronCompilation *c; char path[800]; } g_from[KD_FROM];
static void kd_from(NeuronCompilation *c, const char *path) {
    static int at;
    for (int i = 0; i < KD_FROM; i++) if (g_from[i].c == c) g_from[i].c = NULL;
    g_from[at].c = c; snprintf(g_from[at].path, sizeof(g_from[at].path), "%s", path);
    at = (at + 1) % KD_FROM;
}
static NeuronCompilation *kd_again(NeuronAPI *api, NeuronCompilation *c, NeuronModel **m) {
    NeuronCompilation *n = NULL; struct stat st;
    *m = NULL;
    for (int i = 0; i < KD_FROM; i++) if (g_from[i].c == c && api->Model_restoreFromCompiledNetwork && stat(g_from[i].path, &st) == 0) {
        void *b = malloc((size_t)st.st_size);
        if (b && read_exact(g_from[i].path, b, (size_t)st.st_size) == 0 && api->Model_restoreFromCompiledNetwork(m, &n, b, (size_t)st.st_size)) { n = NULL; *m = NULL; }
        free(b);
        break;
    }
    return n;
}
/* From path, or built, compiled over the NPU's cores (opt3: with "--opt 3"), kept in path and taken from there */
static int kd_graph(NeuronAPI *api, const char *path, const char *name, uint32_t l1_kb, int opt3, KdBuildFn build, void *arg, NeuronModel **m, NeuronCompilation **c) {
    const double t0 = now_ms();
    struct stat st;
    *m = NULL; *c = NULL;
    if (api->Model_restoreFromCompiledNetwork && stat(path, &st) == 0) {
        void *buf = st.st_size > 1024 ? malloc((size_t)st.st_size) : NULL;
        if (buf && read_exact(path, buf, (size_t)st.st_size) == 0 && api->Model_restoreFromCompiledNetwork(m, c, buf, (size_t)st.st_size) == 0 && *m && *c) { free(buf); kd_from(*c, path); return 0; }
        free(buf);
        kd_graph_free(api, m, c);
        unlink(path);
    }
    int32_t *ops = NULL; int n_ops = 0;
    int r = build(arg, m, &n_ops, &ops);
    if (r) { *m = NULL; free(ops); return r; }
    r = kd_check_model_supported(api, *m, ops, n_ops, name);
    free(ops);
    const NeuronDevice *d = api->mdla;
    if (!r) r = api->Compilation_createForDevices(*m, &d, 1, c);
    if (!r) api->Compilation_setPreference(*c, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
    if (!r && api->Compilation_setPriority) api->Compilation_setPriority(*c, ANEURALNETWORKS_PRIORITY_HIGH);
    if (!r && api->Compilation_setL1MemorySizeKb) api->Compilation_setL1MemorySizeKb(*c, l1_kb);
    if (!r && opt3 && api->Compilation_setOptimizationString) api->Compilation_setOptimizationString(*c, "--opt 3");
    if (!r && api->Compilation_setOptimizationHint) api->Compilation_setOptimizationHint(*c, 1);
    if (!r) r = kd_finish(api, *c);
    size_t n = 0;
    if (!r && api->Compilation_getCompiledNetworkSize && api->Compilation_storeCompiledNetwork && api->Compilation_getCompiledNetworkSize(*c, &n) == 0 && n > 0) {
        void *buf = malloc(n);
        if (buf && api->Compilation_storeCompiledNetwork(*c, buf, n) == 0) {
            kd_write_file_atomic(path, buf, n);
            /* the graph as the kept form gives it, without what the compiler holds */
            NeuronModel *km = NULL; NeuronCompilation *kc = NULL;
            if (api->Model_restoreFromCompiledNetwork && api->Model_restoreFromCompiledNetwork(&km, &kc, buf, n) == 0 && km && kc) { kd_graph_free(api, m, c); *m = km; *c = kc; }
            else kd_graph_free(api, &km, &kc);
        }
        free(buf);
    }
    if (r) { LOGE("graph %s failed rc=%d (%.0f ms)", name, r, now_ms() - t0); kd_graph_free(api, m, c); }
    else { kd_from(*c, path); LOGI("graph %s compiled in %.2fs (%.1f KB)", name, (now_ms() - t0) / 1e3, n / 1024.0); }
    return r;
}

/* ---------------- One run of a graph ---------------- */
typedef struct { const NeuronMemory *mem; const void *p; size_t off, bytes; int *cpu; } KdBind;      /* a buffer (cpu: its mark, where a run has to be told of it again once the CPU had it), or a few values at p */
static KdBind kd_mem_at(const AhwbMem *m, size_t off, size_t bytes) { return (KdBind){ m->mem, NULL, off, bytes, m->map ? NULL : (int *)&m->cpu }; }
static KdBind kd_mem(const AhwbMem *m, size_t bytes) { return kd_mem_at(m, 0, bytes); }
static KdBind kd_vals(const uint16_t *v, int n) { return (KdBind){ NULL, v, 0, (size_t)n * 2, NULL }; }
/* Runs kept with their buffers bound (g_keep), by graph and buffers: the first of a graph is of the graph itself, every other one of a copy (m, g). All are given back before a graph or a buffer goes */
enum { KD_KEPT = 48 };
static struct { NeuronCompilation *c; uint64_t key; NeuronExecution *x; NeuronModel *m; NeuronCompilation *g; } g_kept[KD_KEPT];
static const NeuronAPI *g_kept_api;
static int g_keep = 0, g_alone = 0;      /* g_alone: no runs are kept on this phone */
static void kd_exec_drop(void) {
    for (int i = 0; i < KD_KEPT; i++) {
        if (g_kept[i].x) g_kept_api->Execution_free(g_kept[i].x);
        if (g_kept[i].g) g_kept_api->Compilation_free(g_kept[i].g);
        if (g_kept[i].m) g_kept_api->Model_free(g_kept[i].m);
    }
    memset(g_kept, 0, sizeof(g_kept));
}
static int kd_bind_in(NeuronAPI *api, NeuronExecution *x, int i, const KdBind *b) {
    return b->mem ? api->Execution_setInputFromMemory(x, i, NULL, b->mem, b->off, b->bytes) : api->Execution_setInput(x, i, NULL, b->p, b->bytes);
}
/* Everything of the NPU's runtime in one thread. A run that failed is made once more */
static int kd_exec(NeuronAPI *api, NeuronCompilation *c, const char *name, const KdBind *in, int ni, const KdBind *out, int no, double *ms) {
    int r = 0;
    uint64_t key = 1469598103934665603ULL;
    #define KD_MIX(v) key = (key ^ (uint64_t)(uintptr_t)(v)) * 1099511628211ULL
    for (int i = 0; i < ni; i++) { KD_MIX(in[i].mem); KD_MIX(in[i].off); KD_MIX(in[i].bytes); }
    for (int i = 0; i < no; i++) { KD_MIX(out[i].mem); KD_MIX(out[i].off); KD_MIX(out[i].bytes); }
    #undef KD_MIX
    for (int tries = 0; tries < 2; tries++) {
        NeuronExecution *x = NULL;
        int at = -1, others = 0;
        for (int i = 0; i < KD_KEPT && g_keep; i++) {
            if (!g_kept[i].x) { if (at < 0) at = i; continue; }
            if (g_kept[i].c != c) continue;
            others = 1;
            if (g_kept[i].key == key) { x = g_kept[i].x; at = i; break; }
        }
        if (x) {
            for (int i = 0; i < ni && !r; i++) if (!in[i].mem || (in[i].cpu && *in[i].cpu)) r = kd_bind_in(api, x, i, in + i);
            for (int i = 0; i < no && !r; i++) if (out[i].cpu && *out[i].cpu) r = api->Execution_setOutputFromMemory(x, i, NULL, out[i].mem, out[i].off, out[i].bytes);
        } else {
            NeuronModel *m = NULL;
            NeuronCompilation *g = at >= 0 && others ? kd_again(api, c, &m) : NULL;
            if (at >= 0 && others && !g) { kd_note("%s: no copy of the graph, runs are not kept", name); kd_exec_drop(); g_keep = 0; g_alone = 1; at = -1; }
            r = api->Execution_create(g ? g : c, &x);
            if (!r && api->Execution_setBoostHint) api->Execution_setBoostHint(x, 100);
            if (!r && api->Execution_setPreference) api->Execution_setPreference(x, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
            for (int i = 0; i < ni && !r; i++) r = kd_bind_in(api, x, i, in + i);
            for (int i = 0; i < no && !r; i++) r = api->Execution_setOutputFromMemory(x, i, NULL, out[i].mem, out[i].off, out[i].bytes);
            if (at >= 0) { g_kept_api = api; g_kept[at].c = c; g_kept[at].key = key; g_kept[at].x = x; g_kept[at].m = m; g_kept[at].g = g; }
        }
        for (int i = 0; i < ni && !r; i++) if (in[i].cpu) *in[i].cpu = 0;
        for (int i = 0; i < no && !r; i++) if (out[i].cpu) *out[i].cpu = 0;
        const double t0 = now_ms();
        if (!r) r = api->Execution_compute(x);
        *ms += now_ms() - t0;
        if (at < 0 && x) api->Execution_free(x);
        if (!r) return 0;
        kd_exec_drop();
        LOGE("%s failed rc=%d%s", name, r, tries ? "" : ", once more");
        if (!tries) r = 0;
    }
    return r;
}

/* ---------------- The heads ---------------- */
enum { KD_HD_GROUPS = 16, KD_HD_STATES = 2, KD_HD_THREADS = 8, KD_HD_WRONG = -21 };
#define KD_HD_ROOM 5.5f
typedef struct {
    NeuronAPI *api;
    int L, H, heads, groups, blocks, fast;      /* rows; heads in all and a run; a block's runs; fast: the second graph is there */
    NeuronModel *mdl[2];
    NeuronCompilation *cmp[2];      /* exact, fast */
    AhwbMem g[3][KD_HD_GROUPS];     /* queries, keys, values [heads, L, 128] */
    AhwbMem ao[KD_HD_GROUPS];       /* [L, heads 128] */
    AhwbMem mask, sh[KD_HD_GROUPS], sum[KD_HD_GROUPS], mx;
    uint8_t *valid;                 /* the rows that are real; the mask is made of it */
    /* a text's (and size's) last step: log of the sum of exponentials by block, head and row */
    struct { uint64_t key, first; float *r; uint8_t *have; int used, steps; } st[KD_HD_STATES];
    float *r1; int has1;            /* the numbers after the first step of the last picture: the next one's first step begins with them */
    int cur, clock, rows_fixed, exact_runs, fast_runs;
    int strict;                     /* the caller has another way when the exact graph is not right either */
    int test, wrong;                /* test: the runs are held against the CPU until a step of the fast graph came out right (kept in ok); wrong: those that did not */
    char ok[800];
} KdHeads;

/* The keys in two parts over 6144 rows */
static int kd_heads_keys(uint32_t L) { return L > 6144 ? 2 : 1; }
/* The fewest parts of the queries for L rows with unit x k rows a part and their scores (against a part of the keys) in that share of L1; 0 when there are none */
static int kd_heads_cut(uint32_t L, uint32_t l1_kb, uint32_t unit, double share) {
    const double most = (double)l1_kb * 1024.0 * share;
    for (uint32_t n = 1; n <= 64; n++) if (L % n == 0 && (L / n) % unit == 0 && (double)(L / n) * (L / (uint32_t)kd_heads_keys(L)) * 2.0 <= most) return (int)n;
    return 0;
}
/* The cuts: 512 k rows with the scores a little over L1, else 64 k rows with them in about half of it */
static int kd_heads_big(uint32_t L, uint32_t l1_kb) { return kd_heads_keys(L) > 1 ? 0 : kd_heads_cut(L, l1_kb, 512, 1.15); }
static int kd_heads_tiles(uint32_t L, uint32_t l1_kb) {
    const int big = kd_heads_big(L, l1_kb), n = big ? big : kd_heads_cut(L, l1_kb, 64, kd_heads_keys(L) > 1 ? 0.62 : 0.58);
    return n == 1 || (n && L / (uint32_t)n >= 128) ? n : 0;
}
/* The rows to add to L: to the next size of the big cut when it is near (one size then serves many shapes of picture), else the fewest that cut into even parts (over 6144 rows, those of a picture with others to follow, to 256 k: nearby shapes share them); -1: none */
static int kd_heads_pad(int L, uint32_t l1_kb) {
    const int far = L > 6144 ? 512 : 256;
    for (int add = 0; add <= 256; add += 4) if (kd_heads_big((uint32_t)(L + add), l1_kb)) return add;
    for (int least = far > 256 ? 448 : 256; least >= 128; least -= 64)
        for (int add = 0; add <= far; add += 4) { const int l = L + add; if (l > 6144 && l % 256) continue; const int nq = kd_heads_tiles((uint32_t)l, l1_kb); if (nq && (l / nq >= least || nq == 1)) return add; }
    return -1;
}
typedef struct { NeuronAPI *api; uint32_t L, heads; int nq, G, fast; } KdHeadsArg;
/* queries, keys, values [heads, L, 128], the mask [1, 1, L], fast: the rows' numbers [heads, L, 1] -> [L, heads 128], the sums and, exact, the largest [heads, L, 1] */
static int kd_heads_build(void *a_, NeuronModel **m, int *n_ops, int32_t **op_codes) {
    const KdHeadsArg *a = (const KdHeadsArg *)a_;
    MBuilder b; mb_init(&b, a->api);
    KdRows k;
    memset(&k, 0, sizeof(k));
    uint32_t in[5], out[3], kh[KD_HEADS * KD_KEYS], vo[KD_HEADS * KD_KEYS];
    for (int i = 0; i < 3; i++) in[i] = mb_f16_3d(&b, a->heads, a->L, 128);
    in[3] = mb_f16_3d(&b, 1, 1, a->L);
    if (a->fast) in[4] = mb_f16_3d(&b, a->heads, a->L, 1);
    kd_rows_consts(&k, &b, a->heads * 128);
    int32_t s2[2] = {(int32_t)a->L, (int32_t)(a->heads * 128)};
    kd_rows_kv(&k, in[1], in[2], a->heads, a->L, 128, a->G, kh, vo);
    out[0] = kd_rows_attn(&k, in[0], kh, vo, in[3], a->heads, a->L, a->L, 128, a->nq, a->G, mb_i32_1d(&b, s2, 2), a->fast ? in[4] : KD_NONE, a->fast ? NULL : &out[2], &out[1]);
    a->api->Model_identifyInputsAndOutputs(b.mdl, a->fast ? 5 : 4, in, a->fast ? 2 : 3, out);
    const int r = b.err ? b.err : a->api->Model_finish(b.mdl);
    if (r) { a->api->Model_free(b.mdl); mb_free_meta(&b); return r; }
    *m = b.mdl; *n_ops = b.n_ops; *op_codes = b.op_codes; b.op_codes = NULL;
    mb_free_meta(&b);
    return 0;
}
static void kd_heads_close(KdHeads *h) {
    kd_exec_drop();
    if (!h->api) return;
    for (int i = 0; i < 2; i++) kd_graph_free(h->api, &h->mdl[i], &h->cmp[i]);
    for (int i = 0; i < KD_HD_GROUPS; i++) { for (int m = 0; m < 3; m++) ahwb_free(h->api, &h->g[m][i]); ahwb_free(h->api, &h->ao[i]); ahwb_free(h->api, &h->sh[i]); ahwb_free(h->api, &h->sum[i]); }
    ahwb_free(h->api, &h->mask); ahwb_free(h->api, &h->mx);
    for (int i = 0; i < KD_HD_STATES; i++) { free(h->st[i].r); free(h->st[i].have); }
    free(h->valid); free(h->r1);
    memset(h, 0, sizeof(*h));
}
/* The graphs (kept in dir as <name>...<end>) and buffers for L rows and H heads of blocks blocks; 0, or an error and nothing is held */
static int kd_heads_open(KdHeads *h, NeuronAPI *api, CreateFromAHWB_t mk, const char *dir, const char *name, const char *end, uint32_t l1_kb, int L, int H, int blocks) {
    if (h->api && h->L == L && h->H == H && h->blocks == blocks) return 0;
    kd_heads_close(h);
    int nq = kd_heads_tiles((uint32_t)L, l1_kb);
    { const int u = kd_read_knob(dir, "KD_NQ", kd_is61(api) && H == 16 && nq > 2 ? 2 : 0); if (u > 0 && L % u == 0) nq = u; }
    const int G = kd_heads_keys((uint32_t)L), tiles = nq * G;
    if (!nq) return -1;
    h->api = api; h->L = L; h->H = H; h->blocks = blocks;
    h->heads = tiles <= 13 ? 8 : tiles <= 28 ? 4 : 2;
    { const int u = kd_read_knob(dir, "KD_HG", kd_is61(api) && H == 24 ? (L > 5120 ? 4 : 12) : 0); if (u > 0) h->heads = u; }
    h->groups = H / h->heads;
    if (h->groups > KD_HD_GROUPS || h->groups * h->heads != H) { kd_heads_close(h); return -1; }
    char known = 0;
    snprintf(h->ok, sizeof(h->ok), "%s/%s_%s_l1%u_ok%d_l%d%s", dir, name, api->mdla_tag, l1_kb, h->heads, L, end);
    if (read_exact(h->ok, &known, 1) || known < '0' || known > '2') known = 0;
    h->test = !known && kd_read_knob(dir, "KD_TEST", !kd_parts_known(api));
    if (known == '2') { kd_exec_drop(); g_keep = 0; g_alone = 1; }
    if (known) kd_note("heads %d x %d: %s", h->heads, L, known == '1' ? "both graphs" : known == '2' ? "both graphs, no runs kept" : "the exact graph only");
    for (int fast = 0; fast < 2; fast++) {
        if (fast && known == '0') { h->fast = 0; break; }
        KdHeadsArg a = { api, (uint32_t)L, (uint32_t)h->heads, nq, G, fast };
        char path[800], what[48];
        snprintf(what, sizeof(what), "heads%s %d x %d", fast ? " fast" : "", h->heads, L);
        snprintf(path, sizeof(path), "%s/%s_%s_l1%u_%s%d_l%d%s", dir, name, api->mdla_tag, l1_kb, fast ? "f" : "a", h->heads, L, end);
        const int r = fast && !kd_read_knob(dir, "KD_FAST", 1) ? -1 : kd_graph(api, path, what, l1_kb, 0, kd_heads_build, &a, &h->mdl[fast], &h->cmp[fast]);
        if (r && !fast) { kd_heads_close(h); return r; }
        h->fast = !r;
    }
    const size_t n = (size_t)L * (size_t)h->heads;
    int r = ahwb_alloc(api, mk, &h->mask, (size_t)L * 2);
    if (!r) r = ahwb_alloc(api, mk, &h->mx, n * 2);
    for (int i = 0; i < h->groups && !r; i++) {
        for (int m = 0; m < 3 && !r; m++) r = ahwb_alloc(api, mk, &h->g[m][i], n * 256);
        if (!r) r = ahwb_alloc(api, mk, &h->ao[i], n * 256);
        if (!r) r = ahwb_alloc(api, mk, &h->sum[i], n * 2);
        if (!r && h->fast) r = ahwb_alloc(api, mk, &h->sh[i], n * 2);
    }
    h->valid = (uint8_t *)calloc((size_t)L, 1);
    if (r || !h->valid) { kd_heads_close(h); return -3; }
    return 0;
}
/* The rows that are real (h->valid is filled by the caller) into the mask: the others are no keys, but go through as queries like the rest (their values stay finite) */
static int kd_heads_mask(KdHeads *h) {
    void *p = NULL;
    if (kd_lock(&h->mask, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, &p) || !p) return -3;
    for (int t = 0; t < h->L; t++) ((uint16_t *)p)[t] = h->valid[t] ? 0 : f2h(-10000.0f);
    kd_unlock(&h->mask);
    return 0;
}
/* A step begins for the text (and size) of key; first: something that is the same at the first step of every picture */
static void kd_heads_step(KdHeads *h, uint64_t key, uint64_t first) {
    const size_t n = (size_t)h->blocks * h->H * h->L * 4, runs = (size_t)h->blocks * h->groups;
    int i = 0;
    while (i < KD_HD_STATES && h->st[i].key != key) i++;
    if (i == KD_HD_STATES) { i = h->st[0].used <= h->st[1].used ? 0 : 1; h->st[i].key = key; h->st[i].steps = 0; }
    h->cur = i;
    h->rows_fixed = h->exact_runs = h->fast_runs = 0;
    if (!h->st[i].r) h->st[i].r = (float *)malloc(n);
    if (!h->st[i].have) h->st[i].have = (uint8_t *)calloc(runs, 1);
    if (!h->st[i].r || !h->st[i].have) return;
    if (!h->st[i].steps || h->st[i].first == first) {      /* a new picture */
        h->st[i].first = first; h->st[i].steps = 0;
        if (h->has1) memcpy(h->st[i].r, h->r1, n);
        memset(h->st[i].have, h->has1, runs);
    } else if (h->st[i].steps == 1 && memchr(h->st[i].have, 0, runs) == NULL && (h->r1 || (h->r1 = (float *)malloc(n)))) {
        memcpy(h->r1, h->st[i].r, n);
        h->has1 = 1;
    }
    h->st[i].steps++;
    h->st[i].used = ++h->clock;
}

/* The rows of one run whose number did not serve, by several threads: head * L + row in list */
typedef struct { const KdHeads *h; const uint16_t *q, *k, *v; uint16_t *o; float *r; const int32_t *list; int n; atomic_int next; } KdHeadsFix;
static void *kd_heads_fix_fn(void *a_) {
    KdHeadsFix *a = (KdHeadsFix *)a_;
    const int L = a->h->L, hd = a->h->heads;
    float *s = (float *)malloc((size_t)L * 4);
    for (int i; s && (i = atomic_fetch_add(&a->next, 1)) < a->n;) {
        const int head = a->list[i] / L, t = a->list[i] % L;
        const uint16_t *k = a->k + (size_t)head * L * 128, *v = a->v + (size_t)head * L * 128;
        float q[128], o[128], mx = -1e30f, z = 0.f;
        for (int c = 0; c < 128; c++) { q[c] = h2f(a->q[((size_t)head * L + t) * 128 + c]); o[c] = 0.f; }
        for (int j = 0; j < L; j++) {
            if (!a->h->valid[j]) { s[j] = -1e30f; continue; }
            float32x4_t x = vdupq_n_f32(0.f), y = x;
            const uint16_t *kj = k + (size_t)j * 128;
            for (int c = 0; c < 128; c += 8) {
                const float16x8_t e = vreinterpretq_f16_u16(vld1q_u16(kj + c));
                x = vfmaq_f32(x, vld1q_f32(q + c), vcvt_f32_f16(vget_low_f16(e)));
                y = vfmaq_f32(y, vld1q_f32(q + c + 4), vcvt_high_f32_f16(e));
            }
            s[j] = vaddvq_f32(vaddq_f32(x, y));
            if (s[j] > mx) mx = s[j];
        }
        for (int j = 0; j < L; j++) {
            if (s[j] < mx - 25.f) continue;
            const float p = expf(s[j] - mx);
            const float32x4_t w = vdupq_n_f32(p);
            const uint16_t *vj = v + (size_t)j * 128;
            z += p;
            for (int c = 0; c < 128; c += 8) {
                const float16x8_t e = vreinterpretq_f16_u16(vld1q_u16(vj + c));
                vst1q_f32(o + c, vfmaq_f32(vld1q_f32(o + c), vcvt_f32_f16(vget_low_f16(e)), w));
                vst1q_f32(o + c + 4, vfmaq_f32(vld1q_f32(o + c + 4), vcvt_high_f32_f16(e), w));
            }
        }
        uint16_t *out = a->o + ((size_t)t * hd + head) * 128;
        for (int c = 0; c < 128; c++) out[c] = f2h(o[c] / z);
        a->r[(size_t)head * L + t] = mx + logf(z);
    }
    free(s);
    return NULL;
}
static int kd_heads_fix(KdHeads *h, int i, float *r, const int32_t *list, int n) {
    void *p[4] = {0};
    AhwbMem *m[4] = {&h->g[0][i], &h->g[1][i], &h->g[2][i], &h->ao[i]};
    int e = 0;
    for (int j = 0; j < 4 && !e; j++) e = kd_lock(m[j], AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | (j == 3 ? AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN : 0), &p[j]) || !p[j];
    if (!e) {
        KdHeadsFix a = { .h = h, .q = p[0], .k = p[1], .v = p[2], .o = p[3], .r = r, .list = list, .n = n };
        pthread_t th[KD_HD_THREADS]; int nt = 0;
        while (nt < KD_HD_THREADS - 1 && nt < n - 1 && pthread_create(&th[nt], NULL, kd_heads_fix_fn, &a) == 0) nt++;
        kd_heads_fix_fn(&a);
        for (int j = 0; j < nt; j++) pthread_join(th[j], NULL);
    }
    for (int j = 0; j < 4; j++) if (p[j]) kd_unlock(m[j]);
    return e ? -3 : 0;
}
/* How far some rows of run i are from the CPU's from the same queries, keys and values, as a share of their power (they are the CPU's after it); below 0: not known */
static double kd_heads_apart(KdHeads *h, int i) {
    enum { N = 48 };
    const int L = h->L, hd = h->heads;
    int32_t list[N]; int n = 0;
    for (int t = 0, j = 0; n < N && j < 4 * L; j++, t = (t + 37) % L) if (h->valid[t]) { list[n] = (n % hd) * L + t; n++; }
    float *was = (float *)malloc((size_t)N * 128 * 4), *r = (float *)malloc((size_t)hd * L * 4);
    double d = 0.0, z = 0.0;
    int ok = 0;
    void *p = NULL;
    if (n && was && r && !kd_lock(&h->ao[i], AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, &p) && p) {
        for (int j = 0; j < n; j++) for (int c = 0; c < 128; c++) was[j * 128 + c] = h2f(((const uint16_t *)p)[((size_t)(list[j] % L) * hd + list[j] / L) * 128 + c]);
        kd_unlock(&h->ao[i]);
        p = NULL;
        if (!kd_heads_fix(h, i, r, list, n) && !kd_lock(&h->ao[i], AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, &p) && p) {
            for (int j = 0; j < n; j++) for (int c = 0; c < 128; c++) {
                const double v = h2f(((const uint16_t *)p)[((size_t)(list[j] % L) * hd + list[j] / L) * 128 + c]), u = v - was[j * 128 + c];
                d += u * u; z += v * v;
            }
            kd_unlock(&h->ao[i]);
            ok = 1;
        }
    }
    free(was); free(r);
    return !ok ? -1.0 : isfinite(d) && z > 0.0 ? d / z : 1e9;
}
/* Whether run i of a block, just made by the fast or the exact graph, is right */
static int kd_heads_right(KdHeads *h, int block, int i, int fast) {
    const double d = kd_heads_apart(h, i);
    if (d <= 0.01) return 1;
    if (h->wrong++ < 6) kd_note("heads %d x %d, %s graph, block %d run %d: %.1e from the CPU's%s", h->heads, h->L, fast ? "fast" : "exact", block, i, d, g_keep ? ", runs kept" : "");
    return 0;
}
/* The attention of a block: g -> ao */
static int kd_heads_run(KdHeads *h, int block, double *ms) {
    const size_t n = (size_t)h->heads * h->L;
    float *R = h->st[h->cur].r;
    uint8_t *have = h->st[h->cur].have;
    for (int i = 0; i < h->groups; i++) {
        float *r = R ? R + ((size_t)block * h->H + (size_t)i * h->heads) * h->L : NULL;
        uint8_t *hv = have ? have + block * h->groups + i : NULL;
        KdBind in[5] = {kd_mem(&h->g[0][i], n * 256), kd_mem(&h->g[1][i], n * 256), kd_mem(&h->g[2][i], n * 256), kd_mem(&h->mask, (size_t)h->L * 2)}, out[3] = {kd_mem(&h->ao[i], n * 256), kd_mem(&h->sum[i], n * 2)};
        void *p = NULL, *q = NULL;
        int done = 0;
        if (h->fast && r && hv && *hv) {
            if (kd_lock(&h->sh[i], AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, &p) || !p) return -3;
            for (size_t j = 0; j < n; j++) { const uint16_t u = f2h(r[j] - KD_HD_ROOM); ((uint16_t *)p)[j] = u; r[j] = h2f(u); }
            kd_unlock(&h->sh[i]);
            in[4] = kd_mem(&h->sh[i], n * 2);
            const int e = kd_exec(h->api, h->cmp[1], "heads fast", in, 5, out, 2, ms);
            if (e) return e;
            const int most = h->L / 2;
            int32_t *list = (int32_t *)malloc((size_t)most * 4);
            int bad = 0;
            p = NULL;
            if (!list || kd_lock(&h->sum[i], AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, &p) || !p) { free(list); return -3; }
            for (size_t j = 0; j < n && bad <= most; j++) {
                const float z = 64.f * h2f(((const uint16_t *)p)[j]);
                if (z >= 1.f && z <= 64000.f) r[j] += logf(z);
                else if (bad++ < most) list[bad - 1] = (int32_t)j;
            }
            kd_unlock(&h->sum[i]);
            if (bad <= most) {
                const int e2 = bad ? kd_heads_fix(h, i, r, list, bad) : 0;
                if (e2) { free(list); return e2; }
                h->rows_fixed += bad;
                h->fast_runs++;
                done = 1;
            }
            free(list);
            if (done && h->test && !kd_heads_right(h, block, i, 1)) {      /* once more with no runs kept, then without this graph */
                const char c = '0';
                done = 0; h->fast_runs = 0;
                if (g_keep) { kd_exec_drop(); g_keep = 0; g_alone = 1; }
                else { h->fast = h->test = 0; kd_write_file_atomic(h->ok, &c, 1); kd_note("heads %d x %d: the exact graph only from now on", h->heads, h->L); }
            }
        }
        if (done) continue;
        out[2] = kd_mem(&h->mx, n * 2);
        const int e = kd_exec(h->api, h->cmp[0], "heads", in, 4, out, 3, ms);
        if (e) return e;
        h->exact_runs++;
        if (h->test && !kd_heads_right(h, block, i, 0)) {
            int e1 = 0, right = 0;
            if (g_keep) {
                kd_exec_drop(); g_keep = 0; g_alone = 1;
                e1 = kd_exec(h->api, h->cmp[0], "heads", in, 4, out, 3, ms);
                right = !e1 && kd_heads_right(h, block, i, 0);
            }
            if (e1 || (!right && h->strict)) return e1 ? e1 : KD_HD_WRONG;
        }
        p = NULL;
        if (!r || !hv || kd_lock(&h->sum[i], AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, &p) || !p) continue;
        if (kd_lock(&h->mx, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, &q) || !q) { kd_unlock(&h->sum[i]); continue; }
        for (size_t j = 0; j < n; j++) r[j] = h2f(((const uint16_t *)q)[j]) + logf(64.f * h2f(((const uint16_t *)p)[j]));
        kd_unlock(&h->mx);
        kd_unlock(&h->sum[i]);
        *hv = 1;
    }
    if (h->test && block == h->blocks - 1 && h->fast_runs * 2 >= h->blocks * h->groups) {
        const char c = g_alone ? '2' : '1';
        h->test = 0;
        kd_write_file_atomic(h->ok, &c, 1);
        kd_note("heads %d x %d: a step of the fast graph is right%s", h->heads, h->L, g_keep ? ", runs kept" : "");
    }
    return 0;
}

#endif /* KD_HEADS_INC */
