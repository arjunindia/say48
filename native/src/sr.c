/* SpeechSR-48k generator in C with an optional AVX2 kernel path.

   Mirrors HierSpeechpp/speechsr48k/speechsr.py:
     conv_pre(1->32, k7) -> linear interp x3 -> 3 x AMPBlock0 averaged
     -> Activation1d(SnakeBeta) -> conv_post(32->1, k7) -> tanh
   Each AMPBlock0: 3 x [(act, conv1[d]), (act, conv2[1])] with a residual add.

   Tensors are [channels, time] row-major, float32.
*/
#include "sr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef SR_AVX2
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef SR_PROFILE
static double g_prof_conv = 0.0, g_prof_act = 0.0, g_prof_interp = 0.0;
static double g_prof_res = 0.0, g_prof_tail = 0.0;
#define PROF_T0() omp_get_wtime()
#define PROF_ADD(var, t0) var += omp_get_wtime() - (t0)
#else
#define PROF_T0() 0.0
#define PROF_ADD(var, t0) (void)(t0)
#endif

#define CH 32
#define N_BLOCKS 3
#define FIR_K 12
#define FIR_PAD 5
#define UP_CROP 15
#define N_TABLE 256
#ifndef SR_CONV_TILE
#define SR_CONV_TILE 256
#endif

typedef struct {
    const float *w;
    const float *b;
    int k;
    int dil;
    int pad;
    float *wp; /* AVX2 layout: [co/4][ci][k][4], owned */
} conv_t;

typedef struct {
    const float *alpha;
    const float *beta;
} snake_t;

typedef struct {
    snake_t act[6];
    conv_t c1[3];
    conv_t c2[3];
} amp_t;

struct sr_model {
    conv_t conv_pre;
    amp_t amp[N_BLOCKS];
    snake_t act_post;
    conv_t conv_post;
    const float *up_filter;   /* FIR_K taps, cutoff 0.25 */
    const float *down_filter; /* FIR_K taps, cutoff 0.25 */

    float *weights; /* owns the whole flat file */
    char *names[N_TABLE];
    const float *ptrs[N_TABLE];
    int dims[N_TABLE][3];
    int n_entries;

    int core, ctx;
    const char *dump_dir;
    int dump_idx;

    /* scratch buffers (max window) */
    float *b_x, *b_x3, *b_t1, *b_t2, *b_sum, *b_blk;
    int cap_window; /* samples per window at 16 kHz */

    /* Per-OpenMP-thread activation scratch (2 * 3 * cap_window floats each). */
    float *b_scratch;
    size_t scratch_stride;
    int cap_scratch_window;
    int cap_scratch_threads;
};

/* ---------------------------------------------------------------- weights */

static int table_find(const sr_model *m, const char *name) {
    for (int i = 0; i < m->n_entries; i++)
        if (strcmp(m->names[i], name) == 0) return i;
    return -1;
}

static const float *get(const sr_model *m, const char *name) {
    int i = table_find(m, name);
    if (i < 0) {
        fprintf(stderr, "sr: missing tensor '%s'\n", name);
        exit(1);
    }
    return m->ptrs[i];
}

static int pack_conv(conv_t *c, int cin, int cout) {
    if (cout % 4 != 0 || cin <= 0 || cout <= 0) return 0;
    size_t n = (size_t)(cout / 4) * cin * c->k * 4;
    float *wp = malloc(n * sizeof(float));
    if (!wp) return -1;
    for (int g = 0; g < cout / 4; g++) {
        for (int ci = 0; ci < cin; ci++) {
            for (int kk = 0; kk < c->k; kk++) {
                for (int j = 0; j < 4; j++) {
                    int co = g * 4 + j;
                    wp[(((size_t)g * cin + ci) * c->k + kk) * 4 + j] =
                        c->w[((size_t)co * cin + ci) * c->k + kk];
                }
            }
        }
    }
    c->wp = wp;
    return 0;
}

static void free_packed_conv(conv_t *c) {
    free(c->wp);
    c->wp = NULL;
}

static void expect(const sr_model *m, const char *name, int d0, int d1, int d2) {
    int i = table_find(m, name);
    if (i < 0) {
        fprintf(stderr, "sr: missing tensor '%s'\n", name);
        exit(1);
    }
    if (m->dims[i][0] != d0 || m->dims[i][1] != d1 || m->dims[i][2] != d2) {
        fprintf(stderr, "sr: tensor '%s' has shape %d %d %d, expected %d %d %d\n", name,
                m->dims[i][0], m->dims[i][1], m->dims[i][2], d0, d1, d2);
        exit(1);
    }
}

sr_model *sr_load(const char *weights_bin, const char *weights_txt) {
    sr_model *m = calloc(1, sizeof(*m));
    if (!m) return NULL;

    FILE *f = fopen(weights_bin, "rb");
    if (!f) {
        fprintf(stderr, "sr: cannot open %s\n", weights_bin);
        free(m);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    m->weights = malloc((size_t)sz);
    if (!m->weights || fread(m->weights, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "sr: cannot read %s\n", weights_bin);
        fclose(f);
        free(m->weights);
        free(m);
        return NULL;
    }
    fclose(f);

    FILE *t = fopen(weights_txt, "r");
    if (!t) {
        fprintf(stderr, "sr: cannot open %s\n", weights_txt);
        sr_free(m);
        return NULL;
    }
    char name[128];
    long off;
    while (m->n_entries < N_TABLE && fscanf(t, "%127s %ld", name, &off) == 2) {
        int d[3] = {1, 1, 1}, nd = 0, v;
        while (nd < 3 && fscanf(t, "%d", &v) == 1) d[nd++] = v;
        int i = m->n_entries++;
        size_t name_len = strlen(name) + 1;
        m->names[i] = malloc(name_len);
        if (m->names[i]) memcpy(m->names[i], name, name_len);
        m->ptrs[i] = m->weights + off;
        memcpy(m->dims[i], d, sizeof d);
    }
    fclose(t);

    /* conv_pre: [32, 1, 7] */
    expect(m, "conv_pre.weight", CH, 1, 7);
    m->conv_pre.w = get(m, "conv_pre.weight");
    m->conv_pre.b = get(m, "conv_pre.bias");
    m->conv_pre.k = 7;
    m->conv_pre.dil = 1;
    m->conv_pre.pad = 3;
#ifdef SR_AVX2
    pack_conv(&m->conv_pre, 1, CH);
#endif

    char buf[160];
    for (int j = 0; j < N_BLOCKS; j++) {
        amp_t *a = &m->amp[j];
        int ks = (j == 0) ? 3 : (j == 1) ? 7 : 11;
        for (int i = 0; i < 3; i++) {
            int dil = 2 * i + 1;
            snprintf(buf, sizeof buf, "resblocks.%d.convs1.%d.weight", j, i);
            expect(m, buf, CH, CH, ks);
            a->c1[i].w = get(m, buf);
            snprintf(buf, sizeof buf, "resblocks.%d.convs1.%d.bias", j, i);
            a->c1[i].b = get(m, buf);
            a->c1[i].k = ks;
            a->c1[i].dil = dil;
            a->c1[i].pad = (ks * dil - dil) / 2; /* get_padding(ks, dil) */

            snprintf(buf, sizeof buf, "resblocks.%d.convs2.%d.weight", j, i);
            expect(m, buf, CH, CH, ks);
            a->c2[i].w = get(m, buf);
            snprintf(buf, sizeof buf, "resblocks.%d.convs2.%d.bias", j, i);
            a->c2[i].b = get(m, buf);
            a->c2[i].k = ks;
            a->c2[i].dil = 1;
            a->c2[i].pad = (ks - 1) / 2;
#ifdef SR_AVX2
            pack_conv(&a->c1[i], CH, CH);
            pack_conv(&a->c2[i], CH, CH);
#endif

            for (int h = 0; h < 2; h++) {
                snprintf(buf, sizeof buf, "resblocks.%d.activations.%d.act.alpha", j, 2 * i + h);
                a->act[2 * i + h].alpha = get(m, buf);
                snprintf(buf, sizeof buf, "resblocks.%d.activations.%d.act.beta", j, 2 * i + h);
                a->act[2 * i + h].beta = get(m, buf);
            }
        }
    }
    m->act_post.alpha = get(m, "activation_post.act.alpha");
    m->act_post.beta = get(m, "activation_post.act.beta");

    expect(m, "conv_post.weight", 1, CH, 7);
    m->conv_post.w = get(m, "conv_post.weight");
    m->conv_post.b = NULL;
    m->conv_post.k = 7;
    m->conv_post.dil = 1;
    m->conv_post.pad = 3;

    /* all Activation1d blocks share the same kaiser filters */
    m->up_filter = get(m, "activation_post.upsample.filter");
    m->down_filter = get(m, "activation_post.downsample.lowpass.filter");

    m->core = 4096;
    m->ctx = 512;
    return m;
}

void sr_free(sr_model *m) {
    if (!m) return;
    free_packed_conv(&m->conv_pre);
    for (int j = 0; j < N_BLOCKS; j++) {
        for (int i = 0; i < 3; i++) {
            free_packed_conv(&m->amp[j].c1[i]);
            free_packed_conv(&m->amp[j].c2[i]);
        }
    }
    free_packed_conv(&m->conv_post);
    for (int i = 0; i < m->n_entries; i++) free(m->names[i]);
    free(m->weights);
    free(m->b_x);
    free(m->b_x3);
    free(m->b_t1);
    free(m->b_t2);
    free(m->b_sum);
    free(m->b_blk);
    free(m->b_scratch);
    free(m);
}

void sr_set_window(sr_model *m, int core, int ctx) {
    m->core = core;
    m->ctx = ctx;
}

void sr_set_threads(int n) {
    if (n <= 0) return;
#ifdef _OPENMP
    omp_set_num_threads(n);
#endif
}

void sr_set_dump(sr_model *m, const char *dir) {
    m->dump_dir = dir;
    m->dump_idx = 0;
}

/* ---------------------------------------------------------------- kernels */

#ifdef SR_AVX2
/* sin(x)^2 for 8 floats. SnakeBeta only needs the square, which has period pi,
   so range-reduce to [-pi/2, pi/2] and evaluate a degree-5 polynomial in r^2.
   Max abs error over the reduced range is ~2e-7 for float32 inputs. */
static inline __m256 sin2_256_ps(__m256 y) {
    const __m256 inv_pi = _mm256_set1_ps(0.31830987334251404f);
    const __m256 pi_hi = _mm256_set1_ps(3.1415927410125732f);
    const __m256 pi_lo = _mm256_set1_ps(-8.742277657347586e-08f);
    __m256 fn = _mm256_round_ps(_mm256_mul_ps(y, inv_pi),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fn, pi_hi, y);
    r = _mm256_fnmadd_ps(fn, pi_lo, r);
    __m256 u = _mm256_mul_ps(r, r);

    __m256 p = _mm256_set1_ps(-3.6310943966688196e-06f);
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(0.0001393493675564441f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-0.0031723982878150768f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(0.044443177325920256f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-0.33333306615905217f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(0.9999999908494501f));
    return _mm256_mul_ps(p, u);
}
#endif

static void conv1d_scalar_range(const conv_t *c, const float *x, int cin, int T, float *y,
                                int co0, int nc, int tb, int te) {
    for (int j = 0; j < nc; j++) {
        int co = co0 + j;
        float *acc = y + (size_t)co * T;
        float bias = c->b ? c->b[co] : 0.0f;
        for (int t = tb; t < te; t++) acc[t] = bias;
        for (int ci = 0; ci < cin; ci++) {
            const float *xc = x + (size_t)ci * T;
            const float *wc = c->w + ((size_t)co * cin + ci) * c->k;
            for (int kk = 0; kk < c->k; kk++) {
                int off = kk * c->dil - c->pad;
                int lo = off < 0 ? -off : 0;
                int hi = T - off < T ? T - off : T;
                int s = tb < lo ? lo : tb;
                int e = te > hi ? hi : te;
                float wv = wc[kk];
                for (int t = s; t < e; t++) acc[t] += xc[t + off] * wv;
            }
        }
    }
}

#ifdef SR_AVX2
/* AVX2 direct convolution for one group of 4 output channels with prepacked
   weights [co/4][ci][k][4]. Four output channels x two 8-sample time vectors
   give eight independent FMA accumulators and reuse each broadcast weight
   across 16 time samples. */
static void conv1d_avx2_group(const conv_t *c, const float *x, int cin, int T, float *y,
                              int g, int t0, int t1) {
    int pad = c->pad;
    int vstart = t0 < pad ? pad : t0;
    int vend = t1 > T - pad ? T - pad : t1;
    int co0 = g * 4;
    const float *wg = c->wp + (size_t)g * cin * c->k * 4;

    if (vstart >= vend) {
        conv1d_scalar_range(c, x, cin, T, y, co0, 4, t0, t1);
        return;
    }
    if (t0 < vstart) conv1d_scalar_range(c, x, cin, T, y, co0, 4, t0, vstart);

    float b0v = c->b ? c->b[co0] : 0.0f;
    float b1v = c->b ? c->b[co0 + 1] : 0.0f;
    float b2v = c->b ? c->b[co0 + 2] : 0.0f;
    float b3v = c->b ? c->b[co0 + 3] : 0.0f;
    int tb = vstart;

    int dil = c->dil;
    size_t k4 = (size_t)c->k * 4;
    for (; tb + 15 < vend; tb += 16) {
        __m256 a0 = _mm256_set1_ps(b0v), a1 = _mm256_set1_ps(b1v);
        __m256 a2 = _mm256_set1_ps(b2v), a3 = _mm256_set1_ps(b3v);
        __m256 c0 = a0, c1 = a1, c2 = a2, c3 = a3;
        const float *xc = x + tb - pad;
        const float *wc = wg;
        for (int ci = 0; ci < cin; ci++) {
            const float *xk = xc;
            const float *wk = wc;
            for (int kk = 0; kk < c->k; kk++) {
                __m256 x0 = _mm256_loadu_ps(xk);
                __m256 x1 = _mm256_loadu_ps(xk + 8);
                __m256 w0 = _mm256_broadcast_ss(wk + 0);
                __m256 w1 = _mm256_broadcast_ss(wk + 1);
                __m256 w2 = _mm256_broadcast_ss(wk + 2);
                __m256 w3 = _mm256_broadcast_ss(wk + 3);
                a0 = _mm256_fmadd_ps(x0, w0, a0);
                c0 = _mm256_fmadd_ps(x1, w0, c0);
                a1 = _mm256_fmadd_ps(x0, w1, a1);
                c1 = _mm256_fmadd_ps(x1, w1, c1);
                a2 = _mm256_fmadd_ps(x0, w2, a2);
                c2 = _mm256_fmadd_ps(x1, w2, c2);
                a3 = _mm256_fmadd_ps(x0, w3, a3);
                c3 = _mm256_fmadd_ps(x1, w3, c3);
                xk += dil;
                wk += 4;
            }
            xc += T;
            wc += k4;
        }
        _mm256_storeu_ps(y + (size_t)co0 * T + tb, a0);
        _mm256_storeu_ps(y + (size_t)(co0 + 1) * T + tb, a1);
        _mm256_storeu_ps(y + (size_t)(co0 + 2) * T + tb, a2);
        _mm256_storeu_ps(y + (size_t)(co0 + 3) * T + tb, a3);
        _mm256_storeu_ps(y + (size_t)co0 * T + tb + 8, c0);
        _mm256_storeu_ps(y + (size_t)(co0 + 1) * T + tb + 8, c1);
        _mm256_storeu_ps(y + (size_t)(co0 + 2) * T + tb + 8, c2);
        _mm256_storeu_ps(y + (size_t)(co0 + 3) * T + tb + 8, c3);
    }
    if (tb + 7 < vend) {
        __m256 a0 = _mm256_set1_ps(b0v), a1 = _mm256_set1_ps(b1v);
        __m256 a2 = _mm256_set1_ps(b2v), a3 = _mm256_set1_ps(b3v);
        const float *xc = x + tb - pad;
        const float *wc = wg;
        for (int ci = 0; ci < cin; ci++) {
            const float *xk = xc;
            const float *wk = wc;
            for (int kk = 0; kk < c->k; kk++) {
                __m256 xv = _mm256_loadu_ps(xk);
                a0 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(wk + 0), a0);
                a1 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(wk + 1), a1);
                a2 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(wk + 2), a2);
                a3 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(wk + 3), a3);
                xk += dil;
                wk += 4;
            }
            xc += T;
            wc += k4;
        }
        _mm256_storeu_ps(y + (size_t)co0 * T + tb, a0);
        _mm256_storeu_ps(y + (size_t)(co0 + 1) * T + tb, a1);
        _mm256_storeu_ps(y + (size_t)(co0 + 2) * T + tb, a2);
        _mm256_storeu_ps(y + (size_t)(co0 + 3) * T + tb, a3);
        tb += 8;
    }
    if (tb < vend) conv1d_scalar_range(c, x, cin, T, y, co0, 4, tb, vend);
    if (vend < t1) conv1d_scalar_range(c, x, cin, T, y, co0, 4, vend, t1);
}
#endif

static void conv1d(const conv_t *c, const float *x, int cin, int T, float *y, int cout) {
    double _p0 = PROF_T0();
    const int TILE = SR_CONV_TILE;
    int ntiles = (T + TILE - 1) / TILE;
    int tile;
#ifdef SR_AVX2
    if (c->wp && cout % 4 == 0) {
        int ngroups = cout / 4;
        int nthr = 1;
#ifdef _OPENMP
        nthr = omp_get_max_threads();
        if (nthr < 1) nthr = 1;
#endif
        /* Choose equal-sized tiles whose boundaries are multiples of 8
           samples (so every tile uses the same 16/8-wide vector loops) and
           whose (tile, group) task count is a multiple of the thread count. */
        int g = nthr, b = ngroups;
        while (b) { int r = g % b; g = b; b = r; }
        int step = nthr / g;
        int units = T / 8;
        int ntiles;
        if (units < 1) {
            ntiles = 1;
        } else {
            ntiles = (units + (SR_CONV_TILE / 8) - 1) / (SR_CONV_TILE / 8);
            if (ntiles < 1) ntiles = 1;
            ntiles = ((ntiles + step - 1) / step) * step;
            if (ntiles > units) ntiles = units;
        }
        int base_u = units / ntiles;
        int rem_u = units - base_u * ntiles;
        int ntasks = ntiles * ngroups;
        long long macs = (long long)T * cout * cin * c->k;
        int task;
        (void)TILE; (void)tile;
#pragma omp parallel for schedule(static) if (nthr > 1 && ntasks > 4 && macs > 500000)
        for (task = 0; task < ntasks; task++) {
            int tg = task / ngroups;
            int og = task - tg * ngroups;
            int u0 = tg * base_u + (tg < rem_u ? tg : rem_u);
            int nu = base_u + (tg < rem_u ? 1 : 0);
            int t0 = u0 * 8;
            int t1 = tg == ntiles - 1 ? T : t0 + nu * 8;
            conv1d_avx2_group(c, x, cin, T, y, og, t0, t1);
        }
        PROF_ADD(g_prof_conv, _p0);
        return;
    }
#endif
    /* Time tiles keep the input slice for all cin rows in L2. Within a tile,
       four output channels share each loaded x vector and keep their
       accumulators in ymm registers. */
#pragma omp parallel for if (ntiles > 4)
    for (tile = 0; tile < ntiles; tile++) {
        int t0 = tile * TILE;
        int t1 = t0 + TILE < T ? t0 + TILE : T;

        for (int co0 = 0; co0 < cout; co0 += 4) {
            int nc = cout - co0 < 4 ? cout - co0 : 4;
#ifdef SR_AVX2
            for (int tb = t0; tb < t1; tb += 8) {
                int te = tb + 8 < t1 ? tb + 8 : t1;
                if (tb < c->pad || te > T - c->pad || te - tb < 8) { /* edges: scalar, exact padding */
                    for (int j = 0; j < nc; j++) {
                        float *accj = y + (size_t)(co0 + j) * T;
                        float bias = c->b ? c->b[co0 + j] : 0.0f;
                        for (int t = tb; t < te; t++) accj[t] = bias;
                        for (int ci = 0; ci < cin; ci++) {
                            const float *xc = x + (size_t)ci * T;
                            const float *wc = c->w + ((size_t)(co0 + j) * cin + ci) * c->k;
                            for (int kk = 0; kk < c->k; kk++) {
                                int off = kk * c->dil - c->pad;
                                int lo = off < 0 ? -off : 0;
                                int hi = T - off < T ? T - off : T;
                                int s = tb < lo ? lo : tb;
                                int e = te > hi ? hi : te;
                                float wv = wc[kk];
                                for (int t = s; t < e; t++) accj[t] += xc[t + off] * wv;
                            }
                        }
                    }
                    continue;
                }

                __m256 acc0 = _mm256_set1_ps(c->b ? c->b[co0] : 0.0f);
                __m256 acc1 = _mm256_set1_ps(c->b && nc > 1 ? c->b[co0 + 1] : 0.0f);
                __m256 acc2 = _mm256_set1_ps(c->b && nc > 2 ? c->b[co0 + 2] : 0.0f);
                __m256 acc3 = _mm256_set1_ps(c->b && nc > 3 ? c->b[co0 + 3] : 0.0f);
                for (int ci = 0; ci < cin; ci++) {
                    const float *xc = x + (size_t)ci * T;
                    for (int kk = 0; kk < c->k; kk++) {
                        int off = kk * c->dil - c->pad;
                        __m256 xv = _mm256_loadu_ps(xc + tb + off);
                        const float *wc = c->w + ((size_t)co0 * cin + ci) * c->k + kk;
                        size_t stride = (size_t)cin * c->k;
                        acc0 = _mm256_fmadd_ps(xv, _mm256_set1_ps(wc[0]), acc0);
                        if (nc > 1) acc1 = _mm256_fmadd_ps(xv, _mm256_set1_ps(wc[stride]), acc1);
                        if (nc > 2) acc2 = _mm256_fmadd_ps(xv, _mm256_set1_ps(wc[2 * stride]), acc2);
                        if (nc > 3) acc3 = _mm256_fmadd_ps(xv, _mm256_set1_ps(wc[3 * stride]), acc3);
                    }
                }
                _mm256_storeu_ps(y + (size_t)co0 * T + tb, acc0);
                if (nc > 1) _mm256_storeu_ps(y + (size_t)(co0 + 1) * T + tb, acc1);
                if (nc > 2) _mm256_storeu_ps(y + (size_t)(co0 + 2) * T + tb, acc2);
                if (nc > 3) _mm256_storeu_ps(y + (size_t)(co0 + 3) * T + tb, acc3);
            }
#else
            for (int j = 0; j < nc; j++) {
                int co = co0 + j;
                float *acc = y + (size_t)co * T;
                float bias = c->b ? c->b[co] : 0.0f;
                for (int tt = t0; tt < t1; tt++) acc[tt] = bias;
                for (int ci = 0; ci < cin; ci++) {
                    const float *xc = x + (size_t)ci * T;
                    const float *wc = c->w + ((size_t)co * cin + ci) * c->k;
                    for (int kk = 0; kk < c->k; kk++) {
                        float wv = wc[kk];
                        int off = kk * c->dil - c->pad;
                        int lo = off < 0 ? -off : 0;
                        int hi = T - off < T ? T - off : T;
                        if (lo < t0) lo = t0;
                        if (hi > t1) hi = t1;
                        for (int t = lo; t < hi; t++) acc[t] += xc[t + off] * wv;
                    }
                }
            }
#endif
        }
    }
    PROF_ADD(g_prof_conv, _p0);
}

/* Fused Activation1d: upsample2 -> SnakeBeta -> downsample2, one channel at a time.
   Up- and down-sampling are linear soon-to-be-streaming FIRs around a pointwise
   SnakeBeta, so keeping a channel's (even, odd) polyphase samples in a small
   per-thread scratch buffer avoids the global 32 x 2T intermediate tensor and
   turns three per-channel OpenMP regions into one. */
static inline float clamp_sample(const float *x, int T, int i) {
    i = i < 0 ? 0 : (i >= T ? T - 1 : i);
    return x[i];
}

static void activation_channel(const sr_model *m, const snake_t *a, int c, const float *xc,
                               int T, float *yc, float *scratch) {
    const float eps = 1e-9f;
    float fe[6], fo[6];
    for (int q = 0; q < 6; q++) {
        fe[q] = m->down_filter[2 * q];
        fo[q] = m->down_filter[2 * q + 1];
    }
    float upe[6], upo[6];
    for (int q = 0; q < 6; q++) {
        upe[q] = m->up_filter[2 * q];     /* fe of up filter -> odd polyphase */
        upo[q] = m->up_filter[2 * q + 1]; /* fo of up filter -> even polyphase */
    }

    /* even[i] is up[2*i] (uses up_filter odd taps), odd[i] is up[2*i+1]. */
    float *even = scratch;
    float *odd = scratch + T;

    int i = 0;
#ifdef SR_AVX2
    if (T >= 11) {
        for (; i < 3; i++) {
            float e = 0.0f, o = 0.0f;
            for (int q = 0; q < 6; q++) {
                e += clamp_sample(xc, T, i + 2 - q) * upo[q];
                o += clamp_sample(xc, T, i + 3 - q) * upe[q];
            }
            even[i] = 2.0f * e;
            odd[i] = 2.0f * o;
        }
        __m256 two = _mm256_set1_ps(2.0f);
        /* Eight independent time vectors per polyphase row: 8 accumulators
           plus the 6 tap weights fit in 16 YMM registers, with each input
           vector folded into its FMA. */
        for (; i + 67 <= T; i += 64) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int q = 0; q < 6; q++) {
                __m256 w = _mm256_set1_ps(upo[q]);
                const float *p = xc + i + 2 - q;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p), w, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 8), w, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 16), w, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 24), w, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 32), w, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 40), w, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 48), w, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 56), w, a7);
            }
            _mm256_storeu_ps(even + i, _mm256_mul_ps(a0, two));
            _mm256_storeu_ps(even + i + 8, _mm256_mul_ps(a1, two));
            _mm256_storeu_ps(even + i + 16, _mm256_mul_ps(a2, two));
            _mm256_storeu_ps(even + i + 24, _mm256_mul_ps(a3, two));
            _mm256_storeu_ps(even + i + 32, _mm256_mul_ps(a4, two));
            _mm256_storeu_ps(even + i + 40, _mm256_mul_ps(a5, two));
            _mm256_storeu_ps(even + i + 48, _mm256_mul_ps(a6, two));
            _mm256_storeu_ps(even + i + 56, _mm256_mul_ps(a7, two));
        }
        int j = 3;
        for (; j + 67 <= T; j += 64) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int q = 0; q < 6; q++) {
                __m256 w = _mm256_set1_ps(upe[q]);
                const float *p = xc + j + 3 - q;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p), w, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 8), w, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 16), w, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 24), w, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 32), w, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 40), w, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 48), w, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 56), w, a7);
            }
            _mm256_storeu_ps(odd + j, _mm256_mul_ps(a0, two));
            _mm256_storeu_ps(odd + j + 8, _mm256_mul_ps(a1, two));
            _mm256_storeu_ps(odd + j + 16, _mm256_mul_ps(a2, two));
            _mm256_storeu_ps(odd + j + 24, _mm256_mul_ps(a3, two));
            _mm256_storeu_ps(odd + j + 32, _mm256_mul_ps(a4, two));
            _mm256_storeu_ps(odd + j + 40, _mm256_mul_ps(a5, two));
            _mm256_storeu_ps(odd + j + 48, _mm256_mul_ps(a6, two));
            _mm256_storeu_ps(odd + j + 56, _mm256_mul_ps(a7, two));
        }
        /* The two loops cover the same prefix (their bounds allow one extra
           sample for the even row, so j can only be >= i by one block). */
        for (; i + 7 <= T - 4; i += 8) {
            __m256 e = _mm256_setzero_ps(), o = _mm256_setzero_ps();
            for (int q = 0; q < 6; q++) {
                e = _mm256_fmadd_ps(_mm256_loadu_ps(xc + i + 2 - q), _mm256_set1_ps(upo[q]), e);
                o = _mm256_fmadd_ps(_mm256_loadu_ps(xc + i + 3 - q), _mm256_set1_ps(upe[q]), o);
            }
            _mm256_storeu_ps(even + i, _mm256_mul_ps(e, two));
            _mm256_storeu_ps(odd + i, _mm256_mul_ps(o, two));
        }
    }
#endif
    for (; i < T; i++) {
        float e = 0.0f, o = 0.0f;
        for (int q = 0; q < 6; q++) {
            e += clamp_sample(xc, T, i + 2 - q) * upo[q];
            o += clamp_sample(xc, T, i + 3 - q) * upe[q];
        }
        even[i] = 2.0f * e;
        odd[i] = 2.0f * o;
    }

    float alpha = expf(a->alpha[c]);
    float beta = expf(a->beta[c]) + eps;
    int t = 0;
#ifdef SR_AVX2
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vb = _mm256_set1_ps(1.0f / beta);
    /* Both polyphase rows in one loop: two independent sin^2 chains share
       the constants and halve loop/control overhead. */
    for (; t + 7 < T; t += 8) {
        __m256 ve = _mm256_loadu_ps(even + t);
        __m256 vo = _mm256_loadu_ps(odd + t);
        __m256 se2 = sin2_256_ps(_mm256_mul_ps(ve, va));
        __m256 so2 = sin2_256_ps(_mm256_mul_ps(vo, va));
        _mm256_storeu_ps(even + t, _mm256_fmadd_ps(se2, vb, ve));
        _mm256_storeu_ps(odd + t, _mm256_fmadd_ps(so2, vb, vo));
    }
#endif
    for (; t < T; t++) {
        float se = sinf(even[t] * alpha);
        float so = sinf(odd[t] * alpha);
        even[t] += se * se / beta;
        odd[t] += so * so / beta;
    }

    /* Downsample. Interior output t in [3, T-4] has no clamped taps:
       xe[t+q] = up[2*(t+q)-5] = odd[t+q-3], xo[t+q] = even[t+q-2]. */
    t = 0;
    if (T >= 11) {
        for (; t < 3; t++) {
            float acc = 0.0f;
            for (int q = 0; q < 6; q++) {
                int ie = 2 * (t + q) - FIR_PAD;
                int io = 2 * (t + q) - FIR_PAD + 1;
                ie = ie < 0 ? 0 : (ie >= 2 * T ? 2 * T - 1 : ie);
                io = io < 0 ? 0 : (io >= 2 * T ? 2 * T - 1 : io);
                float xe = (ie & 1) ? odd[ie >> 1] : even[ie >> 1];
                float xo = (io & 1) ? odd[io >> 1] : even[io >> 1];
                acc += xe * fe[q] + xo * fo[q];
            }
            yc[t] = acc;
        }
#ifdef SR_AVX2
        for (; t + 31 <= T - 4; t += 32) {
            const float *ob = odd + t - 3;
            const float *eb = even + t - 2;
            __m256 wf = _mm256_set1_ps(fe[0]);
            __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(ob), wf);
            __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(ob + 8), wf);
            __m256 a2 = _mm256_mul_ps(_mm256_loadu_ps(ob + 16), wf);
            __m256 a3 = _mm256_mul_ps(_mm256_loadu_ps(ob + 24), wf);
            __m256 wg = _mm256_set1_ps(fo[0]);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(eb), wg, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(eb + 8), wg, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(eb + 16), wg, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(eb + 24), wg, a3);
            for (int q = 1; q < 6; q++) {
                wf = _mm256_set1_ps(fe[q]);
                wg = _mm256_set1_ps(fo[q]);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ob + q), wf, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ob + 8 + q), wf, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(ob + 16 + q), wf, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(ob + 24 + q), wf, a3);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(eb + q), wg, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(eb + 8 + q), wg, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(eb + 16 + q), wg, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(eb + 24 + q), wg, a3);
            }
            _mm256_storeu_ps(yc + t, a0);
            _mm256_storeu_ps(yc + t + 8, a1);
            _mm256_storeu_ps(yc + t + 16, a2);
            _mm256_storeu_ps(yc + t + 24, a3);
        }
        for (; t + 7 <= T - 4; t += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int q = 0; q < 6; q++) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(odd + t + q - 3), _mm256_set1_ps(fe[q]), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(even + t + q - 2), _mm256_set1_ps(fo[q]), acc);
            }
            _mm256_storeu_ps(yc + t, acc);
        }
#endif
    }
    for (; t < T; t++) {
        float acc = 0.0f;
        for (int q = 0; q < 6; q++) {
            int ie = 2 * (t + q) - FIR_PAD;
            int io = 2 * (t + q) - FIR_PAD + 1;
            ie = ie < 0 ? 0 : (ie >= 2 * T ? 2 * T - 1 : ie);
            io = io < 0 ? 0 : (io >= 2 * T ? 2 * T - 1 : io);
            float xe = (ie & 1) ? odd[ie >> 1] : even[ie >> 1];
            float xo = (io & 1) ? odd[io >> 1] : even[io >> 1];
            acc += xe * fe[q] + xo * fo[q];
        }
        yc[t] = acc;
    }
}

static int current_max_threads(void) {
#ifdef _OPENMP
    int n = omp_get_max_threads();
    return n > 0 ? n : 1;
#else
    return 1;
#endif
}

static void activation(sr_model *m, const snake_t *a, const float *x, int C, int T, float *y) {
    double _p0 = PROF_T0();
#ifdef _OPENMP
    int max_threads = current_max_threads();
    if (max_threads > m->cap_scratch_threads ||
        T > 3 * m->cap_scratch_window) {
        /* sr_forward() normally ensures this up front; keep the fallback serial. */
        activation_channel(m, a, 0, x, T, y, m->b_scratch);
        for (int c = 1; c < C; c++)
            activation_channel(m, a, c, x + (size_t)c * T, T, y + (size_t)c * T, m->b_scratch);
    } else {
#pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int c;
            float *scratch = m->b_scratch + (size_t)tid * m->scratch_stride;
#pragma omp for schedule(static)
            for (c = 0; c < C; c++) {
                activation_channel(m, a, c, x + (size_t)c * T, T,
                                   y + (size_t)c * T, scratch);
            }
        }
    }
#else
    for (int c = 0; c < C; c++)
        activation_channel(m, a, c, x + (size_t)c * T, T, y + (size_t)c * T, m->b_scratch);
#endif
    PROF_ADD(g_prof_act, _p0);
}

/* F.interpolate(mode='linear', align_corners=False), exactly as PyTorch computes it */
static void interp3(const float *x, int C, int T, float *y) {
    int T3 = 3 * T;
    float scale = (float)T / (float)T3;
    for (int c = 0; c < C; c++) {
        const float *xc = x + (size_t)c * T;
        float *yc = y + (size_t)c * T3;
        for (int j = 0; j < T3; j++) {
            float src = scale * (j + 0.5f) - 0.5f;
            if (src < 0) src = 0;
            int i0 = (int)floorf(src);
            float frac = src - i0;
            int i1 = i0 < T - 1 ? i0 + 1 : i0;
            yc[j] = xc[i0] * (1.0f - frac) + xc[i1] * frac;
        }
    }
}

/* ---------------------------------------------------------------- forward */

static void dump(const sr_model *m, const char *name, const float *data, int rows, int cols) {
    if (!m->dump_dir) return;
    char path[512];
    snprintf(path, sizeof path, "%s\\%02d_%s.bin", m->dump_dir, m->dump_idx, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(data, sizeof(float), (size_t)rows * cols, f);
    fclose(f);
    snprintf(path, sizeof path, "%s\\index.txt", m->dump_dir);
    f = fopen(path, "a");
    if (f) {
        fprintf(f, "%02d_%s.bin %d %d\n", m->dump_idx, name, rows, cols);
        fclose(f);
    }
    ((sr_model *)m)->dump_idx++;
}

static void amp_block(sr_model *m, const amp_t *a, float *x, int T3) {
    for (int i = 0; i < 3; i++) {
        activation(m, &a->act[2 * i], x, CH, T3, m->b_t1);
        conv1d(&a->c1[i], m->b_t1, CH, T3, m->b_t2, CH);
        activation(m, &a->act[2 * i + 1], m->b_t2, CH, T3, m->b_t1);
        conv1d(&a->c2[i], m->b_t1, CH, T3, m->b_t2, CH);
        for (size_t k = 0; k < (size_t)CH * T3; k++) x[k] += m->b_t2[k];
    }
}

static void forward_window(sr_model *m, const float *in, int T, float *out) {
    int T3 = 3 * T;

    /* conv_pre: [1,T] -> [32,T] */
    conv1d(&m->conv_pre, in, 1, T, m->b_x, CH);
    dump(m, "pre", m->b_x, CH, T);

    double _pi = PROF_T0();
    interp3(m->b_x, CH, T, m->b_x3);
    PROF_ADD(g_prof_interp, _pi);
    dump(m, "interp", m->b_x3, CH, T3);

    size_t total = (size_t)CH * T3;
    for (int j = 0; j < N_BLOCKS; j++) {
        double _pr = PROF_T0();
        float *dst = (j == 0) ? m->b_sum : m->b_blk;
        memcpy(dst, m->b_x3, total * sizeof(float));
        PROF_ADD(g_prof_res, _pr);
        amp_block(m, &m->amp[j], dst, T3);
        _pr = PROF_T0();
        if (j == 1) {
            for (size_t k = 0; k < total; k++) m->b_sum[k] += m->b_blk[k];
        } else if (j == N_BLOCKS - 1) {
            for (size_t k = 0; k < total; k++)
                m->b_sum[k] = (m->b_sum[k] + m->b_blk[k]) / (float)N_BLOCKS;
        }
        PROF_ADD(g_prof_res, _pr);
        if (m->dump_dir) {
            char name[16];
            snprintf(name, sizeof name, "res%d", j);
            dump(m, name, dst, CH, T3);
        }
    }

    activation(m, &m->act_post, m->b_sum, CH, T3, m->b_t1);
    dump(m, "post_act", m->b_t1, CH, T3);

    conv1d(&m->conv_post, m->b_t1, CH, T3, m->b_x3, 1);
    dump(m, "post_conv", m->b_x3, 1, T3);

    double _pt = PROF_T0();
    for (int t = 0; t < T3; t++) out[t] = tanhf(m->b_x3[t]);
    PROF_ADD(g_prof_tail, _pt);
    dump(m, "out", out, 1, T3);
}

static int ensure_buffers(sr_model *m, int window) {
    if (window <= m->cap_window) return 0;
    int T3 = 3 * window;
    float *p = realloc(m->b_x, (size_t)CH * window * sizeof(float));
    if (!p) return -1;
    m->b_x = p;
    if (!(p = realloc(m->b_x3, (size_t)CH * T3 * sizeof(float)))) return -1;
    m->b_x3 = p;
    if (!(p = realloc(m->b_t1, (size_t)CH * T3 * sizeof(float)))) return -1;
    m->b_t1 = p;
    if (!(p = realloc(m->b_t2, (size_t)CH * T3 * sizeof(float)))) return -1;
    m->b_t2 = p;
    if (!(p = realloc(m->b_sum, (size_t)CH * T3 * sizeof(float)))) return -1;
    m->b_sum = p;
    if (!(p = realloc(m->b_blk, (size_t)CH * T3 * sizeof(float)))) return -1;
    m->b_blk = p;
    m->cap_window = window;
    return 0;
}

static int ensure_scratch(sr_model *m, int window, int threads) {
    if (window <= m->cap_scratch_window && threads <= m->cap_scratch_threads) return 0;
    int w = window > m->cap_scratch_window ? window : m->cap_scratch_window;
    int t = threads > m->cap_scratch_threads ? threads : m->cap_scratch_threads;
    size_t stride = (size_t)6 * w + 32;
    stride = (stride + 7) & ~(size_t)7;
    float *p = realloc(m->b_scratch, (size_t)t * stride * sizeof(float));
    if (!p) return -1;
    m->b_scratch = p;
    m->scratch_stride = stride;
    m->cap_scratch_window = w;
    m->cap_scratch_threads = t;
    return 0;
}

void sr_forward(sr_model *m, const float *in, int n, float *out) {
    int core = m->core, ctx = m->ctx;
    if (core <= 0 || core >= n) {
        if (ensure_buffers(m, n) != 0 || ensure_scratch(m, n, current_max_threads()) != 0) {
            fprintf(stderr, "sr: out of memory\n");
            return;
        }
        forward_window(m, in, n, out);
        return;
    }

    int window_max = 2 * ctx + core;
    if (ensure_buffers(m, window_max) != 0 ||
        ensure_scratch(m, window_max, current_max_threads()) != 0) {
        fprintf(stderr, "sr: out of memory\n");
        return;
    }
    float *win = malloc((size_t)window_max * sizeof(float));
    float *tmp = malloc((size_t)3 * window_max * sizeof(float));
    if (!win || !tmp) {
        fprintf(stderr, "sr: out of memory\n");
        free(win);
        free(tmp);
        return;
    }

    for (int pos = 0; pos < n; pos += core) {
        int c = pos + core < n ? core : n - pos;
        int l = pos < ctx ? pos : ctx;
        int r = n - (pos + c) < ctx ? n - (pos + c) : ctx;
        int w = l + c + r;
        memcpy(win, in + pos - l, (size_t)w * sizeof(float));
        forward_window(m, win, w, tmp);
        memcpy(out + (size_t)3 * pos, tmp + 3 * l, (size_t)3 * c * sizeof(float));
    }
    free(win);
    free(tmp);
#ifdef SR_PROFILE
    fprintf(stderr,
            "[profile] conv %.2f s, activation %.2f s, interp %.2f s, residual %.2f s, tail %.2f s\n",
            g_prof_conv, g_prof_act, g_prof_interp, g_prof_res, g_prof_tail);
#endif
}
