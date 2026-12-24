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
static double g_prof_conv = 0.0, g_prof_act = 0.0;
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

typedef struct {
    const float *w;
    const float *b;
    int k;
    int dil;
    int pad;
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
    float *b_x, *b_x3, *b_t1, *b_t2, *b_sum, *b_up, *b_blk;
    int cap_window; /* samples per window at 16 kHz */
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
    for (int i = 0; i < m->n_entries; i++) free(m->names[i]);
    free(m->weights);
    free(m->b_x);
    free(m->b_x3);
    free(m->b_t1);
    free(m->b_t2);
    free(m->b_sum);
    free(m->b_up);
    free(m->b_blk);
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
/* sin(x) for 8 floats: quadrant reduction + cephes polynomials (~1e-7 max err) */
static inline __m256 sin256_ps(__m256 x) {
    const __m256 two_over_pi = _mm256_set1_ps(0.6366197723675814f);
    __m256 fn = _mm256_round_ps(_mm256_mul_ps(x, two_over_pi),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fn, _mm256_set1_ps(1.5707963705062866f), x); /* pi/2 hi */
    r = _mm256_fnmadd_ps(fn, _mm256_set1_ps(-4.37113900018624283e-8f), r);  /* pi/2 lo */
    __m256i q = _mm256_cvtps_epi32(fn);
    __m256 r2 = _mm256_mul_ps(r, r);

    __m256 sp = _mm256_set1_ps(-1.9515295891e-4f);
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.3321608736e-3f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.6666654611e-1f));
    sp = _mm256_fmadd_ps(_mm256_mul_ps(sp, r2), r, r);

    __m256 cp = _mm256_set1_ps(2.443315711809948e-5f);
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.388731625493765e-3f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.166664568298827e-2f));
    cp = _mm256_fmadd_ps(_mm256_mul_ps(cp, r2), r2, _mm256_mul_ps(r2, _mm256_set1_ps(-0.5f)));
    cp = _mm256_add_ps(cp, _mm256_set1_ps(1.0f));

    __m256i one = _mm256_set1_epi32(1);
    __m256 m_odd = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(q, one), one));
    __m256i sign_mask = _mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30);
    __m256 res = _mm256_blendv_ps(sp, cp, m_odd);
    return _mm256_xor_ps(res, _mm256_castsi256_ps(sign_mask));
}
#endif

static void conv1d(const conv_t *c, const float *x, int cin, int T, float *y, int cout) {
    double _p0 = PROF_T0();
    /* Time tiles keep the input slice for all cin rows in L2. Within a tile,
       four output channels share each loaded x vector and keep their
       accumulators in ymm registers. */
    const int TILE = 1024;
    int ntiles = (T + TILE - 1) / TILE;
    int tile;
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

static void snake(const snake_t *a, float *x, int C, int T) {
    const float eps = 1e-9f;
    int c;
#pragma omp parallel for
    for (c = 0; c < C; c++) {
        float alpha = expf(a->alpha[c]);
        float beta = expf(a->beta[c]) + eps;
        float *xc = x + (size_t)c * T;
        int t = 0;
#ifdef SR_AVX2
        __m256 va = _mm256_set1_ps(alpha);
        __m256 vb = _mm256_set1_ps(1.0f / beta);
        for (; t + 7 < T; t += 8) {
            __m256 v = _mm256_loadu_ps(xc + t);
            __m256 s = sin256_ps(_mm256_mul_ps(v, va));
            _mm256_storeu_ps(xc + t, _mm256_fmadd_ps(_mm256_mul_ps(s, s), vb, v));
        }
#endif
        for (; t < T; t++) {
            float s = sinf(xc[t] * alpha);
            xc[t] += s * s / beta;
        }
    }
}

/* UpSample1d: replicate pad 5, transposed conv (stride 2, k=12), crop 15, x2.
   Polyphase: y[2i+p] = sum_q xp[i-q] * f[2q+p], vectorized over i. */
static void upsample2(const float *f, const float *x, int C, int T, float *y) {
    int T2 = 2 * T;
    int L = T + 2 * FIR_PAD;
    float fe[6], fo[6];
    for (int q = 0; q < 6; q++) {
        fe[q] = f[2 * q];
        fo[q] = f[2 * q + 1];
    }
    int c;
#pragma omp parallel
    {
        float *xp = malloc((size_t)(L + 16) * sizeof(float));
#pragma omp for
        for (c = 0; c < C; c++) {
            const float *xc = x + (size_t)c * T;
            float *yc = y + (size_t)c * T2;
            for (int i = 0; i < L; i++) {
                int si = i - FIR_PAD;
                si = si < 0 ? 0 : (si >= T ? T - 1 : si);
                xp[i] = xc[si];
            }
            memset(yc, 0, (size_t)T2 * sizeof(float));

            int i = 0;
#ifdef SR_AVX2
            /* y[2i] = sum_q xp[i+7-q]*f[2q+1], y[2i+1] = sum_q xp[i+8-q]*f[2q] */
            for (; i + 7 <= T - 1; i += 8) {
                __m256 e = _mm256_setzero_ps(), o = _mm256_setzero_ps();
                for (int q = 0; q < 6; q++) {
                    e = _mm256_fmadd_ps(_mm256_loadu_ps(xp + i + 7 - q), _mm256_set1_ps(fo[q]), e);
                    o = _mm256_fmadd_ps(_mm256_loadu_ps(xp + i + 8 - q), _mm256_set1_ps(fe[q]), o);
                }
                e = _mm256_mul_ps(e, _mm256_set1_ps(2.0f));
                o = _mm256_mul_ps(o, _mm256_set1_ps(2.0f));
                __m256 lo = _mm256_unpacklo_ps(e, o);
                __m256 hi = _mm256_unpackhi_ps(e, o);
                _mm256_storeu_ps(yc + 2 * i, _mm256_permute2f128_ps(lo, hi, 0x20));
                _mm256_storeu_ps(yc + 2 * i + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
            }
#endif
            for (; i < T; i++) { /* scalar remainder */
                float e = 0.0f, o = 0.0f;
                for (int q = 0; q < 6; q++) {
                    e += xp[i + 7 - q] * fo[q];
                    o += xp[i + 8 - q] * fe[q];
                }
                yc[2 * i] += 2.0f * e;
                yc[2 * i + 1] += 2.0f * o;
            }
        }
        free(xp);
    }
}

/* LowPassFilter1d: replicate pad (5, 6), valid conv stride 2, k=12.
   Polyphase: y[t] = sum_q xe[t+q]*f[2q] + xo[t+q]*f[2q+1], vectorized over t. */
static void downsample2(const float *f, const float *x, int C, int T2, float *y) {
    int T = T2 / 2;
    int c;
    float fe[6], fo[6];
    for (int q = 0; q < 6; q++) {
        fe[q] = f[2 * q];
        fo[q] = f[2 * q + 1];
    }
#pragma omp parallel
    {
        float *xe = malloc((size_t)(T + 8) * sizeof(float));
        float *xo = malloc((size_t)(T + 8) * sizeof(float));
#pragma omp for
        for (c = 0; c < C; c++) {
            const float *xc = x + (size_t)c * T2;
            float *yc = y + (size_t)c * T;
            for (int i = 0; i < T + 6; i++) {
                int j = 2 * i - FIR_PAD;
                j = j < 0 ? 0 : (j >= T2 ? T2 - 1 : j);
                xe[i] = xc[j];
            }
            for (int i = 0; i < T + 5; i++) {
                int j = 2 * i - FIR_PAD + 1;
                j = j < 0 ? 0 : (j >= T2 ? T2 - 1 : j);
                xo[i] = xc[j];
            }
            int t = 0;
#ifdef SR_AVX2
            for (; t + 7 < T; t += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int q = 0; q < 6; q++) {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(xe + t + q), _mm256_set1_ps(fe[q]), acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(xo + t + q), _mm256_set1_ps(fo[q]), acc);
                }
                _mm256_storeu_ps(yc + t, acc);
            }
#endif
            for (; t < T; t++) {
                float acc = 0.0f;
                for (int q = 0; q < 6; q++) acc += xe[t + q] * fe[q] + xo[t + q] * fo[q];
                yc[t] = acc;
            }
        }
        free(xe);
        free(xo);
    }
}

/* Activation1d = upsample2 -> SnakeBeta -> downsample2 */
static void activation(const sr_model *m, const snake_t *a, const float *x, int C, int T,
                       float *y, float *tmp) {
    double _p0 = PROF_T0();
    upsample2(m->up_filter, x, C, T, tmp);
    snake(a, tmp, C, 2 * T);
    downsample2(m->down_filter, tmp, C, 2 * T, y);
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

static void amp_block(const sr_model *m, const amp_t *a, float *x, int T3) {
    for (int i = 0; i < 3; i++) {
        activation(m, &a->act[2 * i], x, CH, T3, m->b_t1, m->b_up);
        conv1d(&a->c1[i], m->b_t1, CH, T3, m->b_t2, CH);
        activation(m, &a->act[2 * i + 1], m->b_t2, CH, T3, m->b_t1, m->b_up);
        conv1d(&a->c2[i], m->b_t1, CH, T3, m->b_t2, CH);
        for (size_t k = 0; k < (size_t)CH * T3; k++) x[k] += m->b_t2[k];
    }
}

static void forward_window(sr_model *m, const float *in, int T, float *out) {
    int T3 = 3 * T;

    /* conv_pre: [1,T] -> [32,T] */
    conv1d(&m->conv_pre, in, 1, T, m->b_x, CH);
    dump(m, "pre", m->b_x, CH, T);

    interp3(m->b_x, CH, T, m->b_x3);
    dump(m, "interp", m->b_x3, CH, T3);

    memset(m->b_sum, 0, (size_t)CH * T3 * sizeof(float));
    for (int j = 0; j < N_BLOCKS; j++) {
        memcpy(m->b_blk, m->b_x3, (size_t)CH * T3 * sizeof(float));
        amp_block(m, &m->amp[j], m->b_blk, T3);
        for (size_t k = 0; k < (size_t)CH * T3; k++) m->b_sum[k] += m->b_blk[k];
        char name[16];
        snprintf(name, sizeof name, "res%d", j);
        dump(m, name, m->b_blk, CH, T3);
    }
    for (size_t k = 0; k < (size_t)CH * T3; k++) m->b_sum[k] /= N_BLOCKS;

    activation(m, &m->act_post, m->b_sum, CH, T3, m->b_t1, m->b_up);
    dump(m, "post_act", m->b_t1, CH, T3);

    conv1d(&m->conv_post, m->b_t1, CH, T3, m->b_x3, 1);
    dump(m, "post_conv", m->b_x3, 1, T3);

    for (int t = 0; t < T3; t++) out[t] = tanhf(m->b_x3[t]);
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
    if (!(p = realloc(m->b_up, (size_t)CH * 2 * T3 * sizeof(float)))) return -1;
    m->b_up = p;
    if (!(p = realloc(m->b_blk, (size_t)CH * T3 * sizeof(float)))) return -1;
    m->b_blk = p;
    m->cap_window = window;
    return 0;
}

void sr_forward(sr_model *m, const float *in, int n, float *out) {
    int core = m->core, ctx = m->ctx;
    if (core <= 0 || core >= n) {
        if (ensure_buffers(m, n) != 0) {
            fprintf(stderr, "sr: out of memory\n");
            return;
        }
        forward_window(m, in, n, out);
        return;
    }

    int window_max = 2 * ctx + core;
    if (ensure_buffers(m, window_max) != 0) {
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
    fprintf(stderr, "[profile] conv %.2f s, activation %.2f s\n", g_prof_conv, g_prof_act);
#endif
}
