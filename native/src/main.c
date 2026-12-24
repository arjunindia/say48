/* SpeechSR-48k C port: WAV in (16 kHz) -> WAV out (48 kHz). */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sr.h"

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi")
static double now_s(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

typedef struct {
    unsigned long cb, PageFaultCount;
    size_t PeakWorkingSetSize, WorkingSetSize;
    size_t QuotaPeakPagedPoolUsage, QuotaPagedPoolUsage;
    size_t QuotaPeakNonPagedPoolUsage, QuotaNonPagedPoolUsage;
    size_t PagefileUsage, PeakPagefileUsage;
} PMC;

static double peak_rss_mb(void) {
    PMC pmc = {0};
    pmc.cb = sizeof pmc;
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), (void *)&pmc, sizeof pmc)) return -1;
    return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
}
#else
#include <time.h>
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}
#endif

static uint32_t rd32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static uint16_t rd16(const unsigned char *p) {
    return (uint16_t)(p[0] | p[1] << 8);
}

/* Reads PCM16/24/32 or float32, mixes to mono float32 [-1, 1]. */
static int read_wav(const char *path, float **out, int *n_out, int *sr_out) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "sr_native: cannot open %s\n", path);
        return -1;
    }
    unsigned char hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) {
        fprintf(stderr, "sr_native: %s is not a WAV file\n", path);
        fclose(f);
        return -1;
    }

    int channels = 0, sr = 0, bits = 0, fmt = 0;
    unsigned char *data = NULL;
    size_t data_len = 0;

    for (;;) {
        unsigned char ch[8];
        if (fread(ch, 1, 8, f) != 8) break;
        uint32_t size = rd32(ch + 4);
        if (!memcmp(ch, "fmt ", 4)) {
            unsigned char *fmtbuf = malloc(size);
            if (fread(fmtbuf, 1, size, f) != size) { free(fmtbuf); break; }
            fmt = rd16(fmtbuf);
            channels = rd16(fmtbuf + 2);
            sr = (int)rd32(fmtbuf + 4);
            bits = rd16(fmtbuf + 14);
            if (fmt == 0xFFFE && size >= 26) fmt = rd16(fmtbuf + 24); /* extensible: subformat */
            free(fmtbuf);
        } else if (!memcmp(ch, "data", 4)) {
            data = malloc(size);
            if (!data) break;
            data_len = fread(data, 1, size, f);
        } else {
            fseek(f, (long)size + (size & 1), SEEK_CUR);
        }
    }
    fclose(f);

    if (!data || !channels || !sr) {
        fprintf(stderr, "sr_native: bad WAV %s\n", path);
        free(data);
        return -1;
    }

    int bps = bits / 8;
    size_t frames = data_len / (size_t)(bps * channels);
    float *mono = malloc(frames * sizeof(float));
    for (size_t i = 0; i < frames; i++) {
        float acc = 0.0f;
        for (int c = 0; c < channels; c++) {
            const unsigned char *p = data + (i * channels + c) * bps;
            if (fmt == 3 && bits == 32) {
                float v;
                memcpy(&v, p, 4);
                acc += v;
            } else if (bits == 16) {
                acc += (int16_t)rd16(p) / 32768.0f;
            } else if (bits == 24) {
                int32_t v = (int32_t)((uint32_t)p[0] << 8 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 24) >> 8;
                acc += (float)v / 8388608.0f;
            } else if (bits == 32) {
                acc += (float)(int32_t)rd32(p) / 2147483648.0f;
            }
        }
        mono[i] = acc / channels;
    }
    free(data);

    *out = mono;
    *n_out = (int)frames;
    *sr_out = sr;
    return 0;
}

static int write_wav16(const char *path, const float *x, int n, int sr) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t data_bytes = (uint32_t)n * 2;
    unsigned char hdr[44];
    memcpy(hdr, "RIFF", 4);
    *(uint32_t *)(hdr + 4) = 36 + data_bytes;
    memcpy(hdr + 8, "WAVEfmt ", 8);
    *(uint32_t *)(hdr + 16) = 16;
    *(uint16_t *)(hdr + 20) = 1;
    *(uint16_t *)(hdr + 22) = 1;
    *(uint32_t *)(hdr + 24) = (uint32_t)sr;
    *(uint32_t *)(hdr + 28) = (uint32_t)sr * 2;
    *(uint16_t *)(hdr + 32) = 2;
    *(uint16_t *)(hdr + 34) = 16;
    memcpy(hdr + 36, "data", 4);
    *(uint32_t *)(hdr + 40) = data_bytes;
    fwrite(hdr, 1, 44, f);
    for (int i = 0; i < n; i++) {
        float v = x[i];
        v = v > 0.999969f ? 0.999969f : (v < -1.0f ? -1.0f : v);
        int16_t s = (int16_t)lrintf(v * 32767.0f);
        fwrite(&s, 2, 1, f);
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    const char *in_path = NULL, *out_path = NULL, *dump = NULL;
    const char *wbin = "weights\\speechsr_f32.bin";
    const char *wtxt = NULL;
    int core = 4096, ctx = 512;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) wbin = argv[++i];
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) wtxt = argv[++i];
        else if (!strcmp(argv[i], "--core") && i + 1 < argc) core = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else {
            fprintf(stderr,
                    "usage: %s -i in.wav -o out.wav [-w weights.bin] [-m weights.txt] "
                    "[--core N] [--ctx N] [--dump DIR]\n", argv[0]);
            return 2;
        }
    }
    if (!in_path || !out_path) {
        fprintf(stderr, "sr_native: -i and -o are required\n");
        return 2;
    }

    char txt_buf[512];
    if (!wtxt) {
        snprintf(txt_buf, sizeof txt_buf, "%s", wbin);
        char *dot = strrchr(txt_buf, '.');
        if (dot) strcpy(dot, ".txt");
        wtxt = txt_buf;
    }

    float *in = NULL;
    int n = 0, sr = 0;
    if (read_wav(in_path, &in, &n, &sr) != 0) return 1;
    if (sr != 16000) {
        fprintf(stderr, "sr_native: input must be 16 kHz, got %d Hz (resample first)\n", sr);
        free(in);
        return 1;
    }

    sr_model *m = sr_load(wbin, wtxt);
    if (!m) {
        free(in);
        return 1;
    }
    sr_set_window(m, core, ctx);
    if (dump) sr_set_dump(m, dump);

    float *out = malloc((size_t)3 * n * sizeof(float));
    double t0 = now_s();
    sr_forward(m, in, n, out);
    double secs = now_s() - t0;

    if (write_wav16(out_path, out, 3 * n, 48000) != 0) {
        fprintf(stderr, "sr_native: cannot write %s\n", out_path);
    } else {
        double audio = (double)3 * n / 48000.0;
        fprintf(stderr,
                "sr_native: %.2f s audio in %.3f s wall (RTF %.3f, %.1fx realtime), peak RSS %.1f MB -> %s\n",
                audio, secs, secs / audio, audio / secs, peak_rss_mb(), out_path);
    }

    sr_free(m);
    free(in);
    free(out);
    return 0;
}
