/* SpeechSR-48k generator (HierSpeech++) in C. 16 kHz mono in, 48 kHz out. */
#ifndef SR_H
#define SR_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sr_model sr_model;

/* weights_bin: flat float32 file; weights_txt: "name offset dim0 [dim1 [dim2]]" lines.
   Returns NULL on failure (message on stderr). */
sr_model *sr_load(const char *weights_bin, const char *weights_txt);
void sr_free(sr_model *m);

/* Windowed processing: core samples per window, ctx samples of context on each
   side (0 = single window over the whole input). */
void sr_set_window(sr_model *m, int core, int ctx);

/* OpenMP thread count (<=0 leaves the runtime default). No-op without OpenMP. */
void sr_set_threads(int n);

/* Dump intermediate tensors of the first window to dir (for parity tests). */
void sr_set_dump(sr_model *m, const char *dir);

/* in: n samples at 16 kHz mono; out: 3*n samples at 48 kHz. */
void sr_forward(sr_model *m, const float *in, int n, float *out);

#ifdef __cplusplus
}
#endif
#endif
