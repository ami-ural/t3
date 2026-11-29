// t3_cpu_infer.c — полный декод Т-3, ПЕРЕНОСИМЫЙ C99 (Linux/macOS/Windows, x86/ARM).
// Терн-матмулы — вынесены в tern_neon.c (ARM) / tern_x86.c (x86): extern tern_mm, tern_mm_i8.
// Хранение весов fp16 (uint16), вычисления fp32 через t3_f2f/t3_f2h (t3_portable.h).
// Сборка: см. Makefile / build.bat. Форматы весов: T3CPUB01 (int8 codes) / T3CPUB03 (pack2).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/stat.h>
#include "t3_portable.h"

#if defined(_WIN32)
  #include <io.h>
  #define t3_close _close
  static uint8_t* t3_mapfile(const char* path, size_t* size) {
      int fd = _open(path, _O_RDONLY | _O_BINARY);
      if (fd < 0) return NULL;
      struct _stat64 st; _fstat64(fd, &st);
      uint8_t* b = (uint8_t*)malloc(st.st_size);
      if (!b) { _close(fd); return NULL; }
      size_t rd = 0;
      while (rd < (size_t)st.st_size) {
          int r = _read(fd, b + rd, (unsigned)min(1u << 30, (unsigned)(st.st_size - rd)));
          if (r <= 0) { free(b); _close(fd); return NULL; }
          rd += (size_t)r;
      }
      _close(fd); *size = (size_t)st.st_size; return b;
  }
#else
  #include <unistd.h>
  #include <sys/mman.h>
  #define t3_close close
  static uint8_t* t3_mapfile(const char* path, size_t* size) {
      int fd = open(path, O_RDONLY);
      if (fd < 0) return NULL;
      struct stat st; fstat(fd, &st);
      uint8_t* b = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
      t3_close(fd);
      if (b == MAP_FAILED) return NULL;
      *size = (size_t)st.st_size; return b;
  }
#endif

#define MAXTHREADS 6

typedef struct {
    int dim, heads, kv, layers, dff, vocab, maxc, hd;
    uint8_t* base;           // mmap или malloc (pack2)
    int8_t*  codes[5][64];
    uint16_t* alpha[5][64];
    int N[5];
    uint16_t* ln[2][64];
    uint16_t* embed;
    float* embed_f32;
    float* rc; float* rs;
    uint16_t* lnf;
    uint16_t* kc; uint16_t* vc;
    int pos0;
    int napps; int plan[128][2];
    uint16_t* x; uint16_t* hbuf; uint16_t* q; uint16_t* k; uint16_t* v;
    uint16_t* attn; uint16_t* g; uint16_t* u; uint16_t* act;
    float* logits;
} t3_t;
static t3_t M;

typedef struct { const int8_t* A; const uint16_t* Aal; const int8_t* B; const uint16_t* Bal; } cap_t;
static cap_t CAP[64][3];
static int cap_on = 0;
static void cap_apply(const cap_t*, const uint16_t*, int, int, uint16_t*);
int t3_capsule_load(const char*);
void t3_capsule_unload(void);

static void head_logits(const uint16_t*, float*, int);
extern int tern_mm_i8(const int8_t*, const int8_t*, const uint16_t*, const float*, uint16_t*, int, int, int, int);
extern int tern_mm(const uint16_t*, const int8_t*, const uint16_t*, uint16_t*, int, int, int, int);

int t3_init(const char* path) {
    size_t fsize = 0;
    uint8_t* b = t3_mapfile(path, &fsize);
    if (!b) return -1;
    uint8_t magic[8]; memcpy(magic, b, 8);
    int packed2 = !memcmp(magic, "T3CPUB03", 8);
    if (!packed2 && memcmp(magic, "T3CPUB01", 8)) return -3;
    uint32_t* H = (uint32_t*)(b + 8);
    M.dim = H[1]; M.heads = H[2]; M.kv = H[3]; M.layers = H[4]; M.dff = H[5]; M.vocab = H[6]; M.maxc = H[7];
    M.hd = M.dim / M.heads;
    const int D = M.dim, FF = M.dff, HD = M.hd;
    M.N[0] = (M.heads + 2 * M.kv) * HD; M.N[1] = D; M.N[2] = FF; M.N[3] = FF; M.N[4] = D;
    if (!packed2) {
        M.base = b;
    } else {
        size_t body = 40;
        for (int i = 0; i < M.layers; ++i)
            for (int m = 0; m < 5; ++m) {
                int K = (m == 4) ? FF : D;
                body += (size_t)M.N[m] * K + (size_t)M.N[m] * 2;
            }
        body += (size_t)M.layers * D * 4 + (size_t)M.vocab * D * 2
              + (size_t)M.maxc * (HD / 2) * 8 + D * 2;
        uint8_t* ram = (uint8_t*)malloc(body);
        if (!ram) return -4;
        const uint8_t* s = b + 40;
        uint8_t* p2 = ram + 40;
        memcpy(ram, b, 40);
        for (int i = 0; i < M.layers; ++i) {
            for (int m = 0; m < 5; ++m) {
                int K = (m == 4) ? FF : D;
                const uint8_t* pk = s; s += (size_t)M.N[m] * K / 4;
                int8_t* codes = (int8_t*)p2; p2 += (size_t)M.N[m] * K;
                for (int n = 0; n < M.N[m]; ++n)
                    for (int k = 0; k < K; ++k)
                        codes[(size_t)n * K + k] = (int8_t)((pk[(size_t)n * (K / 4) + k / 4] >> (2 * (k & 3))) & 3) - 1;
                memcpy(p2, s, (size_t)M.N[m] * 2); s += (size_t)M.N[m] * 2; p2 += (size_t)M.N[m] * 2;
            }
            memcpy(p2, s, D * 4); s += D * 4; p2 += D * 4;
        }
        memcpy(p2, s, body - (size_t)(p2 - ram));
#ifndef _WIN32
        munmap((void*)b, fsize);
#else
        free(b);
#endif
        b = ram;
        M.base = ram;
    }
    uint8_t* p = b + 40;
    for (int i = 0; i < M.layers; ++i) {
        for (int m = 0; m < 5; ++m) {
            int K = (m == 4) ? FF : D;
            M.codes[m][i] = (int8_t*)p; p += (size_t)M.N[m] * K;
            M.alpha[m][i] = (uint16_t*)p; p += (size_t)M.N[m] * 2;
        }
        M.ln[0][i] = (uint16_t*)p; p += D * 2;
        M.ln[1][i] = (uint16_t*)p; p += D * 2;
    }
    M.embed = (uint16_t*)p; p += (size_t)M.vocab * D * 2;
    M.rc = (float*)p; p += (size_t)M.maxc * (HD / 2) * 4;
    M.rs = (float*)p; p += (size_t)M.maxc * (HD / 2) * 4;
    M.lnf = (uint16_t*)p;
    M.napps = 0;
    for (int i = 0; i < M.layers; ++i) {
        int rep = (i >= 8 && i < 31) ? 3 : 1;
        for (int r = 0; r < rep; ++r) { M.plan[M.napps][0] = i; M.plan[M.napps][1] = r; M.napps++; }
    }
    M.kc = (uint16_t*)aligned_alloc(64, (size_t)M.napps * M.kv * M.maxc * HD * 2);
    M.vc = (uint16_t*)aligned_alloc(64, (size_t)M.napps * M.kv * M.maxc * HD * 2);
    M.x    = (uint16_t*)aligned_alloc(64, D * 2);
    M.hbuf = (uint16_t*)aligned_alloc(64, (size_t)D * 2 > (size_t)FF * 2 ? D * 2 : FF * 2);
    M.q    = (uint16_t*)aligned_alloc(64, (size_t)(M.heads + 2 * M.kv) * HD * 2);
    M.k    = (uint16_t*)aligned_alloc(64, (size_t)M.kv * HD * 2);
    M.v    = (uint16_t*)aligned_alloc(64, (size_t)M.kv * HD * 2);
    M.attn = (uint16_t*)aligned_alloc(64, (size_t)M.heads * HD * 2);
    M.g    = (uint16_t*)aligned_alloc(64, (size_t)FF * 2);
    M.u    = (uint16_t*)aligned_alloc(64, (size_t)FF * 2);
    M.act  = (uint16_t*)aligned_alloc(64, (size_t)FF * 2);
    M.logits = (float*)aligned_alloc(64, (size_t)M.vocab * 4);
    M.embed_f32 = (float*)aligned_alloc(64, (size_t)M.vocab * D * 4);
    for (size_t i = 0; i < (size_t)M.vocab * D; ++i) M.embed_f32[i] = t3_f2f(M.embed[i]);
    return 0;
}

// ---- prefill (матричный, M-строк) ----
static int P_MAX = 0;
static uint16_t *xm, *hm, *qm, *attnm, *gm, *um, *actm;
static int8_t* xqm;
static float* xscm;

static void p_ensure(int T) {
    if (T <= P_MAX) return;
    free(xm); free(hm); free(qm); free(attnm); free(gm); free(um); free(actm); free(xqm); free(xscm);
    const int D = M.dim, FF = M.dff, QN = (M.heads + 2 * M.kv) * M.hd;
    #define R64(b) (((b) + 63) & ~(size_t)63)
    xm    = (uint16_t*)aligned_alloc(64, R64((size_t)T * D * 2));
    hm    = (uint16_t*)aligned_alloc(64, R64((size_t)T * D * 2));
    qm    = (uint16_t*)aligned_alloc(64, R64((size_t)T * QN * 2));
    attnm = (uint16_t*)aligned_alloc(64, R64((size_t)T * D * 2));
    gm    = (uint16_t*)aligned_alloc(64, R64((size_t)T * FF * 2));
    um    = (uint16_t*)aligned_alloc(64, R64((size_t)T * FF * 2));
    actm  = (uint16_t*)aligned_alloc(64, R64((size_t)T * FF * 2));
    xqm   = (int8_t*)aligned_alloc(64, R64((size_t)T * FF));
    xscm  = (float*)aligned_alloc(64, R64((size_t)T * 4));
    P_MAX = T;
}

static void rmsnorm(const uint16_t* x, const uint16_t* w, int n, uint16_t* out) {
    float ss = 0.f;
    for (int i = 0; i < n; ++i) { float v = t3_f2f(x[i]); ss += v * v; }
    float s = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; ++i)
        out[i] = t3_f2h(t3_f2f(x[i]) * s * t3_f2f(w[i]));
}

static float quant_row(const uint16_t* x, int n, int8_t* out) {
    float mx = 0.f;
    for (int i = 0; i < n; ++i) { float a = fabsf(t3_f2f(x[i])); if (a > mx) mx = a; }
    float sc = mx > 0 ? 127.0f / mx : 1.0f;
    for (int i = 0; i < n; ++i) {
        int qv = (int)lrintf(t3_f2f(x[i]) * sc);
        out[i] = (int8_t)(qv > 127 ? 127 : (qv < -127 ? -127 : qv));
    }
    return sc;
}

static int use_i8_m = -1;
static void ternmm_m(const uint16_t* x, const int8_t* codes, const uint16_t* alpha,
                     int K, int N, uint16_t* y, int Mrows) {
    if (use_i8_m < 0) use_i8_m = getenv("T3_FP16MM") ? 0 : 1;
    if (!use_i8_m) { tern_mm(x, codes, alpha, y, Mrows, K, N, MAXTHREADS); return; }
    for (int m = 0; m < Mrows; ++m) xscm[m] = quant_row(x + (size_t)m * K, K, xqm + (size_t)m * K);
    tern_mm_i8(xqm, codes, alpha, xscm, y, Mrows, K, N, MAXTHREADS);
}

static void rmsnorm_m(const uint16_t* x, const uint16_t* w, int Mrows, int n, uint16_t* out) {
    for (int m = 0; m < Mrows; ++m) rmsnorm(x + (size_t)m * n, w, n, out + (size_t)m * n);
}

static void silu_mul_m(const uint16_t* g, const uint16_t* u, int Mrows, int n, uint16_t* out) {
    for (int m = 0; m < Mrows; ++m) {
        const uint16_t* gr = g + (size_t)m * n;
        const uint16_t* ur = u + (size_t)m * n;
        uint16_t* orow = out + (size_t)m * n;
        for (int i = 0; i < n; ++i) {
            float gv = t3_f2f(gr[i]);
            orow[i] = t3_f2h((gv / (1.0f + t3_expf(-gv))) * t3_f2f(ur[i]));
        }
    }
}

static void add_m(uint16_t* x, const uint16_t* h, int Mrows, int n) {
    for (int m = 0; m < Mrows; ++m) {
        uint16_t* xr = x + (size_t)m * n;
        const uint16_t* hr = h + (size_t)m * n;
        for (int i = 0; i < n; ++i) xr[i] = t3_f2h(t3_f2f(xr[i]) + t3_f2f(hr[i]));
    }
}

static int use_fp16_attn = -1;
static void attn1(int app, const uint16_t* q, int T, int pos0, uint16_t* out) {
    if (use_fp16_attn < 0) use_fp16_attn = getenv("T3_FP16ATTN") ? 1 : 0;
    int HD = M.hd, HQ = M.heads / M.kv;
    float sc = 1.0f / sqrtf((float)HD);
    for (int h = 0; h < M.heads; ++h) {
        const uint16_t* kh = M.kc + (((size_t)app * M.kv + h / HQ) * M.maxc) * HD;
        const uint16_t* vh = M.vc + (((size_t)app * M.kv + h / HQ) * M.maxc) * HD;
        static float scores[8192];
        const float* qr = NULL; (void)qr;
        if (use_fp16_attn) {
            float qsh[256];
            for (int i = 0; i < HD; ++i) qsh[i] = t3_f2f(q[(size_t)h * HD + i]) * sc;
            for (int t = 0; t < T; ++t) {
                const uint16_t* kr = kh + (size_t)(pos0 + t) * HD;
                float a0 = 0.f;
                for (int i = 0; i < HD; ++i) a0 += qsh[i] * t3_f2f(kr[i]);
                scores[t] = a0;
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const uint16_t* kr = kh + (size_t)(pos0 + t) * HD;
                float a0 = 0.f;
                for (int i = 0; i < HD; ++i) a0 += t3_f2f(q[(size_t)h * HD + i]) * t3_f2f(kr[i]);
                scores[t] = a0 * sc;
            }
        }
        float mx = scores[0];
        for (int t = 1; t < T; ++t) if (scores[t] > mx) mx = scores[t];
        float sum = 0.f;
        for (int t = 0; t < T; ++t) { scores[t] = t3_expf(scores[t] - mx); sum += scores[t]; }
        uint16_t* orow = out + (size_t)h * HD;
        static float accf[256];
        for (int i = 0; i < HD; ++i) accf[i] = 0.f;
        for (int t = 0; t < T; ++t) {
            float w = scores[t] / sum;
            const uint16_t* vr = vh + (size_t)(pos0 + t) * HD;
            for (int i = 0; i < HD; ++i) accf[i] += w * t3_f2f(vr[i]);
        }
        for (int i = 0; i < HD; ++i) orow[i] = t3_f2h(accf[i]);
    }
}

static void rope_prefill(uint16_t* xq_, int T, int base) {
    int half = M.hd / 2, H = M.heads + M.kv, QN = (M.heads + 2 * M.kv) * M.hd;
    for (int t = 0; t < T; ++t) {
        const float* cs = M.rc + (size_t)(base + t) * half;
        const float* sn = M.rs + (size_t)(base + t) * half;
        for (int h = 0; h < H; ++h) {
            uint16_t* row = xq_ + (size_t)t * QN + (size_t)h * M.hd;
            for (int i = 0; i < half; ++i) {
                float a = t3_f2f(row[i]), b = t3_f2f(row[i + half]);
                row[i] = t3_f2h(a * cs[i] - b * sn[i]);
                row[i + half] = t3_f2h(b * cs[i] + a * sn[i]);
            }
        }
    }
}

static void attn_prefill(int app, const uint16_t* q, int T, int base, uint16_t* out) {
    const int D = M.dim, QN = (M.heads + 2 * M.kv) * M.hd;
    // строка t читает ПОЛНУЮ каузальную историю 0..base+t (пред. чанки + текущий)
    for (int t = 0; t < T; ++t) attn1(app, q + (size_t)t * QN, base + t + 1, 0, out + (size_t)t * D);
}

static void t3_prefill_base(const uint32_t* ids, int T, int napps_lim, int base) {
    p_ensure(T);
    M.pos0 = base;
    const int D = M.dim, FF = M.dff, QN = (M.heads + 2 * M.kv) * M.hd;
    const int qn = M.heads * M.hd, kn = M.kv * M.hd;
    for (int t = 0; t < T; ++t) memcpy(xm + (size_t)t * D, M.embed + (size_t)ids[t] * D, D * 2);
    const int na = napps_lim > 0 ? napps_lim : M.napps;
    for (int a = 0; a < na; ++a) {
        const int L = M.plan[a][0];
        rmsnorm_m(xm, M.ln[0][L], T, D, hm);
        ternmm_m(hm, M.codes[0][L], M.alpha[0][L], D, QN, qm, T);
        rope_prefill(qm, T, base);
        uint16_t* kcache = M.kc + ((size_t)a * M.kv * M.maxc) * M.hd;
        uint16_t* vcache = M.vc + ((size_t)a * M.kv * M.maxc) * M.hd;
        for (int t = 0; t < T; ++t) {
            memcpy(kcache + (size_t)(base + t) * kn, qm + (size_t)t * QN + qn, kn * 2);
            memcpy(vcache + (size_t)(base + t) * kn, qm + (size_t)t * QN + qn + kn, kn * 2);
        }
        attn_prefill(a, qm, T, base, attnm);
        ternmm_m(attnm, M.codes[1][L], M.alpha[1][L], D, D, hm, T);
        add_m(xm, hm, T, D);
        rmsnorm_m(xm, M.ln[1][L], T, D, hm);
        ternmm_m(hm, M.codes[2][L], M.alpha[2][L], D, FF, gm, T);
        ternmm_m(hm, M.codes[3][L], M.alpha[3][L], D, FF, um, T);
        if (cap_on && L >= 15 && L < 29) {
            for (int t = 0; t < T; ++t) {
                cap_apply(&CAP[L][0], hm + (size_t)t * D, D, FF, gm + (size_t)t * FF);
                cap_apply(&CAP[L][1], hm + (size_t)t * D, D, FF, um + (size_t)t * FF);
            }
        }
        silu_mul_m(gm, um, T, FF, actm);
        ternmm_m(actm, M.codes[4][L], M.alpha[4][L], FF, D, hm, T);
        if (cap_on && L >= 15 && L < 29)
            for (int t = 0; t < T; ++t) cap_apply(&CAP[L][2], actm + (size_t)t * FF, FF, D, hm + (size_t)t * D);
        add_m(xm, hm, T, D);
    }
    rmsnorm(xm + (size_t)(T - 1) * D, M.lnf, D, M.hbuf);
    head_logits(M.hbuf, M.logits, MAXTHREADS);
    M.pos0 = base + T;
}

void t3_prefill_limited(const uint32_t* ids, int T, int napps_lim) { t3_prefill_base(ids, T, napps_lim, 0); }

#ifndef T3_PREFILL_CHUNK
#define T3_PREFILL_CHUNK 1024
#endif
void t3_prefill(const uint32_t* ids, int T) {
    int chunk = T3_PREFILL_CHUNK;
    const char* e = getenv("T3_CHUNK");
    if (e) { int c = atoi(e); if (c >= 16 && c <= M.maxc) chunk = c; }
    if (T <= chunk) { t3_prefill_base(ids, T, 0, 0); return; }
    int done = 0;
    while (done < T) {
        int tc = T - done < chunk ? T - done : chunk;
        t3_prefill_base(ids + done, tc, 0, done);
        done += tc;
    }
}

void t3_forward_limited(const uint32_t* ids, int T, int napps_lim) {
    int D = M.dim;
    M.pos0 = 0;
    for (int t = 0; t < T; ++t) {
        memcpy(M.x, M.embed + (size_t)ids[t] * D, D * 2);
        int na = (t == T - 1 && napps_lim > 0) ? napps_lim : M.napps;
        // apply_app инлайн: decode-путь токен-за-токеном через prefill на 1 токен
        t3_prefill_base(ids + t, 1, na, t);
        if (t == T - 1) break;
    }
    M.pos0 = T;
}

void t3_reset_pos(void) { M.pos0 = 0; }

void t3_forward(const uint32_t* ids, int T) {
    for (int t = 0; t < T; ++t) t3_prefill_base(ids + t, 1, 0, M.pos0);
}

static double acc_t[8]; static long acc_n = 0;
static inline double now_s(void) {
#if defined(_WIN32)
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
#endif
}
#define PROF(i, stmt) do { double t0_ = now_s(); stmt; acc_t[i] += now_s() - t0_; } while (0)

void t3_prof_dump(void) {
    const char* nm[8] = {"rmsnorm1", "qkv", "rope", "attn", "proj", "rmsnorm2", "gate", "up"};
    for (int i = 0; i < 8; ++i) fprintf(stderr, "[prof] %-9s %8.2f мс/токен\n", nm[i], 1000.0 * acc_t[i] / (acc_n > 0 ? acc_n : 1));
}
int t3_argmax(void) {
    int bi = 0; float bv = M.logits[0];
    for (int i = 1; i < M.vocab; ++i) if (M.logits[i] > bv) { bv = M.logits[i]; bi = i; }
    return bi;
}

static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
void t3_seed(uint64_t s) { rng_s = s ? s : 0x9E3779B97F4A7C15ULL; }
static inline uint64_t xs64(void) { uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x; return x * 0x2545F4914F6CDD1DULL; }
static inline float xs_uni(void) { return (float)(xs64() >> 11) * (1.0f / 9007199254740992.0f); }
int t3_sample(float temp, int top_k) {
    const int V = M.vocab; const float* lg = M.logits;
    if (temp <= 0.f || top_k == 1) return t3_argmax();
    if (top_k <= 0) {
        float mx = lg[0]; for (int i = 1; i < V; ++i) if (lg[i] > mx) mx = lg[i];
        double sum = 0; for (int i = 0; i < V; ++i) sum += t3_expf((lg[i] - mx) / temp);
        double r = (double)xs_uni() * sum, acc = 0;
        for (int i = 0; i < V; ++i) { acc += t3_expf((lg[i] - mx) / temp); if (r <= acc) return i; }
        return V - 1;
    }
    int K = top_k > 512 ? 512 : top_k;
    static int idx[512]; static float val[512];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        float v = lg[i];
        if (n < K) { int j = n++; while (j > 0 && val[j-1] < v) { val[j] = val[j-1]; idx[j] = idx[j-1]; --j; } val[j] = v; idx[j] = i; }
        else if (v > val[K-1]) { int j = K-1; while (j > 0 && val[j-1] < v) { val[j] = val[j-1]; idx[j] = idx[j-1]; --j; } val[j] = v; idx[j] = i; }
    }
    float mx = val[0];
    float sum = 0.f; for (int i = 0; i < n; ++i) { val[i] = t3_expf((val[i] - mx) / temp); sum += val[i]; }
    float r = xs_uni() * sum, acc = 0.f;
    for (int i = 0; i < n; ++i) { acc += val[i]; if (r <= acc) return idx[i]; }
    return idx[n-1];
}
const float* t3_logits(void) { return M.logits; }
void t3_dump_x(const char* path) {
    FILE* f = fopen(path, "wb"); if (!f) return;
    fwrite(M.x, 2, M.dim, f); fclose(f);
}
void t3_sync_x_from_prefill(int T) { memcpy(M.x, xm + (size_t)(T - 1) * M.dim, M.dim * 2); }
void t3_dbg_buf(int which, const char* path) {
    int D = M.dim, FF = M.dff, QN = (M.heads + 2 * M.kv) * M.hd;
    const uint16_t* src = M.x; int n = D;
    if (which == 1) { src = M.q; n = QN; }
    if (which == 2) { src = M.attn; n = D; }
    if (which == 3) { src = qm; n = QN * P_MAX; }
    if (which == 4) { src = attnm; n = D * P_MAX; }
    if (which == 5) { src = hm; n = D * P_MAX; }
    if (which == 6) { src = M.hbuf; n = D; }
    if (which == 7) { src = gm; n = FF * P_MAX; }
    if (which == 8) { src = um; n = FF * P_MAX; }
    if (which == 9) { src = actm; n = FF * P_MAX; }
    if (which == 10) { src = xm; n = D * P_MAX; }
    FILE* f = fopen(path, "wb"); if (!f) return;
    fwrite(src, 2, n, f); fclose(f);
}

typedef struct { const float* xf; float* logits; int D, V, v0, v1; } headjob_t;
static void* head_worker(void* arg) {
    headjob_t* j = (headjob_t*)arg;
    const int D = j->D;
    for (int v = j->v0; v < j->v1; ++v) {
        const float* __restrict e = M.embed_f32 + (size_t)v * D;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        int k = 0;
        for (; k + 4 <= D; k += 4) {
            s0 += e[k] * j->xf[k]; s1 += e[k+1] * j->xf[k+1];
            s2 += e[k+2] * j->xf[k+2]; s3 += e[k+3] * j->xf[k+3];
        }
        for (; k < D; ++k) s0 += e[k] * j->xf[k];
        j->logits[v] = (s0 + s1) + (s2 + s3);
    }
    return NULL;
}
static void head_logits(const uint16_t* x, float* logits, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    const int D = M.dim, V = M.vocab;
    static float xf[8192];
    for (int i = 0; i < D; ++i) xf[i] = t3_f2f(x[i]);
    t3_thread_t th[64]; headjob_t jobs[64];
    int per = (V + nthreads - 1) / nthreads, nt = 0;
    for (int t = 0; t < nthreads; ++t) {
        int v0 = t * per, v1 = v0 + per;
        if (v0 >= V) break;
        if (v1 > V) v1 = V;
        jobs[nt] = (headjob_t){xf, logits, D, V, v0, v1};
        if (t3_thread_create(&th[nt], head_worker, &jobs[nt]) == 0) nt++;
        else head_worker(&jobs[nt]);
    }
#if defined(_WIN32)
    WaitForMultipleObjects(nt, th, TRUE, INFINITE);
    for (int t = 0; t < nt; ++t) CloseHandle(th[t]);
#else
    for (int t = 0; t < nt; ++t) pthread_join(th[t], NULL);
#endif
}

static uint8_t* cap_base = NULL;
int t3_capsule_load(const char* path) {
    size_t sz = 0;
    uint8_t* b = t3_mapfile(path, &sz);
    if (!b) return -1;
    char magic[8]; memcpy(magic, b, 8);
    if (memcmp(magic, "T3CAP01", 7)) return -3;
    uint32_t* H = (uint32_t*)(b + 8);
    int rank = H[0], nl = H[1];
    uint8_t* p = b + 16;
    for (int e = 0; e < nl; ++e) {
        int z = 15 + e;
        for (int m = 0; m < 3; ++m) {
            int K = (m == 2) ? M.dff : M.dim;
            int N = (m == 2) ? M.dim : M.dff;
            CAP[z][m].A = (const int8_t*)p;          p += (size_t)rank * K;
            CAP[z][m].Aal = (const uint16_t*)p;      p += (size_t)rank * 2;
            CAP[z][m].B = (const int8_t*)p;          p += (size_t)rank * N;
            CAP[z][m].Bal = (const uint16_t*)p;      p += (size_t)N * 2;
        }
    }
    cap_base = b;
    cap_on = 1;
    return 0;
}
void t3_capsule_unload(void) { cap_on = 0; }

static int8_t xq[8192];
static void cap_apply(const cap_t* cm, const uint16_t* xin, int K, int N, uint16_t* yout) {
    const int r = 16;
    float sc = quant_row(xin, K, xq);
    float zf[64];
    for (int j = 0; j < r; ++j) {
        const int8_t* arow = cm->A + (size_t)j * K;
        int s = 0;
        for (int k = 0; k < K; ++k) s += xq[k] * arow[k];
        zf[j] = (float)s * t3_f2f(cm->Aal[j]) / sc;
    }
    for (int n = 0; n < N; ++n) {
        float s = 0.f;
        for (int j = 0; j < r; ++j) s += zf[j] * (float)cm->B[(size_t)j * N + n];
        float add = s * t3_f2f(cm->Bal[n]);
        yout[n] = t3_f2h(t3_f2f(yout[n]) + add);
    }
}
