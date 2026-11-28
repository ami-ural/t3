// t3_cpu_infer.c — полный декод Т-3 на CPU: шаг одним C-вызовом, без Python-контура.
// Загружает t3_cpu.bin (export_cpu.py). Тернарные матмулы — SDOT (vdotq_s32), head — NEON fp16.
// Сборка: clang -O3 -arch arm64 -shared -fPIC t3_cpu_infer.c -o libt3cpu.dylib -lpthread
#include <arm_neon.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <stdio.h>
#include <stdio.h>

#define MAXTHREADS 6

typedef struct {
    int dim, heads, kv, layers, dff, vocab, maxc, hd;
    uint8_t* base;           // mmap
    // раскладка (вычисляется в init): per layer: qkv/proj/gate/up/down codes+alpha, ln1, ln2; embed; rope cos/sin; lnf
    int8_t*  codes[5][64];   // [mat][layer] -> [N,K] int8
    uint16_t* alpha[5][64];  // [mat][layer] -> [N] fp16
    int N[5];                // выходные размеры матриц
    uint16_t* ln[2][64];     // ln1/ln2 [layer] -> [dim]
    uint16_t* embed;         // [vocab, dim]
    float* rc; float* rs;    // rope [maxc, hd/2]
    uint16_t* lnf;
    // kv-кэш: [app 84][kv][maxc][hd] fp16 x K,V
    uint16_t* kc; uint16_t* vc;
    int pos0;                  // смещение позиции (prefill ставит в T; decode продолжает)
    int napps; int plan[128][2];  // (layer, pass)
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

static int tern_i8_1row(const uint16_t* xrow, const int8_t* codes, const uint16_t* alpha,
                        int K, int N, uint16_t* y, int nthreads);
static void head_logits(const uint16_t* x, float* logits, int nthreads);

int t3_init(const char* path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st; fstat(fd, &st);
    uint8_t* b = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (b == MAP_FAILED) return -2;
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
        // T3CPUB03: 2 бит/вес -> распаковка в RAM в layout T3CPUB01
        size_t body = 40;  // заголовок
        for (int i = 0; i < M.layers; ++i)
            for (int m = 0; m < 5; ++m) {
                int K = (m == 4) ? FF : D;
                body += (size_t)M.N[m] * K + (size_t)M.N[m] * 2;
            }
        body += (size_t)M.layers * D * 4 + (size_t)M.vocab * D * 2
              + (size_t)M.maxc * (HD / 2) * 8 + D * 2;
        uint8_t* ram = malloc(body);
        if (!ram) return -4;
        const uint8_t* s = b + 40;
        uint8_t* p2 = ram + 40;   // заголовок сохраняем — общий парсер ждёт layout T3CPUB01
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
            memcpy(p2, s, D * 4); s += D * 4; p2 += D * 4;   // ln1+ln2
        }
        memcpy(p2, s, body - (size_t)(p2 - ram));            // embed + rope + lnf
        munmap((void*)b, st.st_size);
        close(fd);
        b = ram;
        M.base = ram;
    }
    uint8_t* p = b + 8 + 8 * 4;   // 8s magic + u32 version + 7 x u32
    for (int i = 0; i < M.layers; ++i) {
        for (int m = 0; m < 5; ++m) {
            size_t cn = (size_t)M.N[m] * D * (m == 4 ? FF / D : 1); // down: [D, FF] codes [N=D,K=FF]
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
    // план применений (луп 8..30 x3)
    M.napps = 0;
    for (int i = 0; i < M.layers; ++i) {
        int rep = (i >= 8 && i < 31) ? 3 : 1;
        for (int r = 0; r < rep; ++r) { M.plan[M.napps][0] = i; M.plan[M.napps][1] = r; M.napps++; }
    }
    // кэш + буферы
    M.kc = aligned_alloc(64, (size_t)M.napps * M.kv * M.maxc * HD * 2);
    M.vc = aligned_alloc(64, (size_t)M.napps * M.kv * M.maxc * HD * 2);
    M.x    = aligned_alloc(64, D * 2);
    M.hbuf = aligned_alloc(64, FF * 2);
    M.q    = aligned_alloc(64, (M.heads + 2 * M.kv) * HD * 2);
    M.k    = aligned_alloc(64, M.kv * HD * 2);
    M.v    = aligned_alloc(64, M.kv * HD * 2);
    M.attn = aligned_alloc(64, M.heads * HD * 2);
    M.g    = aligned_alloc(64, FF * 2);
    M.u    = aligned_alloc(64, FF * 2);
    M.act  = aligned_alloc(64, FF * 2);
    M.logits = aligned_alloc(64, M.vocab * 4);
    return 0;
}

// ---- M-параллельный prefill: все T позиций одним проходом слоя ----
static int P_MAX = 0;                 // сколько строк выделено
static uint16_t *xm, *hm, *qm, *attnm, *gm, *um, *actm;   // [T, ...] fp16
static int8_t* xqm;                   // [T, FF] int8 квант
static float* xscm;                   // [T] масштабы строк

// прямые объявления (определения ниже)
static void rmsnorm(const uint16_t*, const uint16_t*, int, uint16_t*);
static float quant_row(const uint16_t*, int, int8_t*);
static void attn1(int, const uint16_t*, int, int, uint16_t*);
static void rope(uint16_t*, int, int, int);
// rope для prefill: буфер [T][QN], QN=(heads+2kv)*hd; ротируем первые (heads+kv) голов (q и k), v пропускаем
static void rope_prefill(uint16_t* xq_, int T, int base) {
    int half = M.hd / 2, H = M.heads + M.kv, QN = (M.heads + 2 * M.kv) * M.hd;
    for (int t = 0; t < T; ++t) {
        const float* cs = M.rc + (size_t)(base + t) * half; const float* sn = M.rs + (size_t)(base + t) * half;
        for (int h = 0; h < H; ++h) {
            __fp16* row = (__fp16*)xq_ + (size_t)t * QN + (size_t)h * M.hd;
            for (int i = 0; i < half; ++i) {
                float a = row[i], b = row[i + half];
                row[i] = (__fp16)(a * cs[i] - b * sn[i]);
                row[i + half] = (__fp16)(b * cs[i] + a * sn[i]);
            }
        }
    }
}

// M-параллельный матмул с выбором пути: int8 (быстрый) или fp16 (точный, для паритета с MLX)
extern int tern_mm(const uint16_t*, const int8_t*, const uint16_t*, uint16_t*, int, int, int, int);
extern int tern_mm_i8(const int8_t*, const int8_t*, const uint16_t*, const float*, uint16_t*, int, int, int, int);
static float quant_row(const uint16_t*, int, int8_t*);
static int use_i8_m = -1;
static void ternmm_m(const uint16_t* x, const int8_t* codes, const uint16_t* alpha,
                     int K, int N, uint16_t* y, int M) {
    if (use_i8_m < 0) use_i8_m = getenv("T3_FP16MM") ? 0 : 1;
    if (!use_i8_m) { tern_mm(x, codes, alpha, y, M, K, N, MAXTHREADS); return; }
    for (int m = 0; m < M; ++m) {
        float sc = quant_row(x + (size_t)m * K, K, xqm + (size_t)m * K);
        xscm[m] = sc;
    }
    tern_mm_i8(xqm, codes, alpha, xscm, y, M, K, N, MAXTHREADS);
}

// прямые объявления (определения ниже)
static void rmsnorm(const uint16_t*, const uint16_t*, int, uint16_t*);
static float quant_row(const uint16_t*, int, int8_t*);
static void attn1(int, const uint16_t*, int, int, uint16_t*);
static void rope(uint16_t*, int, int, int);
static void apply_app(int, int);
extern int tern_mm_i8(const int8_t*, const int8_t*, const uint16_t*, const float*, uint16_t*, int, int, int, int);
extern int tern_mm(const uint16_t*, const int8_t*, const uint16_t*, uint16_t*, int, int, int, int);

static void p_ensure(int T) {
    if (T <= P_MAX) return;
    free(xm); free(hm); free(qm); free(attnm); free(gm); free(um); free(actm); free(xqm); free(xscm);
    const int D = M.dim, FF = M.dff, QN = (M.heads + 2 * M.kv) * M.hd;
    #define R64(b) (((b) + 63) & ~63ULL)   // aligned_alloc требует размер кратным выравниванию
    xm    = aligned_alloc(64, R64((size_t)T * D * 2));
    hm    = aligned_alloc(64, R64((size_t)T * D * 2));
    qm    = aligned_alloc(64, R64((size_t)T * QN * 2));
    attnm = aligned_alloc(64, R64((size_t)T * D * 2));
    gm    = aligned_alloc(64, R64((size_t)T * FF * 2));
    um    = aligned_alloc(64, R64((size_t)T * FF * 2));
    actm  = aligned_alloc(64, R64((size_t)T * FF * 2));
    xqm   = aligned_alloc(64, R64((size_t)T * FF));
    xscm  = aligned_alloc(64, R64((size_t)T * 4));
    P_MAX = T;
}

// построчный rmsnorm для [M, n]
static void rmsnorm_m(const uint16_t* x, const uint16_t* w, int M, int n, uint16_t* out) {
    for (int m = 0; m < M; ++m) rmsnorm(x + (size_t)m * n, w, n, out + (size_t)m * n);
}

// построчный квант для [M, n]
static void quant_mat(const uint16_t* x, int M, int n, int8_t* q, float* sc) {
    for (int m = 0; m < M; ++m) sc[m] = quant_row(x + (size_t)m * n, n, q + (size_t)m * n);
}

// поэлементный SiLU(g)*u для [M, n] — скалярно, как в apply_app (vexpq в NEON нет)
static void silu_mul_m(const uint16_t* g, const uint16_t* u, int M, int n, uint16_t* out) {
    for (int m = 0; m < M; ++m) {
        const __fp16* gr = (const __fp16*)g + (size_t)m * n;
        const __fp16* ur = (const __fp16*)u + (size_t)m * n;
        __fp16* orow = (__fp16*)out + (size_t)m * n;
        for (int i = 0; i < n; ++i) {
            float gv = (float)gr[i];
            orow[i] = (__fp16)((gv / (1.0f + expf(-gv))) * (float)ur[i]);
        }
    }
}

// residual add: x[m,i] += h[m,i]
static void add_m(uint16_t* x, const uint16_t* h, int M, int n) {
    for (int m = 0; m < M; ++m) {
        __fp16* xr = (__fp16*)x + (size_t)m * n;
        const __fp16* hr = (const __fp16*)h + (size_t)m * n;
        int n8 = n / 8;
        for (int i = 0; i < n8; ++i) vst1q_f16(xr + i * 8, vaddq_f16(vld1q_f16(xr + i * 8), vld1q_f16(hr + i * 8)));
        for (int i = n8 * 8; i < n; ++i) xr[i] = (__fp16)((float)xr[i] + (float)hr[i]);
    }
}

// каузальный attention для T запросов: строка t против кэша (base..base+t)
static void attn_prefill(int app, const uint16_t* q, int T, int base, uint16_t* out) {
    const int D = M.dim, QN = (M.heads + 2 * M.kv) * M.hd;
    for (int t = 0; t < T; ++t) attn1(app, q + (size_t)t * QN, t + 1, base, out + (size_t)t * D);
}

// prefill: ids [T] -> кэш 0..T-1 заполнен, логиты последней позиции в M.logits
// napps_lim > 0 — отладка: остановиться после стольких применений (0 = все)
// base — начальная позиция в кэше (для чанков длинного контекста)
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

#define T3_PREFILL_CHUNK 1024
void t3_prefill(const uint32_t* ids, int T) {
    if (T <= T3_PREFILL_CHUNK) { t3_prefill_base(ids, T, 0, 0); return; }
    int done = 0;
    while (done < T) {
        int tc = T - done < T3_PREFILL_CHUNK ? T - done : T3_PREFILL_CHUNK;
        t3_prefill_base(ids + done, tc, 0, done);
        done += tc;
    }
}

// отладка: decode, но для ПОСЛЕДНЕГО токена остановиться после napps_lim применений
// (предполагается, что ids имеет длину T: сначала идут T-1 полных токенов, последний — частичный)
void t3_forward_limited(const uint32_t* ids, int T, int napps_lim) {
    int D = M.dim;
    M.pos0 = 0;
    for (int t = 0; t < T; ++t) {
        memcpy(M.x, M.embed + (size_t)ids[t] * D, D * 2);
        int na = (t == T - 1 && napps_lim > 0) ? napps_lim : M.napps;
        for (int a = 0; a < na; ++a) apply_app(a, t);   // позиция = t (pos0=0 всегда, инкремент только в конце)
        if (t < T - 1) continue;
        rmsnorm(M.x, M.lnf, D, M.hbuf);
        head_logits(M.hbuf, M.logits, MAXTHREADS);
    }
    M.pos0 = T;
}

void t3_reset_pos(void) { M.pos0 = 0; }

// rmsnorm: fp16 in/out, fp32 accum
static void rmsnorm(const uint16_t* x, const uint16_t* w, int n, uint16_t* out) {
    float ss = 0.f;
    for (int i = 0; i < n; ++i) { float v = (float)*(const __fp16*)(x + i); ss += v * v; }
    float s = 1.0f / sqrtf(ss / n + 1e-5f);
    ((__fp16*)out)[0] = (__fp16)((float)*(const __fp16*)(x + 0) * s * (float)*(const __fp16*)(w + 0));
    for (int i = 1; i < n; ++i)
        ((__fp16*)out)[i] = (__fp16)((float)*(const __fp16*)(x + i) * s * (float)*(const __fp16*)(w + i));
}

// квант строки активаций в int8
static float quant_row(const uint16_t* x, int n, int8_t* out) {
    float mx = 0.f;
    for (int i = 0; i < n; ++i) { float a = fabsf((float)*(const __fp16*)(x + i)); if (a > mx) mx = a; }
    float sc = mx > 0 ? 127.0f / mx : 1.0f;
    for (int i = 0; i < n; ++i) {
        int qv = (int)lrintf((float)*(const __fp16*)(x + i) * sc);
        out[i] = (int8_t)(qv > 127 ? 127 : (qv < -127 ? -127 : qv));
    }
    return sc;
}

// одиночный терн-матмул M=1 (однопоточная обвязка поверх векторного ядра)
extern int tern_mm_i8(const int8_t*, const int8_t*, const uint16_t*, const float*, uint16_t*, int, int, int, int);
extern int tern_mm(const uint16_t*, const int8_t*, const uint16_t*, uint16_t*, int, int, int, int);
static int8_t xq[8192]; static float xsc[1];
static int use_i8 = -1;
static void ternmm1(const uint16_t* x, const int8_t* codes, const uint16_t* alpha, int K, int N, uint16_t* y) {
    if (use_i8 < 0) use_i8 = getenv("T3_FP16MM") ? 0 : 1;
    if (!use_i8) { tern_mm(x, codes, alpha, y, 1, K, N, MAXTHREADS); return; }
    xsc[0] = quant_row(x, K, xq);
    tern_mm_i8(xq, codes, alpha, xsc, y, 1, K, N, MAXTHREADS);
}

// rope для [T][H][HD]; позиции = pos0 + t (декод передаёт текущий pos, prefill — 0)
// ВНИМАНИЕ: stride строки = H*hd. Для qkv-буфера декода H=(heads+2kv) и q+k ротируются в начале,
// v в хвосте НЕ трогается. Для prefill см. rope_prefill (там H=heads+kv поверх stride QN).
static void rope(uint16_t* xq_, int T, int H, int pos0) {
    int half = M.hd / 2;
    for (int t = 0; t < T; ++t) {
        const float* cs = M.rc + (size_t)(pos0 + t) * half; const float* sn = M.rs + (size_t)(pos0 + t) * half;
        for (int h = 0; h < H; ++h) {
            __fp16* row = (__fp16*)xq_ + ((size_t)t * H + h) * M.hd;
            for (int i = 0; i < half; ++i) {
                float a = row[i], b = row[i + half];
                row[i] = (__fp16)(a * cs[i] - b * sn[i]);
                row[i + half] = (__fp16)(b * cs[i] + a * sn[i]);
            }
        }
    }
}

// attention для одного токена: q [heads][HD] fp16; k/v из кэша приложения app, длина T
static int use_fp16_attn = -1;
static void attn1(int app, const uint16_t* q, int T, int pos0, uint16_t* out) {
    if (use_fp16_attn < 0) use_fp16_attn = getenv("T3_FP16ATTN") ? 1 : 0;
    int HD = M.hd, HQ = M.heads / M.kv;
    float sc = 1.0f / sqrtf((float)HD);
    for (int h = 0; h < M.heads; ++h) {
        const uint16_t* kh = M.kc + (((size_t)app * M.kv + h / HQ) * M.maxc) * HD;
        const uint16_t* vh = M.vc + (((size_t)app * M.kv + h / HQ) * M.maxc) * HD;
        float scores[8192];
        const int HD8 = HD / 8;
        const __fp16* qr = (const __fp16*)q + (size_t)h * HD;
        if (use_fp16_attn) {
            // MLX-семантика: q предмасштаб в fp16; произведения fp16 (округление), сумма fp32; выход GEMM — fp16
            __fp16 qsh[256];
            for (int i = 0; i < HD; ++i) qsh[i] = (__fp16)((float)qr[i] * sc);
            for (int t = 0; t < T; ++t) {
                const __fp16* kr = (const __fp16*)kh + (size_t)(pos0 + t) * HD;
                float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
                for (int k = 0; k < HD8; ++k) {
                    float16x8_t p = vmulq_f16(vld1q_f16(qsh + k * 8), vld1q_f16(kr + k * 8));
                    a0 = vaddq_f32(a0, vcvt_f32_f16(vget_low_f16(p)));
                    a1 = vaddq_f32(a1, vcvt_f32_f16(vget_high_f16(p)));
                }
                scores[t] = (float)(__fp16)(vaddvq_f32(a0) + vaddvq_f32(a1));
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const __fp16* kr = (const __fp16*)kh + (size_t)(pos0 + t) * HD;
                float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
                for (int k = 0; k < HD8; ++k) {
                    float16x8_t qv = vld1q_f16(qr + k * 8);
                    float16x8_t kv = vld1q_f16(kr + k * 8);
                    a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(qv)), vcvt_f32_f16(vget_low_f16(kv)));
                    a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(qv)), vcvt_f32_f16(vget_high_f16(kv)));
                }
                scores[t] = (vaddvq_f32(a0) + vaddvq_f32(a1)) * sc;
            }
        }
        float mx = scores[0];
        for (int t = 1; t < T; ++t) if (scores[t] > mx) mx = scores[t];
        float sum = 0.f;
        for (int t = 0; t < T; ++t) { scores[t] = expf(scores[t] - mx); sum += scores[t]; }
        __fp16* orow = (__fp16*)out + (size_t)h * HD;
        if (use_fp16_attn) {
            // взвешивание V: веса fp16, произведения fp16, накопление fp32 в регистрах, одно округление
            static __fp16 whs[8192];
            for (int t = 0; t < T; ++t) whs[t] = (__fp16)(scores[t] / sum);
            for (int k = 0; k < HD8; ++k) {
                float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);
                for (int t = 0; t < T; ++t) {
                    float16x8_t wv = vdupq_n_f16(whs[t]);
                    float16x8_t vv = vld1q_f16((const __fp16*)vh + (size_t)(pos0 + t) * HD + k * 8);
                    float16x8_t p = vmulq_f16(wv, vv);
                    lo = vaddq_f32(lo, vcvt_f32_f16(vget_low_f16(p)));
                    hi = vaddq_f32(hi, vcvt_f32_f16(vget_high_f16(p)));
                }
                vst1q_f16(orow + k * 8, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
            }
        } else {
        for (int i = 0; i < HD; ++i) orow[i] = (__fp16)0.f;
        for (int t = 0; t < T; ++t) {
            float w = scores[t] / sum;
            float32x4_t wv = vdupq_n_f32(w);
            const __fp16* vr = (const __fp16*)vh + (size_t)(pos0 + t) * HD;
            float32x4_t o0 = vcvt_f32_f16(vld1_f16((const __fp16*)orow));
            float32x4_t o1 = vcvt_f32_f16(vld1_f16((const __fp16*)orow + 4));
            float32x4_t o2 = vcvt_f32_f16(vld1_f16((const __fp16*)orow + 8));
            float32x4_t o3 = vcvt_f32_f16(vld1_f16((const __fp16*)orow + 12));
            o0 = vfmaq_f32(o0, wv, vcvt_f32_f16(vld1_f16(vr)));
            o1 = vfmaq_f32(o1, wv, vcvt_f32_f16(vld1_f16(vr + 4)));
            o2 = vfmaq_f32(o2, wv, vcvt_f32_f16(vld1_f16(vr + 8)));
            o3 = vfmaq_f32(o3, wv, vcvt_f32_f16(vld1_f16(vr + 12)));
            vst1_f16((__fp16*)orow, vcvt_f16_f32(o0));
            vst1_f16((__fp16*)orow + 4, vcvt_f16_f32(o1));
            vst1_f16((__fp16*)orow + 8, vcvt_f16_f32(o2));
            vst1_f16((__fp16*)orow + 12, vcvt_f16_f32(o3));
        }
        }
    }
}

// применение одного блока к токену на позиции pos (T = pos+1)
static double acc_t[8]; static long acc_n = 0;
static inline double now_s() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9*ts.tv_nsec; }
#define PROF(i, stmt) do { double t0_ = now_s(); stmt; acc_t[i] += now_s() - t0_; } while (0)
static void apply_app(int app, int pos) {
    int L = M.plan[app][0];
    int D = M.dim, HD = M.hd, FF = M.dff;
    PROF(0, rmsnorm(M.x, M.ln[0][L], D, M.hbuf));
    PROF(1, ternmm1(M.hbuf, M.codes[0][L], M.alpha[0][L], D, (M.heads + 2 * M.kv) * HD, M.q));
    PROF(2, rope(M.q, 1, M.heads + M.kv, pos));   // ТОЛЬКО q и k; v не ротируется
    // split q/k/v в кэш
    int qn = M.heads * HD, kn = M.kv * HD;
    uint16_t* kcache = M.kc + ((size_t)app * M.kv * M.maxc) * HD;
    uint16_t* vcache = M.vc + ((size_t)app * M.kv * M.maxc) * HD;
    memcpy(kcache + (size_t)pos * kn, M.q + qn, kn * 2);
    memcpy(vcache + (size_t)pos * kn, M.q + qn + kn, kn * 2);
    // attention (q в начале M.q)
    PROF(3, attn1(app, M.q, pos + 1, 0, M.attn));
    // proj и residual
    PROF(4, ternmm1(M.attn, M.codes[1][L], M.alpha[1][L], D, D, M.hbuf));
    for (int i = 0; i < D; ++i) ((__fp16*)M.x)[i] = (__fp16)((float)*(const __fp16*)(M.x + i) + (float)*(const __fp16*)(M.hbuf + i));
    PROF(5, rmsnorm(M.x, M.ln[1][L], D, M.hbuf));
    PROF(6, ternmm1(M.hbuf, M.codes[2][L], M.alpha[2][L], D, FF, M.g));
    PROF(7, ternmm1(M.hbuf, M.codes[3][L], M.alpha[3][L], D, FF, M.u));
    if (cap_on && L >= 15 && L < 29) {
        cap_apply(&CAP[L][0], M.hbuf, D, FF, M.g);
        cap_apply(&CAP[L][1], M.hbuf, D, FF, M.u);
    }
    for (int i = 0; i < FF; ++i) {
        float gv = (float)*(const __fp16*)(M.g + i);
        float sv = gv / (1.0f + expf(-gv));
        ((__fp16*)M.act)[i] = (__fp16)(sv * (float)*(const __fp16*)(M.u + i));
    }
    ternmm1(M.act, M.codes[4][L], M.alpha[4][L], FF, D, M.hbuf);
    if (cap_on && L >= 15 && L < 29)
        cap_apply(&CAP[L][2], M.act, FF, D, M.hbuf);
    for (int i = 0; i < D; ++i) ((__fp16*)M.x)[i] = (__fp16)((float)*(const __fp16*)(M.x + i) + (float)*(const __fp16*)(M.hbuf + i));
}

// прямой проход: ids [T] -> логиты последней позиции (prefill T>1, decode T=1)
// позиции продолжают счёт от M.pos0 (после t3_prefill — от T)
void t3_forward(const uint32_t* ids, int T) {
    int D = M.dim;
    for (int t = 0; t < T; ++t) {
        memcpy(M.x, M.embed + (size_t)ids[t] * D, D * 2);
        for (int a = 0; a < M.napps; ++a) apply_app(a, M.pos0 + t);
        if (t < T - 1) continue;   // промежуточные логиты не нужны
        rmsnorm(M.x, M.lnf, D, M.hbuf);
        head_logits(M.hbuf, M.logits, MAXTHREADS);
        acc_n++;
    }
    M.pos0 += T;
}

void t3_prof_dump(void) {
    const char* nm[8] = {"rmsnorm1", "qkv", "rope", "attn", "proj", "rmsnorm2", "gate", "up"};
    for (int i = 0; i < 8; ++i) fprintf(stderr, "[prof] %-9s %8.2f мс/токен\n", nm[i], 1000.0 * acc_t[i] / (acc_n > 0 ? acc_n : 1));
}
int t3_argmax(void) {
    int bi = 0; float bv = M.logits[0];
    for (int i = 1; i < M.vocab; ++i) if (M.logits[i] > bv) { bv = M.logits[i]; bi = i; }
    return bi;
}

// ---- сэмплер: temp<=0 или top_k==1 -> argmax; иначе softmax(temp) по top-k ----
static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
void t3_seed(uint64_t s) { rng_s = s ? s : 0x9E3779B97F4A7C15ULL; }
static inline uint64_t xs64(void) { uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x; return x * 0x2545F4914F6CDD1DULL; }
static inline float xs_uni(void) { return (float)(xs64() >> 11) * (1.0f / 9007199254740992.0f); }
int t3_sample(float temp, int top_k) {
    const int V = M.vocab; const float* lg = M.logits;
    if (temp <= 0.f || top_k == 1) return t3_argmax();
    if (top_k <= 0) {   // полный софтмакс по словарю
        float mx = lg[0]; for (int i = 1; i < V; ++i) if (lg[i] > mx) mx = lg[i];
        double sum = 0; for (int i = 0; i < V; ++i) sum += expf((lg[i] - mx) / temp);
        double r = (double)xs_uni() * sum, acc = 0;
        for (int i = 0; i < V; ++i) { acc += expf((lg[i] - mx) / temp); if (r <= acc) return i; }
        return V - 1;
    }
    int K = top_k > 512 ? 512 : top_k;   // предел рабочего массива; k>512 не нужен практически
    static int idx[512]; static float val[512];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        float v = lg[i];
        if (n < K) { int j = n++; while (j > 0 && val[j-1] < v) { val[j] = val[j-1]; idx[j] = idx[j-1]; --j; } val[j] = v; idx[j] = i; }
        else if (v > val[K-1]) { int j = K-1; while (j > 0 && val[j-1] < v) { val[j] = val[j-1]; idx[j] = idx[j-1]; --j; } val[j] = v; idx[j] = i; }
    }
    float mx = val[0];
    float sum = 0.f; for (int i = 0; i < n; ++i) { val[i] = expf((val[i] - mx) / temp); sum += val[i]; }
    float r = xs_uni() * sum, acc = 0.f;
    for (int i = 0; i < n; ++i) { acc += val[i]; if (r <= acc) return idx[i]; }
    return idx[n-1];
}
const float* t3_logits(void) { return M.logits; }
// отладка: выгрузить M.x (скрытое состояние последнего токена decode) в файл
void t3_dump_x(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(M.x, 2, M.dim, f);
    fclose(f);
}
// отладка: скопировать последнюю строку prefill в M.x (чтобы dump работал для обоих путей)
void t3_sync_x_from_prefill(int T) { memcpy(M.x, xm + (size_t)(T - 1) * M.dim, M.dim * 2); }
// отладка: дамп внутренних буферов prefill/decode
void t3_dbg_buf(int which, const char* path) {
    int D = M.dim, FF = M.dff, QN = (M.heads + 2 * M.kv) * M.hd;
    const uint16_t* src = M.x; int n = D;
    if (which == 1) { src = M.q; n = QN; }        // decode: q после rope
    if (which == 2) { src = M.attn; n = D; }      // decode: attn out
    if (which == 3) { src = qm; n = QN * P_MAX; } // prefill: весь qm
    if (which == 4) { src = attnm; n = D * P_MAX; }
    if (which == 5) { src = hm; n = D * P_MAX; }  // prefill: hm
    if (which == 6) { src = M.hbuf; n = D; }      // decode: hbuf
    if (which == 7) { src = gm; n = FF * P_MAX; } // prefill: gate
    if (which == 8) { src = um; n = FF * P_MAX; } // prefill: up
    if (which == 9) { src = actm; n = FF * P_MAX; }// prefill: silu(g)*u
    if (which == 10) { src = xm; n = D * P_MAX; } // prefill: x после блока
    FILE* f = fopen(path, "wb"); if (!f) return;
    fwrite(src, 2, n, f); fclose(f);
}

// ---- head: logits[v] = dot(x, emb[v]) fp16, NEON 8-wide, потоки по vocab ----
typedef struct { const uint16_t* x; const uint16_t* emb; float* out; int D, V, v0, v1; } headjob;
static void* head_worker(void* arg) {
    headjob* j = arg;
    int D8 = j->D / 8;
    for (int v = j->v0; v < j->v1; ++v) {
        const __fp16* e = (const __fp16*)j->emb + (size_t)v * j->D;
        const __fp16* x = (const __fp16*)j->x;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (int k = 0; k < D8; ++k) {
            float16x8_t ev = vld1q_f16(e);
            float16x8_t xv = vld1q_f16(x);
            acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(ev)), vcvt_f32_f16(vget_low_f16(xv)));
            acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(ev)), vcvt_f32_f16(vget_high_f16(xv)));
            e += 8; x += 8;
        }
        float s = vaddvq_f32(acc0) + vaddvq_f32(acc1);
        for (int k = D8 * 8; k < j->D; ++k)
            s += (float)e[k - D8 * 8] * (float)((const __fp16*)j->x)[k];
        j->out[v] = s;
    }
    return NULL;
}
static void head_logits(const uint16_t* x, float* logits, int nthreads) {
    pthread_t th[MAXTHREADS]; headjob jobs[MAXTHREADS];
    int per = (M.vocab + nthreads - 1) / nthreads, nt = 0;
    for (int t = 0; t < nthreads; ++t) {
        int v0 = t * per, v1 = v0 + per; if (v0 >= M.vocab) break; if (v1 > M.vocab) v1 = M.vocab;
        jobs[nt] = (headjob){x, M.embed, logits, M.dim, M.vocab, v0, v1};
        pthread_create(&th[nt], NULL, head_worker, &jobs[nt]); nt++;
    }
    for (int t = 0; t < nt; ++t) pthread_join(th[t], NULL);
}

// ---- Капсулы доменов (п.81): y += B(A(x)), ранг 16, swap = смена указателя ----
static uint8_t* cap_base = NULL;

int t3_capsule_load(const char* path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st; fstat(fd, &st);
    uint8_t* b = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (b == MAP_FAILED) return -2;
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
    if (cap_base) munmap(cap_base, 1);   // предыдущая (размер не храним — leak намеренный в v1)
    cap_base = b; cap_on = 1;
    return 0;
}
void t3_capsule_unload(void) { cap_on = 0; }

// delta для одной матрицы: yout[n] += (B(A(x)))[n]; xin fp16 [K], K/N под матрицу
static int16_t zf[64];
static void cap_apply(const cap_t* cm, const uint16_t* xin, int K, int N, uint16_t* yout) {
    const int r = 16;
    float sc = quant_row(xin, K, xq);                 // xq — общий статический буфер ядра
    for (int j = 0; j < r; ++j) {
        const int8_t* arow = cm->A + (size_t)j * K;
        int s = 0;
        for (int k = 0; k < K; ++k) s += xq[k] * arow[k];
        zf[j] = (int16_t)((float)s * (float)*(const __fp16*)(cm->Aal + j) / sc);
    }
    // z БЕЗ повторного квантования: fp32 напрямую (дельта обучена в fp16 — int8-z размывал её)
    for (int n = 0; n < N; ++n) {
        float s = 0.f;
        for (int j = 0; j < r; ++j) s += (float)zf[j] * (float)cm->B[(size_t)j * N + n];
        float add = s * (float)*(const __fp16*)(cm->Bal + n);
        ((__fp16*)yout)[n] = (__fp16)((float)*(const __fp16*)(yout + n) + add);
    }
}
