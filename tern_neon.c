// tern_neon.c — add-only тернарный матмул для CPU (ARM NEON), Я-0.1.
// y[m,n] = alpha[n] * sum_k x[m,k] * codes[n,k],  codes ∈ {-1, 0, +1} (int8)
// Ядро без умножений во внутреннем цикле: vbslq (битовый селект) + сложения.
// Сборка: clang -O3 -arch arm64 -shared -fPIC tern_neon.c -o libtern.dylib -lpthread
#include <arm_neon.h>
#include <stdint.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/qos.h>
#include <stddef.h>

typedef struct {
    const uint16_t* x;      // [M,K] fp16 (битово)
    const int8_t* codes;    // [N,K] int8 {-1,0,1}
    const uint16_t* alpha;  // [N] fp16
    uint16_t* y;            // [M,N] fp16
    int M, K, N;
    int n0, n1;             // диапазон столбцов для потока
} job_t;

static void* tern_worker(void* arg) {
    job_t* j = (job_t*)arg;
    const int K8 = j->K / 8;
    const int8_t* cbase = j->codes + (size_t)j->n0 * j->K;
    for (int n = j->n0; n < j->n1; ++n) {
        const int8_t* crow = cbase + (size_t)(n - j->n0) * j->K;
        for (int m = 0; m < j->M; ++m) {
            const uint16_t* xrow = j->x + (size_t)m * j->K;
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t macc0 = vdupq_n_f32(0.0f), macc1 = vdupq_n_f32(0.0f);
            const int8_t* c = crow;
            for (int k8 = 0; k8 < K8; ++k8) {
                int8x8_t cc = vld1_s8(c);
                float16x8_t xh = vld1q_f16((const __fp16*)xrow);
                int16x8_t w = vmovl_s8(cc);                       // знаковое расширение: -1->-1
                uint16x8_t m1 = vceqq_s16(w, vdupq_n_s16(1));
                uint16x8_t mm = vceqq_s16(w, vdupq_n_s16(-1));
                float16x8_t z = vdupq_n_f16(0.0f);
                float16x8_t s1 = vbslq_f16(m1, xh, z);
                float16x8_t sm = vbslq_f16(mm, xh, z);
                acc0 = vaddq_f32(acc0, vcvt_f32_f16(vget_low_f16(s1)));
                acc1 = vaddq_f32(acc1, vcvt_f32_f16(vget_high_f16(s1)));
                macc0 = vaddq_f32(macc0, vcvt_f32_f16(vget_low_f16(sm)));
                macc1 = vaddq_f32(macc1, vcvt_f32_f16(vget_high_f16(sm)));
                xrow += 8; c += 8;
            }
            // хвост (K не кратно 8)
            float tail = 0.0f, mtail = 0.0f;
            for (int k = K8 * 8; k < j->K; ++k) {
                int cv = *c++;
                float xv = (float)*(const __fp16*)xrow++;
                if (cv > 0) tail += xv; else if (cv < 0) mtail += xv;
            }
            float sum = vaddvq_f32(acc0) + vaddvq_f32(acc1) - vaddvq_f32(macc0) - vaddvq_f32(macc1);
            sum += tail - mtail;
            float av = (float)*(const __fp16*)(j->alpha + n);
            ((__fp16*)j->y)[(size_t)m * j->N + n] = (__fp16)(sum * av);
        }
    }
    return NULL;
}

// многопоточная обёртка: разрезает N по потокам
int tern_mm(const uint16_t* x, const int8_t* codes, const uint16_t* alpha,
            uint16_t* y, int M, int K, int N, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    pthread_t th[64];
    job_t jobs[64];
    int per = (N + nthreads - 1) / nthreads;
    int nt = 0;
    for (int t = 0; t < nthreads && t < 64; ++t) {
        int n0 = t * per, n1 = n0 + per;
        if (n0 >= N) break;
        if (n1 > N) n1 = N;
        jobs[nt] = (job_t){x, codes, alpha, y, M, K, N, n0, n1};
        pthread_create(&th[nt], NULL, tern_worker, &jobs[nt]);
        nt++;
    }
    for (int t = 0; t < nt; ++t) pthread_join(th[t], NULL);
    return 0;
}

// ---- Я-0.2: SDOT-путь (int8 активации x int8 тернарные веса) ----
// y[m,n] = alpha[n] * xscale[m] * sum_k xi8[m,k] * codes[n,k]  — vdotq_s32: 4 MAC за инструкцию
typedef struct {
    const int8_t* x;        // [M,K] int8
    const int8_t* codes;    // [N,K] int8 {-1,0,1}
    const uint16_t* alpha;  // [N] fp16
    const float* xscale;    // [M] fp32
    uint16_t* y;            // [M,N] fp16
    int32_t* partial;       // [S,N] частичные суммы (split-K)
    int M, K, N, n0, n1, s, S;
} job_i8_t;

static void* tern_i8_worker(void* arg) {
    job_i8_t* j = (job_i8_t*)arg;
    const int k0 = (j->K / j->S) * j->s;             // split-K: участок строки
    const int k1 = (j->s == j->S - 1) ? j->K : k0 + j->K / j->S;
    const int K16 = (k1 - k0) / 16;
    if (j->S > 1) {   // split-K: каждый юнит = (n, s); u = n*S+s
        for (int u = j->n0; u < j->n1; ++u) {
            int n = u / j->S, ss = u % j->S;
            const int kk0 = (j->K / j->S) * ss;
            const int kk1 = (ss == j->S - 1) ? j->K : kk0 + j->K / j->S;
            const int k16n = (kk1 - kk0) / 16;
            const int8_t* crow = j->codes + (size_t)n * j->K + kk0;
            int32_t acc = 0;
            for (int m = 0; m < j->M; ++m) {
                const int8_t* xrow = j->x + (size_t)m * j->K + kk0;
                const int8_t* c = crow;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                int k16 = 0;
                for (; k16 + 4 <= k16n; k16 += 4) {
                    a0 = vdotq_s32(a0, vld1q_s8(xrow),      vld1q_s8(c));
                    a1 = vdotq_s32(a1, vld1q_s8(xrow + 16), vld1q_s8(c + 16));
                    a2 = vdotq_s32(a2, vld1q_s8(xrow + 32), vld1q_s8(c + 32));
                    a3 = vdotq_s32(a3, vld1q_s8(xrow + 48), vld1q_s8(c + 48));
                    xrow += 64; c += 64;
                }
                for (; k16 < k16n; ++k16) {
                    a0 = vdotq_s32(a0, vld1q_s8(xrow), vld1q_s8(c));
                    xrow += 16; c += 16;
                }
                acc = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
                for (int k = kk0 + k16n * 16; k < kk1; ++k)
                    acc += (int)j->x[(size_t)m * j->K + k] * (int)j->codes[(size_t)n * j->K + k];
            }
            j->partial[(size_t)ss * j->N + n] = acc;
        }
        return NULL;
    }
    int n = j->n0;
    for (; n < j->n1; ++n) {
        const int8_t* crow = j->codes + (size_t)n * j->K;
        for (int m = 0; m < j->M; ++m) {
            const int8_t* xrow = j->x + (size_t)m * j->K;
            const int8_t* c = crow;
            int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
            int32x4_t acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
            int k16 = 0;
            for (; k16 + 4 <= K16; k16 += 4) {   // unroll x4 + prefetch вперёд на 256 Б
                acc0 = vdotq_s32(acc0, vld1q_s8(xrow),      vld1q_s8(c));
                acc1 = vdotq_s32(acc1, vld1q_s8(xrow + 16), vld1q_s8(c + 16));
                acc2 = vdotq_s32(acc2, vld1q_s8(xrow + 32), vld1q_s8(c + 32));
                acc3 = vdotq_s32(acc3, vld1q_s8(xrow + 48), vld1q_s8(c + 48));
                xrow += 64; c += 64;
            }
            for (; k16 < K16; ++k16) {
                acc0 = vdotq_s32(acc0, vld1q_s8(xrow), vld1q_s8(c));
                xrow += 16; c += 16;
            }
            int sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
            for (int k = K16 * 16; k < j->K; ++k) {   // хвост
                sum += (int)(*xrow++) * (int)(*c++);
            }
            float av = (float)*(const __fp16*)(j->alpha + n);
            ((__fp16*)j->y)[(size_t)m * j->N + n] = (__fp16)((float)sum * av / j->xscale[m]);  // xi8 уже в масштабе xs
        }
    }
    return NULL;
}

// ---- пул потоков: create/join один раз; работа через поколение задач ----
static pthread_t pool[64];
static job_i8_t pool_jobs[64];
static int pool_n = 0, pool_ready = 0, pool_gen = 0;
static pthread_mutex_t pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_cv = PTHREAD_COND_INITIALIZER, pool_done_cv = PTHREAD_COND_INITIALIZER;
static int pool_done = 0;
static void* pool_main(void* arg) {
    int t = (int)(size_t)arg;
    int seen = 0;
    for (;;) {
        pthread_mutex_lock(&pool_mu);
        while (pool_gen == seen) pthread_cond_wait(&pool_cv, &pool_mu);
        seen = pool_gen;
        job_i8_t j = pool_jobs[t];
        pthread_mutex_unlock(&pool_mu);
        tern_i8_worker(&j);
        pthread_mutex_lock(&pool_mu);
        if (++pool_done == pool_n) pthread_cond_signal(&pool_done_cv);
        pthread_mutex_unlock(&pool_mu);
    }
    return NULL;
}
static void pool_ensure(int nthreads) {
    if (pool_ready) return;
    for (int t = 0; t < nthreads; ++t) {
        pthread_create(&pool[t], NULL, pool_main, (void*)(size_t)t);
        // P-core привязка: QOS USER_INTERACTIVE уводит поток на производительные ядра
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
    pool_n = nthreads; pool_ready = 1;
}
static int32_t split_part[8][12288];   // S<=8, N<=7168
int tern_mm_i8(const int8_t* x, const int8_t* codes, const uint16_t* alpha,
               const float* xscale, uint16_t* y, int M, int K, int N, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    pool_ensure(nthreads);
    int S = 1;   // split-K ОТКАЗАН: медленнее (0.164 vs 0.130) + баг границ — не трогаем
    int units = N * S;
    int per = (units + nthreads - 1) / nthreads;
    int nt = 0;
    pthread_mutex_lock(&pool_mu);
    for (int t = 0; t < nthreads && t < 64; ++t) {
        int u0 = t * per, u1 = u0 + per;
        if (u0 >= units) break;
        if (u1 > units) u1 = units;
        pool_jobs[nt++] = (job_i8_t){x, codes, alpha, xscale, y,
                                     S > 1 ? split_part[0] : NULL,
                                     M, K, N, u0, u1, 0, S};
    }
    pool_n = nt; pool_done = 0;
    pool_gen++;
    pthread_cond_broadcast(&pool_cv);
    while (pool_done < nt) pthread_cond_wait(&pool_done_cv, &pool_mu);
    pthread_mutex_unlock(&pool_mu);
    if (S > 1) {
        for (int n = 0; n < N; ++n) {
            int acc = split_part[0][n] + split_part[1][n];
            float av = (float)*(const __fp16*)(alpha + n);
            ((__fp16*)y)[n] = (__fp16)((float)acc * av / xscale[0]);
        }
    }
    return 0;
}
