// tern_x86.c — терн-матмулы для x86-64 (Linux/Windows/macOS Intel).
// AVX2: vpmaddubsw(x^0x80, codes) + vpmaddwd — с поправкой -128*rowsum(codes).
// Без AVX2: переносимый C (компилятор векторизует). Пул потоков — t3_portable.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "t3_portable.h"
#include "t3_half.h"

#if defined(__x86_64__) || defined(_M_X64)
  #if defined(__AVX2__) || defined(__clang__) || defined(__GNUC__)
    #include <immintrin.h>
    #define T3_X86_AVX 1
  #endif
#endif

typedef struct {
    const int8_t* x; const int8_t* codes; const uint16_t* alpha; const float* xscale;
    uint16_t* y; int M, K, N, n0, n1;
    const int32_t* rowsum;
} job_t;

// rowsum кодов по выходам (для поправки смещения x^0x80)
static int32_t* t3_rowsum(const int8_t* codes, int K, int N) {
    int32_t* rs = (int32_t*)malloc((size_t)N * 4);
    for (int n = 0; n < N; ++n) {
        const int8_t* c = codes + (size_t)n * K;
        int s = 0;
        for (int k = 0; k < K; ++k) s += c[k];
        rs[n] = s;
    }
    return rs;
}

static void* worker(void* arg) {
    job_t* j = (job_t*)arg;
    const int K16 = j->K / 16;
#ifdef T3_X86_AVX
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (int n = j->n0; n < j->n1; ++n) {
        const int8_t* crow = j->codes + (size_t)n * j->K;
        const int32_t corr = 128 * j->rowsum[n];
        for (int m = 0; m < j->M; ++m) {
            const int8_t* xrow = j->x + (size_t)m * j->K;
            int32_t acc = 0;
#ifdef T3_X86_AVX
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            int k16 = 0;
            for (; k16 + 4 <= K16; k16 += 4) {
                __m256i x0 = _mm256_loadu_si256((const __m256i*)(xrow + k16 * 16));
                __m256i x1 = _mm256_loadu_si256((const __m256i*)(xrow + k16 * 16 + 16));
                __m256i x2 = _mm256_loadu_si256((const __m256i*)(xrow + k16 * 16 + 32));
                __m256i x3 = _mm256_loadu_si256((const __m256i*)(xrow + k16 * 16 + 48));
                __m256i c0 = _mm256_loadu_si256((const __m256i*)(crow + k16 * 16));
                __m256i c1 = _mm256_loadu_si256((const __m256i*)(crow + k16 * 16 + 16));
                __m256i c2 = _mm256_loadu_si256((const __m256i*)(crow + k16 * 16 + 32));
                __m256i c3 = _mm256_loadu_si256((const __m256i*)(crow + k16 * 16 + 48));
                // смещение знака: xu = x ^ 0x80 (signed -> unsigned bias)
                x0 = _mm256_xor_si256(x0, _mm256_set1_epi8((char)0x80));
                x1 = _mm256_xor_si256(x1, _mm256_set1_epi8((char)0x80));
                x2 = _mm256_xor_si256(x2, _mm256_set1_epi8((char)0x80));
                x3 = _mm256_xor_si256(x3, _mm256_set1_epi8((char)0x80));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, c0), ones16));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, c1), ones16));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x2, c2), ones16));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x3, c3), ones16));
            }
            for (; k16 < K16; ++k16) {
                __m256i x0 = _mm256_loadu_si256((const __m256i*)(xrow + k16 * 16));
                __m256i c0 = _mm256_loadu_si256((const __m256i*)(crow + k16 * 16));
                x0 = _mm256_xor_si256(x0, _mm256_set1_epi8((char)0x80));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, c0), ones16));
            }
            __m256i s01 = _mm256_add_epi32(a0, a1);
            __m256i s23 = _mm256_add_epi32(a2, a3);
            __m256i sv = _mm256_add_epi32(s01, s23);
            // горизонтальная сумма 8 x i32
            __m128i lo = _mm256_castsi256_si128(sv);
            __m128i hi = _mm256_extracti128_si256(sv, 1);
            __m128i s = _mm_add_epi32(lo, hi);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            acc = _mm_cvtsi128_si32(s);
#else
            for (int k = 0; k < j->K; ++k) acc += (int)xrow[k] * (int)crow[k];
#endif
            float av = t3_f2f(j->alpha[n]);
            j->y[(size_t)m * j->N + n] = t3_f2h(((float)(acc - corr)) * av / j->xscale[m]);
        }
    }
    return NULL;
}

int tern_mm_i8(const int8_t* x, const int8_t* codes, const uint16_t* alpha,
               const float* xscale, uint16_t* y, int M, int K, int N, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    int32_t* rs = t3_rowsum(codes, K, N);
    if (!rs) return -1;
    t3_thread_t th[64];
    job_t jobs[64];
    int per = (N + nthreads - 1) / nthreads, nt = 0;
    for (int t = 0; t < nthreads; ++t) {
        int n0 = t * per, n1 = n0 + per;
        if (n0 >= N) break;
        if (n1 > N) n1 = N;
        jobs[nt] = (job_t){x, codes, alpha, xscale, y, M, K, N, n0, n1, rs};
        if (t3_thread_create(&th[nt], worker, &jobs[nt]) == 0) nt++;
        else worker(&jobs[nt]);
    }
#if defined(_WIN32)
    WaitForMultipleObjects(nt, th, TRUE, INFINITE);
    for (int t = 0; t < nt; ++t) CloseHandle(th[t]);
#else
    for (int t = 0; t < nt; ++t) pthread_join(th[t], NULL);
#endif
    free(rs);
    return 0;
}

// fp16 add-only путь (T3_FP16MM=1): переносимый скаляр
static void* worker_f16(void* arg) {
    job_t* j = (job_t*)arg;
    for (int n = j->n0; n < j->n1; ++n) {
        const int8_t* crow = j->codes + (size_t)n * j->K;
        for (int m = 0; m < j->M; ++m) {
            const uint16_t* xrow = j->x + (size_t)m * j->K;   // reuse: x как uint16 в fp16-режиме
            float pos = 0.f, neg = 0.f;
            for (int k = 0; k < j->K; ++k) {
                int cv = crow[k];
                if (cv > 0) pos += t3_f2f(((const uint16_t*)j->x)[(size_t)m * j->K + k]);
                else if (cv < 0) neg += t3_f2f(((const uint16_t*)j->x)[(size_t)m * j->K + k]);
            }
            (void)xrow;
            float av = t3_f2f(j->alpha[n]);
            ((uint16_t*)j->y)[(size_t)m * j->N + n] = t3_f2h((pos - neg) * av);
        }
    }
    return NULL;
}

int tern_mm(const uint16_t* x, const int8_t* codes, const uint16_t* alpha,
            uint16_t* y, int M, int K, int N, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    t3_thread_t th[64];
    job_t jobs[64];
    int per = (N + nthreads - 1) / nthreads, nt = 0;
    for (int t = 0; t < nthreads && t < 64; ++t) {
        int n0 = t * per, n1 = n0 + per;
        if (n0 >= N) break;
        if (n1 > N) n1 = N;
        jobs[nt] = (job_t){(const int8_t*)x, codes, alpha, NULL, y, M, K, N, n0, n1, NULL};
        if (t3_thread_create(&th[nt], worker_f16, &jobs[nt]) == 0) nt++;
        else worker_f16(&jobs[nt]);
    }
#if defined(_WIN32)
    WaitForMultipleObjects(nt, th, TRUE, INFINITE);
    for (int t = 0; t < nt; ++t) CloseHandle(th[t]);
#else
    for (int t = 0; t < nt; ++t) pthread_join(th[t], NULL);
#endif
    return 0;
}
