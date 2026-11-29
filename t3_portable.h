// t3_portable.h — абстракция платформы: потоки, примитивы, тип half.
// Ядро рантайма пишем один раз на переносимом C99; SIMD-ускорение — отдельным слоем.
#ifndef T3_PORTABLE_H
#define T3_PORTABLE_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---- половинная точность ----
#include "t3_half.h"

// ---- потоки ----
#if defined(_WIN32)
  #include <windows.h>
  typedef HANDLE t3_thread_t;
  typedef CRITICAL_SECTION t3_mutex_t;
  typedef CONDITION_VARIABLE t3_cond_t;
  static inline void t3_mutex_init(t3_mutex_t* m) { InitializeCriticalSection(m); }
  static inline void t3_mutex_lock(t3_mutex_t* m) { EnterCriticalSection(m); }
  static inline void t3_mutex_unlock(t3_mutex_t* m) { LeaveCriticalSection(m); }
  static inline void t3_cond_init(t3_cond_t* c) { InitializeConditionVariable(c); }
  static inline void t3_cond_wait(t3_cond_t* c, t3_mutex_t* m) { SleepConditionVariableCS(c, m, INFINITE); }
  static inline void t3_cond_broadcast(t3_cond_t* c) { WakeAllConditionVariable(c); }
  static inline void t3_cond_signal(t3_cond_t* c) { WakeConditionVariable(c); }
  typedef struct { void* (*fn)(void*); void* arg; } t3_trampoline_t;
  static DWORD WINAPI t3_tramp(LPVOID p) { t3_trampoline_t* t = (t3_trampoline_t*)p; t->fn(t->arg); return 0; }
  static inline int t3_thread_create(t3_thread_t* th, void* (*fn)(void*), void* arg) {
      t3_trampoline_t* t = (t3_trampoline_t*)malloc(sizeof(*t));
      t->fn = fn; t->arg = arg;
      *th = CreateThread(NULL, 0, t3_tramp, t, 0, NULL);
      return *th ? 0 : -1;
  }
  static inline int t3_ncores(void) {
      SYSTEM_INFO si; GetSystemInfo(&si);
      return (int)si.dwNumberOfProcessors;
  }
#else
  #include <pthread.h>
  #include <unistd.h>
  typedef pthread_t t3_thread_t;
  typedef pthread_mutex_t t3_mutex_t;
  typedef pthread_cond_t t3_cond_t;
  static inline void t3_mutex_init(t3_mutex_t* m) { pthread_mutex_init(m, NULL); }
  static inline void t3_mutex_lock(t3_mutex_t* m) { pthread_mutex_lock(m); }
  static inline void t3_mutex_unlock(t3_mutex_t* m) { pthread_mutex_unlock(m); }
  static inline void t3_cond_init(t3_cond_t* c) { pthread_cond_init(c, NULL); }
  static inline void t3_cond_wait(t3_cond_t* c, t3_mutex_t* m) { pthread_cond_wait(c, m); }
  static inline void t3_cond_broadcast(t3_cond_t* c) { pthread_cond_broadcast(c); }
  static inline void t3_cond_signal(t3_cond_t* c) { pthread_cond_signal(c); }
  static inline int t3_thread_create(t3_thread_t* th, void* (*fn)(void*), void* arg) {
      return pthread_create(th, NULL, fn, arg);
  }
  static inline int t3_ncores(void) {
      long n = sysconf(_SC_NPROCESSORS_ONLN);
      return n > 0 ? (int)n : 4;
  }
#endif

// ---- контроль качества ядра (одинаковое поведение на всех платформах) ----
#include <math.h>
static inline float t3_expf(float x) { return expf(x); }

#endif
