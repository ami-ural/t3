#!/usr/bin/env python3
# tern_cpu.py — обвязка Я-0.1: загрузка libtern.dylib, тест корректности и скорости.
import ctypes, numpy as np, time

_lib = ctypes.CDLL("/Users/roman/проекты/t3/libtern.dylib")
_lib.tern_mm.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4

def tern_mm(x, codes_t, alpha, nthreads=12):
    """x: [M,K] fp16; codes_t: [N,K] int8; alpha: [N] fp16 -> [M,N] fp16 (CPU, add-only)."""
    M, K = x.shape
    N = codes_t.shape[0]
    y = np.empty((M, N), dtype=np.float16)
    _lib.tern_mm(x.ctypes.data, codes_t.ctypes.data, alpha.ctypes.data,
                 y.ctypes.data, M, K, N, nthreads)
    return y

if __name__ == "__main__":
    rng = np.random.RandomState(0)
    K, N = 2560, 7168
    codes = rng.choice([-1, 0, 1], size=(N, K)).astype(np.int8)
    alpha = (rng.rand(N).astype(np.float32) * 0.02 + 0.005).astype(np.float16)
    x = rng.randn(1, K).astype(np.float16)
    y = tern_mm(x, codes, alpha)
    ref = (x.astype(np.float32) @ (codes.astype(np.float32) * alpha[:, None].astype(np.float32)).T)
    err = np.abs(y.astype(np.float32) - ref).max()
    print("макс. ошибка vs fp32-эталон:", err, "(допуск ~alpha*sqrt(K)*1e-3)")
    # скорость одной матрицы
    for M in (1, 8):
        xx = rng.randn(M, K).astype(np.float16)
        tern_mm(xx, codes, alpha)
        t0 = time.time()
        R = 20
        for _ in range(R):
            tern_mm(xx, codes, alpha)
        dt = (time.time() - t0) / R
        print(f"M={M}: {dt*1000:.2f} мс/матрицу  (цель: decode-шаг 84 матр.)")
    # прикидка полного токена: суммарный размер всех матриц ~3B применений
    # тело 2.69B применений x3 луп = 8.07B весов/токен; скорость ниже:
    print("прикидка токена по трафику...")
