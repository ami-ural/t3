#!/usr/bin/env python3
# tern_metal.py — тернарный add-only matmul на Metal (MLX metal_kernel).
# Веса: 2-бит упакованные коды {-1,0,+1} (по 4 веса/байт), alpha fp16 per-output.
# Распаковка на GPU — трафик весов в 8 раз меньше fp16. Тест на сырых весах (скорость
# не зависит от зрелости ствола).
import mlx.core as mx
import numpy as np

SRC = r"""
    // y[n] = alpha[n] * sum_k x[k] * code(n,k);  codes 2 бита (0..2 -> -1..1), 4/байт
    uint n = thread_position_in_grid.x;      // выходной канал
    if (n >= (uint)N) return;
    const uint K4 = K >> 2;
    const device uint8_t* wrow = w + (size_t)n * K4;
    float acc = 0.f;
    for (uint k4 = 0; k4 < K4; ++k4) {
        uint8_t b = wrow[k4];
        // 4 веса из байта
        float x0 = (float)x[k4*4+0];
        float x1 = (float)x[k4*4+1];
        float x2 = (float)x[k4*4+2];
        float x3 = (float)x[k4*4+3];
        int c0 = (int)(b & 3u) - 1;
        int c1 = (int)((b >> 2) & 3u) - 1;
        int c2 = (int)((b >> 4) & 3u) - 1;
        int c3 = (int)((b >> 6) & 3u) - 1;
        acc += c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;   // add-only: c*в{-1,0,1}
    }
    y[n] = (float16_t)(acc * (float)alpha[n]);
"""

_kernel = None

def get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            "tern_mm_metal",
            input_names=["x", "w", "alpha", "K", "N"],
            output_names=["y"],
            source=SRC,
        )
    return _kernel


def tern_mm_metal(x, w_packed, alpha, K, N):
    """x: [K] fp16, w_packed: [N*K/4] uint8, alpha: [N] fp16 -> y: [N] fp16."""
    kern = get_kernel()
    y = kern(
        inputs=[x, w_packed, alpha, K, N],
        output_shapes=[(N,)],
        output_dtypes=[mx.float16],
        grid=(N, 1, 1),
        threadgroup=(256, 1, 1),
    )
    return y


def test():
    rng = np.random.default_rng(0)
    K, N = 2560, 7168
    # тернарные коды {-1,0,1} -> упаковка 2 бита (code+1)
    codes = rng.choice([-1, 0, 1], size=(N, K)).astype(np.int8)
    packed = (codes + 1).reshape(N, K // 4, 4)
    packed = (packed[:, :, 0] | (packed[:, :, 1] << 2) | (packed[:, :, 2] << 4) | (packed[:, :, 3] << 6)).astype(np.uint8)
    x = rng.normal(0, 1, size=K).astype(np.float16)
    alpha = np.abs(rng.normal(0, 0.02, size=N)).astype(np.float16)

    # эталон numpy (fp32)
    ref = (codes.astype(np.float32) @ x.astype(np.float32)) * alpha.astype(np.float32)

    y = tern_mm_metal(
        mx.array(x), mx.array(packed.ravel()), mx.array(alpha), K, N
    )
    got = np.asarray(y, dtype=np.float32)
    d = np.abs(got - ref)
    rel = d.max() / (np.abs(ref).max() + 1e-9)
    print(f"K={K} N={N}: max|Δ|={d.max():.5f} rel={rel:.5%}  близко к fp16-округлению: {rel < 0.01}")

    # замер
    import time
    mx.eval(y)
    t0 = time.time()
    for _ in range(50):
        y = tern_mm_metal(mx.array(x), mx.array(packed.ravel()), mx.array(alpha), K, N)
        mx.eval(y)
    dt = (time.time() - t0) / 50
    flops = 2 * N * K
    gb = (N * K // 4 + N * 2 + K * 2) / 1e9
    print(f"тернарный Metal: {dt*1e3:.3f} мс/матрицу, {flops/dt/1e12:.2f} TFLOP/s, трафик {gb:.4f} ГБ -> {gb/dt:.0f} ГБ/с")

    # сравнение с MLX fp16 matmul (те же размеры)
    w_fp16 = mx.array(codes.astype(np.float16))
    xf = mx.array(x)
    t0 = time.time()
    for _ in range(50):
        y2 = xf @ mx.transpose(w_fp16)
        mx.eval(y2)
    dt2 = (time.time() - t0) / 50
    gb2 = (N * K * 2 + K * 2) / 1e9
    print(f"MLX fp16 GEMV:   {dt2*1e3:.3f} мс/матрицу, {flops/dt2/1e12:.2f} TFLOP/s, трафик {gb2:.4f} ГБ -> {gb2/dt2:.0f} ГБ/с")
    print(f"выигрыш терна: {dt2/dt:.2f}x")


if __name__ == "__main__":
    test()
