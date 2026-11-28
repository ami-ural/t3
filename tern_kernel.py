#!/usr/bin/env python3
# tern_kernel.py — add-only тернарный матмул для инференса.
# y = x @ (alpha * codes), codes ∈ {-1,0,+1}, int8, хранятся ТРАНСПОНИРОВАННО [N,K]:
# каждый поток читает непрерывную строку кодов и СКЛАДЫВАЕТ строки активаций —
# ни одного умножения во внутреннем цикле (умножение только на alpha в конце).
import mlx.core as mx

_SRC = """
    uint n = thread_position_in_grid.x;
    uint m = thread_position_in_grid.y;
    float acc = 0.0f;
    const device T* xr = x + m * K;
    const device int8_t* cr = codes_t + (long)n * K;
    for (int k = 0; k < K; ++k) {
        int c = (int)cr[k];
        if (c > 0) acc += (float)xr[k];
        else if (c < 0) acc -= (float)xr[k];
    }
    y[m * N + n] = (T)(acc * (float)alpha[n]);
"""

_kernel = None

def tern_mm(x, codes_t, alpha):
    """x: [M,K] fp16; codes_t: [N,K] int8 (-1/0/1); alpha: [N] fp16 -> [M,N] fp16."""
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="tern_mm",
            input_names=["x", "codes_t", "alpha"],
            output_names=["y"],
            source=_SRC,
        )
    M, K = x.shape
    N = codes_t.shape[0]
    out = _kernel(
        inputs=[x, codes_t, alpha],
        template=[("T", mx.float16), ("K", K), ("N", N)],
        grid=(N, M, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float16],
    )
    return out[0]

if __name__ == "__main__":
    import numpy as np, time
    rng = np.random.RandomState(0)
    K, N = 2560, 7168
    codes = rng.choice([-1, 0, 1], size=(N, K)).astype(np.int8)
    alpha = (rng.rand(N).astype(np.float32) * 0.02 + 0.005).astype(np.float16)
    x = rng.randn(1, K).astype(np.float16)
    y = tern_mm(mx.array(x), mx.array(codes), mx.array(alpha))
    ref = (x @ (codes.astype(np.float32) * alpha[:, None].astype(np.float32)).T).astype(np.float32)
    err = np.abs(np.asarray(y, dtype=np.float32) - ref).max()
    print("макс. ошибка vs fp32-эталон:", err, "(допуск ~alpha*sqrt(K)*eps)")
    for M in (1, 8, 64):
        xx = mx.array(rng.randn(M, K).astype(np.float16))
        mx.eval(tern_mm(xx, mx.array(codes), mx.array(alpha)))
        t0 = time.time()
        r = tern_mm(xx, mx.array(codes), mx.array(alpha))
        mx.eval(r)
        dt = (time.time() - t0) * 1000
        print(f"M={M}: {dt:.2f} мс")
    # против fp16 GEMM
    w16 = mx.array((codes.astype(np.float16) * alpha[:, None].astype(np.float16)).T.copy())
    x16 = mx.array(rng.randn(1, K).astype(np.float16))
    mx.eval(x16 @ w16)
    t0 = time.time()
    for _ in range(5):
        r = x16 @ w16
    mx.eval(r)
    print(f"fp16 GEMM M=1: {(time.time()-t0)/5*1000:.2f} мс")
